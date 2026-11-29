//! 常駐チェーンの softmax VJP の起動 API と driver 前の入口検査（イシュー #4578・親 #4508。
//! 監査記録 `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §21）。
//!
//! MHA backward の `dscores = y ⊙ (dattn − Σ_axis(dattn ⊙ y))` を CPU 部品と同じ演算順で GPU に
//! 積む。[`CudaSoftmaxVjp::new`] が `kernels_softmax_vjp.rs` のカーネルを NVRTC コンパイルして保持し、
//! `launch_device_f32` は呼び出し元が確保済みのデバイス引数へ起動を積むだけで、同期・H2D・D2H・確保は
//! しない（#1692 のストリーム順序契約。CrossEntropy と同じ）。
//!
//! `elementwise` の**子モジュール**にしているのは、非公開の起動プリミティブ
//! `super::launch_three_buffer_resident` を使うため（起動形 (A)。所有者承認は #4508 コメント
//! 7237618835、監査記録 §21.3）。**新規の `unsafe` ブロックはここには無い**。
//!
//! [`plan_softmax_vjp`] は driver を呼ぶ前の純関数検査（0 次元・overflow・`i32` 上限）。
//! `rows`＝軸以外の積（MHA なら `B*H*L`）、`cols`＝softmax 軸長（`L`）。
//!
//! 本番の呼び出し元は `mha.rs::CudaMha::launch_backward`（`ops.rs` の MHA backward 部品。イシュー #4579）。
//! `context_cache::cached_softmax_vjp` が device ごとに 1 つ構築して共有する。

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig};

use super::{ThreeBufferLaunch, launch_three_buffer_resident};
use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::kernels_softmax_vjp::{self, SOFTMAX_VJP_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut};
use crate::nvrtc::compile_ptx;

/// [`plan_softmax_vjp`] の結果（`y`・`g`・`dx` はいずれも `[rows, cols]` 相当の `numel` 要素）。
///
/// フィールドは非公開で、構築経路は [`plan_softmax_vjp`]（検査済み）だけ。`rows, cols > 0`・
/// `rows * cols == numel <= i32::MAX` の不変条件を型で守る（`unsafe` 起動の前提）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SoftmaxVjpPlan {
    rows: usize,
    cols: usize,
    /// `rows * cols`（`checked_mul` 済みで `i32::MAX` 以下）。
    numel: usize,
}

impl SoftmaxVjpPlan {
    /// 不変条件の再検証。違反は起動せずエラー。
    fn revalidate(&self) -> Result<(), CudaError> {
        let ok = self.rows > 0
            && self.cols > 0
            && self.rows.checked_mul(self.cols) == Some(self.numel)
            && self.numel <= i32::MAX as usize;
        if ok {
            Ok(())
        } else {
            Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "softmax_vjp: plan invariant violated: rows={}, cols={}, numel={}",
                    self.rows, self.cols, self.numel
                ),
            })
        }
    }
}

/// driver 前の形状検査。空形状は起動プリミティブが長さ 0 を拒むため、手前で型付きエラーにする
/// （MHA は `MhaDims::new` が `b, l > 0` を保証するので正規経路は到達しない）。
pub(crate) fn plan_softmax_vjp(rows: usize, cols: usize) -> Result<SoftmaxVjpPlan, CudaError> {
    if rows == 0 || cols == 0 {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!("softmax_vjp: empty shape is not launched: rows={rows}, cols={cols}"),
        });
    }
    let numel = rows
        .checked_mul(cols)
        .ok_or_else(|| CudaError::InvalidElementwiseShape {
            detail: format!("softmax_vjp: rows * cols overflows usize: rows={rows}, cols={cols}"),
        })?;
    if numel > i32::MAX as usize {
        return Err(CudaError::InvalidElementwiseShape {
            detail: format!(
                "softmax_vjp: rows * cols must fit in i32 (kernel argument type): \
                 rows={rows}, cols={cols}"
            ),
        });
    }
    Ok(SoftmaxVjpPlan { rows, cols, numel })
}

/// softmax VJP カーネルのコンパイル済みハンドルを保持する。
pub struct CudaSoftmaxVjp {
    stream: Arc<CudaStream>,
    ordinal: usize,
    func: CudaFunction,
}

impl CudaSoftmaxVjp {
    /// カーネルを NVRTC コンパイルしてロードする。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let ptx = compile_ptx(
            &kernels_softmax_vjp::render_softmax_vjp_f32(),
            device.arch(),
        )?;
        let func = device
            .context()
            .load_module(ptx)?
            .load_function("softmax_vjp_f32")?;
        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            func,
        })
    }

    /// `dx = y ⊙ (g − Σ_row(g ⊙ y))` を積む（同期しない）。3 本とも `plan.numel` 要素
    /// （実長は起動プリミティブも再検査する）。`dx` は `&mut` 借用のため `y`・`g` と別名にならない。
    pub(crate) fn launch_device_f32(
        &self,
        y: &CudaArg<'_>,
        g: &CudaArg<'_>,
        dx: &mut CudaArgMut<'_>,
        plan: SoftmaxVjpPlan,
    ) -> Result<(), CudaError> {
        plan.revalidate()?;
        let conv = |name: &str, v: usize| {
            i32::try_from(v).map_err(|_| CudaError::InvalidElementwiseShape {
                detail: format!("softmax_vjp: {name} must fit in i32: {name}={v}"),
            })
        };
        let rows_i = conv("rows", plan.rows)?;
        let cols_i = conv("cols", plan.cols)?;
        let cfg = LaunchConfig {
            grid_dim: ((plan.rows as u32).div_ceil(SOFTMAX_VJP_BLOCK_DIM), 1, 1),
            block_dim: (SOFTMAX_VJP_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        context_cache::with_driver_call(self.ordinal, || {
            launch_three_buffer_resident(
                ThreeBufferLaunch {
                    stream: &self.stream,
                    func: &self.func,
                    lens: [plan.numel; 3],
                    cfg,
                    ints: &[rows_i, cols_i],
                    floats: &[],
                },
                y,
                g,
                dx,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_accepts_valid_shapes() {
        let p = plan_softmax_vjp(4, 10).unwrap();
        assert_eq!(
            p,
            SoftmaxVjpPlan {
                rows: 4,
                cols: 10,
                numel: 40
            }
        );
        let p = plan_softmax_vjp(1, i32::MAX as usize).unwrap();
        assert_eq!(p.numel, i32::MAX as usize);
    }

    #[test]
    fn plan_rejects_empty_overflow_and_i32_limit() {
        assert!(plan_softmax_vjp(0, 3).is_err());
        assert!(plan_softmax_vjp(3, 0).is_err());
        assert!(plan_softmax_vjp(usize::MAX, 2).is_err());
        assert!(plan_softmax_vjp(1, i32::MAX as usize + 1).is_err());
    }

    #[test]
    fn revalidate_rejects_inconsistent_plan() {
        let good = SoftmaxVjpPlan {
            rows: 4,
            cols: 10,
            numel: 40,
        };
        assert!(good.revalidate().is_ok());
        for bad in [
            SoftmaxVjpPlan {
                rows: 4,
                cols: 10,
                numel: 41,
            },
            SoftmaxVjpPlan {
                rows: 0,
                cols: 10,
                numel: 0,
            },
            SoftmaxVjpPlan {
                rows: 4,
                cols: 0,
                numel: 0,
            },
            SoftmaxVjpPlan {
                rows: usize::MAX,
                cols: 2,
                numel: 0,
            },
            SoftmaxVjpPlan {
                rows: 1,
                cols: i32::MAX as usize + 1,
                numel: i32::MAX as usize + 1,
            },
        ] {
            assert!(bad.revalidate().is_err());
        }
    }
}

/// 実機検証（`#[ignore]`）。`CudaSoftmaxVjp`・`SoftmaxVjpPlan` が非公開のため `tests/` からは
/// 到達できず、`pooling.rs` と同じく `#[path]` で子モジュールとして登録する。
#[cfg(test)]
#[path = "softmax_vjp_real_device_tests.rs"]
mod real_device_tests;
