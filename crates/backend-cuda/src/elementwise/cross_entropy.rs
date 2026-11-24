//! 常駐チェーンの CrossEntropy（mean）の起動 API と driver 前の入口検査（イシュー #4364・親 #4363。
//! 決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§10、設計 `docs/train-step-resident-parts-design.md` §3）。
//!
//! `ops.rs::CudaBackendOps` の `cross_entropy_loss*_device*_tracked` 4 フックから呼ばれる。
//! [`CudaCrossEntropy::new`] が `kernels_cross_entropy.rs` の 2 カーネルを NVRTC コンパイルして保持し、
//! `launch_*` は呼び出し元が確保・検査済みのデバイス引数へ起動を積むだけで、同期・H2D・D2H・確保は
//! しない（#1692 のストリーム順序契約。起動エラーは次の同期点の poison／世代検査から観測される）。
//!
//! `elementwise` の**子モジュール**にしているのは、3 本のバッファ（長さが異なる）を取る起動プリミティブ
//! `super::launch_three_buffer_resident`（非公開）を使うため。`pub(crate)` に広げると、検査できない
//! 「カーネルのシグネチャ一致」前提の到達範囲が増えるので、子モジュール経由に限っている。新規の
//! `unsafe` ブロックはここには無い。
//!
//! [`plan_cross_entropy`] は driver を呼ぶ前の純関数検査（shape・要素数・`i32` 上限）で、CUDA なしで
//! 単体テストできる。順序は CPU 部品 `ce_inputs` と同じ（rank → targets shape → 空形状 → checked_mul →
//! `i32::MAX`）。空形状は確保版・`_into` 版のどちらでも `Unsupported`（MSE の「確保版が 0.0 を返す」
//! 挙動は写さない）。

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig};
use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

use super::{ThreeBufferLaunch, launch_three_buffer_resident};
use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::kernels_cross_entropy::{self, CE_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut};
use crate::nvrtc::compile_ptx;

/// [`plan_cross_entropy`] の結果（`logits` は `[m, c]`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
///
/// フィールドは非公開で、構築経路は [`plan_cross_entropy`]（検査済み）だけ。`numel == m * c`・
/// 非 0・`i32::MAX` 以下の不変条件を型で守る（`unsafe` 起動の前提）。起動側も [`Self::revalidate`] で再確認する。
pub(crate) struct CrossEntropyPlan {
    m: usize,
    c: usize,
    /// `m * c`（`checked_mul` 済みで `i32::MAX` 以下）。
    numel: usize,
}

impl CrossEntropyPlan {
    pub(crate) fn m(&self) -> usize {
        self.m
    }
    pub(crate) fn numel(&self) -> usize {
        self.numel
    }

    /// 不変条件（`m, c > 0`・`m * c == numel <= i32::MAX`）の再検証。違反は起動せずエラー。
    fn revalidate(&self) -> Result<(), CudaError> {
        let ok = self.m > 0
            && self.c > 0
            && self.m.checked_mul(self.c) == Some(self.numel)
            && self.numel <= i32::MAX as usize;
        if ok {
            Ok(())
        } else {
            Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "cross_entropy: plan invariant violated: m={}, C={}, numel={}",
                    self.m, self.c, self.numel
                ),
            })
        }
    }
}

/// driver 前の shape 検査（CPU `ce_inputs` と同順。device 一致は呼び出し元が先に確かめる）。
pub(crate) fn plan_cross_entropy(
    logits_shape: &[usize],
    targets_shape: &[usize],
    what: &str,
) -> Result<CrossEntropyPlan, BackendError> {
    if logits_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: logits_shape.len(),
        }));
    }
    let (m, c) = (logits_shape[0], logits_shape[1]);
    if targets_shape != [m] {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: targets_shape.to_vec(),
            rhs: vec![m],
        }));
    }
    if m == 0 || c == 0 {
        return Err(BackendError::Unsupported(format!(
            "{what}: empty shape (m == 0 or C == 0) is out of scope for both the allocating and \
             the _into entry points of CrossEntropy"
        )));
    }
    let numel = m.checked_mul(c).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    if numel > i32::MAX as usize {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: m * C must fit in i32 (kernel argument type): m={m}, C={c}"
        )));
    }
    Ok(CrossEntropyPlan { m, c, numel })
}

/// CE の 2 カーネル（forward・backward）のコンパイル済みハンドルを保持する。
/// `context_cache::cached_cross_entropy` が context ごとに 1 つ構築し共有する。
pub struct CudaCrossEntropy {
    stream: Arc<CudaStream>,
    ordinal: usize,
    loss_f32: CudaFunction,
    backward_f32: CudaFunction,
}

impl CudaCrossEntropy {
    /// 2 カーネルを NVRTC コンパイルしてロードする（遅延構築。CE を使わない既存ユーザーの
    /// 初期化コストは増えない）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();
        let loss_ptx = compile_ptx(&kernels_cross_entropy::render_ce_loss_f32(), arch)?;
        let backward_ptx =
            compile_ptx(&kernels_cross_entropy::render_ce_loss_backward_f32(), arch)?;
        let loss_f32 = device
            .context()
            .load_module(loss_ptx)?
            .load_function("ce_loss_f32")?;
        let backward_f32 = device
            .context()
            .load_module(backward_ptx)?
            .load_function("ce_loss_backward_f32")?;
        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            loss_f32,
            backward_f32,
        })
    }

    /// forward: `out[0] = mean_s(lse_s − logits[s, t_s])` を積む（同期しない）。
    /// `logits` は `m*c` 要素、`targets` は `m` 要素、`out` は 1 要素（呼び出し元が
    /// [`plan_cross_entropy`] で検査済みの契約。実長は起動プリミティブも再検査する）。
    pub(crate) fn launch_loss_device_f32(
        &self,
        logits: &CudaArg<'_>,
        targets: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        plan: CrossEntropyPlan,
    ) -> Result<(), CudaError> {
        plan.revalidate()?;
        let (m, c) = to_i32_pair(plan)?;
        // 1 ブロックのみ（行順の逐次加算を CPU 参照と一致させるため。冒頭の既知の制約）。
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (CE_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        context_cache::with_driver_call(self.ordinal, || {
            launch_three_buffer_resident(
                ThreeBufferLaunch {
                    stream: &self.stream,
                    func: &self.loss_f32,
                    lens: [plan.numel, plan.m, 1],
                    cfg,
                    ints: &[m, c],
                    floats: &[],
                },
                logits,
                targets,
                out,
            )
        })
    }

    /// backward: `dlogits = (softmax(logits) − onehot(t)) · scale` を積む（同期しない）。
    /// `dlogits` は `m*c` 要素。
    pub(crate) fn launch_backward_device_f32(
        &self,
        logits: &CudaArg<'_>,
        targets: &CudaArg<'_>,
        dlogits: &mut CudaArgMut<'_>,
        plan: CrossEntropyPlan,
        scale: f32,
    ) -> Result<(), CudaError> {
        plan.revalidate()?;
        let (m, c) = to_i32_pair(plan)?;
        let cfg = LaunchConfig {
            grid_dim: ((plan.m as u32).div_ceil(CE_BLOCK_DIM), 1, 1),
            block_dim: (CE_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        context_cache::with_driver_call(self.ordinal, || {
            launch_three_buffer_resident(
                ThreeBufferLaunch {
                    stream: &self.stream,
                    func: &self.backward_f32,
                    lens: [plan.numel, plan.m, plan.numel],
                    cfg,
                    ints: &[m, c],
                    floats: &[scale],
                },
                logits,
                targets,
                dlogits,
            )
        })
    }
}

fn to_i32_pair(plan: CrossEntropyPlan) -> Result<(i32, i32), CudaError> {
    let conv = |name: &str, v: usize| {
        i32::try_from(v).map_err(|_| CudaError::InvalidElementwiseShape {
            detail: format!("cross_entropy: {name} must fit in i32: {name}={v}"),
        })
    };
    Ok((conv("m", plan.m)?, conv("C", plan.c)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_accepts_valid_shapes() {
        let p = plan_cross_entropy(&[4, 10], &[4], "t").unwrap();
        assert_eq!(
            p,
            CrossEntropyPlan {
                m: 4,
                c: 10,
                numel: 40
            }
        );
    }

    #[test]
    fn revalidate_rejects_inconsistent_plan() {
        let good = CrossEntropyPlan {
            m: 4,
            c: 10,
            numel: 40,
        };
        assert!(good.revalidate().is_ok());
        for bad in [
            CrossEntropyPlan {
                m: 4,
                c: 10,
                numel: 41,
            },
            CrossEntropyPlan {
                m: 0,
                c: 10,
                numel: 0,
            },
            CrossEntropyPlan {
                m: usize::MAX,
                c: 2,
                numel: 0,
            },
            // 32 ビット `usize` でも表せる `i32::MAX` 超（積が収まり上限だけを超える）。
            CrossEntropyPlan {
                m: 1,
                c: i32::MAX as usize + 1,
                numel: i32::MAX as usize + 1,
            },
        ] {
            assert!(bad.revalidate().is_err());
        }
    }

    #[test]
    fn plan_rejects_rank_and_targets_shape() {
        assert!(matches!(
            plan_cross_entropy(&[4], &[4], "t"),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: 1
            }))
        ));
        assert!(matches!(
            plan_cross_entropy(&[4, 3], &[5], "t"),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        assert!(matches!(
            plan_cross_entropy(&[4, 3], &[4, 1], "t"),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
    }

    #[test]
    fn plan_rejects_empty_as_unsupported() {
        for shape in [[0usize, 3], [3, 0]] {
            let t = [shape[0]];
            assert!(matches!(
                plan_cross_entropy(&shape, &t, "t"),
                Err(BackendError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn plan_rejects_overflow_and_i32_limit() {
        assert!(matches!(
            plan_cross_entropy(&[usize::MAX, 2], &[usize::MAX], "t"),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // 積が `usize` に収まり上限だけを超える形状。ポインター幅（32／64 ビット）によらず
        // `i32::MAX` 超の分岐（`InvalidArgument`）を通る（`1 << 32` 相当の積は 32 ビットで溢れる）。
        assert!(matches!(
            plan_cross_entropy(&[1, i32::MAX as usize + 1], &[1], "t"),
            Err(BackendError::InvalidArgument(_))
        ));
        // i32::MAX ちょうどは通る。
        let p = plan_cross_entropy(&[1, i32::MAX as usize], &[1], "t").unwrap();
        assert_eq!(p.numel, i32::MAX as usize);
    }
}
