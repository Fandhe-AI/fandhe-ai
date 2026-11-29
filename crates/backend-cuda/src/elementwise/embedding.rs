//! 常駐チェーンの Embedding（forward・backward）の起動 API と driver 前の入口検査（イシュー #4506・
//! 親 #4487。承認記録 `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19、設計
//! `docs/compat-gpu-fit-entry-decision.md` §14・§17）。
//!
//! `ops.rs::CudaBackendOps` の `embedding_forward_device*_tracked`・`embedding_backward_device_tracked`
//! 3 フックから呼ばれる。[`CudaEmbedding::new`] が `kernels_embedding.rs` の 2 カーネルを NVRTC
//! コンパイルして保持し、`launch_*` は呼び出し元が確保・検査済みのデバイス引数へ起動を積むだけで、
//! 同期・H2D・D2H・確保はしない（#1692 のストリーム順序契約。起動エラーは次の同期点の poison／世代検査から観測される）。
//!
//! `elementwise` の**子モジュール**にしているのは、3 本のバッファ（長さが異なる）を取る起動プリミティブ
//! `super::launch_three_buffer_resident`（非公開）を使うため（`cross_entropy.rs` と同じ理由）。
//! 新規の `unsafe` ブロックはここには無い。起動プリミティブの到達カーネルが 2 本増える
//! （`embedding_fwd_f32`・`embedding_bwd_f32`。承認記録 §19）。
//!
//! [`plan_embedding_forward`]・[`plan_embedding_backward`] は driver を呼ぶ前の純関数検査で、CUDA なしで
//! 単体テストできる。plan が `lens`・`ints` の唯一の元になり、寸法とバッファ長の整合を型で守る。
//! 検査順は CPU 部品（`backend-cpu::ops_train_chain_parts::embedding_*_device_core`）に揃える。
//! CPU 部品との意図的な差（承認済み。§19）は、不正な ids を事前の `InvalidArgument` ではなくカーネルの
//! NaN で表すこと（forward は該当行、backward は範囲全体）と、書く要素が 0 の形状で ids を検査しないこと。

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig};
use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

use super::{ThreeBufferLaunch, launch_three_buffer_resident};
use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::kernels_embedding::{self, EMB_BLOCK_DIM};
use crate::memory::{CudaArg, CudaArgMut};
use crate::nvrtc::compile_ptx;

/// [`plan_embedding_forward`] の結果（`ids` は `[m]`、`weight` は `[V, D]`、出力は `[m, D]`）。
///
/// フィールドは非公開で、構築経路は [`plan_embedding_forward`]（検査済み）だけ。`out_numel == m * D`・
/// `weight_numel == V * D`・（空でなければ）全寸法が `i32::MAX` 以下の不変条件を型で守る
/// （`unsafe` 起動の前提）。起動側も [`Self::revalidate`] で再確認する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EmbeddingFwdPlan {
    m: usize,
    vocab: usize,
    dim: usize,
    out_numel: usize,
    weight_numel: usize,
}

impl EmbeddingFwdPlan {
    pub(crate) fn m(&self) -> usize {
        self.m
    }
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }
    pub(crate) fn out_numel(&self) -> usize {
        self.out_numel
    }
    pub(crate) fn weight_numel(&self) -> usize {
        self.weight_numel
    }
    /// 書く要素がない（`m * D == 0`）。起動しない。
    pub(crate) fn is_empty(&self) -> bool {
        self.out_numel == 0
    }

    /// 起動前の不変条件の再検証（空の plan は起動不可）。
    fn revalidate(&self) -> Result<(), CudaError> {
        let ok = self.m > 0
            && self.vocab > 0
            && self.dim > 0
            && self.m.checked_mul(self.dim) == Some(self.out_numel)
            && self.vocab.checked_mul(self.dim) == Some(self.weight_numel)
            && [self.m, self.out_numel, self.weight_numel]
                .iter()
                .all(|&v| v <= i32::MAX as usize);
        if ok {
            Ok(())
        } else {
            Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "embedding forward: plan invariant violated: m={}, V={}, D={}",
                    self.m, self.vocab, self.dim
                ),
            })
        }
    }
}

/// driver 前の forward 形状検査（CPU 部品と同順。device 一致は呼び出し元が先に確かめる）。
pub(crate) fn plan_embedding_forward(
    ids_shape: &[usize],
    weight_shape: &[usize],
    what: &str,
) -> Result<EmbeddingFwdPlan, BackendError> {
    let [vocab, dim] = *weight_shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: weight_shape.len(),
        }));
    };
    let [m] = *ids_shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 1,
            actual: ids_shape.len(),
        }));
    };
    let out_numel = m.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let weight_numel = vocab.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    // 語彙が空で行がある: 形状だけで全 id が範囲外と決まる（D によらない）。起動しない。
    if vocab == 0 && m > 0 {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: ids are given but the vocabulary is empty (V == 0)"
        )));
    }
    if out_numel > 0 {
        check_i32_dims(&[("m", m), ("m*D", out_numel), ("V*D", weight_numel)], what)?;
    }
    Ok(EmbeddingFwdPlan {
        m,
        vocab,
        dim,
        out_numel,
        weight_numel,
    })
}

/// [`plan_embedding_backward`] の結果（`ids` は `[m]`、`g` の論理形は `[m, D]`、grad 範囲は `[V, D]`）。
/// 構築経路と不変条件の守り方は [`EmbeddingFwdPlan`] と同じ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EmbeddingBwdPlan {
    m: usize,
    vocab: usize,
    dim: usize,
    transposed: bool,
    /// `padding_idx`（`None` は -1。`< V` は検査済み）。
    padding: i32,
    /// grad 内の範囲の先頭（`offset + V*D <= grad.numel()` は検査済み）。
    offset: usize,
    /// `V * D`。
    total: usize,
    /// `m * D`。
    g_numel: usize,
}

impl EmbeddingBwdPlan {
    pub(crate) fn m(&self) -> usize {
        self.m
    }
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }
    pub(crate) fn total(&self) -> usize {
        self.total
    }
    pub(crate) fn g_numel(&self) -> usize {
        self.g_numel
    }
    /// 書く要素がない（`V * D == 0`）。
    pub(crate) fn is_noop(&self) -> bool {
        self.total == 0
    }
    /// 行がない（`m == 0`）。範囲を 0 で埋めるだけで起動しない。
    pub(crate) fn needs_zero_fill_only(&self) -> bool {
        self.total > 0 && self.m == 0
    }

    fn revalidate(&self) -> Result<(), CudaError> {
        let ok = self.m > 0
            && self.vocab > 0
            && self.dim > 0
            && self.m.checked_mul(self.dim) == Some(self.g_numel)
            && self.vocab.checked_mul(self.dim) == Some(self.total)
            && [self.m, self.g_numel, self.total]
                .iter()
                .all(|&v| v <= i32::MAX as usize)
            && (self.padding == -1 || (self.padding >= 0 && (self.padding as usize) < self.vocab));
        if ok {
            Ok(())
        } else {
            Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "embedding backward: plan invariant violated: m={}, V={}, D={}, padding={}",
                    self.m, self.vocab, self.dim, self.padding
                ),
            })
        }
    }
}

/// backward の grad 側の入力（`EmbeddingGradTarget` と grad バッファ長）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbeddingBwdTarget {
    pub(crate) offset: usize,
    pub(crate) vocab: usize,
    pub(crate) padding_idx: Option<usize>,
    pub(crate) grad_numel: usize,
}

/// driver 前の backward 形状検査（CPU 部品と同順。layout の写像・device 一致は呼び出し元が行う）。
pub(crate) fn plan_embedding_backward(
    ids_shape: &[usize],
    g_shape: &[usize],
    g_transposed: bool,
    target: EmbeddingBwdTarget,
    what: &str,
) -> Result<EmbeddingBwdPlan, BackendError> {
    let [m] = *ids_shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 1,
            actual: ids_shape.len(),
        }));
    };
    let [g0, g1] = *g_shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g_shape.len(),
        }));
    };
    let (g_rows, dim) = if g_transposed { (g1, g0) } else { (g0, g1) };
    if g_rows != m {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: vec![g_rows, dim],
            rhs: vec![m, dim],
        }));
    }
    let vocab = target.vocab;
    let padding = match target.padding_idx {
        Some(p) if p >= vocab => {
            return Err(BackendError::InvalidArgument(format!(
                "{what}: padding_idx {p} is outside [0, {vocab})"
            )));
        }
        // `p < vocab` だが `i32` に収まらない語彙は下の `i32` 検査で拒否する（空でないとき）。
        Some(p) => i32::try_from(p).unwrap_or(i32::MAX),
        None => -1,
    };
    let total = vocab.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let g_numel = m.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let end = target.offset.checked_add(total).ok_or_else(|| {
        BackendError::InvalidArgument(format!("{what}: grad offset + V*D overflowed usize"))
    })?;
    if end > target.grad_numel {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: grad range [{}, {end}) exceeds the gradient buffer ({})",
            target.offset, target.grad_numel
        )));
    }
    if vocab == 0 && m > 0 {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: ids are given but the vocabulary is empty (V == 0)"
        )));
    }
    if total > 0 && m > 0 {
        check_i32_dims(&[("m", m), ("m*D", g_numel), ("V*D", total)], what)?;
        check_i32_dims(&[("V", vocab)], what)?;
    }
    Ok(EmbeddingBwdPlan {
        m,
        vocab,
        dim,
        transposed: g_transposed,
        padding,
        offset: target.offset,
        total,
        g_numel,
    })
}

fn check_i32_dims(dims: &[(&str, usize)], what: &str) -> Result<(), BackendError> {
    for &(name, v) in dims {
        if v > i32::MAX as usize {
            return Err(BackendError::InvalidArgument(format!(
                "{what}: {name} must fit in i32 (kernel argument type): {name}={v}"
            )));
        }
    }
    Ok(())
}

/// Embedding の 2 カーネル（forward・backward）のコンパイル済みハンドルを保持する。
/// `context_cache::cached_embedding` が context ごとに 1 つ構築し共有する。
pub struct CudaEmbedding {
    stream: Arc<CudaStream>,
    ordinal: usize,
    fwd_f32: CudaFunction,
    bwd_f32: CudaFunction,
}

impl CudaEmbedding {
    /// 2 カーネルを NVRTC コンパイルしてロードする（遅延構築。Embedding を使わない既存ユーザーの
    /// 初期化コストは増えない）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        let arch = device.arch();
        let fwd_ptx = compile_ptx(&kernels_embedding::render_embedding_fwd_f32(), arch)?;
        let bwd_ptx = compile_ptx(&kernels_embedding::render_embedding_bwd_f32(), arch)?;
        let fwd_f32 = device
            .context()
            .load_module(fwd_ptx)?
            .load_function("embedding_fwd_f32")?;
        let bwd_f32 = device
            .context()
            .load_module(bwd_ptx)?
            .load_function("embedding_bwd_f32")?;
        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            fwd_f32,
            bwd_f32,
        })
    }

    /// forward: `out[i, :] = weight[ids[i], :]` を積む（同期しない）。`ids` は `m`、`weight` は `V*D`、
    /// `out` は `m*D` 要素（呼び出し元が [`plan_embedding_forward`] で検査済みの契約。実長は起動
    /// プリミティブも再検査する）。
    pub(crate) fn launch_forward_device_f32(
        &self,
        ids: &CudaArg<'_>,
        weight: &CudaArg<'_>,
        out: &mut CudaArgMut<'_>,
        plan: EmbeddingFwdPlan,
    ) -> Result<(), CudaError> {
        plan.revalidate()?;
        let (m, v, d) = (
            to_i32("m", plan.m)?,
            to_i32("V", plan.vocab)?,
            to_i32("D", plan.dim)?,
        );
        let cfg = LaunchConfig {
            grid_dim: ((plan.out_numel as u32).div_ceil(EMB_BLOCK_DIM), 1, 1),
            block_dim: (EMB_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        context_cache::with_driver_call(self.ordinal, || {
            launch_three_buffer_resident(
                ThreeBufferLaunch {
                    stream: &self.stream,
                    func: &self.fwd_f32,
                    lens: [plan.m, plan.weight_numel, plan.out_numel],
                    cfg,
                    ints: &[m, v, d],
                    floats: &[],
                },
                ids,
                weight,
                out,
            )
        })
    }

    /// backward: grad 範囲 `[V, D]` を上書きする（同期しない）。`ids` は `m`、`g` は `m*D`（格納は
    /// `[m, D]` か `[D, m]`）、`grad` は範囲の `V*D` 要素の部分ビュー。
    pub(crate) fn launch_backward_device_f32(
        &self,
        ids: &CudaArg<'_>,
        g: &CudaArg<'_>,
        grad: &mut CudaArgMut<'_>,
        plan: EmbeddingBwdPlan,
    ) -> Result<(), CudaError> {
        plan.revalidate()?;
        let (m, v, d) = (
            to_i32("m", plan.m)?,
            to_i32("V", plan.vocab)?,
            to_i32("D", plan.dim)?,
        );
        let cfg = LaunchConfig {
            grid_dim: ((plan.total as u32).div_ceil(EMB_BLOCK_DIM), 1, 1),
            block_dim: (EMB_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        context_cache::with_driver_call(self.ordinal, || {
            launch_three_buffer_resident(
                ThreeBufferLaunch {
                    stream: &self.stream,
                    func: &self.bwd_f32,
                    lens: [plan.m, plan.g_numel, plan.total],
                    cfg,
                    ints: &[m, v, d, i32::from(plan.transposed), plan.padding],
                    floats: &[],
                },
                ids,
                g,
                grad,
            )
        })
    }
}

fn to_i32(name: &str, v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError::InvalidElementwiseShape {
        detail: format!("embedding: {name} must fit in i32: {name}={v}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bwd_target(
        offset: usize,
        vocab: usize,
        padding_idx: Option<usize>,
        grad_numel: usize,
    ) -> EmbeddingBwdTarget {
        EmbeddingBwdTarget {
            offset,
            vocab,
            padding_idx,
            grad_numel,
        }
    }

    #[test]
    fn forward_plan_accepts_valid_and_empty_shapes() {
        let p = plan_embedding_forward(&[5], &[10, 4], "t").unwrap();
        assert_eq!(
            p,
            EmbeddingFwdPlan {
                m: 5,
                vocab: 10,
                dim: 4,
                out_numel: 20,
                weight_numel: 40
            }
        );
        assert!(p.revalidate().is_ok());
        // 書く要素なし: 起動しないので plan は作れるが revalidate は拒否する。
        for (ids, w) in [([0usize], [3usize, 4]), ([5], [3, 0]), ([0], [0, 4])] {
            let e = plan_embedding_forward(&ids, &w, "t").unwrap();
            assert!(e.is_empty());
            assert!(e.revalidate().is_err());
        }
    }

    #[test]
    fn forward_plan_rejects_rank_overflow_and_empty_vocab() {
        assert!(matches!(
            plan_embedding_forward(&[3], &[4], "t"),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: 1
            }))
        ));
        assert!(matches!(
            plan_embedding_forward(&[3, 1], &[4, 2], "t"),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 1,
                actual: 2
            }))
        ));
        assert!(matches!(
            plan_embedding_forward(&[usize::MAX], &[4, 2], "t"),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // V == 0 で行がある: D によらず InvalidArgument。
        for d in [0usize, 3] {
            assert!(matches!(
                plan_embedding_forward(&[2], &[0, d], "t"),
                Err(BackendError::InvalidArgument(_))
            ));
        }
        // i32 上限。
        assert!(matches!(
            plan_embedding_forward(&[1], &[1, i32::MAX as usize + 1], "t"),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(plan_embedding_forward(&[1], &[1, i32::MAX as usize], "t").is_ok());
    }

    #[test]
    fn backward_plan_accepts_valid_shapes() {
        let p = plan_embedding_backward(&[5], &[5, 4], false, bwd_target(8, 10, Some(2), 48), "t")
            .unwrap();
        assert_eq!(p.total(), 40);
        assert_eq!(p.g_numel(), 20);
        assert_eq!(p.offset(), 8);
        assert!(p.revalidate().is_ok());
        let t =
            plan_embedding_backward(&[5], &[4, 5], true, bwd_target(0, 10, None, 40), "t").unwrap();
        assert!(t.revalidate().is_ok());
        // m == 0: 範囲を 0 で埋めるだけ。
        let z = plan_embedding_backward(&[0], &[0, 4], false, bwd_target(0, 10, None, 40), "t")
            .unwrap();
        assert!(z.needs_zero_fill_only());
        // V*D == 0: 何も書かない。
        let n =
            plan_embedding_backward(&[3], &[3, 0], false, bwd_target(0, 10, None, 0), "t").unwrap();
        assert!(n.is_noop());
    }

    #[test]
    fn backward_plan_rejects_bad_inputs_before_any_write() {
        let ok = bwd_target(0, 10, None, 40);
        assert!(matches!(
            plan_embedding_backward(&[5, 1], &[5, 4], false, ok, "t"),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 1,
                ..
            }))
        ));
        assert!(matches!(
            plan_embedding_backward(&[5], &[5], false, ok, "t"),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                ..
            }))
        ));
        assert!(matches!(
            plan_embedding_backward(&[5], &[6, 4], false, ok, "t"),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        // padding_idx >= V。
        assert!(matches!(
            plan_embedding_backward(&[5], &[5, 4], false, bwd_target(0, 10, Some(10), 40), "t"),
            Err(BackendError::InvalidArgument(_))
        ));
        // 範囲外・offset の overflow。
        assert!(matches!(
            plan_embedding_backward(&[5], &[5, 4], false, bwd_target(1, 10, None, 40), "t"),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan_embedding_backward(
                &[5],
                &[5, 4],
                false,
                bwd_target(usize::MAX, 10, None, 40),
                "t"
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        // V == 0 で行がある。
        assert!(matches!(
            plan_embedding_backward(&[2], &[2, 3], false, bwd_target(0, 0, None, 0), "t"),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    #[test]
    fn revalidate_rejects_inconsistent_plans() {
        let good = plan_embedding_forward(&[5], &[10, 4], "t").unwrap();
        for bad in [
            EmbeddingFwdPlan {
                out_numel: 21,
                ..good
            },
            EmbeddingFwdPlan {
                weight_numel: 41,
                ..good
            },
            EmbeddingFwdPlan { m: 0, ..good },
        ] {
            assert!(bad.revalidate().is_err());
        }
        let goodb =
            plan_embedding_backward(&[5], &[5, 4], false, bwd_target(0, 10, Some(3), 40), "t")
                .unwrap();
        for bad in [
            EmbeddingBwdPlan { total: 41, ..goodb },
            EmbeddingBwdPlan {
                g_numel: 19,
                ..goodb
            },
            EmbeddingBwdPlan {
                padding: 10,
                ..goodb
            },
            EmbeddingBwdPlan {
                padding: -2,
                ..goodb
            },
        ] {
            assert!(bad.revalidate().is_err());
        }
    }
}

/// カーネルの演算（`kernels_embedding.rs`）を逐語で Rust に写したホストモデルと、CPU 部品
/// （`backend-cpu` の `embedding_*_device_tracked`）との bit 比較。GPU 不要で CI で走る。カーネルの契約
/// （行コピー・f64 逐次加算・padding・不正 id の NaN 範囲）の固定と、CPU 部品との整合の確認が目的。
#[cfg(test)]
mod host_model_tests {
    use fandhe_ai_backend_cpu::CpuBackendOps;
    use fandhe_ai_tensor_core::{
        BackendOps, DeviceBuffer, DeviceBufferView, DeviceMatrixLayout, DispatchFailureCell,
        EmbeddingGradTarget, Tensor,
    };

    fn decode(f: f32, v: i32) -> i32 {
        if !(0.0..2_147_483_648.0).contains(&f) || f.floor() != f {
            return -1;
        }
        let t = f as i32;
        if t < v { t } else { -1 }
    }

    fn model_forward(ids: &[f32], weight: &[f32], v: i32, d: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(ids.len() * d);
        for &f in ids {
            let t = decode(f, v);
            for k in 0..d {
                out.push(if t < 0 {
                    f32::NAN
                } else {
                    weight[t as usize * d + k]
                });
            }
        }
        out
    }

    fn model_backward(
        ids: &[f32],
        g: &[f32],
        (v, d): (usize, usize),
        transposed: bool,
        padding: i32,
    ) -> Vec<f32> {
        let m = ids.len();
        let mut out = vec![0.0f32; v * d];
        for (idx, o) in out.iter_mut().enumerate() {
            let (row, col) = (idx / d, idx % d);
            let mut acc = 0.0f64;
            let mut bad = false;
            for (i, &f) in ids.iter().enumerate() {
                let t = decode(f, v as i32);
                if t < 0 {
                    bad = true;
                    break;
                }
                if t as usize == row {
                    let gv = if transposed {
                        g[col * m + i]
                    } else {
                        g[i * d + col]
                    };
                    acc += f64::from(gv);
                }
            }
            *o = if bad {
                f32::NAN
            } else if row as i32 == padding {
                0.0
            } else {
                acc as f32
            };
        }
        out
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// 一般乱数に、-0.0・NaN・±inf・非正規化数・相殺列を混ぜる。
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let specials = [
            -0.0f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e-40,
            16_777_216.0,
            -16_777_216.0,
            1.0,
        ];
        (0..n)
            .map(|i| {
                let r = lcg(&mut s);
                if r.is_multiple_of(11) {
                    specials[(r as usize / 11) % specials.len()]
                } else {
                    ((r % 20_001) as f32 - 10_000.0) * 1.0e-3 + i as f32 * 1.0e-6
                }
            })
            .collect()
    }

    fn up(ops: &CpuBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
        ops.memory_ops()
            .unwrap()
            .upload(&Tensor::new(data.to_vec(), shape).unwrap())
            .unwrap()
    }

    fn down(ops: &CpuBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
        ops.memory_ops()
            .unwrap()
            .download(b)
            .unwrap()
            .as_slice()
            .unwrap()
            .to_vec()
    }

    fn same(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: len");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if y.is_nan() {
                assert!(x.is_nan(), "{what}[{i}]: expected NaN, got {x}");
            } else {
                assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: {x} vs {y}");
            }
        }
    }

    fn ids_for(m: usize, v: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..m)
            .map(|i| {
                // 重複を多く作る（語彙より少し狭い範囲）。先頭と末尾の行も必ず含める。
                match i {
                    0 => 0.0,
                    1 => (v - 1) as f32,
                    _ => (lcg(&mut s) as usize % v) as f32,
                }
            })
            .collect()
    }

    #[test]
    fn forward_model_matches_cpu_part_bitwise() {
        let cpu = CpuBackendOps::new();
        let token = DispatchFailureCell::default();
        for &(m, v, d) in &[
            (7usize, 5usize, 3usize),
            (33, 300, 37),
            (4, 1, 1),
            (2, 9, 8),
        ] {
            let ids = ids_for(m, v, 1 + m as u64);
            let w = values(v * d, 7 + v as u64);
            let (ib, wb) = (up(&cpu, &ids, &[m]), up(&cpu, &w, &[v, d]));
            let (ids_shape, w_shape) = ([m], [v, d]);
            let iv = DeviceBufferView::new(&ib, 0, &ids_shape).unwrap();
            let wv = DeviceBufferView::new(&wb, 0, &w_shape).unwrap();
            let got = cpu
                .embedding_forward_device_tracked(iv, wv, &token)
                .unwrap();
            same(
                &model_forward(&ids, &w, v as i32, d),
                &down(&cpu, &got),
                &format!("fwd m={m} V={v} D={d}"),
            );
        }
    }

    #[test]
    fn backward_model_matches_cpu_part_bitwise() {
        let cpu = CpuBackendOps::new();
        let token = DispatchFailureCell::default();
        for &(m, v, d, transposed, padding) in &[
            (7usize, 5usize, 3usize, false, None),
            (7, 5, 3, true, Some(2usize)),
            (33, 300, 37, false, Some(0)),
            (33, 300, 37, true, None),
            (40, 4, 6, false, Some(3)),
            (1, 1, 1, false, None),
        ] {
            let ids = ids_for(m, v, 3 + m as u64);
            let g = values(m * d, 11 + d as u64);
            let g_shape = if transposed { [d, m] } else { [m, d] };
            let layout = if transposed {
                DeviceMatrixLayout::Transposed
            } else {
                DeviceMatrixLayout::RowMajor
            };
            let offset = 5usize;
            let sentinel = 123.5f32;
            let mut grad_host = vec![sentinel; offset + v * d + 4];
            let mut grad = up(&cpu, &grad_host, &[offset + v * d + 4]);
            let (ib, gb) = (up(&cpu, &ids, &[m]), up(&cpu, &g, &g_shape));
            let ids_shape = [m];
            let iv = DeviceBufferView::new(&ib, 0, &ids_shape).unwrap();
            let gv = DeviceBufferView::new(&gb, 0, &g_shape).unwrap();
            let target = EmbeddingGradTarget {
                offset,
                num_embeddings: v,
                padding_idx: padding,
            };
            cpu.embedding_backward_device_tracked(iv, gv, layout, target, &mut grad, &token)
                .unwrap();
            let got = down(&cpu, &grad);
            let want = model_backward(
                &ids,
                &g,
                (v, d),
                transposed,
                padding.map_or(-1, |p| p as i32),
            );
            same(
                &got[offset..offset + v * d],
                &want,
                &format!("bwd m={m} V={v} D={d} tr={transposed} pad={padding:?}"),
            );
            // 範囲の外は触らない（モデルも範囲外を書かない）。
            grad_host.splice(offset..offset + v * d, want);
            same(&got, &grad_host, "grad outside the range is untouched");
        }
    }

    #[test]
    fn model_invalid_ids_become_nan_rows_and_nan_range() {
        let w: Vec<f32> = (0..12).map(|x| x as f32).collect();
        for bad in [f32::NAN, 1.5, -1.0, 4.0, f32::INFINITY, 4_294_967_296.0] {
            let ids = [1.0, bad, 3.0];
            let out = model_forward(&ids, &w, 4, 3);
            assert!(out[..3].iter().all(|x| !x.is_nan()));
            assert!(out[3..6].iter().all(|x| x.is_nan()), "bad id {bad}");
            assert!(out[6..].iter().all(|x| !x.is_nan()));
            let g = vec![1.0f32; 9];
            let grad = model_backward(&ids, &g, (4, 3), false, 0);
            assert!(
                grad.iter().all(|x| x.is_nan()),
                "全範囲 NaN（padding 行も）: {bad}"
            );
        }
    }

    #[test]
    fn model_is_sensitive_to_a_single_element_change() {
        let ids = [0.0f32, 2.0, 2.0];
        let mut g = vec![0.5f32; 9];
        let base = model_backward(&ids, &g, (3, 3), false, -1);
        g[7] += f32::EPSILON;
        let changed = model_backward(&ids, &g, (3, 3), false, -1);
        assert_ne!(base, changed);
    }
}
