//! 常駐チェーンの MultiheadAttention forward の CPU 部品（イシュー #4389。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 役割と呼び出し文脈
//! `autodiff` の常駐チェーン forward（`ResidentChainLayer::MultiheadAttention`）が
//! `BackendOps::multihead_attention_forward_device_tracked` 越しに呼ぶ。`ops.rs` の
//! `impl BackendOps for CpuBackendOps` から委譲される。CPU の「デバイス」はホストメモリそのものなので、
//! デバイスバッファのスライスから `Tensor` を組み、Tape 経路
//! （`autodiff::nn::attention::MultiheadAttentionVars::forward` の `project`／`split_heads`／
//! `sdpa_compose`）が CPU で実際に呼ぶ `CpuBackendOps` の関数（`gemm`・`add`・`mul`・
//! `gemm_batched`・`softmax`）を**同じ順で**呼ぶ。式を写し直さず関数そのものを共有することで、
//! bit 一致を構造で保つ（FMA 契約・tolerance は不変）。
//!
//! # 範囲
//! self-attention（q = k = v = input）・`batch_first = true`・マスクなし・非 causal・
//! kdim = vdim = E。中間値は返さない（backward は #4390）。
//!
//! # 境界検査（REQ-8・OWASP A03）
//! 形状・head 数・bias の all-or-none・要素数の積（`checked_mul`）はすべて計算より前に検査し、
//! 不一致は型付きエラーで返す（panic しない・何も書かない）。新しい `unsafe` はない。

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{BackendOps, MhaForwardDeviceParams, ShapeError, Tensor};

use super::CpuBackendOps;
use super::train_chain_parts::{
    buffer_slice, check_cpu_handle, invalid, shape_mismatch, view_slice, wrap,
};
use crate::memory::CpuBufferHandle;

fn checked_prod(dims: &[usize]) -> Result<usize, BackendError> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))
}

fn to_tensor(data: &[f32], shape: &[usize]) -> Result<Tensor<f32>, BackendError> {
    Tensor::new(data.to_vec(), shape).map_err(BackendError::ShapeMismatch)
}

/// 1 本の射影（weight `[E, E]`・bias `[E]`）の検査結果。
struct Proj {
    w: Tensor<f32>,
    b: Option<Tensor<f32>>,
}

fn check_proj(
    weight: &DeviceBufferView<'_>,
    bias: Option<&DeviceBufferView<'_>>,
    e: usize,
) -> Result<Proj, BackendError> {
    if weight.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(weight)?;
    if weight.shape() != [e, e] {
        return Err(shape_mismatch(weight.shape(), &[e, e]));
    }
    let w = to_tensor(view_slice(weight)?, &[e, e])?;
    let b = match bias {
        Some(b) => {
            if b.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            check_cpu_handle(b)?;
            if b.shape() != [e] {
                return Err(shape_mismatch(b.shape(), &[e]));
            }
            Some(to_tensor(view_slice(b)?, &[e])?)
        }
        None => None,
    };
    Ok(Proj { w, b })
}

/// `project`（Tape 経路）と同じ手順: `[B*L, E]` へ reshape → `gemm` → bias の `add` → `[B, L, E]`。
fn project(
    ops: &CpuBackendOps,
    x: &Tensor<f32>,
    p: &Proj,
    b: usize,
    l: usize,
    e: usize,
) -> Result<Tensor<f32>, BackendError> {
    let bl = b.checked_mul(l).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let x_flat = x.reshape(&[bl, e]).map_err(BackendError::ShapeMismatch)?;
    let mut y = ops.gemm(&x_flat, &p.w)?;
    if let Some(bias) = p.b.as_ref() {
        y = ops.add(&y, bias)?;
    }
    y.reshape(&[b, l, e]).map_err(BackendError::ShapeMismatch)
}

/// `split_heads`（Tape 経路）と同じ: `[B, L, E]` → `[B, L, H, Dh]` → permute `[B, H, L, Dh]`。
fn split_heads(
    x: &Tensor<f32>,
    b: usize,
    l: usize,
    h: usize,
    dh: usize,
) -> Result<Tensor<f32>, BackendError> {
    x.reshape(&[b, l, h, dh])
        .map_err(BackendError::ShapeMismatch)?
        .permute(&[0, 2, 1, 3])
        .map_err(BackendError::ShapeMismatch)
}

/// `multihead_attention_forward_device_tracked` の本体。
pub(super) fn multihead_attention_forward_device_core(
    input: &DeviceBuffer<f32>,
    params: &MhaForwardDeviceParams<'_>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    if input.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    input
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let in_shape = input.shape();
    if in_shape.len() != 3 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 3,
            actual: in_shape.len(),
        }));
    }
    let (b, l, e) = (in_shape[0], in_shape[1], in_shape[2]);
    let h = params.num_heads;
    if h == 0 || e == 0 || !e.is_multiple_of(h) {
        return Err(invalid(format!(
            "multihead_attention_forward_device: embed_dim {e} must be a positive multiple of \
             num_heads {h}"
        )));
    }
    let dh = e / h;
    // bias は 4 つとも有るか 4 つとも無い（`MultiheadAttentionVars::new` と同じ契約）。
    let biases = [
        params.q_bias.is_some(),
        params.k_bias.is_some(),
        params.v_bias.is_some(),
        params.out_bias.is_some(),
    ];
    if biases.iter().any(|&x| x) != biases.iter().all(|&x| x) {
        return Err(invalid(
            "multihead_attention_forward_device: biases must be all present or all absent"
                .to_string(),
        ));
    }
    // 要素数の積はすべて checked で先に確かめる（scores は B*H*L*L）。
    let io_numel = checked_prod(&[b, l, e])?;
    let _scores_numel = checked_prod(&[b, h, l, l])?;
    checked_prod(&[b, l])?;
    if io_numel == 0 {
        return Err(BackendError::Unsupported(
            "multihead_attention_forward_device: empty/degenerate shape is left to the allocating \
             path"
                .to_string(),
        ));
    }
    let q = check_proj(&params.q_weight, params.q_bias.as_ref(), e)?;
    let k = check_proj(&params.k_weight, params.k_bias.as_ref(), e)?;
    let v = check_proj(&params.v_weight, params.v_bias.as_ref(), e)?;
    let o = check_proj(&params.out_weight, params.out_bias.as_ref(), e)?;

    let ops = CpuBackendOps;
    let x = to_tensor(buffer_slice(input)?, in_shape)?;

    let q_proj = project(&ops, &x, &q, b, l, e)?;
    let k_proj = project(&ops, &x, &k, b, l, e)?;
    let v_proj = project(&ops, &x, &v, b, l, e)?;
    let q_heads = split_heads(&q_proj, b, l, h, dh)?;
    let k_heads = split_heads(&k_proj, b, l, h, dh)?;
    let v_heads = split_heads(&v_proj, b, l, h, dh)?;

    // `sdpa_compose` と同じ: scale を q 側へ先に掛け → k^T との gemm_batched → 最終軸 softmax →
    // v との gemm_batched。scale の式は `forward_with_key_padding_mask` から逐語で写す。
    let scale = 1.0f32 / (dh as f32).sqrt();
    let q_scaled = ops.mul(&q_heads, &Tensor::scalar(scale))?;
    let k_t = k_heads
        .transpose(2, 3)
        .map_err(BackendError::ShapeMismatch)?;
    let scores = ops.gemm_batched(&q_scaled, &k_t)?;
    let weights = ops.softmax(&scores, 3)?;
    let attn = ops.gemm_batched(&weights, &v_heads)?;

    let merged = attn
        .permute(&[0, 2, 1, 3])
        .map_err(BackendError::ShapeMismatch)?
        .contiguous()
        .reshape(&[b, l, e])
        .map_err(BackendError::ShapeMismatch)?;
    let out = project(&ops, &merged, &o, b, l, e)?.contiguous();
    let data = out.as_slice().ok_or_else(|| {
        invalid("multihead_attention_forward_device: result is not contiguous".to_string())
    })?;
    if out.shape() != in_shape || data.len() != io_numel {
        return Err(shape_mismatch(out.shape(), in_shape));
    }
    wrap(data.to_vec(), in_shape.to_vec())
}
