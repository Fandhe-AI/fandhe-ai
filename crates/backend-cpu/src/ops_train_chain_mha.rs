//! 常駐チェーンの MultiheadAttention の forward（イシュー #4389）と backward（イシュー #4390）の CPU 部品。
//! 決定記録 `docs/compat-gpu-fit-entry-decision.md` §17。
//!
//! # 役割と呼び出し文脈
//! `autodiff` の常駐チェーン forward（`ResidentChainLayer::MultiheadAttention`）が
//! `BackendOps::multihead_attention_forward_device_tracked` 越しに、学習チェーン
//! （`ResidentChainNode::MultiheadAttention`）の backward が
//! `BackendOps::multihead_attention_backward_device_tracked` 越しに呼ぶ。`ops.rs` の
//! `impl BackendOps for CpuBackendOps` から委譲される。CPU の「デバイス」はホストメモリそのものなので、
//! デバイスバッファのスライスから `Tensor` を組み、Tape 経路
//! （`autodiff::nn::attention::MultiheadAttentionVars::forward` の `project`／`split_heads`／
//! `sdpa_compose`）が CPU で実際に呼ぶ `CpuBackendOps` の関数（`gemm`・`add`・`mul`・
//! `gemm_batched`・`softmax`）を**同じ順で**呼ぶ。式を写し直さず関数そのものを共有することで、
//! bit 一致を構造で保つ（FMA 契約・tolerance は不変）。
//!
//! # 範囲
//! self-attention（q = k = v = input）・`batch_first = true`・マスクなし・非 causal・
//! kdim = vdim = E。forward は中間値を返さないので、backward は forward と同じ関数・同じ順で
//! 中間値（head・softmax の重み・merge 後の値）を再計算してから Tape の VJP を逆順に再生する。
//!
//! # backward の bit 一致の構造（#4390）
//! Tape（`autodiff::grad::vjp`）が各ノードで呼ぶ関数を、同じ引数・同じ順で呼ぶ: 2 次元 matmul は
//! `gemm_fp32_strict`（`dA = g·Bᵀ`・`dB = Aᵀ·g`）、rank 4 の matmul は `gemm_batched_fp32_strict`
//! （末尾 2 軸の転置 view。broadcast なしのバッチ軸縮約は恒等）、softmax は `tensor-core` の
//! `attention_grad_ref::softmax_vjp_rows`（Tape の `softmax_vjp_along` と同じ核）、bias 勾配は
//! `grad_reduce_ref::bias_grad_rows_f64`（`Op::Add` の bias パターンと同じ核）、scale の `mul` は
//! `ops.mul`。`dx` は Tape が x の 3 本の reshape ノードを生成の逆順（v → k → q）に累積する順
//! `((dv + dk) + dq)` で加える。
//!
//! # 境界検査（REQ-8・OWASP A03）
//! 形状・head 数・bias の all-or-none・要素数の積（`checked_mul`）はすべて計算より前に検査し、
//! 不一致は型付きエラーで返す（panic しない・何も書かない）。backward は加えて勾配バッファの offset の
//! 範囲・重なりも書き込み前に検査し、8 本の勾配は全部計算し終えてからまとめて書く（all-or-nothing）。
//! 新しい `unsafe` はない。

use fandhe_ai_tensor_core::attention_grad_ref::softmax_vjp_rows;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::grad_reduce_ref::bias_grad_rows_f64;
use fandhe_ai_tensor_core::{
    BackendOps, MhaBackwardGradOffsets, MhaForwardDeviceParams, ShapeError, Tensor,
};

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

/// 検査済みの入力・形状・4 本の射影（forward と backward が共有する前処理）。
struct Checked {
    b: usize,
    l: usize,
    e: usize,
    h: usize,
    dh: usize,
    io_numel: usize,
    in_shape: Vec<usize>,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    x: Tensor<f32>,
}

/// 形状・head 数・bias の all-or-none・要素数の積・各射影のデバイスと形状を検査し、入力を `Tensor` へ
/// 取り出す。`name` はエラー文言の接頭辞。何も書かない（読み取りのみ）。
fn check_and_load(
    name: &str,
    input: &DeviceBuffer<f32>,
    params: &MhaForwardDeviceParams<'_>,
) -> Result<Checked, BackendError> {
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
            "{name}: embed_dim {e} must be a positive multiple of num_heads {h}"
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
        return Err(invalid(format!(
            "{name}: biases must be all present or all absent"
        )));
    }
    // 要素数の積はすべて checked で先に確かめる（scores は B*H*L*L）。
    let io_numel = checked_prod(&[b, l, e])?;
    let _scores_numel = checked_prod(&[b, h, l, l])?;
    checked_prod(&[b, l])?;
    if io_numel == 0 {
        return Err(BackendError::Unsupported(format!(
            "{name}: empty/degenerate shape is left to the allocating path"
        )));
    }
    let q = check_proj(&params.q_weight, params.q_bias.as_ref(), e)?;
    let k = check_proj(&params.k_weight, params.k_bias.as_ref(), e)?;
    let v = check_proj(&params.v_weight, params.v_bias.as_ref(), e)?;
    let o = check_proj(&params.out_weight, params.out_bias.as_ref(), e)?;
    let x = to_tensor(buffer_slice(input)?, in_shape)?;
    Ok(Checked {
        b,
        l,
        e,
        h,
        dh,
        io_numel,
        in_shape: in_shape.to_vec(),
        q,
        k,
        v,
        o,
        x,
    })
}

/// attention 本体の forward 中間値（backward が再計算して使う）。
struct Stages {
    q_heads: Tensor<f32>,
    k_heads: Tensor<f32>,
    v_heads: Tensor<f32>,
    q_scaled: Tensor<f32>,
    k_t: Tensor<f32>,
    weights: Tensor<f32>,
    /// head 結合後の `[B, L, E]`（out 射影の入力）。
    merged: Tensor<f32>,
    scale: f32,
}

/// q・k・v 射影 → head 分割 → `sdpa_compose` → head 結合（out 射影の手前まで）。forward と backward が
/// 同じ関数を同じ順で呼ぶ（backward の再計算が forward と bit 一致する）。
fn run_stages(ops: &CpuBackendOps, c: &Checked) -> Result<Stages, BackendError> {
    let (b, l, e, h, dh) = (c.b, c.l, c.e, c.h, c.dh);
    let q_proj = project(ops, &c.x, &c.q, b, l, e)?;
    let k_proj = project(ops, &c.x, &c.k, b, l, e)?;
    let v_proj = project(ops, &c.x, &c.v, b, l, e)?;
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
    Ok(Stages {
        q_heads,
        k_heads,
        v_heads,
        q_scaled,
        k_t,
        weights,
        merged,
        scale,
    })
}

/// `multihead_attention_forward_device_tracked` の本体。
pub(super) fn multihead_attention_forward_device_core(
    input: &DeviceBuffer<f32>,
    params: &MhaForwardDeviceParams<'_>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let c = check_and_load("multihead_attention_forward_device", input, params)?;
    let ops = CpuBackendOps;
    let st = run_stages(&ops, &c)?;
    let out = project(&ops, &st.merged, &c.o, c.b, c.l, c.e)?.contiguous();
    let data = out.as_slice().ok_or_else(|| {
        invalid("multihead_attention_forward_device: result is not contiguous".to_string())
    })?;
    if out.shape() != c.in_shape.as_slice() || data.len() != c.io_numel {
        return Err(shape_mismatch(out.shape(), &c.in_shape));
    }
    wrap(data.to_vec(), c.in_shape.clone())
}

// ---- backward（イシュー #4390） ----

fn dense(t: &Tensor<f32>) -> Result<Vec<f32>, BackendError> {
    let c = t.contiguous();
    c.as_slice().map(<[f32]>::to_vec).ok_or_else(|| {
        invalid("multihead_attention_backward_device: tensor is not contiguous".to_string())
    })
}

/// `Op::Reshape` の VJP（`grad.rs`）: view のまま reshape し、非連続なら連続化してから reshape する。
fn reshape_vjp(t: &Tensor<f32>, shape: &[usize]) -> Result<Tensor<f32>, BackendError> {
    match t.reshape(shape) {
        Ok(r) => Ok(r),
        Err(_) => t
            .contiguous()
            .reshape(shape)
            .map_err(BackendError::ShapeMismatch),
    }
}

/// 末尾 2 軸だけを転置する view（Tape の `transpose_last2`。rank 4 専用）。
fn t_last2(t: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
    t.transpose(2, 3).map_err(BackendError::ShapeMismatch)
}

/// 1 本の射影の逆伝播の結果（入力への勾配 `[B*L, E]`・weight の勾配・あれば bias の勾配）。
struct ProjGrads {
    d_x_flat: Tensor<f32>,
    dw: Tensor<f32>,
    db: Option<Vec<f32>>,
}

/// 1 本の射影（`matmul → add`。`LinearVars::forward` と `project`）の逆伝播。`d_y` は射影の出力
/// `[B, L, E]` への勾配、`x_flat` は射影の入力 `[B*L, E]`。戻り値は `(d_x_flat, dW, db)`。
///
/// Tape の順: 出力 reshape の VJP（`[B*L, E]` へ）→ `Op::Add`（bias は行方向 `f64` 縮約、matmul 側は
/// 恒等）→ `Op::MatMul`（`dA = g·Wᵀ`・`dW = x_flatᵀ·g`。どちらも `gemm_fp32_strict`）。
fn project_backward(
    ops: &CpuBackendOps,
    x_flat: &Tensor<f32>,
    w: &Tensor<f32>,
    has_bias: bool,
    d_y: &Tensor<f32>,
    bl: usize,
    e: usize,
) -> Result<ProjGrads, BackendError> {
    let g_y = reshape_vjp(d_y, &[bl, e])?;
    let db = if has_bias {
        Some(bias_grad_rows_f64(&dense(&g_y)?, bl, e).map_err(BackendError::ShapeMismatch)?)
    } else {
        None
    };
    let w_t = w.transpose(0, 1).map_err(BackendError::ShapeMismatch)?;
    let x_t = x_flat
        .transpose(0, 1)
        .map_err(BackendError::ShapeMismatch)?;
    let d_x_flat = ops.gemm_fp32_strict(&g_y, &w_t)?;
    let dw = ops.gemm_fp32_strict(&x_t, &g_y)?;
    Ok(ProjGrads { d_x_flat, dw, db })
}

/// head 分割の逆: `[B, H, L, Dh]` の勾配 → permute → reshape して射影の出力 `[B, L, E]` への勾配へ戻す。
fn merge_head_grad(
    d_heads: &Tensor<f32>,
    b: usize,
    l: usize,
    e: usize,
) -> Result<Tensor<f32>, BackendError> {
    let permuted = d_heads
        .permute(&[0, 2, 1, 3])
        .map_err(BackendError::ShapeMismatch)?;
    reshape_vjp(&permuted, &[b, l, e])
}

/// 勾配連結バッファの 1 区間 `[offset, offset + len)` の検査済みの範囲。
fn grad_range(
    name: &str,
    offset: usize,
    len: usize,
    grad_numel: usize,
) -> Result<(usize, usize), BackendError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| invalid(format!("{name}: grad offset + length overflowed usize")))?;
    if end > grad_numel {
        return Err(invalid(format!(
            "{name}: grad range [{offset}, {end}) exceeds the gradient buffer ({grad_numel})"
        )));
    }
    Ok((offset, end))
}

/// `multihead_attention_backward_device_tracked` の本体。
pub(super) fn multihead_attention_backward_device_core(
    input: &DeviceBuffer<f32>,
    upstream: &DeviceBuffer<f32>,
    params: &MhaForwardDeviceParams<'_>,
    grads: &mut DeviceBuffer<f32>,
    offsets: &MhaBackwardGradOffsets,
) -> Result<DeviceBuffer<f32>, BackendError> {
    const NAME: &str = "multihead_attention_backward_device";
    let c = check_and_load(NAME, input, params)?;
    // 上流勾配は入力と同じ `[B, L, E]` の行優先。
    if upstream.device() != Device::Cpu || grads.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    upstream
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    if upstream.shape() != c.in_shape.as_slice() {
        return Err(shape_mismatch(upstream.shape(), &c.in_shape));
    }
    // offset の bias の有無は params の bias と一致させる。
    let has_bias = params.q_bias.is_some();
    let off_bias = [
        offsets.q_bias,
        offsets.k_bias,
        offsets.v_bias,
        offsets.out_bias,
    ];
    let any_off = off_bias.iter().any(Option::is_some);
    if any_off != has_bias || any_off != off_bias.iter().all(Option::is_some) {
        return Err(invalid(format!(
            "{NAME}: bias offsets must be all present exactly when the biases are present"
        )));
    }
    // 8 区間（weight は E*E・bias は E）の範囲と重なりを書き込み前に確かめる。
    let (b, l, e) = (c.b, c.l, c.e);
    let ee = checked_prod(&[e, e])?;
    let bl = checked_prod(&[b, l])?;
    let grad_numel = grads.numel();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(8);
    for off in [
        offsets.q_weight,
        offsets.k_weight,
        offsets.v_weight,
        offsets.out_weight,
    ] {
        ranges.push(grad_range(NAME, off, ee, grad_numel)?);
    }
    for off in off_bias.iter().flatten() {
        ranges.push(grad_range(NAME, *off, e, grad_numel)?);
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(invalid(format!(
            "{NAME}: gradient ranges overlap in the gradient buffer"
        )));
    }
    let g = to_tensor(buffer_slice(upstream)?, &c.in_shape)?;

    let ops = CpuBackendOps;
    // forward と同じ関数・同じ順で中間値を再計算する。
    let st = run_stages(&ops, &c)?;
    let x_flat = c.x.reshape(&[bl, e]).map_err(BackendError::ShapeMismatch)?;
    let merged_flat = st
        .merged
        .reshape(&[bl, e])
        .map_err(BackendError::ShapeMismatch)?;

    // out 射影 → head 結合の逆。
    let ProjGrads {
        d_x_flat: d_merged_flat,
        dw: d_wo,
        db: d_bo,
    } = project_backward(&ops, &merged_flat, &c.o.w, has_bias, &g, bl, e)?;
    let d_merged = reshape_vjp(&d_merged_flat, &[b, l, e])?;
    let d_perm = reshape_vjp(&d_merged, &[b, l, c.h, c.dh])?;
    let d_attn = d_perm
        .permute(&[0, 2, 1, 3])
        .map_err(BackendError::ShapeMismatch)?;

    // attn = weights @ v_heads（rank 4。Tape の `matmul_vjp` と同じく末尾 2 軸の転置 view で
    // gemm_batched_fp32_strict）。
    let d_weights = ops.gemm_batched_fp32_strict(&d_attn, &t_last2(&st.v_heads)?)?;
    let d_v_heads = ops.gemm_batched_fp32_strict(&t_last2(&st.weights)?, &d_attn)?;
    // softmax（最終軸）。
    let w_shape = st.weights.shape().to_vec();
    let d_scores_data = softmax_vjp_rows(&dense(&st.weights)?, &dense(&d_weights)?, &w_shape, 3);
    let d_scores = Tensor::new(d_scores_data, &w_shape).map_err(BackendError::ShapeMismatch)?;
    // scores = q_scaled @ k_t。
    let d_q_scaled = ops.gemm_batched_fp32_strict(&d_scores, &t_last2(&st.k_t)?)?;
    let d_k_t = ops.gemm_batched_fp32_strict(&t_last2(&st.q_scaled)?, &d_scores)?;
    // q_scaled = q_heads * scale（scale 側の勾配は葉の scalar でパラメータではない）。k_t = k_heads^T。
    let d_q_heads = ops.mul(&d_q_scaled, &Tensor::scalar(st.scale))?;
    let d_k_heads = t_last2(&d_k_t)?;
    debug_assert_eq!(d_q_heads.shape(), st.q_heads.shape());
    debug_assert_eq!(d_k_heads.shape(), st.k_heads.shape());

    // q・k・v 射影。
    let ProjGrads {
        d_x_flat: dxq,
        dw: d_wq,
        db: d_bq,
    } = project_backward(
        &ops,
        &x_flat,
        &c.q.w,
        has_bias,
        &merge_head_grad(&d_q_heads, b, l, e)?,
        bl,
        e,
    )?;
    let ProjGrads {
        d_x_flat: dxk,
        dw: d_wk,
        db: d_bk,
    } = project_backward(
        &ops,
        &x_flat,
        &c.k.w,
        has_bias,
        &merge_head_grad(&d_k_heads, b, l, e)?,
        bl,
        e,
    )?;
    let ProjGrads {
        d_x_flat: dxv,
        dw: d_wv,
        db: d_bv,
    } = project_backward(
        &ops,
        &x_flat,
        &c.v.w,
        has_bias,
        &merge_head_grad(&d_v_heads, b, l, e)?,
        bl,
        e,
    )?;
    // x への勾配は 3 本の reshape ノードを生成の逆順（v → k → q）に累積した `((dv + dk) + dq)`。
    let dx_v = reshape_vjp(&dxv, &[b, l, e])?;
    let dx_k = reshape_vjp(&dxk, &[b, l, e])?;
    let dx_q = reshape_vjp(&dxq, &[b, l, e])?;
    let dx = ops.add(&ops.add(&dx_v, &dx_k)?, &dx_q)?.contiguous();
    let dx_data = dx
        .as_slice()
        .ok_or_else(|| invalid(format!("{NAME}: dx is not contiguous")))?
        .to_vec();
    if dx.shape() != c.in_shape.as_slice() || dx_data.len() != c.io_numel {
        return Err(shape_mismatch(dx.shape(), &c.in_shape));
    }

    // ここまでで失敗しなかったので、全勾配を確定してからまとめて書く（all-or-nothing）。
    let mut writes: Vec<(usize, Vec<f32>)> = Vec::with_capacity(8);
    for (off, t) in [
        (offsets.q_weight, &d_wq),
        (offsets.k_weight, &d_wk),
        (offsets.v_weight, &d_wv),
        (offsets.out_weight, &d_wo),
    ] {
        let data = dense(t)?;
        if data.len() != ee {
            return Err(shape_mismatch(t.shape(), &[e, e]));
        }
        writes.push((off, data));
    }
    for (off, db) in [
        (offsets.q_bias, d_bq),
        (offsets.k_bias, d_bk),
        (offsets.v_bias, d_bv),
        (offsets.out_bias, d_bo),
    ] {
        if let (Some(off), Some(db)) = (off, db) {
            if db.len() != e {
                return Err(invalid(format!("{NAME}: bias gradient length mismatch")));
            }
            writes.push((off, db));
        }
    }
    let handle = grads
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let buf = handle
        .data_mut()
        .get_mut(..grad_numel)
        .ok_or_else(|| invalid(format!("{NAME}: gradient buffer is shorter than its shape")))?;
    for (off, data) in &writes {
        let end = off + data.len();
        buf.get_mut(*off..end)
            .ok_or_else(|| invalid(format!("{NAME}: gradient range exceeds the buffer")))?
            .copy_from_slice(data);
    }
    wrap(dx_data, c.in_shape.clone())
}
