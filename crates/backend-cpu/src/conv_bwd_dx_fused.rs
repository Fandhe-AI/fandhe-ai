//! conv 逆伝播 dX のスクラッチ融合。`d_col` 全体を確保せず、`(n, group)` ごとの小さなスクラッチへ GEMM し、
//! そのまま col2im する。本番の合成経路（`gemm_batched_fp32_strict` → `col2im`）と bit 一致する。
//!
//! - 数値: `d_col` 各要素の FMA 連鎖（K 昇順）と col2im の `(kh, kw)` 昇順 f64 加算は不変。
//! - 戻し条件（`Ok(None)` で本番経路へ。fail-closed）: 非 contiguous・空軸・`n*groups` が実効スレッド数未満・
//!   SME／m=64 専用経路が選ばれる形（直列版が NEON になり、契約外の経路差を持ち込まないため）。
//! - GB10 の大コア affinity プールは、本番のバッチ並列と同じ `with_gb10_affinity_if_applicable` で包む。
//!   `small_shape_thread_cap` は本番のバッチ並列経路も通らないため、そろえて通さない。

use fandhe_ai_tensor_core::{BackendError, Conv2dParams, ShapeError, Tensor, conv_out_len};
use rayon::prelude::*;

use crate::gemm_blis::{
    GemmTranspose, gemm_blis_serial_with_transpose, production_sme_selected, thin_m64_selected,
};
use crate::im2col::col2im_out_idx;

/// 本番の dX で融合経路を使うか。ロールバックは `false` に戻す 1 行だけ（環境変数では切り替えない）。
pub(crate) const DX_FUSED_ENABLED: bool = true;

fn kernel_err(e: crate::gemm::GemmError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn rank(actual: usize) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::RankMismatch {
        expected: 4,
        actual,
    })
}

/// 1 グループぶんの入力平面と窓の幾何。
#[derive(Clone, Copy)]
struct Geom {
    cin_g: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
}

/// dX（`input_shape`）を、`d_col` 全体を確保せずに求める。`g4` は `[N, groups, Cout_g, P]`。
/// `min_tasks_gate = false` はテスト・計測用で、並列度不足による戻しだけを無効にする
/// （SME 形などの戻し条件は常に有効）。
pub fn dx_fused(
    weight: &Tensor<f32>,
    g4: &Tensor<f32>,
    input_shape: &[usize],
    params: &Conv2dParams,
    min_tasks_gate: bool,
) -> Result<Option<Tensor<f32>>, BackendError> {
    let Some(gs) = g4.as_slice() else {
        return Ok(None);
    };
    let [n, cin, h_in, w_in] =
        <[usize; 4]>::try_from(input_shape).map_err(|_| rank(input_shape.len()))?;
    let [gn, groups, cout_g, p] =
        <[usize; 4]>::try_from(g4.shape()).map_err(|_| rank(g4.shape().len()))?;
    let [kh, kw] = params.kernel_size();
    let [sh, sw] = params.stride();
    let [ph, pw] = params.padding();
    let [dh, dw] = params.dilation();
    let h_out = conv_out_len(h_in, kh, sh, ph, dh).map_err(BackendError::ShapeMismatch)?;
    let w_out = conv_out_len(w_in, kw, sw, pw, dw).map_err(BackendError::ShapeMismatch)?;
    if groups != params.groups()
        || groups == 0
        || !cin.is_multiple_of(groups)
        || gn != n
        || h_out.checked_mul(w_out) != Some(p)
    {
        return Err(BackendError::InvalidArgument(
            "conv_bwd_dx_fused: shape mismatch".to_string(),
        ));
    }
    let geom = Geom {
        cin_g: cin / groups,
        h_in,
        w_in,
        h_out,
        w_out,
        kh,
        kw,
        stride: [sh, sw],
        padding: [ph, pw],
        dilation: [dh, dw],
    };
    let k_g = geom
        .cin_g
        .checked_mul(kh)
        .and_then(|v| v.checked_mul(kw))
        .ok_or_else(overflow)?;
    let out_numel = input_shape
        .iter()
        .try_fold(1usize, |a, &v| a.checked_mul(v))
        .ok_or_else(overflow)?;
    let w_slab = cout_g.checked_mul(k_g).ok_or_else(overflow)?;
    let g_slab = cout_g.checked_mul(p).ok_or_else(overflow)?;
    if out_numel == 0 || p == 0 || k_g == 0 || cout_g == 0 {
        return Ok(None);
    }
    let plane = h_in.checked_mul(w_in).ok_or_else(overflow)?;
    let tasks = n.checked_mul(groups).ok_or_else(overflow)?;
    let scratch_len = k_g.checked_mul(p).ok_or_else(overflow)?;
    if Some(gs.len()) != tasks.checked_mul(g_slab) {
        return Ok(None);
    }
    // 本番の GEMM は `(m, n, k) = (K_g, P, Cout_g)` の Tn。専用カーネル経路が選ばれる形は本番経路へ戻す。
    if production_sme_selected(k_g, p, cout_g)
        || thin_m64_selected(k_g, p, cout_g, GemmTranspose::Tn)
    {
        return Ok(None);
    }
    // 本番のバッチ並列（各 GEMM を直列で回す）と同じ条件のときだけ融合する。
    if min_tasks_gate
        && (tasks < crate::thread_limit::effective_num_threads(rayon::current_num_threads()).max(2)
            || k_g.saturating_mul(p).saturating_mul(cout_g) > crate::ops::BATCH_PARALLEL_MAX_MNK)
    {
        return Ok(None);
    }
    // 戻す判定をすべて終えてから重みを連続化する（戻す場合に呼び出し元と二重にコピーしない）。
    let weight = weight.contiguous();
    let Some(ws) = weight.as_slice() else {
        return Ok(None);
    };
    if Some(ws.len()) != groups.checked_mul(w_slab) {
        return Ok(None);
    }
    let mut dx = vec![0.0f32; out_numel];
    crate::gb10_affinity::with_gb10_affinity_if_applicable(k_g, p, cout_g, || {
        dx.par_chunks_mut(geom.cin_g * plane)
            .enumerate()
            .try_for_each_init(Vec::<f32>::new, |scratch, (idx, dst)| {
                let g = idx % groups;
                scratch.clear();
                scratch.resize(scratch_len, 0.0);
                gemm_blis_serial_with_transpose(
                    &ws[g * w_slab..(g + 1) * w_slab],
                    &gs[idx * g_slab..(idx + 1) * g_slab],
                    scratch,
                    k_g,
                    p,
                    cout_g,
                    GemmTranspose::Tn,
                )
                .map_err(kernel_err)?;
                for (c_g, dst_plane) in dst.chunks_mut(plane).enumerate() {
                    col2im_plane(scratch, c_g, &geom, dst_plane);
                }
                Ok::<(), BackendError>(())
            })
    })?;
    Tensor::new(dx, input_shape)
        .map(Some)
        .map_err(BackendError::ShapeMismatch)
}

/// `d_col`（1 グループぶん `[K_g, P]`）の 1 チャネルを入力平面へ畳み戻す。
/// 加算順は `col2im`（`im2col.rs`）と同一: `(kh, kw)` row-major の f64 逐次加算を最後に 1 回 `f32` へ。
fn col2im_plane(d_col: &[f32], c_g: usize, geom: &Geom, dst: &mut [f32]) {
    let [sh, sw] = geom.stride;
    let [ph, pw] = geom.padding;
    let [dh, dw] = geom.dilation;
    let p = geom.h_out * geom.w_out;
    for h in 0..geom.h_in {
        for w in 0..geom.w_in {
            let mut acc: f64 = 0.0;
            for kh_ in 0..geom.kh {
                let Some(oh) = col2im_out_idx(h, ph, kh_, dh, sh, geom.h_out) else {
                    continue;
                };
                for kw_ in 0..geom.kw {
                    let Some(ow) = col2im_out_idx(w, pw, kw_, dw, sw, geom.w_out) else {
                        continue;
                    };
                    let k_idx = (c_g * geom.kh + kh_) * geom.kw + kw_;
                    let i = k_idx * p + oh * geom.w_out + ow;
                    debug_assert!(i < d_col.len());
                    acc += f64::from(d_col.get(i).copied().unwrap_or(0.0));
                }
            }
            dst[h * geom.w_in + w] = acc as f32;
        }
    }
}
