//! Conv2d の im2col／col2im カーネル（設計: `docs/conv-ops-design.md`）。
//!
//! [`fandhe_ai_tensor_core::BackendOps::im2col`]／[`BackendOps::col2im`]（`ops.rs`）の CPU 実装本体。
//! 呼び出し元（`ops.rs`）が [`fandhe_ai_tensor_core::im2col_out_shape`] で `input.shape()`／`params` を
//! 再検査してから委譲するため、本モジュールは渡された `out_shape`（検査・確定済み）を信頼し再検査しない
//! （`ops.rs` 側の二重検査が fail-closed 境界。`.claude/rules/security.md` A08。`constant_pad.rs` と同型）。
//! `conv2d` 自身は override せず（既定 `Unsupported`）、CPU の forward は
//! `autodiff::grad::conv2d_with_fallback` の段階的合成（`im2col` → `gemm_batched`〈BLIS〉→ `add`）を使う。
//!
//! - [`im2col`]: 算術を含まない純粋なコピー演算（内部位置はそのまま・padding 位置は `0.0`）で
//!   **bit 完全一致**。
//! - [`col2im`]: 重なり窓の加算順を `(kh, kw)` row-major に固定し、`f64` アキュムレータへ逐次加算して
//!   最後に 1 回 `f32` へ downcast する（`.claude/rules/coding-rust.md` の勾配の長軸縮約規約。
//!   3 バックエンド bit 完全一致契約）。
//! - 座標計算は `usize` の通常減算だと負値でアンダーフローしうるため `checked_mul`／`checked_add`／
//!   `checked_sub` のみを用いる（設計 doc §6.2・REQ-8）。`Tensor::get` のみを用い、`unsafe`／
//!   `unwrap`／`expect` は使わない。
//! - contiguous／strided view 経路は N 方向だけ rayon 並列化する（各出力要素の書き手は 1 チャンクのみで加算順も不変。
//!   スレッド数に依らず bit 一致）。

use fandhe_ai_tensor_core::{Conv2dParams, Conv3dParams, ShapeError, Tensor, conv_out_len};
use rayon::prelude::*;

/// N 方向 rayon 並列へ切り替える仕事量の下限（im2col は出力要素数・col2im は出力要素数 × 窓サイズ）。
/// 下回る小入力は fork/join のコストが勝つため逐次で回す（計測根拠: `docs/perf/cpu-conv1d-path-4825.md`）。
const PARALLEL_MIN_WORK: usize = 1 << 17;

/// N 方向並列にするか。N=1 は分割できず、仕事量が閾値未満なら逐次が速い。
fn use_parallel(n_batch: usize, work: usize) -> bool {
    n_batch >= 2 && work >= PARALLEL_MIN_WORK
}

/// shape の要素数積を `checked_mul` の畳み込みで検査する
/// （`constant_pad.rs::checked_numel` と同型。クレート内で `pub(crate)`
/// 共有できないため専用に複製する。理由は同モジュールの doc を参照）。
fn checked_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(ShapeError::ElementCountOverflow)
}

/// im2col の走査で使う「窓添字 → 入力座標」の符号安全な逆変換
/// （col2im 側の「入力座標 → 窓添字」と対をなす。`Some(pos)` は
/// `pos < in_len` のときのみ有効入力位置、それ以外（`None` を含む）は
/// padding 位置として `0.0` を書く）。
///
/// `pos = out_idx * stride + k * dilation − padding`（`checked_*` のみ
/// で計算し、`padding` を超える減算はアンダーフローとして `None` を
/// 返す）。
fn im2col_input_pos(
    out_idx: usize,
    stride: usize,
    k: usize,
    dilation: usize,
    padding: usize,
) -> Option<usize> {
    let base = out_idx.checked_mul(stride)?;
    let offset = k.checked_mul(dilation)?;
    let sum = base.checked_add(offset)?;
    sum.checked_sub(padding)
}

/// `im2col_input_pos(ow, ..)` が `Some(w)` かつ `w < in_len` になる `ow` の連続区間 `lo..hi`。
/// `w` は `ow` に単調増加のため区間は連続。区間外は padding（`0.0`）。
/// `checked_*` のみで計算し、オーバーフロー・窓が全域 padding のときは空区間を返す。
fn valid_out_range(
    out_len: usize,
    in_len: usize,
    stride: usize,
    k: usize,
    dilation: usize,
    padding: usize,
) -> std::ops::Range<usize> {
    let stride = stride.max(1);
    let Some(off) = k.checked_mul(dilation) else {
        return 0..0;
    };
    let lo = padding.saturating_sub(off).div_ceil(stride);
    let hi = in_len
        .checked_add(padding)
        .and_then(|v| v.checked_sub(off))
        .map_or(0, |limit| limit.div_ceil(stride))
        .min(out_len);
    if lo >= hi { 0..0 } else { lo..hi }
}

/// 出力行を並べ替えず、N 単位（`rows` 行 = 1 チャンク）で並列、または全行逐次に `fill_row` を回す。
/// 各出力要素の書き手は 1 行だけのためスレッド数に依らず bit 一致。
fn run_rows<F>(out: &mut [f32], rows: usize, p: usize, parallel: bool, fill_row: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if parallel {
        out.par_chunks_mut(rows * p)
            .enumerate()
            .for_each(|(n, chunk)| {
                for (i, dst) in chunk.chunks_mut(p).enumerate() {
                    fill_row(n * rows + i, dst);
                }
            });
    } else {
        for (row, dst) in out.chunks_mut(p).enumerate() {
            fill_row(row, dst);
        }
    }
}

/// 1 行ぶんの有効 ow 区間を stride 付き storage から `dst` へ写す。
/// - `win`: `(lo, hi, 出力 stride, k*dilation, padding)`。`dst.len() == hi - lo`
/// - 読み範囲全体を 1 回の `src.get` で検査し、範囲外・オーバーフローなら `dst` を `0.0` のまま残す
fn copy_strided_run(
    src: &[f32],
    row_base: usize,
    w_stride: usize,
    win: (usize, usize, usize, usize, usize),
    dst: &mut [f32],
) {
    let (lo, hi, sw, off, pw) = win;
    let at = |ow: usize| -> Option<usize> {
        let w = ow.checked_mul(sw)?.checked_add(off)?.checked_sub(pw)?;
        row_base.checked_add(w.checked_mul(w_stride)?)
    };
    let (Some(start), Some(last)) = (at(lo), at(hi - 1)) else {
        return;
    };
    let Some(sub) = src.get(start..=last) else {
        return;
    };
    let step = sw.saturating_mul(w_stride);
    if step == 0 {
        dst.fill(sub[0]);
    } else if step == 1 {
        dst.copy_from_slice(&sub[..dst.len()]);
    } else {
        for (slot, v) in dst.iter_mut().zip(sub.iter().step_by(step)) {
            *slot = *v;
        }
    }
}

/// col2im の走査で使う「入力座標 → 窓添字」の符号安全な逆変換
/// （設計 doc §6.2）。`numerator = pos + padding − k * dilation` を
/// `checked_*` のみで計算し、`stride` で割り切れ商が `out_len` 未満の
/// ときのみ `Some(out_idx)` を返す。それ以外（アンダーフロー・割り切れ
/// ない・範囲外）は寄与なし（`None`）として扱う。
pub(crate) fn col2im_out_idx(
    pos: usize,
    padding: usize,
    k: usize,
    dilation: usize,
    stride: usize,
    out_len: usize,
) -> Option<usize> {
    let offset = k.checked_mul(dilation)?;
    let pos_plus_p = pos.checked_add(padding)?;
    let numerator = pos_plus_p.checked_sub(offset)?;
    if numerator % stride != 0 {
        return None;
    }
    let out_idx = numerator / stride;
    if out_idx < out_len {
        Some(out_idx)
    } else {
        None
    }
}

/// [`fandhe_ai_tensor_core::BackendOps::im2col`] の CPU 実装本体
/// （イシュー #1764）。`out_shape` は呼び出し元（`ops.rs`）が
/// [`fandhe_ai_tensor_core::im2col_out_shape`] で検査・確定済みの
/// `[N, G, Cin_g·kH·kW, Hout·Wout]` をそのまま渡す。
///
/// `K_g` 軸は `(c_in_g, kh, kw)` の row-major・`P` 軸は `(oh, ow)` の
/// row-major で並べる（設計 doc §5.2）。
pub fn im2col(
    input: &Tensor<f32>,
    params: &Conv2dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, ShapeError> {
    im2col_impl(input, params, out_shape, None)
}

/// `parallel` が `None` なら閾値で判定し、`Some` なら強制する（テスト用）。
fn im2col_impl(
    input: &Tensor<f32>,
    params: &Conv2dParams,
    out_shape: &[usize],
    parallel: Option<bool>,
) -> Result<Tensor<f32>, ShapeError> {
    let out_numel = checked_numel(out_shape)?;
    if out_numel == 0 {
        return Tensor::new(Vec::new(), out_shape);
    }
    let in_shape = input.shape();
    let (n_batch, _cin, h_in, w_in) = (in_shape[0], in_shape[1], in_shape[2], in_shape[3]);
    let groups = out_shape[1];
    let k_g = out_shape[2];
    let p = out_shape[3];
    let cin_g = in_shape[1] / groups.max(1);
    let [kh_k, kw_k] = params.kernel_size();
    let [sh, sw] = params.stride();
    let [ph, pw] = params.padding();
    let [dh, dw] = params.dilation();
    let h_out = conv_out_len(h_in, kh_k, sh, ph, dh)?;
    let w_out = conv_out_len(w_in, kw_k, sw, pw, dw)?;
    debug_assert_eq!(
        h_out.checked_mul(w_out),
        Some(p),
        "im2col: out_shape の P 軸が conv_out_len から再計算した Hout*Wout と一致しない（契約違反）"
    );

    if let Some(src) = input.as_slice() {
        let mut out = vec![0f32; out_numel];
        let fill_row = |row: usize, dst: &mut [f32]| {
            let k_idx = row % k_g;
            let ng = row / k_g;
            let (n, g) = (ng / groups, ng % groups);
            let kw_ = k_idx % kw_k;
            let rest = k_idx / kw_k;
            let kh_ = rest % kh_k;
            let c = g * cin_g + rest / kh_k;
            let plane = (n * (cin_g * groups) + c) * h_in * w_in;
            for oh in 0..h_out {
                let Some(h) = im2col_input_pos(oh, sh, kh_, dh, ph).filter(|&h| h < h_in) else {
                    continue;
                };
                let in_row = &src[plane + h * w_in..plane + (h + 1) * w_in];
                let dst_row = &mut dst[oh * w_out..(oh + 1) * w_out];
                for (ow, slot) in dst_row.iter_mut().enumerate() {
                    if let Some(w) = im2col_input_pos(ow, sw, kw_, dw, pw).filter(|&w| w < w_in) {
                        *slot = in_row[w];
                    }
                }
            }
        };
        let par = parallel.unwrap_or_else(|| use_parallel(n_batch, out_numel));
        run_rows(&mut out, groups * k_g, p, par, fill_row);
        return Tensor::new(out, out_shape);
    }

    // 非 contiguous（転置 view 等）: storage を stride 付きで直接読む（実体化しない）。
    // 負 stride・範囲外は `as_view_slice` が `None` を返し、下の汎用ループへ落ちる。
    if let (Some(src), [sn, sc, sh_s, sw_s]) = (input.as_view_slice(), input.strides())
        && [*sn, *sc, *sh_s, *sw_s].iter().all(|&v| v >= 0)
    {
        let (sn, sc, sh_s, sw_s) = (*sn as usize, *sc as usize, *sh_s as usize, *sw_s as usize);
        let mut out = vec![0f32; out_numel];
        let fill_row = |row: usize, dst: &mut [f32]| {
            let k_idx = row % k_g;
            let ng = row / k_g;
            let (n, g) = (ng / groups, ng % groups);
            let kw_ = k_idx % kw_k;
            let rest = k_idx / kw_k;
            let kh_ = rest % kh_k;
            let c = g * cin_g + rest / kh_k;
            let plane = n * sn + c * sc;
            // 有効 ow 区間は oh に依らないため行内で 1 回だけ求める。
            let range = valid_out_range(w_out, w_in, sw, kw_, dw, pw);
            if range.is_empty() {
                return;
            }
            for oh in 0..h_out {
                let Some(h) = im2col_input_pos(oh, sh, kh_, dh, ph).filter(|&h| h < h_in) else {
                    continue;
                };
                let dst_row = &mut dst[oh * w_out..(oh + 1) * w_out];
                copy_strided_run(
                    src,
                    plane + h * sh_s,
                    sw_s,
                    (range.start, range.end, sw, kw_ * dw, pw),
                    &mut dst_row[range.clone()],
                );
            }
        };
        let par = parallel.unwrap_or_else(|| use_parallel(n_batch, out_numel));
        run_rows(&mut out, groups * k_g, p, par, fill_row);
        return Tensor::new(out, out_shape);
    }

    let mut out = vec![0f32; out_numel];
    for n in 0..n_batch {
        for g in 0..groups {
            for k_idx in 0..k_g {
                // k_idx を (c_g, kh, kw) の row-major へ展開
                // （kw が最内軸）。
                let kw_ = k_idx % kw_k;
                let rest = k_idx / kw_k;
                let kh_ = rest % kh_k;
                let c_g = rest / kh_k;
                let c = g * cin_g + c_g;
                for p_idx in 0..p {
                    let ow = p_idx % w_out;
                    let oh = p_idx / w_out;
                    let h_pos = im2col_input_pos(oh, sh, kh_, dh, ph);
                    let w_pos = im2col_input_pos(ow, sw, kw_, dw, pw);
                    let value = match (h_pos, w_pos) {
                        (Some(h), Some(w)) if h < h_in && w < w_in => {
                            input.get(&[n, c, h, w]).unwrap_or(0.0)
                        }
                        _ => 0.0,
                    };
                    let out_idx = ((n * groups + g) * k_g + k_idx) * p + p_idx;
                    out[out_idx] = value;
                }
            }
        }
    }
    Tensor::new(out, out_shape)
}

/// [`fandhe_ai_tensor_core::BackendOps::col2im`] の CPU 実装本体
/// （イシュー #1764）。`d_col: [N, G, K_g, P]` を `input_shape:
/// [N, Cin, H, W]` へ畳み戻す（[`im2col`] の随伴＝転置畳み込み）。
///
/// 入力位置定常（1 出力要素＝1 入力位置）の走査で `(kh, kw)` を
/// row-major に加算し、`f64` アキュムレータへ逐次加算して最後に 1 回
/// `f32` へ downcast する（モジュール doc の数値契約）。
pub fn col2im(
    d_col: &Tensor<f32>,
    input_shape: &[usize],
    params: &Conv2dParams,
) -> Result<Tensor<f32>, ShapeError> {
    col2im_impl(d_col, input_shape, params, None)
}

/// `parallel` が `None` なら閾値で判定し、`Some` なら強制する（テスト用）。
fn col2im_impl(
    d_col: &Tensor<f32>,
    input_shape: &[usize],
    params: &Conv2dParams,
    parallel: Option<bool>,
) -> Result<Tensor<f32>, ShapeError> {
    let out_numel = checked_numel(input_shape)?;
    if out_numel == 0 {
        return Tensor::new(Vec::new(), input_shape);
    }
    let (n_batch, cin, h_in, w_in) = (
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
    );
    let d_col_shape = d_col.shape();
    let groups = d_col_shape[1];
    let p = d_col_shape[3];
    let cin_g = cin / groups.max(1);
    let [kh_k, kw_k] = params.kernel_size();
    let [sh, sw] = params.stride();
    let [ph, pw] = params.padding();
    let [dh, dw] = params.dilation();
    let h_out = conv_out_len(h_in, kh_k, sh, ph, dh)?;
    let w_out = conv_out_len(w_in, kw_k, sw, pw, dw)?;
    debug_assert_eq!(
        h_out.checked_mul(w_out),
        Some(p),
        "col2im: d_col の P 軸が conv_out_len から再計算した Hout*Wout と一致しない（契約違反）"
    );

    if let Some(src) = d_col.as_slice() {
        let k_g = d_col_shape[2];
        let mut out = vec![0f32; out_numel];
        // 1 平面（n, c）ぶん。加算順は汎用経路と同じ (kh, kw) row-major の f64 逐次加算。
        let fill_plane = |plane: usize, dst: &mut [f32]| {
            let (n, c) = (plane / cin, plane % cin);
            let g = c / cin_g.max(1);
            let c_g = c % cin_g.max(1);
            let base = (n * groups + g) * k_g * p;
            for h in 0..h_in {
                for w in 0..w_in {
                    let mut acc: f64 = 0.0;
                    for kh_ in 0..kh_k {
                        let Some(oh) = col2im_out_idx(h, ph, kh_, dh, sh, h_out) else {
                            continue;
                        };
                        for kw_ in 0..kw_k {
                            let Some(ow) = col2im_out_idx(w, pw, kw_, dw, sw, w_out) else {
                                continue;
                            };
                            let k_idx = (c_g * kh_k + kh_) * kw_k + kw_;
                            let v = src.get(base + k_idx * p + oh * w_out + ow).copied();
                            acc += f64::from(v.unwrap_or(0.0));
                        }
                    }
                    dst[h * w_in + w] = acc as f32;
                }
            }
        };
        let plane_len = h_in * w_in;
        let work = out_numel.saturating_mul(kh_k.saturating_mul(kw_k));
        if parallel.unwrap_or_else(|| use_parallel(n_batch, work)) {
            out.par_chunks_mut(cin * plane_len)
                .enumerate()
                .for_each(|(n, chunk)| {
                    for (i, dst) in chunk.chunks_mut(plane_len).enumerate() {
                        fill_plane(n * cin + i, dst);
                    }
                });
        } else {
            for (plane, dst) in out.chunks_mut(plane_len).enumerate() {
                fill_plane(plane, dst);
            }
        }
        return Tensor::new(out, input_shape);
    }

    let mut out = vec![0f32; out_numel];
    for n in 0..n_batch {
        for c in 0..cin {
            let g = c / cin_g.max(1);
            let c_g = c % cin_g.max(1);
            for h in 0..h_in {
                for w in 0..w_in {
                    let mut acc: f64 = 0.0;
                    for kh_ in 0..kh_k {
                        let oh = match col2im_out_idx(h, ph, kh_, dh, sh, h_out) {
                            Some(v) => v,
                            None => continue,
                        };
                        for kw_ in 0..kw_k {
                            let ow = match col2im_out_idx(w, pw, kw_, dw, sw, w_out) {
                                Some(v) => v,
                                None => continue,
                            };
                            let k_idx = (c_g * kh_k + kh_) * kw_k + kw_;
                            let p_idx = oh * w_out + ow;
                            let v = d_col.get(&[n, g, k_idx, p_idx]).unwrap_or(0.0);
                            acc += f64::from(v);
                        }
                    }
                    let out_idx = ((n * cin + c) * h_in + h) * w_in + w;
                    out[out_idx] = acc as f32;
                }
            }
        }
    }
    Tensor::new(out, input_shape)
}

/// [`fandhe_ai_tensor_core::BackendOps::im2col3d`] の CPU 実装本体
/// （イシュー #2158）。`out_shape` は呼び出し元（`ops.rs`）が
/// [`fandhe_ai_tensor_core::im2col3d_out_shape`] で検査・確定済みの
/// `[N, G, Cin_g·kD·kH·kW, Dout·Hout·Wout]` をそのまま渡す（[`im2col`]
/// の空間 3 軸一般化）。
///
/// `K_g` 軸は `(c_in_g, kd, kh, kw)` の row-major・`P` 軸は
/// `(od, oh, ow)` の row-major で並べる（設計 doc §16）。
pub fn im2col3d(
    input: &Tensor<f32>,
    params: &Conv3dParams,
    out_shape: &[usize],
) -> Result<Tensor<f32>, ShapeError> {
    let out_numel = checked_numel(out_shape)?;
    if out_numel == 0 {
        return Tensor::new(Vec::new(), out_shape);
    }
    let in_shape = input.shape();
    let (n_batch, _cin, d_in, h_in, w_in) = (
        in_shape[0],
        in_shape[1],
        in_shape[2],
        in_shape[3],
        in_shape[4],
    );
    let groups = out_shape[1];
    let k_g = out_shape[2];
    let p = out_shape[3];
    let cin_g = in_shape[1] / groups.max(1);
    let [kd_k, kh_k, kw_k] = params.kernel_size();
    let [sd, sh, sw] = params.stride();
    let [pd, ph, pw] = params.padding();
    let [dd, dh, dw] = params.dilation();
    let d_out = conv_out_len(d_in, kd_k, sd, pd, dd)?;
    let h_out = conv_out_len(h_in, kh_k, sh, ph, dh)?;
    let w_out = conv_out_len(w_in, kw_k, sw, pw, dw)?;
    debug_assert_eq!(
        d_out.checked_mul(h_out).and_then(|v| v.checked_mul(w_out)),
        Some(p),
        "im2col3d: out_shape の P 軸が conv_out_len から再計算した Dout*Hout*Wout と一致しない（契約違反）"
    );

    let mut out = vec![0f32; out_numel];
    for n in 0..n_batch {
        for g in 0..groups {
            for k_idx in 0..k_g {
                // k_idx を (c_g, kd, kh, kw) の row-major へ展開
                // （kw が最内軸）。
                let kw_ = k_idx % kw_k;
                let rest = k_idx / kw_k;
                let kh_ = rest % kh_k;
                let rest = rest / kh_k;
                let kd_ = rest % kd_k;
                let c_g = rest / kd_k;
                let c = g * cin_g + c_g;
                for p_idx in 0..p {
                    let ow = p_idx % w_out;
                    let rest_p = p_idx / w_out;
                    let oh = rest_p % h_out;
                    let od = rest_p / h_out;
                    let d_pos = im2col_input_pos(od, sd, kd_, dd, pd);
                    let h_pos = im2col_input_pos(oh, sh, kh_, dh, ph);
                    let w_pos = im2col_input_pos(ow, sw, kw_, dw, pw);
                    let value = match (d_pos, h_pos, w_pos) {
                        (Some(d), Some(h), Some(w)) if d < d_in && h < h_in && w < w_in => {
                            input.get(&[n, c, d, h, w]).unwrap_or(0.0)
                        }
                        _ => 0.0,
                    };
                    let out_idx = ((n * groups + g) * k_g + k_idx) * p + p_idx;
                    out[out_idx] = value;
                }
            }
        }
    }
    Tensor::new(out, out_shape)
}

/// [`fandhe_ai_tensor_core::BackendOps::col2im3d`] の CPU 実装本体
/// （イシュー #2158）。`d_col: [N, G, K_g, P]` を `input_shape:
/// [N, Cin, D, H, W]` へ畳み戻す（[`im2col3d`] の随伴。[`col2im`] の
/// 空間 3 軸一般化）。
///
/// 入力位置定常の走査で `(kd, kh, kw)` を row-major に加算し、`f64`
/// アキュムレータへ逐次加算して最後に 1 回 `f32` へ downcast する
/// （モジュール doc の数値契約）。
pub fn col2im3d(
    d_col: &Tensor<f32>,
    input_shape: &[usize],
    params: &Conv3dParams,
) -> Result<Tensor<f32>, ShapeError> {
    let out_numel = checked_numel(input_shape)?;
    if out_numel == 0 {
        return Tensor::new(Vec::new(), input_shape);
    }
    let (n_batch, cin, d_in, h_in, w_in) = (
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
        input_shape[4],
    );
    let d_col_shape = d_col.shape();
    let groups = d_col_shape[1];
    let p = d_col_shape[3];
    let cin_g = cin / groups.max(1);
    let [kd_k, kh_k, kw_k] = params.kernel_size();
    let [sd, sh, sw] = params.stride();
    let [pd, ph, pw] = params.padding();
    let [dd, dh, dw] = params.dilation();
    let d_out = conv_out_len(d_in, kd_k, sd, pd, dd)?;
    let h_out = conv_out_len(h_in, kh_k, sh, ph, dh)?;
    let w_out = conv_out_len(w_in, kw_k, sw, pw, dw)?;
    debug_assert_eq!(
        d_out.checked_mul(h_out).and_then(|v| v.checked_mul(w_out)),
        Some(p),
        "col2im3d: d_col の P 軸が conv_out_len から再計算した Dout*Hout*Wout と一致しない（契約違反）"
    );

    let mut out = vec![0f32; out_numel];
    for n in 0..n_batch {
        for c in 0..cin {
            let g = c / cin_g.max(1);
            let c_g = c % cin_g.max(1);
            for d in 0..d_in {
                for h in 0..h_in {
                    for w in 0..w_in {
                        let mut acc: f64 = 0.0;
                        for kd_ in 0..kd_k {
                            let od = match col2im_out_idx(d, pd, kd_, dd, sd, d_out) {
                                Some(v) => v,
                                None => continue,
                            };
                            for kh_ in 0..kh_k {
                                let oh = match col2im_out_idx(h, ph, kh_, dh, sh, h_out) {
                                    Some(v) => v,
                                    None => continue,
                                };
                                for kw_ in 0..kw_k {
                                    let ow = match col2im_out_idx(w, pw, kw_, dw, sw, w_out) {
                                        Some(v) => v,
                                        None => continue,
                                    };
                                    let k_idx = ((c_g * kd_k + kd_) * kh_k + kh_) * kw_k + kw_;
                                    let p_idx = (od * h_out + oh) * w_out + ow;
                                    let v = d_col.get(&[n, g, k_idx, p_idx]).unwrap_or(0.0);
                                    acc += f64::from(v);
                                }
                            }
                        }
                        let out_idx = (((n * cin + c) * d_in + d) * h_in + h) * w_in + w;
                        out[out_idx] = acc as f32;
                    }
                }
            }
        }
    }
    Tensor::new(out, input_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::{im2col_out_shape, im2col3d_out_shape};

    fn params(
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Conv2dParams {
        Conv2dParams::new(kernel_size, stride, padding, dilation, groups).unwrap()
    }

    fn bits(t: &Tensor<f32>) -> Vec<u32> {
        t.as_slice().unwrap().iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn use_parallel_boundaries() {
        assert!(!use_parallel(1, usize::MAX));
        assert!(!use_parallel(8, PARALLEL_MIN_WORK - 1));
        assert!(use_parallel(2, PARALLEL_MIN_WORK));
    }

    /// (n, cin, h, w, kernel, stride, padding, dilation, groups)
    type Case = (
        usize,
        usize,
        usize,
        usize,
        [usize; 2],
        [usize; 2],
        [usize; 2],
        [usize; 2],
        usize,
    );

    #[test]
    fn parallel_matches_serial_bitwise() {
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let cases: &[Case] = &[
            (1, 4, 1, 40, [1, 3], [1, 1], [0, 1], [1, 1], 1),
            (2, 4, 1, 40, [1, 3], [1, 1], [0, 1], [1, 1], 1),
            (3, 4, 1, 33, [1, 5], [1, 1], [0, 2], [1, 1], 2),
            (8, 6, 1, 64, [1, 7], [1, 1], [0, 3], [1, 1], 1),
            (4, 4, 6, 7, [3, 3], [2, 1], [1, 2], [1, 2], 2),
            (64, 16, 1, 256, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ];
        for &(n, c, h, w, k, s, pad, d, g) in cases {
            let data: Vec<f32> = (0..n * c * h * w)
                .map(|v| ((v * 31 % 97) as f32) * 0.37 - 17.0)
                .collect();
            let x = Tensor::new(data, &[n, c, h, w]).unwrap();
            let p = params(k, s, pad, d, g);
            let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
            let serial = im2col_impl(&x, &p, &out_shape, Some(false)).unwrap();
            let want = bits(&serial);
            assert_eq!(want, bits(&im2col(&x, &p, &out_shape).unwrap()));
            for pool in [&pool1, &pool4] {
                let par = pool.install(|| im2col_impl(&x, &p, &out_shape, Some(true)).unwrap());
                assert_eq!(want, bits(&par));
            }
            // col2im: im2col の出力を d_col として畳み戻す。
            let cs = col2im_impl(&serial, x.shape(), &p, Some(false)).unwrap();
            let cwant = bits(&cs);
            assert_eq!(cwant, bits(&col2im(&serial, x.shape(), &p).unwrap()));
            for pool in [&pool1, &pool4] {
                let par = pool.install(|| col2im_impl(&serial, x.shape(), &p, Some(true)).unwrap());
                assert_eq!(cwant, bits(&par));
            }
        }
    }

    #[test]
    fn im2col_strided_view_matches_contiguous_bitwise() {
        // [N, H, W, C] を permute した非 contiguous 入力（C3 の転置 view と同型）。
        for &(n, c, h, w, groups) in &[(1usize, 4usize, 1usize, 9usize, 1usize), (2, 4, 3, 5, 2)] {
            let data: Vec<f32> = (0..n * h * w * c).map(|v| v as f32 * 0.37 - 5.0).collect();
            let base = Tensor::new(data, &[n, h, w, c]).unwrap();
            let view = base.permute(&[0, 3, 1, 2]).unwrap();
            assert!(!view.is_contiguous());
            let dense = view.contiguous();
            for &(k, s, pad, d) in &[(3usize, 1usize, 1usize, 1usize), (2, 2, 0, 2), (3, 2, 2, 1)] {
                let p = params([1, k], [1, s], [0, pad], [1, d], groups);
                let Ok(out_shape) = im2col_out_shape(view.shape(), &p) else {
                    continue;
                };
                let a = im2col(&view, &p, &out_shape).unwrap().contiguous();
                let b = im2col(&dense, &p, &out_shape).unwrap().contiguous();
                let abits: Vec<u32> = a.as_slice().unwrap().iter().map(|v| v.to_bits()).collect();
                let bbits: Vec<u32> = b.as_slice().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(abits, bbits);
            }
        }
    }

    #[test]
    fn im2col_basic_no_pad_matches_naive_reference() {
        // 2x2 入力（1 チャンネル・1 バッチ）・kernel=2x2・stride=1・
        // padding=0 -> im2col は単一の 4 要素列。
        let x = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let p = params([2, 2], [1, 1], [0, 0], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![1, 1, 4, 1]);
        let col = im2col(&x, &p, &out_shape).unwrap();
        // K_g row-major (kh, kw): (0,0)=1, (0,1)=2, (1,0)=3, (1,1)=4
        assert_eq!(col.contiguous().as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn im2col_with_padding_writes_zero_for_out_of_bounds() {
        let x = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let p = params([3, 3], [1, 1], [1, 1], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        // Hout=Wout=2 (in=2,k=3,s=1,p=1,d=1 -> (2+2-3-1)/1+1 = 1+1=2)
        assert_eq!(out_shape, vec![1, 1, 9, 4]);
        let col = im2col(&x, &p, &out_shape).unwrap();
        let data = col.contiguous().as_slice().unwrap().to_vec();
        // 窓 (oh=0, ow=0) は入力左上 3x3 で中心が x[0,0]=1、その他は
        // padding。K_g の (kh,kw) 順で P=0 列を読む。
        // 座標: 入力位置 h = oh + kh - 1, w = ow + kw - 1
        for kh in 0..3usize {
            for kw in 0..3usize {
                let k_idx = kh * 3 + kw;
                let expected = match (kh, kw) {
                    (1, 1) => 1.0,
                    (1, 2) => 2.0,
                    (2, 1) => 3.0,
                    (2, 2) => 4.0,
                    _ => 0.0,
                };
                assert_eq!(data[k_idx * 4], expected, "kh={kh} kw={kw}");
            }
        }
    }

    #[test]
    fn im2col_dilation_and_groups() {
        // groups=2, Cin=2 (Cin_g=1 each), Cout unrelated here (im2col
        // doesn't need weight). 2x2 spatial, kernel=1x1, dilation
        // irrelevant for k=1 (kh-1=0).
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 2, 2, 2]).unwrap();
        let p = params([1, 1], [1, 1], [0, 0], [1, 1], 2);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![1, 2, 1, 4]);
        let col = im2col(&x, &p, &out_shape).unwrap();
        let data = col.contiguous().as_slice().unwrap().to_vec();
        // group 0 -> channel 0 (1,2,3,4), group 1 -> channel 1 (5,6,7,8)
        assert_eq!(&data[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&data[4..8], &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn im2col_empty_output_returns_empty_tensor() {
        let x = Tensor::new(Vec::<f32>::new(), &[0, 1, 3, 3]).unwrap();
        let p = params([3, 3], [1, 1], [0, 0], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![0, 1, 9, 1]);
        let col = im2col(&x, &p, &out_shape).unwrap();
        assert_eq!(col.numel(), 0);
    }

    #[test]
    fn col2im_is_adjoint_of_im2col_no_overlap() {
        // stride == kernel -> 窓が重ならないため col2im(im2col(x)) は
        // 恒等（padding 0）。
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]).unwrap();
        let p = params([2, 2], [2, 2], [0, 0], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        let col = im2col(&x, &p, &out_shape).unwrap();
        let back = col2im(&col, x.shape(), &p).unwrap();
        assert_eq!(
            back.contiguous().as_slice().unwrap(),
            x.contiguous().as_slice().unwrap()
        );
    }

    #[test]
    fn col2im_overlapping_windows_sum_contributions() {
        // stride=1 < kernel=2 -> 窓が重なるため col2im は
        // im2col の随伴（転置畳み込み）として重複加算する。
        // 入力 1x1 の x=1、kernel=2x2 stride=1 padding=0 -> Hout=Wout=... 実際は
        // 3x3 入力で検証する方が分かりやすいため 3x3 を使う。
        let x = Tensor::new(
            vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            &[1, 1, 3, 3],
        )
        .unwrap();
        let p = params([2, 2], [1, 1], [0, 0], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        let col = im2col(&x, &p, &out_shape).unwrap();
        // upstream = col 自体（d_input の伴に相当する検証として、
        // upstream をすべて 1.0 にした場合の重なり回数を検証する）。
        let ones = Tensor::new(vec![1.0f32; col.numel()], col.shape()).unwrap();
        let back = col2im(&ones, x.shape(), &p).unwrap();
        // 中心セル (1,1) は 4 つの窓すべてに含まれるため寄与 4。
        // 角セル (0,0) は 1 つの窓のみに含まれるため寄与 1。
        // 辺セル (0,1) は 2 つの窓に含まれるため寄与 2。
        let back_c = back.contiguous();
        let data = back_c.as_slice().unwrap();
        // clippy::identity_op（`0 * 3` 等のリテラル乗算除去提案）を避け
        // つつ (row, col) 座標であることを明示するための小関数。
        fn rc(row: usize, col: usize, width: usize) -> usize {
            row * width + col
        }
        assert_eq!(data[rc(0, 0, 3)], 1.0); // 角
        assert_eq!(data[rc(0, 1, 3)], 2.0); // 辺
        assert_eq!(data[rc(1, 1, 3)], 4.0); // 中心
    }

    #[test]
    fn col2im_coordinate_underflow_does_not_panic() {
        // 設計 doc §6.2「訂正 2」の回帰: H=3, kernel=3, padding=0,
        // dilation=1 では h + p_h - kh*d_h が負になる (h, kh) の組が
        // 存在する（例: h=0, kh=1 -> 0 + 0 - 1 = -1）。checked_sub に
        // よる早期スキップで panic せず正しく寄与なしとして扱われる
        // ことを確認する。
        let x: Tensor<f32> = Tensor::zeros(&[1, 1, 3, 3]).unwrap();
        let p = params([3, 3], [1, 1], [0, 0], [1, 1], 1);
        let out_shape = im2col_out_shape(x.shape(), &p).unwrap();
        let ones = Tensor::new(vec![1.0f32; out_shape.iter().product()], &out_shape).unwrap();
        let back = col2im(&ones, x.shape(), &p);
        assert!(back.is_ok());
    }

    fn params3d(
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> Conv3dParams {
        Conv3dParams::new(kernel_size, stride, padding, dilation, groups).unwrap()
    }

    #[test]
    fn im2col3d_basic_no_pad_matches_naive_reference() {
        // 2x2x2 入力（1 チャンネル・1 バッチ）・kernel=2x2x2・stride=1・
        // padding=0 -> im2col3d は単一の 8 要素列。
        let x = Tensor::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 2, 2],
        )
        .unwrap();
        let p = params3d([2, 2, 2], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![1, 1, 8, 1]);
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        assert_eq!(
            col.contiguous().as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn im2col3d_with_padding_writes_zero_for_out_of_bounds() {
        let x = Tensor::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 2, 2],
        )
        .unwrap();
        let p = params3d([1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        // Dout=Hout=Wout=4 (in=2,k=1,s=1,p=1,d=1 -> (2+2-0-1)/1+1=4)
        assert_eq!(out_shape, vec![1, 1, 1, 64]);
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        let data = col.contiguous().as_slice().unwrap().to_vec();
        // kernel=1x1x1 なので padding 位置以外はそのまま入力座標が写る。
        // P 軸は (od, oh, ow) row-major、od/oh/ow in [0,4)。入力位置に対応する
        // p_idx = ((od)*4 + oh)*4 + ow で od=1..2 が入力の d=0..1 に対応
        // （padding=1 のため入力座標 = out_idx - padding）。
        let mut nonzero_count = 0;
        for &v in &data {
            if v != 0.0 {
                nonzero_count += 1;
            }
        }
        assert_eq!(nonzero_count, 8, "入力 8 要素がそれぞれ 1 箇所ずつ写る");
    }

    #[test]
    fn im2col3d_dilation_and_groups() {
        let x = Tensor::new(
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
            &[1, 2, 2, 2, 2],
        )
        .unwrap();
        let p = params3d([1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1], 2);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![1, 2, 1, 8]);
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        let data = col.contiguous().as_slice().unwrap().to_vec();
        assert_eq!(&data[0..8], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(
            &data[8..16],
            &[9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
        );
    }

    #[test]
    fn im2col3d_empty_output_returns_empty_tensor() {
        let x = Tensor::new(Vec::<f32>::new(), &[0, 1, 3, 3, 3]).unwrap();
        let p = params3d([3, 3, 3], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        assert_eq!(out_shape, vec![0, 1, 27, 1]);
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        assert_eq!(col.numel(), 0);
    }

    #[test]
    fn col2im3d_is_adjoint_of_im2col3d_no_overlap() {
        // stride == kernel -> 窓が重ならないため col2im3d(im2col3d(x)) は
        // 恒等（padding 0）。
        let x = Tensor::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 2, 2],
        )
        .unwrap();
        let p = params3d([2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        let back = col2im3d(&col, x.shape(), &p).unwrap();
        assert_eq!(
            back.contiguous().as_slice().unwrap(),
            x.contiguous().as_slice().unwrap()
        );
    }

    #[test]
    fn col2im3d_overlapping_windows_sum_contributions() {
        // stride=1 < kernel=2 -> 窓が重なるため col2im3d は
        // im2col3d の随伴（転置畳み込み）として重複加算する。
        let x = Tensor::new(vec![1.0f32; 27], &[1, 1, 3, 3, 3]).unwrap();
        let p = params3d([2, 2, 2], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        let col = im2col3d(&x, &p, &out_shape).unwrap();
        let ones = Tensor::new(vec![1.0f32; col.numel()], col.shape()).unwrap();
        let back = col2im3d(&ones, x.shape(), &p).unwrap();
        let back_c = back.contiguous();
        let data = back_c.as_slice().unwrap();
        fn idx(d: usize, h: usize, w: usize, size: usize) -> usize {
            (d * size + h) * size + w
        }
        // 中心セル (1,1,1) は 2^3 = 8 個の窓すべてに含まれる。
        assert_eq!(data[idx(1, 1, 1, 3)], 8.0);
        // 角セル (0,0,0) は 1 個の窓のみに含まれる。
        assert_eq!(data[idx(0, 0, 0, 3)], 1.0);
        // 辺セル (0,0,1) は 2 個の窓に含まれる。
        assert_eq!(data[idx(0, 0, 1, 3)], 2.0);
    }

    #[test]
    fn col2im3d_coordinate_underflow_does_not_panic() {
        // 設計 doc §6.2「訂正 2」の回帰の 3D 版。
        let x: Tensor<f32> = Tensor::zeros(&[1, 1, 3, 3, 3]).unwrap();
        let p = params3d([3, 3, 3], [1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
        let out_shape = im2col3d_out_shape(x.shape(), &p).unwrap();
        let ones = Tensor::new(vec![1.0f32; out_shape.iter().product()], &out_shape).unwrap();
        let back = col2im3d(&ones, x.shape(), &p);
        assert!(back.is_ok());
    }
}
#[cfg(test)]
mod fast_path_tests {
    use super::*;

    /// `Tensor::get` だけで書いた参照（汎用ループと同じ規則）。
    fn ref_im2col(x: &Tensor<f32>, p: &Conv2dParams, out_shape: &[usize]) -> Vec<f32> {
        let s = x.shape();
        let [kh, kw] = p.kernel_size();
        let [sh, sw] = p.stride();
        let [ph, pw] = p.padding();
        let [dh, dw] = p.dilation();
        let (g, k_g, pp) = (out_shape[1], out_shape[2], out_shape[3]);
        let cin_g = s[1] / g;
        let w_out = conv_out_len(s[3], kw, sw, pw, dw).unwrap();
        let mut out = vec![0f32; out_shape.iter().product()];
        for n in 0..s[0] {
            for gi in 0..g {
                for ki in 0..k_g {
                    let (kw_, kh_, cg) = (ki % kw, (ki / kw) % kh, ki / kw / kh);
                    for pi in 0..pp {
                        let (oh, ow) = (pi / w_out, pi % w_out);
                        let h = im2col_input_pos(oh, sh, kh_, dh, ph);
                        let w = im2col_input_pos(ow, sw, kw_, dw, pw);
                        if let (Some(h), Some(w)) = (h, w)
                            && h < s[2]
                            && w < s[3]
                        {
                            out[((n * g + gi) * k_g + ki) * pp + pi] =
                                x.get(&[n, gi * cin_g + cg, h, w]).unwrap();
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn fast_path_matches_reference_bit_exact() {
        // (n, cin, h, w, groups, kernel, stride, padding, dilation)
        let cases = [
            (
                2usize,
                4usize,
                1usize,
                9usize,
                1usize,
                [1usize, 3],
                [1usize, 1],
                [0usize, 1],
                [1usize, 1],
            ),
            (2, 4, 5, 6, 2, [3, 2], [2, 1], [1, 2], [1, 2]),
            (1, 2, 3, 3, 1, [3, 3], [1, 1], [4, 4], [1, 1]),
            (3, 6, 1, 40, 3, [1, 5], [2, 3], [0, 2], [1, 2]),
            (4, 8, 40, 40, 2, [3, 3], [1, 1], [1, 1], [1, 1]),
        ];
        for (n, cin, h, w, g, k, s, pd, d) in cases {
            let len = n * cin * h * w;
            let data: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
            let x = Tensor::new(data, &[n, cin, h, w]).unwrap();
            let params = Conv2dParams::new(k, s, pd, d, g).unwrap();
            let out_shape = fandhe_ai_tensor_core::im2col_out_shape(x.shape(), &params).unwrap();
            let got = im2col(&x, &params, &out_shape).unwrap();
            let want = ref_im2col(&x, &params, &out_shape);
            assert_eq!(got.as_slice().unwrap().len(), want.len());
            for (a, b) in got.as_slice().unwrap().iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            // col2im: 汎用経路（非 contiguous 入力）との bit 一致。
            // [N,G,P,K] を contiguous に持ち transpose(2,3) した view を、同値の [N,G,K,P] と比べる。
            let dcol_len: usize = out_shape.iter().product();
            let (kg, pp) = (out_shape[2], out_shape[3]);
            let dcol_data: Vec<f32> = (0..dcol_len).map(|i| (i as f32 * 0.11).cos()).collect();
            let mut stored = vec![0f32; dcol_len];
            for b in 0..out_shape[0] * out_shape[1] {
                for ki in 0..kg {
                    for pi in 0..pp {
                        stored[(b * pp + pi) * kg + ki] = dcol_data[(b * kg + ki) * pp + pi];
                    }
                }
            }
            let dcol = Tensor::new(dcol_data, &out_shape).unwrap();
            let view = Tensor::new(stored, &[out_shape[0], out_shape[1], pp, kg])
                .unwrap()
                .transpose(2, 3)
                .unwrap();
            assert!(view.as_slice().is_none() || kg == 1 || pp == 1);
            let fast = col2im(&dcol, x.shape(), &params).unwrap();
            let slow = col2im(&view, x.shape(), &params).unwrap();
            for (a, b) in fast
                .as_slice()
                .unwrap()
                .iter()
                .zip(slow.as_slice().unwrap())
            {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn valid_out_range_matches_exhaustive_scan() {
        for in_len in 0..8usize {
            for stride in 1..4usize {
                for k in 0..5usize {
                    for dil in 1..3usize {
                        for pad in 0..7usize {
                            let Ok(out_len) = conv_out_len(in_len, k + 1, stride, pad, dil) else {
                                continue;
                            };
                            let r = valid_out_range(out_len, in_len, stride, k, dil, pad);
                            let want: Vec<usize> = (0..out_len)
                                .filter(|&ow| {
                                    im2col_input_pos(ow, stride, k, dil, pad)
                                        .is_some_and(|w| w < in_len)
                                })
                                .collect();
                            let got: Vec<usize> = r.collect();
                            assert_eq!(got, want, "{in_len} {stride} {k} {dil} {pad}");
                        }
                    }
                }
            }
        }
    }

    fn bits_of(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn strided_parallel_matches_reference_bitwise() {
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        // (n, c, l, groups)。入力は [n, l, c] を permute した転置 view（C3 と同型）。
        let shapes = [
            (1usize, 4usize, 9usize, 1usize),
            (2, 4, 12, 2),
            (3, 6, 7, 3),
            (8, 4, 5, 1),
        ];
        // (kernel, stride, padding, dilation)
        let wins = [
            (1usize, 1usize, 0usize, 1usize),
            (3, 1, 1, 1),
            (5, 2, 2, 1),
            (7, 3, 3, 2),
            (3, 2, 5, 1),
            (7, 1, 9, 1),
        ];
        for &(n, c, l, g) in &shapes {
            let data: Vec<f32> = (0..n * l * c).map(|v| (v as f32 * 0.37).sin()).collect();
            let base = Tensor::new(data, &[n, l, 1, c]).unwrap();
            let view = base.permute(&[0, 3, 2, 1]).unwrap();
            let dense = view.contiguous();
            for &(k, s, pd, d) in &wins {
                let p = Conv2dParams::new([1, k], [1, s], [0, pd], [1, d], g).unwrap();
                let Ok(out_shape) = fandhe_ai_tensor_core::im2col_out_shape(view.shape(), &p)
                else {
                    continue;
                };
                let want = bits_of(&ref_im2col(&view, &p, &out_shape));
                let dense_out = im2col_impl(&dense, &p, &out_shape, Some(false)).unwrap();
                assert_eq!(want, bits_of(dense_out.as_slice().unwrap()));
                for pool in [&pool1, &pool4] {
                    for force in [false, true] {
                        let got = pool
                            .install(|| im2col_impl(&view, &p, &out_shape, Some(force)).unwrap());
                        assert_eq!(want, bits_of(got.contiguous().as_slice().unwrap()));
                    }
                }
            }
        }
    }

    #[test]
    fn strided_c3_shape_default_path_matches_reference() {
        let (n, c, l) = (64usize, 16usize, 256usize);
        let data: Vec<f32> = (0..n * l * c).map(|v| (v as f32 * 0.11).cos()).collect();
        let base = Tensor::new(data, &[n, l, 1, c]).unwrap();
        let view = base.permute(&[0, 3, 2, 1]).unwrap();
        for k in [3usize, 5, 7] {
            let p = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
            let out_shape = fandhe_ai_tensor_core::im2col_out_shape(view.shape(), &p).unwrap();
            let got = im2col(&view, &p, &out_shape).unwrap();
            let want = ref_im2col(&view, &p, &out_shape);
            assert_eq!(
                bits_of(&want),
                bits_of(got.contiguous().as_slice().unwrap())
            );
        }
    }
}
