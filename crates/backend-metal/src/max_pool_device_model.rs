//! 常駐チェーンの MaxPool2d（`BackendOps::max_pool2d_{forward,backward}_device_tracked` の Metal 実装。
//! イシュー #4515・親 #4488）の検査・dispatch 計画と、backward カーネルのホスト逐語モデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::max_pool2d_{forward,backward}_device_impl`（macOS 限定）が、**最初の
//! 確保・encode より前**に [`plan_max_pool2d_forward_device`]・[`plan_max_pool2d_backward_device`] を
//! 呼んで全検査（A03・A04）を済ませる。`conv_forward_model`・`pooling_model` と同じ設計判断で
//! `objc2` 系 FFI に触れないため `cfg(target_os)` を付けず、検査と数値モデルを Linux（CI）で検証できる。
//!
//! # backward カーネルのホスト逐語モデル
//! [`max_pool2d_backward_model`] は `shaders/pooling_backward.metal::max_pool2d_backward_f32` の逐語再現
//! （窓範囲の計算・勝者の再計算・加算順・初期値・丸め）で、Tape 経路（`Op::MaxPool2d` の VJP =
//! `[N*C, H*W]` 上の `scatter` Add）の参照である `max_pool2d_model`（索引）＋`scatter_model`（Add）の
//! 合成と bit 一致することを単体テストで固定する（GPU の挙動の検証ではない。実機は `#[ignore]` の
//! `tests/max_pool2d_device_real_device.rs`）。
//!
//! # 範囲（承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-6・MT-7）
//! 新規 `unsafe` は持たない。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Pool2dParams, ShapeError, pool2d_out_shape};

use crate::conv_forward_model::ViewSpec;
use crate::pooling_model::{self, PoolDims, PoolingPrepareError};
use crate::soft_f64::{add_f64_bits, narrow_f64_bits, widen_f32_bits};

/// forward の計画。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct MaxPoolForwardPlan {
    pub out_shape: Vec<usize>,
    pub out_numel: usize,
    pub dims: PoolDims,
}

/// backward の計画。検査はすべて済んでいる。`x_off`／`x_end`／`g_off`／`g_end` は
/// カーネルへ渡す view の起点と終端（要素単位。裏のバッファの論理長を超えない）。
#[derive(Debug, Clone)]
pub struct MaxPoolBackwardPlan {
    pub in_shape: Vec<usize>,
    pub in_numel: usize,
    pub out_numel: usize,
    pub dims: PoolDims,
    pub x_off: u32,
    pub x_end: u32,
    pub g_off: u32,
    pub g_end: u32,
}

fn numel(shape: &[usize]) -> Result<usize, BackendError> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))
}

/// 常駐経路にホストフォールバックはない。u32 上限超過は黙って別経路へ落とさず `Unsupported`、
/// 形状の不正は `InvalidArgument` で拒否する。
fn map_prepare_error(what: &str, err: PoolingPrepareError) -> BackendError {
    match err {
        PoolingPrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(format!("{what}: {err}"))
        }
        _ => BackendError::InvalidArgument(format!("{what}: {err}")),
    }
}

/// 共通の形状検査と [`PoolDims`] 導出（forward・backward で共有）。
fn derive_checked(
    what: &str,
    in_shape: &[usize],
    params: &Pool2dParams,
) -> Result<(Vec<usize>, PoolDims), BackendError> {
    let out_shape = pool2d_out_shape(in_shape, params).map_err(BackendError::ShapeMismatch)?;
    // `H·W <= i32::MAX`（索引契約）。空バッチでも素通りさせない（`pool2d_out_shape` は検出できない）。
    pooling_model::check_max_index_range(in_shape[2], in_shape[3])
        .map_err(BackendError::ShapeMismatch)?;
    let [kh, kw] = params.kernel_size();
    let [sh, sw] = params.stride();
    let [ph, pw] = params.padding();
    let [dh, dw] = params.dilation();
    let dims = pooling_model::derive_pool_dims(
        in_shape,
        (kh, kw),
        (sh, sw),
        (ph, pw),
        (dh, dw),
        false,
        true,
    )
    .map_err(|e| map_prepare_error(what, e))?;
    if dims.h_out as usize != out_shape[2] || dims.w_out as usize != out_shape[3] {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: derived output extent ({}, {}) != pool2d_out_shape {out_shape:?}",
            dims.h_out, dims.w_out
        )));
    }
    Ok((out_shape, dims))
}

/// forward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。`in_len` は入力
/// `DeviceBuffer` の論理長（要素数）で、`in_shape` の要素数と等しいこと。
pub fn plan_max_pool2d_forward_device(
    in_shape: &[usize],
    in_len: usize,
    params: &Pool2dParams,
) -> Result<MaxPoolForwardPlan, BackendError> {
    const WHAT: &str = "max_pool2d_forward_device";
    let (out_shape, dims) = derive_checked(WHAT, in_shape, params)?;
    let in_numel = numel(in_shape)?;
    if in_len != in_numel {
        return Err(BackendError::InvalidArgument(format!(
            "{WHAT}: input buffer length {in_len} != numel(input) {in_numel}"
        )));
    }
    let out_numel = numel(&out_shape)?;
    Ok(MaxPoolForwardPlan {
        out_shape,
        out_numel,
        dims,
    })
}

fn view_range(
    what: &str,
    name: &str,
    v: &ViewSpec<'_>,
    n: usize,
) -> Result<(u32, u32), BackendError> {
    if n == 0 {
        return Ok((0, 0));
    }
    let end = v.offset.checked_add(n).ok_or_else(|| {
        BackendError::InvalidArgument(format!("{what}: {name} view range overflows"))
    })?;
    if end > v.buf_len {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: {name} view range [{}, {end}) exceeds backing buffer length {}",
            v.offset, v.buf_len
        )));
    }
    match (u32::try_from(v.offset), u32::try_from(end)) {
        (Ok(o), Ok(e)) => Ok((o, e)),
        _ => Err(BackendError::Unsupported(format!(
            "{what}: {name} view range [{}, {end}) exceeds the u32 kernel argument limit",
            v.offset
        ))),
    }
}

/// backward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。`input` は層の入力
/// `[N, C, H, W]` の view、`g` は出力勾配 `[N, C, Hout, Wout]` の view。
pub fn plan_max_pool2d_backward_device(
    input: ViewSpec<'_>,
    g: ViewSpec<'_>,
    params: &Pool2dParams,
) -> Result<MaxPoolBackwardPlan, BackendError> {
    const WHAT: &str = "max_pool2d_backward_device";
    let (out_shape, dims) = derive_checked(WHAT, input.shape, params)?;
    if g.shape != out_shape.as_slice() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: g.shape.to_vec(),
            rhs: out_shape,
        }));
    }
    let in_numel = numel(input.shape)?;
    let out_numel = numel(&out_shape)?;
    let (x_off, x_end) = view_range(WHAT, "input", &input, in_numel)?;
    let (g_off, g_end) = view_range(WHAT, "g", &g, out_numel)?;
    Ok(MaxPoolBackwardPlan {
        in_shape: input.shape.to_vec(),
        in_numel,
        out_numel,
        dims,
        x_off,
        x_end,
        g_off,
        g_end,
    })
}

/// 1 軸ぶんの「位置 `pos` を含みうる窓番号の範囲」`[lo, hi]`（保守的。`lo > hi` なら空）。
/// `shaders/pooling_backward.metal` の `oh_lo`／`oh_hi`（`ow_lo`／`ow_hi`）の逐語再現。
/// 窓 `o` のタップ `k` は `o*s + k*d - p` なので、位置 `pos` を含む窓は
/// `o*s ∈ [pos + p - (k-1)*d, pos + p]` を満たす。
fn window_bounds(pos: i64, p: i64, k: i64, d: i64, s: i64, out_len: i64) -> (i64, i64) {
    let mut t = pos + p - (k - 1) * d;
    if t < 0 {
        t = 0;
    }
    let lo = (t + s - 1) / s;
    let mut hi = (pos + p) / s;
    if hi > out_len - 1 {
        hi = out_len - 1;
    }
    (lo, hi)
}

/// `shaders/pooling_backward.metal::max_pool2d_backward_f32` のホスト側逐語モデル。
/// `x`・`g` は view の裏のバッファ全体、`x_off`・`g_off` は view の起点（要素）。
/// 範囲外の読み取りはカーネルと同じく当該窓を飛ばす（計画が防ぐため通常は到達しない）。
pub fn max_pool2d_backward_model(
    x: &[f32],
    x_off: usize,
    g: &[f32],
    g_off: usize,
    dims: &PoolDims,
) -> Vec<f32> {
    let (h_in, w_in) = (dims.h_in as i64, dims.w_in as i64);
    let (h_out, w_out) = (dims.h_out as i64, dims.w_out as i64);
    let (kh, kw) = (dims.kh as i64, dims.kw as i64);
    let (sh, sw) = (dims.sh as i64, dims.sw as i64);
    let (ph, pw) = (dims.ph as i64, dims.pw as i64);
    let (dh, dw) = (dims.dh as i64, dims.dw as i64);
    let planes = dims.n as usize * dims.c as usize;
    let hw_in = (h_in * w_in) as usize;
    let hw_out = (h_out * w_out) as usize;
    let mut dx = vec![0.0f32; planes * hw_in];

    for plane in 0..planes {
        for h in 0..h_in {
            for w in 0..w_in {
                let own_idx = h * w_in + w;
                let (oh_lo, oh_hi) = window_bounds(h, ph, kh, dh, sh, h_out);
                let (ow_lo, ow_hi) = window_bounds(w, pw, kw, dw, sw, w_out);
                let mut acc = widen_f32_bits(0);
                let mut oh = oh_lo;
                while oh <= oh_hi {
                    let mut ow = ow_lo;
                    while ow <= ow_hi {
                        let mut best = 0.0f32;
                        let mut best_idx = 0i64;
                        let mut first = true;
                        let mut in_range = true;
                        for kh_i in 0..kh {
                            let ih = oh * sh + kh_i * dh - ph;
                            if ih < 0 || ih >= h_in {
                                continue;
                            }
                            for kw_i in 0..kw {
                                let iw = ow * sw + kw_i * dw - pw;
                                if iw < 0 || iw >= w_in {
                                    continue;
                                }
                                let x_pos = x_off + plane * hw_in + (ih * w_in + iw) as usize;
                                let Some(&v) = x.get(x_pos) else {
                                    in_range = false;
                                    continue;
                                };
                                let this_idx = ih * w_in + iw;
                                if first {
                                    best = v;
                                    best_idx = this_idx;
                                    first = false;
                                } else if v > best || (v.is_nan() && !best.is_nan()) {
                                    best = v;
                                    best_idx = this_idx;
                                }
                            }
                        }
                        if in_range && best_idx == own_idx {
                            let g_pos = g_off + plane * hw_out + (oh * w_out + ow) as usize;
                            if let Some(&gv) = g.get(g_pos) {
                                acc = add_f64_bits(acc, widen_f32_bits(gv.to_bits()));
                            }
                        }
                        ow += 1;
                    }
                    oh += 1;
                }
                dx[plane * hw_in + (h * w_in + w) as usize] = f32::from_bits(narrow_f64_bits(acc));
            }
        }
    }
    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gather_scatter_model::scatter_model;
    use crate::pooling_model::{derive_pool_dims, max_pool2d_model};
    use fandhe_ai_tensor_core::ScatterReduce;

    fn params(k: [usize; 2], s: Option<[usize; 2]>, p: [usize; 2], d: [usize; 2]) -> Pool2dParams {
        Pool2dParams::new(k, s, p, d).unwrap()
    }

    /// NaN はクラス一致、それ以外は bit 完全一致。
    fn same(a: f32, b: f32) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// タイ・±0・±inf を含む入力値の表（`with_nan` なら NaN も含む）。
    fn gen_x(n: usize, seed: u64, with_nan: bool) -> Vec<f32> {
        let table: &[f32] = &[
            -2.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            1.0,
            2.0,
            0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            3.25,
            -3.25,
        ];
        let mut s = seed;
        (0..n)
            .map(|_| {
                let r = lcg(&mut s);
                if with_nan && r.is_multiple_of(11) {
                    f32::NAN
                } else {
                    table[(r as usize) % table.len()]
                }
            })
            .collect()
    }

    /// 打ち消し合う和・±0・非正規化を含む `g`（ホストのモデル同士の比較に限る）。
    fn gen_g(n: usize, seed: u64) -> Vec<f32> {
        let table: &[f32] = &[1e30, -1e30, 1.0, -0.0, 0.0, 0.1, -0.3, 1e-40, 2.5, -1.0];
        let mut s = seed;
        (0..n)
            .map(|_| table[(lcg(&mut s) as usize) % table.len()])
            .collect()
    }

    /// Tape 経路の参照: 索引を `max_pool2d_model` で求め、`[N*C, H*W]` 上で `scatter_model`（Add）する。
    fn tape_reference(x: &[f32], g: &[f32], dims: &PoolDims) -> Vec<f32> {
        let (vals, idx) = max_pool2d_model(x, dims).unwrap();
        assert_eq!(vals.len(), g.len());
        let nc = (dims.n * dims.c) as usize;
        let hw = (dims.h_in * dims.w_in) as usize;
        let ohw = (dims.h_out * dims.w_out) as usize;
        let zeros = vec![0.0f32; nc * hw];
        scatter_model(
            &zeros,
            &[nc, hw],
            &idx,
            &[nc, ohw],
            g,
            1,
            ScatterReduce::Add,
        )
        .unwrap()
    }

    struct Case {
        shape: [usize; 4],
        k: [usize; 2],
        s: Option<[usize; 2]>,
        p: [usize; 2],
        d: [usize; 2],
    }

    fn cases() -> Vec<Case> {
        let c = |shape, k, s, p, d| Case { shape, k, s, p, d };
        vec![
            c([1, 1, 4, 4], [2, 2], None, [0, 0], [1, 1]),
            c([2, 3, 5, 5], [3, 3], Some([1, 1]), [0, 0], [1, 1]),
            c([1, 2, 7, 6], [3, 3], Some([2, 2]), [1, 1], [1, 1]),
            c([2, 2, 8, 8], [2, 2], Some([1, 1]), [0, 0], [2, 2]),
            c([1, 3, 6, 9], [2, 3], Some([2, 3]), [1, 1], [1, 1]),
            c([1, 1, 3, 3], [3, 3], Some([3, 3]), [0, 0], [1, 1]),
            c([3, 2, 5, 7], [3, 2], Some([1, 2]), [1, 1], [1, 2]),
            c([1, 4, 1, 5], [1, 3], Some([1, 1]), [0, 1], [1, 1]),
            c([2, 1, 9, 9], [4, 4], Some([2, 2]), [2, 2], [1, 1]),
        ]
    }

    #[test]
    fn backward_model_matches_tape_composition_bitwise() {
        for (ci, c) in cases().iter().enumerate() {
            for with_nan in [false, true] {
                let p = params(c.k, c.s, c.p, c.d);
                let dims = derive_pool_dims(
                    &c.shape,
                    (c.k[0], c.k[1]),
                    {
                        let s = p.stride();
                        (s[0], s[1])
                    },
                    (c.p[0], c.p[1]),
                    (c.d[0], c.d[1]),
                    false,
                    true,
                )
                .unwrap();
                let n_in: usize = c.shape.iter().product();
                let n_out = dims.numel_out as usize;
                let x = gen_x(n_in, 1000 + ci as u64, with_nan);
                let g = gen_g(n_out, 77 + ci as u64);
                let want = tape_reference(&x, &g, &dims);
                let got = max_pool2d_backward_model(&x, 0, &g, 0, &dims);
                assert_eq!(want.len(), got.len());
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    assert!(
                        same(*a, *b),
                        "case {ci} nan={with_nan} i={i}: tape={a:?} model={b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn backward_model_honors_view_offsets() {
        let c = &cases()[2];
        let p = params(c.k, c.s, c.p, c.d);
        let s = p.stride();
        let dims = derive_pool_dims(
            &c.shape,
            (c.k[0], c.k[1]),
            (s[0], s[1]),
            (c.p[0], c.p[1]),
            (c.d[0], c.d[1]),
            false,
            true,
        )
        .unwrap();
        let n_in: usize = c.shape.iter().product();
        let n_out = dims.numel_out as usize;
        let x = gen_x(n_in, 5, false);
        let g = gen_g(n_out, 6);
        let (xo, go) = (7usize, 3usize);
        let mut xbuf = vec![f32::NAN; xo];
        xbuf.extend_from_slice(&x);
        xbuf.extend(std::iter::repeat_n(f32::NAN, 5));
        let mut gbuf = vec![f32::NAN; go];
        gbuf.extend_from_slice(&g);
        gbuf.extend(std::iter::repeat_n(f32::NAN, 2));
        let want = max_pool2d_backward_model(&x, 0, &g, 0, &dims);
        let got = max_pool2d_backward_model(&xbuf, xo, &gbuf, go, &dims);
        for (a, b) in want.iter().zip(&got) {
            assert!(same(*a, *b));
        }
    }

    /// 窓が重なる全勝ちの構成: 勝者が 1 窓だけの要素でも `+0 + (-0) = +0` を保つ（bit コピーへ近道しない）。
    #[test]
    fn single_contribution_negative_zero_becomes_positive_zero() {
        let p = params([2, 2], None, [0, 0], [1, 1]);
        let s = p.stride();
        let dims = derive_pool_dims(
            &[1, 1, 2, 2],
            (2, 2),
            (s[0], s[1]),
            (0, 0),
            (1, 1),
            false,
            true,
        )
        .unwrap();
        let x = [1.0f32, 0.0, 0.0, 0.0];
        let g = [-0.0f32];
        let got = max_pool2d_backward_model(&x, 0, &g, 0, &dims);
        assert_eq!(got[0].to_bits(), 0.0f32.to_bits());
        let want = tape_reference(&x, &g, &dims);
        assert_eq!(want[0].to_bits(), got[0].to_bits());
    }

    #[test]
    fn special_value_sums_match_tape() {
        // 1×1 出力・全要素が同値（タイ先勝ち）・NaN 入力・打ち消し合う和を 1 つの plane で。
        let p = params([3, 3], Some([1, 1]), [1, 1], [1, 1]);
        let s = p.stride();
        let dims = derive_pool_dims(
            &[1, 1, 3, 3],
            (3, 3),
            (s[0], s[1]),
            (1, 1),
            (1, 1),
            false,
            true,
        )
        .unwrap();
        let x = [5.0f32; 9];
        let g = [1e30f32, -1e30, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let want = tape_reference(&x, &g, &dims);
        let got = max_pool2d_backward_model(&x, 0, &g, 0, &dims);
        for (a, b) in want.iter().zip(&got) {
            assert!(same(*a, *b), "{a:?} vs {b:?}");
        }
        let mut xn = [1.0f32; 9];
        xn[4] = f32::NAN;
        xn[7] = f32::NAN;
        let want = tape_reference(&xn, &g, &dims);
        let got = max_pool2d_backward_model(&xn, 0, &g, 0, &dims);
        for (a, b) in want.iter().zip(&got) {
            assert!(same(*a, *b), "{a:?} vs {b:?}");
        }
    }

    /// 保守的な窓範囲が、位置を含む窓を取りこぼさないことを全窓走査と突き合わせる。
    #[test]
    fn window_bounds_never_miss_a_containing_window() {
        for len in 1..=7i64 {
            for k in 1..=4i64 {
                for s in 1..=3i64 {
                    for d in 1..=3i64 {
                        for p in 0..=(k / 2) {
                            let Ok(dims) = derive_pool_dims(
                                &[1, 1, len as usize, 1],
                                (k as usize, 1),
                                (s as usize, 1),
                                (p as usize, 0),
                                (d as usize, 1),
                                false,
                                true,
                            ) else {
                                continue;
                            };
                            let out_len = dims.h_out as i64;
                            for pos in 0..len {
                                let (lo, hi) = window_bounds(pos, p, k, d, s, out_len);
                                for o in 0..out_len {
                                    let contains = (0..k).any(|ki| o * s + ki * d - p == pos);
                                    if contains {
                                        assert!(
                                            lo <= o && o <= hi,
                                            "miss: len={len} k={k} s={s} d={d} p={p} pos={pos} o={o} [{lo},{hi}]"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn vs<'a>(shape: &'a [usize], offset: usize, buf_len: usize) -> ViewSpec<'a> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    #[test]
    fn forward_plan_accepts_valid_and_rejects_invalid() {
        let p = params([2, 2], None, [0, 0], [1, 1]);
        let plan = plan_max_pool2d_forward_device(&[2, 3, 4, 4], 96, &p).unwrap();
        assert_eq!(plan.out_shape, vec![2, 3, 2, 2]);
        assert_eq!(plan.out_numel, 24);
        // rank
        assert!(matches!(
            plan_max_pool2d_forward_device(&[2, 3, 4], 24, &p),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 論理長の不一致
        assert!(matches!(
            plan_max_pool2d_forward_device(&[2, 3, 4, 4], 95, &p),
            Err(BackendError::InvalidArgument(_))
        ));
        // 空窓構成（kernel == 2 && dilation > 入力長）
        let bad = params([2, 2], None, [0, 0], [5, 1]);
        assert!(plan_max_pool2d_forward_device(&[1, 1, 4, 4], 16, &bad).is_err());
        // 空バッチは計画できる（out_numel == 0）
        let plan = plan_max_pool2d_forward_device(&[0, 3, 4, 4], 0, &p).unwrap();
        assert_eq!(plan.out_numel, 0);
        // 空バッチでも H·W > i32::MAX は拒否する
        let w = i32::MAX as usize + 1;
        let one = params([1, 1], None, [0, 0], [1, 1]);
        assert!(matches!(
            plan_max_pool2d_forward_device(&[0, 1, 1, w], 0, &one),
            Err(BackendError::ShapeMismatch(
                ShapeError::IndexRangeOverflow { .. }
            ))
        ));
    }

    #[test]
    fn backward_plan_checks_shapes_ranges_and_limits() {
        let p = params([2, 2], None, [0, 0], [1, 1]);
        let ish = [2usize, 3, 4, 4];
        let gsh = [2usize, 3, 2, 2];
        let plan =
            plan_max_pool2d_backward_device(vs(&ish, 5, 5 + 96), vs(&gsh, 2, 2 + 24), &p).unwrap();
        assert_eq!((plan.x_off, plan.x_end), (5, 101));
        assert_eq!((plan.g_off, plan.g_end), (2, 26));
        assert_eq!(plan.in_numel, 96);
        // g の shape 不一致
        let bad_g = [2usize, 3, 2, 3];
        assert!(matches!(
            plan_max_pool2d_backward_device(vs(&ish, 0, 96), vs(&bad_g, 0, 36), &p),
            Err(BackendError::ShapeMismatch(_))
        ));
        // view の範囲外
        assert!(matches!(
            plan_max_pool2d_backward_device(vs(&ish, 1, 96), vs(&gsh, 0, 24), &p),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan_max_pool2d_backward_device(vs(&ish, 0, 96), vs(&gsh, 1, 24), &p),
            Err(BackendError::InvalidArgument(_))
        ));
        // checked_add の桁あふれ
        assert!(matches!(
            plan_max_pool2d_backward_device(
                vs(&ish, usize::MAX - 3, usize::MAX),
                vs(&gsh, 0, 24),
                &p
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        // u32 上限（offset が u32 を超える）
        let big = u32::MAX as usize + 10;
        assert!(matches!(
            plan_max_pool2d_backward_device(vs(&ish, big, big + 96), vs(&gsh, 0, 24), &p),
            Err(BackendError::Unsupported(_))
        ));
        // rank 不一致
        let r3 = [2usize, 3, 4];
        assert!(matches!(
            plan_max_pool2d_backward_device(vs(&r3, 0, 24), vs(&gsh, 0, 24), &p),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 空（N == 0）は計画できる
        let ish0 = [0usize, 3, 4, 4];
        let gsh0 = [0usize, 3, 2, 2];
        let plan = plan_max_pool2d_backward_device(vs(&ish0, 0, 0), vs(&gsh0, 0, 0), &p).unwrap();
        assert_eq!((plan.in_numel, plan.out_numel), (0, 0));
    }
}
