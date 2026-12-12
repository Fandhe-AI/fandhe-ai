//! conv1d → relu → マスク加算 → 時間軸 max の融合 Op の CPU 実装（`docs/autodiff-conv-pool-fused-op-design.md`）。
//!
//! - 順伝播 [`forward`]: im2col なしの 1 パス（GEMM タイル → bias → relu → マスク → max）。
//!   eager の合成（[`forward_composed`]）と `to_bits` 一致する契約
//! - mask の後ろ側 pad は、上界の検査（5e8 未満）を通った n だけ計算を省く。通らなければ全位置を計算する
//! - 疎な逆伝播 [`sparse_backward_par`]: `conv_pool_ref::sparse_backward_ref` と bit 一致する並列版。
//!   出力側（dW・db は o、dX は n）だけを `par_chunks_mut` で分け、要素ごとの加算順・f64 昇格・
//!   最後の 1 回の downcast は参照核と同一。スレッド数に依らず結果は変わらない
//!
//! 検証は参照核に委ね、契約外の入力は型付きエラーで返す（panic しない）。

use fandhe_ai_tensor_core::conv_pool_ref::{
    ConvPoolForward, ConvPoolGrads, ConvPoolNeed, sparse_backward_ref,
};
use fandhe_ai_tensor_core::{BackendError, BackendOps, Conv2dParams, ShapeError, Tensor};
use rayon::prelude::*;

mod one_pass;
use crate::gemm_blis::microkernel::Microkernel;
pub use one_pass::OnePassKernel;
use one_pass::{Dims, Problem, Scratch};

/// 1 パスの K 分割幅。
const KC: usize = one_pass::KC;

/// dW・db で 1 タスクが担う出力チャネル数。
const O_GROUP: usize = 4;
/// 作業量（`N·C·k·T_out + O·C·k`）がこれ未満なら参照核へ委譲する（性能だけの閾値。結果は同一）。
const MIN_PAR_ELEMS: usize = 1 << 15;

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    shape_err(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

/// 1 パスを使うか（ロールバック用。false なら常に合成版）。
const ONE_PASS_ENABLED: bool = true;

/// 形の検証（rank・C・N < 2・t_out・bias・mask・`C·k` の overflow）。
fn validate(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<Dims, BackendError> {
    let (xs, ws) = (x.shape(), w.shape());
    if xs.len() != 3 || ws.len() != 3 || xs[1] != ws[1] {
        return Err(mismatch(xs, ws));
    }
    let (n, c, t) = (xs[0], xs[1], xs[2]);
    let (o, k) = (ws[0], ws[2]);
    if n < 2 {
        return Err(BackendError::Unsupported(
            "conv1d_relu_add_max_forward: N < 2 is outside the contract".into(),
        ));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    if b.is_some_and(|b| b.shape() != [o]) {
        return Err(mismatch(b.map_or(&[], |b| b.shape()), &[o]));
    }
    let ms = mask.shape();
    if ms.len() != 3 || ms[0] != n || ms[2] != t_out || (ms[1] != 1 && ms[1] != o) {
        return Err(mismatch(ms, &[n, o, t_out]));
    }
    let ck = c
        .checked_mul(k)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    Ok(Dims {
        n,
        c,
        t,
        o,
        k,
        t_out,
        ck,
    })
}

/// 順伝播。呼び出し元は `precheck` 済みの前提だが、形の崩れは `ShapeMismatch`、N < 2 は `Unsupported` で返す。
///
/// im2col なしの 1 パス（`one_pass`）を使う。退化した形（o・`C·k`・t_out のいずれかが 0）や
/// 連続化できない入力は合成版（[`forward_composed`]）へ回す。
pub fn forward(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<ConvPoolForward, BackendError> {
    let d = validate(x, w, b, mask, padding)?;
    if ONE_PASS_ENABLED && d.o > 0 && d.ck > 0 {
        let args = OnePassArgs {
            x,
            w,
            b,
            mask,
            padding,
            d,
            kc: KC,
        };
        if let Some(r) = one_pass_dispatch(&args, OnePassKernel::Auto)? {
            return Ok(r);
        }
    }
    forward_composed(ops, x, w, b, mask, padding)
}

/// テスト・計測用。カーネルと K 分割幅を指定して 1 パスを実行する。
/// 退化形・連続化できない入力・ホストで使えないカーネルの指定は `Ok(None)`。`kc == 0` は `InvalidArgument`。
#[doc(hidden)]
pub fn forward_one_pass_with(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
    kernel: OnePassKernel,
    kc: usize,
) -> Result<Option<ConvPoolForward>, BackendError> {
    if kc == 0 {
        return Err(BackendError::InvalidArgument(
            "forward_one_pass_with: kc must be >= 1".into(),
        ));
    }
    let d = validate(x, w, b, mask, padding)?;
    if d.o == 0 || d.ck == 0 {
        return Ok(None);
    }
    one_pass_dispatch(
        &OnePassArgs {
            x,
            w,
            b,
            mask,
            padding,
            d,
            kc,
        },
        kernel,
    )
}

struct OnePassArgs<'a> {
    x: &'a Tensor<f32>,
    w: &'a Tensor<f32>,
    b: Option<&'a Tensor<f32>>,
    mask: &'a Tensor<f32>,
    padding: usize,
    d: Dims,
    kc: usize,
}

/// 連続化した入力の借用（pack 前）。
struct Inputs<'a> {
    xs: &'a [f32],
    ws: &'a [f32],
    bias: Option<&'a [f32]>,
    ms: &'a [f32],
    mask_o: usize,
    padding: usize,
    d: Dims,
    kc: usize,
}

fn one_pass_dispatch(
    a: &OnePassArgs<'_>,
    kernel: OnePassKernel,
) -> Result<Option<ConvPoolForward>, BackendError> {
    let (xv, wv, mv) = (a.x.contiguous(), a.w.contiguous(), a.mask.contiguous());
    let bv = a.b.map(Tensor::contiguous);
    let (Some(xs), Some(ws), Some(ms)) = (xv.as_slice(), wv.as_slice(), mv.as_slice()) else {
        return Ok(None);
    };
    let bias = match &bv {
        None => None,
        Some(t) => match t.as_slice() {
            Some(s) => Some(s),
            None => return Ok(None),
        },
    };
    let inp = Inputs {
        xs,
        ws,
        bias,
        ms,
        mask_o: a.mask.shape()[1],
        padding: a.padding,
        d: a.d,
        kc: a.kc,
    };
    let Some((pooled, arg)) = run_selected(&inp, kernel)? else {
        return Ok(None);
    };
    let d = a.d;
    let dense_bwd = pooled.iter().any(|v| !v.is_finite());
    Ok(Some(ConvPoolForward {
        pooled: Tensor::new(pooled, &[d.n, d.o]).map_err(shape_err)?,
        arg: Tensor::new(arg, &[d.n, d.o]).map_err(shape_err)?,
        dense_bwd,
    }))
}

type Pair = (Vec<f32>, Vec<i32>);

/// SME を候補にする最小の出力チャネル数・畳み込み長（`C·k`）。Mac mini M4 の C3 の形（o=128, ck=192〜448）で実測。
#[cfg(any(target_arch = "aarch64", test))]
const SME_MIN_O: usize = 128;
#[cfg(any(target_arch = "aarch64", test))]
const SME_MIN_CK: usize = 192;

/// 形が実測範囲か（純関数）。
#[cfg(any(target_arch = "aarch64", test))]
fn sme_shape_eligible(o: usize, ck: usize) -> bool {
    o >= SME_MIN_O && ck >= SME_MIN_CK
}

/// 本番ゲートと形がそろったときだけ SME を候補にする（ゲート OFF なら融合 Op も NEON に戻る）。
#[cfg(any(target_arch = "aarch64", test))]
fn sme_selected(production: bool, o: usize, ck: usize) -> bool {
    production && sme_shape_eligible(o, ck)
}

fn run_selected(inp: &Inputs<'_>, kernel: OnePassKernel) -> Result<Option<Pair>, BackendError> {
    use crate::gemm_blis::microkernel as mk;
    let r = match kernel {
        OnePassKernel::Auto => return run_auto(inp).map(Some),
        OnePassKernel::Scalar => run_kernel(mk::ScalarKernel, inp)?,
        #[cfg(target_arch = "x86_64")]
        OnePassKernel::Avx2 => match mk::Avx2Kernel::try_new() {
            Some(k) => run_kernel(k, inp)?,
            None => return Ok(None),
        },
        #[cfg(all(target_arch = "x86_64", avx512_stable))]
        OnePassKernel::Avx512 => match mk::Avx512Kernel::try_new() {
            Some(k) => run_kernel(k, inp)?,
            None => return Ok(None),
        },
        #[cfg(target_arch = "aarch64")]
        OnePassKernel::Neon => run_kernel(mk::NeonKernel, inp)?,
        #[cfg(target_arch = "aarch64")]
        OnePassKernel::Sme => match mk::SmeKernel::try_new() {
            Some(k) => run_kernel(k, inp)?,
            None => return Ok(None),
        },
    };
    Ok(Some(r))
}

/// ホストに合わせた選択（x86_64: AVX-512 → AVX2 → スカラー）。
#[cfg(target_arch = "x86_64")]
fn run_auto(inp: &Inputs<'_>) -> Result<Pair, BackendError> {
    use crate::gemm_blis::microkernel as mk;
    #[cfg(avx512_stable)]
    if let Some(k) = mk::Avx512Kernel::try_new() {
        return run_kernel(k, inp);
    }
    if let Some(k) = mk::Avx2Kernel::try_new() {
        return run_kernel(k, inp);
    }
    run_kernel(mk::ScalarKernel, inp)
}

/// aarch64 の選択。SME は本番ゲート ON・実測した形（[`sme_shape_eligible`]）・実行スレッドの
/// `SmeKernel::try_new()` が `Some` の 3 つがそろうときだけ。それ以外は NEON。
/// `SmeKernel::run_with_ldc` は実行スレッドごとに SME 対応・SVL・保留中 lazy save を再確認し、
/// 使えなければ bit 一致の安全なフォールバックへ切り替える（`docs/cpu-gemm-sme-unsafe-audit.md`）。
#[cfg(target_arch = "aarch64")]
fn run_auto(inp: &Inputs<'_>) -> Result<Pair, BackendError> {
    use crate::gemm_blis::microkernel as mk;
    let want_sme = sme_selected(
        crate::gemm_blis::sme_production_enabled(),
        inp.d.o,
        inp.d.ck,
    );
    if let Some(k) = want_sme.then(mk::SmeKernel::try_new).flatten() {
        return run_kernel(k, inp);
    }
    run_kernel(mk::NeonKernel, inp)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn run_auto(inp: &Inputs<'_>) -> Result<Pair, BackendError> {
    run_kernel(crate::gemm_blis::microkernel::ScalarKernel, inp)
}

/// w を 1 回だけ pack し、n ごとのタスクへ配車する。各 lane は 1 タスク内の固定順で計算されるため、
/// 結果はスレッド数に依らない。
fn run_kernel<K: Microkernel>(kernel: K, inp: &Inputs<'_>) -> Result<Pair, BackendError> {
    let d = inp.d;
    let wpack = one_pass::pack_w::<K>(inp.ws, d.o, d.ck)?;
    let skip = one_pass::pad_skip_coeffs(inp.ws, inp.bias, d.o, d.ck);
    let p = Problem {
        dims: d,
        xs: inp.xs,
        wpack: &wpack,
        bias: inp.bias,
        mask: inp.ms,
        mask_o: inp.mask_o,
        padding: inp.padding,
        kc: inp.kc,
        pad_skip: skip.as_deref(),
    };
    let len =
        d.n.checked_mul(d.o)
            .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    let mut pooled = vec![0f32; len];
    let mut arg = vec![-1i32; len];
    pooled
        .par_chunks_mut(d.o)
        .zip(arg.par_chunks_mut(d.o))
        .enumerate()
        .try_for_each_init(
            || Scratch::new::<K>(&p),
            |s, (ni, (pn, an))| one_pass::run_n(kernel, &p, ni, s, pn, an),
        )?;
    Ok((pooled, arg))
}

/// 合成版の順伝播（im2col → `gemm_batched` → bias add → relu → mask add → max）。
/// 1 パスの戻り先であり、テストの正解でもある。eager と同じ `BackendOps` メソッドの合成。
#[doc(hidden)]
pub fn forward_composed(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<ConvPoolForward, BackendError> {
    let Dims {
        n,
        c,
        t,
        o,
        k,
        t_out,
        ck,
    } = validate(x, w, b, mask, padding)?;
    let params = Conv2dParams::new([1, k], [1, 1], [0, padding], [1, 1], 1)?;
    let x4 = match x.reshape_view(&[n, c, 1, t]) {
        Ok(v) => v,
        Err(_) => x.contiguous().reshape(&[n, c, 1, t]).map_err(shape_err)?,
    };
    let col = ops.im2col(&x4, &params)?;
    let w_mat = w.contiguous().reshape(&[1, o, ck]).map_err(shape_err)?;
    let mut y4 = ops
        .gemm_batched(&w_mat, &col)?
        .reshape(&[n, o, 1, t_out])
        .map_err(shape_err)?;
    if let Some(b) = b {
        let b4 = b.contiguous().reshape(&[1, o, 1, 1]).map_err(shape_err)?;
        y4 = ops.add(&y4, &b4)?;
    }
    let y = y4.reshape(&[n, o, t_out]).map_err(shape_err)?;
    let r = ops.relu(&y)?;
    let z = ops.add(&r, mask)?;
    let pooled = ops.max(&z, Some(2))?;
    if pooled.shape() != [n, o] || z.shape() != [n, o, t_out] {
        return Err(mismatch(pooled.shape(), &[n, o]));
    }

    // first-match の位置。relu のゲートが閉じた lane（y <= 0 か NaN）と一致なし（NaN）は -1。
    let (ys, zs, ps) = (y.host_slice(), z.host_slice(), pooled.host_slice());
    let mut arg = vec![-1i32; n * o];
    for (lane, slot) in arg.iter_mut().enumerate() {
        let row = lane * t_out..(lane + 1) * t_out;
        if let Some(i) = zs[row.clone()].iter().position(|&v| v == ps[lane])
            && ys[row][i] > 0.0
        {
            *slot = i as i32;
        }
    }
    let dense_bwd = ps.iter().any(|v| !v.is_finite());
    let arg = Tensor::new(arg, &[n, o]).map_err(shape_err)?;
    Ok(ConvPoolForward {
        pooled,
        arg,
        dense_bwd,
    })
}

/// [`sparse_backward_ref`] と bit 一致する並列版（既定の分割・閾値）。
pub fn sparse_backward_par(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    arg: &Tensor<i32>,
    g: &Tensor<f32>,
    padding: usize,
    need: ConvPoolNeed,
) -> Result<ConvPoolGrads, BackendError> {
    sparse_backward_with(x, w, arg, g, padding, need, O_GROUP, MIN_PAR_ELEMS)
}

/// 分割幅 `o_group` と閾値 `min_par_elems` を指定できる版（テスト・計測用。閾値 0 で小さな形も並列経路を通す）。
#[allow(clippy::too_many_arguments)]
pub fn sparse_backward_with(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    arg: &Tensor<i32>,
    g: &Tensor<f32>,
    padding: usize,
    need: ConvPoolNeed,
    o_group: usize,
    min_par_elems: usize,
) -> Result<ConvPoolGrads, BackendError> {
    let none = ConvPoolNeed {
        dx: false,
        dw: false,
        db: false,
    };
    // 形・arg の範囲・overflow・N < 2 の検証は参照核に任せる（何も計算しない need で呼ぶ）。
    sparse_backward_ref(x, w, arg, g, padding, none)?;
    let (n, c, t) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let (o, k) = (w.shape()[0], w.shape()[2]);
    // 参照核と同じ checked 演算順（`t + 2*padding - k + 1`）。検証済み入力でも減算前に 1 を足さない。
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    let work = n
        .saturating_mul(c)
        .saturating_mul(k)
        .saturating_mul(t_out)
        .saturating_add(o.saturating_mul(c).saturating_mul(k));
    // 出力の分割幅が 0 になる空形（`par_chunks_mut(0)` は panic）は参照核へ委譲する。
    let degenerate = n * c * t == 0 || o * c * k == 0;
    if o_group == 0 || degenerate || rayon::current_num_threads() <= 1 || work < min_par_elems {
        return sparse_backward_ref(x, w, arg, g, padding, need);
    }
    // 分割幅は o 以下に丸める（`o_group * c * k` の overflow と幅 0 を防ぐ。o > 0 は degenerate 判定で保証済み）。
    let o_group = o_group.min(o);

    let (xv, wv, gv, av) = (
        x.contiguous(),
        w.contiguous(),
        g.contiguous(),
        arg.contiguous(),
    );
    let (Some(xs), Some(ws), Some(gs), Some(ars)) =
        (xv.as_slice(), wv.as_slice(), gv.as_slice(), av.as_slice())
    else {
        return sparse_backward_ref(x, w, arg, g, padding, need);
    };
    let pos: Vec<Option<usize>> = ars
        .iter()
        .map(|&a| usize::try_from(a).ok().filter(|&v| v < t_out))
        .collect();
    let to_tensor = |data: Vec<f32>, shape: &[usize]| Tensor::new(data, shape).map_err(shape_err);

    let dw = if need.dw {
        let mut out = vec![0f32; o * c * k];
        out.par_chunks_mut(o_group * c * k)
            .enumerate()
            .for_each(|(gi, chunk)| {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let oi = gi * o_group + j / (c * k);
                    let (ci, kw) = (j % (c * k) / k, j % k);
                    let mut acc = 0f64;
                    for ni in 0..n {
                        let Some(tp) = pos[ni * o + oi] else { continue };
                        let Some(i) = (tp + kw).checked_sub(padding).filter(|&i| i < t) else {
                            continue;
                        };
                        let term = gs[ni * o + oi] * xs[(ni * c + ci) * t + i];
                        acc += f64::from(term);
                    }
                    *slot = acc as f32;
                }
            });
        Some(to_tensor(out, &[o, c, k])?)
    } else {
        None
    };

    let db = if need.db {
        let mut out = vec![0f32; o];
        out.par_chunks_mut(o_group)
            .enumerate()
            .for_each(|(gi, chunk)| {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let oi = gi * o_group + j;
                    let mut acc = 0f64;
                    for ni in 0..n {
                        if pos[ni * o + oi].is_some() {
                            acc += f64::from(gs[ni * o + oi]);
                        }
                    }
                    *slot = acc as f32;
                }
            });
        Some(to_tensor(out, &[o])?)
    } else {
        None
    };

    let dx = if need.dx {
        let mut out = vec![0f32; n * c * t];
        out.par_chunks_mut(c * t).enumerate().for_each_init(
            || (vec![Vec::<usize>::new(); t_out], vec![0f32; k * t_out]),
            |(hits, dcol), (ni, row)| {
                for h in hits.iter_mut() {
                    h.clear();
                }
                for oi in 0..o {
                    if let Some(tp) = pos[ni * o + oi] {
                        hits[tp].push(oi);
                    }
                }
                for ci in 0..c {
                    for kw in 0..k {
                        for (tp, h) in hits.iter().enumerate() {
                            let mut acc = 0f32;
                            for &oi in h {
                                acc = ws[(oi * c + ci) * k + kw].mul_add(gs[ni * o + oi], acc);
                            }
                            dcol[kw * t_out + tp] = acc;
                        }
                    }
                    for s in 0..t {
                        let mut acc = 0f64;
                        for kw in 0..k {
                            let Some(tp) = (s + padding).checked_sub(kw).filter(|&v| v < t_out)
                            else {
                                continue;
                            };
                            acc += f64::from(dcol[kw * t_out + tp]);
                        }
                        row[ci * t + s] = acc as f32;
                    }
                }
            },
        );
        Some(to_tensor(out, &[n, c, t])?)
    } else {
        None
    };
    Ok(ConvPoolGrads { dx, dw, db })
}

#[cfg(test)]
mod sme_select_tests {
    use super::*;

    #[test]
    fn sme_needs_gate_and_measured_shape() {
        assert!(sme_selected(true, 128, 192));
        assert!(sme_selected(true, 256, 448));
        assert!(!sme_selected(true, 127, 448));
        assert!(!sme_selected(true, 128, 191));
        assert!(!sme_selected(true, 64, 64));
        for (o, ck) in [(128, 192), (256, 448), (1, 1)] {
            assert!(!sme_selected(false, o, ck));
        }
    }

    #[test]
    fn gate_is_off_on_non_aarch64() {
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!crate::gemm_blis::sme_production_enabled());
    }
}
