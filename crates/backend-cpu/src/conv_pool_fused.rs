//! conv1d → relu → マスク加算 → 時間軸 max の融合 Op の CPU 実装（`docs/autodiff-conv-pool-fused-op-design.md`）。
//!
//! - 順伝播 [`forward`]: eager の conv 経路（im2col → `gemm_batched` → bias add）と
//!   `relu → add → max` を同じ `BackendOps` メソッドで合成する。eager と `to_bits` 一致する契約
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

/// 順伝播。呼び出し元は `precheck` 済みの前提だが、形の崩れは `ShapeMismatch`、N < 2 は `Unsupported` で返す。
pub fn forward(
    ops: &dyn BackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    b: Option<&Tensor<f32>>,
    mask: &Tensor<f32>,
    padding: usize,
) -> Result<ConvPoolForward, BackendError> {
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
