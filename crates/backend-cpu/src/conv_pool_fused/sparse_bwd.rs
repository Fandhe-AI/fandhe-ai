//! 疎な逆伝播の本体（`conv_pool_ref::sparse_backward_ref` と `to_bits` 一致）。
//!
//! 参照核と要素ごとの演算列（加算順・f64 昇格・最後の 1 回の downcast）を保ったまま、
//! チャネル方向に連続なループへ組み替える。作業バッファの大きさはすべて検査つき演算で求め、
//! 上限は入力テンソル自身の要素数（呼び出し側で検証済み）で抑えられる。

use fandhe_ai_tensor_core::{BackendError, ShapeError};
use rayon::prelude::*;

/// 検証済みの形と連続化した入力の借用。
pub(super) struct Args<'a> {
    pub xs: &'a [f32],
    pub ws: &'a [f32],
    pub gs: &'a [f32],
    /// `[N, O]`。当たりのない lane（`arg = -1` か範囲外）は `None`。
    pub pos: &'a [Option<usize>],
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub o: usize,
    pub k: usize,
    pub t_out: usize,
    pub padding: usize,
}

fn overflow() -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or_else(overflow)
}

/// dW（`[O, C, k]`）。o の群ごとに f64 の蓄積 `[o][kw][c]` を持ち、n 昇順で足す。
/// x は `[N, T, C]` へ転置して c 方向に連続で読む。
pub(super) fn dw(a: &Args<'_>, o_group: usize) -> Result<Vec<f32>, BackendError> {
    let (n, c, t, o, k) = (a.n, a.c, a.t, a.o, a.k);
    let ck = mul(c, k)?;
    let group_len = mul(o_group, ck)?;
    let mut xt = vec![0f32; mul(mul(n, t)?, c)?];
    xt.par_chunks_mut(t * c).enumerate().for_each(|(ni, dst)| {
        let src = &a.xs[ni * c * t..(ni + 1) * c * t];
        for (ci, row) in src.chunks_exact(t).enumerate() {
            for (s, &v) in row.iter().enumerate() {
                dst[s * c + ci] = v;
            }
        }
    });
    let mut out = vec![0f32; mul(o, ck)?];
    out.par_chunks_mut(group_len).enumerate().for_each_init(
        || vec![0f64; group_len],
        |acc, (gi, chunk)| {
            let o0 = gi * o_group;
            let og = chunk.len() / ck;
            let acc = &mut acc[..og * ck];
            acc.fill(0.0);
            for ni in 0..n {
                for ol in 0..og {
                    let oi = o0 + ol;
                    let Some(tp) = a.pos[ni * o + oi] else {
                        continue;
                    };
                    let g = a.gs[ni * o + oi];
                    for kw in 0..k {
                        let Some(i) = (tp + kw).checked_sub(a.padding).filter(|&i| i < t) else {
                            continue;
                        };
                        let xrow = &xt[(ni * t + i) * c..][..c];
                        let arow = &mut acc[(ol * k + kw) * c..][..c];
                        for (d, &x) in arow.iter_mut().zip(xrow) {
                            *d += f64::from(g * x);
                        }
                    }
                }
            }
            for ol in 0..og {
                for kw in 0..k {
                    let arow = &acc[(ol * k + kw) * c..][..c];
                    for (ci, &v) in arow.iter().enumerate() {
                        chunk[(ol * c + ci) * k + kw] = v as f32;
                    }
                }
            }
        },
    );
    Ok(out)
}

/// db（`[O]`）。n 昇順の f64 加算。
pub(super) fn db(a: &Args<'_>, o_group: usize) -> Vec<f32> {
    let mut out = vec![0f32; a.o];
    out.par_chunks_mut(o_group)
        .enumerate()
        .for_each(|(gi, chunk)| {
            for (j, slot) in chunk.iter_mut().enumerate() {
                let oi = gi * o_group + j;
                let mut acc = 0f64;
                for ni in 0..a.n {
                    if a.pos[ni * a.o + oi].is_some() {
                        acc += f64::from(a.gs[ni * a.o + oi]);
                    }
                }
                *slot = acc as f32;
            }
        });
    out
}

/// dX（`[N, C, T]`）。n ごとに、当たりのある t' だけを kw 昇順で回し、
/// c 方向の FMA 連鎖（o 昇順）を f64 の位置別蓄積 `[s][c]` へ足す。
/// 位置 s への加算は kw 昇順になり、当たりのない t' が足す +0.0 は蓄積を変えないので省ける。
pub(super) fn dx(a: &Args<'_>) -> Result<Vec<f32>, BackendError> {
    let (n, c, t, o, k, t_out) = (a.n, a.c, a.t, a.o, a.k, a.t_out);
    // w を `[kw][o][c]` へ並べ替える。
    let mut wt = vec![0f32; mul(mul(o, c)?, k)?];
    for oi in 0..o {
        for ci in 0..c {
            for kw in 0..k {
                wt[(kw * o + oi) * c + ci] = a.ws[(oi * c + ci) * k + kw];
            }
        }
    }
    let acc_len = mul(t, c)?;
    let ct = mul(c, t)?;
    let mut out = vec![0f32; mul(n, ct)?];
    out.par_chunks_mut(ct).enumerate().for_each_init(
        || {
            (
                vec![0usize; t_out + 1],
                vec![0usize; o],
                vec![0f64; acc_len],
                vec![0f32; c],
            )
        },
        |(start, items, acc, tmp), (ni, row)| {
            // 当たり（t' → o 昇順）の CSR。
            start.fill(0);
            for oi in 0..o {
                if let Some(tp) = a.pos[ni * o + oi] {
                    start[tp + 1] += 1;
                }
            }
            for tp in 0..t_out {
                start[tp + 1] += start[tp];
            }
            let mut next = start.clone();
            for oi in 0..o {
                if let Some(tp) = a.pos[ni * o + oi] {
                    items[next[tp]] = oi;
                    next[tp] += 1;
                }
            }
            acc.fill(0.0);
            for kw in 0..k {
                let wk = &wt[kw * o * c..(kw + 1) * o * c];
                for tp in 0..t_out {
                    let hit = &items[start[tp]..start[tp + 1]];
                    if hit.is_empty() {
                        continue;
                    }
                    let Some(s) = (tp + kw).checked_sub(a.padding).filter(|&s| s < t) else {
                        continue;
                    };
                    tmp.fill(0.0);
                    for &oi in hit {
                        let g = a.gs[ni * o + oi];
                        for (d, &w) in tmp.iter_mut().zip(&wk[oi * c..][..c]) {
                            *d = w.mul_add(g, *d);
                        }
                    }
                    for (d, &v) in acc[s * c..][..c].iter_mut().zip(tmp.iter()) {
                        *d += f64::from(v);
                    }
                }
            }
            for s in 0..t {
                for (ci, &v) in acc[s * c..][..c].iter().enumerate() {
                    row[ci * t + s] = v as f32;
                }
            }
        },
    );
    Ok(out)
}
