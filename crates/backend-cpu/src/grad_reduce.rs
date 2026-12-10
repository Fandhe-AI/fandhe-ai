//! conv 逆伝播の dW（N 軸）・db（チャネル別）の `f64` 縮約の並列版（イシュー #5050）。
//!
//! # 契約
//! 基準は `fandhe_ai_tensor_core::grad_reduce_ref` の逐次版で、結果は **bit 完全一致**する。
//! 出力 1 要素（dW）・1 チャネル（db）の書き手は 1 タスクだけで、要素ごとの加算順
//! （dW は n 昇順、db は `(n, p)` 昇順）・`f64` 昇格・最後の 1 回の `f32` downcast は逐次版と同一。
//! 並列化は出力側の分割だけで、スレッド数に依らず結果は変わらない。
//! 検証（形状・overflow・長さ不一致）と `n == 1` 等の早期 return は逐次版と同じで、panic しない。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::grad_reduce_ref as seq;
use rayon::prelude::*;

/// dW 縮約で 1 タスクが担う inner 要素数。
const DW_CHUNK: usize = 2048;
/// db 縮約で 1 タスクが担うチャネル数。
const DB_GROUP: usize = 4;
/// 総要素数がこれ未満なら並列化せず逐次版へ委譲する（性能だけの閾値。結果は同一）。
const MIN_PAR_ELEMS: usize = 1 << 17;

/// `seq::reduce_leading_axis_f64` と bit 一致する並列版。
pub fn reduce_leading_axis_f64_par(
    data: &[f32],
    n: usize,
    inner: usize,
) -> Result<Vec<f32>, ShapeError> {
    reduce_leading_axis_f64_with(data, n, inner, DW_CHUNK, MIN_PAR_ELEMS)
}

/// `seq::bias_grad_channels_f64` と bit 一致する並列版。
pub fn bias_grad_channels_f64_par(
    data: &[f32],
    n: usize,
    c: usize,
    p: usize,
) -> Result<Vec<f32>, ShapeError> {
    bias_grad_channels_f64_with(data, n, c, p, DB_GROUP, MIN_PAR_ELEMS)
}

fn use_parallel(len: usize, min_par_elems: usize) -> bool {
    len >= min_par_elems && rayon::current_num_threads() > 1
}

pub(crate) fn reduce_leading_axis_f64_with(
    data: &[f32],
    n: usize,
    inner: usize,
    chunk: usize,
    min_par_elems: usize,
) -> Result<Vec<f32>, ShapeError> {
    if chunk == 0 || n <= 1 || inner == 0 || !use_parallel(data.len(), min_par_elems) {
        // 検証・早期 return（n == 1 の複製・inner == 0）は逐次版が担う。
        return seq::reduce_leading_axis_f64(data, n, inner);
    }
    let numel = n
        .checked_mul(inner)
        .ok_or(ShapeError::ElementCountOverflow)?;
    if data.len() != numel {
        return Err(ShapeError::ElementCountMismatch {
            expected: numel,
            actual: data.len(),
        });
    }
    let mut out = vec![0f32; inner];
    out.par_chunks_mut(chunk)
        .enumerate()
        .for_each_init(Vec::<f64>::new, |acc, (ci, o)| {
            let c0 = ci * chunk;
            acc.clear();
            acc.resize(o.len(), 0.0);
            for ni in 0..n {
                let row = &data[ni * inner + c0..][..o.len()];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += f64::from(v);
                }
            }
            for (slot, &a) in o.iter_mut().zip(acc.iter()) {
                *slot = a as f32;
            }
        });
    Ok(out)
}

pub(crate) fn bias_grad_channels_f64_with(
    data: &[f32],
    n: usize,
    c: usize,
    p: usize,
    group: usize,
    min_par_elems: usize,
) -> Result<Vec<f32>, ShapeError> {
    let rows = n.checked_mul(p);
    if group == 0
        || c == 0
        || p == 0
        || rows.is_none_or(|r| r <= 1)
        || !use_parallel(data.len(), min_par_elems)
    {
        return seq::bias_grad_channels_f64(data, n, c, p);
    }
    let numel = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(p))
        .ok_or(ShapeError::ElementCountOverflow)?;
    if data.len() != numel {
        return Err(ShapeError::ElementCountMismatch {
            expected: numel,
            actual: data.len(),
        });
    }
    let mut out = vec![0f32; c];
    out.par_chunks_mut(group).enumerate().for_each(|(gi, o)| {
        for (k, slot) in o.iter_mut().enumerate() {
            let ch = gi * group + k;
            let mut s = 0f64;
            for ni in 0..n {
                let row = &data[(ni * c + ch) * p..][..p];
                for &v in row {
                    s += f64::from(v);
                }
            }
            *slot = s as f32;
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(len: usize) -> Vec<f32> {
        let mut s = 0x9e37_79b9u32;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 1000.0
            })
            .collect()
    }

    fn same_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            if x.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    fn pool(t: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .expect("pool")
    }

    #[test]
    fn dw_par_matches_seq_across_chunk_boundaries() {
        let p = pool(4);
        for n in [0usize, 1, 2, 3, 7] {
            for inner in [0usize, 1, 3, 4, 5, 8, 9, 31] {
                let d = lcg(n * inner);
                let want = seq::reduce_leading_axis_f64(&d, n, inner).unwrap();
                let got = p
                    .install(|| reduce_leading_axis_f64_with(&d, n, inner, 4, 0))
                    .unwrap();
                same_bits(&want, &got);
            }
        }
    }

    #[test]
    fn db_par_matches_seq_across_group_boundaries() {
        let p = pool(4);
        for n in [0usize, 1, 2, 5] {
            for c in [0usize, 1, 3, 4, 5, 8, 9] {
                for pp in [0usize, 1, 2, 7] {
                    let d = lcg(n * c * pp);
                    let want = seq::bias_grad_channels_f64(&d, n, c, pp).unwrap();
                    let got = p
                        .install(|| bias_grad_channels_f64_with(&d, n, c, pp, 4, 0))
                        .unwrap();
                    same_bits(&want, &got);
                }
            }
        }
    }

    #[test]
    fn errors_match_seq_and_do_not_panic() {
        let d = [0f32; 5];
        assert_eq!(
            reduce_leading_axis_f64_with(&d, 2, 3, 4, 0).unwrap_err(),
            seq::reduce_leading_axis_f64(&d, 2, 3).unwrap_err()
        );
        assert_eq!(
            bias_grad_channels_f64_with(&d, 2, 2, 2, 4, 0).unwrap_err(),
            seq::bias_grad_channels_f64(&d, 2, 2, 2).unwrap_err()
        );
        assert!(reduce_leading_axis_f64_with(&d, usize::MAX, 2, 4, 0).is_err());
        assert!(bias_grad_channels_f64_with(&d, usize::MAX, 2, 2, 4, 0).is_err());
    }
}
