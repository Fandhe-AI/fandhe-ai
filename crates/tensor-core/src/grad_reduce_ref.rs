//! 勾配の長軸縮約（`f64` アキュムレータ）のホスト参照核（イシュー #4381 で `autodiff` から純移設）。
//!
//! # 役割
//! Conv2d の backward で使う 2 種類の縮約を 1 か所に置く。呼び出し元は 2 系統で、同じ核を共有して
//! CPU の bit 一致を構造で保証する（新しい縮約の核を別に書かない。[`crate::row_norm_ref`] と同じ方針）:
//! - `fandhe_ai_autodiff`: `grad::vjp` の `Op::Conv2d` 腕・`Op::Add` の bias 勾配など（`reduce_batch_axes_f64`・
//!   `eval::reduce_bias_grad_rows` が `dense_vec` による連続化・エラー処理だけを残して数値部分を委譲する）
//! - `fandhe_ai_backend_cpu`: 常駐学習チェーンの Conv2d backward 部品
//!   （`BackendOps::conv2d_backward_weight_device_tracked`）
//!
//! `bias_grad_channels_f64` は conv の db を `[N, C, P]` のまま直に縮約する（転置コピーなし。加算順は同一）。
//! `reduce_leading_axis_f64` は conv の dw を `[N, inner]` のまま先頭軸だけ直に縮約する（`f64` 全展開・中間確保なし）。
//!
//! # 契約
//! 関数本体は移設前と逐語で同一（数値は不変）。縮約は `.claude/rules/coding-rust.md` の f64 契約に従い、
//! 要素を直接 `f64` へ昇格して index 順に逐次加算し、最後に 1 回だけ `f32` へ downcast する。

use crate::ShapeError;

/// 連続した `data`（形状 `g_shape`）を、`target_shape`（rank が `g_shape` 以下・broadcast で複製された軸は 1）
/// へ軸ごとに `f64` で縮約する。`g_shape == target_shape` の早期 return と numel 0 の扱いは呼び出し側が
/// 済ませる前提（契約: `data.len() == numel(g_shape) > 0`・`g_shape.len() >= target_shape.len()`）。
///
/// 入力は先に検証し、不整合（rank・各軸が `1` でも `g_shape` と同値でもない・要素数積の overflow・
/// `data.len()` と要素数積の不一致）は panic せず [`ShapeError`] で返す（A03。本番経路の panic 禁止）。
pub fn reduce_axes_to_target_f64(
    data: &[f32],
    g_shape: &[usize],
    target_shape: &[usize],
) -> Result<Vec<f32>, ShapeError> {
    if g_shape.len() < target_shape.len() {
        return Err(ShapeError::RankMismatch {
            expected: target_shape.len(),
            actual: g_shape.len(),
        });
    }
    let rank_diff = g_shape.len() - target_shape.len();
    let mut padded_target = vec![1usize; rank_diff];
    padded_target.extend_from_slice(target_shape);
    for (g, t) in g_shape.iter().zip(&padded_target) {
        if *t != 1 && t != g {
            return Err(ShapeError::ShapeMismatch {
                lhs: g_shape.to_vec(),
                rhs: target_shape.to_vec(),
            });
        }
    }
    let numel = g_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(ShapeError::ElementCountOverflow)?;
    if data.len() != numel {
        return Err(ShapeError::ElementCountMismatch {
            expected: numel,
            actual: data.len(),
        });
    }

    let mut acc: Vec<f64> = data.iter().map(|&x| x as f64).collect();
    let mut cur_shape = g_shape.to_vec();
    for axis in 0..cur_shape.len() {
        if padded_target.get(axis).copied() == Some(1) && cur_shape[axis] != 1 {
            let axis_len = cur_shape[axis];
            let prod = |s: &[usize]| s.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
            let outer = prod(&cur_shape[..axis]).ok_or(ShapeError::ElementCountOverflow)?;
            let inner = prod(&cur_shape[axis + 1..]).ok_or(ShapeError::ElementCountOverflow)?;
            let out_len = outer
                .checked_mul(inner)
                .ok_or(ShapeError::ElementCountOverflow)?;
            let mut reduced = vec![0f64; out_len];
            for o in 0..outer {
                for a in 0..axis_len {
                    for i in 0..inner {
                        let src = (o * axis_len + a) * inner + i;
                        reduced[o * inner + i] += acc[src];
                    }
                }
            }
            acc = reduced;
            cur_shape[axis] = 1;
        }
    }
    Ok(acc.iter().map(|&x| x as f32).collect())
}

/// 連続した行優先 `[m, n]` の `data` を行方向に縮約した `[n]` を返す（bias 勾配）。行昇順に `f64` で
/// 逐次加算し 1 回だけ `f32` へ downcast する。`m == 1` は縮約せず直接コピーして `-0.0` 等の符号付き
/// ゼロを保持する。`m * n` の overflow と `data.len() != m * n` は [`ShapeError`] で返す（panic しない）。
pub fn bias_grad_rows_f64(data: &[f32], m: usize, n: usize) -> Result<Vec<f32>, ShapeError> {
    let numel = m.checked_mul(n).ok_or(ShapeError::ElementCountOverflow)?;
    if data.len() != numel {
        return Err(ShapeError::ElementCountMismatch {
            expected: numel,
            actual: data.len(),
        });
    }
    if m == 1 {
        return Ok(data.to_vec());
    }
    let mut acc = vec![0f64; n];
    for row in 0..m {
        for (col, a) in acc.iter_mut().enumerate() {
            *a += f64::from(data[row * n + col]);
        }
    }
    Ok(acc.into_iter().map(|v| v as f32).collect())
}

/// 連続した行優先 `[n, c, p]` の `data` を、チャネル `c` ごとに `(n, p)` 昇順の `f64` 逐次和で縮約した
/// `[c]` を返す（conv の bias 勾配）。`[n·p, c]` へ転置コピーせず直に読み、加算順・型は
/// [`bias_grad_rows_f64`] と同一（1 回だけ `f32` へ downcast）。`n * p == 1` は直接コピーして `-0.0` を保持する。
/// 要素数積の overflow と `data.len() != n * c * p` は [`ShapeError`] で返す（panic しない）。
pub fn bias_grad_channels_f64(
    data: &[f32],
    n: usize,
    c: usize,
    p: usize,
) -> Result<Vec<f32>, ShapeError> {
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
    let rows = n.checked_mul(p).ok_or(ShapeError::ElementCountOverflow)?;
    if rows == 1 {
        return Ok(data.to_vec());
    }
    let mut acc = vec![0f64; c];
    if p > 0 {
        for ni in 0..n {
            for (ci, a) in acc.iter_mut().enumerate() {
                let row = &data[(ni * c + ci) * p..][..p];
                let mut s = *a;
                for &v in row {
                    s += f64::from(v);
                }
                *a = s;
            }
        }
    }
    Ok(acc.into_iter().map(|v| v as f32).collect())
}

/// 連続した行優先 `[n, inner]` の `data` を先頭軸 `n` について n 昇順の `f64` 逐次和で縮約した `[inner]` を返す
/// （conv の dw の N 軸縮約）。`reduce_axes_to_target_f64` と bit 一致する（`f64` の 0.0 から加算し、最後に 1 回
/// だけ `f32` へ downcast する。`n == 1` は縮約せず複製して `-0.0` を保持する）。確保は `inner` 要素の
/// アキュムレータと出力だけ。要素数積の overflow と `data.len() != n * inner` は [`ShapeError`] で返す（panic しない）。
pub fn reduce_leading_axis_f64(
    data: &[f32],
    n: usize,
    inner: usize,
) -> Result<Vec<f32>, ShapeError> {
    let numel = n
        .checked_mul(inner)
        .ok_or(ShapeError::ElementCountOverflow)?;
    if data.len() != numel {
        return Err(ShapeError::ElementCountMismatch {
            expected: numel,
            actual: data.len(),
        });
    }
    if n == 1 {
        return Ok(data.to_vec());
    }
    if inner == 0 {
        return Ok(Vec::new());
    }
    let mut acc = vec![0f64; inner];
    for row in data.chunks_exact(inner) {
        for (a, &v) in acc.iter_mut().zip(row) {
            *a += f64::from(v);
        }
    }
    Ok(acc.into_iter().map(|v| v as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_path(data: &[f32], n: usize, c: usize, p: usize) -> Vec<f32> {
        let mut rows = vec![0f32; data.len()];
        for ni in 0..n {
            for ci in 0..c {
                for pi in 0..p {
                    rows[(ni * p + pi) * c + ci] = data[(ni * c + ci) * p + pi];
                }
            }
        }
        bias_grad_rows_f64(&rows, n * p, c).unwrap()
    }

    fn assert_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            if x.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    fn lcg(len: usize) -> Vec<f32> {
        let mut s = 0x1234_5678u32;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 100.0
            })
            .collect()
    }

    #[test]
    fn channels_match_old_path_on_shapes() {
        for &(n, c, p) in &[
            (1, 4, 1),
            (1, 4, 34),
            (3, 5, 32),
            (2, 8, 30),
            (4, 3, 1),
            (8, 16, 64),
            (2, 4, 0),
            (0, 4, 3),
        ] {
            let d = lcg(n * c * p);
            assert_bits(
                &bias_grad_channels_f64(&d, n, c, p).unwrap(),
                &old_path(&d, n, c, p),
            );
        }
    }

    #[test]
    fn channels_special_values() {
        let cases: Vec<Vec<f32>> = vec![
            vec![-0.0, -0.0, -0.0, -0.0],
            vec![16_777_216.0, 1.0, 1.0, -16_777_216.0],
            vec![f32::NAN, 1.0, 2.0, 3.0],
            vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, 3.0],
            vec![f32::INFINITY, 1.0, 2.0, f32::INFINITY],
        ];
        for d in cases {
            // n=2, c=2, p=1 と n=1, c=2, p=2
            for &(n, c, p) in &[(2, 2, 1), (1, 2, 2), (2, 1, 2)] {
                assert_bits(
                    &bias_grad_channels_f64(&d, n, c, p).unwrap(),
                    &old_path(&d, n, c, p),
                );
            }
        }
    }

    #[test]
    fn channels_single_row_keeps_negative_zero() {
        let v = bias_grad_channels_f64(&[-0.0, 1.0], 1, 2, 1).unwrap();
        assert_eq!(v[0].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn leading_axis_matches_old_path() {
        for &g in &[1usize, 2, 4] {
            for &k in &[3usize, 5, 7] {
                for &n in &[0usize, 1, 2, 3, 8, 64] {
                    let (cout_g, k_g) = (4usize, 2 * k);
                    let inner = g * cout_g * k_g;
                    let d = lcg(n * inner);
                    let new = reduce_leading_axis_f64(&d, n, inner).unwrap();
                    if n == 0 {
                        assert_bits(&new, &vec![0.0; inner]);
                    } else {
                        let old =
                            reduce_axes_to_target_f64(&d, &[n, g, cout_g, k_g], &[g, cout_g, k_g])
                                .unwrap();
                        assert_bits(&new, &old);
                    }
                }
            }
        }
        assert!(reduce_leading_axis_f64(&[], 3, 0).unwrap().is_empty());
    }

    #[test]
    fn leading_axis_special_values() {
        let cases: Vec<Vec<f32>> = vec![
            vec![-0.0, -0.0, -0.0, -0.0],
            vec![16_777_216.0, 1.0, 1.0, -16_777_216.0],
            vec![f32::NAN, 1.0, 2.0, 3.0],
            vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, 3.0],
            vec![f32::INFINITY, 1.0, 2.0, f32::INFINITY],
        ];
        for d in cases {
            for &(n, inner) in &[(2usize, 2usize), (4, 1), (1, 4)] {
                let new = reduce_leading_axis_f64(&d, n, inner).unwrap();
                let old = reduce_axes_to_target_f64(&d, &[n, inner], &[inner]).unwrap();
                assert_bits(&new, &old);
            }
        }
        let v = reduce_leading_axis_f64(&[-0.0, -0.0], 2, 1).unwrap();
        assert_eq!(v[0].to_bits(), 0.0f32.to_bits());
        let v = reduce_leading_axis_f64(&[-0.0, 1.0], 1, 2).unwrap();
        assert_eq!(v[0].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn leading_axis_reject_bad_input() {
        assert!(reduce_leading_axis_f64(&[0.0; 3], 2, 2).is_err());
        assert!(reduce_leading_axis_f64(&[], usize::MAX, 2).is_err());
    }

    #[test]
    fn channels_reject_bad_input() {
        assert!(bias_grad_channels_f64(&[0.0; 3], 1, 2, 2).is_err());
        assert!(bias_grad_channels_f64(&[], usize::MAX, 2, 2).is_err());
        assert!(bias_grad_channels_f64(&[], usize::MAX, 0, 2).is_err());
        assert!(reduce_axes_to_target_f64(&[], &[0, usize::MAX, 2], &[1, usize::MAX, 2]).is_err());
    }

    #[test]
    fn bias_rows_m1_keeps_negative_zero() {
        let v = bias_grad_rows_f64(&[-0.0, 1.0], 1, 2).unwrap();
        assert_eq!(v[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(v[1], 1.0);
    }

    #[test]
    fn bias_rows_uses_f64_accumulator() {
        // f32 の逐次和では 2^24 + 1 が失われるが、f64 蓄積なら最後の 1 回の丸めだけになる。
        let big = 16_777_216.0f32;
        let data = [big, 1.0, 1.0, -big];
        let v = bias_grad_rows_f64(&data, 4, 1).unwrap();
        assert_eq!(v[0], 2.0);
    }

    #[test]
    fn reduce_axes_sums_leading_axis_in_index_order() {
        // [2, 3] -> [3]（先頭軸を縮約）。
        let v =
            reduce_axes_to_target_f64(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[2, 3], &[3]).unwrap();
        assert_eq!(v, vec![11.0, 22.0, 33.0]);
    }

    #[test]
    fn reduce_axes_to_unit_axes() {
        // [2, 2, 2] -> [1, 2, 1]（軸 0 と 2 を縮約）。
        let d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let v = reduce_axes_to_target_f64(&d, &[2, 2, 2], &[1, 2, 1]).unwrap();
        assert_eq!(v, vec![1.0 + 2.0 + 5.0 + 6.0, 3.0 + 4.0 + 7.0 + 8.0]);
    }

    #[test]
    fn bias_rows_rejects_inconsistent_input_without_panic() {
        assert!(bias_grad_rows_f64(&[], 1, 1).is_err());
        assert!(bias_grad_rows_f64(&[1.0], 2, 2).is_err());
        assert!(bias_grad_rows_f64(&[1.0, 2.0, 3.0], 1, 2).is_err());
        assert_eq!(
            bias_grad_rows_f64(&[1.0], usize::MAX, 2),
            Err(ShapeError::ElementCountOverflow)
        );
    }

    #[test]
    fn reduce_axes_rejects_inconsistent_input_without_panic() {
        assert!(reduce_axes_to_target_f64(&[], &[2], &[1]).is_err());
        assert!(reduce_axes_to_target_f64(&[1.0, 2.0], &[2], &[1, 1]).is_err());
        assert!(reduce_axes_to_target_f64(&[1.0, 2.0], &[2], &[3]).is_err());
        assert_eq!(
            reduce_axes_to_target_f64(&[1.0], &[usize::MAX, 2], &[1, 1]),
            Err(ShapeError::ElementCountOverflow)
        );
    }
}
