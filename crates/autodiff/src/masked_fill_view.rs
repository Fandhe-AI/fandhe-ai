//! `Var::masked_fill` のマスク変換と VJP。
//!
//! マスクは出力の形へ複製せず、bool→f32 変換を元の（小さい）形で 1 回だけ行い、
//! `broadcast_to` の stride 0 view のまま `Op::MaskedFill` に保持する。選択演算のみで
//! 算術を伴わないため、全形状へ広げたマスクを使う場合と値はビット一致する。

use fandhe_ai_tensor_core::Tensor;

use crate::error::AutodiffError;
use crate::eval::build_tensor;
use crate::grad::elementwise_mul_mask;

/// bool マスクを `out_shape` へ broadcast した f32 view へ変換する（真 → 1.0・偽 → 0.0）。
///
/// shape が broadcast 不可なら `AutodiffError::Shape`。戻り値は実体化していない view で、
/// 消費側（backend・VJP）は strides を尊重して読むこと。
pub(crate) fn bool_mask_to_f32_view(
    mask: &Tensor<bool>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, AutodiffError> {
    mask.broadcast_to(out_shape).map_err(AutodiffError::Shape)?;
    let small = mask.contiguous();
    let src = small.as_slice().ok_or(AutodiffError::Shape(
        fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
            lhs: small.shape().to_vec(),
            rhs: out_shape.to_vec(),
        },
    ))?;
    let data: Vec<f32> = src.iter().map(|&m| if m { 1.0 } else { 0.0 }).collect();
    Tensor::new(data, mask.shape())
        .and_then(|t| t.broadcast_to(out_shape))
        .map_err(AutodiffError::Shape)
}

/// `Op::MaskedFill` の VJP。fill 位置（`mask != 0.0`）の勾配を 0 にする。
///
/// `upstream` が連続・`mask` が非負 stride の view のとき最内軸の区間単位で読む。
/// それ以外（想定外の状態を含む）は全形状へ実体化した従来計算へ丸ごと戻る。
pub(crate) fn masked_fill_vjp_view(mask: &Tensor<f32>, upstream: &Tensor<f32>) -> Tensor<f32> {
    if mask.as_slice().is_none() {
        if let Some(out) = vjp_by_runs(mask, upstream) {
            return out;
        }
        return elementwise_mul_mask(upstream, &mask.contiguous(), |m| m == 0.0);
    }
    elementwise_mul_mask(upstream, mask, |m| m == 0.0)
}

fn vjp_by_runs(mask: &Tensor<f32>, upstream: &Tensor<f32>) -> Option<Tensor<f32>> {
    let shape = upstream.shape();
    if mask.shape() != shape || shape.is_empty() {
        return None;
    }
    let g = upstream.as_slice()?;
    let span = mask.as_view_slice()?;
    let strides = mask.strides();
    let numel: usize = shape.iter().product();
    if numel == 0 || g.len() != numel {
        return None;
    }
    let rank = shape.len();
    let inner = shape[rank - 1];
    let inner_stride = usize::try_from(strides[rank - 1]).ok()?;
    let outer_strides: Vec<usize> = strides[..rank - 1]
        .iter()
        .map(|&s| usize::try_from(s).ok())
        .collect::<Option<_>>()?;
    let mut out = fandhe_ai_tensor_core::alloc::take_cleared_f32(numel);
    let mut counter = vec![0usize; rank - 1];
    let mut base = 0usize;
    for g_row in g.chunks_exact(inner) {
        match inner_stride {
            0 => {
                if *span.get(base)? == 0.0 {
                    out.extend_from_slice(g_row);
                } else {
                    out.extend(std::iter::repeat_n(0.0f32, inner));
                }
            }
            1 => {
                let m_row = span.get(base..base.checked_add(inner)?)?;
                out.extend(
                    g_row
                        .iter()
                        .zip(m_row)
                        .map(|(&gv, &mv)| if mv == 0.0 { gv } else { 0.0 }),
                );
            }
            s => {
                for (j, &gv) in g_row.iter().enumerate() {
                    let mv = *span.get(base.checked_add(j.checked_mul(s)?)?)?;
                    out.push(if mv == 0.0 { gv } else { 0.0 });
                }
            }
        }
        for axis in (0..rank - 1).rev() {
            counter[axis] += 1;
            base += outer_strides[axis];
            if counter[axis] < shape[axis] {
                break;
            }
            base -= outer_strides[axis] * shape[axis];
            counter[axis] = 0;
        }
    }
    if out.len() != numel {
        return None;
    }
    Some(build_tensor(out, shape))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval;

    fn bits(t: &Tensor<f32>) -> Vec<u32> {
        t.contiguous()
            .as_slice()
            .expect("contiguous")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    fn data(n: usize) -> Vec<f32> {
        let specials = [
            f32::NAN,
            f32::from_bits(0x7fc0_1234),
            -0.0,
            0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    specials[(i / 5) % specials.len()]
                } else {
                    i as f32 * 0.37 - 3.0
                }
            })
            .collect()
    }

    /// 変更前の計算（全形状へ実体化したマスク）との bit 一致を確かめる。
    fn check(mask: &Tensor<bool>, out_shape: &[usize]) {
        let n: usize = out_shape.iter().product();
        let x = Tensor::new(data(n), out_shape).unwrap();
        let up = Tensor::new(data(n).into_iter().rev().collect(), out_shape).unwrap();

        let full = mask.broadcast_to(out_shape).unwrap().contiguous();
        let full_f32: Vec<f32> = full
            .as_slice()
            .unwrap()
            .iter()
            .map(|&m| if m { 1.0 } else { 0.0 })
            .collect();
        let full_f32 = Tensor::new(full_f32, out_shape).unwrap();
        let view = bool_mask_to_f32_view(mask, out_shape).unwrap();
        assert_eq!(view.shape(), out_shape);

        assert_eq!(
            bits(&eval::masked_fill(&x, &view, -7.5)),
            bits(&eval::masked_fill(&x, &full_f32, -7.5))
        );
        let want = bits(&elementwise_mul_mask(&up, &full_f32, |m| m == 0.0));
        assert_eq!(bits(&masked_fill_vjp_view(&view, &up)), want);
        // 非連続 upstream（フォールバック経路）。
        if out_shape.len() >= 2 {
            let r = out_shape.len();
            let up_t = up.transpose(r - 2, r - 1).unwrap();
            let view_t = view.transpose(r - 2, r - 1).unwrap();
            let full_t = full_f32.transpose(r - 2, r - 1).unwrap();
            assert_eq!(
                bits(&masked_fill_vjp_view(&view_t, &up_t)),
                bits(&elementwise_mul_mask(&up_t, &full_t, |m| m == 0.0))
            );
            let up_c = up_t.contiguous();
            assert_eq!(
                bits(&masked_fill_vjp_view(&view_t, &up_c)),
                bits(&elementwise_mul_mask(&up_c, &full_t, |m| m == 0.0))
            );
        }
    }

    fn mask(shape: &[usize]) -> Tensor<bool> {
        let n: usize = shape.iter().product();
        Tensor::new((0..n).map(|i| i % 3 != 1).collect(), shape).unwrap()
    }

    #[test]
    fn same_shape() {
        check(&mask(&[2, 3, 4]), &[2, 3, 4]);
    }

    #[test]
    fn inner_stride_one() {
        check(&mask(&[2, 1, 5]), &[2, 3, 5]);
    }

    #[test]
    fn inner_stride_zero() {
        check(&mask(&[2, 3, 1]), &[2, 3, 5]);
    }

    #[test]
    fn leading_axis_missing() {
        check(&mask(&[5]), &[2, 3, 5]);
    }

    #[test]
    fn rank2_row_broadcast() {
        check(&mask(&[1, 5]), &[4, 5]);
    }

    #[test]
    fn transposed_source_mask() {
        let m = mask(&[3, 4]).transpose(0, 1).unwrap();
        check(&m, &[4, 3]);
    }

    #[test]
    fn zero_sized_axis() {
        check(&mask(&[2, 1, 3]), &[2, 0, 3]);
    }

    #[test]
    fn rank0() {
        check(&Tensor::new(vec![true], &[]).unwrap(), &[]);
    }

    #[test]
    fn non_broadcastable_is_error() {
        assert!(bool_mask_to_f32_view(&mask(&[3]), &[2, 4]).is_err());
    }
}
