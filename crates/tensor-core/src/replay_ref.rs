//! 記録と再生の encode-only 部品（`BackendOps::*_tracked`）が従うホストの逐次参照核。
//!
//! 各核は eager の合成と `to_bits` で一致する（NaN はクラス一致）。スライスと offset で受けるので、
//! バックエンドは `DeviceBuffer` の領域へそのまま書ける。
//! - `transpose_copy_ref` → `transpose_copy_tracked`
//! - `concat_dropout_ref` → `concat_dropout_tracked`
//! - `split_dropout_backward_ref` → `split_dropout_backward_tracked`
//! - `dx_hits_from_arg` → `conv1d_relu_add_max_backward_tracked` の当たり表
//!
//! dropout の `+0` 上書き（`m == 0.0` の位置。`-0` の mask を含む）は順伝播だけにあり、
//! 逆伝播は `g * mask` のみ（上書きしない）。検査はすべて書き込み前で、`Err` のとき出力は不変。
//! 長さ・offset・形の積は `checked_*` で算出し、panic しない。

use crate::device::BackendError;
use crate::error::ShapeError;
use crate::replay_parts::{
    ColumnBlock, ConvPoolDxHits, MULTI_FORWARD_BITS_BLOCK, MultiBranchLayout,
};

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))
}

fn add(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_add(b)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))
}

fn len_eq(actual: usize, expected: usize) -> Result<(), BackendError> {
    if actual == expected {
        Ok(())
    } else {
        Err(shape_err(ShapeError::ElementCountMismatch {
            expected,
            actual,
        }))
    }
}

/// `out[offset..offset+len]` の領域を返す（範囲外・overflow は `Err`）。
fn out_region(out: &mut [f32], offset: usize, len: usize) -> Result<&mut [f32], BackendError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    let total = out.len();
    out.get_mut(offset..end).ok_or_else(|| {
        shape_err(ShapeError::ElementCountMismatch {
            expected: end,
            actual: total,
        })
    })
}

/// `src: [B,P,Q]` を `[B,Q,P]` の連続配置で `out[out_offset..]` へ書く。
pub fn transpose_copy_ref(
    src: &[f32],
    dims: [usize; 3],
    out: &mut [f32],
    out_offset: usize,
) -> Result<(), BackendError> {
    let [b, p, q] = dims;
    let total = mul(mul(b, p)?, q)?;
    len_eq(src.len(), total)?;
    let dst = out_region(out, out_offset, total)?;
    for bi in 0..b {
        for qi in 0..q {
            for pi in 0..p {
                dst[(bi * q + qi) * p + pi] = src[(bi * p + pi) * q + qi];
            }
        }
    }
    Ok(())
}

/// 列区間の検査結果（`rows * total_cols`）。
fn block_check(block: ColumnBlock, width: usize) -> Result<(), BackendError> {
    let end = block
        .col_offset
        .checked_add(width)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    if end > block.total_cols {
        return Err(shape_err(ShapeError::IndexOutOfRange {
            dim: 1,
            index: i64::try_from(end).unwrap_or(i64::MAX),
            dim_size: block.total_cols,
        }));
    }
    Ok(())
}

/// `src: [N,w]` を `out[out_offset..]` の `[N,W]`（`W = block.total_cols`）の列区間へ書き、
/// `mask: [N,W]` を掛ける。`mask == 0.0`（`-0` を含む）の位置は `+0` で上書きし、区間外の列は書かない。
pub fn concat_dropout_ref(
    src: &[f32],
    rows: usize,
    width: usize,
    mask: &[f32],
    block: ColumnBlock,
    out: &mut [f32],
    out_offset: usize,
) -> Result<(), BackendError> {
    block_check(block, width)?;
    let w_total = block.total_cols;
    let full = mul(rows, w_total)?;
    len_eq(src.len(), mul(rows, width)?)?;
    len_eq(mask.len(), full)?;
    let dst = out_region(out, out_offset, full)?;
    for n in 0..rows {
        for j in 0..width {
            let idx = n * w_total + block.col_offset + j;
            let m = mask[idx];
            dst[idx] = if m == 0.0 {
                0.0
            } else {
                src[n * width + j] * m
            };
        }
    }
    Ok(())
}

/// `g`・`mask`（`[N,W]`）の列区間を `g * mask` で取り出し、`out[out_offset..]` の `[N,width]` へ書く。
/// `+0` の上書きはしない。
pub fn split_dropout_backward_ref(
    g: &[f32],
    mask: &[f32],
    rows: usize,
    block: ColumnBlock,
    width: usize,
    out: &mut [f32],
    out_offset: usize,
) -> Result<(), BackendError> {
    block_check(block, width)?;
    let w_total = block.total_cols;
    let full = mul(rows, w_total)?;
    len_eq(g.len(), full)?;
    len_eq(mask.len(), full)?;
    let dst = out_region(out, out_offset, mul(rows, width)?)?;
    for n in 0..rows {
        for j in 0..width {
            let idx = n * w_total + block.col_offset + j;
            dst[n * width + j] = g[idx] * mask[idx];
        }
    }
    Ok(())
}

/// dX 用の当たり表（CSR）の所有版。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxHitsBuf {
    /// 行 `n*T_out+tp` ごとの区間の境界（長さ `N*T_out+1`）。
    pub ptr: Vec<u32>,
    /// 区間内に昇順で並ぶ当たりの `o`。
    pub hit_o: Vec<u32>,
}

impl DxHitsBuf {
    /// 借用版の当たり表 [`ConvPoolDxHits`] を返す。
    pub fn view(&self) -> ConvPoolDxHits<'_> {
        ConvPoolDxHits {
            ptr: &self.ptr,
            hit_o: &self.hit_o,
        }
    }
}

/// `arg: [N,O]`（`-1` か `[0,t_out)`）から当たり表を作る。計数ソートで、`o` の昇順は走査順で保つ。
/// `-1` は入れない。それ以外の値と、u32 に収まらない行数・総当たり数は `Err`。
pub fn dx_hits_from_arg(
    arg: &[i32],
    n: usize,
    o: usize,
    t_out: usize,
) -> Result<DxHitsBuf, BackendError> {
    len_eq(arg.len(), mul(n, o)?)?;
    let rows = mul(n, t_out)?;
    let too_big =
        |what: &str| BackendError::Unsupported(format!("当たり表の {what} が u32 に収まらない"));
    let ptr_len = rows
        .checked_add(1)
        .filter(|&l| u32::try_from(l).is_ok())
        .ok_or_else(|| too_big("行数"))?;
    u32::try_from(arg.len()).map_err(|_| too_big("総当たり数"))?;
    // 値の検査と計数を先に済ませる。
    let mut ptr = vec![0u32; ptr_len];
    let row_of = |i: usize, a: i32| -> Result<Option<usize>, BackendError> {
        match usize::try_from(a) {
            Ok(tp) if tp < t_out => Ok(Some((i / o) * t_out + tp)),
            _ if a == -1 => Ok(None),
            _ => Err(shape_err(ShapeError::IndexOutOfRange {
                dim: 1,
                index: i64::from(a),
                dim_size: t_out,
            })),
        }
    };
    for (i, &a) in arg.iter().enumerate() {
        if let Some(r) = row_of(i, a)? {
            ptr[r + 1] += 1;
        }
    }
    for r in 0..ptr_len - 1 {
        ptr[r + 1] += ptr[r];
    }
    let mut next = ptr.clone();
    let mut hit_o = vec![0u32; ptr[ptr_len - 1] as usize];
    for (i, &a) in arg.iter().enumerate() {
        if let Some(r) = row_of(i, a)? {
            // n >= 1 なら o <= arg.len() <= u32::MAX。
            hit_o[next[r] as usize] = (i % o) as u32;
            next[r] += 1;
        }
    }
    Ok(DxHitsBuf { ptr, hit_o })
}

/// 3 枝融合順伝播の `bits` のうち 1 枝ぶん（`n * blocks * words_per_row` 語）を `arg: [N,O]` から作る。
/// 配置は `MultiForwardLayout` の doc のとおり。`arg` は `-1` か `[0, t_out)` で、違反は `Err`。
pub fn multi_forward_bits_ref(
    arg: &[i32],
    n: usize,
    branch: &MultiBranchLayout,
) -> Result<Vec<u32>, BackendError> {
    len_eq(arg.len(), mul(n, branch.o)?)?;
    let words = mul(mul(n, branch.blocks)?, branch.words_per_row)?;
    let mut bits = vec![0u32; words];
    if branch.o == 0 {
        return Ok(bits);
    }
    for (i, &a) in arg.iter().enumerate() {
        if a == -1 {
            continue;
        }
        let tp = usize::try_from(a)
            .ok()
            .filter(|&tp| tp < branch.t_out)
            .ok_or_else(|| {
                shape_err(ShapeError::IndexOutOfRange {
                    dim: 1,
                    index: i64::from(a),
                    dim_size: branch.t_out,
                })
            })?;
        let (n_i, co) = (i / branch.o, i % branch.o);
        let idx = add(
            mul(
                add(mul(n_i, branch.blocks)?, co / MULTI_FORWARD_BITS_BLOCK)?,
                branch.words_per_row,
            )?,
            tp / 32,
        )?;
        let word = bits
            .get_mut(idx)
            .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
        *word |= 1u32 << (tp % 32);
    }
    Ok(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn val(&mut self) -> f32 {
            match self.next() % 12 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -0.0,
                _ => (self.next() % 2001) as f32 / 100.0 - 10.0,
            }
        }
    }

    fn same(a: &[f32], b: &[f32], tag: &str) {
        assert_eq!(a.len(), b.len(), "{tag}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let ok = if x.is_nan() || y.is_nan() {
                x.is_nan() && y.is_nan()
            } else {
                x.to_bits() == y.to_bits()
            };
            assert!(ok, "{tag}[{i}]: {x:?} vs {y:?}");
        }
    }

    const SENT: f32 = 123.5;

    #[test]
    fn transpose_matches_tensor_transpose() {
        let mut r = Lcg(1);
        let (b, p, q) = (3, 4, 5);
        let src: Vec<f32> = (0..b * p * q).map(|_| r.val()).collect();
        let t = Tensor::new(src.clone(), &[b, p, q]).unwrap();
        let want = t.transpose(1, 2).unwrap().contiguous();
        let mut out = vec![SENT; 2 + b * p * q + 2];
        transpose_copy_ref(&src, [b, p, q], &mut out, 2).unwrap();
        same(
            &out[2..2 + b * p * q],
            want.as_slice().unwrap(),
            "transpose",
        );
        assert_eq!(out[0], SENT);
        assert_eq!(out[1], SENT);
        assert_eq!(out[out.len() - 1], SENT);
        assert_eq!(out[out.len() - 2], SENT);
    }

    fn mask_vals(r: &mut Lcg, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| match r.next() % 4 {
                0 => 0.0,
                1 => -0.0,
                _ => 1.0 / 0.7,
            })
            .collect()
    }

    #[test]
    fn concat_dropout_overwrites_dropped_with_positive_zero() {
        let mut r = Lcg(2);
        let (rows, widths) = (4usize, [3usize, 5, 4]);
        let w_total: usize = widths.iter().sum();
        let mask = mask_vals(&mut r, rows * w_total);
        let srcs: Vec<Vec<f32>> = widths
            .iter()
            .map(|&w| (0..rows * w).map(|_| r.val()).collect())
            .collect();
        let mut out = vec![SENT; 1 + rows * w_total];
        let mut off = 0;
        for (s, &w) in srcs.iter().zip(&widths) {
            let block = ColumnBlock {
                col_offset: off,
                total_cols: w_total,
            };
            concat_dropout_ref(s, rows, w, &mask, block, &mut out, 1).unwrap();
            off += w;
        }
        assert_eq!(out[0], SENT);
        let mut off = 0;
        for (s, &w) in srcs.iter().zip(&widths) {
            for n in 0..rows {
                for j in 0..w {
                    let idx = n * w_total + off + j;
                    let m = mask[idx];
                    let got = out[1 + idx];
                    if m == 0.0 {
                        assert_eq!(got.to_bits(), 0, "dropped must be +0");
                    } else {
                        let want = s[n * w + j] * m;
                        same(&[got], &[want], "kept");
                    }
                }
            }
            off += w;
        }
        // 残した位置の -0 * scale は -0 のまま。
        let mut o2 = vec![SENT; 1];
        let blk = ColumnBlock {
            col_offset: 0,
            total_cols: 1,
        };
        concat_dropout_ref(&[-0.0], 1, 1, &[2.0], blk, &mut o2, 0).unwrap();
        assert_eq!(o2[0].to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn concat_dropout_does_not_touch_other_columns() {
        let blk = ColumnBlock {
            col_offset: 1,
            total_cols: 3,
        };
        let mut out = vec![SENT; 6];
        concat_dropout_ref(&[1.0, 2.0], 2, 1, &[1.0; 6], blk, &mut out, 0).unwrap();
        assert_eq!(out, vec![SENT, 1.0, SENT, SENT, 2.0, SENT]);
    }

    #[test]
    fn split_backward_does_not_overwrite() {
        let blk = ColumnBlock {
            col_offset: 1,
            total_cols: 3,
        };
        let g = [9.0, -1.0, f32::NAN, 9.0, 2.0, 9.0];
        let mask = [1.0, 0.0, 0.0, 1.0, 2.0, 1.0];
        let mut out = vec![SENT; 5];
        split_dropout_backward_ref(&g, &mask, 2, blk, 2, &mut out, 1).unwrap();
        assert_eq!(out[0], SENT);
        assert_eq!(out[1].to_bits(), (-0.0f32).to_bits());
        assert!(out[2].is_nan());
        assert_eq!(out[3], 4.0);
        assert_eq!(out[4], 9.0);
    }

    #[test]
    fn dx_hits_known_case() {
        let h = dx_hits_from_arg(&[2, -1, 2, 0, 0, 1], 2, 3, 3).unwrap();
        assert_eq!(h.ptr, vec![0, 0, 0, 2, 4, 5, 5]);
        assert_eq!(h.hit_o, vec![0, 2, 0, 1, 2]);
        assert_eq!(h.view().ptr.len(), 7);
        let none = dx_hits_from_arg(&[-1, -1], 1, 2, 4).unwrap();
        assert!(none.hit_o.is_empty());
    }

    #[test]
    fn dx_hits_matches_brute_force() {
        let mut r = Lcg(7);
        let (n, o, t_out) = (5, 9, 6);
        let arg: Vec<i32> = (0..n * o)
            .map(|_| {
                let v = r.next() as usize % (t_out + 1);
                if v == t_out { -1 } else { v as i32 }
            })
            .collect();
        let h = dx_hits_from_arg(&arg, n, o, t_out).unwrap();
        let mut want_ptr = vec![0u32];
        let mut want_hit = Vec::new();
        for ni in 0..n {
            for tp in 0..t_out {
                for oi in 0..o {
                    if arg[ni * o + oi] == tp as i32 {
                        want_hit.push(oi as u32);
                    }
                }
                want_ptr.push(want_hit.len() as u32);
            }
        }
        assert_eq!(h.ptr, want_ptr);
        assert_eq!(h.hit_o, want_hit);
    }

    #[test]
    fn errors_leave_output_untouched() {
        let mut out = vec![SENT; 4];
        let blk = ColumnBlock {
            col_offset: 1,
            total_cols: 2,
        };
        // 区間外
        assert!(concat_dropout_ref(&[1.0, 2.0], 2, 2, &[1.0; 4], blk, &mut out, 0).is_err());
        // mask 長の不一致
        assert!(concat_dropout_ref(&[1.0, 2.0], 2, 1, &[1.0; 3], blk, &mut out, 0).is_err());
        // 出力不足・offset overflow
        assert!(concat_dropout_ref(&[1.0, 2.0], 2, 1, &[1.0; 4], blk, &mut out, 1).is_err());
        assert!(
            concat_dropout_ref(&[1.0, 2.0], 2, 1, &[1.0; 4], blk, &mut out, usize::MAX).is_err()
        );
        assert!(split_dropout_backward_ref(&[1.0; 4], &[1.0; 3], 2, blk, 1, &mut out, 0).is_err());
        assert!(split_dropout_backward_ref(&[1.0; 4], &[1.0; 4], 2, blk, 2, &mut out, 0).is_err());
        assert!(split_dropout_backward_ref(&[1.0; 4], &[1.0; 4], 2, blk, 1, &mut out, 3).is_err());
        // 形の積の overflow・長さ不一致
        assert!(transpose_copy_ref(&[1.0], [usize::MAX, 2, 1], &mut out, 0).is_err());
        assert!(transpose_copy_ref(&[1.0; 3], [1, 2, 2], &mut out, 0).is_err());
        assert!(transpose_copy_ref(&[1.0; 4], [1, 2, 2], &mut out, 1).is_err());
        assert_eq!(out, vec![SENT; 4]);
        // arg の範囲外
        assert!(dx_hits_from_arg(&[3], 1, 1, 3).is_err());
        assert!(dx_hits_from_arg(&[-2], 1, 1, 3).is_err());
        assert!(dx_hits_from_arg(&[0, 0], 1, 1, 3).is_err());
        assert!(dx_hits_from_arg(&[0], usize::MAX, 2, 3).is_err());
    }

    #[test]
    fn multi_bits_follow_layout_and_reject_bad_arg() {
        use crate::replay_parts::multi_forward_layout;
        for t_out in [1usize, 32, 33] {
            let l = multi_forward_layout(2, &[(72, t_out)]).unwrap();
            let br = l.branches[0];
            let mut arg = vec![-1i32; 2 * 72];
            arg[70] = (t_out - 1) as i32;
            arg[72 + 3] = 0;
            let bits = multi_forward_bits_ref(&arg, 2, &br).unwrap();
            assert_eq!(bits.len(), l.bits_len);
            let last = t_out - 1;
            let w = br.words_per_row;
            assert_eq!(bits[w + last / 32], 1 << (last % 32));
            assert_eq!(bits[2 * w], 1);
            assert_eq!(bits.iter().map(|b| b.count_ones()).sum::<u32>(), 2);
        }
        let l = multi_forward_layout(1, &[(4, 3)]).unwrap();
        let br = l.branches[0];
        assert!(multi_forward_bits_ref(&[0, -1, 3, 0], 1, &br).is_err());
        assert!(multi_forward_bits_ref(&[0, -2, 1, 0], 1, &br).is_err());
        assert!(multi_forward_bits_ref(&[0, 1], 1, &br).is_err());
    }
}
