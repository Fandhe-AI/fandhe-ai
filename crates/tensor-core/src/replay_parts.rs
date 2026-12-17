//! 記録と再生の encode-only 部品（`BackendOps::*_tracked`）が受け取る引数の型。
//! データだけを持ち、検査と実行はバックエンド側が担う。

use crate::buffer::DeviceBufferView;
use crate::conv_pool_ref::ConvPoolNeed;
use crate::error::ShapeError;

/// 融合順伝播の入力。`x` は `[N,C,T]`、`w` は `[O,C,k]`、`b` は `[O]`、
/// `mask` は `[N,1,T_out]` か `[N,O,T_out]`。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolForwardDeviceArgs<'a> {
    pub x: DeviceBufferView<'a>,
    pub w: DeviceBufferView<'a>,
    pub b: Option<DeviceBufferView<'a>>,
    pub mask: DeviceBufferView<'a>,
    pub padding: usize,
}

/// dX 用の当たり表（CSR）。行 `n*T_out+tp` の区間に `arg[n,o]==tp` の `o` を昇順に並べる。
/// `ptr` の長さは `N*T_out+1`。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolDxHits<'a> {
    pub ptr: &'a [u32],
    pub hit_o: &'a [u32],
}

/// 融合の疎な逆伝播の入力。`arg` は順伝播が書いた `[N,O]`（i32 のビット列を f32 の格納に入れた形。暫定）。
/// `dw_offset`／`db_offset` は `need.dw`／`need.db` のときだけ `Some`。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolBackwardDeviceArgs<'a> {
    pub x: DeviceBufferView<'a>,
    pub w: DeviceBufferView<'a>,
    pub arg: DeviceBufferView<'a>,
    pub g: DeviceBufferView<'a>,
    pub padding: usize,
    pub need: ConvPoolNeed,
    pub dw_offset: Option<usize>,
    pub db_offset: Option<usize>,
    pub dx_hits: Option<ConvPoolDxHits<'a>>,
}

/// 幅 `W = total_cols` の行列のうち、列 `col_offset` から始まる区間。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnBlock {
    pub col_offset: usize,
    pub total_cols: usize,
}

/// NN GEMM の論理形（`a: [m,k]`・`b: [k,n]`・出力 `[m,n]`、すべて行優先）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmNnDims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// embedding 逆伝播の CSR。`offsets` の長さは `V+1`、`perm` の長さは `N`。
/// 行 `r` の添字は `perm[offsets[r]..offsets[r+1]]` で、`i` の昇順。
#[derive(Debug, Clone, Copy)]
pub struct EmbeddingCsr<'a> {
    pub offsets: &'a [u32],
    pub perm: &'a [u32],
}

/// 行の範囲埋め。`dst[offset + r*row_len ..][..row_len]`（`r` は `row_start..row_start+row_count`）を
/// `value` で上書きする。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowFill {
    pub offset: usize,
    pub row_len: usize,
    pub row_start: usize,
    pub row_count: usize,
    pub value: f32,
}

/// 非有限検査の「走った」ビット。検査部品が、dispatch を積んだ呼び出しの最後に 1 度だけフラグへ立てる。
/// カテゴリのビット（[`NonFiniteRange::bits`]）はこのビットを含められない。
pub const NONFINITE_RAN_BIT: u32 = 1 << 31;

/// 非有限検査の対象 1 区間。`src` の `numel()` 要素（先頭は `src.offset()`）を全て読む。
/// 要素が NaN か ±Inf（`f32::is_finite()` が偽）なら、フラグへ `bits` を OR する。
#[derive(Debug, Clone, Copy)]
pub struct NonFiniteRange<'a> {
    pub src: DeviceBufferView<'a>,
    /// 立てるカテゴリのビット。0 と [`NONFINITE_RAN_BIT`] を含む値は拒否される。
    pub bits: u32,
}

/// 3 枝融合順伝播（[`EmbedConvPoolMultiForwardArgs`]）が受け付ける枝の最大数。
pub const MULTI_FORWARD_MAX_BRANCHES: usize = 3;

/// 3 枝融合順伝播の `bits` が、1 つの語に畳むチャネル塊の幅（出力チャネル 64 本）。
pub const MULTI_FORWARD_BITS_BLOCK: usize = 64;

/// 3 枝融合順伝播の 1 枝ぶんの入力。`w` は `[O_b,C,k_b]`、`b` は `[O_b]`、
/// `mask` は `[N,1,T_out_b]` か `[N,O_b,T_out_b]`（加算マスク）。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolBranchDeviceArgs<'a> {
    pub w: DeviceBufferView<'a>,
    pub b: Option<DeviceBufferView<'a>>,
    pub mask: DeviceBufferView<'a>,
    pub padding: usize,
}

/// 3 枝融合順伝播の入力。`ids` は `[N,T]`（f32 に符号化した行番号）、`table` は `[V,C]`。
/// 枝の数は 1 以上 [`MULTI_FORWARD_MAX_BRANCHES`] 以下。
#[derive(Debug, Clone, Copy)]
pub struct EmbedConvPoolMultiForwardArgs<'a> {
    pub ids: DeviceBufferView<'a>,
    pub table: DeviceBufferView<'a>,
    pub branches: &'a [ConvPoolBranchDeviceArgs<'a>],
}

/// 3 枝融合逆伝播の 1 枝ぶんの入力。`w` は `[O_b,C,k_b]`、`g` は `[N,O_b]`。
/// `dw_offset`／`db_offset` は `need.dw`／`need.db` のときだけ `Some`（共通の `grad` 内の要素 offset）。
/// dX は合流のために常に求めるので `need.dx` は true を要求する。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolBranchBackwardArgs<'a> {
    pub w: DeviceBufferView<'a>,
    pub g: DeviceBufferView<'a>,
    pub padding: usize,
    pub need: ConvPoolNeed,
    pub dw_offset: Option<usize>,
    pub db_offset: Option<usize>,
}

/// 3 枝融合逆伝播の入力。`ids`・`table`・枝の並びは順伝播（[`EmbedConvPoolMultiForwardArgs`]）と同じ。
/// `info`・`bits` は順伝播の出力（配置は [`multi_forward_layout`]。`info` は面 0 = arg だけを読む）。
/// `merge_order` は dX を合流する枝の並び（`0..枝数` の置換）。先頭の枝の dX から始め、
/// 以降は `既存 + 次の枝` を f32 の加算で重ねる（eager の勾配合流と同じ順）。
/// dX は `[N,T,C]`（embedding 逆伝播の入力と同じ配置）で、合流済みの値を上書きする。
#[derive(Debug, Clone, Copy)]
pub struct ConvPoolMultiBackwardArgs<'a> {
    pub ids: DeviceBufferView<'a>,
    pub table: DeviceBufferView<'a>,
    pub info: DeviceBufferView<'a>,
    pub bits: DeviceBufferView<'a>,
    pub branches: &'a [ConvPoolBranchBackwardArgs<'a>],
    pub merge_order: &'a [usize],
}

/// 1 枝ぶんの出力の配置。`col_off` は `pooled3`・`info` の列、`bits_off` は `bits` の語単位の offset。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiBranchLayout {
    pub o: usize,
    pub t_out: usize,
    /// `ceil(o / MULTI_FORWARD_BITS_BLOCK)`。
    pub blocks: usize,
    /// `ceil(t_out / 32)`。
    pub words_per_row: usize,
    pub col_off: usize,
    pub bits_off: usize,
    /// この枝が使う threadgroup の x 方向の先頭（前の枝の `blocks` の累積）。
    pub block_start: usize,
}

/// 3 枝融合順伝播の出力の配置。
///
/// - `pooled3`: `[N, sum_o]` の行優先。枝 b は列 `[col_off, col_off + o)`。
/// - `info`: `[3, N, sum_o]`。面 0 = arg、面 1 = 一致数、面 2 = 有効ビット（いずれも u32 のビット列）。
/// - `bits`: 枝 b の領域は `bits_off` から `N * blocks * words_per_row` 語。語の添字は
///   `(n * blocks + blk) * words_per_row + w`、語 `t/32` の bit `t%32` が 1 なのは、チャネル塊 `blk` の
///   どれかの o が `arg[n,o] == t`（arg が 0 以上）のときだけ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiForwardLayout {
    pub n: usize,
    pub branches: Vec<MultiBranchLayout>,
    pub sum_o: usize,
    pub total_blocks: usize,
    pub pooled_len: usize,
    pub info_len: usize,
    pub bits_len: usize,
}

/// `branch_shapes` は枝ごとの `(o, t_out)`。桁あふれと枝数の違反は `ShapeError` にする。
pub fn multi_forward_layout(
    n: usize,
    branch_shapes: &[(usize, usize)],
) -> Result<MultiForwardLayout, ShapeError> {
    let ov = || ShapeError::ElementCountOverflow;
    if branch_shapes.is_empty() || branch_shapes.len() > MULTI_FORWARD_MAX_BRANCHES {
        return Err(ShapeError::ShapeMismatch {
            lhs: vec![branch_shapes.len()],
            rhs: vec![MULTI_FORWARD_MAX_BRANCHES],
        });
    }
    let (mut sum_o, mut total_blocks, mut bits_len) = (0usize, 0usize, 0usize);
    let mut branches = Vec::with_capacity(branch_shapes.len());
    for &(o, t_out) in branch_shapes {
        let blocks = o.div_ceil(MULTI_FORWARD_BITS_BLOCK);
        let words_per_row = t_out.div_ceil(32);
        let region = n
            .checked_mul(blocks)
            .and_then(|v| v.checked_mul(words_per_row))
            .ok_or_else(ov)?;
        branches.push(MultiBranchLayout {
            o,
            t_out,
            blocks,
            words_per_row,
            col_off: sum_o,
            bits_off: bits_len,
            block_start: total_blocks,
        });
        sum_o = sum_o.checked_add(o).ok_or_else(ov)?;
        total_blocks = total_blocks.checked_add(blocks).ok_or_else(ov)?;
        bits_len = bits_len.checked_add(region).ok_or_else(ov)?;
    }
    let pooled_len = n.checked_mul(sum_o).ok_or_else(ov)?;
    let info_len = pooled_len.checked_mul(3).ok_or_else(ov)?;
    Ok(MultiForwardLayout {
        n,
        branches,
        sum_o,
        total_blocks,
        pooled_len,
        info_len,
        bits_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_for_c3_shapes() {
        let l = multi_forward_layout(64, &[(128, 135), (128, 135), (128, 135)]).unwrap();
        assert_eq!(l.sum_o, 384);
        assert_eq!(l.total_blocks, 6);
        assert_eq!(l.pooled_len, 64 * 384);
        assert_eq!(l.info_len, 3 * 64 * 384);
        // 135 / 32 -> 5 語、128 / 64 -> 2 塊。
        assert_eq!(l.bits_len, 3 * 64 * 2 * 5);
        let b1 = l.branches[1];
        assert_eq!(
            (b1.col_off, b1.bits_off, b1.block_start),
            (128, 64 * 2 * 5, 2)
        );
        assert_eq!(l.branches[2].block_start, 4);
    }

    #[test]
    fn layout_handles_tails() {
        for (t_out, words) in [(1usize, 1usize), (32, 1), (33, 2)] {
            let l = multi_forward_layout(2, &[(72, t_out)]).unwrap();
            assert_eq!(l.branches[0].blocks, 2);
            assert_eq!(l.branches[0].words_per_row, words);
            assert_eq!(l.bits_len, 2 * 2 * words);
        }
    }

    #[test]
    fn layout_rejects_bad_branch_count_and_overflow() {
        assert!(multi_forward_layout(1, &[]).is_err());
        assert!(multi_forward_layout(1, &[(8, 8); 4]).is_err());
        assert!(multi_forward_layout(usize::MAX, &[(64, 1)]).is_err());
        assert!(multi_forward_layout(2, &[(usize::MAX, 1)]).is_err());
        assert!(multi_forward_layout(1 << 10, &[(64, usize::MAX)]).is_err());
    }
}
