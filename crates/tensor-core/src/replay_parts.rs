//! 記録と再生の encode-only 部品（`BackendOps::*_tracked`）が受け取る引数の型。
//! データだけを持ち、検査と実行はバックエンド側が担う。

use crate::buffer::DeviceBufferView;
use crate::conv_pool_ref::ConvPoolNeed;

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
