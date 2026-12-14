//! 記録と再生の小カーネル（`shaders/replay_small.metal`）の起動計画と、カーネルの逐語ホストモデル。
//!
//! - 役割: `replay_small.rs`（macOS 限定）が、確保・encode より前に `plan_*` を呼ぶ。検査の順序とエラー型は
//!   CPU 実装（`backend-cpu::ops_replay_parts`・`tensor_core::replay_ref`）に揃え、Metal 固有の u32 上限は最後に判定する。
//!   `objc2` に触れないので cfg なしで、Linux CI で単体テストが回る。
//! - 境界検査（REQ-8）: 区間は `checked_*` で算出し、書き込み前に済ませる。モデルはカーネルと同じ添字・同じ終端検査で、
//!   範囲外なら書かずに status を立てる。
//! - 数値: コピー系は u32 のビット列のまま運ぶ（NaN の payload と -0 を保つ）。dropout 系は乗算 1 回だけ。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::{ColumnBlock, RowFill};

use crate::conv_forward_model::ViewSpec;
use crate::pad::pad8;

/// 1 次元ディスパッチの総スレッド数と、カーネルへ渡す起動引数（すべて u32）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransposeLaunch {
    pub total: u32,
    pub p: u32,
    pub q: u32,
    pub src_off: u32,
    pub out_off: u32,
    pub src_end: u32,
    pub out_end: u32,
}

/// concat×dropout・split×dropout 逆伝播の共通の起動引数。`a` は concat では `src`、split では `g`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DropoutLaunch {
    pub total: u32,
    pub width: u32,
    pub w_total: u32,
    pub col_off: u32,
    pub a_off: u32,
    pub mask_off: u32,
    pub out_off: u32,
    pub a_end: u32,
    pub mask_end: u32,
    pub out_end: u32,
}

/// `fill_rows` の起動引数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillLaunch {
    pub total: u32,
    pub start: u32,
    pub dst_end: u32,
}

/// 0 詰めコピー・切り出しコピーの起動引数。出力は `[out_rows, out_cols]` で、
/// 先頭 `copy_rows × copy_cols` を `src`（行幅 `src_ld`）から写し、残りは 0。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadCopyLaunch {
    pub total: u32,
    pub out_cols: u32,
    pub copy_rows: u32,
    pub copy_cols: u32,
    pub src_ld: u32,
    pub src_off: u32,
    pub out_off: u32,
    pub src_end: u32,
    pub out_end: u32,
}

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn overflow() -> BackendError {
    shape_err(ShapeError::ElementCountOverflow)
}

fn mul(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b).ok_or_else(overflow)
}

fn add(a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_add(b).ok_or_else(overflow)
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn rank(shape: &[usize], expected: usize) -> Result<(), BackendError> {
    if shape.len() == expected {
        Ok(())
    } else {
        Err(shape_err(ShapeError::RankMismatch {
            expected,
            actual: shape.len(),
        }))
    }
}

fn mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    shape_err(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

/// 書き込み・読み出し区間 `[offset, offset+len)` が `cap` の内側にあるか検査する。
fn region(what: &str, offset: usize, len: usize, cap: usize) -> Result<(), BackendError> {
    let end = add(offset, len)?;
    if end > cap {
        return Err(invalid(format!(
            "{what} range [{offset}, {end}) exceeds buffer length {cap}"
        )));
    }
    Ok(())
}

/// Metal 固有の上限（カーネルの添字・終端は u32）。
fn to_u32(what: &str, v: usize) -> Result<u32, BackendError> {
    u32::try_from(v)
        .map_err(|_| BackendError::Unsupported(format!("replay_small: {what} が u32 に収まらない")))
}

/// 出力側の書き込み先。`cap` は `numel` と確保実体の長さの小さいほう。
#[derive(Debug, Clone, Copy)]
pub struct OutSpec {
    pub offset: usize,
    pub cap: usize,
}

fn column_block_check(block: ColumnBlock, width: usize) -> Result<(), BackendError> {
    let end = add(block.col_offset, width)?;
    if end > block.total_cols {
        return Err(shape_err(ShapeError::IndexOutOfRange {
            dim: 1,
            index: i64::try_from(end).unwrap_or(i64::MAX),
            dim_size: block.total_cols,
        }));
    }
    Ok(())
}

/// `src [B,P,Q]` → `[B,Q,P]`。総要素数 0 は `Ok(None)`（起動しない）。
pub fn plan_transpose(
    src: ViewSpec<'_>,
    out: OutSpec,
) -> Result<Option<TransposeLaunch>, BackendError> {
    rank(src.shape, 3)?;
    let (b, p, q) = (src.shape[0], src.shape[1], src.shape[2]);
    let total = mul(mul(b, p)?, q)?;
    region("write", out.offset, total, out.cap)?;
    region("read", src.offset, total, src.buf_len)?;
    let launch = TransposeLaunch {
        total: to_u32("total", total)?,
        p: to_u32("P", p)?,
        q: to_u32("Q", q)?,
        src_off: to_u32("src offset", src.offset)?,
        out_off: to_u32("out offset", out.offset)?,
        src_end: to_u32("src length", src.buf_len)?,
        out_end: to_u32("out length", out.cap)?,
    };
    Ok((total > 0).then_some(launch))
}

/// `src [N,w]` を `[N,W]` の列区間へ書く（`mask [N,W]` が 0 の位置は +0）。
pub fn plan_concat_dropout(
    src: ViewSpec<'_>,
    mask: ViewSpec<'_>,
    block: ColumnBlock,
    out: OutSpec,
) -> Result<Option<DropoutLaunch>, BackendError> {
    rank(src.shape, 2)?;
    rank(mask.shape, 2)?;
    if mask.shape[1] != block.total_cols {
        return Err(mismatch(mask.shape, &[0, block.total_cols]));
    }
    let rows = mask.shape[0];
    if src.shape[0] != rows {
        return Err(mismatch(src.shape, mask.shape));
    }
    let full = mul(rows, block.total_cols)?;
    region("write", out.offset, full, out.cap)?;
    let width = src.shape[1];
    column_block_check(block, width)?;
    let src_len = mul(rows, width)?;
    region("read", src.offset, src_len, src.buf_len)?;
    region("read", mask.offset, full, mask.buf_len)?;
    let launch = DropoutLaunch {
        total: to_u32("total", src_len)?,
        width: to_u32("width", width)?,
        w_total: to_u32("total_cols", block.total_cols)?,
        col_off: to_u32("col_offset", block.col_offset)?,
        a_off: to_u32("src offset", src.offset)?,
        mask_off: to_u32("mask offset", mask.offset)?,
        out_off: to_u32("out offset", out.offset)?,
        a_end: to_u32("src length", src.buf_len)?,
        mask_end: to_u32("mask length", mask.buf_len)?,
        out_end: to_u32("out length", out.cap)?,
    };
    Ok((src_len > 0).then_some(launch))
}

/// `g`・`mask`（`[N,W]`）の列区間を `g * mask` で `out[out_offset..]` の `[N,width]` へ書く。
pub fn plan_split_dropout_backward(
    g: ViewSpec<'_>,
    mask: ViewSpec<'_>,
    block: ColumnBlock,
    width: usize,
    out: OutSpec,
) -> Result<Option<DropoutLaunch>, BackendError> {
    rank(g.shape, 2)?;
    rank(mask.shape, 2)?;
    if mask.shape[1] != block.total_cols {
        return Err(mismatch(mask.shape, &[0, block.total_cols]));
    }
    let rows = mask.shape[0];
    if g.shape != mask.shape {
        return Err(mismatch(g.shape, mask.shape));
    }
    let out_len = mul(rows, width)?;
    region("write", out.offset, out_len, out.cap)?;
    column_block_check(block, width)?;
    let full = mul(rows, block.total_cols)?;
    region("read", g.offset, full, g.buf_len)?;
    region("read", mask.offset, full, mask.buf_len)?;
    let launch = DropoutLaunch {
        total: to_u32("total", out_len)?,
        width: to_u32("width", width)?,
        w_total: to_u32("total_cols", block.total_cols)?,
        col_off: to_u32("col_offset", block.col_offset)?,
        a_off: to_u32("g offset", g.offset)?,
        mask_off: to_u32("mask offset", mask.offset)?,
        out_off: to_u32("out offset", out.offset)?,
        a_end: to_u32("g length", g.buf_len)?,
        mask_end: to_u32("mask length", mask.buf_len)?,
        out_end: to_u32("out length", out.cap)?,
    };
    Ok((out_len > 0).then_some(launch))
}

/// 行の範囲埋め。`cap` は `dst` の `numel` と確保実体の長さの小さいほう。
pub fn plan_fill_rows(rows: RowFill, cap: usize) -> Result<Option<FillLaunch>, BackendError> {
    let start = add(rows.offset, mul(rows.row_start, rows.row_len)?)?;
    let len = mul(rows.row_count, rows.row_len)?;
    region("write", start, len, cap)?;
    let launch = FillLaunch {
        total: to_u32("total", len)?,
        start: to_u32("start", start)?,
        dst_end: to_u32("dst length", cap)?,
    };
    Ok((len > 0).then_some(launch))
}

/// 出力 `[out_rows, out_cols]` の先頭 `copy_rows × copy_cols` を `src` から写し、残りを 0 にする。
pub fn plan_pad_copy(
    src: (usize, usize, usize), // (offset, ld, buf_len)
    copy: (usize, usize),       // (rows, cols)
    out_dims: (usize, usize),   // (rows, cols)
    out: OutSpec,
) -> Result<Option<PadCopyLaunch>, BackendError> {
    let ((src_off, src_ld, src_len), (copy_rows, copy_cols), (out_rows, out_cols)) =
        (src, copy, out_dims);
    if copy_rows > out_rows || copy_cols > out_cols || copy_cols > src_ld {
        return Err(invalid(format!(
            "pad_copy: copy [{copy_rows}, {copy_cols}] exceeds out [{out_rows}, {out_cols}] or src ld {src_ld}"
        )));
    }
    let total = mul(out_rows, out_cols)?;
    region("write", out.offset, total, out.cap)?;
    let read_len = if copy_rows == 0 || copy_cols == 0 {
        0
    } else {
        add(mul(copy_rows - 1, src_ld)?, copy_cols)?
    };
    region("read", src_off, read_len, src_len)?;
    let launch = PadCopyLaunch {
        total: to_u32("total", total)?,
        out_cols: to_u32("out cols", out_cols)?,
        copy_rows: to_u32("copy rows", copy_rows)?,
        copy_cols: to_u32("copy cols", copy_cols)?,
        src_ld: to_u32("src ld", src_ld)?,
        src_off: to_u32("src offset", src_off)?,
        out_off: to_u32("out offset", out.offset)?,
        src_end: to_u32("src length", src_len)?,
        out_end: to_u32("out length", out.cap)?,
    };
    Ok((total > 0).then_some(launch))
}

/// 8 の倍数へ詰めた NN GEMM の実効次元と、各オペランドの詰めの要否。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmPadPlan {
    pub m_eff: usize,
    pub n_eff: usize,
    pub k_eff: usize,
    /// 論理形と実効形が一致し offset が 0 なら、詰めずにそのまま結線してよい。
    pub a_direct: bool,
    pub b_direct: bool,
    /// 詰めたバッファの要素数（A・B・C）。
    pub a_pad_len: usize,
    pub b_pad_len: usize,
    pub c_pad_len: usize,
}

/// `gemm_nn_auto_tracked` の次元計画。`m`・`n`・`k` が 0 のときは `Unsupported`
/// （待たずに正しく書けない）。積と u32 上限は `checked_*` で書き込み前に判定する。
pub fn plan_gemm_nn_pad(
    m: usize,
    n: usize,
    k: usize,
    a_offset: usize,
    b_offset: usize,
) -> Result<GemmPadPlan, BackendError> {
    if m == 0 || n == 0 || k == 0 {
        return Err(BackendError::Unsupported(
            "gemm_nn_auto_tracked: zero-sized dimension cannot be written without a wait".into(),
        ));
    }
    // pad8 の切り上げ乗算が overflow しないよう、先に各次元の u32 収容を確かめる。
    for (what, v) in [("m", m), ("n", n), ("k", k)] {
        to_u32(what, v)?;
    }
    mul(m, k)?;
    mul(k, n)?;
    mul(m, n)?;
    let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
    let a_pad_len = mul(m_eff, k_eff)?;
    let b_pad_len = mul(k_eff, n_eff)?;
    let c_pad_len = mul(m_eff, n_eff)?;
    for (what, v) in [
        ("m", m_eff),
        ("n", n_eff),
        ("k", k_eff),
        ("A pad", a_pad_len),
        ("B pad", b_pad_len),
        ("C pad", c_pad_len),
    ] {
        to_u32(what, v)?;
    }
    Ok(GemmPadPlan {
        m_eff,
        n_eff,
        k_eff,
        a_direct: m == m_eff && k == k_eff && a_offset == 0,
        b_direct: k == k_eff && n == n_eff && b_offset == 0,
        a_pad_len,
        b_pad_len,
        c_pad_len,
    })
}

// ---- カーネルの逐語モデル（`shaders/replay_small.metal` と同じ添字・同じ終端検査）----

fn get(buf: &[u32], idx: u64, end: u32) -> Option<u32> {
    if idx >= u64::from(end) {
        return None;
    }
    buf.get(usize::try_from(idx).ok()?).copied()
}

fn put(buf: &mut [u32], idx: u64, end: u32, v: u32) -> bool {
    if idx >= u64::from(end) {
        return false;
    }
    match usize::try_from(idx).ok().and_then(|i| buf.get_mut(i)) {
        Some(slot) => {
            *slot = v;
            true
        }
        None => false,
    }
}

/// `replay_transpose_f32` のモデル。戻り値は status（0 なら範囲違反なし）。
pub fn transpose_model(l: &TransposeLaunch, src: &[u32], out: &mut [u32]) -> u32 {
    let mut status = 0;
    for gid in 0..u64::from(l.total) {
        if l.p == 0 || l.q == 0 {
            status = 1;
            continue;
        }
        let (p, q) = (u64::from(l.p), u64::from(l.q));
        let b = gid / (q * p);
        let rem = gid % (q * p);
        let (qi, pi) = (rem / p, rem % p);
        let s = u64::from(l.src_off) + (b * p + pi) * q + qi;
        let o = u64::from(l.out_off) + gid;
        let Some(v) = get(src, s, l.src_end) else {
            status = 1;
            continue;
        };
        if !put(out, o, l.out_end, v) {
            status = 1;
        }
    }
    status
}

/// `replay_concat_dropout_f32` のモデル。`m == 0.0`（-0 を含む）の位置は +0、それ以外は乗算 1 回。
pub fn concat_dropout_model(l: &DropoutLaunch, src: &[u32], mask: &[u32], out: &mut [u32]) -> u32 {
    let mut status = 0;
    for gid in 0..u64::from(l.total) {
        if l.width == 0 {
            status = 1;
            continue;
        }
        let width = u64::from(l.width);
        let (n, j) = (gid / width, gid % width);
        let midx = n * u64::from(l.w_total) + u64::from(l.col_off) + j;
        let (Some(sv), Some(mv)) = (
            get(src, u64::from(l.a_off) + gid, l.a_end),
            get(mask, u64::from(l.mask_off) + midx, l.mask_end),
        ) else {
            status = 1;
            continue;
        };
        let m = f32::from_bits(mv);
        let v = if m == 0.0 {
            0.0f32
        } else {
            f32::from_bits(sv) * m
        };
        if !put(out, u64::from(l.out_off) + midx, l.out_end, v.to_bits()) {
            status = 1;
        }
    }
    status
}

/// `replay_split_dropout_bwd_f32` のモデル。`g * mask` のみ（+0 の上書きはしない）。
pub fn split_dropout_backward_model(
    l: &DropoutLaunch,
    g: &[u32],
    mask: &[u32],
    out: &mut [u32],
) -> u32 {
    let mut status = 0;
    for gid in 0..u64::from(l.total) {
        if l.width == 0 {
            status = 1;
            continue;
        }
        let width = u64::from(l.width);
        let (n, j) = (gid / width, gid % width);
        let idx = n * u64::from(l.w_total) + u64::from(l.col_off) + j;
        let (Some(gv), Some(mv)) = (
            get(g, u64::from(l.a_off) + idx, l.a_end),
            get(mask, u64::from(l.mask_off) + idx, l.mask_end),
        ) else {
            status = 1;
            continue;
        };
        let v = f32::from_bits(gv) * f32::from_bits(mv);
        if !put(out, u64::from(l.out_off) + gid, l.out_end, v.to_bits()) {
            status = 1;
        }
    }
    status
}

/// `replay_fill_rows_u32` のモデル。
pub fn fill_rows_model(l: &FillLaunch, value_bits: u32, dst: &mut [u32]) -> u32 {
    let mut status = 0;
    for gid in 0..u64::from(l.total) {
        if !put(dst, u64::from(l.start) + gid, l.dst_end, value_bits) {
            status = 1;
        }
    }
    status
}

/// `replay_pad_copy_u32` のモデル。
pub fn pad_copy_model(l: &PadCopyLaunch, src: &[u32], out: &mut [u32]) -> u32 {
    let mut status = 0;
    for gid in 0..u64::from(l.total) {
        if l.out_cols == 0 {
            status = 1;
            continue;
        }
        let oc = u64::from(l.out_cols);
        let (r, c) = (gid / oc, gid % oc);
        let o = u64::from(l.out_off) + gid;
        let v = if r < u64::from(l.copy_rows) && c < u64::from(l.copy_cols) {
            let s = u64::from(l.src_off) + r * u64::from(l.src_ld) + c;
            match get(src, s, l.src_end) {
                Some(v) => v,
                None => {
                    status = 1;
                    continue;
                }
            }
        } else {
            0
        };
        if !put(out, o, l.out_end, v) {
            status = 1;
        }
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_gemm_nn_pad_rejects_huge_dims_without_overflow() {
        for (m, n, k) in [
            (usize::MAX, 1, 1),
            (1, usize::MAX, 1),
            (1, 1, usize::MAX),
            (u32::MAX as usize, 1, 1),
        ] {
            assert!(matches!(
                plan_gemm_nn_pad(m, n, k, 0, 0),
                Err(BackendError::Unsupported(_))
            ));
        }
    }
    use crate::pad::{pad_matrix, unpad_matrix};
    use fandhe_ai_tensor_core::replay_ref::{
        concat_dropout_ref, split_dropout_backward_ref, transpose_copy_ref,
    };

    /// ±0・±inf・NaN の各 payload・subnormal・最大有限値・通常値。
    fn specials() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_0000),
            f32::from_bits(0x7FC0_1234),
            f32::from_bits(0xFFC0_0001),
            f32::from_bits(0x7F80_0001), // signaling NaN
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MAX,
            f32::MIN,
            1.5,
            -2.25,
            1.0 / 0.7,
        ]
    }

    fn data(n: usize, salt: usize) -> Vec<f32> {
        let sp = specials();
        (0..n)
            .map(|i| {
                if (i + salt).is_multiple_of(5) {
                    sp[(i * 7 + salt) % sp.len()]
                } else {
                    ((i * 31 + salt) % 97) as f32 * 0.37 - 11.0
                }
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn view<'a>(shape: &'a [usize], offset: usize, buf_len: usize) -> ViewSpec<'a> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    /// NaN はクラス一致、それ以外は bit 一致。
    fn assert_same(got: &[u32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let g = f32::from_bits(g);
            if w.is_nan() {
                assert!(g.is_nan(), "index {i}: NaN 期待");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "index {i}");
            }
        }
    }

    fn transpose_case(dims: [usize; 3], src_off: usize, out_off: usize) {
        let total = dims[0] * dims[1] * dims[2];
        let src_buf = data(src_off + total + 3, 1);
        let src = &src_buf[src_off..src_off + total];
        let out_len = out_off + total + 2;
        let sentinel = f32::from_bits(0xDEAD_BEEF);
        let mut want = vec![sentinel; out_len];
        transpose_copy_ref(src, dims, &mut want, out_off).unwrap();
        let shape = dims;
        let l = plan_transpose(
            view(&shape, src_off, src_buf.len()),
            OutSpec {
                offset: out_off,
                cap: out_len,
            },
        )
        .unwrap()
        .unwrap();
        let mut got = vec![sentinel.to_bits(); out_len];
        assert_eq!(transpose_model(&l, &bits(&src_buf), &mut got), 0);
        assert_same(&got, &want);
    }

    #[test]
    fn transpose_matches_ref() {
        transpose_case([64, 135, 64], 0, 0);
        transpose_case([3, 5, 7], 4, 9);
        transpose_case([1, 9, 1], 0, 0);
        transpose_case([2, 1, 6], 1, 0);
    }

    fn block_case(rows: usize, w_total: usize, col_off: usize, width: usize, offs: [usize; 3]) {
        let [a_off, m_off, o_off] = offs;
        let mask_full = {
            let mut v = data(m_off + rows * w_total + 2, 3);
            for (i, x) in v.iter_mut().enumerate() {
                match i % 6 {
                    0 => *x = 0.0,
                    1 => *x = -0.0,
                    2 => *x = 1.0 / 0.7,
                    _ => {}
                }
            }
            v
        };
        let a_full = data(a_off + rows * width.max(w_total) + 2, 5);
        let block = ColumnBlock {
            col_offset: col_off,
            total_cols: w_total,
        };
        let sentinel = f32::from_bits(0xDEAD_BEEF);

        // concat
        let src = &a_full[a_off..a_off + rows * width];
        let mask = &mask_full[m_off..m_off + rows * w_total];
        let out_len = o_off + rows * w_total + 3;
        let mut want = vec![sentinel; out_len];
        concat_dropout_ref(src, rows, width, mask, block, &mut want, o_off).unwrap();
        let (ss, ms) = ([rows, width], [rows, w_total]);
        let plan = plan_concat_dropout(
            view(&ss, a_off, a_full.len()),
            view(&ms, m_off, mask_full.len()),
            block,
            OutSpec {
                offset: o_off,
                cap: out_len,
            },
        )
        .unwrap();
        let mut got = vec![sentinel.to_bits(); out_len];
        if let Some(l) = plan {
            assert_eq!(
                concat_dropout_model(&l, &bits(&a_full), &bits(&mask_full), &mut got),
                0
            );
        }
        assert_same(&got, &want);

        // split
        let g = &a_full_g(rows, w_total, a_off);
        let g_slice = &g[a_off..a_off + rows * w_total];
        let out_len = o_off + rows * width + 3;
        let mut want = vec![sentinel; out_len];
        split_dropout_backward_ref(g_slice, mask, rows, block, width, &mut want, o_off).unwrap();
        let plan = plan_split_dropout_backward(
            view(&ms, a_off, g.len()),
            view(&ms, m_off, mask_full.len()),
            block,
            width,
            OutSpec {
                offset: o_off,
                cap: out_len,
            },
        )
        .unwrap();
        let mut got = vec![sentinel.to_bits(); out_len];
        if let Some(l) = plan {
            assert_eq!(
                split_dropout_backward_model(&l, &bits(g), &bits(&mask_full), &mut got),
                0
            );
        }
        assert_same(&got, &want);
    }

    fn a_full_g(rows: usize, w_total: usize, off: usize) -> Vec<f32> {
        data(off + rows * w_total + 2, 9)
    }

    #[test]
    fn dropout_blocks_match_ref() {
        // C3: [64, 384] を o=128 の 3 区間。
        for c in 0..3 {
            block_case(64, 384, c * 128, 128, [0, 0, 0]);
        }
        block_case(53, 384, 128, 128, [0, 0, 0]);
        block_case(5, 12, 3, 4, [2, 1, 3]);
        block_case(4, 6, 0, 6, [0, 0, 0]);
        block_case(1, 3, 1, 1, [0, 7, 5]);
    }

    #[test]
    fn fill_rows_matches_cpu_fill() {
        for value in [-0.0f32, f32::from_bits(0x7FC0_1234), 3.5] {
            let rows = RowFill {
                offset: 3,
                row_len: 5,
                row_start: 2,
                row_count: 4,
                value,
            };
            let cap = 40;
            let sentinel = 0xDEAD_BEEFu32;
            let mut want = vec![sentinel; cap];
            let start = rows.offset + rows.row_start * rows.row_len;
            for w in &mut want[start..start + rows.row_count * rows.row_len] {
                *w = value.to_bits();
            }
            let l = plan_fill_rows(rows, cap).unwrap().unwrap();
            let mut got = vec![sentinel; cap];
            assert_eq!(fill_rows_model(&l, value.to_bits(), &mut got), 0);
            assert_eq!(got, want);
        }
        let zero = RowFill {
            offset: 0,
            row_len: 4,
            row_start: 1,
            row_count: 0,
            value: 1.0,
        };
        assert_eq!(plan_fill_rows(zero, 8).unwrap(), None);
    }

    fn pad_case(rows: usize, cols: usize, src_off: usize) {
        let (re, ce) = (pad8(rows), pad8(cols));
        let src_buf = bits(&data(src_off + rows * cols + 2, 2));
        let src_f: Vec<f32> = src_buf[src_off..src_off + rows * cols]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect();
        let want = pad_matrix(&src_f, rows, cols, re, ce).into_owned();
        let l = plan_pad_copy(
            (src_off, cols, src_buf.len()),
            (rows, cols),
            (re, ce),
            OutSpec {
                offset: 0,
                cap: re * ce,
            },
        )
        .unwrap()
        .unwrap();
        let mut got = vec![0xDEAD_BEEFu32; re * ce];
        assert_eq!(pad_copy_model(&l, &src_buf, &mut got), 0);
        assert_same(&got, &want);

        // 切り出し（実効形 → 論理形）。
        let un = unpad_matrix(want.clone(), re, ce, rows, cols);
        let padded_bits = bits(&want);
        let l = plan_pad_copy(
            (0, ce, padded_bits.len()),
            (rows, cols),
            (rows, cols),
            OutSpec {
                offset: 2,
                cap: rows * cols + 2,
            },
        )
        .unwrap()
        .unwrap();
        let mut got = vec![0xDEAD_BEEFu32; rows * cols + 2];
        assert_eq!(pad_copy_model(&l, &padded_bits, &mut got), 0);
        assert_same(&got[2..], &un);
        assert_eq!(&got[..2], &[0xDEAD_BEEF; 2]);
    }

    #[test]
    fn pad_copy_matches_pad_and_unpad() {
        pad_case(53, 384, 0);
        pad_case(384, 9, 0);
        pad_case(64, 16, 0);
        pad_case(53, 9, 5);
        pad_case(1, 1, 0);
    }

    #[test]
    fn gemm_pad_plan_c3_shapes() {
        let p = plan_gemm_nn_pad(64, 9, 384, 0, 0).unwrap();
        assert_eq!((p.m_eff, p.n_eff, p.k_eff), (64, 16, 384));
        assert!(p.a_direct && !p.b_direct);
        assert_eq!(
            (p.a_pad_len, p.b_pad_len, p.c_pad_len),
            (64 * 384, 384 * 16, 64 * 16)
        );
        let p = plan_gemm_nn_pad(53, 9, 384, 0, 0).unwrap();
        assert_eq!(p.m_eff, 56);
        assert!(!p.a_direct);
        let p = plan_gemm_nn_pad(64, 16, 384, 4, 0).unwrap();
        assert!(!p.a_direct && p.b_direct, "offset があれば詰め直す");
        assert!(matches!(
            plan_gemm_nn_pad(0, 4, 4, 0, 0),
            Err(BackendError::Unsupported(_))
        ));
        assert!(plan_gemm_nn_pad(usize::MAX, 2, 2, 0, 0).is_err());
        assert!(matches!(
            plan_gemm_nn_pad(1 << 20, 1 << 20, 8, 0, 0),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn plans_reject_bad_regions_before_launch() {
        let shape = [2usize, 3, 4];
        // 出力区間が収まらない。
        assert!(matches!(
            plan_transpose(view(&shape, 0, 24), OutSpec { offset: 1, cap: 24 }),
            Err(BackendError::InvalidArgument(_))
        ));
        // 読み出し区間が収まらない。
        assert!(plan_transpose(view(&shape, 1, 24), OutSpec { offset: 0, cap: 24 }).is_err());
        // rank 違い。
        assert!(matches!(
            plan_transpose(view(&[2, 3], 0, 6), OutSpec { offset: 0, cap: 6 }),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // 列区間が幅を超える。
        let (ss, ms) = ([2usize, 4], [2usize, 6]);
        let block = ColumnBlock {
            col_offset: 3,
            total_cols: 6,
        };
        assert!(matches!(
            plan_concat_dropout(
                view(&ss, 0, 8),
                view(&ms, 0, 12),
                block,
                OutSpec { offset: 0, cap: 12 }
            ),
            Err(BackendError::ShapeMismatch(
                ShapeError::IndexOutOfRange { .. }
            ))
        ));
        // overflow。
        let fill = RowFill {
            offset: usize::MAX,
            row_len: 2,
            row_start: 1,
            row_count: 1,
            value: 0.0,
        };
        assert!(matches!(
            plan_fill_rows(fill, 10),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // u32 超過は Unsupported。
        let fill = RowFill {
            offset: 0,
            row_len: 1,
            row_start: 0,
            row_count: u32::MAX as usize + 1,
            value: 0.0,
        };
        assert!(matches!(
            plan_fill_rows(fill, usize::MAX),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn model_reports_status_and_skips_write_on_out_of_range() {
        let l = TransposeLaunch {
            total: 4,
            p: 2,
            q: 2,
            src_off: 0,
            out_off: 0,
            src_end: 4,
            out_end: 3,
        };
        let src = [1u32, 2, 3, 4];
        let mut out = [9u32; 4];
        assert_eq!(transpose_model(&l, &src, &mut out), 1);
        assert_eq!(out[3], 9, "範囲外の要素は書かない");
    }
}
