//! offset 付きバッファ結線（MT-3。`encoder_args::set_buffer_arg_at`）の検査を行う純関数モデル
//! （イシュー #4516・親 #4488。承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md`
//! §5 の不変条件 O1〜O3'・O6・O7、§12 条件 1）。
//!
//! # 役割と呼び出し文脈
//! `ctx.encode`／`dispatch_sync` のクロージャは `()` を返すためクロージャ内でエラーを返せない。一方で
//! 監査 §10 A04 は「検査はすべて最初の encode より前」を求める。そこで検査を本モジュールの純関数へ
//! 切り出し、`encoder_args::check_buffer_args`（macOS 限定。`MetalBuffer` の論理長を渡す）が本関数を
//! 呼んで**検査済みの結線だけ**を構築する。`unsafe` な結線（`set_buffer_arg_at`）は検査済み型しか
//! 受けないため、検査の迂回経路は型で閉じる（O7）。`objc2` 系 FFI に触れないので `cfg(target_os)` を
//! 付けず、Linux（CI）で境界・overflow・重なりを単体テストできる。
//!
//! # 基準
//! 範囲検査の基準は `MTLBuffer.length` ではなく **`MetalBuffer::len()`（論理長・f32 要素数）× 4 バイト**
//! である（プール確保のバッファは capacity が論理長以上のため。監査 §5）。要素サイズ（`elem_size`）は
//! カーネルのポインタ型の要素バイト数で、`float`・`uint`・`int` は 4、`ulong` は 8。`offset_elems`・
//! `numel` は「カーネルのポインタ型の要素」単位で数える（例: mean／rstd は f32 長 `rows * 2` の
//! バッファに `elem_size = 8`・`numel = rows` で結線する）。

use fandhe_ai_tensor_core::device::BackendError;

/// 論理長の要素（f32）のバイト数。
const F32_BYTES: usize = std::mem::size_of::<f32>();

/// 結線 1 本の検査入力。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferArgSpec {
    /// バッファの同一性判定用 id（同じ `MTLBuffer` なら同じ値。重なり検査 O6 の鍵）。
    pub buf_id: usize,
    /// バッファの論理長（f32 要素数。`MetalBuffer::len()`）。
    pub buf_len_f32: usize,
    /// カーネルのポインタ型の要素バイト数（4 または 8。O3'）。
    pub elem_size: usize,
    /// 先頭からの offset（ポインタ型の要素単位）。
    pub offset_elems: usize,
    /// カーネルが触る要素数（ポインタ型の要素単位。読み書きの両方に適用する）。
    pub numel: usize,
    /// 書き込む結線なら `true`（O6 の重なり検査で読み書きを区別する）。
    pub writable: bool,
    /// `[[buffer(i)]]` の index。
    pub index: usize,
}

/// 検査済みの結線（byte offset と index）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckedArg {
    pub index: usize,
    pub byte_offset: usize,
}

/// 結線検査の拒否理由（型付き。`debug_assert` に頼らない。O7）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferArgError {
    /// byte 換算の桁あふれ（O1）。
    Overflow { index: usize },
    /// `offset + numel` が論理長を超える（O2）。
    OutOfRange {
        index: usize,
        end_bytes: usize,
        len_bytes: usize,
    },
    /// 要素サイズが 4・8 以外（O3'）。
    BadElemSize { index: usize, elem_size: usize },
    /// 同じ `MTLBuffer` 上で、書き込み範囲が他の範囲と重なる（O6）。
    Overlap { a: usize, b: usize },
    /// 同じ index が 2 回結線される。
    DuplicateIndex { index: usize },
}

impl std::fmt::Display for BufferArgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow { index } => write!(f, "buffer arg {index}: byte size overflows usize"),
            Self::OutOfRange {
                index,
                end_bytes,
                len_bytes,
            } => write!(
                f,
                "buffer arg {index}: range end {end_bytes} bytes exceeds logical length {len_bytes} bytes"
            ),
            Self::BadElemSize { index, elem_size } => {
                write!(
                    f,
                    "buffer arg {index}: element size {elem_size} is not 4 or 8"
                )
            }
            Self::Overlap { a, b } => {
                write!(
                    f,
                    "buffer args {a} and {b} overlap on the same buffer with a write"
                )
            }
            Self::DuplicateIndex { index } => write!(f, "buffer arg index {index} bound twice"),
        }
    }
}

impl std::error::Error for BufferArgError {}

impl From<BufferArgError> for BackendError {
    fn from(e: BufferArgError) -> Self {
        BackendError::InvalidArgument(e.to_string())
    }
}

/// 結線の集合をまとめて検査する（最初の encode より前に呼ぶ）。全件が通ったときだけ検査済み結線を
/// 返し、1 件でも違反があれば `Err`（部分的に通さない）。
///
/// - O1: byte 換算は `checked_mul`
/// - O2: `(offset + numel) * elem_size <= buf_len_f32 * 4`（`checked_add`）。`numel == 0` でも
///   `offset` 自体が範囲内であることを要求する（空読み出しでも結線先が論理長の内側にあること）
/// - O3': `elem_size` は 4 か 8。byte offset は `offset_elems * elem_size` なので要素サイズの倍数
/// - O6: 同一 `buf_id` 上で、書き込み範囲が他の（読み書きを問わず）範囲と重なれば `Err`。
///   `numel == 0` の範囲は何も触れないので重なりとして数えない
pub fn check_buffer_args(specs: &[BufferArgSpec]) -> Result<Vec<CheckedArg>, BufferArgError> {
    struct Range {
        index: usize,
        buf_id: usize,
        start: usize,
        end: usize,
        writable: bool,
    }
    let mut checked = Vec::with_capacity(specs.len());
    let mut ranges: Vec<Range> = Vec::with_capacity(specs.len());
    for (i, s) in specs.iter().enumerate() {
        if specs[..i].iter().any(|p| p.index == s.index) {
            return Err(BufferArgError::DuplicateIndex { index: s.index });
        }
        if s.elem_size != 4 && s.elem_size != 8 {
            return Err(BufferArgError::BadElemSize {
                index: s.index,
                elem_size: s.elem_size,
            });
        }
        let overflow = BufferArgError::Overflow { index: s.index };
        let len_bytes = s
            .buf_len_f32
            .checked_mul(F32_BYTES)
            .ok_or_else(|| overflow.clone())?;
        let start = s
            .offset_elems
            .checked_mul(s.elem_size)
            .ok_or_else(|| overflow.clone())?;
        let end_elems = s
            .offset_elems
            .checked_add(s.numel)
            .ok_or_else(|| overflow.clone())?;
        let end = end_elems
            .checked_mul(s.elem_size)
            .ok_or_else(|| overflow.clone())?;
        if end > len_bytes {
            return Err(BufferArgError::OutOfRange {
                index: s.index,
                end_bytes: end,
                len_bytes,
            });
        }
        if s.numel > 0 {
            ranges.push(Range {
                index: s.index,
                buf_id: s.buf_id,
                start,
                end,
                writable: s.writable,
            });
        }
        checked.push(CheckedArg {
            index: s.index,
            byte_offset: start,
        });
    }
    for (i, a) in ranges.iter().enumerate() {
        for b in &ranges[i + 1..] {
            if a.buf_id == b.buf_id
                && (a.writable || b.writable)
                && a.start < b.end
                && b.start < a.end
            {
                return Err(BufferArgError::Overlap {
                    a: a.index,
                    b: b.index,
                });
            }
        }
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(
        buf_id: usize,
        len: usize,
        off: usize,
        numel: usize,
        w: bool,
        index: usize,
    ) -> BufferArgSpec {
        BufferArgSpec {
            buf_id,
            buf_len_f32: len,
            elem_size: 4,
            offset_elems: off,
            numel,
            writable: w,
            index,
        }
    }

    #[test]
    fn accepts_in_range_and_reports_byte_offset() {
        let c = check_buffer_args(&[spec(1, 10, 3, 7, false, 0)]).unwrap();
        assert_eq!(
            c,
            vec![CheckedArg {
                index: 0,
                byte_offset: 12
            }]
        );
    }

    #[test]
    fn rejects_one_past_end_and_accepts_exact_end() {
        assert!(check_buffer_args(&[spec(1, 10, 3, 7, false, 0)]).is_ok());
        let e = check_buffer_args(&[spec(1, 10, 3, 8, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::OutOfRange { .. }));
        let e = check_buffer_args(&[spec(1, 10, 11, 0, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::OutOfRange { .. }));
        assert!(check_buffer_args(&[spec(1, 10, 10, 0, false, 0)]).is_ok());
    }

    #[test]
    fn rejects_overflow_in_every_multiplication() {
        let e = check_buffer_args(&[spec(1, usize::MAX, 0, 1, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::Overflow { .. }));
        let e = check_buffer_args(&[spec(1, 10, usize::MAX, 1, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::Overflow { .. }));
        let e = check_buffer_args(&[spec(1, 10, 1, usize::MAX, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::Overflow { .. }));
        let e = check_buffer_args(&[spec(1, 10, usize::MAX / 4 + 1, 0, false, 0)]).unwrap_err();
        assert!(matches!(e, BufferArgError::Overflow { .. }));
    }

    #[test]
    fn elem_size_8_uses_f32_pair_length() {
        let mut s = spec(1, 2 * 5, 0, 5, true, 4);
        s.elem_size = 8;
        assert!(check_buffer_args(&[s]).is_ok());
        s.numel = 6;
        assert!(matches!(
            check_buffer_args(&[s]).unwrap_err(),
            BufferArgError::OutOfRange { .. }
        ));
        s.numel = 5;
        s.offset_elems = 1;
        let e = check_buffer_args(&[s]).unwrap_err();
        assert!(matches!(e, BufferArgError::OutOfRange { .. }));
        s.numel = 4;
        let c = check_buffer_args(&[s]).unwrap();
        assert_eq!(c[0].byte_offset, 8);
    }

    #[test]
    fn rejects_bad_elem_size() {
        for es in [0usize, 1, 2, 3, 5, 16] {
            let mut s = spec(1, 10, 0, 1, false, 0);
            s.elem_size = es;
            assert!(matches!(
                check_buffer_args(&[s]).unwrap_err(),
                BufferArgError::BadElemSize { .. }
            ));
        }
    }

    #[test]
    fn write_write_and_write_read_overlap_rejected_read_read_allowed() {
        // 書き込み同士（dγ・dβ が同じ grad 内で重なる場合）。
        let e = check_buffer_args(&[spec(1, 100, 0, 8, true, 4), spec(1, 100, 7, 8, true, 5)])
            .unwrap_err();
        assert!(matches!(e, BufferArgError::Overlap { .. }));
        // 書き込みと読み出し。
        let e = check_buffer_args(&[spec(1, 100, 0, 8, true, 4), spec(1, 100, 4, 2, false, 1)])
            .unwrap_err();
        assert!(matches!(e, BufferArgError::Overlap { .. }));
        // 読み出し同士は重なってよい（w・b が同じ連結 param を指す場合）。
        assert!(
            check_buffer_args(&[spec(1, 100, 0, 8, false, 1), spec(1, 100, 4, 8, false, 2)])
                .is_ok()
        );
        // 隣接（端点共有）は重ならない。
        assert!(
            check_buffer_args(&[spec(1, 100, 0, 8, true, 4), spec(1, 100, 8, 8, true, 5)]).is_ok()
        );
        // 別バッファは重ならない。
        assert!(
            check_buffer_args(&[spec(1, 100, 0, 8, true, 4), spec(2, 100, 0, 8, true, 5)]).is_ok()
        );
        // 空範囲は何にも重ならない。
        assert!(
            check_buffer_args(&[spec(1, 100, 0, 8, true, 4), spec(1, 100, 4, 0, true, 5)]).is_ok()
        );
    }

    #[test]
    fn overlap_is_judged_in_bytes_across_elem_sizes() {
        // f32 の [0, 4) 要素 = byte [0, 16) と、ulong の [1, 2) 要素 = byte [8, 16) は重なる。
        let mut u = spec(1, 100, 1, 1, false, 4);
        u.elem_size = 8;
        let e = check_buffer_args(&[spec(1, 100, 0, 4, true, 3), u]).unwrap_err();
        assert!(matches!(e, BufferArgError::Overlap { .. }));
    }

    #[test]
    fn rejects_duplicate_index() {
        let e = check_buffer_args(&[spec(1, 10, 0, 1, false, 2), spec(2, 10, 0, 1, false, 2)])
            .unwrap_err();
        assert!(matches!(e, BufferArgError::DuplicateIndex { index: 2 }));
    }

    #[test]
    fn error_converts_to_invalid_argument() {
        let b: BackendError = BufferArgError::Overflow { index: 0 }.into();
        assert!(matches!(b, BackendError::InvalidArgument(_)));
    }
}
