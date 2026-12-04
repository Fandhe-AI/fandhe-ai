//! ONNX `auto_pad` 属性（`Conv`・`MaxPool`・`AveragePool` 共通）の解釈と、軸ごとの補完パディング計算。
//!
//! 計算は I/O・テンソルに依存しない純関数に閉じ、各オペが自前の `pads` 表現（`Conv` は軸ごとの
//! `(begin, end)`、`Pool` は `begin`／`end` 配列）へ写して使う。エラー型はオペごとに異なるため、
//! 本モジュールは `Option`／`Result<_, String>` で失敗を返し、呼び出し側がオペ固有の
//! エラー variant へ包む。
//!
//! 仕様（ONNX Conv／MaxPool／AveragePool の `auto_pad`）:
//! - `NOTSET`（または空文字列）: 明示 `pads` を使う。
//! - `VALID`: パディングなし。
//! - `SAME_UPPER`／`SAME_LOWER`: 出力長が `ceil(in / stride)` になるよう補完する。実効カーネル
//!   `eff = dilation * (kernel - 1) + 1` に対し `total = max(0, (out - 1) * stride + eff - in)` を
//!   先頭・末尾へ分け、奇数の余り 1 を `SAME_UPPER` は末尾、`SAME_LOWER` は先頭へ置く。
//! - `NOTSET` 以外と明示 `pads` の併用は仕様上できない（呼び出し側が拒否する）。

/// `auto_pad` の解釈結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AutoPad {
    NotSet,
    Valid,
    SameUpper,
    SameLower,
}

impl AutoPad {
    /// 属性文字列を解釈する。空文字列は Rust API の「未指定」として `NotSet` と同一視する。
    /// 大文字小文字を区別し、ONNX の列挙値以外（`SAME` や小文字の `same_upper` を含む）は
    /// `Err` にして、未知の値を黙って `NotSet` 扱いにしない。
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s {
            "" | "NOTSET" => Ok(Self::NotSet),
            "VALID" => Ok(Self::Valid),
            "SAME_UPPER" => Ok(Self::SameUpper),
            "SAME_LOWER" => Ok(Self::SameLower),
            other => Err(format!(
                "`auto_pad` は \"NOTSET\"・\"VALID\"・\"SAME_UPPER\"・\"SAME_LOWER\" \
                 のいずれか（または省略）でなければならない（実際 \"{other}\"）"
            )),
        }
    }

    /// 明示 `pads` を使わず自動補完する種別（`NotSet` 以外）か。
    pub(crate) fn is_auto(self) -> bool {
        self != Self::NotSet
    }
}

/// 1 軸分の `(begin, end)` パディングを返す。`NotSet` は明示 `pads` 側の責務のため `(0, 0)`。
///
/// `in_len`・`kernel`・`stride`・`dilation` は呼び出し側が属性検証済みの値を渡す。
/// `stride == 0`・`in_len == 0`・`usize` のオーバーフローは `None`
/// （`strides`／`dilations` は非信頼な ONNX 属性のため、計算は `checked_*` のみで行い、
/// `as` キャストは使わない）。
pub(crate) fn auto_pad_axis(
    mode: AutoPad,
    in_len: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
) -> Option<(usize, usize)> {
    match mode {
        AutoPad::NotSet | AutoPad::Valid => Some((0, 0)),
        AutoPad::SameUpper | AutoPad::SameLower => {
            if in_len == 0 || stride == 0 {
                return None;
            }
            let out = in_len.checked_add(stride - 1)? / stride;
            let eff = kernel
                .checked_sub(1)?
                .checked_mul(dilation)?
                .checked_add(1)?;
            let needed = (out - 1).checked_mul(stride)?.checked_add(eff)?;
            let total = needed.saturating_sub(in_len);
            let small = total / 2;
            let large = total - small;
            Some(if mode == AutoPad::SameUpper {
                (small, large)
            } else {
                (large, small)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_onnx_values_and_empty() {
        assert_eq!(AutoPad::parse("").unwrap(), AutoPad::NotSet);
        assert_eq!(AutoPad::parse("NOTSET").unwrap(), AutoPad::NotSet);
        assert_eq!(AutoPad::parse("VALID").unwrap(), AutoPad::Valid);
        assert_eq!(AutoPad::parse("SAME_UPPER").unwrap(), AutoPad::SameUpper);
        assert_eq!(AutoPad::parse("SAME_LOWER").unwrap(), AutoPad::SameLower);
    }

    #[test]
    fn parse_rejects_unknown_values_without_silent_fallback() {
        for bad in ["SAME", "same_upper", "Valid", " VALID", "NOTSET ", "FULL"] {
            let err = AutoPad::parse(bad).unwrap_err();
            assert!(err.contains(&format!("\"{bad}\"")), "{err}");
        }
    }

    #[test]
    fn is_auto_only_for_non_notset() {
        assert!(!AutoPad::NotSet.is_auto());
        assert!(AutoPad::Valid.is_auto());
        assert!(AutoPad::SameUpper.is_auto());
        assert!(AutoPad::SameLower.is_auto());
    }

    #[test]
    fn valid_and_notset_are_zero() {
        for mode in [AutoPad::Valid, AutoPad::NotSet] {
            assert_eq!(auto_pad_axis(mode, 7, 3, 2, 2), Some((0, 0)));
        }
    }

    // (in, kernel, stride, dilation) -> total pad の手計算表（eff = d*(k-1)+1,
    // out = ceil(in/s), total = max(0, (out-1)*s + eff - in)）。
    //   (5,3,1,1): out=5 eff=3 total=2    (4,3,1,1): out=4 eff=3 total=2
    //   (5,3,2,1): out=3 eff=3 total=2    (6,3,2,1): out=3 eff=3 total=1
    //   (5,2,1,1): out=5 eff=2 total=1    (5,3,1,2): out=5 eff=5 total=4
    //   (6,3,1,2): out=6 eff=5 total=4    (7,3,2,2): out=4 eff=5 total=4
    //   (8,3,2,2): out=4 eff=5 total=3    (2,5,1,1): out=2 eff=5 total=4
    //   (28,5,1,1): out=28 eff=5 total=4  (1,1,1,1): total=0
    //   (10,1,3,1): out=4 eff=1 total=(3*3+1)-10=0
    #[test]
    fn same_total_matches_hand_computed_table() {
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (5, 3, 1, 1, 2),
            (4, 3, 1, 1, 2),
            (5, 3, 2, 1, 2),
            (6, 3, 2, 1, 1),
            (5, 2, 1, 1, 1),
            (5, 3, 1, 2, 4),
            (6, 3, 1, 2, 4),
            (7, 3, 2, 2, 4),
            (8, 3, 2, 2, 3),
            (2, 5, 1, 1, 4),
            (28, 5, 1, 1, 4),
            (1, 1, 1, 1, 0),
            (10, 1, 3, 1, 0),
        ];
        for &(n, k, s, d, total) in cases {
            for mode in [AutoPad::SameUpper, AutoPad::SameLower] {
                let (b, e) = auto_pad_axis(mode, n, k, s, d).unwrap();
                assert_eq!(b + e, total, "in={n} k={k} s={s} d={d} {mode:?}");
                // 出力長が ceil(in / stride) になる。
                let eff = d * (k - 1) + 1;
                assert_eq!((n + b + e - eff) / s + 1, n.div_ceil(s));
            }
        }
    }

    #[test]
    fn odd_total_remainder_goes_to_end_for_upper_and_begin_for_lower() {
        // in=6 k=3 s=2 d=1 -> total=1。
        assert_eq!(auto_pad_axis(AutoPad::SameUpper, 6, 3, 2, 1), Some((0, 1)));
        assert_eq!(auto_pad_axis(AutoPad::SameLower, 6, 3, 2, 1), Some((1, 0)));
        // in=8 k=3 s=2 d=2 -> total=3。
        assert_eq!(auto_pad_axis(AutoPad::SameUpper, 8, 3, 2, 2), Some((1, 2)));
        assert_eq!(auto_pad_axis(AutoPad::SameLower, 8, 3, 2, 2), Some((2, 1)));
    }

    #[test]
    fn even_total_is_symmetric_for_both_modes() {
        assert_eq!(auto_pad_axis(AutoPad::SameUpper, 28, 5, 1, 1), Some((2, 2)));
        assert_eq!(auto_pad_axis(AutoPad::SameLower, 28, 5, 1, 1), Some((2, 2)));
        // dilation を含む実効カーネル: eff=5・total=4。
        assert_eq!(auto_pad_axis(AutoPad::SameUpper, 5, 3, 1, 2), Some((2, 2)));
    }

    #[test]
    fn stride_larger_than_kernel_needs_no_padding() {
        assert_eq!(auto_pad_axis(AutoPad::SameUpper, 10, 1, 3, 1), Some((0, 0)));
        assert_eq!(auto_pad_axis(AutoPad::SameLower, 9, 2, 5, 1), Some((0, 0)));
    }

    #[test]
    fn degenerate_and_overflow_inputs_return_none() {
        let up = AutoPad::SameUpper;
        assert_eq!(auto_pad_axis(up, 0, 3, 1, 1), None);
        assert_eq!(auto_pad_axis(up, 5, 3, 0, 1), None);
        assert_eq!(auto_pad_axis(up, 5, 0, 1, 1), None);
        assert_eq!(auto_pad_axis(up, usize::MAX, 3, 2, 1), None);
        assert_eq!(auto_pad_axis(up, 5, usize::MAX, 1, usize::MAX), None);
        assert_eq!(auto_pad_axis(up, 5, 3, 1, usize::MAX), None);
    }
}
