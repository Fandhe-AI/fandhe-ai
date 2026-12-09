//! `run_relu_masked_fill_max` の `relu → masked_fill → 軸 max` 専用経路の照合（イシュー #5009）。
//!
//! GPU 非依存の純関数。デバイスに触れる前に形・rank・u32 上限・contiguous 性を検査し、
//! 外れたら `Unsupported` を返して呼び出し元を従来の per-op 経路へ戻す。

// 実際の呼び出し元（`relu_masked_fill_max.rs`・`ops.rs`）は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use crate::reduce_model::{ReduceAxisPlan, plan_reduce_axis};

/// 照合済みの実行計画。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReluMaskedFillMaxProgram {
    /// `x`（＝`mask`＝`y`）の要素数。
    pub numel: usize,
    /// `y` の軸 max の起動計画。
    pub axis: ReduceAxisPlan,
    /// 縮約する軸の添字。
    pub axis_index: usize,
}

/// 照合で融合を断る理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MatchReject {
    /// 形・軸・上限が対象外。
    Unsupported(&'static str),
    /// `mask` の shape が `x` と異なる。
    ShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },
}

/// `x`・`mask` の形と `dim` を照合する。
/// - 前提: `mask` は呼び出し側でホスト展開（contiguous 化）して渡す。shape のみここで見る
pub(crate) fn match_relu_masked_fill_max(
    x_shape: &[usize],
    x_contiguous: bool,
    mask_shape: &[usize],
    dim: Option<usize>,
) -> Result<ReluMaskedFillMaxProgram, MatchReject> {
    if mask_shape != x_shape {
        return Err(MatchReject::ShapeMismatch {
            lhs: mask_shape.to_vec(),
            rhs: x_shape.to_vec(),
        });
    }
    if !x_contiguous {
        return Err(MatchReject::Unsupported("x が非連続"));
    }
    if x_shape.is_empty() || x_shape.contains(&0) {
        return Err(MatchReject::Unsupported("0 要素または rank 0"));
    }
    let numel = x_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(MatchReject::Unsupported("要素数がオーバーフロー"))?;
    if numel > u32::MAX as usize {
        return Err(MatchReject::Unsupported("要素数が u32 上限超過"));
    }
    let axis_index = dim.ok_or(MatchReject::Unsupported("dim: None"))?;
    if axis_index >= x_shape.len() {
        return Err(MatchReject::Unsupported("dim が範囲外"));
    }
    let axis = plan_reduce_axis(x_shape, axis_index)
        .map_err(|_| MatchReject::Unsupported("軸 max の起動計画が作れない"))?;
    if axis.axis_len == 0 || axis.lanes == 0 {
        return Err(MatchReject::Unsupported("軸長または lane が 0"));
    }
    Ok(ReluMaskedFillMaxProgram {
        numel,
        axis,
        axis_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: [usize; 3] = [64, 128, 256];

    #[test]
    fn accepts_c3_shape_and_axes() {
        let p = match_relu_masked_fill_max(&X, true, &X, Some(2)).expect("accept");
        assert_eq!(p.numel, 64 * 128 * 256);
        assert_eq!(p.axis.axis_len, 256);
        assert_eq!(p.axis.lanes, 64 * 128);
        let p = match_relu_masked_fill_max(&X, true, &X, Some(0)).expect("accept");
        assert_eq!((p.axis.axis_len, p.axis.lanes), (64, 128 * 256));
        let p = match_relu_masked_fill_max(&X, true, &X, Some(1)).expect("accept");
        assert_eq!((p.axis.axis_len, p.axis.lanes), (128, 64 * 256));
        let p = match_relu_masked_fill_max(&[7], true, &[7], Some(0)).expect("rank 1");
        assert_eq!((p.axis.axis_len, p.axis.lanes), (7, 1));
    }

    #[test]
    fn rejects_dim_none_and_out_of_range() {
        assert!(matches!(
            match_relu_masked_fill_max(&X, true, &X, None),
            Err(MatchReject::Unsupported(_))
        ));
        assert!(matches!(
            match_relu_masked_fill_max(&X, true, &X, Some(3)),
            Err(MatchReject::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_non_contiguous_x() {
        assert!(matches!(
            match_relu_masked_fill_max(&X, false, &X, Some(2)),
            Err(MatchReject::Unsupported(_))
        ));
    }

    #[test]
    fn mask_shape_mismatch_is_shape_mismatch() {
        let m = [64usize, 1, 256];
        assert_eq!(
            match_relu_masked_fill_max(&X, true, &m, Some(2)),
            Err(MatchReject::ShapeMismatch {
                lhs: m.to_vec(),
                rhs: X.to_vec()
            })
        );
    }

    #[test]
    fn rejects_zero_extent_and_rank0() {
        let z = [4usize, 0, 16];
        assert!(matches!(
            match_relu_masked_fill_max(&z, true, &z, Some(2)),
            Err(MatchReject::Unsupported(_))
        ));
        assert!(matches!(
            match_relu_masked_fill_max(&[], true, &[], Some(0)),
            Err(MatchReject::Unsupported(_))
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_numel_over_u32() {
        let big = [1usize << 16, 1 << 16, 2];
        assert!(matches!(
            match_relu_masked_fill_max(&big, true, &big, Some(2)),
            Err(MatchReject::Unsupported(_))
        ));
    }
}
