//! `run_fused_then_max` の `relu → broadcast 加算 → 軸 max` 専用経路の照合（イシュー #4896）。
//!
//! GPU 非依存の純関数。デバイスに触れる前に形・rank・u32 上限・contiguous 性を検査し、1 つでも
//! 外れたら `None` を返して呼び出し元を従来の per-op 経路へ戻す。

// 実際の呼び出し元（`relu_add_max.rs`）は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::{FusedOpKind, FusionPlan};

use crate::broadcast_elementwise_model::plan_broadcast_binary;
use crate::reduce_model::{ReduceAxisPlan, plan_reduce_axis};

/// 照合済みの実行計画。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReluAddMaxProgram {
    /// relu を掛ける leaf（出力 shape と同形）。
    pub x_leaf: usize,
    /// broadcast される加算相手の leaf。
    pub mask_leaf: usize,
    /// `Add` の左オペランドが mask か（per-op 経路とオペランド順を揃える）。
    pub mask_is_lhs: bool,
    /// 加算結果 `[..]` の軸 max の起動計画。
    pub axis: ReduceAxisPlan,
}

/// `plan`（ops は `Input`×2・`Relu`・`Add` の 4 個）と leaf 情報を照合する。
/// - 前提: `leaf_shapes`・`leaf_contiguous` は `plan` の leaf 添字順
/// - 戻り値: 受理できる形のときだけ `Some`
pub(crate) fn match_relu_add_max(
    plan: &FusionPlan,
    leaf_shapes: &[&[usize]],
    leaf_contiguous: &[bool],
    dim: Option<usize>,
) -> Option<ReluAddMaxProgram> {
    if plan.row_fusion().is_some()
        || plan.dtype() != fandhe_ai_tensor_core::DType::F32
        || plan.leaf_count() != 2
        || leaf_shapes.len() != 2
        || leaf_contiguous.len() != 2
        || !leaf_contiguous.iter().all(|&c| c)
    {
        return None;
    }
    let ops: Vec<FusedOpKind> = plan.ops().collect();
    if ops.len() != 4 {
        return None;
    }
    let (inputs, relu_in, add_lhs, add_rhs) = match (ops[0], ops[1], ops[2], ops[3]) {
        (
            FusedOpKind::Input { leaf_index: l0 },
            FusedOpKind::Input { leaf_index: l1 },
            FusedOpKind::Relu { input },
            FusedOpKind::Add { lhs, rhs },
        ) => ([l0, l1], input, lhs, rhs),
        _ => return None,
    };
    if inputs != [0, 1] || relu_in > 1 {
        return None;
    }
    let x_leaf = relu_in;
    let mask_leaf = 1 - x_leaf;
    // Add のオペランドは「Relu ノード（添字 2）」と「もう一方の Input」。
    let mask_is_lhs = if add_lhs == mask_leaf && add_rhs == 2 {
        true
    } else if add_lhs == 2 && add_rhs == mask_leaf {
        false
    } else {
        return None;
    };

    let out_shape = plan.output_shape();
    let (x_shape, mask_shape) = (leaf_shapes[x_leaf], leaf_shapes[mask_leaf]);
    if x_shape != out_shape || mask_shape == out_shape || out_shape.contains(&0) {
        return None;
    }
    let (a_shape, b_shape) = if mask_is_lhs {
        (mask_shape, x_shape)
    } else {
        (x_shape, mask_shape)
    };
    let bcast = plan_broadcast_binary(a_shape, b_shape)?;
    let bcast_shape: Vec<usize> = bcast.out_shape()[..bcast.rank()]
        .iter()
        .map(|&d| d as usize)
        .collect();
    if bcast_shape != out_shape || bcast.numel() > u32::MAX as usize {
        return None;
    }
    let axis_index = dim?;
    if axis_index >= out_shape.len() {
        return None;
    }
    let axis = plan_reduce_axis(out_shape, axis_index).ok()?;
    if axis.axis_len == 0 || axis.lanes == 0 {
        return None;
    }
    Some(ReluAddMaxProgram {
        x_leaf,
        mask_leaf,
        mask_is_lhs,
        axis,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::DType;

    fn plan(ops: Vec<FusedOpKind>, shape: Vec<usize>, leaves: usize) -> FusionPlan {
        FusionPlan::from_ops(ops, shape, DType::F32, leaves).expect("plan")
    }

    fn canonical(x: usize, mask_lhs: bool, shape: &[usize]) -> FusionPlan {
        let (lhs, rhs) = if mask_lhs { (1 - x, 2) } else { (2, 1 - x) };
        plan(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Input { leaf_index: 1 },
                FusedOpKind::Relu { input: x },
                FusedOpKind::Add { lhs, rhs },
            ],
            shape.to_vec(),
            2,
        )
    }

    const X: [usize; 3] = [4, 8, 16];
    const M: [usize; 3] = [4, 1, 16];

    fn run(p: &FusionPlan, x_first: bool, dim: Option<usize>) -> Option<ReluAddMaxProgram> {
        let shapes: [&[usize]; 2] = if x_first { [&X, &M] } else { [&M, &X] };
        match_relu_add_max(p, &shapes, &[true, true], dim)
    }

    #[test]
    fn accepts_both_leaf_and_operand_orders() {
        for x_first in [true, false] {
            for mask_lhs in [true, false] {
                let x = if x_first { 0 } else { 1 };
                let p = canonical(x, mask_lhs, &X);
                let prog = run(&p, x_first, Some(2)).expect("accept");
                assert_eq!(prog.x_leaf, x);
                assert_eq!(prog.mask_is_lhs, mask_lhs);
                assert_eq!(prog.axis.axis_len, 16);
                assert_eq!(prog.axis.lanes, 32);
            }
        }
    }

    #[test]
    fn rejects_dim_none_and_out_of_range() {
        let p = canonical(0, false, &X);
        assert!(run(&p, true, None).is_none());
        assert!(run(&p, true, Some(3)).is_none());
    }

    #[test]
    fn rejects_non_contiguous_leaf() {
        let p = canonical(0, false, &X);
        let shapes: [&[usize]; 2] = [&X, &M];
        assert!(match_relu_add_max(&p, &shapes, &[true, false], Some(2)).is_none());
    }

    #[test]
    fn rejects_same_shape_and_unbroadcastable_mask() {
        let p = canonical(0, false, &X);
        let same: [&[usize]; 2] = [&X, &X];
        assert!(match_relu_add_max(&p, &same, &[true, true], Some(2)).is_none());
        let bad_mask = [3usize, 1, 16];
        let bad: [&[usize]; 2] = [&X, &bad_mask];
        assert!(match_relu_add_max(&p, &bad, &[true, true], Some(2)).is_none());
    }

    #[test]
    fn rejects_zero_extent() {
        let zx = [4usize, 0, 16];
        let p = canonical(0, false, &zx);
        let shapes: [&[usize]; 2] = [&zx, &M];
        assert!(match_relu_add_max(&p, &shapes, &[true, true], Some(2)).is_none());
    }

    #[test]
    fn rejects_other_structures() {
        // relu が mask 側にかかる形（x は出力 shape と同形でない）。
        let p = canonical(1, false, &X);
        assert!(run(&p, true, Some(2)).is_none());
        // Mul 混入。
        let p = plan(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Input { leaf_index: 1 },
                FusedOpKind::Relu { input: 0 },
                FusedOpKind::Mul { lhs: 2, rhs: 1 },
            ],
            X.to_vec(),
            2,
        );
        assert!(run(&p, true, Some(2)).is_none());
        // op の追加。
        let p = plan(
            vec![
                FusedOpKind::Input { leaf_index: 0 },
                FusedOpKind::Input { leaf_index: 1 },
                FusedOpKind::Relu { input: 0 },
                FusedOpKind::Add { lhs: 2, rhs: 1 },
                FusedOpKind::Relu { input: 3 },
            ],
            X.to_vec(),
            2,
        );
        assert!(run(&p, true, Some(2)).is_none());
    }
}
