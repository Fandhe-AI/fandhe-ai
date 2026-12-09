//! `Var::max` の融合経路（`BackendOps::run_fused_then_max`。イシュー #4896）。
//!
//! 未実体化の elementwise 連鎖を入力に持つ `max` を、バックエンドが対応していれば 1 回の往復で
//! 実行する。入力ノードの値も同時に実体化し、`Op::Max` の VJP が読む値を従来と同じ状態に保つ。

use fandhe_ai_tensor_core::{BackendError, BackendOps, Tensor, reduce_out_shape};

use crate::error::AutodiffError;
use crate::tape::{
    NodeId, TapeNode, build_lazy_plan, finish_materialize_with_plan, materialize_fallible,
};

/// `id` の値と、取得できれば `dim` 方向の max を返す。
/// - 融合対象外（実体化済み・view・checkpoint 解放済み）、または backend が `Unsupported`／`ShapeMismatch`
///   なら max は `None`（従来経路）
/// - backend が契約外の shape を返したら型付きエラー（黙ってフォールバックしない）
pub(crate) fn materialize_input_and_try_fused_max(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
    dim: Option<usize>,
) -> Result<(Tensor<f32>, Option<Tensor<f32>>), AutodiffError> {
    let node = &nodes[id.0];
    if node.value.get().is_some()
        || node.op.is_view()
        || node.recompute
        || node.op.is_deferred_eager()
    {
        let v = materialize_fallible(nodes, ops, id)?.clone();
        return Ok((v, None));
    }
    let (plan, leaves, _root) = build_lazy_plan(nodes, ops, id)?;
    let leaf_refs: Vec<&Tensor<f32>> = leaves.iter().collect();
    match ops.run_fused_then_max(&plan, &leaf_refs, dim) {
        Ok((y, m)) => {
            let expected =
                reduce_out_shape(&node.shape, dim).map_err(BackendError::ShapeMismatch)?;
            if y.shape() != node.shape.as_slice() || m.shape() != expected.as_slice() {
                return Err(AutodiffError::Backend(BackendError::KernelLaunchFailed(
                    format!(
                        "run_fused_then_max: shape contract violation (y={:?}, max={:?}, expected y={:?}, max={:?})",
                        y.shape(),
                        m.shape(),
                        node.shape,
                        expected
                    ),
                )));
            }
            // fan-out による二重到達時は既存値を正とする。
            let _ = node.value.set(y);
            let v = node.value.get().cloned().ok_or_else(|| {
                AutodiffError::Backward("fused_max: OnceCell 不変条件違反".into())
            })?;
            Ok((v, Some(m)))
        }
        Err(BackendError::Unsupported(_)) | Err(BackendError::ShapeMismatch(_)) => {
            let v = finish_materialize_with_plan(nodes, ops, id, &plan, &leaves)?.clone();
            Ok((v, None))
        }
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}
