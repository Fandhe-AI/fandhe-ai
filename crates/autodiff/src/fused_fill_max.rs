//! `amax` の融合経路（`BackendOps::run_relu_masked_fill_max`）。
//!
//! 入力が遅延した `Op::MaskedFill` で、その入力が値の空いた `Op::Relu` のとき、
//! `relu → masked_fill → 軸 max` を 1 回の往復で実行する。MaskedFill ノードの値も同時に確定し、
//! `Op::Amax` の VJP が読む値を従来と同じ状態に保つ（Relu ノードは空のまま。Relu の VJP は入力だけを読む）。
//! 設計: `docs/autodiff-fill-relu-masked-fill-amax-fusion-decision.md`。

use fandhe_ai_tensor_core::{BackendError, BackendOps, Tensor, reduce_out_shape};

use crate::error::AutodiffError;
use crate::tape::{
    NodeId, Op, TapeNode, ensure_not_poisoned, is_deferred_node, materialize_fallible,
};

/// 融合対象の部品（Relu ノード・Relu の入力 `x`・mask・fill 値）を取り出す。
/// 遅延した時点の判定は信用せず、`amax` の時点の状態で確かめ直す。
/// poison（再計算失敗）の検査は含まない。呼び出し側（`ensure_not_poisoned`）が行う。
fn fusable_parts<'a>(
    nodes: &'a [TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
    dim: Option<usize>,
) -> Option<(NodeId, NodeId, &'a Tensor<f32>, f32)> {
    let node = &nodes[id.0];
    if dim.is_none() || !is_deferred_node(node) || !ops.fuses_relu_masked_fill_max() {
        return None;
    }
    let Op::MaskedFill { input, mask, value } = &node.op else {
        return None;
    };
    let relu = &nodes[input.0];
    let Op::Relu(x) = &relu.op else {
        return None;
    };
    if relu.value.get().is_some() || relu.recompute || node.shape.iter().product::<usize>() == 0 {
        return None;
    }
    Some((*input, *x, mask, *value))
}

/// `id` の値と、取得できれば `dim` 方向の max を返す。
/// - 融合対象外、または backend が `Unsupported`／`ShapeMismatch` なら max は `None`（従来経路）
/// - backend が契約外の shape を返したら型付きエラー（黙ってフォールバックしない）
pub(crate) fn materialize_input_and_try_fused_fill_max(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
    dim: Option<usize>,
) -> Result<(Tensor<f32>, Option<Tensor<f32>>), AutodiffError> {
    let plain = || -> Result<(Tensor<f32>, Option<Tensor<f32>>), AutodiffError> {
        Ok((materialize_fallible(nodes, ops, id)?.clone(), None))
    };
    let Some((relu_id, x_id, mask, fill)) = fusable_parts(nodes, ops, id, dim) else {
        return plain();
    };
    ensure_not_poisoned(nodes, relu_id)?;
    let x = materialize_fallible(nodes, ops, x_id)?;
    if !x.is_contiguous() {
        return plain();
    }
    let node = &nodes[id.0];
    match ops.run_relu_masked_fill_max(x, mask, fill, dim) {
        Ok((y, m)) => {
            let expected =
                reduce_out_shape(&node.shape, dim).map_err(BackendError::ShapeMismatch)?;
            if y.shape() != node.shape.as_slice() || m.shape() != expected.as_slice() {
                return Err(AutodiffError::Backend(BackendError::KernelLaunchFailed(
                    format!(
                        "run_relu_masked_fill_max: shape contract violation (y={:?}, max={:?}, expected y={:?}, max={:?})",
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
                AutodiffError::Backward("fused_fill_max: OnceCell 不変条件違反".into())
            })?;
            Ok((v, Some(m)))
        }
        Err(BackendError::Unsupported(_)) | Err(BackendError::ShapeMismatch(_)) => plain(),
        Err(other) => Err(AutodiffError::Backend(other)),
    }
}

/// `id` が値の空いた `Op::Relu(x)` で、`x` が値の空いた view ノードなら `x` を先に実体化する。
/// 遅延判定（[`can_defer_masked_fill`]）は `x` の値を要求するため、その直前に呼ぶ。
/// view の実体化は入力の別解釈で安価。non-contiguous になる view は判定側で従来どおり外れる。
/// 対象外なら何もしない。失敗は型付きエラーで返す（従来の eager 経路と同じ失敗）。
pub(crate) fn materialize_view_input_for_fill(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
) -> Result<(), AutodiffError> {
    if !ops.fuses_relu_masked_fill_max() {
        return Ok(());
    }
    let relu = &nodes[id.0];
    let Op::Relu(x) = &relu.op else {
        return Ok(());
    };
    let xn = &nodes[x.0];
    if relu.value.get().is_none()
        && !relu.recompute
        && !relu.recompute_failed.get()
        && relu.shape.iter().product::<usize>() > 0
        && xn.op.is_view()
        && xn.value.get().is_none()
        && !xn.recompute
    {
        materialize_fallible(nodes, ops, *x)?;
    }
    Ok(())
}

/// `id` を入力とする `masked_fill` を遅延してよいか（遅延の条件は決定記録 §3 案 (a)）。
/// 入力が値の空いた `Op::Relu(x)` で、`x` は実体化済み（view は呼び出し側が先に実体化する）・非 poison・contiguous、
/// 入力全体に poison が無く、numel > 0 で、backend が融合に対応していること。
///
/// 制約: 遅延後に `x` が checkpoint 区間の終了で解放され、区間の外で `amax` を呼ぶと、融合のために
/// `x` を再計算して値が残る（checkpoint の省メモリの利得は消える。値は正しい）。
pub(crate) fn can_defer_masked_fill(nodes: &[TapeNode], ops: &dyn BackendOps, id: NodeId) -> bool {
    if !ops.fuses_relu_masked_fill_max() {
        return false;
    }
    let relu = &nodes[id.0];
    let Op::Relu(x) = &relu.op else {
        return false;
    };
    let xn = &nodes[x.0];
    relu.value.get().is_none()
        && !relu.recompute
        && !relu.recompute_failed.get()
        && !xn.recompute_failed.get()
        && xn.value.get().is_some_and(|t| t.is_contiguous())
        && relu.shape.iter().product::<usize>() > 0
}
