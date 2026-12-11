//! conv1d → relu → マスク加算 → 時間軸 max の内部融合 Op（`Op::Conv1dReluAddMax`）の入口・診断・VJP
//! （設計 `docs/autodiff-conv-pool-fused-op-design.md`。公開 API ではなく facade へは再公開しない）。
//!
//! 入口 [`__conv1d_relu_add_max`] は前提が崩れると eager 合成（`conv1d → relu → add → max`）へ戻す。
//! 融合か eager かが決まるまでノードを積まない。

use std::cell::RefCell;
use std::collections::BTreeMap;

use fandhe_ai_tensor_core::conv_pool_ref::{
    ConvPoolGrads, ConvPoolNeed, ConvPoolPrecheckArgs, precheck, sparse_backward_ref,
};
use fandhe_ai_tensor_core::{BackendError, BackendOps, ScalarDType, Tensor};

use crate::error::AutodiffError;
use crate::tape::{NodeId, Op, TapeNode, materialize_fallible};
use crate::var::Var;

/// 診断カウンタ（スレッドローカル）。値には触れず回数だけを持つ。
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvPoolFusedStats {
    /// 融合ノードを積んだ回数。
    pub fwd_fused: u64,
    /// eager 合成へ戻した回数。鍵は層 A が `ConvPoolEagerReason::as_str()`、層 A′ が
    /// `backend_unsupported`／`backend_shape_mismatch`。
    pub fwd_eager: BTreeMap<&'static str, u64>,
    /// backend の疎な逆伝播を使った回数。
    pub bwd_sparse_backend: u64,
    /// 参照核の疎な逆伝播を使った回数。
    pub bwd_sparse_ref: u64,
}

thread_local! {
    static STATS: RefCell<ConvPoolFusedStats> = RefCell::new(ConvPoolFusedStats::default());
}

fn bump(f: impl FnOnce(&mut ConvPoolFusedStats)) {
    // TLS 破棄中は数えない（診断のため panic させない）。
    let _ = STATS.try_with(|s| {
        if let Ok(mut s) = s.try_borrow_mut() {
            f(&mut s);
        }
    });
}

fn bump_eager(key: &'static str) {
    bump(|s| *s.fwd_eager.entry(key).or_insert(0) += 1);
}

/// 診断カウンタを取り出して 0 に戻す。
#[doc(hidden)]
pub fn __conv_pool_fused_stats_take() -> ConvPoolFusedStats {
    STATS
        .try_with(|s| s.try_borrow_mut().map(|mut s| std::mem::take(&mut *s)).ok())
        .ok()
        .flatten()
        .unwrap_or_default()
}

/// conv1d（stride・dilation・groups = 1）→ relu → `mask` 加算 → `max(dim=2)` を 1 ノードで積む。
/// 前提が崩れる（`precheck` 不成立・backend が `Unsupported`／`ShapeMismatch`）と eager 合成を返す。
/// 戻り値の形は `[N, O]`。
#[doc(hidden)]
pub fn __conv1d_relu_add_max<'t>(
    x: &Var<'t>,
    w: &Var<'t>,
    b: Option<&Var<'t>>,
    mask: &Var<'t>,
    padding: usize,
) -> Result<Var<'t>, AutodiffError> {
    conv1d_relu_add_max_core(x, w, b, mask, padding, 1, 1, 1)
}

/// eager 合成。戻し先は 1 か所に限る。
#[allow(clippy::too_many_arguments)]
fn eager<'t>(
    x: &Var<'t>,
    w: &Var<'t>,
    b: Option<&Var<'t>>,
    mask: &Var<'t>,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<Var<'t>, AutodiffError> {
    x.conv1d(w, b, stride, padding, dilation, groups)?
        .relu()
        .add(mask)?
        .max(Some(2))
}

fn contract_err(msg: String) -> AutodiffError {
    AutodiffError::Backend(BackendError::KernelLaunchFailed(msg))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_relu_add_max_core<'t>(
    x: &Var<'t>,
    w: &Var<'t>,
    b: Option<&Var<'t>>,
    mask: &Var<'t>,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<Var<'t>, AutodiffError> {
    x.check_same_tape(w)?;
    x.check_same_tape(mask)?;
    if let Some(b) = b {
        x.check_same_tape(b)?;
    }
    let tape = x.tape();
    let (xv, wv, bv, mv) = {
        let nodes = tape.nodes.borrow();
        let ops = tape.ops();
        (
            materialize_fallible(&nodes, ops, x.node_id())?.clone(),
            materialize_fallible(&nodes, ops, w.node_id())?.clone(),
            b.map(|b| materialize_fallible(&nodes, ops, b.node_id()).cloned())
                .transpose()?,
            materialize_fallible(&nodes, ops, mask.node_id())?.clone(),
        )
    };
    // 層 A: 入口の前提検査。
    let pre = precheck(&ConvPoolPrecheckArgs {
        x: &xv,
        w: &wv,
        b: bv.as_ref(),
        mask: &mv,
        padding,
        stride,
        dilation,
        groups,
        mask_requires_grad: mask.requires_grad(),
        // eager の `Var::conv1d` は常に f32（低精度経路なし）。
        compute_dtype: ScalarDType::F32,
    });
    if let Err(reason) = pre {
        bump_eager(reason.as_str());
        return eager(x, w, b, mask, padding, stride, dilation, groups);
    }
    // 層 A′: backend の能力。
    let fwd = match tape
        .ops()
        .conv1d_relu_add_max_forward(&xv, &wv, bv.as_ref(), &mv, padding)
    {
        Ok(f) => f,
        Err(BackendError::Unsupported(_)) => {
            bump_eager("backend_unsupported");
            return eager(x, w, b, mask, padding, stride, dilation, groups);
        }
        Err(BackendError::ShapeMismatch(_)) => {
            bump_eager("backend_shape_mismatch");
            return eager(x, w, b, mask, padding, stride, dilation, groups);
        }
        Err(other) => return Err(AutodiffError::Backend(other)),
    };
    let (n, o) = (xv.shape()[0], wv.shape()[0]);
    let t_out = xv.shape()[2]
        .checked_add(padding.saturating_mul(2))
        .and_then(|v| v.checked_sub(wv.shape()[2]))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| contract_err("conv1d_relu_add_max_forward: T_out overflow".into()))?;
    if fwd.pooled.shape() != [n, o] || fwd.arg.shape() != [n, o] {
        return Err(contract_err(format!(
            "conv1d_relu_add_max_forward: shape contract violation (pooled={:?}, arg={:?}, expected={:?})",
            fwd.pooled.shape(),
            fwd.arg.shape(),
            [n, o]
        )));
    }
    if fwd
        .arg
        .host_slice()
        .iter()
        .any(|&a| a < -1 || i64::from(a) >= t_out as i64)
    {
        return Err(contract_err(format!(
            "conv1d_relu_add_max_forward: arg out of range (T_out={t_out})"
        )));
    }
    // 層 B の合図は backend の申告と実測の OR（安全側）。
    let dense_bwd = fwd.dense_bwd || fwd.pooled.host_slice().iter().any(|v| !v.is_finite());
    let id = tape.push_eager(
        Op::Conv1dReluAddMax {
            input: x.node_id(),
            weight: w.node_id(),
            bias: b.map(Var::node_id),
            mask: mask.node_id(),
            padding,
            arg: fwd.arg,
            dense_bwd,
        },
        fwd.pooled,
    );
    bump(|s| s.fwd_fused += 1);
    Ok(Var::from_raw(tape, id))
}

/// `Op::Conv1dReluAddMax` の VJP。寄与は dX → dW → db の順で、勾配を要するものだけ返す（mask は無し）。
///
/// 密な逆伝播（層 B。#5083）が未実装のため、`dense_bwd` または上流に非有限があれば型付きエラーにする
/// （疎な経路で計算すると eager 合成との `to_bits` 一致が崩れる）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn sparse_vjp(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
    input: NodeId,
    weight: NodeId,
    bias: Option<NodeId>,
    padding: usize,
    arg: &Tensor<i32>,
    dense_bwd: bool,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    if dense_bwd || upstream.host_slice().iter().any(|v| !v.is_finite()) {
        return Err(AutodiffError::Backward(
            "Op::Conv1dReluAddMax: 非有限の値を含む逆伝播（密な再計算）は未実装（#5083）".into(),
        ));
    }
    let need = ConvPoolNeed {
        dx: nodes[input.0].requires_grad,
        dw: nodes[weight.0].requires_grad,
        db: bias.is_some_and(|b| nodes[b.0].requires_grad),
    };
    if !(need.dx || need.dw || need.db) {
        return Ok(Vec::new());
    }
    let xv = materialize_fallible(nodes, ops, input)?;
    let wv = materialize_fallible(nodes, ops, weight)?;
    let grads: ConvPoolGrads =
        match ops.conv1d_relu_add_max_backward(xv, wv, arg, upstream, padding, need) {
            Ok(g) => {
                bump(|s| s.bwd_sparse_backend += 1);
                g
            }
            Err(BackendError::Unsupported(_)) => {
                let g = sparse_backward_ref(xv, wv, arg, upstream, padding, need)
                    .map_err(AutodiffError::Backend)?;
                bump(|s| s.bwd_sparse_ref += 1);
                g
            }
            Err(other) => return Err(AutodiffError::Backend(other)),
        };
    let mut out = Vec::new();
    let mut push = |want: bool,
                    id: Option<NodeId>,
                    g: Option<Tensor<f32>>,
                    shape: &[usize],
                    name: &str|
     -> Result<(), AutodiffError> {
        if !want {
            return Ok(());
        }
        let (Some(id), Some(g)) = (id, g) else {
            return Err(contract_err(format!(
                "conv1d_relu_add_max_backward: {name} が要求されたが返されなかった"
            )));
        };
        if g.shape() != shape {
            return Err(contract_err(format!(
                "conv1d_relu_add_max_backward: {name} の shape 契約違反 ({:?} != {shape:?})",
                g.shape()
            )));
        }
        out.push((id, g));
        Ok(())
    };
    push(need.dx, Some(input), grads.dx, xv.shape(), "dx")?;
    push(need.dw, Some(weight), grads.dw, wv.shape(), "dw")?;
    push(need.db, bias, grads.db, &[wv.shape()[0]], "db")?;
    Ok(out)
}
