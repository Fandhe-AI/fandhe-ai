//! 融合 Op（`Op::Conv1dReluAddMax`）の疎な逆伝播を、積む段と読み戻す段に分ける経路。
//!
//! 逆伝播の走査（`backward.rs` の `DeferState`）が複数本を積んでから、完了待ち 1 回でまとめて読み戻す。
//! 数値は `BackendOps::conv1d_relu_add_max_backward` と `to_bits` 一致（NaN はクラス一致）。

use std::rc::Rc;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::replay_parts::ConvPoolBackwardDeviceArgs;
use fandhe_ai_tensor_core::replay_ref::dx_hits_from_arg;
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, ShapeError, Tensor,
};

use crate::conv_pool_forward_defer::ForwardAux;
use crate::error::AutodiffError;
use crate::grad::ConvTargets;
use crate::tape::{NodeId, Op, TapeNode, materialize_fallible};

/// 1 ノードぶんの入力側の寄与。
type Contributions = Vec<(NodeId, Tensor<f32>)>;

/// 積み終えて読み戻しを残した逆伝播 1 本。入力側の device buffer も読み戻しの完了まで保持する。
pub(crate) struct FusedBackwardPending {
    pub(crate) targets: ConvTargets,
    pub(crate) x_dev: Rc<DeviceBuffer<f32>>,
    _inputs: [DeviceBuffer<f32>; 3],
    /// `dW ‖ db`（要求した分だけ）。どちらも要らなければ使わない 1 要素。
    grad: DeviceBuffer<f32>,
    dx: Option<DeviceBuffer<f32>>,
    token: DispatchFailureCell,
    need: ConvPoolNeed,
    x_shape: Vec<usize>,
    w_shape: Vec<usize>,
}

/// 融合 Op なら疎な逆伝播を積む。読み戻しはしない。
///
/// - `shared_x`: 同じ入力ノードについて既に送った device buffer（ノードの値は不変なので共有できる）。
/// - `Ok(None)`: 融合 Op でない・勾配が不要・密な再計算が要る・積む前に判る未対応。呼び出し側は通常の `vjp` へ進む。
/// - `Err`: それ以外の失敗。ホストへは落とさない。
pub(crate) fn begin(
    op: &Op,
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
    shared_x: impl FnOnce(NodeId) -> Option<Rc<DeviceBuffer<f32>>>,
) -> Result<Option<FusedBackwardPending>, AutodiffError> {
    let Op::Conv1dReluAddMax {
        input,
        weight,
        bias,
        padding,
        fwd,
        x_packed,
        ..
    } = op
    else {
        return Ok(None);
    };
    // 損失の値が確定済みなので、勾配が届くノードは確定している。未確定なら通常の `vjp` がエラーにする。
    let Some(ForwardAux { arg, dense_bwd }) = fwd.aux() else {
        return Ok(None);
    };
    let need = ConvPoolNeed {
        dx: nodes[input.0].requires_grad,
        dw: nodes[weight.0].requires_grad,
        db: bias.is_some_and(|b| nodes[b.0].requires_grad),
    };
    let Some(mem) = ops.memory_ops() else {
        return Ok(None);
    };
    if !(need.dx || need.dw || need.db)
        || *dense_bwd
        || upstream.host_slice().iter().any(|v| !v.is_finite())
    {
        return Ok(None);
    }
    let be = AutodiffError::Backend;
    let w = materialize_fallible(nodes, ops, *weight)?;
    let (&[n, _, t], &[o, _, k]) = (x_packed.shape(), w.shape()) else {
        return Ok(None);
    };
    let Some(t_out) = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_add(1)?.checked_sub(k))
    else {
        return Ok(None);
    };
    let arg_host = arg.host_slice();
    let hits = need
        .dx
        .then(|| dx_hits_from_arg(&arg_host, n, o, t_out))
        .transpose()
        .map_err(be)?;
    // 待たない版の契約: arg は i32 のビット列を f32 の buffer に載せる。
    let arg_bits = arg_host.iter().map(|&a| f32::from_bits(a as u32)).collect();
    let og = [n, o];
    let arg_bits = Tensor::new(arg_bits, &og).map_err(AutodiffError::Shape)?;

    let x_dev = match shared_x(*input) {
        Some(x) => x,
        None => Rc::new(mem.upload(x_packed).map_err(be)?),
    };
    let w_dev = mem.upload(w).map_err(be)?;
    let arg_dev = mem.upload(&arg_bits).map_err(be)?;
    let g_dev = mem.upload(upstream).map_err(be)?;
    let dw_len = if need.dw { w.numel() } else { 0 };
    let grad_len = dw_len
        .checked_add(if need.db { o } else { 0 })
        .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
    let mut grad = mem.alloc_zeroed(&[grad_len.max(1)]).map_err(be)?;
    let mut dx = need
        .dx
        .then(|| mem.alloc_zeroed(x_packed.shape()))
        .transpose()
        .map_err(be)?;
    let token = DispatchFailureCell::new();
    let args = ConvPoolBackwardDeviceArgs {
        x: DeviceBufferView::new(&x_dev, 0, x_packed.shape()).map_err(be)?,
        w: DeviceBufferView::new(&w_dev, 0, w.shape()).map_err(be)?,
        arg: DeviceBufferView::new(&arg_dev, 0, &og).map_err(be)?,
        g: DeviceBufferView::new(&g_dev, 0, &og).map_err(be)?,
        padding: *padding,
        need,
        dw_offset: need.dw.then_some(0),
        db_offset: need.db.then_some(dw_len),
        dx_hits: hits.as_ref().map(|h| h.view()),
    };
    match ops.conv1d_relu_add_max_backward_tracked(
        args,
        &mut grad,
        dx.as_mut().map(|d| (d, 0)),
        &token,
    ) {
        Ok(()) => {}
        // 契約により `Err` のときは何も積まれていない。
        Err(BackendError::Unsupported(_)) => return Ok(None),
        Err(e) => return Err(be(e)),
    }
    crate::conv_pool_fused::count_sparse_backend();
    Ok(Some(FusedBackwardPending {
        targets: ConvTargets {
            input: *input,
            weight: *weight,
            bias: *bias,
        },
        x_dev,
        _inputs: [w_dev, arg_dev, g_dev],
        grad,
        dx,
        token,
        need,
        x_shape: x_packed.shape().to_vec(),
        w_shape: w.shape().to_vec(),
    }))
}

/// 同じ入力への dX を GPU 上で作成順に足し、先頭の 1 本へ集める（読み戻しとホスト加算を減らす）。
///
/// - 行き先が空（`fresh`）で、全件が同じ入力のときだけ。それ以外と未対応では何も変えない。
/// - `Conv2d` の入力は 4 次元なので、3 次元のこの入力へ直接は寄与せず、足し算の順は変わらない。
/// - 戻り値: 積んだ加算が読む途中の buffer。完了待ちまで呼び出し側が保持する。
fn merge_dx(
    ops: &dyn BackendOps,
    pendings: &mut [FusedBackwardPending],
    fresh: impl Fn(NodeId) -> bool,
) -> Result<Vec<DeviceBuffer<f32>>, AutodiffError> {
    let Some((first, rest)) = pendings.split_first_mut() else {
        return Ok(Vec::new());
    };
    let x = first.targets.input;
    let only_dx = |p: &FusedBackwardPending| p.targets.input == x && p.targets.weight != x;
    if first.dx.is_none() || !fresh(x) || !only_dx(first) || !rest.iter().all(only_dx) {
        return Ok(Vec::new());
    }
    let shape = [first.x_shape[0] * first.x_shape[1], first.x_shape[2]];
    let mut sums: Vec<DeviceBuffer<f32>> = Vec::with_capacity(rest.len());
    for p in rest.iter() {
        let (Some(acc), Some(dx)) = (sums.last().or(first.dx.as_ref()), &p.dx) else {
            return Ok(sums);
        };
        let row = DeviceMatrixLayout::RowMajor;
        let a = DeviceBufferView::new(acc, 0, &shape).map_err(AutodiffError::Backend)?;
        let b = DeviceBufferView::new(dx, 0, &shape).map_err(AutodiffError::Backend)?;
        match ops.residual_merge_add_device_tracked(a, row, b, row, &first.token) {
            Ok(sum) => sums.push(sum),
            Err(BackendError::Unsupported(_)) => return Ok(sums),
            Err(e) => return Err(AutodiffError::Backend(e)),
        }
    }
    if let Some(sum) = sums.pop() {
        sums.extend(first.dx.replace(sum));
        sums.extend(rest.iter_mut().filter_map(|p| p.dx.take()));
    }
    Ok(sums)
}

/// 全件を完了待ち 1 回（`download_many` 1 回）で読み戻し、件ごとの寄与を入力順に返す。
///
/// - 寄与は dX → dW → db の順で、勾配を要するものだけ。合流できた dX は先頭の件にだけ載る。
/// - `fresh`: ノードの勾配がまだ空か。
/// - 失敗はホストへ落とさず `Err`。
pub(crate) fn finish_many(
    ops: &dyn BackendOps,
    mut pendings: Vec<FusedBackwardPending>,
    fresh: impl Fn(NodeId) -> bool,
) -> Result<Vec<Contributions>, AutodiffError> {
    if pendings.is_empty() {
        return Ok(Vec::new());
    }
    let broken = |m: &str| AutodiffError::InvalidArgument(format!("conv_pool deferred: {m}"));
    let mem = ops
        .memory_ops()
        .ok_or_else(|| broken("memory_ops unavailable at finish"))?;
    let _in_flight = merge_dx(ops, &mut pendings, fresh)?;
    let bufs: Vec<_> = pendings
        .iter()
        .flat_map(|p| std::iter::once(&p.grad).chain(&p.dx))
        .collect();
    let mut host = mem
        .download_many(&bufs)
        .map_err(AutodiffError::Backend)?
        .into_iter();
    if let Some(e) = pendings.iter().find_map(|p| p.token.take()) {
        return Err(AutodiffError::Backend(e));
    }
    let mut next = || host.next().ok_or_else(|| broken("missing readback"));
    let mut results = Vec::with_capacity(pendings.len());
    for p in &pendings {
        let grad = next()?;
        let mut out = Vec::with_capacity(3);
        if p.dx.is_some() {
            let dx = next()?.reshape(&p.x_shape).map_err(AutodiffError::Shape)?;
            out.push((p.targets.input, dx));
        }
        let o = p.w_shape[0];
        let grad = grad.host_slice();
        let dw_len = if p.need.dw {
            p.w_shape.iter().product()
        } else {
            0
        };
        let mut take = |id, range: std::ops::Range<usize>, shape: &[usize]| {
            let part = grad.get(range).ok_or_else(|| broken("short readback"))?;
            let part = Tensor::new(part.to_vec(), shape).map_err(AutodiffError::Shape)?;
            out.push((id, part));
            Ok::<_, AutodiffError>(())
        };
        if p.need.dw {
            take(p.targets.weight, 0..dw_len, &p.w_shape)?;
        }
        if let Some(b) = p.targets.bias.filter(|_| p.need.db) {
            take(b, dw_len..dw_len + o, &[o])?;
        }
        results.push(out);
    }
    Ok(results)
}
