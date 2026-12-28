//! 融合 Op（`Op::Conv1dReluAddMax`）の順伝播を、積む段と読み戻す段に分ける経路。
//!
//! 積んだノードは値を空のまま持ち、どれか 1 本の値が要る時点で、同じテープの保留分を完了待ち 1 回で
//! まとめて読み戻す。数値は `BackendOps::conv1d_relu_add_max_forward` と `to_bits` 一致（NaN はクラス一致）。
//!
//! - 置き場所: `DeviceBuffer` は `Send` でなく、`Tape: Send` は公開の契約なので、保留分はテープでなく
//!   スレッドごとの表に置く。ノードは札（`Arc`）だけを持ち、札が消えた保留分は次に表へ触れたとき捨てる。
//!   `Var` は `Send` でないので、保留ノードを読むのは積んだスレッドに限られる。
//! - 失敗: 組の 1 本でも失敗したら全本を汚染扱い（`recompute_failed`）にして `Err`。ホストへは落とさない。
//!   値を一度も読まずに捨てたノードの失敗は、結果を誰も使わないので報告しない。

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, Weak};

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward;
use fandhe_ai_tensor_core::replay_parts::ConvPoolForwardDeviceArgs;
use fandhe_ai_tensor_core::{BackendError, BackendOps, DispatchFailureCell, Tensor};

use crate::conv_pool_fused::{accept_forward, contract_err};
use crate::error::AutodiffError;
use crate::tape::{NodeId, Op, TapeNode, poisoned_err};

/// 順伝播が値と一緒に確定し、逆伝播が読むもの。
#[derive(Debug, Clone)]
pub(crate) struct ForwardAux {
    /// `[N, O]` の first-match 時間位置。relu のゲートが閉じた lane は `-1`。
    pub(crate) arg: Tensor<i32>,
    /// pooled に非有限がある、または backend が申告した（密な逆伝播へ送る合図）。
    pub(crate) dense_bwd: bool,
}

/// 融合ノードの順伝播の状態。`aux` は値と同時に確定する。`ticket` は保留分の札（待つ版では `None`）。
#[derive(Debug, Clone, Default)]
pub(crate) struct ForwardState {
    aux: OnceCell<ForwardAux>,
    ticket: Option<Arc<()>>,
}

impl ForwardState {
    pub(crate) fn ready(aux: ForwardAux) -> Self {
        Self {
            aux: OnceCell::from(aux),
            ticket: None,
        }
    }

    /// 確定前なら `None`。
    pub(crate) fn aux(&self) -> Option<&ForwardAux> {
        self.aux.get()
    }
}

/// 積み終えて読み戻しを残した順伝播 1 本。入力側の device buffer も完了まで保持する。
struct Pending {
    ticket: Weak<()>,
    x_dev: Rc<DeviceBuffer<f32>>,
    _inputs: Vec<DeviceBuffer<f32>>,
    pooled: DeviceBuffer<f32>,
    /// i32 のビット列を f32 の格納に入れた形。
    arg: DeviceBuffer<f32>,
    token: DispatchFailureCell,
}

thread_local! {
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
}

/// 札の消えた分を捨ててから表に触れる。TLS の破棄中は `None`。
fn with_table<R>(f: impl FnOnce(&mut Vec<Pending>) -> R) -> Option<R> {
    PENDING
        .try_with(|p| {
            let mut p = p.try_borrow_mut().ok()?;
            p.retain(|e| e.ticket.strong_count() > 0);
            Some(f(&mut p))
        })
        .ok()
        .flatten()
}

fn position(table: &[Pending], ticket: &Arc<()>) -> Option<usize> {
    table
        .iter()
        .position(|e| std::ptr::eq(e.ticket.as_ptr(), Arc::as_ptr(ticket)))
}

/// 順伝播の入力（連続化済みの値）。
pub(crate) struct ForwardInputs<'a> {
    pub(crate) x: &'a Tensor<f32>,
    pub(crate) w: &'a Tensor<f32>,
    pub(crate) b: Option<&'a Tensor<f32>>,
    pub(crate) mask: &'a Tensor<f32>,
    pub(crate) padding: usize,
}

/// 順伝播を待たずに積む。
///
/// - `Ok(None)`: 常駐 forward を使わない backend・積む前に判る未対応。呼び出し側は待つ版へ進む。
/// - `Err`: それ以外の失敗。GPU の実行失敗はここでは判らず、[`settle`] が返す。
pub(crate) fn begin(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    input: NodeId,
    args: &ForwardInputs<'_>,
) -> Result<Option<ForwardState>, BackendError> {
    let Some(mem) = ops.memory_ops().filter(|_| {
        crate::conv_backward_resident::defer_enabled() && ops.conv2d_forward_prefers_resident()
    }) else {
        return Ok(None);
    };
    let x_dev = match shared_x(nodes, input) {
        Some(x) => x,
        None => Rc::new(mem.upload(args.x)?),
    };
    let mut inputs = vec![mem.upload(args.w)?, mem.upload(args.mask)?];
    if let Some(b) = args.b {
        inputs.push(mem.upload(b)?);
    }
    let out = [args.x.shape()[0], args.w.shape()[0]];
    let mut pooled = mem.alloc_zeroed(&out)?;
    let mut arg = mem.alloc_zeroed(&out)?;
    let token = DispatchFailureCell::new();
    let device_args = ConvPoolForwardDeviceArgs {
        x: DeviceBufferView::new(&x_dev, 0, args.x.shape())?,
        w: DeviceBufferView::new(&inputs[0], 0, args.w.shape())?,
        b: args
            .b
            .map(|b| DeviceBufferView::new(&inputs[2], 0, b.shape()))
            .transpose()?,
        mask: DeviceBufferView::new(&inputs[1], 0, args.mask.shape())?,
        padding: args.padding,
    };
    match ops.conv1d_relu_add_max_forward_tracked(device_args, &mut pooled, &mut arg, &token) {
        Ok(()) => {}
        // 契約により `Err` のときは何も積まれていない。
        Err(BackendError::Unsupported(_) | BackendError::ShapeMismatch(_)) => return Ok(None),
        Err(e) => return Err(e),
    }
    // 次の分岐のホスト処理と GPU の計算を重ねる。
    ops.submit_device_work()?;
    let ticket = Arc::new(());
    let entry = Pending {
        ticket: Arc::downgrade(&ticket),
        x_dev,
        _inputs: inputs,
        pooled,
        arg,
        token,
    };
    // 表に置けなければ（TLS の破棄中）待つ版へ進む。
    Ok(with_table(|t| t.push(entry)).map(|()| ForwardState {
        aux: OnceCell::new(),
        ticket: Some(ticket),
    }))
}

/// 同じ入力ノードの保留分が送った device buffer（ノードの値は不変なので共有できる）。
fn shared_x(nodes: &[TapeNode], input: NodeId) -> Option<Rc<DeviceBuffer<f32>>> {
    with_table(|t| {
        if t.is_empty() {
            return None;
        }
        nodes.iter().rev().find_map(|n| match &n.op {
            Op::Conv1dReluAddMax { input: i, fwd, .. } if *i == input => {
                position(t, fwd.ticket.as_ref()?).map(|k| Rc::clone(&t[k].x_dev))
            }
            _ => None,
        })
    })
    .flatten()
}

/// 値の空いた融合ノード `id` の値と [`ForwardAux`] を確定する。ほかのノードと確定済みでは何もしない。
///
/// 同じテープの保留分は完了待ち 1 回（`download_many` 1 回）でまとめて確定する。
pub(crate) fn settle(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
) -> Result<(), AutodiffError> {
    let node = &nodes[id.0];
    if !matches!(node.op, Op::Conv1dReluAddMax { .. }) || node.value.get().is_some() {
        return Ok(());
    }
    poisoned_err(node)?;
    let group: Vec<(usize, Pending)> = with_table(|t| {
        let mut group = Vec::new();
        for (i, n) in nodes.iter().enumerate() {
            if let Op::Conv1dReluAddMax { fwd, .. } = &n.op
                && let Some(k) = fwd.ticket.as_ref().and_then(|k| position(t, k))
            {
                group.push((i, t.remove(k)));
            }
        }
        group
    })
    .unwrap_or_default();
    if !group.iter().any(|(i, _)| *i == id.0) {
        return Err(contract_err(
            "conv_pool deferred: 積んだ結果が見つからない".into(),
        ));
    }
    finish(nodes, ops, &group).inspect_err(|_| {
        for (i, _) in &group {
            nodes[*i].recompute_failed.set(true);
        }
    })
}

/// [`settle`] の失敗を返せない読み出し（`Var::to_tensor` など）用。失敗したら値を NaN で埋めて汚染扱いにする。
/// 正しい結果に見えるゼロは返さず、以後の演算と逆伝播は `Err` になる。
pub(crate) fn settle_or_nan(nodes: &[TapeNode], ops: &dyn BackendOps, id: NodeId) {
    if settle(nodes, ops, id).is_err() {
        let node = &nodes[id.0];
        node.recompute_failed.set(true);
        if let Ok(nan) = Tensor::from_shape_fill(&node.shape, |_| f32::NAN) {
            let _ = node.value.set(nan);
        }
    }
}

fn finish(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    group: &[(usize, Pending)],
) -> Result<(), AutodiffError> {
    let mem = ops
        .memory_ops()
        .ok_or_else(|| contract_err("conv_pool deferred: memory_ops unavailable".into()))?;
    let bufs: Vec<_> = group
        .iter()
        .flat_map(|(_, p)| [&p.pooled, &p.arg])
        .collect();
    let host = mem.download_many(&bufs).map_err(AutodiffError::Backend)?;
    if let Some(e) = group.iter().find_map(|(_, p)| p.token.take()) {
        return Err(AutodiffError::Backend(e));
    }
    if host.len() != bufs.len() {
        return Err(contract_err("conv_pool deferred: missing readback".into()));
    }
    // 組の 1 本でも契約に反したら全本を失敗にするため、全本の検査が済んでから書く。
    let accepted = group
        .iter()
        .zip(host.as_chunks::<2>().0)
        .map(|((i, _), [pooled, arg])| accept(nodes, NodeId(*i), pooled, arg))
        .collect::<Result<Vec<_>, _>>()?;
    for ((i, _), (pooled, aux)) in group.iter().zip(accepted) {
        let node = &nodes[*i];
        if let Op::Conv1dReluAddMax { fwd, .. } = &node.op {
            let _ = fwd.aux.set(aux);
            let _ = node.value.set(pooled);
        }
    }
    Ok(())
}

/// 読み戻した 1 本の契約を検査する。ノードへは書かない。
fn accept(
    nodes: &[TapeNode],
    id: NodeId,
    pooled: &Tensor<f32>,
    arg: &Tensor<f32>,
) -> Result<(Tensor<f32>, ForwardAux), AutodiffError> {
    let node = &nodes[id.0];
    let Op::Conv1dReluAddMax { mask, .. } = &node.op else {
        return Err(contract_err(
            "conv_pool deferred: 融合ノードではない".into(),
        ));
    };
    let bits = arg.host_slice();
    let index = bits.iter().map(|v| v.to_bits() as i32).collect();
    let fwd = ConvPoolForward {
        pooled: pooled.clone(),
        arg: Tensor::new(index, arg.shape()).map_err(AutodiffError::Shape)?,
        dense_bwd: false,
    };
    // mask は `[N, 1 か O, T_out]`（入口の precheck が保証）。
    let t_out = nodes[mask.0].shape.last().copied().unwrap_or(0);
    accept_forward(fwd, &node.shape, t_out)
}
