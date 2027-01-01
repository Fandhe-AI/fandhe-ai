//! 融合 Op（`Op::Conv1dReluAddMax`）と、その結果だけを読む小さい演算の順伝播を、積む段と読み戻す段に
//! 分ける経路。
//!
//! 積んだノードは値を空のまま持ち、どれか 1 本の値が要る時点で、同じテープの保留分を完了待ち 1 回で
//! まとめて読み戻す。数値は待つ経路と `to_bits` 一致（NaN はクラス一致）。
//!
//! - 続けて積む演算: 未確定の融合ノードを読む列方向の `cat`・`dropout`・rank 2 の `matmul` と、その
//!   `matmul` に確定済みの値を足す `add`。どれも前段の device buffer を読むので、確定を待たない。
//!   積めない形・backend では `None` を返し、呼び出し側が入力を確定させて待つ経路へ進む。
//! - 置き場所: `DeviceBuffer` は `Send` でなく、`Tape: Send` は公開の契約なので、保留分はテープでなく
//!   スレッドごとの表に置く。ノードは札（`Arc`）だけを持ち、札が消えた保留分は次に表へ触れたとき捨てる。
//!   `Var` は `Send` でないので、保留ノードを読むのは積んだスレッドに限られる。
//! - 失敗: 組の 1 本でも失敗したら全本を汚染扱い（`recompute_failed`）にして `Err`。ホストへは落とさない。
//!   値を一度も読まずに捨てたノードの失敗は、結果を誰も使わないので報告しない。

use std::cell::{OnceCell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Weak};

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward;
use fandhe_ai_tensor_core::replay_parts::{ColumnBlock, ConvPoolForwardDeviceArgs, GemmNnDims};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

use crate::conv_pool_fused::{accept_forward, contract_err};
use crate::error::AutodiffError;
use crate::tape::{NodeId, Op, Tape, TapeNode, materialize_fallible, poisoned_err};

/// 順伝播が値と一緒に確定し、逆伝播が読むもの。
#[derive(Debug, Clone)]
pub(crate) struct ForwardAux {
    /// `[N, O]` の first-match 時間位置。relu のゲートが閉じた lane は `-1`。
    pub(crate) arg: Tensor<i32>,
    /// pooled に非有限がある、または backend が申告した（密な逆伝播へ送る合図）。
    pub(crate) dense_bwd: bool,
}

/// 融合ノードの順伝播の状態。`aux` は値と同時に確定する。
#[derive(Debug, Clone, Default)]
pub(crate) struct ForwardState {
    aux: OnceCell<ForwardAux>,
}

/// 保留分を指す札。ノード（`TapeNode::ticket`）が持ち、ノードが消えれば保留分も捨てられる。
pub(crate) type Ticket = Arc<()>;

impl ForwardState {
    pub(crate) fn ready(aux: ForwardAux) -> Self {
        Self {
            aux: OnceCell::from(aux),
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
    work: Work,
    _inputs: Vec<Rc<DeviceBuffer<f32>>>,
    token: DispatchFailureCell,
}

enum Work {
    Pool {
        x_dev: Rc<DeviceBuffer<f32>>,
        pooled: Rc<DeviceBuffer<f32>>,
        /// i32 のビット列を f32 の格納に入れた形。
        arg: DeviceBuffer<f32>,
    },
    /// 列方向の `cat`。GPU では計算せず、読み戻した入力からホストで連結する。
    Cat,
    /// 出力が値そのものの演算（`dropout`・`matmul`・`add`）。
    Value(Rc<DeviceBuffer<f32>>),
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

fn position(table: &[Pending], node: &TapeNode) -> Option<usize> {
    let ticket = node.ticket.as_ref()?;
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
) -> Result<Option<Ticket>, BackendError> {
    let Some(mem) = ops.memory_ops().filter(|_| {
        crate::conv_backward_resident::defer_enabled() && ops.conv2d_forward_prefers_resident()
    }) else {
        return Ok(None);
    };
    let x_dev = match shared_x(nodes, input) {
        Some(x) => x,
        None => Rc::new(mem.upload(args.x)?),
    };
    let mut inputs = vec![
        Rc::new(mem.upload(args.w)?),
        Rc::new(mem.upload(args.mask)?),
    ];
    if let Some(b) = args.b {
        inputs.push(Rc::new(mem.upload(b)?));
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
    let pooled = Rc::new(pooled);
    Ok(enter(Work::Pool { x_dev, pooled, arg }, inputs, token))
}

/// 積み終えた 1 本を表に置いて札を返す。置けなければ（TLS の破棄中）`None`。
fn enter(
    work: Work,
    inputs: Vec<Rc<DeviceBuffer<f32>>>,
    token: DispatchFailureCell,
) -> Option<Ticket> {
    let ticket = Arc::new(());
    let entry = Pending {
        ticket: Arc::downgrade(&ticket),
        work,
        _inputs: inputs,
        token,
    };
    with_table(|t| t.push(entry)).map(|()| ticket)
}

/// 値が未確定のノードの結果が入る device buffer。確定済み・汚染済み・`cat` は `None`。
fn device_value(nodes: &[TapeNode], id: NodeId) -> Option<Rc<DeviceBuffer<f32>>> {
    let node = &nodes[id.0];
    if node.value.get().is_some() || node.recompute_failed.get() || node.shape.contains(&0) {
        return None;
    }
    node.ticket.as_ref()?;
    with_table(|t| match &t[position(t, node)?].work {
        Work::Pool { pooled, .. } => Some(Rc::clone(pooled)),
        Work::Value(v) => Some(Rc::clone(v)),
        Work::Cat => None,
    })
    .flatten()
}

/// `inputs` を読む演算 1 本を積み、ノードを登録する。`encode` が未対応を返したら `None`。
fn follow(
    tape: &Tape,
    (op, shape): (Op, Vec<usize>),
    inputs: Vec<Rc<DeviceBuffer<f32>>>,
    encode: impl FnOnce(
        &[Rc<DeviceBuffer<f32>>],
        &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError>,
) -> Result<Option<NodeId>, AutodiffError> {
    let token = DispatchFailureCell::new();
    let out = match encode(&inputs, &token) {
        Ok(out) => Rc::new(out),
        Err(BackendError::Unsupported(_) | BackendError::ShapeMismatch(_)) => return Ok(None),
        Err(e) => return Err(AutodiffError::Backend(e)),
    };
    Ok(enter(Work::Value(out), inputs, token).map(|t| tape.push_deferred(op, shape, Some(t))))
}

/// 未確定の結果だけを列方向につなぐ `cat`。値の計算は確定のときに行う。
pub(crate) fn cat(tape: &Tape, inputs: &[NodeId], dim: usize, shape: &[usize]) -> Option<NodeId> {
    {
        let nodes = tape.nodes.borrow();
        if dim != 1 || shape.len() != 2 || inputs.iter().any(|&i| device_value(&nodes, i).is_none())
        {
            return None;
        }
    }
    let ticket = enter(Work::Cat, Vec::new(), DispatchFailureCell::new())?;
    let inputs = inputs.to_vec();
    Some(tape.push_deferred(Op::Concat { inputs, dim }, shape.to_vec(), Some(ticket)))
}

/// 未確定の結果、または未確定の `cat` への `dropout`。入力が 2 次元でなければ積まない。
pub(crate) fn dropout(
    tape: &Tape,
    input: NodeId,
    mask: &Tensor<f32>,
) -> Result<Option<NodeId>, AutodiffError> {
    let ops = tape.ops();
    let (mut inputs, widths, shape) = {
        let nodes = tape.nodes.borrow();
        let node = &nodes[input.0];
        if node.ticket.is_none() || node.value.get().is_some() || node.recompute_failed.get() {
            return Ok(None);
        }
        let &[rows, total_cols] = &node.shape[..] else {
            return Ok(None);
        };
        let parts = match &node.op {
            Op::Concat { inputs, .. } => inputs.clone(),
            _ => vec![input],
        };
        let parts: Option<Vec<_>> = parts
            .iter()
            .map(|&i| {
                let &[_, width] = &nodes[i.0].shape[..] else {
                    return None;
                };
                Some((device_value(&nodes, i)?, width))
            })
            .collect();
        let Some(parts) = parts else { return Ok(None) };
        let (bufs, widths): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        (bufs, widths, [rows, total_cols])
    };
    let [rows, total_cols] = shape;
    let Some(mem) = ops.memory_ops().filter(|_| mask.shape() == shape) else {
        return Ok(None);
    };
    let packed = mask.contiguous();
    inputs.push(Rc::new(
        mem.upload(&packed).map_err(AutodiffError::Backend)?,
    ));
    let op = Op::Dropout {
        input,
        mask: mask.clone(),
    };
    follow(tape, (op, shape.to_vec()), inputs, |bufs, token| {
        let mut out = mem.alloc_zeroed(&shape)?;
        let mask = DeviceBufferView::new(&bufs[widths.len()], 0, &shape)?;
        let mut col_offset = 0;
        for (src, w) in bufs.iter().zip(&widths) {
            let src_shape = [rows, *w];
            let src = DeviceBufferView::new(src, 0, &src_shape)?;
            let block = ColumnBlock {
                col_offset,
                total_cols,
            };
            ops.concat_dropout_tracked(src, mask, block, &mut out, 0, token)?;
            col_offset += w;
        }
        Ok(out)
    })
}

/// 左辺が未確定の rank 2 の `matmul`。右辺は先に確定させる。
///
/// 右辺が詰まった行優先でないとき（転置 view など）は、待つ版が別のカーネルを使いうるので積まない。
pub(crate) fn matmul(
    tape: &Tape,
    lhs: NodeId,
    rhs: NodeId,
) -> Result<Option<NodeId>, AutodiffError> {
    let ops = tape.ops();
    let (a, b, dims) = {
        let nodes = tape.nodes.borrow();
        let (&[m, k], &[_, n]) = (&nodes[lhs.0].shape[..], &nodes[rhs.0].shape[..]) else {
            return Ok(None);
        };
        if n == 0 || device_value(&nodes, lhs).is_none() {
            return Ok(None);
        }
        let b = materialize_fallible(&nodes, ops, rhs)?;
        // 右辺も保留分なら、いまの確定で左辺の値も決まっている。
        let Some(a) = device_value(&nodes, lhs) else {
            return Ok(None);
        };
        // `is_contiguous()` は長さ 1 の軸を見ないので、`[k, 1]` の転置 view を通してしまう。
        if b.strides() != [n as isize, 1] {
            return Ok(None);
        }
        (a, b.clone(), GemmNnDims { m, n, k })
    };
    let Some(mem) = ops.memory_ops() else {
        return Ok(None);
    };
    let inputs = vec![a, Rc::new(mem.upload(&b).map_err(AutodiffError::Backend)?)];
    let shape = [dims.m, dims.n];
    follow(
        tape,
        (Op::MatMul(lhs, rhs), shape.to_vec()),
        inputs,
        |bufs, token| {
            let mut out = mem.alloc_zeroed(&shape)?;
            let a_shape = [dims.m, dims.k];
            let a = DeviceBufferView::new(&bufs[0], 0, &a_shape)?;
            let b = DeviceBufferView::new(&bufs[1], 0, b.shape())?;
            ops.gemm_nn_auto_tracked(a, b, dims, &mut out, 0, token)?;
            Ok(out)
        },
    )
}

/// 未確定の `matmul` に、確定済みの値（bias）を足す `add`。
pub(crate) fn add(
    tape: &Tape,
    lhs: NodeId,
    rhs: NodeId,
    shape: &[usize],
) -> Result<Option<NodeId>, AutodiffError> {
    let ops = tape.ops();
    let (a, b) = {
        let nodes = tape.nodes.borrow();
        let (l, r) = (&nodes[lhs.0], &nodes[rhs.0]);
        if !matches!(l.op, Op::MatMul(..)) || l.shape != shape || r.recompute_failed.get() {
            return Ok(None);
        }
        let (Some(a), Some(b)) = (device_value(&nodes, lhs), r.value.get()) else {
            return Ok(None);
        };
        (a, b.broadcast_to(shape).map_err(AutodiffError::Shape)?)
    };
    let Some(mem) = ops.memory_ops() else {
        return Ok(None);
    };
    let b = mem
        .upload(&b.contiguous())
        .map_err(AutodiffError::Backend)?;
    let op = Op::Add(lhs, rhs);
    follow(
        tape,
        (op, shape.to_vec()),
        vec![a, Rc::new(b)],
        |bufs, token| {
            let layout = DeviceMatrixLayout::RowMajor;
            let a = DeviceBufferView::new(&bufs[0], 0, shape)?;
            let b = DeviceBufferView::new(&bufs[1], 0, shape)?;
            ops.residual_add_device_tracked(a, layout, b, layout, token)
        },
    )
}

/// 同じ入力ノードの保留分が送った device buffer（ノードの値は不変なので共有できる）。
fn shared_x(nodes: &[TapeNode], input: NodeId) -> Option<Rc<DeviceBuffer<f32>>> {
    with_table(|t| {
        if t.is_empty() {
            return None;
        }
        nodes.iter().rev().find_map(|n| match &n.op {
            Op::Conv1dReluAddMax { input: i, .. } if *i == input => {
                match &t[position(t, n)?].work {
                    Work::Pool { x_dev, .. } => Some(Rc::clone(x_dev)),
                    _ => None,
                }
            }
            _ => None,
        })
    })
    .flatten()
}

/// 札を持つノード `id` の値（融合ノードは [`ForwardAux`] も）を確定する。ほかのノードと確定済みでは何もしない。
///
/// 同じテープの保留分は完了待ち 1 回（`download_many` 1 回）でまとめて確定する。
/// 組は表へ入れた順でなくノードの番号順に作る。[`finish`] はこの順に頼る。
pub(crate) fn settle(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    id: NodeId,
) -> Result<(), AutodiffError> {
    let node = &nodes[id.0];
    if node.ticket.is_none() || node.value.get().is_some() {
        return Ok(());
    }
    poisoned_err(node)?;
    let group: Vec<(usize, Pending)> = with_table(|t| {
        let mut group = Vec::new();
        for (i, n) in nodes.iter().enumerate() {
            if let Some(k) = position(t, n) {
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

/// 組を読み戻して契約を検査し、全本が通ればノードへ書く。
///
/// - 前提: `group` は [`settle`] が作るノード番号の昇順。入力の番号は自分より小さいので、
///   `cat` の入力は `cat` より先に検査が済む。
/// - 順が崩れたとき: panic せず [`concat()`] が `Err` を返す。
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
        .flat_map(|(_, p)| match &p.work {
            Work::Pool { pooled, arg, .. } => vec![&**pooled, arg],
            Work::Cat => Vec::new(),
            Work::Value(v) => vec![&**v],
        })
        .collect();
    let host = mem.download_many(&bufs).map_err(AutodiffError::Backend)?;
    if let Some(e) = group.iter().find_map(|(_, p)| p.token.take()) {
        return Err(AutodiffError::Backend(e));
    }
    if host.len() != bufs.len() {
        return Err(contract_err("conv_pool deferred: missing readback".into()));
    }
    // 組の 1 本でも契約に反したら全本を失敗にするため、全本の検査が済んでから書く。
    let mut host = host.iter();
    let mut next = || {
        host.next()
            .ok_or_else(|| contract_err("conv_pool deferred: missing readback".into()))
    };
    let mut accepted: BTreeMap<usize, (Tensor<f32>, Option<ForwardAux>)> = BTreeMap::new();
    for (i, p) in group {
        let checked = match &p.work {
            Work::Pool { .. } => {
                let (value, aux) = accept(nodes, NodeId(*i), next()?, next()?)?;
                (value, Some(aux))
            }
            Work::Value(_) => (next()?.clone(), None),
            Work::Cat => (concat(nodes, ops, *i, &accepted)?, None),
        };
        if checked.0.shape() != nodes[*i].shape {
            return Err(contract_err(
                "conv_pool deferred: 読み戻した形が違う".into(),
            ));
        }
        accepted.insert(*i, checked);
    }
    for (i, (value, aux)) in accepted {
        let node = &nodes[i];
        if let (Op::Conv1dReluAddMax { fwd, .. }, Some(aux)) = (&node.op, aux) {
            let _ = fwd.aux.set(aux);
        }
        let _ = node.value.set(value);
    }
    Ok(())
}

/// 検査の済んだ入力から `cat` の値を作る（待つ経路と同じ関数）。
fn concat(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    i: usize,
    accepted: &BTreeMap<usize, (Tensor<f32>, Option<ForwardAux>)>,
) -> Result<Tensor<f32>, AutodiffError> {
    let Op::Concat { inputs, dim } = &nodes[i].op else {
        return Err(contract_err("conv_pool deferred: cat ではない".into()));
    };
    let parts: Option<Vec<_>> = inputs
        .iter()
        .map(|n| Some(&accepted.get(&n.0)?.0))
        .collect();
    let parts = parts.ok_or_else(|| contract_err("conv_pool deferred: cat の入力が無い".into()))?;
    crate::grad::concat_with_fallback(ops, &parts, *dim, &nodes[i].shape)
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

#[cfg(test)]
mod tests {
    use std::any::Any;

    use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
    use fandhe_ai_tensor_core::{BackendOps, Device};

    use super::*;
    use crate::test_support::TestOps;

    #[derive(Debug)]
    struct Handle;

    impl BufferHandle for Handle {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    /// `memory_ops` を持つ [`TestOps`]。確保と転送は必ず失敗するので、積もうとすれば `Err` になる。
    struct NoAllocOps;

    fn no_alloc<T>() -> Result<T, BackendError> {
        Err(BackendError::Unsupported("test: NoAllocOps".into()))
    }

    impl MemoryOps for NoAllocOps {
        fn alloc_zeroed(&self, _: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
            no_alloc()
        }
        fn upload(&self, _: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
            no_alloc()
        }
        fn download(&self, _: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            no_alloc()
        }
    }

    impl BackendOps for NoAllocOps {
        fn memory_ops(&self) -> Option<&dyn MemoryOps> {
            Some(self)
        }
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.gemm(a, b)
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.add(a, b)
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.mul(a, b)
        }
        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.relu(a)
        }
        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.exp(a)
        }
        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            TestOps.tanh(a)
        }
        fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            TestOps.sum(a, dim)
        }
        fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            TestOps.max(a, dim)
        }
    }

    fn assert_dropout_not_queued(shape: &[usize]) {
        let tape = Tape::new_with_ops(Box::new(NoAllocOps));
        let buf = DeviceBuffer::<f32>::new(Device::Cpu, shape.to_vec(), Box::new(Handle));
        let ticket = enter(
            Work::Value(Rc::new(buf)),
            Vec::new(),
            DispatchFailureCell::new(),
        );
        let id = tape.push_deferred(Op::Leaf, shape.to_vec(), ticket);
        let mask = Tensor::from_shape_fill(shape, |_| 1.0_f32).unwrap();
        let before = tape.nodes.borrow().len();

        assert!(matches!(dropout(&tape, id, &mask), Ok(None)));
        assert_eq!(tape.nodes.borrow().len(), before);
    }

    #[test]
    fn dropout_of_a_rank1_pending_node_is_not_queued() {
        assert_dropout_not_queued(&[4]);
    }

    #[test]
    fn dropout_of_a_rank3_pending_node_is_not_queued() {
        assert_dropout_not_queued(&[2, 3, 4]);
    }
}
