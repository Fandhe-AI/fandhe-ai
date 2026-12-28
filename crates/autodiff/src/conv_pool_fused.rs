//! conv1d → relu → マスク加算 → 時間軸 max の内部融合 Op（`Op::Conv1dReluAddMax`）の入口・診断・VJP
//! （設計 `docs/autodiff-conv-pool-fused-op-design.md`）。公開メソッドは [`Var::conv1d_relu_masked_max`] だけで、
//! 入口と診断は facade へ再公開しない。
//!
//! 入口 [`__conv1d_relu_add_max`] は前提が崩れると eager 合成（`conv1d → relu → add → max`）へ戻す。
//! 融合か eager かが決まるまでノードを積まない。

use std::cell::RefCell;
use std::collections::BTreeMap;

use fandhe_ai_tensor_core::conv_pool_ref::{
    ConvPoolForward, ConvPoolGrads, ConvPoolNeed, ConvPoolPrecheckArgs, PAD_FILL, precheck,
    sparse_backward_ref,
};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, ScalarDType, Tensor, conv2d_out_shape,
};

use crate::conv_pool_forward_defer::{self, ForwardAux, ForwardInputs, ForwardState};
use crate::error::AutodiffError;
use crate::grad::{ConvTargets, conv2d_vjp_dispatch};
use crate::tape::{NodeId, Op, TapeNode, materialize_fallible};
use crate::var::Var;

/// 診断カウンタ（スレッドローカル）。値には触れず回数だけを持つ。
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConvPoolFusedStats {
    /// 融合ノードを積んだ回数。
    pub fwd_fused: u64,
    /// eager 合成へ戻した回数。鍵は層 A が `ConvPoolEagerReason::as_str()`、層 A′ が
    /// `backend_query_false`（層 A0。形だけの問い合わせ）と `backend_unsupported`／`backend_shape_mismatch`。
    pub fwd_eager: BTreeMap<&'static str, u64>,
    /// backend の疎な逆伝播を使った回数。
    pub bwd_sparse_backend: u64,
    /// 参照核の疎な逆伝播を使った回数。
    pub bwd_sparse_ref: u64,
    /// 密な再計算（層 B）で逆伝播した回数。鍵は `dense_bwd`（pooled の非有限・backend の申告）か
    /// `upstream_non_finite`。両方当てはまるときは `dense_bwd`。
    pub bwd_dense: BTreeMap<&'static str, u64>,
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

/// backend の疎な逆伝播を 1 回数える。
pub(crate) fn count_sparse_backend() {
    bump(|s| s.bwd_sparse_backend += 1);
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
/// 前提が崩れる（形の問い合わせが `false`・`precheck` 不成立・backend が `Unsupported`／`ShapeMismatch`）と eager 合成を返す。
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

impl<'t> Var<'t> {
    /// conv1d → relu → 無効位置の除外 → 時間方向の最大値を 1 回で求める。
    ///
    /// `self` は入力 `[N, C, T]`、`weight` は `[O, C, k]`、`bias` は `Some` なら `[O]`。stride・dilation・groups は 1。
    /// 位置 `t`（`0..T_out`、`T_out = T + 2 * padding - k + 1`）ごとに
    /// `relu(conv1d(self, weight, bias))` を求め、`valid_mask` が `true` の位置だけで最大値を取る。戻り値は `[N, O]`。
    ///
    /// `valid_mask` は `[N, T_out]` の bool（`true` = 有効）で、`None` は全位置が有効。連続でない view でもよい。
    /// 勾配は流れない。無効な位置は `-1e9` の加算で除くため、conv 出力が `1e9` に近い大きさだと
    /// 無効な位置が選ばれうる。これは `conv1d → relu → add(mask) → max` を手で組んだときと同じ限界である。
    ///
    /// 同じ backend で、mask を有効 `0.0`・無効 `-1e9` にした通常の合成と、出力・`self`・`weight`・`bias`
    /// の勾配が `to_bits` で一致する。
    ///
    /// # Errors
    ///
    /// - テープの異なる `Var` を渡したとき（`AutodiffError::TapeMismatch`）。
    /// - 入力・重み・bias・mask の形が合わないとき、`N`・`C`・`T`・`O`・`k` のどれかが 0 のとき、
    ///   `T_out` が 1 以上にならないとき、大きすぎて確保できないとき、有効な位置が 1 つもない行があるとき（`AutodiffError::InvalidArgument`）。
    ///
    /// いずれもノードを積む前に返す。
    ///
    /// GPU の実行失敗は、Metal では戻り値の値を最初に使う演算か `backward` が `Err` で返す
    /// （続けて呼んだ本メソッドの完了待ちを 1 回にまとめるため）。演算を挟まず `to_tensor` で読むと、
    /// 失敗時の値は全要素 NaN になる。
    ///
    /// # 二階微分
    ///
    /// 対象外。勾配を要する入力があるとき、戻り値を通る `backward_create_graph` は
    /// `AutodiffError::Backward` で拒否される。
    ///
    /// # 例
    ///
    /// ```
    /// use fandhe_ai_autodiff::Tape;
    /// use fandhe_ai_tensor_core::Tensor;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(&Tensor::new(vec![1.0, -2.0, 3.0, 0.5], &[1, 1, 4]).unwrap());
    /// let w = tape.var(&Tensor::new(vec![1.0, 1.0], &[1, 1, 2]).unwrap());
    /// // T_out = 3。最後の位置を除く。
    /// let mask = Tensor::new(vec![true, true, false], &[1, 3]).unwrap();
    /// let y = x.conv1d_relu_masked_max(&w, None, 0, Some(&mask)).unwrap();
    /// assert_eq!(y.to_tensor().shape(), [1, 1]);
    /// assert_eq!(y.to_tensor().host_slice()[0], 1.0);
    /// ```
    pub fn conv1d_relu_masked_max(
        &self,
        weight: &Var<'t>,
        bias: Option<&Var<'t>>,
        padding: usize,
        valid_mask: Option<&Tensor<bool>>,
    ) -> Result<Var<'t>, AutodiffError> {
        self.check_same_tape(weight)?;
        if let Some(b) = bias {
            self.check_same_tape(b)?;
        }
        let (xs, ws) = (self.shape(), weight.shape());
        let bad =
            |msg: String| AutodiffError::InvalidArgument(format!("conv1d_relu_masked_max: {msg}"));
        if xs.len() != 3 || ws.len() != 3 {
            return Err(bad(format!(
                "入力と重みは 3 次元が必要 (input={xs:?}, weight={ws:?})"
            )));
        }
        let (n, c, t) = (xs[0], xs[1], xs[2]);
        let (o, wc, k) = (ws[0], ws[1], ws[2]);
        if wc != c {
            return Err(bad(format!(
                "チャネル数が合わない (input={xs:?}, weight={ws:?})"
            )));
        }
        if [n, c, t, o, k].contains(&0) {
            return Err(bad(format!(
                "0 を含む形は扱わない (input={xs:?}, weight={ws:?})"
            )));
        }
        if let Some(b) = bias
            && b.shape() != [o]
        {
            return Err(bad(format!("bias は [{o}] が必要 (実際 {:?})", b.shape())));
        }
        let t_out = padding
            .checked_mul(2)
            .and_then(|p| t.checked_add(p))
            .and_then(|v| v.checked_sub(k))
            .and_then(|v| v.checked_add(1))
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                bad(format!(
                    "T_out を求められない (T={t}, k={k}, padding={padding})"
                ))
            })?;
        // conv の出力と窓展開が `f32` の確保上限に収まることを、確保より前に確かめる。
        let fits = |dims: &[usize]| {
            dims.iter()
                .try_fold(size_of::<f32>(), |a, &d| a.checked_mul(d))
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
        };
        let too_large = || {
            bad(format!(
                "大きすぎて確保できない (input={xs:?}, weight={ws:?}, padding={padding})"
            ))
        };
        if !fits(&[n, o, t_out]) || !fits(&[n, c, k, t_out]) {
            return Err(too_large());
        }
        let additive = additive_mask_from_valid(valid_mask, n, t_out, &too_large)?;
        let additive = Tensor::new(additive, &[n, 1, t_out]).map_err(AutodiffError::Shape)?;
        let mask = self.tape().var_no_grad(&additive);
        let out = conv1d_relu_add_max_core(self, weight, bias, &mask, padding, 1, 1, 1)?;
        self.tape().nodes.borrow_mut()[out.node_id().0].no_create_graph = true;
        Ok(out)
    }
}

/// 有効マスク `[n, t_out]`（`None` は全位置が有効）を加算マスク `[n, 1, t_out]` の平坦データにする
/// （有効は `0.0`、無効は `PAD_FILL`）。有効な位置が 1 つもない行は拒否する。
/// 公開メソッドと再生ループが同じ変換を使う。
pub(crate) fn additive_mask_from_valid(
    valid_mask: Option<&Tensor<bool>>,
    n: usize,
    t_out: usize,
    too_large: &dyn Fn() -> AutodiffError,
) -> Result<Vec<f32>, AutodiffError> {
    let bad =
        |msg: String| AutodiffError::InvalidArgument(format!("conv1d_relu_masked_max: {msg}"));
    let cells = n.checked_mul(t_out).ok_or_else(too_large)?;
    let mut additive: Vec<f32> = Vec::new();
    let mut reserve = || additive.try_reserve_exact(cells).map_err(|_| too_large());
    match valid_mask {
        None => {
            reserve()?;
            additive.resize(cells, 0.0);
        }
        Some(m) => {
            if m.shape() != [n, t_out] {
                return Err(bad(format!(
                    "mask は [{n}, {t_out}] が必要 (実際 {:?})",
                    m.shape()
                )));
            }
            let host = m.host_slice();
            if let Some(row) = host.chunks(t_out).position(|r| !r.contains(&true)) {
                return Err(bad(format!("行 {row} に有効な位置がない")));
            }
            reserve()?;
            additive.extend(host.iter().map(|&v| if v { 0.0 } else { PAD_FILL }));
        }
    }
    Ok(additive)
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

/// `input` の値 `value` を連続にして返す。同じテープの融合ノードが同じ `input` の連続版を持っていれば共有する
/// （ノードの値は不変なので、同じ `NodeId` なら中身は同じ）。
fn packed_input(nodes: &[TapeNode], input: NodeId, value: &Tensor<f32>) -> Tensor<f32> {
    if value.is_contiguous() {
        return value.clone();
    }
    nodes
        .iter()
        .rev()
        .find_map(|n| match &n.op {
            Op::Conv1dReluAddMax {
                input: i, x_packed, ..
            } if *i == input => Some(x_packed.clone()),
            _ => None,
        })
        .unwrap_or_else(|| value.contiguous())
}

pub(crate) fn contract_err(msg: String) -> AutodiffError {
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
    // 層 A0: backend に形だけで聞く。値の実体化・連続化・ホスト読み出しより前に行う。
    if !tape.ops().supports_conv1d_relu_add_max_forward(
        &x.shape(),
        &w.shape(),
        b.map(Var::shape).as_deref(),
        &mask.shape(),
        padding,
    ) {
        bump_eager("backend_query_false");
        return eager(x, w, b, mask, padding, stride, dilation, groups);
    }
    let (xv, wv, bv, mv) = {
        let nodes = tape.nodes.borrow();
        let ops = tape.ops();
        (
            packed_input(
                &nodes,
                x.node_id(),
                materialize_fallible(&nodes, ops, x.node_id())?,
            ),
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
    let op = |fwd, x_packed| Op::Conv1dReluAddMax {
        input: x.node_id(),
        weight: w.node_id(),
        bias: b.map(Var::node_id),
        mask: mask.node_id(),
        padding,
        fwd,
        x_packed,
    };
    let out_shape = [xv.shape()[0], wv.shape()[0]];
    // 待たずに積めるなら、値は最初に読まれる時点で確定する（`conv_pool_forward_defer`）。
    let inputs = ForwardInputs {
        x: &xv,
        w: &wv,
        b: bv.as_ref(),
        mask: &mv,
        padding,
    };
    let begun =
        conv_pool_forward_defer::begin(&tape.nodes.borrow(), tape.ops(), x.node_id(), &inputs)
            .map_err(AutodiffError::Backend)?;
    if let Some(ticket) = begun {
        let op = op(ForwardState::default(), xv);
        let id = tape.push_deferred(op, out_shape.to_vec(), Some(ticket));
        bump(|s| s.fwd_fused += 1);
        return Ok(Var::from_raw(tape, id));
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
    let t_out = xv.shape()[2]
        .checked_add(padding.saturating_mul(2))
        .and_then(|v| v.checked_sub(wv.shape()[2]))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| contract_err("conv1d_relu_add_max_forward: T_out overflow".into()))?;
    let (pooled, aux) = accept_forward(fwd, &out_shape, t_out)?;
    let id = tape.push_eager(op(ForwardState::ready(aux), xv), pooled);
    bump(|s| s.fwd_fused += 1);
    Ok(Var::from_raw(tape, id))
}

/// backend の順伝播の結果を検査し、ノードの値と [`ForwardAux`] に分ける。形が `out_shape` でない、
/// `arg` が `-1..t_out` の外なら契約違反の `Err`。
pub(crate) fn accept_forward(
    fwd: ConvPoolForward,
    out_shape: &[usize],
    t_out: usize,
) -> Result<(Tensor<f32>, ForwardAux), AutodiffError> {
    if fwd.pooled.shape() != out_shape || fwd.arg.shape() != out_shape {
        return Err(contract_err(format!(
            "conv1d_relu_add_max_forward: shape contract violation (pooled={:?}, arg={:?}, expected={out_shape:?})",
            fwd.pooled.shape(),
            fwd.arg.shape(),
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
    let aux = ForwardAux {
        arg: fwd.arg,
        dense_bwd,
    };
    Ok((fwd.pooled, aux))
}

/// `Op::Conv1dReluAddMax` の VJP。寄与は dX → dW → db の順で、勾配を要するものだけ返す（mask は無し）。
///
/// - `dense_bwd` か上流に非有限があれば、eager 合成と同じ関数で conv 出力を計算し直す密な VJP（層 B）。
///   理由が重なるときは `dense_bwd` を数える
/// - それ以外は backend の疎な逆伝播（`Unsupported` なら参照核）
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_contributions(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
    input: NodeId,
    weight: NodeId,
    bias: Option<NodeId>,
    mask: NodeId,
    padding: usize,
    fwd: &ForwardState,
    x_packed: &Tensor<f32>,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    let need = ConvPoolNeed {
        dx: nodes[input.0].requires_grad,
        dw: nodes[weight.0].requires_grad,
        db: bias.is_some_and(|b| nodes[b.0].requires_grad),
    };
    if !(need.dx || need.dw || need.db) {
        return Ok(Vec::new());
    }
    let &ForwardAux { ref arg, dense_bwd } = fwd
        .aux()
        .ok_or_else(|| contract_err("conv1d_relu_add_max: 順伝播が未確定".into()))?;
    let reason = if dense_bwd {
        Some("dense_bwd")
    } else if upstream.host_slice().iter().any(|v| !v.is_finite()) {
        Some("upstream_non_finite")
    } else {
        None
    };
    if let Some(reason) = reason {
        let out = dense_vjp(
            nodes, ops, upstream, input, weight, bias, mask, padding, need,
        )?;
        bump(|s| *s.bwd_dense.entry(reason).or_insert(0) += 1);
        return Ok(out);
    }
    let xv = x_packed;
    let wv = materialize_fallible(nodes, ops, weight)?;
    let grads: ConvPoolGrads =
        match ops.conv1d_relu_add_max_backward(xv, wv, arg, upstream, padding, need) {
            Ok(g) => {
                count_sparse_backend();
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

/// 密な VJP（層 B）。eager 合成（conv → relu → add → max）と同じ関数で conv 出力 `c` と max 値を
/// 計算し直し、後ろから eager と同じ VJP を適用する。max の値は融合ノードの pooled を使わず再計算する。
///
/// add の VJP は rank 3・同形状では恒等（mask は勾配なし。入口の precheck が保証）。
#[allow(clippy::too_many_arguments)]
fn dense_vjp(
    nodes: &[TapeNode],
    ops: &dyn BackendOps,
    upstream: &Tensor<f32>,
    input: NodeId,
    weight: NodeId,
    bias: Option<NodeId>,
    mask: NodeId,
    padding: usize,
    need: ConvPoolNeed,
) -> Result<Vec<(NodeId, Tensor<f32>)>, AutodiffError> {
    let xv = materialize_fallible(nodes, ops, input)?;
    let wv = materialize_fallible(nodes, ops, weight)?;
    let bv = bias
        .map(|b| materialize_fallible(nodes, ops, b))
        .transpose()?;
    let mv = materialize_fallible(nodes, ops, mask)?;
    let (xs, ws) = (xv.shape(), wv.shape());
    if xs.len() != 3 || ws.len() != 3 {
        return Err(contract_err(format!(
            "conv1d_relu_add_max dense vjp: rank 契約違反 (x={xs:?}, w={ws:?})"
        )));
    }
    let (n, c_in, t) = (xs[0], xs[1], xs[2]);
    let (o, k) = (ws[0], ws[2]);
    let params = Conv2dParams::new([1, k], [1, 1], [0, padding], [1, 1], 1)
        .map_err(AutodiffError::Backend)?;
    let x_shape4 = [n, c_in, 1, t];
    let w_shape4 = [o, ws[1], 1, k];
    let out4 = conv2d_out_shape(&x_shape4, &w_shape4, &params).map_err(AutodiffError::Shape)?;
    let t_out = out4[3];
    let x4 = xv
        .contiguous()
        .reshape(&x_shape4)
        .map_err(AutodiffError::Shape)?;
    let w4 = wv
        .contiguous()
        .reshape(&w_shape4)
        .map_err(AutodiffError::Shape)?;

    // conv の順伝播（`Var::conv2d` と同じ関数・同じ col 保持規則）。
    let keep_col = !crate::conv_backward_resident::conv2d_backward_expects_resident(
        ops, &x_shape4, &w_shape4, &params,
    );
    let mut saved_col = None;
    let c4 = match crate::conv_forward_resident::conv2d_forward_resident(
        ops, &x4, &w4, bv, &params, &out4,
    )? {
        Some(v) => v,
        None => {
            let (v, col) =
                crate::grad::conv2d_with_fallback_keep_col(ops, &x4, &w4, bv, &params, &out4)?;
            saved_col = if keep_col { col } else { None };
            v
        }
    };
    if c4.shape() != out4 {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                lhs: c4.shape().to_vec(),
                rhs: out4.to_vec(),
            },
        )));
    }
    let c = c4.reshape(&[n, o, t_out]).map_err(AutodiffError::Shape)?;

    // relu → add → max（eager の per-op 経路）。
    let a = ops
        .add(&ops.relu(&c).map_err(AutodiffError::Backend)?, mv)
        .map_err(AutodiffError::Backend)?;
    let m = ops.max(&a, Some(2)).map_err(AutodiffError::Backend)?;
    if a.shape() != [n, o, t_out] || m.shape() != [n, o] || upstream.shape() != [n, o] {
        return Err(contract_err(format!(
            "conv1d_relu_add_max dense vjp: shape 契約違反 (a={:?}, m={:?}, g={:?})",
            a.shape(),
            m.shape(),
            upstream.shape()
        )));
    }

    // 後ろから eager と同じ VJP: max → (add は恒等) → relu → reshape → conv。
    let g_a = crate::grad::extremum_first_match_vjp(&a, Some(2), &m, upstream);
    let g_c = crate::grad::elementwise_mul_mask(&g_a, &c, |v| v > 0.0);
    let g4 = g_c
        .contiguous()
        .reshape(&[n, o, 1, t_out])
        .map_err(AutodiffError::Shape)?;
    let mut contributions = conv2d_vjp_dispatch(
        ops,
        nodes,
        &g4,
        &x4,
        &w4,
        ConvTargets {
            input,
            weight,
            bias,
        },
        &params,
        saved_col,
    )?;

    // 入力と重みが同一ノードのとき NodeId は重複する。dx → dw → db の返却順に 1 件ずつ消費する。
    let mut take = |want: bool,
                    id: Option<NodeId>,
                    shape: &[usize],
                    name: &str|
     -> Result<Option<(NodeId, Tensor<f32>)>, AutodiffError> {
        if !want {
            return Ok(None);
        }
        let found = id
            .and_then(|id| contributions.iter().position(|(i, _)| *i == id))
            .map(|pos| contributions.remove(pos));
        let Some((id, g)) = found else {
            return Err(contract_err(format!(
                "conv1d_relu_add_max dense vjp: {name} が要求されたが返されなかった"
            )));
        };
        if g.numel() != shape.iter().product::<usize>() {
            return Err(contract_err(format!(
                "conv1d_relu_add_max dense vjp: {name} の shape 契約違反 ({:?} != {shape:?})",
                g.shape()
            )));
        }
        let g = g
            .contiguous()
            .reshape(shape)
            .map_err(AutodiffError::Shape)?;
        Ok(Some((id, g)))
    };
    let mut out = Vec::new();
    out.extend(take(need.dx, Some(input), xs, "dx")?);
    out.extend(take(need.dw, Some(weight), ws, "dw")?);
    out.extend(take(need.db, bias, &[o], "db")?);
    Ok(out)
}
