//! 常駐チェーンの「LayerNorm・Embedding・MultiheadAttention と Linear の混在列」の forward（検証・読み取り
//! 専用。イシュー #4492。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! `conv_eval::evaluate_device_chain_layers` が、LayerNorm か Embedding を含む層列、または MHA と Linear の
//! 両方を含む層列を受け取ったとき、静的検査（[`plan_dense_seq_chain`]）と実行（[`run_dense_seq_chain`]）を
//! ここへ委ねる。Linear だけの列は従来の `evaluate_device_chain_loss_inner`、Conv2d だけの列は `conv_eval`、
//! MHA だけの列は `mha_eval` が担当し、本ファイルは触れない。学習側（ノード列 `ResidentChainNode`。
//! #4388・#4387・#4491）が受理する LayerNorm／Embedding／Linear の列を、eval 側でも forward できるように
//! する（facade の `fit_on` 検証側の判定拡張は #4495）。
//!
//! # 方式（#4491 の行空間方式の流用）
//! 内部の表現は行空間 `[rows, d]`（`rows` は系列なら `B*L`、系列でなければ `m`）。借用している入力 `x` は
//! `DeviceBufferView` で平坦化した shape を渡し、所有している中間出力は `reshape_in_place`（メタデータだけ。
//! データは動かない）で付け替える。MHA の入出力だけ `[B, L, E]`。
//!
//! # 範囲（本 issue の線引き）
//! - 部品は CPU と CUDA が実装済み（#4510 で CUDA の `fit_on` を解放。Metal は #4521、ROCm は既定の `Unsupported`）。
//! - 損失は MSE（mean）。CrossEntropy と予測クラスは**最終出力が rank 2（系列でない列）**に限る。ホストの
//!   `fit` は class 軸 1 の CE で、デバイスの CE 部品も `[m, C]` と `[m]` しか受けず、学習チェーン（#4491）も
//!   「系列入力 × CE」を拒否しているため、系列列のトークン単位 CE は意味論が未定義（MHA 列の CE は #4489 で意味論が決まらず所有者判断待ち）。
//! - Embedding は先頭にだけ置ける。Conv2d との混在は `Unsupported`。
//! - Linear の活性化は `None`・`Relu`（融合）と `Sigmoid`・`Tanh`・`Gelu`（`Linear(None)` → 活性化部品の
//!   2 段。既存 eval チェーンの #4377 と同じ）。それ以外は `Unsupported`。
//!
//! # 失敗の境界（A08）
//! 形状・rank・要素数の積・eps・head 数・bias の all-or-none・ids ハンドル・損失と目標の検査はすべて
//! デバイス演算の発行前に済ませる。部品の `Unsupported` はそのまま返し、ホストへ落とさず poison もしない。
//! forward は読み取り専用で params・`step_count` を変えない。中間出力は最後の `download_many`（1 回）と失敗
//! トークンの再検査が終わるまで保持する（scratch 再利用・Graph capture は使わない）。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    Activation, BackendError, MhaForwardDeviceParams, MseReduction, ShapeError, Tensor,
};

use crate::optim::resident_input::ResidentInput;
use crate::tape::Tape;

use super::conv_eval::{ResidentChainLayer, ResidentEvalWant};
use super::train_chain::{ResidentChainLoss, check_class_target_handle};
use super::train_chain_optim::{InnerEval, check_eval_handles};
use super::{DeviceParamStore, PREDICT_CAPTURE_WAIT_TIMEOUT, ResidentLeaf};

type Slot = (u64, usize);

/// 検査済みの MHA 層（q・k・v・out の weight／bias の置き場と head 数）。
struct MhaNode {
    w: [Slot; 4],
    b: [Option<Slot>; 4],
    num_heads: usize,
}

/// 検査済みの 1 層。
enum Node {
    Embedding {
        w: Slot,
    },
    LayerNorm {
        w: Option<Slot>,
        b: Option<Slot>,
        eps: f32,
        hidden: usize,
    },
    Linear {
        w: Slot,
        b: Option<Slot>,
        act: Activation,
        k: usize,
    },
    Mha {
        layer: MhaNode,
        e: usize,
    },
}

/// 静的検査の結果（実行に必要な最小の情報）。
struct DensePlan {
    nodes: Vec<Node>,
    /// 行空間の行数（系列なら `B*L`）。
    rows: usize,
    /// 系列列のときだけ `Some([B, L])`。
    seq: Option<[usize; 2]>,
    /// 最終出力の幅。
    n_last: usize,
    /// 先頭ノードへ view で渡す `x` の shape（Embedding は `[rows]`・LayerNorm は `[rows, hidden]`）。
    x_view_shape: Vec<usize>,
}

fn invalid(msg: &str) -> BackendError {
    BackendError::InvalidArgument(format!("evaluate_device_chain_layers: {msg}"))
}

fn unsupported(msg: &str) -> BackendError {
    BackendError::Unsupported(format!("evaluate_device_chain_layers: {msg}"))
}

fn shape_mismatch(lhs: &[usize], rhs: Vec<usize>) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs,
    })
}

/// `Sigmoid`・`Tanh`・`Gelu` は `Linear(None)` → 活性化部品の 2 段に分ける活性化。
fn is_split_activation(act: Activation) -> bool {
    matches!(
        act,
        Activation::Sigmoid | Activation::Tanh | Activation::Gelu
    )
}

/// 混在列の検証入口の本体（`evaluate_device_chain_layers` から呼ばれる）。
pub(super) fn evaluate_dense_seq_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<InnerEval, BackendError> {
    check_eval_handles(store, tape, x, y)?;
    let plan = plan_dense_seq_chain(store, tape, x, y, layers, loss, want)?;
    let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
    loop {
        match run_dense_seq_chain(store, tape, x, y, &plan, loss, want) {
            Err(BackendError::DeviceContextCaptureInProgress { ordinal }) => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                }
                tape.ops().wait_device_capture_idle(remaining)?;
            }
            other => return other,
        }
    }
}

fn leaf_slot(leaf: &ResidentLeaf<'_>) -> Slot {
    (leaf.store_id, leaf.slot)
}

/// forward の前の静的検査（デバイス演算を 1 つも積まない）。
fn plan_dense_seq_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<DensePlan, BackendError> {
    let first = layers
        .first()
        .ok_or_else(|| unsupported("an empty layer list is not supported"))?;
    let xs = x.shape();
    // 入力の種別と形状から、系列の文脈・行数・先頭幅・先頭 view の shape を決める。
    let mut seq: Option<[usize; 2]> = None;
    let rows: usize;
    let mut width: usize;
    let x_view_shape: Vec<usize>;
    match first {
        ResidentChainLayer::Embedding { weight, .. } => {
            if weight.tape_id != tape.id {
                return Err(BackendError::TapeMismatch);
            }
            let w = store.checked_resident_buffer(weight.store_id, weight.slot)?;
            let v = match w.shape() {
                [v, _] => *v,
                other => {
                    return Err(invalid(&format!(
                        "Embedding weight must be rank 2, got shape {other:?}"
                    )));
                }
            };
            match xs {
                [m] => rows = *m,
                [b, l] => {
                    seq = Some([*b, *l]);
                    rows = b.checked_mul(*l).ok_or_else(|| {
                        invalid(&format!(
                            "ids shape {xs:?} has an overflowing element count"
                        ))
                    })?;
                }
                _ => {
                    return Err(invalid(&format!(
                        "x must be rank 1 or 2 (ids) when the first layer is Embedding, got shape \
                         {xs:?}"
                    )));
                }
            }
            match (x.embedding_ids(), x.class_targets()) {
                (Some(n), None) if n == v => {}
                (Some(n), None) => {
                    return Err(invalid(&format!(
                        "embedding ids were validated for {n} rows but the weight has {v}"
                    )));
                }
                _ => {
                    return Err(invalid(
                        "Embedding needs ids uploaded by upload_embedding_ids (a raw resident \
                         input or class targets are not accepted)",
                    ));
                }
            }
            x_view_shape = vec![rows];
            width = 0; // Embedding 自身が決める。
        }
        other => {
            if x.embedding_ids().is_some() || x.class_targets().is_some() {
                return Err(invalid(
                    "ids or class-target handles are accepted only as the input of a leading \
                     Embedding",
                ));
            }
            match other {
                ResidentChainLayer::LayerNorm { .. } => match xs {
                    [m, d] => {
                        rows = *m;
                        width = *d;
                        x_view_shape = vec![rows, width];
                    }
                    [b, l, d] => {
                        seq = Some([*b, *l]);
                        rows = b.checked_mul(*l).ok_or_else(|| {
                            invalid(&format!("x shape {xs:?} has an overflowing element count"))
                        })?;
                        width = *d;
                        x_view_shape = vec![rows, width];
                    }
                    _ => {
                        return Err(invalid(&format!(
                            "x must be rank 2 or 3 when the first layer is LayerNorm, got shape \
                             {xs:?}"
                        )));
                    }
                },
                ResidentChainLayer::MultiheadAttention { .. } => {
                    let [b, l, e] = xs else {
                        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                            expected: 3,
                            actual: xs.len(),
                        }));
                    };
                    seq = Some([*b, *l]);
                    rows = b.checked_mul(*l).ok_or_else(|| {
                        invalid(&format!("x shape {xs:?} has an overflowing element count"))
                    })?;
                    width = *e;
                    x_view_shape = xs.to_vec();
                }
                ResidentChainLayer::Linear { .. } => {
                    if xs.len() != 2 {
                        return Err(invalid(&format!("x must be rank 2, got shape {xs:?}")));
                    }
                    rows = xs[0];
                    width = xs[1];
                    x_view_shape = xs.to_vec();
                }
                _ => {
                    return Err(unsupported(
                        "mixing Conv2d/MaxPool2d/Flatten with LayerNorm/Embedding/Linear/MultiheadAttention is not \
                         supported",
                    ));
                }
            }
        }
    }
    if rows == 0 || xs.contains(&0) {
        return Err(unsupported("an empty batch or sequence is not supported"));
    }

    let mut nodes = Vec::with_capacity(layers.len());
    for (i, layer) in layers.iter().enumerate() {
        match layer {
            ResidentChainLayer::Embedding {
                weight,
                padding_idx,
            } => {
                if i != 0 {
                    return Err(unsupported(&format!(
                        "layer {i}: Embedding is supported only as the first layer (its input is ids)"
                    )));
                }
                let w = store.checked_resident_buffer(weight.store_id, weight.slot)?;
                let [v, d] = *w.shape() else {
                    return Err(invalid("Embedding weight must be rank 2"));
                };
                if let Some(p) = padding_idx
                    && *p >= v
                {
                    return Err(invalid(&format!(
                        "layer {i}: Embedding padding_idx {p} is outside [0, {v})"
                    )));
                }
                if v == 0 || d == 0 {
                    return Err(unsupported(
                        "Embedding with zero rows or zero width is unsupported",
                    ));
                }
                width = d;
                nodes.push(Node::Embedding {
                    w: leaf_slot(weight),
                });
            }
            ResidentChainLayer::LayerNorm { weight, bias, eps } => {
                for leaf in [weight, bias].into_iter().flatten() {
                    if leaf.tape_id != tape.id {
                        return Err(BackendError::TapeMismatch);
                    }
                    let b = store.checked_resident_buffer(leaf.store_id, leaf.slot)?;
                    if b.shape() != [width] {
                        return Err(shape_mismatch(b.shape(), vec![width]));
                    }
                }
                if !eps.is_finite() || *eps < 0.0 {
                    return Err(invalid("LayerNorm eps must be finite and non-negative"));
                }
                nodes.push(Node::LayerNorm {
                    w: weight.map(leaf_slot),
                    b: bias.map(leaf_slot),
                    eps: *eps,
                    hidden: width,
                });
            }
            ResidentChainLayer::Linear { weight, bias, act } => {
                if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                    return Err(BackendError::TapeMismatch);
                }
                if !matches!(
                    act,
                    Activation::None
                        | Activation::Relu
                        | Activation::Sigmoid
                        | Activation::Tanh
                        | Activation::Gelu
                ) {
                    return Err(unsupported(&format!(
                        "Linear supports only None/Relu/Sigmoid/Tanh/Gelu activations, got {act:?}"
                    )));
                }
                let w = store.checked_resident_buffer(weight.store_id, weight.slot)?;
                let [k, n] = *w.shape() else {
                    return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                        expected: 2,
                        actual: w.shape().len(),
                    }));
                };
                if k != width {
                    return Err(shape_mismatch(w.shape(), vec![width, n]));
                }
                if let Some(b) = bias {
                    let bv = store.checked_resident_buffer(b.store_id, b.slot)?;
                    if bv.shape() != [n] {
                        return Err(shape_mismatch(bv.shape(), vec![n]));
                    }
                }
                width = n;
                nodes.push(Node::Linear {
                    w: leaf_slot(weight),
                    b: bias.map(leaf_slot),
                    act: *act,
                    k,
                });
            }
            ResidentChainLayer::MultiheadAttention {
                q_weight,
                q_bias,
                k_weight,
                k_bias,
                v_weight,
                v_bias,
                out_weight,
                out_bias,
                num_heads,
            } => {
                if seq.is_none() {
                    return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                        expected: 3,
                        actual: 2,
                    }));
                }
                let ws: [&ResidentLeaf<'t>; 4] = [q_weight, k_weight, v_weight, out_weight];
                let bs: [Option<&ResidentLeaf<'t>>; 4] = [*q_bias, *k_bias, *v_bias, *out_bias];
                if ws.iter().any(|w| w.tape_id != tape.id)
                    || bs.iter().flatten().any(|b| b.tape_id != tape.id)
                {
                    return Err(BackendError::TapeMismatch);
                }
                if bs.iter().any(Option::is_some) != bs.iter().all(Option::is_some) {
                    return Err(invalid("biases must be all present or all absent"));
                }
                let e = width;
                if *num_heads == 0 || !e.is_multiple_of(*num_heads) {
                    return Err(invalid(
                        "embed_dim must be a positive multiple of num_heads",
                    ));
                }
                for w in ws {
                    let wv = store.checked_resident_buffer(w.store_id, w.slot)?;
                    if wv.shape() != [e, e] {
                        return Err(shape_mismatch(wv.shape(), vec![e, e]));
                    }
                }
                for b in bs.into_iter().flatten() {
                    let bv = store.checked_resident_buffer(b.store_id, b.slot)?;
                    if bv.shape() != [e] {
                        return Err(shape_mismatch(bv.shape(), vec![e]));
                    }
                }
                nodes.push(Node::Mha {
                    layer: MhaNode {
                        w: ws.map(leaf_slot),
                        b: bs.map(|b| b.map(leaf_slot)),
                        num_heads: *num_heads,
                    },
                    e,
                });
            }
            _ => {
                return Err(unsupported(
                    "mixing Conv2d/MaxPool2d/Flatten with LayerNorm/Embedding/Linear/MultiheadAttention is not \
                     supported",
                ));
            }
        }
        if width == 0 {
            return Err(unsupported("an empty output is not supported"));
        }
    }
    let n_last = width;

    // 損失・予測クラスと目標の整合。
    if x_is_target_like(y) && matches!(loss, ResidentChainLoss::Mse) {
        return Err(invalid(
            "MSE needs a raw resident target (ids or class-target handles are not accepted)",
        ));
    }
    if seq.is_some() {
        if !matches!(loss, ResidentChainLoss::Mse) {
            return Err(invalid(
                "CrossEntropy is not supported for a sequence chain (rank-3 output); use MSE",
            ));
        }
        if want.classes {
            return Err(invalid(
                "predicted classes need rank-2 logits, but a sequence chain outputs rank 3",
            ));
        }
    }
    match loss {
        ResidentChainLoss::Mse => {
            let want_shape: Vec<usize> = match seq {
                Some([b, l]) => vec![b, l, n_last],
                None => vec![rows, n_last],
            };
            if y.shape() != want_shape.as_slice() {
                return Err(shape_mismatch(y.shape(), want_shape));
            }
        }
        ResidentChainLoss::CrossEntropyMean => check_class_target_handle(rows, y, n_last)?,
    }
    Ok(DensePlan {
        nodes,
        rows,
        seq,
        n_last,
        x_view_shape,
    })
}

/// 目標 `y` が ids／クラス目標の検証済みハンドルか（MSE の目標に使えない）。
fn x_is_target_like(y: &ResidentInput) -> bool {
    y.embedding_ids().is_some() || y.class_targets().is_some()
}

/// 検査済みの層列を実行する（forward → 損失 → `download_many` 1 回 → 失敗トークンの再検査）。
fn run_dense_seq_chain(
    store: &DeviceParamStore,
    tape: &Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    plan: &DensePlan,
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<InnerEval, BackendError> {
    store.check_not_poisoned()?;
    let ops = tape.ops();
    let token = &store.failure_token;
    let mem = ops
        .memory_ops()
        .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
    let rows = plan.rows;
    let view = |s: Slot| store.checked_resident_buffer(s.0, s.1);
    let opt_view = |s: Option<Slot>| -> Result<Option<DeviceBufferView<'_>>, BackendError> {
        s.map(view).transpose()
    };
    // MHA 層の定数データ（CUDA の `1/sqrt(Dh)`）を、最初の起動より前（step の外）で用意する（#4507。
    // 冪等。step 中の転送を作らない）。
    if let Some([bb, ll]) = plan.seq {
        for node in &plan.nodes {
            if let Node::Mha { layer, e } = node {
                ops.prepare_multihead_attention_device(&[bb, ll, *e], layer.num_heads)?;
            }
        }
    }
    let mut outs: Vec<DeviceBuffer<f32>> = Vec::with_capacity(plan.nodes.len());
    let mut held_pre: Vec<DeviceBuffer<f32>> = Vec::new();
    for (i, node) in plan.nodes.iter().enumerate() {
        // 直前の所有出力を、次の部品が受ける shape へ付け替える（データは動かさない）。
        let reshape_prev =
            |outs: &mut Vec<DeviceBuffer<f32>>, shape: &[usize]| -> Result<(), BackendError> {
                match outs.last_mut() {
                    Some(prev) => prev.reshape_in_place(shape),
                    None => Ok(()),
                }
            };
        let out = match node {
            Node::Embedding { w } => {
                let ids = DeviceBufferView::new(x.buffer(), 0, &plan.x_view_shape)?;
                ops.embedding_forward_device_tracked(ids, view(*w)?, token)?
            }
            Node::LayerNorm { w, b, eps, hidden } => {
                if i > 0 {
                    reshape_prev(&mut outs, &[rows, *hidden])?;
                }
                let src = match outs.last() {
                    Some(prev) => prev,
                    None => x.buffer(),
                };
                let shape: &[usize] = if i == 0 {
                    &plan.x_view_shape
                } else {
                    &[rows, *hidden]
                };
                let src_view = DeviceBufferView::new(src, 0, shape)?;
                ops.layer_norm_forward_device_tracked(
                    src_view,
                    opt_view(*w)?,
                    opt_view(*b)?,
                    *eps,
                    token,
                )?
            }
            Node::Linear { w, b, act, k } => {
                if i > 0 {
                    reshape_prev(&mut outs, &[rows, *k])?;
                }
                let src = match outs.last() {
                    Some(prev) => prev,
                    None => x.buffer(),
                };
                if is_split_activation(*act) {
                    let pre = ops.linear_forward_device_tracked(
                        src,
                        view(*w)?,
                        opt_view(*b)?,
                        Activation::None,
                        token,
                    )?;
                    let pre_view = DeviceBufferView::new(&pre, 0, pre.shape())?;
                    let out = ops.activation_forward_device_tracked(*act, pre_view, token)?;
                    // 前活性値は encode 済みの GPU 作業が触れるため、最後の読み戻しまで保持する。
                    held_pre.push(pre);
                    out
                } else {
                    ops.linear_forward_device_tracked(src, view(*w)?, opt_view(*b)?, *act, token)?
                }
            }
            Node::Mha { layer, e } => {
                let [bb, ll] = plan
                    .seq
                    .ok_or_else(|| invalid("internal: MHA without a sequence context"))?;
                if i > 0 {
                    reshape_prev(&mut outs, &[bb, ll, *e])?;
                }
                let src = match outs.last() {
                    Some(prev) => prev,
                    None => x.buffer(),
                };
                let params = MhaForwardDeviceParams {
                    q_weight: view(layer.w[0])?,
                    q_bias: opt_view(layer.b[0])?,
                    k_weight: view(layer.w[1])?,
                    k_bias: opt_view(layer.b[1])?,
                    v_weight: view(layer.w[2])?,
                    v_bias: opt_view(layer.b[2])?,
                    out_weight: view(layer.w[3])?,
                    out_bias: opt_view(layer.b[3])?,
                    num_heads: layer.num_heads,
                };
                ops.multihead_attention_forward_device_tracked(src, &params, token)?
            }
        };
        outs.push(out);
    }
    // 最終出力を損失部品が受ける shape へ付け替える（系列は `[B, L, n]`、それ以外は `[m, n]`）。
    let final_shape: Vec<usize> = match plan.seq {
        Some([b, l]) => vec![b, l, plan.n_last],
        None => vec![rows, plan.n_last],
    };
    outs.last_mut()
        .ok_or_else(|| invalid("internal: no layer output"))?
        .reshape_in_place(&final_shape)?;
    let current = outs
        .last()
        .ok_or_else(|| invalid("internal: no layer output"))?;
    let loss_buf = match loss {
        ResidentChainLoss::Mse => {
            ops.mse_loss_device_tracked(current, y.buffer(), MseReduction::Mean, token)?
        }
        ResidentChainLoss::CrossEntropyMean => {
            ops.cross_entropy_loss_device_tracked(current, y.buffer(), token)?
        }
    };
    let classes_buf = if want.classes {
        Some(ops.argmax_rows_device_tracked(current, token)?)
    } else {
        None
    };
    let mut to_read: Vec<&DeviceBuffer<f32>> = vec![&loss_buf];
    if let Some(c) = classes_buf.as_ref() {
        to_read.push(c);
    }
    if want.logits {
        to_read.push(current);
    }
    let mut downloaded = mem.download_many(&to_read)?.into_iter();
    if downloaded.len() != to_read.len() {
        return Err(invalid("download_many returned an unexpected tensor count"));
    }
    let loss_host = downloaded.next().map(|t| t.contiguous());
    if let Some(t) = loss_host.as_ref()
        && !t.shape().is_empty()
    {
        return Err(invalid("loss shape must be []"));
    }
    let loss_v = loss_host
        .as_ref()
        .and_then(|t| t.as_slice())
        .and_then(|v| v.first())
        .copied()
        .ok_or_else(|| invalid("loss buffer is empty"))?;
    let classes = match want.classes.then(|| downloaded.next()).flatten() {
        Some(t) => {
            if t.shape() != [rows] {
                return Err(invalid(&format!(
                    "class shape must be [{rows}] (got {:?})",
                    t.shape()
                )));
            }
            Some(super::classes_from_f32_indices(&t)?)
        }
        None => None,
    };
    let logits: Option<Tensor<f32>> = if want.logits { downloaded.next() } else { None };
    // download 自体は Ok でも、その間に失敗トークンが立った可能性がある（既存チェーンと同じ事後再検査）。
    if store.failure_token.is_set() {
        store.poisoned.store(true, Ordering::SeqCst);
        return Err(BackendError::StorePoisoned);
    }
    Ok((loss_v, classes, logits))
}
