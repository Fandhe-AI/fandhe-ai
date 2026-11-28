//! 常駐チェーンの MultiheadAttention forward（検証・読み取り専用。イシュー #4389。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! `conv_eval::evaluate_device_chain_layers` が `ResidentChainLayer::MultiheadAttention` を含む層列を
//! 受け取ったとき、静的検査（[`plan_mha_chain`]）と実行（[`run_mha_chain`]）をここへ委ねる。
//! 部品は `BackendOps::multihead_attention_forward_device_tracked`（CPU・CUDA〈#4507〉・Metal〈#4518〉が実装。ROCm は
//! 既定の `Unsupported`）。入出力はデバイスバッファのまま、ホストへ実体化しない。
//!
//! # 範囲（本 issue の線引き）
//! - 対応するのは forward と損失（MSE・mean）だけ。self-attention・`batch_first = true`・マスクなし・
//!   非 causal・kdim = vdim = E。MHA だけの列を担当する。dense（Linear・LayerNorm・Embedding）との混在は
//!   `dense_seq_eval`（#4492）、Conv2d/MaxPool2d/Flatten との混在は `Unsupported`。
//! - 学習（backward・SGD 更新）は別経路: ノード列版の内部入口 `train_step_device_chain_nodes_with_loss` が
//!   `ResidentChainNode::MultiheadAttention` を受け、`train_chain/mha_train.rs` が担う（#4390）。
//!   公開の `train_step_device_chain`（`ChainStep` のタプル）は Linear 専用のまま MHA に届かない。
//!
//! # 失敗の境界（A08）
//! 形状・head 数・bias の all-or-none・損失の検査はすべてデバイス演算の発行前に済ませる。部品の
//! `Unsupported` はそのまま返し、ホストへ落とさない。forward は読み取り専用で、params・`step_count` を
//! 変えず、`Unsupported` では poison しない。失敗トークンは最後の `download_many` の後に再検査する。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    BackendError, MhaForwardDeviceParams, MseReduction, ShapeError, Tensor,
};

use crate::optim::resident_input::ResidentInput;
use crate::tape::Tape;

use super::conv_eval::{ResidentChainLayer, ResidentEvalWant};
use super::train_chain::ResidentChainLoss;
use super::train_chain_optim::{InnerEval, check_eval_handles};
use super::{DeviceParamStore, PREDICT_CAPTURE_WAIT_TIMEOUT, ResidentLeaf};

/// 検査済みの MHA 層（q・k・v・out の weight／bias の置き場と head 数）。
struct MhaLayerPlan {
    w: [(u64, usize); 4],
    b: [Option<(u64, usize)>; 4],
    num_heads: usize,
}

fn invalid(msg: &str) -> BackendError {
    BackendError::InvalidArgument(format!("evaluate_device_chain_layers: {msg}"))
}

fn unsupported(msg: &str) -> BackendError {
    BackendError::Unsupported(format!("evaluate_device_chain_layers: {msg}"))
}

/// MHA を含む層列の検証入口の本体（`evaluate_device_chain_layers` から呼ばれる）。
pub(super) fn evaluate_mha_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<InnerEval, BackendError> {
    check_eval_handles(store, tape, x, y)?;
    let plan = plan_mha_chain(store, tape, x, y, layers, loss, want)?;
    let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
    loop {
        match run_mha_chain(store, tape, x, y, &plan, want.logits) {
            Err(BackendError::DeviceContextCaptureInProgress { ordinal }) => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                }
                tape.ops().wait_device_capture_idle(remaining)?;
            }
            other => return other.map(|(l, logits)| (l, None, logits)),
        }
    }
}

/// forward の前の静的検査（デバイス演算を 1 つも積まない）。
fn plan_mha_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<Vec<MhaLayerPlan>, BackendError> {
    if !matches!(loss, ResidentChainLoss::Mse) {
        return Err(invalid(
            "a MultiheadAttention chain supports only MSE (CrossEntropy needs rank-2 logits)",
        ));
    }
    if want.classes {
        return Err(invalid(
            "predicted classes need rank-2 logits, but a MultiheadAttention chain outputs rank 3",
        ));
    }
    let mut plan = Vec::with_capacity(layers.len());
    for layer in layers {
        let ResidentChainLayer::MultiheadAttention {
            q_weight,
            q_bias,
            k_weight,
            k_bias,
            v_weight,
            v_bias,
            out_weight,
            out_bias,
            num_heads,
        } = layer
        else {
            return Err(unsupported(
                "mixing MultiheadAttention with other layers is not supported",
            ));
        };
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
        plan.push(MhaLayerPlan {
            w: ws.map(|w| (w.store_id, w.slot)),
            b: bs.map(|b| b.map(|b| (b.store_id, b.slot))),
            num_heads: *num_heads,
        });
    }
    let xs = x.shape();
    if xs.len() != 3 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 3,
            actual: xs.len(),
        }));
    }
    if xs[0] == 0 || xs[1] == 0 || xs[2] == 0 {
        return Err(unsupported("an empty batch or sequence is not supported"));
    }
    let e = xs[2];
    for l in &plan {
        if l.num_heads == 0 || !e.is_multiple_of(l.num_heads) {
            return Err(invalid(
                "embed_dim must be a positive multiple of num_heads",
            ));
        }
        for &(sid, slot) in &l.w {
            let w = store.checked_resident_buffer(sid, slot)?;
            if w.shape() != [e, e] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: w.shape().to_vec(),
                    rhs: vec![e, e],
                }));
            }
        }
        for (sid, slot) in l.b.iter().flatten() {
            let b = store.checked_resident_buffer(*sid, *slot)?;
            if b.shape() != [e] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![e],
                }));
            }
        }
    }
    if y.shape() != xs {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: y.shape().to_vec(),
            rhs: xs.to_vec(),
        }));
    }
    Ok(plan)
}

/// 検査済みの層列を実行する（forward → MSE（mean）→ `download_many` 1 回 → 失敗トークンの再検査）。
/// 中間出力は encode 済みの GPU 作業が触れるため、最後の読み戻しと再検査が終わるまでローカルに持つ
/// （scratch 再利用・Graph capture は使わない）。
fn run_mha_chain(
    store: &DeviceParamStore,
    tape: &Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    plan: &[MhaLayerPlan],
    want_logits: bool,
) -> Result<(f32, Option<Tensor<f32>>), BackendError> {
    store.check_not_poisoned()?;
    let ops = tape.ops();
    let mem = ops
        .memory_ops()
        .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
    // 層ごとの定数データ（CUDA の `1/sqrt(Dh)`）を、最初の起動より前（step の外）で用意する（#4507。
    // 冪等。同じ shape・head 数の 2 回目以降は何もしない。step 中の転送を作らない）。
    for l in plan {
        ops.prepare_multihead_attention_device(x.shape(), l.num_heads)?;
    }
    let mut outs = Vec::with_capacity(plan.len());
    for l in plan {
        let view = |i: usize| store.checked_resident_buffer(l.w[i].0, l.w[i].1);
        let bias = |i: usize| -> Result<Option<DeviceBufferView<'_>>, BackendError> {
            l.b[i]
                .map(|(sid, slot)| store.checked_resident_buffer(sid, slot))
                .transpose()
        };
        let params = MhaForwardDeviceParams {
            q_weight: view(0)?,
            q_bias: bias(0)?,
            k_weight: view(1)?,
            k_bias: bias(1)?,
            v_weight: view(2)?,
            v_bias: bias(2)?,
            out_weight: view(3)?,
            out_bias: bias(3)?,
            num_heads: l.num_heads,
        };
        let src = outs.last().unwrap_or_else(|| x.buffer());
        let out =
            ops.multihead_attention_forward_device_tracked(src, &params, &store.failure_token)?;
        outs.push(out);
    }
    let current = outs
        .last()
        .ok_or_else(|| invalid("internal: no layer output"))?;
    let loss_buf = ops.mse_loss_device_tracked(
        current,
        y.buffer(),
        MseReduction::Mean,
        &store.failure_token,
    )?;
    let mut downloaded = if want_logits {
        mem.download_many(&[&loss_buf, current])?
    } else {
        mem.download_many(&[&loss_buf])?
    }
    .into_iter();
    let want_len = 1 + usize::from(want_logits);
    if downloaded.len() != want_len {
        return Err(invalid("download_many returned an unexpected tensor count"));
    }
    let loss_host = downloaded.next().map(|t| t.contiguous());
    if let Some(t) = loss_host.as_ref()
        && !t.shape().is_empty()
    {
        return Err(invalid("loss shape must be []"));
    }
    let loss = loss_host
        .as_ref()
        .and_then(|t| t.as_slice())
        .and_then(|v| v.first())
        .copied()
        .ok_or_else(|| invalid("loss buffer is empty"))?;
    let logits = if want_logits { downloaded.next() } else { None };
    // download 自体は Ok でも、その間に失敗トークンが立った可能性がある（既存チェーンと同じ事後再検査）。
    if store.failure_token.is_set() {
        store.poisoned.store(true, Ordering::SeqCst);
        return Err(BackendError::StorePoisoned);
    }
    Ok((loss, logits))
}
