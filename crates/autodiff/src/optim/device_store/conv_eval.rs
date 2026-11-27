//! 常駐チェーンの Conv2d forward（検証・読み取り専用。イシュー #4380。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! - `ResidentChainLayer` は常駐チェーンの 1 層の記述（`Linear`・`Conv2d`・`MultiheadAttention`・
//!   `LayerNorm`・`Embedding`）。LayerNorm・Embedding を含む列と MHA・Linear の混在列は `dense_seq_eval`
//!   （イシュー #4492）が担当する。既存の `ChainStep`
//!   タプル（`(weight, bias, act)`）は Linear 専用のまま変えない。
//! - `evaluate_device_chain_layers` は、層記述を受け取る検証入口（`optim::resident_train_chain` だけが
//!   公開し、facade は再エクスポートしない）。Conv2d を含まない層列は既存の
//!   [`super::evaluate_device_chain_loss`] と同じ本体へ委譲し、挙動（追加の割り当て・呼び出し順・出力）を
//!   変えない。Conv2d を含む層列は本ファイルの forward を通り、MultiheadAttention を含む層列は
//!   `mha_eval`（イシュー #4389。MHA だけの層列のみ受理）へ回す。
//! - Conv2d の部品は `BackendOps::conv2d_forward_device_tracked`（CPU のみ実装。CUDA・Metal・ROCm は
//!   既定の `Unsupported`）。入出力はデバイスバッファのまま、ホストへ実体化しない。
//!
//! # 範囲（本 issue の線引き）
//! - 対応するのは forward と損失（MSE・mean）だけ。学習チェーン（`encode_train_chain`）への結線・backward・
//!   更新は #4381、Conv2d → Flatten → Linear の接続（eval）は #4493。そのため Conv2d と Linear の混在は
//!   `Unsupported` で拒否し、学習の入口（`train_step_device_chain*`）は従来どおり Linear のタプルしか
//!   受け取らない（Conv2d は構造上学習チェーンへ届かない）。
//! - 活性化は `None`・`Relu` のみ（それ以外は計算の前に `Unsupported`）。
//!
//! # 失敗の境界（A08）
//! 形状・活性化・損失の検査はすべてデバイス演算の発行前に済ませる。部品の `Unsupported` はそのまま返し、
//! ホストへ落とさない。forward は読み取り専用で、params・`step_count` を変えず、`Unsupported` では poison
//! しない。失敗トークンは最後の `download_many` の後に再検査する。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    Activation, BackendError, Conv2dParams, MseReduction, ShapeError, Tensor, conv2d_out_shape,
};

use crate::optim::resident_input::ResidentInput;
use crate::tape::Tape;

use super::train_chain::ResidentChainLoss;
use super::train_chain_optim::{InnerEval, check_eval_handles, evaluate_device_chain_loss_inner};
use super::{ChainStep, DeviceParamStore, PREDICT_CAPTURE_WAIT_TIMEOUT, ResidentLeaf};

/// 常駐チェーンの 1 層の記述（内部入口 `optim::resident_train_chain` にだけ出す。facade の公開面ではない）。
///
/// `weight`・`bias` は [`DeviceParamStore::snapshot_resident_params`] が返した葉。Conv2d の weight は
/// `[Cout, Cin/groups, kH, kW]`・bias は `[Cout]`、`params` の `kernel_size` は weight の `kH, kW` と
/// 一致しなければならない。
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ResidentChainLayer<'a, 't> {
    /// `act(x @ weight + bias)`（既存の `ChainStep` と同じ意味）。
    Linear {
        weight: &'a ResidentLeaf<'t>,
        bias: Option<&'a ResidentLeaf<'t>>,
        act: Activation,
    },
    /// `act(conv2d(x, weight) + bias)`。`act` は `None`・`Relu` のみ。
    Conv2d {
        weight: &'a ResidentLeaf<'t>,
        bias: Option<&'a ResidentLeaf<'t>>,
        params: Conv2dParams,
        act: Activation,
    },
    /// self-attention の MultiheadAttention（イシュー #4389。q = k = v = 入力・`batch_first = true`・
    /// マスクなし・非 causal・kdim = vdim = E）。weight は `[E, E]`・bias は `[E]` で、bias は 4 つとも
    /// `Some` か 4 つとも `None`。入力・出力は `[B, L, E]`。MHA だけの層列（連続可）を受理する。
    MultiheadAttention {
        q_weight: &'a ResidentLeaf<'t>,
        q_bias: Option<&'a ResidentLeaf<'t>>,
        k_weight: &'a ResidentLeaf<'t>,
        k_bias: Option<&'a ResidentLeaf<'t>>,
        v_weight: &'a ResidentLeaf<'t>,
        v_bias: Option<&'a ResidentLeaf<'t>>,
        out_weight: &'a ResidentLeaf<'t>,
        out_bias: Option<&'a ResidentLeaf<'t>>,
        num_heads: usize,
    },
    /// `layer_norm(x, weight, bias, eps)`（最終軸。イシュー #4492）。γ・β は `[hidden]` で独立に省略できる。
    /// `eps` は有限かつ 0 以上。LayerNorm・Embedding を含む列と MHA・Linear の混在列は `dense_seq_eval` が担当する。
    LayerNorm {
        weight: Option<&'a ResidentLeaf<'t>>,
        bias: Option<&'a ResidentLeaf<'t>>,
        eps: f32,
    },
    /// 埋め込み（イシュー #4492）。weight は `[V, D]`。入力 `x` は `upload_embedding_ids`
    /// （`[m]`）／`upload_embedding_ids_seq`（`[B, L]`）が置いた検証済み ids ハンドルで、先頭にだけ置ける。
    Embedding {
        weight: &'a ResidentLeaf<'t>,
        padding_idx: Option<usize>,
    },
}

/// 検証入口が同じ `download_many` で一緒に読むもの（`classes` は予測クラス、`logits` は最終出力で観測専用）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentEvalWant {
    pub classes: bool,
    pub logits: bool,
}

/// 層記述を受け取る検証（読み取り専用）の入口。戻り値は `(loss, 予測クラス, logits)`。
///
/// Conv2d を含まない層列は [`super::evaluate_device_chain_loss`] と同じ本体へ委譲する。Conv2d を含む層列は
/// 損失が MSE（mean）で、`y` の形状が最終出力の形状と一致し、`want.classes` が偽のときだけ受理する
/// （CrossEntropy・予測クラスは出力が rank 2 でないため `InvalidArgument`）。Conv2d と Linear の混在・
/// 空バッチ・未対応の活性化は `Unsupported`、形状の不一致は `ShapeMismatch`。いずれもデバイス演算の発行前に
/// 拒否する。
pub fn evaluate_device_chain_layers<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<InnerEval, BackendError> {
    // LayerNorm・Embedding を含む列、または MHA と Linear の混在列は `dense_seq_eval`（イシュー #4492）。
    let has_mha = layers
        .iter()
        .any(|l| matches!(l, ResidentChainLayer::MultiheadAttention { .. }));
    let has_linear = layers
        .iter()
        .any(|l| matches!(l, ResidentChainLayer::Linear { .. }));
    let has_ln_or_emb = layers.iter().any(|l| {
        matches!(
            l,
            ResidentChainLayer::LayerNorm { .. } | ResidentChainLayer::Embedding { .. }
        )
    });
    if has_ln_or_emb || (has_mha && has_linear) {
        return super::dense_seq_eval::evaluate_dense_seq_chain(
            store, tape, x, y, layers, loss, want,
        );
    }
    if has_mha {
        return super::mha_eval::evaluate_mha_chain(store, tape, x, y, layers, loss, want);
    }
    let has_conv = layers
        .iter()
        .any(|l| matches!(l, ResidentChainLayer::Conv2d { .. }));
    if !has_conv {
        let steps: Vec<ChainStep<'_, 't>> = layers
            .iter()
            .filter_map(|l| match l {
                ResidentChainLayer::Linear { weight, bias, act } => Some((*weight, *bias, *act)),
                // MultiheadAttention を含む層列は上で `mha_eval` へ回している。
                ResidentChainLayer::Conv2d { .. }
                | ResidentChainLayer::MultiheadAttention { .. }
                | ResidentChainLayer::LayerNorm { .. }
                | ResidentChainLayer::Embedding { .. } => None,
            })
            .collect();
        return evaluate_device_chain_loss_inner(
            store,
            tape,
            x,
            y,
            &steps,
            loss,
            (want.classes, want.logits),
        );
    }
    check_eval_handles(store, tape, x, y)?;
    let plan = plan_conv_chain(store, tape, x, y, layers, loss, want)?;
    let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
    loop {
        match run_conv_chain(store, tape, x, y, &plan, want.logits) {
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

/// 検査済みの Conv2d 層（weight・bias の置き場と引数）。
struct ConvLayerPlan {
    w: (u64, usize),
    b: Option<(u64, usize)>,
    params: Conv2dParams,
    act: Activation,
}

fn invalid(msg: &str) -> BackendError {
    BackendError::InvalidArgument(format!("evaluate_device_chain_layers: {msg}"))
}

fn unsupported(msg: &str) -> BackendError {
    BackendError::Unsupported(format!("evaluate_device_chain_layers: {msg}"))
}

/// forward の前の静的検査（デバイス演算を 1 つも積まない）。層の並び・活性化・形状の連鎖・損失と目標の
/// 整合を確かめ、実行に必要な最小の情報だけを返す。
fn plan_conv_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<Vec<ConvLayerPlan>, BackendError> {
    if !matches!(loss, ResidentChainLoss::Mse) {
        return Err(invalid(
            "a Conv2d chain supports only MSE (CrossEntropy needs rank-2 logits; Flatten is #4493)",
        ));
    }
    if want.classes {
        return Err(invalid(
            "predicted classes need rank-2 logits, but a Conv2d chain outputs rank 4",
        ));
    }
    let mut plan = Vec::with_capacity(layers.len());
    for layer in layers {
        let ResidentChainLayer::Conv2d {
            weight,
            bias,
            params,
            act,
        } = layer
        else {
            return Err(unsupported(
                "mixing Conv2d with Linear is not supported (Conv2d -> Flatten -> Linear is #4493)",
            ));
        };
        if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
            return Err(BackendError::TapeMismatch);
        }
        if !matches!(act, Activation::None | Activation::Relu) {
            return Err(unsupported(&format!(
                "Conv2d supports only None/Relu activations, got {act:?}"
            )));
        }
        plan.push(ConvLayerPlan {
            w: (weight.store_id, weight.slot),
            b: bias.map(|b| (b.store_id, b.slot)),
            params: params.clone(),
            act: *act,
        });
    }
    if x.shape().first().copied().unwrap_or(0) == 0 {
        return Err(unsupported("an empty batch is not supported"));
    }
    let mut shape = x.shape().to_vec();
    for l in &plan {
        let w = store.checked_resident_buffer(l.w.0, l.w.1)?;
        let ws = w.shape();
        if ws.len() != 4 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: ws.len(),
            }));
        }
        if [ws[2], ws[3]] != l.params.kernel_size() {
            return Err(invalid("weight kernel size does not match Conv2dParams"));
        }
        let out = conv2d_out_shape(&shape, ws, &l.params).map_err(BackendError::ShapeMismatch)?;
        if let Some((sid, slot)) = l.b {
            let b = store.checked_resident_buffer(sid, slot)?;
            if b.shape() != [ws[0]] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![ws[0]],
                }));
            }
        }
        shape = out;
    }
    if shape.iter().product::<usize>() == 0 {
        return Err(unsupported("an empty output is not supported"));
    }
    if y.shape() != shape.as_slice() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: y.shape().to_vec(),
            rhs: shape,
        }));
    }
    Ok(plan)
}

/// 検査済みの層列を実行する（forward → MSE（mean）→ `download_many` 1 回 → 失敗トークンの再検査）。
/// 中間出力は encode 済みの GPU 作業が触れるため、最後の読み戻しと再検査が終わるまでローカルに持つ
/// （scratch 再利用・Graph capture は使わない）。
fn run_conv_chain(
    store: &DeviceParamStore,
    tape: &Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    plan: &[ConvLayerPlan],
    want_logits: bool,
) -> Result<(f32, Option<Tensor<f32>>), BackendError> {
    store.check_not_poisoned()?;
    let ops = tape.ops();
    let mem = ops
        .memory_ops()
        .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
    let mut outs = Vec::with_capacity(plan.len());
    for l in plan {
        let w = store.checked_resident_buffer(l.w.0, l.w.1)?;
        let b: Option<DeviceBufferView<'_>> = match l.b {
            Some((sid, slot)) => Some(store.checked_resident_buffer(sid, slot)?),
            None => None,
        };
        let src = outs.last().unwrap_or_else(|| x.buffer());
        let out =
            ops.conv2d_forward_device_tracked(src, w, b, &l.params, l.act, &store.failure_token)?;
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
