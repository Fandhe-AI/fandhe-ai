//! 常駐チェーンの Conv2d forward（検証・読み取り専用。イシュー #4380。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! - `ResidentChainLayer` は常駐チェーンの 1 層の記述（`Linear`・`Conv2d`・`MaxPool2d`・`Flatten`・
//!   `MultiheadAttention`・`LayerNorm`・`Embedding`）。LayerNorm・Embedding を含む列と MHA・Linear の混在列は `dense_seq_eval`
//!   （イシュー #4492）が担当する。既存の `ChainStep`
//!   タプル（`(weight, bias, act)`）は Linear 専用のまま変えない。
//! - `evaluate_device_chain_layers` は、層記述を受け取る検証入口（`optim::resident_train_chain` だけが
//!   公開し、facade は再エクスポートしない）。Conv2d を含まない層列は既存の
//!   [`super::evaluate_device_chain_loss`] と同じ本体へ委譲し、挙動（追加の割り当て・呼び出し順・出力）を
//!   変えない。Conv2d を含む層列は本ファイルの forward を通り、MultiheadAttention を含む層列は
//!   `mha_eval`（イシュー #4389。MHA だけの層列のみ受理）へ回す。
//! - Conv2d の部品は `BackendOps::conv2d_forward_device_tracked`（CPU・CUDA〈#4502〉・Metal〈#4513。実機 bit 比較は未検証〉
//!   が実装。ROCm は既定の `Unsupported`）。入出力はデバイスバッファのまま、ホストへ実体化しない。
//!
//! # 範囲（本 issue の線引き）
//! - 対応するのは forward と損失（MSE・mean。rank 2 で終わる列は CrossEntropy・予測クラスも。イシュー #4493）。
//!   層列は学習の `plan_conv_train_chain` と同じ範囲で、「Conv2d 始まりの Conv2d・MaxPool2d の並び」＋
//!   「Flatten（`(1, 3)`）1 回＋Linear の並び」だけ。Flatten なしの Conv2d→Linear・先頭の MaxPool2d・
//!   Flatten・Linear は `Unsupported`。最終出力が rank 4 の列の CrossEntropy・予測クラスは `InvalidArgument`。
//!   学習の入口（`train_step_device_chain*`）は本ファイルを通らない。
//! - 活性化は `None`・`Relu` のみ（それ以外は計算の前に `Unsupported`）。
//! - Conv2d forward・Pool の部品は CPU と CUDA が実装済み（CUDA は #4509 の実機で同一デバイス bit 一致。#4510 で `fit_on` を解放）。
//!   Metal は #4521、ROCm は既定の `Unsupported`。
//!
//! # 失敗の境界（A08）
//! 形状・活性化・損失の検査はすべてデバイス演算の発行前に済ませる。部品の `Unsupported` はそのまま返し、
//! ホストへ落とさない。forward は読み取り専用で、params・`step_count` を変えず、`Unsupported` では poison
//! しない。失敗トークンは最後の `download_many` の後に再検査する。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    Activation, BackendError, Conv2dParams, MseReduction, Pool2dParams, ShapeError, Tensor,
    conv2d_out_shape, flatten_out_shape, pool2d_out_shape,
};

use crate::optim::resident_input::ResidentInput;
use crate::tape::Tape;

use super::train_chain::{ResidentChainLoss, check_class_target_handle};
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
    /// `max_pool2d(x, params)`（`ceil_mode = false` 相当・勝者の索引は持たない。イシュー #4493）。入力は rank 4。
    /// Conv2d の直後（または MaxPool2d の連続の後）にだけ置ける。
    MaxPool2d { params: Pool2dParams },
    /// `flatten(x, start_dim, end_dim)`（イシュー #4493）。受けるのは `(1, 3)`（`[N, C, H, W]` → `[N, C·H·W]`）
    /// だけで、Conv・Pool 領域の直後に 1 回だけ置け、直後に Linear が要る。
    Flatten { start_dim: usize, end_dim: usize },
}

/// 検証入口が同じ `download_many` で一緒に読むもの（`classes` は予測クラス、`logits` は最終出力で観測専用）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentEvalWant {
    pub classes: bool,
    pub logits: bool,
}

/// 層記述を受け取る検証（読み取り専用）の入口。戻り値は `(loss, 予測クラス, logits)`。
///
/// Conv 系（Conv2d・MaxPool2d・Flatten）を含まない層列は [`super::evaluate_device_chain_loss`] と同じ本体へ
/// 委譲する。Conv 系を含む層列は「Conv2d 始まりの Conv2d・MaxPool2d の並び」＋「Flatten 1 回＋Linear の並び
/// （任意）」だけ受理する（学習の `plan_conv_train_chain` と同じ範囲）。最終出力が rank 4 の列は MSE のみ
/// （CrossEntropy・予測クラスは rank 2 でないため `InvalidArgument`）、rank 2（Linear 終わり）の列は
/// MSE・CrossEntropy・予測クラスを受ける。Flatten なしの Conv2d→Linear・先頭が Conv2d でない列・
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
    // Conv 系（Conv2d・MaxPool2d・Flatten）を 1 つでも含む列は必ず conv の計画へ送る。Conv2d の有無だけで
    // 振り分けると `[Flatten, Linear]` が Linear だけの列として黙って評価される（素通り。A04・A08）。
    let has_conv_family = layers.iter().any(|l| {
        matches!(
            l,
            ResidentChainLayer::Conv2d { .. }
                | ResidentChainLayer::MaxPool2d { .. }
                | ResidentChainLayer::Flatten { .. }
        )
    });
    if !has_conv_family {
        let steps: Vec<ChainStep<'_, 't>> = layers
            .iter()
            .map(|l| match l {
                ResidentChainLayer::Linear { weight, bias, act } => Ok((*weight, *bias, *act)),
                // 上の振り分けで到達しない。落とさず内部エラーにする。
                _ => Err(invalid("internal: non-Linear layer in a Linear-only chain")),
            })
            .collect::<Result<_, _>>()?;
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
        match run_conv_chain(store, tape, x, y, &plan, loss, want) {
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

type Slot = (u64, usize);

/// 検査済みの層（weight・bias の置き場と引数）。
enum ConvEvalOp {
    Conv {
        w: Slot,
        b: Option<Slot>,
        params: Conv2dParams,
        act: Activation,
    },
    MaxPool {
        params: Pool2dParams,
    },
    /// `flatten_before` が真なら直前の出力（rank 4）を `in_shape`（`[N, F]`）へ reshape してから読む。
    Linear {
        w: Slot,
        b: Option<Slot>,
        act: Activation,
        flatten_before: bool,
        in_shape: Vec<usize>,
    },
}

struct ConvEvalPlan {
    ops: Vec<ConvEvalOp>,
    rows: usize,
}

/// 位置の状態機械（学習側 `ChainPos` と同じ規則）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pos {
    Start,
    ConvRegion,
    AfterFlatten,
    LinearRegion,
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

/// forward の前の静的検査（デバイス演算を 1 つも積まない）。層の並び・活性化・形状の連鎖・損失と目標の
/// 整合を確かめ、実行に必要な最小の情報だけを返す。
///
/// 末尾の `Relu` は許す（eval では従来の Conv 列が許しており、その挙動を保つ）。
fn plan_conv_chain<'t>(
    store: &DeviceParamStore,
    tape: &'t Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    layers: &[ResidentChainLayer<'_, 't>],
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<ConvEvalPlan, BackendError> {
    let act_ok = |a: &Activation| matches!(a, Activation::None | Activation::Relu);
    // 構造（種別・並び・活性化・テープ）。形状は後で連鎖させる。
    let mut pos = Pos::Start;
    let mut ops: Vec<ConvEvalOp> = Vec::with_capacity(layers.len());
    for layer in layers {
        match layer {
            ResidentChainLayer::Conv2d {
                weight,
                bias,
                params,
                act,
            } => {
                if !matches!(pos, Pos::Start | Pos::ConvRegion) {
                    return Err(unsupported(
                        "a Conv2d layer cannot follow Flatten or Linear",
                    ));
                }
                if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                    return Err(BackendError::TapeMismatch);
                }
                if !act_ok(act) {
                    return Err(unsupported(&format!(
                        "Conv2d supports only None/Relu activations, got {act:?}"
                    )));
                }
                pos = Pos::ConvRegion;
                ops.push(ConvEvalOp::Conv {
                    w: (weight.store_id, weight.slot),
                    b: bias.map(|b| (b.store_id, b.slot)),
                    params: params.clone(),
                    act: *act,
                });
            }
            ResidentChainLayer::MaxPool2d { params } => {
                if pos != Pos::ConvRegion {
                    return Err(unsupported(
                        "MaxPool2d must follow a Conv2d/MaxPool2d layer (not first, not after Flatten)",
                    ));
                }
                ops.push(ConvEvalOp::MaxPool {
                    params: params.clone(),
                });
            }
            ResidentChainLayer::Flatten { start_dim, end_dim } => {
                if pos != Pos::ConvRegion {
                    return Err(unsupported(
                        "Flatten must directly follow a Conv2d/MaxPool2d layer and appear only once",
                    ));
                }
                if (*start_dim, *end_dim) != (1, 3) {
                    return Err(unsupported(&format!(
                        "Flatten supports only start_dim = 1 and end_dim = 3, got ({start_dim}, {end_dim})"
                    )));
                }
                pos = Pos::AfterFlatten;
            }
            ResidentChainLayer::Linear { weight, bias, act } => {
                if !matches!(pos, Pos::AfterFlatten | Pos::LinearRegion) {
                    return Err(unsupported(
                        "Linear after Conv2d/MaxPool2d needs a Flatten layer in between \
                         (Conv2d -> Flatten -> Linear), and a chain cannot start with Linear here",
                    ));
                }
                if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                    return Err(BackendError::TapeMismatch);
                }
                if !act_ok(act) {
                    return Err(unsupported(&format!(
                        "Linear after Flatten supports only None/Relu activations, got {act:?}"
                    )));
                }
                ops.push(ConvEvalOp::Linear {
                    w: (weight.store_id, weight.slot),
                    b: bias.map(|b| (b.store_id, b.slot)),
                    act: *act,
                    flatten_before: pos == Pos::AfterFlatten,
                    in_shape: Vec::new(),
                });
                pos = Pos::LinearRegion;
            }
            _ => {
                return Err(unsupported(
                    "mixing Conv2d/MaxPool2d/Flatten with LayerNorm/Embedding/MultiheadAttention \
                     is not supported",
                ));
            }
        }
    }
    match pos {
        Pos::Start => return Err(unsupported("a chain must start with a Conv2d layer")),
        Pos::AfterFlatten => {
            return Err(unsupported("Flatten must be followed by a Linear layer"));
        }
        _ => {}
    }
    let rows = x.shape().first().copied().unwrap_or(0);
    if rows == 0 {
        return Err(unsupported("an empty batch is not supported"));
    }
    let mut shape = x.shape().to_vec();
    for op in &mut ops {
        match op {
            ConvEvalOp::Conv { w, b, params, .. } => {
                let wv = store.checked_resident_buffer(w.0, w.1)?;
                let ws = wv.shape();
                if ws.len() != 4 {
                    return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                        expected: 4,
                        actual: ws.len(),
                    }));
                }
                if [ws[2], ws[3]] != params.kernel_size() {
                    return Err(invalid("weight kernel size does not match Conv2dParams"));
                }
                let out =
                    conv2d_out_shape(&shape, ws, params).map_err(BackendError::ShapeMismatch)?;
                if let Some((sid, slot)) = *b {
                    let bv = store.checked_resident_buffer(sid, slot)?;
                    if bv.shape() != [ws[0]] {
                        return Err(shape_mismatch(bv.shape(), vec![ws[0]]));
                    }
                }
                shape = out;
            }
            ConvEvalOp::MaxPool { params } => {
                let out = pool2d_out_shape(&shape, params).map_err(BackendError::ShapeMismatch)?;
                // Tape の `Var::max_pool2d` と同じ条件（`H·W <= i32::MAX`）。
                let hw = shape[2]
                    .checked_mul(shape[3])
                    .ok_or(BackendError::ShapeMismatch(
                        ShapeError::ElementCountOverflow,
                    ))?;
                if hw > i32::MAX as usize {
                    return Err(BackendError::ShapeMismatch(
                        ShapeError::IndexRangeOverflow { index: hw },
                    ));
                }
                shape = out;
            }
            ConvEvalOp::Linear {
                w,
                b,
                flatten_before,
                in_shape,
                ..
            } => {
                if *flatten_before {
                    shape = flatten_out_shape(&shape, 1, 3).map_err(BackendError::ShapeMismatch)?;
                }
                let wv = store.checked_resident_buffer(w.0, w.1)?;
                let (k, n) = match wv.shape() {
                    [k, n] => (*k, *n),
                    other => {
                        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                            expected: 2,
                            actual: other.len(),
                        }));
                    }
                };
                if shape.len() != 2 || shape[1] != k {
                    return Err(shape_mismatch(&shape, wv.shape().to_vec()));
                }
                if let Some((sid, slot)) = *b {
                    let bv = store.checked_resident_buffer(sid, slot)?;
                    if bv.shape() != [n] {
                        return Err(shape_mismatch(bv.shape(), vec![n]));
                    }
                }
                *in_shape = shape.clone();
                shape = vec![shape[0], n];
            }
        }
    }
    if shape.iter().product::<usize>() == 0 {
        return Err(unsupported("an empty output is not supported"));
    }
    // 損失・予測クラスと目標の整合（rank 4 の出力は MSE のみ。rank 2 は MSE・CE・予測クラス）。
    if shape.len() != 2 {
        if !matches!(loss, ResidentChainLoss::Mse) {
            return Err(invalid(
                "CrossEntropy needs rank-2 logits (end the chain with Flatten -> Linear)",
            ));
        }
        if want.classes {
            return Err(invalid(
                "predicted classes need rank-2 logits (end the chain with Flatten -> Linear)",
            ));
        }
    }
    match loss {
        ResidentChainLoss::Mse => {
            if y.embedding_ids().is_some() || y.class_targets().is_some() {
                return Err(invalid(
                    "MSE needs a raw resident target (ids or class-target handles are not accepted)",
                ));
            }
            if y.shape() != shape.as_slice() {
                return Err(shape_mismatch(y.shape(), shape));
            }
        }
        ResidentChainLoss::CrossEntropyMean => check_class_target_handle(rows, y, shape[1])?,
    }
    Ok(ConvEvalPlan { ops, rows })
}

/// 検査済みの層列を実行する（forward → 損失 → `download_many` 1 回〈loss → classes → logits〉→ 失敗トークンの
/// 再検査）。中間出力は encode 済みの GPU 作業が触れるため、最後の読み戻しと再検査が終わるまでローカルに持つ
/// （scratch 再利用・Graph capture は使わない）。
fn run_conv_chain(
    store: &DeviceParamStore,
    tape: &Tape,
    x: &ResidentInput,
    y: &ResidentInput,
    plan: &ConvEvalPlan,
    loss: ResidentChainLoss,
    want: ResidentEvalWant,
) -> Result<InnerEval, BackendError> {
    store.check_not_poisoned()?;
    let ops = tape.ops();
    let token = &store.failure_token;
    let mem = ops
        .memory_ops()
        .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
    let view = |s: Slot| store.checked_resident_buffer(s.0, s.1);
    let mut outs: Vec<DeviceBuffer<f32>> = Vec::with_capacity(plan.ops.len());
    for op in &plan.ops {
        let out = match op {
            ConvEvalOp::Conv { w, b, params, act } => {
                let bv: Option<DeviceBufferView<'_>> = b.map(view).transpose()?;
                let src = outs.last().unwrap_or_else(|| x.buffer());
                ops.conv2d_forward_device_tracked(src, view(*w)?, bv, params, *act, token)?
            }
            ConvEvalOp::MaxPool { params } => {
                let src = outs.last().unwrap_or_else(|| x.buffer());
                ops.max_pool2d_forward_device_tracked(src, params, token)?
            }
            ConvEvalOp::Linear {
                w,
                b,
                act,
                flatten_before,
                in_shape,
            } => {
                if *flatten_before && let Some(prev) = outs.last_mut() {
                    // metadata だけの reshape（データは動かない）。
                    prev.reshape_in_place(in_shape)?;
                }
                let bv: Option<DeviceBufferView<'_>> = b.map(view).transpose()?;
                let src = outs.last().unwrap_or_else(|| x.buffer());
                ops.linear_forward_device_tracked(src, view(*w)?, bv, *act, token)?
            }
        };
        outs.push(out);
    }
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
    let rows = plan.rows;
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
