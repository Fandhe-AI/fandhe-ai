//! 常駐学習チェーンの MultiheadAttention ノード（イシュー #4390・#4536・#4497・#4499。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 役割と呼び出し文脈
//! `train_chain::train_step_device_chain_nodes_once` が、`ResidentChainNode::MultiheadAttention` を含む
//! ノード列を受け取ったとき、事前検証（[`DeviceParamStore::plan_mha_train_chain`]）・encode・SGD 更新を
//! ここへ委ねる。MHA を含まない列（Linear・LayerNorm・Embedding・Conv2d だけ）の経路は一切変えない
//! （`train_chain.rs` 本体の確保再利用・Graph capture・活性化部品とは独立した専用経路）。部品は
//! `BackendOps::multihead_attention_{forward,backward}_device_tracked`（#4390）に加え、混在列では dense・conv
//! チェーンと同じ `linear_forward_device_tracked`・`gemm_fp32_strict_into_device_tracked`・
//! `gemm_resident_lhs_device_tracked`・`layer_norm_*_device_tracked`・`embedding_*_device_tracked`・
//! `relu_backward_mask_device_tracked`・`residual_add_device_tracked`。実装状況は CPU が全部品、CUDA は MHA（forward #4507・
//! backward #4579）・Linear・LayerNorm・Embedding・ReLU マスクを実装済みで `residual_add_device_tracked` だけが既定の
//! `Unsupported`（Residual を含む列は CUDA では書き込み前に `Unsupported` となり poison せず Tape へ戻る）、Metal は MHA
//! （#4518・#4519）を含む部品を持つ。ROCm は既定の `Unsupported`。CUDA の MHA 列の実機 parity は #4580
//! （`backend-cuda/tests/mha_train_chain_real_device.rs`）。CUDA の MHA backward は `B*L` が転置の grid.y 上限を超えると
//! `Unsupported` を返す。MHA が末尾なら書き込み前、後ろに Linear などがあれば書き込み後なので `KernelLaunchFailed` へ
//! 変換して poison する（下の失敗の境界のとおり）。
//! 入出力はデバイスバッファのまま、ホストへ実体化しない。
//!
//! # 範囲（本 issue の線引き）
//! - MHA を 1 つ以上含み、MHA・Linear・LayerNorm・Embedding・Residual・Flatten(1, 2)・Mean(1, false) で組んだ列。損失は MSE
//!   （mean）・更新は SGD（momentum・nesterov は `step()` と同じ前提条件）。CrossEntropy・Adam 系・Conv2d・
//!   MaxPool2d は `Unsupported`／`InvalidArgument`。
//! - **残差ノード（#4497）**: `Residual { start }` は `out[r] = in(start) + out[r-1]`（skip が左辺。Tape の
//!   `input.add(&block)` と同じ順）。これで `TransformerEncoderLayer` の内部合成（MHA → 残差 → LayerNorm →
//!   Linear(ReLU) → Linear → 残差 → LayerNorm、dropout = 0）を 7 ノード列として学習できる。計画の規則は dense
//!   チェーンと同じ（`i == 0`・`start >= i` は `InvalidArgument`、先頭 Embedding で `start == 0`・入れ子や重なり・
//!   直後が LayerNorm でも列末尾でもない残差は `Unsupported`、2 経路の幅の不一致は `ShapeMismatch`）で、**Flatten
//!   より後ろの残差は `Unsupported`**（ノードの添字と層の添字を一致させるため）。残差の view は明示 shape
//!   `[rows, 幅]` で作る（MHA の前後で所有バッファが rank 3 に付け替わっても、残差部品は rank 2 しか受けない）。
//!   backward は上流勾配の所在を添字（`Up`）で持ち、残差は部品を呼ばず `g_R` を控え、skip 元（`start >= 1`）で
//!   `g_R + d_input`（Tape の `accumulate` と同じオペランド順）へ合流する。MHA を先頭に持つブロックの skip 元に
//!   勾配が要る構成は、Tape の累積順 `((g_R + dv) + dk) + dq` とチェーンの `g_R + ((dv + dk) + dq)` で結合順が
//!   違い bit 一致しない（`backend-cpu/tests/transformer_encoder_train_chain_parity.rs` が REQ-2 で比べる）。
//! - **Mean ノード（#4499）**: `Mean { dim: 1, keepdim: false }`（`[B, L, D]` → `[B, D]`。ハンズオンの
//!   Embedding → TransformerEncoder → Mean → Linear の系列プーリング）。系列の領域で 1 回だけ置け（先頭・Flatten との
//!   同居・後ろの MHA／Residual は `Unsupported`）、直後は Linear・LayerNorm か列末尾。以降の行空間は `[B, 幅]`。
//!   部品は `mean_seq_{forward,backward}_device_tracked`（CPU のみ実装。Tape の `mean_dims` と bit 一致）。
//!   Mean の backward は勾配バッファへ書かない（パラメータなし）。
//! - 系列の領域は `[B, L, d]` を行優先の行空間 `[B*L, d]` として扱う（MHA の直前だけ `[B, L, E]` へ
//!   `reshape_in_place` で付け替える。データは動かない）。先頭は Embedding（ids `[B, L]`）・LayerNorm・MHA の
//!   rank 3 入力。Flatten(1, 2) は系列領域で 1 回だけ置け（直後に Linear か LayerNorm が要る・後ろに MHA は置けない）、
//!   行空間を `[B, L*d]` へ変える（metadata だけ。次の層の入力 shape として吸収する）。
//! - 全体を行優先で通す（BackendOps の部品・シグネチャは変えない）。Linear の dW は
//!   `gemm_fp32_strict_into_device_tracked(src, Transposed, g, RowMajor)`、dX は
//!   `gemm_resident_lhs_device_tracked(g, W, Transposed)` の行優先 `[rows, k]`（conv_train と同じ形）で、
//!   LayerNorm・Embedding・ReLU マスクの backward は `RowMajor` の勾配を受ける。Linear の活性化は
//!   `None`・`Relu` だけ（末尾の `Relu` は `allow_final_activation` に従う）。
//! - 中間バッファの step 間再利用・`_into` 版・Graph capture は使わない（毎 step 確保。最適化は後続）。
//!   新しい `PART_*`（能力ラッチ）は足さない。
//!
//! # 失敗の境界（A08）
//! - 検査（テープ一致・bias の all-or-none・形状・パラメータの被覆と重複・損失と optimizer の種別・
//!   Flatten の位置）はデバイス演算の発行前に済ませ、`self` を変えない。
//! - 最初の勾配書き込み（実際に `grad` へ書く部品の成功）より前の `Unsupported` はそのまま返し poison
//!   しない（facade の Tape 経路への全体フォールバック条件）。書き込み後の `Unsupported` は
//!   `KernelLaunchFailed` へ変換する（書き込み前と区別する。LayerNorm・Conv2d と同じ）。それ以外の失敗は
//!   poison する。encode 済みの GPU 処理が参照しうる中間バッファは `train_chain_hold` へ退避する。

use std::sync::atomic::Ordering;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    Activation, BackendOps, DeviceMatrixLayout, EmbeddingGradTarget, MhaBackwardGradOffsets,
    MhaForwardDeviceParams, MseReduction, SgdStepConfig, ShapeError, flatten_out_shape,
};

use crate::grad::mse_loss_scale;
use crate::optim::resident_input::{ResidentInput, TrainStepLoss};
use crate::tape::Tape;
use crate::var::Reduction;

use super::super::DeviceParamStore;
use super::super::train_chain_optim::ResidentChainOptimizer;
use super::{ChainLoss, ChainMode, EncodeFailure, ResidentChainNode, invalid};

/// 検査済みの MHA 1 層分の計画（q・k・v・out の store 内スロットと head 数）。
#[derive(Debug, Clone, Copy)]
struct MhaPlan {
    w: [usize; 4],
    b: Option<[usize; 4]>,
    num_heads: usize,
}

/// 層の種別ごとの計画（Flatten は計画上の層にせず、直後の層の `flatten_before` として吸収する）。
#[derive(Debug, Clone)]
enum MixOp {
    Mha(MhaPlan),
    Linear {
        w_slot: usize,
        b_slot: Option<usize>,
        act: Activation,
    },
    LayerNorm {
        w_slot: Option<usize>,
        b_slot: Option<usize>,
        eps: f32,
    },
    Embedding {
        w_slot: usize,
        num_embeddings: usize,
        dim: usize,
        padding_idx: Option<usize>,
    },
    /// 残差（#4497）。`out = in(start) + out[i-1]`。`start` はノード列の添字（Flatten より後ろの残差は
    /// 受けないので、層の添字と一致する）。部品の読み書きの shape は層の `in_shape`＝`out_shape`＝`[rows, 幅]`。
    Residual {
        start: usize,
    },
    /// 系列軸の平均（#4499。`[B, L, D]` → `[B, D]`）。計画上の 1 層として数える（Flatten と違い
    /// ノードの添字と層の添字は一致する）。以降の行空間は `[B, 幅]`。
    Mean,
}

/// backward の上流勾配の所在（添字で持つ。`dxs.last()` という暗黙の規約に頼らない。残差は上流勾配を
/// 控えて skip 元の反復で合流するため、「直前に積んだ dx」では引けない）。
#[derive(Debug, Clone, Copy)]
enum Up {
    /// MSE backward の dPred（最終ノードの出力勾配）。
    Dpred,
    /// `scratch.dxs` の添字（各ノードの d_input、または残差の合流バッファ）。
    Dx(usize),
}

/// 検証済みの 1 層分の計画。`in_shape`・`out_shape` は、その層の部品が入力・出力を読む／書くときの
/// 明示 shape（Embedding の入力は `[rows]`、MHA は `[B, L, E]`、それ以外は `[rows, 幅]`）。
#[derive(Debug, Clone)]
struct MixLayer {
    op: MixOp,
    /// 直前に Flatten(1, 2) があるか（入力の行空間が `[B*L, d]` から `[B, L*d]` へ変わる）。
    flatten_before: bool,
    in_shape: Vec<usize>,
    out_shape: Vec<usize>,
}

/// 事前検証の結果（層の計画と、損失の scale に使う y の要素数）。
struct MixPlan {
    layers: Vec<MixLayer>,
    y_numel: usize,
}

/// encode が生成した中間バッファ（層出力・dPred・層ごとの dx・ReLU マスク後の勾配）。成功・失敗とも store が
/// step の完了（次の step の確定）まで保持する（encode 済みの GPU 処理が参照しうるため。CPU では単なる所有）。
#[derive(Default)]
struct MhaScratch {
    outs: Vec<DeviceBuffer<f32>>,
    loss: Option<DeviceBuffer<f32>>,
    dpred: Option<DeviceBuffer<f32>>,
    dxs: Vec<DeviceBuffer<f32>>,
    gm: Vec<DeviceBuffer<f32>>,
}

impl MhaScratch {
    /// `(loss, 退避する全バッファ)`。
    fn into_parts(self) -> (Option<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>) {
        let mut hold = self.outs;
        hold.extend(self.dpred);
        hold.extend(self.dxs);
        hold.extend(self.gm);
        (self.loss, hold)
    }
}

fn unsupported(msg: &str) -> BackendError {
    BackendError::Unsupported(format!("DeviceParamStore::train_step_device_chain: {msg}"))
}

/// パラメータ slot の被覆を 1 回ずつ記録する（重複は weight tying として拒否、範囲外も拒否）。
fn mark_slots(
    seen: &mut [bool],
    slots: impl IntoIterator<Item = usize>,
) -> Result<(), BackendError> {
    for slot in slots {
        match seen.get_mut(slot) {
            Some(flag) if !*flag => *flag = true,
            Some(_) => {
                return Err(invalid(format!(
                    "parameter slot {slot} is used more than once (weight tying is unsupported)"
                )));
            }
            None => {
                return Err(invalid(format!("parameter slot {slot} is out of range")));
            }
        }
    }
    Ok(())
}

impl DeviceParamStore {
    /// encode より前の事前検証。`self` を変更しない。構造（種別・活性化・テープ・slot）を先に確かめ、
    /// 形状は入力 `x` から順に連鎖させる。
    fn plan_mha_train_chain<'t>(
        &self,
        tape: &Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<MixPlan, BackendError> {
        if mode.loss_kind != ChainLoss::Mse {
            return Err(invalid(
                "a MultiheadAttention chain supports only MSE (CrossEntropy needs rank-2 logits; the token-wise CE semantics is pending an owner decision, #4489 / #4537)"
                    .to_string(),
            ));
        }
        if !matches!(mode.optimizer, ResidentChainOptimizer::Sgd(_)) {
            return Err(invalid(
                "a MultiheadAttention chain supports only SGD updates".to_string(),
            ));
        }
        let last = nodes.len().saturating_sub(1);
        let mut layers: Vec<MixLayer> = Vec::with_capacity(nodes.len());
        let mut seen = vec![false; self.layout.len()];
        let mut flatten_seen = false;
        let mut flatten_pending = false;
        let mut mean_seen = false;
        let mut last_res: Option<usize> = None;
        for (i, node) in nodes.iter().enumerate() {
            let flatten_before = std::mem::take(&mut flatten_pending);
            if flatten_before
                && !matches!(
                    node,
                    ResidentChainNode::Linear { .. } | ResidentChainNode::LayerNorm { .. }
                )
            {
                return Err(unsupported(
                    "Flatten must be directly followed by a Linear or LayerNorm node",
                ));
            }
            let op = match node {
                ResidentChainNode::Flatten { start_dim, end_dim } => {
                    if i == 0 || flatten_seen || mean_seen {
                        return Err(unsupported(
                            "Flatten must follow a sequence node and appear only once (and not \
                             together with Mean)",
                        ));
                    }
                    if (*start_dim, *end_dim) != (1, 2) {
                        return Err(unsupported(&format!(
                            "Flatten after a MultiheadAttention chain supports only start_dim = 1 \
                             and end_dim = 2, got ({start_dim}, {end_dim})"
                        )));
                    }
                    flatten_seen = true;
                    flatten_pending = true;
                    continue;
                }
                ResidentChainNode::MultiheadAttention {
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
                    if flatten_seen || mean_seen {
                        return Err(unsupported(
                            "a MultiheadAttention node cannot follow Flatten or Mean",
                        ));
                    }
                    let ws = [*q_weight, *k_weight, *v_weight, *out_weight];
                    let bs = [*q_bias, *k_bias, *v_bias, *out_bias];
                    if ws.iter().any(|w| w.tape_id != tape.id)
                        || bs.iter().flatten().any(|b| b.tape_id != tape.id)
                    {
                        return Err(BackendError::TapeMismatch);
                    }
                    if bs.iter().any(Option::is_some) != bs.iter().all(Option::is_some) {
                        return Err(invalid(
                            "biases must be all present or all absent".to_string(),
                        ));
                    }
                    // store_id とスロット範囲の検査（別 store のリーフ・範囲外は型付きエラー）。
                    for w in ws {
                        self.checked_resident_buffer(w.store_id, w.slot)?;
                    }
                    for b in bs.iter().flatten() {
                        self.checked_resident_buffer(b.store_id, b.slot)?;
                    }
                    let w = ws.map(|l| l.slot);
                    let b = bs[0].map(|_| bs.map(|l| l.map_or(0, |l| l.slot)));
                    mark_slots(&mut seen, w.into_iter().chain(b.into_iter().flatten()))?;
                    MixOp::Mha(MhaPlan {
                        w,
                        b,
                        num_heads: *num_heads,
                    })
                }
                ResidentChainNode::Linear { weight, bias, act } => {
                    if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                        return Err(BackendError::TapeMismatch);
                    }
                    self.checked_resident_buffer(weight.store_id, weight.slot)?;
                    if let Some(b) = bias {
                        self.checked_resident_buffer(b.store_id, b.slot)?;
                    }
                    let act_ok = match act {
                        Activation::None => true,
                        Activation::Relu => i != last || allow_final_activation,
                        _ => false,
                    };
                    if !act_ok {
                        return Err(unsupported(&format!(
                            "Linear layer {i} activation {act:?} is unsupported in a \
                             MultiheadAttention chain (None or Relu only; a final Relu needs an \
                             entry that allows final activations)"
                        )));
                    }
                    mark_slots(
                        &mut seen,
                        std::iter::once(weight.slot).chain(bias.map(|b| b.slot)),
                    )?;
                    MixOp::Linear {
                        w_slot: weight.slot,
                        b_slot: bias.map(|b| b.slot),
                        act: *act,
                    }
                }
                ResidentChainNode::LayerNorm { weight, bias, eps } => {
                    for leaf in [weight, bias].into_iter().flatten() {
                        if leaf.tape_id != tape.id {
                            return Err(BackendError::TapeMismatch);
                        }
                        self.checked_resident_buffer(leaf.store_id, leaf.slot)?;
                    }
                    if !eps.is_finite() || *eps < 0.0 {
                        return Err(invalid(format!(
                            "layer {i}: LayerNorm eps must be finite and non-negative, got {eps}"
                        )));
                    }
                    mark_slots(
                        &mut seen,
                        weight
                            .map(|l| l.slot)
                            .into_iter()
                            .chain(bias.map(|l| l.slot)),
                    )?;
                    MixOp::LayerNorm {
                        w_slot: weight.map(|l| l.slot),
                        b_slot: bias.map(|l| l.slot),
                        eps: *eps,
                    }
                }
                ResidentChainNode::Embedding {
                    weight,
                    padding_idx,
                } => {
                    // 入力が ids のため先頭にだけ置ける（構造上の未対応。書き込み前の純粋な検査）。
                    if i != 0 {
                        return Err(unsupported(&format!(
                            "layer {i}: Embedding is supported only as the first node (its input \
                             is ids)"
                        )));
                    }
                    if weight.tape_id != tape.id {
                        return Err(BackendError::TapeMismatch);
                    }
                    let w = self.checked_resident_buffer(weight.store_id, weight.slot)?;
                    let (v, d) = match w.shape() {
                        [v, d] => (*v, *d),
                        other => {
                            return Err(invalid(format!(
                                "layer {i}: Embedding weight must be rank 2, got shape {other:?}"
                            )));
                        }
                    };
                    if let Some(p) = padding_idx
                        && *p >= v
                    {
                        return Err(invalid(format!(
                            "layer {i}: Embedding padding_idx {p} is outside [0, {v})"
                        )));
                    }
                    if v == 0 || d == 0 {
                        return Err(unsupported(
                            "Embedding with zero rows or zero width is unsupported",
                        ));
                    }
                    mark_slots(&mut seen, std::iter::once(weight.slot))?;
                    MixOp::Embedding {
                        w_slot: weight.slot,
                        num_embeddings: v,
                        dim: d,
                        padding_idx: *padding_idx,
                    }
                }
                ResidentChainNode::Residual { start } => {
                    // 残差（#4497）。規則は dense チェーン（`train_chain.rs`）と同じ順・同じエラー種別。
                    // 検査はすべてデバイス演算の発行前・`self` 不変。
                    if flatten_seen || mean_seen {
                        return Err(unsupported(
                            "a Residual after Flatten or Mean is unsupported in a \
                             MultiheadAttention chain",
                        ));
                    }
                    if i == 0 {
                        return Err(invalid(
                            "layer 0: Residual needs a preceding node (it adds the block output to \
                             its skip input)"
                                .to_string(),
                        ));
                    }
                    if *start >= i {
                        return Err(invalid(format!(
                            "layer {i}: Residual start {start} must be smaller than its own position \
                             (the block would be empty)"
                        )));
                    }
                    if *start == 0 && matches!(layers[0].op, MixOp::Embedding { .. }) {
                        return Err(unsupported(&format!(
                            "layer {i}: a Residual whose skip input is the chain input is \
                             unsupported when the first node is an Embedding (the input is ids)"
                        )));
                    }
                    if let Some(p) = last_res
                        && *start <= p
                    {
                        return Err(unsupported(&format!(
                            "layer {i}: Residual start {start} must be greater than the previous \
                             Residual's position {p} (nested, overlapping or shared skip sources \
                             are unsupported)"
                        )));
                    }
                    if !matches!(
                        nodes.get(i + 1),
                        None | Some(ResidentChainNode::LayerNorm { .. })
                    ) {
                        return Err(unsupported(&format!(
                            "layer {i}: a Residual must be followed by a LayerNorm or end the chain"
                        )));
                    }
                    last_res = Some(i);
                    MixOp::Residual { start: *start }
                }
                ResidentChainNode::Mean { dim, keepdim } => {
                    // 系列軸の平均（#4499）。`dim == 1 && !keepdim` だけを受け、先頭には置けず（系列の入力が
                    // 要る）、列内で 1 回だけ・Flatten とは同居させない。後ろに MHA・Residual は置けない
                    // （各腕が `mean_seen` で拒否する）。検査はすべて書き込み前。
                    if i == 0 {
                        return Err(unsupported("Mean cannot be the first node"));
                    }
                    if (*dim, *keepdim) != (1, false) {
                        return Err(unsupported(&format!(
                            "Mean in a MultiheadAttention chain supports only dim = 1 and \
                             keepdim = false, got ({dim}, {keepdim})"
                        )));
                    }
                    if mean_seen || flatten_seen {
                        return Err(unsupported(
                            "Mean must appear only once and not together with Flatten",
                        ));
                    }
                    mean_seen = true;
                    MixOp::Mean
                }
                // Conv2d・MaxPool2d（と将来の追加ノード）は MHA 列の対象外。
                _ => {
                    return Err(unsupported(
                        "a MultiheadAttention chain supports only MultiheadAttention, Linear, \
                         LayerNorm, Embedding, Residual, Mean and Flatten(1, 2) nodes",
                    ));
                }
            };
            layers.push(MixLayer {
                op,
                flatten_before,
                in_shape: Vec::new(),
                out_shape: Vec::new(),
            });
        }
        if flatten_pending {
            return Err(unsupported(
                "Flatten must be followed by a Linear or LayerNorm node",
            ));
        }
        if layers.is_empty() {
            return Err(invalid("steps must not be empty".to_string()));
        }
        if seen.iter().any(|s| !s) {
            return Err(unsupported(
                "steps do not cover every parameter of the store (the gradient workspace would \
                 keep stale values)",
            ));
        }

        // 入力の形状（先頭ノードで決まる）。Embedding は ids `[B, L]`、LayerNorm・MHA は rank 3 `[B, L, d]`。
        // rank 2 の Linear 先頭は MHA（rank 3 の入力）へ届かないので受けない。
        let xs = x.shape();
        let rank_err = |expected: usize| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected,
                actual: xs.len(),
            })
        };
        let mut width = 0usize;
        match &layers[0].op {
            MixOp::Embedding { num_embeddings, .. } => {
                // 生の f32 入力・CE 目標ハンドル・別の語彙数で検証したハンドルは、部品へ届く前に拒否する
                // （dense チェーンの Embedding 先頭と同じ判定。A03/A08）。
                match (x.embedding_ids(), x.class_targets()) {
                    (Some(v), None) if v == *num_embeddings => {}
                    (Some(v), None) => {
                        return Err(invalid(format!(
                            "embedding ids were validated for {v} rows but the weight has \
                             {num_embeddings}"
                        )));
                    }
                    _ => {
                        return Err(invalid(
                            "Embedding needs ids uploaded by upload_embedding_ids_seq (a raw \
                             resident input or class targets are not accepted)"
                                .to_string(),
                        ));
                    }
                }
                if xs.len() != 2 {
                    return Err(rank_err(2));
                }
            }
            MixOp::LayerNorm { .. } | MixOp::Mha(_) => {
                if xs.len() != 3 {
                    return Err(rank_err(3));
                }
                width = xs[2];
            }
            MixOp::Residual { .. } | MixOp::Mean => {
                return Err(invalid(
                    "a Residual or Mean cannot be the first node (internal error)".to_string(),
                ));
            }
            MixOp::Linear { .. } => {
                // rank 3 の入力は 2 次元しか受けない Linear へ届かない（#4491 と同じ InvalidArgument）。
                if xs.len() == 3 {
                    return Err(invalid(
                        "a Linear node cannot take a rank-3 input (use [B, L] ids, a LayerNorm or a \
                         MultiheadAttention node first)"
                            .to_string(),
                    ));
                }
                return Err(rank_err(3));
            }
        }
        if xs.contains(&0) {
            return Err(unsupported("an empty batch or sequence is not supported"));
        }
        // x の要素数・行数（B*L）が usize に収まること（部品も検査し直すが、書き込み前に拒否する）。
        xs.iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        let (b, l) = (xs[0], xs[1]);
        let x_width = width;
        let mut rows = b * l;
        let mut flattened = false;
        let mut meaned = false;
        // 各層の出力幅（残差の skip 側の幅の照合に使う。残差より前に Flatten はないので添字は層と一致）。
        let mut widths: Vec<usize> = Vec::with_capacity(layers.len());
        for layer in &mut layers {
            if layer.flatten_before {
                // Tape の `Var::flatten` と同じ `flatten_out_shape`（判定の迂回経路を作らない）。
                let f =
                    flatten_out_shape(&[b, l, width], 1, 2).map_err(BackendError::ShapeMismatch)?;
                rows = f[0];
                width = f[1];
                flattened = true;
            }
            let layout_shape = |slot: usize| self.layout[slot].shape.as_slice();
            match &layer.op {
                MixOp::Embedding { dim, .. } => {
                    layer.in_shape = vec![rows];
                    layer.out_shape = vec![rows, *dim];
                    width = *dim;
                }
                MixOp::LayerNorm { w_slot, b_slot, .. } => {
                    if width == 0 {
                        return Err(unsupported(
                            "zero-width LayerNorm (hidden == 0) is unsupported",
                        ));
                    }
                    for slot in [w_slot, b_slot].into_iter().flatten() {
                        if layout_shape(*slot) != [width] {
                            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                                lhs: layout_shape(*slot).to_vec(),
                                rhs: vec![width],
                            }));
                        }
                    }
                    layer.in_shape = vec![rows, width];
                    layer.out_shape = vec![rows, width];
                }
                MixOp::Linear { w_slot, b_slot, .. } => {
                    let (k, n) = match layout_shape(*w_slot) {
                        [k, n] => (*k, *n),
                        other => {
                            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                                expected: 2,
                                actual: other.len(),
                            }));
                        }
                    };
                    if k == 0 || n == 0 {
                        // 幅 0 は後段の encode で `InvalidArgument` となり store を poison するため、
                        // encode へ入る前に型付きエラーで拒否する。
                        return Err(unsupported(
                            "zero-width Linear (k == 0 or n == 0) is unsupported",
                        ));
                    }
                    if k != width {
                        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                            lhs: vec![rows, width],
                            rhs: layout_shape(*w_slot).to_vec(),
                        }));
                    }
                    if let Some(s) = b_slot
                        && layout_shape(*s) != [n]
                    {
                        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                            lhs: layout_shape(*s).to_vec(),
                            rhs: vec![n],
                        }));
                    }
                    layer.in_shape = vec![rows, k];
                    layer.out_shape = vec![rows, n];
                    width = n;
                }
                MixOp::Mean => {
                    // `[B, L, D]` → `[B, D]`。以降の行空間は `[B, 幅]`（Flatten と同居しないので
                    // 直前の行空間は `[B*L, 幅]`）。
                    if width == 0 {
                        return Err(unsupported("zero-width Mean (D == 0) is unsupported"));
                    }
                    layer.in_shape = vec![b, l, width];
                    layer.out_shape = vec![b, width];
                    rows = b;
                    meaned = true;
                }
                MixOp::Residual { start } => {
                    // skip 側の幅: `start == 0` は x の最終軸、それ以外は層 `start-1` の出力幅。
                    let skip_w = if *start == 0 {
                        x_width
                    } else {
                        widths.get(*start - 1).copied().ok_or_else(|| {
                            invalid("Residual start is out of range (internal error)".to_string())
                        })?
                    };
                    if skip_w != width {
                        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                            lhs: vec![skip_w],
                            rhs: vec![width],
                        }));
                    }
                    layer.in_shape = vec![rows, width];
                    layer.out_shape = vec![rows, width];
                }
                MixOp::Mha(p) => {
                    let e = width;
                    if e == 0 || p.num_heads == 0 || !e.is_multiple_of(p.num_heads) {
                        return Err(invalid(
                            "embed_dim must be a positive multiple of num_heads".to_string(),
                        ));
                    }
                    [b, p.num_heads, l, l]
                        .iter()
                        .try_fold(1usize, |a, &d| a.checked_mul(d))
                        .ok_or(BackendError::ShapeMismatch(
                            ShapeError::ElementCountOverflow,
                        ))?;
                    for &slot in &p.w {
                        if layout_shape(slot) != [e, e] {
                            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                                lhs: layout_shape(slot).to_vec(),
                                rhs: vec![e, e],
                            }));
                        }
                    }
                    for &slot in p.b.iter().flatten() {
                        if layout_shape(slot) != [e] {
                            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                                lhs: layout_shape(slot).to_vec(),
                                rhs: vec![e],
                            }));
                        }
                    }
                    layer.in_shape = vec![b, l, e];
                    layer.out_shape = vec![b, l, e];
                }
            }
            widths.push(width);
        }
        // 最終出力の shape。系列の領域のまま終わるなら `[B, L, n]`（行空間ではなく y と同じ rank 3）、
        // Flatten・Mean 後なら `[B, n]`。
        let final_shape = if flattened || meaned {
            vec![b, width]
        } else {
            vec![b, l, width]
        };
        if y.shape() != final_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: y.shape().to_vec(),
                rhs: final_shape,
            }));
        }
        // MSE（mean）の scale は y の全要素数で割る。
        let y_numel: usize = y.shape().iter().product();
        if y_numel == 0 {
            return Err(unsupported(
                "an empty batch, sequence or output is not supported",
            ));
        }
        Ok(MixPlan { layers, y_numel })
    }

    /// `ResidentChainNode::MultiheadAttention` を含むノード列の 1 回分（待機・再試行なし）。
    /// forward → MSE（mean）→ MSE backward → 最終層から逆順の backward → SGD の順に encode する。
    pub(super) fn train_step_mha_chain_once<'t>(
        &mut self,
        tape: &'t Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        mode: ChainMode<'_>,
        allow_final_activation: bool,
    ) -> Result<TrainStepLoss, BackendError> {
        self.precheck_train_chain_common(tape, x, y, mode)?;
        let plan = self.plan_mha_train_chain(tape, x, y, nodes, mode, allow_final_activation)?;
        let ResidentChainOptimizer::Sgd(config) = mode.optimizer else {
            return Err(invalid(
                "a MultiheadAttention chain supports only SGD updates".to_string(),
            ));
        };
        // groups ありはチェーン非対応（最初の確保・書き込みより前に `Unsupported`。facade の Tape 経路へ
        // 全体フォールバックしてそこで group が効く。#3837）。
        if self.has_slot_groups() {
            return Err(unsupported(
                "param groups are not supported on the chain path",
            ));
        }
        let use_momentum = config.momentum != 0.0;
        let is_first_step = !self.sgd_used;
        let ops = tape.ops();
        let mem = ops
            .memory_ops()
            .ok_or_else(|| unsupported("backend does not implement MemoryOps"))?;
        let scale = mse_loss_scale(1.0, plan.y_numel, Reduction::Mean);
        let layers = plan.layers;
        // MHA 層の定数データ（CUDA の `1/sqrt(Dh)`）を、最初の確保・書き込み・起動より前（step の外）で用意する
        // （#4507。冪等。step 中の転送を作らない。失敗は何も書く前なので store は変わらない）。
        for l in &layers {
            if let MixOp::Mha(p) = &l.op {
                ops.prepare_multihead_attention_device(&l.in_shape, p.num_heads)?;
            }
        }

        // 勾配バッファを先に確保し、そのあとで velocity を確定する（新規確保した velocity は、poison せず
        // 戻る失敗経路で `None` へ戻す。残すと `sgd_used == false` のまま velocity だけ在り、次回以降の
        // momentum 構成検査が「途中変更」と誤判定してストアが固着する）。
        let mut grad = match self.train_chain_grad.take() {
            Some(g) if g.shape() == [self.total_numel] => g,
            _ => mem.alloc_zeroed(&[self.total_numel])?,
        };
        let velocity_is_new = use_momentum && self.velocity.is_none();
        if velocity_is_new {
            match mem.alloc_zeroed(&[self.total_numel]) {
                Ok(v) => self.velocity = Some(v),
                Err(e) => {
                    self.train_chain_grad = Some(grad);
                    return Err(e);
                }
            }
        }
        // 非 capture チェーンの実行区間を、同じ ordinal の別スレッド capture と排他する（#3596）。関数を
        // 抜けるまで保持する（RAII）。取得は書き込み前なので、一過性の衝突・未対応は何も変えずに返す。
        let _chain_scope = match ops.begin_device_chain_scope() {
            Ok(scope) => scope,
            Err(e) => {
                self.train_chain_grad = Some(grad);
                if matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                ) {
                    if velocity_is_new {
                        self.velocity = None;
                    }
                } else {
                    self.poisoned.store(true, Ordering::SeqCst);
                }
                return Err(e);
            }
        };

        // 直前の loss バッファは捨てずに退避する（managed 配置では drop がイベント完了待ちを伴いうる）。
        // 古い `TrainStepLoss` ハンドルは世代を進めて失効させる（loss バッファを差し替える step の契約）。
        let mut hold: Vec<DeviceBuffer<f32>> = Vec::new();
        if let Some(old) = self.train_chain_loss.take() {
            hold.push(old);
            self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        }
        let mut scratch = MhaScratch::default();
        let encoded = self.encode_mha_chain(ops, (x, y), &layers, &mut grad, scale, &mut scratch);
        self.train_chain_grad = Some(grad);
        if let Err((e, written)) = encoded {
            let (loss, bufs) = scratch.into_parts();
            hold.extend(loss);
            hold.extend(bufs);
            self.train_chain_hold = hold;
            // 書き込み前の `Unsupported`・一時的な capture 衝突だけが「何も変わっていない」ことを保証できる。
            let unchanged = !written
                && matches!(
                    e,
                    BackendError::Unsupported(_)
                        | BackendError::DeviceContextCaptureInProgress { .. }
                );
            if !unchanged {
                self.poisoned.store(true, Ordering::SeqCst);
            } else if velocity_is_new {
                self.velocity = None;
            }
            // 勾配書き込み後の `Unsupported` は実行途中の失敗（store は poison 済み）であり、書き込み前の
            // `Unsupported`（Tape 経路への全体フォールバック条件）と区別するため `KernelLaunchFailed` へ変換する。
            if written && let BackendError::Unsupported(msg) = &e {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "DeviceParamStore::train_step_device_chain: a chain component \
                     reported Unsupported after the gradient write (not a pre-write Unsupported; \
                     do not fall back): {msg}"
                )));
            }
            return Err(e);
        }
        let (loss_opt, bufs) = scratch.into_parts();
        hold.extend(bufs);
        let Some(loss) = loss_opt else {
            self.train_chain_hold = hold;
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(invalid(
                "loss buffer is missing (internal error)".to_string(),
            ));
        };

        // `train_chain_grad` は直前に `Some` を入れたため常に在る。None は内部矛盾として拒否する。
        let grad_ref = self
            .train_chain_grad
            .as_ref()
            .ok_or_else(|| invalid("gradient workspace is missing (internal error)".to_string()))?;
        let step_config = SgdStepConfig {
            lr: config.lr,
            momentum: config.momentum,
            dampening: config.dampening,
            weight_decay: config.weight_decay,
            nesterov: config.nesterov,
            is_first_step,
        };
        let velocity_ref = if use_momentum {
            self.velocity.as_mut()
        } else {
            None
        };
        if let Err(e) = ops.sgd_step_device_tracked(
            &mut self.params,
            grad_ref,
            velocity_ref,
            &step_config,
            &self.failure_token,
        ) {
            // `step()` と同じ: capture 競合は params 未変更の一過性エラーで poison しない。encode 済みの
            // GPU 処理が実行中でありうるため、中間バッファ・loss は解放せず退避する。
            hold.push(loss);
            self.train_chain_hold = hold;
            if !matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                self.poisoned.store(true, Ordering::SeqCst);
            } else if velocity_is_new {
                self.velocity = None;
            }
            // 勾配ワークスペースは書き込み済みのため、`Unsupported` をそのまま返すと書き込み前の
            // `Unsupported` と区別できない。実行時エラーへ変換する。
            if let BackendError::Unsupported(msg) = &e {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "DeviceParamStore::train_step_device_chain: SGD update is unsupported after \
                     the gradient write (not a pre-write Unsupported; do not fall back): {msg}"
                )));
            }
            return Err(e);
        }
        self.sgd_used = true;
        self.step_count += 1;
        self.train_chain_generation = self.train_chain_generation.wrapping_add(1);
        // この step の勾配ワークスペースは更新に使われた（`read_train_chain_grads` が返してよい）。
        self.train_chain_grad_fresh = true;
        self.train_chain_loss = Some(loss);
        self.train_chain_host_loss = None;
        self.train_chain_hold = hold;
        Ok(TrainStepLoss::new(
            self.store_id,
            self.train_chain_generation,
        ))
    }

    /// forward → MSE → MSE backward → 逆順の backward を積む。`Err((e, written))` の `written` は
    /// 勾配バッファへ 1 回以上書いたか（部品は all-or-nothing なので、実際に `grad` へ書く部品〈MHA backward・
    /// Linear の dW・γ／β を持つ LayerNorm backward・Embedding backward〉の成功の後だけ真）。
    ///
    /// 全体を行優先で通す。buffer を取る部品（Linear forward・MHA・損失）へ渡す直前に、所有している中間
    /// バッファを `reshape_in_place`（metadata のみ）でその部品が読む shape へ付け替える。view を取る部品は
    /// 明示 shape の view で読む。借用している入力 `x` は付け替えず、先頭ノードの入力は view で渡す。
    fn encode_mha_chain(
        &self,
        ops: &dyn BackendOps,
        (x, y): (&ResidentInput, &ResidentInput),
        layers: &[MixLayer],
        grad: &mut DeviceBuffer<f32>,
        scale: f32,
        scratch: &mut MhaScratch,
    ) -> Result<(), EncodeFailure> {
        let token = &self.failure_token;
        let mut written = false;
        let x_buf = x.buffer();
        let y_buf = y.buffer();
        let n_layers = layers.len();
        let slot_view = |slot: usize| -> Result<DeviceBufferView<'_>, BackendError> {
            self.checked_resident_buffer(self.store_id, slot)
        };
        let opt_view = |slot: Option<usize>| -> Result<Option<DeviceBufferView<'_>>, BackendError> {
            slot.map(slot_view).transpose()
        };
        // MHA のパラメータのビュー（forward・backward で共有）と、勾配バッファ内の offset。
        let views = |p: &MhaPlan| -> Result<MhaForwardDeviceParams<'_>, BackendError> {
            let bias = |i: usize| -> Result<Option<DeviceBufferView<'_>>, BackendError> {
                p.b.map(|b| slot_view(b[i])).transpose()
            };
            Ok(MhaForwardDeviceParams {
                q_weight: slot_view(p.w[0])?,
                q_bias: bias(0)?,
                k_weight: slot_view(p.w[1])?,
                k_bias: bias(1)?,
                v_weight: slot_view(p.w[2])?,
                v_bias: bias(2)?,
                out_weight: slot_view(p.w[3])?,
                out_bias: bias(3)?,
                num_heads: p.num_heads,
            })
        };
        let offsets = |p: &MhaPlan| -> MhaBackwardGradOffsets {
            let off = |slot: usize| self.layout[slot].offset;
            let boff = |i: usize| p.b.map(|b| off(b[i]));
            MhaBackwardGradOffsets {
                q_weight: off(p.w[0]),
                q_bias: boff(0),
                k_weight: off(p.w[1]),
                k_bias: boff(1),
                v_weight: off(p.w[2]),
                v_bias: boff(2),
                out_weight: off(p.w[3]),
                out_bias: boff(3),
            }
        };
        let missing = |what: &str, written: bool| {
            (
                invalid(format!("{what} is missing (internal error)")),
                written,
            )
        };

        // forward（層ごとに確保。出力はマスク元・次層の dW 入力として全部保持する）。
        scratch.outs.reserve(n_layers);
        for (i, l) in layers.iter().enumerate() {
            let out = match &l.op {
                MixOp::Embedding { w_slot, .. } => {
                    let ids =
                        DeviceBufferView::new(x_buf, 0, &l.in_shape).map_err(|e| (e, written))?;
                    let w = slot_view(*w_slot).map_err(|e| (e, written))?;
                    ops.embedding_forward_device_tracked(ids, w, token)
                }
                MixOp::LayerNorm {
                    w_slot,
                    b_slot,
                    eps,
                } => {
                    let wv = opt_view(*w_slot).map_err(|e| (e, written))?;
                    let bv = opt_view(*b_slot).map_err(|e| (e, written))?;
                    let src_buf = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    let src =
                        DeviceBufferView::new(src_buf, 0, &l.in_shape).map_err(|e| (e, written))?;
                    ops.layer_norm_forward_device_tracked(src, wv, bv, *eps, token)
                }
                MixOp::Linear {
                    w_slot,
                    b_slot,
                    act,
                } => {
                    // 計画段階で先頭は Linear にならない（rank 3 入力を受けない）ので `i >= 1`。
                    let Some(prev) = i.checked_sub(1) else {
                        return Err(missing("the Linear input buffer", written));
                    };
                    scratch.outs[prev]
                        .reshape_in_place(&l.in_shape)
                        .map_err(|e| (e, written))?;
                    let w = slot_view(*w_slot).map_err(|e| (e, written))?;
                    let b = opt_view(*b_slot).map_err(|e| (e, written))?;
                    // dense チェーンと同じ部品・同じ引数（`None`・`Relu` は epilogue 融合）。
                    ops.linear_forward_device_tracked(&scratch.outs[prev], w, b, *act, token)
                }
                MixOp::Mha(p) => {
                    if i > 0 {
                        scratch.outs[i - 1]
                            .reshape_in_place(&l.in_shape)
                            .map_err(|e| (e, written))?;
                    }
                    let params = views(p).map_err(|e| (e, written))?;
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    ops.multihead_attention_forward_device_tracked(src, &params, token)
                }
                MixOp::Mean => {
                    // 系列平均（#4499）。入力は直前の出力を明示 shape `[B, L, D]` の view で読む
                    // （所有バッファの shape は付け替えない）。出力は新規の `[B, D]`。
                    let Some(prev) = i.checked_sub(1) else {
                        return Err(missing("the Mean input buffer", written));
                    };
                    let src = DeviceBufferView::new(&scratch.outs[prev], 0, &l.in_shape)
                        .map_err(|e| (e, written))?;
                    ops.mean_seq_forward_device_tracked(src, token)
                }
                MixOp::Residual { start } => {
                    // 残差（#4497）。`out = in(start) + out[i-1]`（skip が左辺。Tape の `input.add(&block)` と
                    // 同じ順）。両オペランドは明示 shape `[rows, 幅]` の view で読む（MHA の前後で所有
                    // バッファが rank 3 へ付け替わっていても、残差部品は rank 2 しか受けないため）。
                    let (Some(prev), skip) = (
                        i.checked_sub(1),
                        if *start == 0 {
                            Some(x_buf)
                        } else {
                            scratch.outs.get(*start - 1)
                        },
                    ) else {
                        return Err(missing("the Residual input buffer", written));
                    };
                    let Some(skip) = skip else {
                        return Err(missing("the Residual skip buffer", written));
                    };
                    let skip_view =
                        DeviceBufferView::new(skip, 0, &l.in_shape).map_err(|e| (e, written))?;
                    let blk_view = DeviceBufferView::new(&scratch.outs[prev], 0, &l.in_shape)
                        .map_err(|e| (e, written))?;
                    let rm = DeviceMatrixLayout::RowMajor;
                    ops.residual_add_device_tracked(skip_view, rm, blk_view, rm, token)
                }
            }
            .map_err(|e| (e, written))?;
            scratch.outs.push(out);
        }

        // 損失と dPred（MSE・mean）。pred は y の shape（系列なら `[B, L, n]`・Flatten 後なら `[B, n]`）へ
        // 付け替えて、shape 完全一致を要求する損失部品へ渡す。
        scratch.outs[n_layers - 1]
            .reshape_in_place(y.shape())
            .map_err(|e| (e, written))?;
        let pred = &scratch.outs[n_layers - 1];
        scratch.loss = Some(
            ops.mse_loss_device_tracked(pred, y_buf, MseReduction::Mean, token)
                .map_err(|e| (e, written))?,
        );
        scratch.dpred = Some(
            ops.mse_loss_backward_device_tracked(pred, y_buf, scale, token)
                .map_err(|e| (e, written))?,
        );

        // backward（最終層から逆順）。上流勾配の所在 `up` は添字で持ち、最終ノードなら dPred、各ノードの
        // backward の後は積んだ d_input（残差の skip 元では合流バッファ）へ進める。残差ノードは部品を呼ばず、
        // 受けた上流勾配 `g_R` を `(start, 残差の層, g_R)` として控え、skip 元（`start` の反復）で合流する。
        macro_rules! up_ref {
            ($up:expr) => {
                match $up {
                    Up::Dpred => scratch.dpred.as_ref(),
                    Up::Dx(k) => scratch.dxs.get(k),
                }
            };
        }
        let mut up = Up::Dpred;
        let mut res_pending: Vec<(usize, usize, Up)> = Vec::new();
        for i in (0..n_layers).rev() {
            let l = &layers[i];
            if let MixOp::Residual { start } = &l.op {
                res_pending.push((*start, i, up));
                continue;
            }
            let dxs_before = scratch.dxs.len();
            if let MixOp::Mha(p) = &l.op {
                // MHA の部品は `&DeviceBuffer` を取るので、上流勾配と入力を `[B, L, E]` へ付け替えてから渡す。
                let up_mut = match up {
                    Up::Dpred => scratch.dpred.as_mut(),
                    Up::Dx(k) => scratch.dxs.get_mut(k),
                }
                .ok_or_else(|| missing("the gradient chain buffer", written))?;
                up_mut
                    .reshape_in_place(&l.out_shape)
                    .map_err(|e| (e, written))?;
                if i > 0 {
                    scratch.outs[i - 1]
                        .reshape_in_place(&l.in_shape)
                        .map_err(|e| (e, written))?;
                }
                let up_buf =
                    up_ref!(up).ok_or_else(|| missing("the gradient chain buffer", written))?;
                let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                let params = views(p).map_err(|e| (e, written))?;
                let dx = ops
                    .multihead_attention_backward_device_tracked(
                        src,
                        up_buf,
                        &params,
                        grad,
                        &offsets(p),
                        token,
                    )
                    .map_err(|e| (e, written))?;
                written = true;
                scratch.dxs.push(dx);
            } else {
                let g_out =
                    up_ref!(up).ok_or_else(|| missing("the gradient chain buffer", written))?;
                match &l.op {
                    MixOp::Linear {
                        w_slot,
                        b_slot,
                        act,
                    } => {
                        let Some(prev) = i.checked_sub(1) else {
                            return Err(missing("the Linear input buffer", written));
                        };
                        let n = l.out_shape[1];
                        // ReLU は forward 出力でマスクする（`g` は行優先 `[rows, n]`）。
                        let g_pre: &DeviceBuffer<f32> = if *act == Activation::Relu {
                            let g_view = DeviceBufferView::new(g_out, 0, &l.out_shape)
                                .map_err(|e| (e, written))?;
                            let v_view = DeviceBufferView::new(&scratch.outs[i], 0, &l.out_shape)
                                .map_err(|e| (e, written))?;
                            let masked = ops
                                .relu_backward_mask_device_tracked(
                                    g_view,
                                    DeviceMatrixLayout::RowMajor,
                                    v_view,
                                    token,
                                )
                                .map_err(|e| (e, written))?;
                            scratch.gm.push(masked);
                            scratch
                                .gm
                                .last()
                                .ok_or_else(|| missing("the mask buffer", written))?
                        } else {
                            g_out
                        };
                        let g_view = DeviceBufferView::new(g_pre, 0, &l.out_shape)
                            .map_err(|e| (e, written))?;
                        let src_view = DeviceBufferView::new(&scratch.outs[prev], 0, &l.in_shape)
                            .map_err(|e| (e, written))?;
                        let w_off = self.layout[*w_slot].offset;
                        let bias = b_slot.map(|s| (self.layout[s].offset, n));
                        let bias_filled = ops
                            .gemm_fp32_strict_into_device_tracked(
                                src_view,
                                DeviceMatrixLayout::Transposed,
                                g_view,
                                DeviceMatrixLayout::RowMajor,
                                grad,
                                w_off,
                                bias,
                                token,
                            )
                            .map_err(|e| (e, written))?;
                        written = true;
                        if bias.is_some() && !bias_filled {
                            return Err((
                                invalid(
                                    "backend did not fuse the bias gradient reduction (contract \
                                 violation: bias gradient would be missing)"
                                        .to_string(),
                                ),
                                written,
                            ));
                        }
                        // d_input = g · Wᵀ（行優先 `[rows, k]`。conv_train の Flatten 境界の Linear と同じ呼び方）。
                        let w = slot_view(*w_slot).map_err(|e| (e, written))?;
                        let dx = ops
                            .gemm_resident_lhs_device_tracked(
                                g_view,
                                w,
                                DeviceMatrixLayout::Transposed,
                                token,
                            )
                            .map_err(|e| (e, written))?;
                        scratch.dxs.push(dx);
                    }
                    MixOp::LayerNorm {
                        w_slot,
                        b_slot,
                        eps,
                    } => {
                        let src_buf = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                        let x_view = DeviceBufferView::new(src_buf, 0, &l.in_shape)
                            .map_err(|e| (e, written))?;
                        let wv = opt_view(*w_slot).map_err(|e| (e, written))?;
                        let g_view = DeviceBufferView::new(g_out, 0, &l.out_shape)
                            .map_err(|e| (e, written))?;
                        let dw = w_slot.map(|s| self.layout[s].offset);
                        let db = b_slot.map(|s| self.layout[s].offset);
                        let dx = ops
                            .layer_norm_backward_device_tracked(
                                x_view,
                                wv,
                                g_view,
                                DeviceMatrixLayout::RowMajor,
                                *eps,
                                grad,
                                dw,
                                db,
                                token,
                            )
                            .map_err(|e| (e, written))?;
                        // γ・β のどちらも持たない LayerNorm は勾配バッファへ何も書かない。
                        if w_slot.is_some() || b_slot.is_some() {
                            written = true;
                        }
                        scratch.dxs.push(dx);
                    }
                    MixOp::Embedding {
                        w_slot,
                        num_embeddings,
                        padding_idx,
                        ..
                    } => {
                        let ids_view = DeviceBufferView::new(x_buf, 0, &l.in_shape)
                            .map_err(|e| (e, written))?;
                        let g_view = DeviceBufferView::new(g_out, 0, &l.out_shape)
                            .map_err(|e| (e, written))?;
                        let target = EmbeddingGradTarget {
                            offset: self.layout[*w_slot].offset,
                            num_embeddings: *num_embeddings,
                            padding_idx: *padding_idx,
                        };
                        ops.embedding_backward_device_tracked(
                            ids_view,
                            g_view,
                            DeviceMatrixLayout::RowMajor,
                            target,
                            grad,
                            token,
                        )
                        .map_err(|e| (e, written))?;
                        written = true;
                    }
                    MixOp::Mean => {
                        // 系列平均の backward（#4499）。上流勾配は行優先 `[B, D]`（Linear の dX・LayerNorm の
                        // dx・dPred はいずれも行優先）。dx は `[B, L, D]` で、前の層へは行空間 `[B*L, D]` の
                        // view として渡る。勾配バッファへは書かない（`written` は変えない）。
                        let g_view = DeviceBufferView::new(g_out, 0, &l.out_shape)
                            .map_err(|e| (e, written))?;
                        let dx = ops
                            .mean_seq_backward_device_tracked(g_view, l.in_shape[1], token)
                            .map_err(|e| (e, written))?;
                        scratch.dxs.push(dx);
                    }
                    MixOp::Mha(_) | MixOp::Residual { .. } => {
                        return Err(missing("the MultiheadAttention backward branch", written));
                    }
                }
            }
            if scratch.dxs.len() > dxs_before {
                up = Up::Dx(scratch.dxs.len() - 1);
            }
            // skip 元（`start == i`。`start == 0` は x の勾配を作らないので合流しない）での勾配の合流（#4497）:
            // ノード `i` の d_input（ブロック経路）に、残差が受けた上流勾配 `g_R`（skip 経路）を足す。オペランドの
            // 順は Tape の `accumulate(existing = g_R, contribution = d_input)` と同じ。結果は新しいバッファで、
            // 直前ノードの出力勾配になる。書き込み後の `Unsupported` は書き込み前のフォールバック条件では
            // ないので `KernelLaunchFailed` へ変換する。
            if i >= 1
                && scratch.dxs.len() > dxs_before
                && let Some(&(_, r, g_r)) = res_pending.iter().find(|(start, _, _)| *start == i)
            {
                let a_buf =
                    up_ref!(g_r).ok_or_else(|| missing("the residual gradient buffer", written))?;
                let b_buf = scratch
                    .dxs
                    .last()
                    .ok_or_else(|| missing("the d_input buffer", written))?;
                let shape = &layers[r].in_shape;
                let a_view = DeviceBufferView::new(a_buf, 0, shape).map_err(|e| (e, written))?;
                let b_view = DeviceBufferView::new(b_buf, 0, shape).map_err(|e| (e, written))?;
                let rm = DeviceMatrixLayout::RowMajor;
                let merged = ops
                    .residual_add_device_tracked(a_view, rm, b_view, rm, token)
                    .map_err(|e| match e {
                        BackendError::Unsupported(msg) if written => {
                            BackendError::KernelLaunchFailed(format!(
                                "DeviceParamStore::train_step_device_chain: residual merge \
                                 reported Unsupported after the gradient write (do not fall \
                                 back): {msg}"
                            ))
                        }
                        other => other,
                    })
                    .map_err(|e| (e, written))?;
                scratch.dxs.push(merged);
                up = Up::Dx(scratch.dxs.len() - 1);
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    //! 記録型モックによる CI テスト（イシュー #4390）。数値は検証しない（CPU 部品との bit 一致は
    //! `backend-cpu/tests/mha_backward_device_parity.rs` が担う）。ここでは事前検証の拒否・呼び出しの構造・
    //! 失敗の境界（書き込み前後・poison・退避）を固定する。
    use super::super::ResidentLeaf;
    use super::*;
    use crate::optim::sgd::SgdConfig;
    use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
    use fandhe_ai_tensor_core::{Activation, Device, DispatchFailureCell, Tensor};
    use std::any::Any;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        None,
        /// forward が `Unsupported`（どの書き込みよりも前）。
        FwdUnsupported,
        /// `n` 回目（0 始まり）の backward 呼び出しが `Unsupported`。0 回目は最終層（書き込み前）、
        /// 1 回目以降は書き込み後。
        BwdUnsupported(usize),
        /// SGD 段が `Unsupported`（勾配書き込み後）。
        SgdUnsupported,
        /// `n` 回目（0 始まり）の Linear dW（`gemm_fp32_strict_into_device_tracked`）が `Unsupported`。
        /// 混在列では 0 回目が最終 Linear（最初の勾配書き込みより前）、1 回目以降は書き込み後。
        GemmUnsupported(usize),
        /// Embedding backward（混在列では最後の書き込み）が `Unsupported`。
        EmbBwdUnsupported,
        /// `n` 回目（0 始まり）の残差部品（forward・合流の通し番号）が `Unsupported`。
        ResUnsupported(usize),
        /// 系列平均 forward（#4499）が `Unsupported`（どの書き込みよりも前）。
        MeanFwdUnsupported,
        /// 系列平均 backward が `Unsupported`（呼ばれる位置で書き込み前後が決まる）。
        MeanBwdUnsupported,
    }

    #[derive(Default)]
    struct Counters {
        fwd: AtomicUsize,
        mse: AtomicUsize,
        mse_bwd: AtomicUsize,
        bwd: AtomicUsize,
        sgd: AtomicUsize,
        offsets: Mutex<Vec<MhaBackwardGradOffsets>>,
        /// backward が受けた入力のバッファ形状。
        bwd_shapes: Mutex<Vec<Vec<usize>>>,
        /// 混在列の部品呼び出しの記録（`名前 + 入力 shape + レイアウト`。順序と行優先契約の固定に使う）。
        calls: Mutex<Vec<String>>,
        gemm_dw: AtomicUsize,
        res: AtomicUsize,
        /// `prepare_multihead_attention_device` の呼び出し（入力 shape・head 数・記録時点の forward 回数）。
        prepares: Mutex<Vec<(Vec<usize>, usize, usize)>>,
    }

    struct Rec {
        c: Arc<Counters>,
        fault: Fault,
    }

    impl Rec {
        fn log(&self, entry: String) {
            self.c.calls.lock().unwrap().push(entry);
        }
    }

    struct H(std::cell::RefCell<Vec<f32>>);
    impl std::fmt::Debug for H {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("H")
        }
    }
    impl BufferHandle for H {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn buf(shape: &[usize], fill: f32) -> DeviceBuffer<f32> {
        let numel: usize = shape.iter().product();
        let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(vec![fill; numel])));
        DeviceBuffer::new(Device::Cpu, shape.to_vec(), h)
    }

    impl MemoryOps for Rec {
        fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
            Ok(buf(shape, 0.0))
        }
        fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
            let d = t.contiguous().as_slice().unwrap_or(&[]).to_vec();
            let h: Box<dyn BufferHandle> = Box::new(H(std::cell::RefCell::new(d)));
            Ok(DeviceBuffer::new(Device::Cpu, t.shape().to_vec(), h))
        }
        fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            let h = b
                .downcast_handle::<H>()
                .ok_or(BackendError::DeviceMismatch)?;
            let d = h.0.borrow().clone();
            Tensor::new(d, b.shape()).map_err(BackendError::ShapeMismatch)
        }
    }

    impl BackendOps for Rec {
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn memory_ops(&self) -> Option<&dyn MemoryOps> {
            Some(self)
        }
        // 必須メソッド（本テストの経路では使わない。ホスト参照へ委譲する）。
        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::matmul(a, b))
        }
        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::add(a, b))
        }
        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::mul(a, b))
        }
        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::relu(a))
        }
        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::exp(a))
        }
        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::tanh(a))
        }
        fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::sum(a, dim, &s))
        }
        fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let s = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::max(a, dim, &s))
        }
        fn multihead_attention_forward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            _params: &MhaForwardDeviceParams<'_>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.fwd.fetch_add(1, Ordering::SeqCst);
            self.log(format!("mha_fwd{:?}", input.shape()));
            if self.fault == Fault::FwdUnsupported {
                return Err(BackendError::Unsupported("mock mha fwd".into()));
            }
            Ok(buf(input.shape(), 1.0))
        }
        fn prepare_multihead_attention_device(
            &self,
            input_shape: &[usize],
            num_heads: usize,
        ) -> Result<(), BackendError> {
            // 既存の部品呼び出し記録（`calls`）の順序検査を崩さないよう、別の記録へ積む。記録時点の forward
            // 回数も残し、「最初の forward より前」を検査できるようにする。
            self.c.prepares.lock().unwrap().push((
                input_shape.to_vec(),
                num_heads,
                self.c.fwd.load(Ordering::SeqCst),
            ));
            Ok(())
        }
        fn multihead_attention_backward_device_tracked(
            &self,
            input: &DeviceBuffer<f32>,
            _upstream: &DeviceBuffer<f32>,
            _params: &MhaForwardDeviceParams<'_>,
            _grads: &mut DeviceBuffer<f32>,
            offsets: &MhaBackwardGradOffsets,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            let n = self.c.bwd.fetch_add(1, Ordering::SeqCst);
            if self.fault == Fault::BwdUnsupported(n) {
                return Err(BackendError::Unsupported("mock mha bwd".into()));
            }
            self.log(format!("mha_bwd{:?}", input.shape()));
            self.c.offsets.lock().unwrap().push(*offsets);
            self.c
                .bwd_shapes
                .lock()
                .unwrap()
                .push(input.shape().to_vec());
            Ok(buf(input.shape(), 0.5))
        }
        fn residual_add_device_tracked(
            &self,
            a: DeviceBufferView<'_>,
            a_layout: DeviceMatrixLayout,
            b: DeviceBufferView<'_>,
            b_layout: DeviceMatrixLayout,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            let n = self.c.res.fetch_add(1, Ordering::SeqCst);
            self.log(format!(
                "res{:?}/{:?}:{a_layout:?}/{b_layout:?}",
                a.shape(),
                b.shape()
            ));
            if self.fault == Fault::ResUnsupported(n) {
                return Err(BackendError::Unsupported("mock residual".into()));
            }
            Ok(buf(a.shape(), 0.5))
        }
        fn embedding_forward_device_tracked(
            &self,
            ids: DeviceBufferView<'_>,
            weight: DeviceBufferView<'_>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("emb_fwd{:?}", ids.shape()));
            Ok(buf(&[ids.numel(), weight.shape()[1]], 1.0))
        }
        fn embedding_backward_device_tracked(
            &self,
            ids: DeviceBufferView<'_>,
            g: DeviceBufferView<'_>,
            g_layout: DeviceMatrixLayout,
            _target: EmbeddingGradTarget,
            _grad: &mut DeviceBuffer<f32>,
            _token: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.log(format!(
                "emb_bwd{:?}/{:?}:{g_layout:?}",
                ids.shape(),
                g.shape()
            ));
            if self.fault == Fault::EmbBwdUnsupported {
                return Err(BackendError::Unsupported("mock emb bwd".into()));
            }
            Ok(())
        }
        fn mean_seq_forward_device_tracked(
            &self,
            x: DeviceBufferView<'_>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("mean_fwd{:?}", x.shape()));
            if self.fault == Fault::MeanFwdUnsupported {
                return Err(BackendError::Unsupported("mock mean fwd".into()));
            }
            Ok(buf(&[x.shape()[0], x.shape()[2]], 1.0))
        }
        fn mean_seq_backward_device_tracked(
            &self,
            g: DeviceBufferView<'_>,
            seq_len: usize,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("mean_bwd{:?}/L{seq_len}", g.shape()));
            if self.fault == Fault::MeanBwdUnsupported {
                return Err(BackendError::Unsupported("mock mean bwd".into()));
            }
            Ok(buf(&[g.shape()[0], seq_len, g.shape()[1]], 0.5))
        }
        fn layer_norm_forward_device_tracked(
            &self,
            src: DeviceBufferView<'_>,
            _weight: Option<DeviceBufferView<'_>>,
            _bias: Option<DeviceBufferView<'_>>,
            _eps: f32,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("ln_fwd{:?}", src.shape()));
            Ok(buf(src.shape(), 1.0))
        }
        fn layer_norm_backward_device_tracked(
            &self,
            x: DeviceBufferView<'_>,
            _weight: Option<DeviceBufferView<'_>>,
            _g: DeviceBufferView<'_>,
            g_layout: DeviceMatrixLayout,
            _eps: f32,
            _grad: &mut DeviceBuffer<f32>,
            _dw_offset: Option<usize>,
            _db_offset: Option<usize>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("ln_bwd{:?}:{g_layout:?}", x.shape()));
            Ok(buf(x.shape(), 0.5))
        }
        fn linear_forward_device_tracked(
            &self,
            a: &DeviceBuffer<f32>,
            w: DeviceBufferView<'_>,
            _bias: Option<DeviceBufferView<'_>>,
            _act: Activation,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("lin_fwd{:?}", a.shape()));
            Ok(buf(&[a.shape()[0], w.shape()[1]], 1.0))
        }
        fn relu_backward_mask_device_tracked(
            &self,
            g: DeviceBufferView<'_>,
            g_layout: DeviceMatrixLayout,
            _mask_src: DeviceBufferView<'_>,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("mask{:?}:{g_layout:?}", g.shape()));
            Ok(buf(g.shape(), 0.5))
        }
        fn gemm_fp32_strict_into_device_tracked(
            &self,
            a: DeviceBufferView<'_>,
            a_layout: DeviceMatrixLayout,
            b: DeviceBufferView<'_>,
            b_layout: DeviceMatrixLayout,
            _out: &mut DeviceBuffer<f32>,
            _out_offset: usize,
            bias: Option<(usize, usize)>,
            _token: &DispatchFailureCell,
        ) -> Result<bool, BackendError> {
            let n = self.c.gemm_dw.fetch_add(1, Ordering::SeqCst);
            self.log(format!(
                "gemm_dw{:?}/{:?}:{a_layout:?}/{b_layout:?}",
                a.shape(),
                b.shape()
            ));
            if self.fault == Fault::GemmUnsupported(n) {
                return Err(BackendError::Unsupported("mock gemm dw".into()));
            }
            Ok(bias.is_some())
        }
        fn gemm_resident_lhs_device_tracked(
            &self,
            w: DeviceBufferView<'_>,
            b: DeviceBufferView<'_>,
            b_layout: DeviceMatrixLayout,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.log(format!("gemm_dx{:?}:{b_layout:?}", w.shape()));
            // `g [m, n] · Wᵀ`（W は `[k, n]`）の行優先 `[m, k]`。
            Ok(buf(&[w.shape()[0], b.shape()[0]], 0.5))
        }
        fn mse_loss_device_tracked(
            &self,
            _p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _r: MseReduction,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.mse.fetch_add(1, Ordering::SeqCst);
            self.log(format!("mse{:?}", _p.shape()));
            Ok(buf(&[], 0.5))
        }
        fn mse_loss_backward_device_tracked(
            &self,
            p: &DeviceBuffer<f32>,
            _t: &DeviceBuffer<f32>,
            _s: f32,
            _token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            self.c.mse_bwd.fetch_add(1, Ordering::SeqCst);
            self.log(format!("mse_bwd{:?}", p.shape()));
            Ok(buf(p.shape(), 1.0))
        }
        fn sgd_step_device_tracked(
            &self,
            _p: &mut DeviceBuffer<f32>,
            _g: &DeviceBuffer<f32>,
            _v: Option<&mut DeviceBuffer<f32>>,
            _c: &SgdStepConfig,
            _t: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            self.c.sgd.fetch_add(1, Ordering::SeqCst);
            self.log("sgd".to_string());
            if self.fault == Fault::SgdUnsupported {
                return Err(BackendError::Unsupported("mock sgd".into()));
            }
            Ok(())
        }
    }

    const B: usize = 2;
    const L: usize = 3;
    const E: usize = 4;

    fn t(shape: &[usize]) -> Tensor<f32> {
        let numel: usize = shape.iter().product();
        Tensor::new(vec![0.25; numel], shape).unwrap()
    }

    /// `layers` 層の MHA（各層 `[qw qb kw kb vw vb ow ob]`・E = 4）を持つ tape・store・カウンタ。
    fn setup(fault: Fault, layers: usize) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
        }));
        let mut ps = Vec::new();
        for _ in 0..layers {
            for _ in 0..4 {
                ps.push(t(&[E, E]));
                ps.push(t(&[E]));
            }
        }
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn io(tape: &Tape, store: &DeviceParamStore) -> (ResidentInput, ResidentInput) {
        (
            store.upload_resident_input(tape, &t(&[B, L, E])).unwrap(),
            store.upload_resident_input(tape, &t(&[B, L, E])).unwrap(),
        )
    }

    fn sgd() -> SgdConfig {
        SgdConfig::new(0.1)
    }

    fn mha_nodes<'a, 't>(
        leaves: &'a [ResidentLeaf<'t>],
        layers: usize,
        heads: usize,
    ) -> Vec<ResidentChainNode<'a, 't>> {
        (0..layers)
            .map(|i| {
                let l = |j: usize| &leaves[i * 8 + j];
                ResidentChainNode::MultiheadAttention {
                    q_weight: l(0),
                    q_bias: Some(l(1)),
                    k_weight: l(2),
                    k_bias: Some(l(3)),
                    v_weight: l(4),
                    v_bias: Some(l(5)),
                    out_weight: l(6),
                    out_bias: Some(l(7)),
                    num_heads: heads,
                }
            })
            .collect()
    }

    fn run(
        tape: &Tape,
        store: &mut DeviceParamStore,
        x: &ResidentInput,
        y: &ResidentInput,
        layers: usize,
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let leaves = store.snapshot_resident_params(tape).unwrap();
        let nodes = mha_nodes(&leaves, layers, 2);
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, y, &nodes, mode, true)
    }

    fn count(a: &AtomicUsize) -> usize {
        a.load(Ordering::SeqCst)
    }

    /// 成功: forward・MSE・MSE backward・backward（最終層から逆順）・SGD が呼ばれ、backward には各層の
    /// `layout` の offset が渡り、`step_count`・勾配の鮮度が更新される。
    #[test]
    fn success_runs_parts_in_order_with_layout_offsets() {
        let (tape, mut store, c) = setup(Fault::None, 2);
        let (x, y) = io(&tape, &store);
        run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap();
        assert_eq!(count(&c.fwd), 2);
        assert_eq!(count(&c.mse), 1);
        assert_eq!(count(&c.mse_bwd), 1);
        assert_eq!(count(&c.bwd), 2);
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(store.step_count, 1);
        assert!(store.sgd_used);
        assert!(store.train_chain_grad_fresh);
        assert!(store.train_chain_loss.is_some());
        store.check_not_poisoned().unwrap();
        // 最終層（slot 8〜15）が先、層 0（slot 0〜7）が後。
        let offs = c.offsets.lock().unwrap().clone();
        let at = |s: usize| store.layout[s].offset;
        assert_eq!(offs.len(), 2);
        assert_eq!(offs[0].q_weight, at(8));
        assert_eq!(offs[0].out_bias, Some(at(15)));
        assert_eq!(offs[1].q_weight, at(0));
        assert_eq!(offs[1].v_bias, Some(at(5)));
        let shapes = c.bwd_shapes.lock().unwrap().clone();
        assert!(shapes.iter().all(|s| s == &[B, L, E]));
        // 2 step 目も通る（loss ハンドルの差し替え・退避）。
        run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// 定数データの準備（`prepare_multihead_attention_device`）は、層ごとに最初の forward より前に呼ばれる
    /// （step 中の転送を作らない。#4507）。
    #[test]
    fn prepare_runs_for_every_mha_layer_before_the_first_forward() {
        let (tape, mut store, c) = setup(Fault::None, 2);
        let (x, y) = io(&tape, &store);
        run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap();
        let prepares = c.prepares.lock().unwrap().clone();
        assert_eq!(prepares.len(), 2, "{prepares:?}");
        // 記録時点の forward 回数が 0 = 最初の forward より前。
        assert!(
            prepares
                .iter()
                .all(|(shape, h, fwd)| { shape == &[B, L, E] && *h >= 1 && *fwd == 0 }),
            "{prepares:?}"
        );
        assert_eq!(count(&c.fwd), 2);
    }

    /// 事前検証の拒否は部品を 1 つも呼ばず、store を変えない。
    #[test]
    fn rejections_happen_before_any_part_and_leave_the_store_unchanged() {
        let (tape, mut store, c) = setup(Fault::None, 2);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = |loss_kind| ChainMode {
            optimizer: &opt,
            loss_kind,
            optimizer_entry: false,
        };
        let go = |store: &mut DeviceParamStore,
                  x: &ResidentInput,
                  y: &ResidentInput,
                  nodes: &[ResidentChainNode<'_, '_>],
                  loss| {
            store.train_step_device_chain_nodes_once(&tape, x, y, nodes, mode(loss), true)
        };
        let all = mha_nodes(&leaves, 2, 2);

        // CrossEntropy。
        let r = go(&mut store, &x, &y, &all, ChainLoss::CrossEntropy);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // E % H != 0。
        let r = go(
            &mut store,
            &x,
            &y,
            &mha_nodes(&leaves, 2, 3),
            ChainLoss::Mse,
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // 被覆漏れ（層 1 を渡さない）。
        let r = go(&mut store, &x, &y, &all[..1], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 重複スロット（同じ層を 2 回）。
        let dup = [all[0], all[0]];
        let r = go(&mut store, &x, &y, &dup, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // bias の不揃い。
        let mut mixed = mha_nodes(&leaves, 2, 2);
        if let ResidentChainNode::MultiheadAttention { q_bias, .. } = &mut mixed[0] {
            *q_bias = None;
        }
        let r = go(&mut store, &x, &y, &mixed, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // 同じ slot を使う Linear は weight tying として拒否（#4536 で混在自体は受理に変わった）。
        let lin = ResidentChainNode::Linear {
            weight: &leaves[0],
            bias: None,
            act: Activation::None,
        };
        let r = go(&mut store, &x, &y, &[all[0], lin], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // MaxPool2d との混在（#4384。MHA を含む列は mha_train が受け、非 MHA ノードとして拒否する）。
        let pp = fandhe_ai_tensor_core::Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let pool = ResidentChainNode::MaxPool2d { params: &pp };
        let r = go(&mut store, &x, &y, &[all[0], pool], ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 入力の rank・y の形状・空のバッチ。
        let x2 = store.upload_resident_input(&tape, &t(&[B * L, E])).unwrap();
        let r = go(&mut store, &x2, &y, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let y_bad = store
            .upload_resident_input(&tape, &t(&[B, L + 1, E]))
            .unwrap();
        let r = go(&mut store, &x, &y_bad, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        let x0 = store
            .upload_resident_input(&tape, &Tensor::new(vec![], &[0, L, E]).unwrap())
            .unwrap();
        let r = go(&mut store, &x0, &y, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // E の不一致（weight は [4, 4] だが入力の E は 5。head 数 2 では 5 % 2 != 0）。
        let x5 = store.upload_resident_input(&tape, &t(&[B, L, 5])).unwrap();
        let y5 = store.upload_resident_input(&tape, &t(&[B, L, 5])).unwrap();
        let r = go(&mut store, &x5, &y5, &all, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");

        assert_eq!(
            count(&c.fwd) + count(&c.mse) + count(&c.bwd) + count(&c.sgd),
            0
        );
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        store.check_not_poisoned().unwrap();
    }

    /// forward の `Unsupported` は書き込み前の失敗: そのまま返り、poison せず何も変わらない。
    #[test]
    fn forward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup(Fault::FwdUnsupported, 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.bwd) + count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        assert!(!store.train_chain_grad_fresh);
    }

    /// 最終層の backward（最初の勾配書き込みより前）の `Unsupported` も書き込み前の失敗。
    #[test]
    fn trailing_backward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup(Fault::BwdUnsupported(0), 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        // forward 出力 2・loss・dPred が退避される。
        assert!(store.train_chain_hold.len() >= 3);
    }

    /// 2 回目以降の backward の `Unsupported` は書き込み後: `KernelLaunchFailed` へ変換して区別し、poison する。
    #[test]
    fn later_backward_unsupported_after_write_is_converted_and_poisons() {
        let (tape, mut store, c) = setup(Fault::BwdUnsupported(1), 2);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 2, ChainLoss::Mse).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_grad_fresh);
    }

    /// SGD 段の `Unsupported` は書き込み後: `KernelLaunchFailed` へ変換し、poison する。
    #[test]
    fn sgd_unsupported_after_write_is_converted_and_poisons() {
        let (tape, mut store, c) = setup(Fault::SgdUnsupported, 1);
        let (x, y) = io(&tape, &store);
        let err = run(&tape, &mut store, &x, &y, 1, ChainLoss::Mse).unwrap_err();
        assert!(
            matches!(err, BackendError::KernelLaunchFailed(_)),
            "{err:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 1);
        assert_eq!(store.step_count, 0);
    }

    /// 失敗トークンが立っていれば、次の step は事前検証で `StorePoisoned` になる（Tape 経路へ黙って落ちない）。
    #[test]
    fn a_set_failure_token_poisons_the_next_attempt() {
        let (tape, mut store, c) = setup(Fault::None, 1);
        let (x, y) = io(&tape, &store);
        run(&tape, &mut store, &x, &y, 1, ChainLoss::Mse).unwrap();
        // リーフの取得は poison 検査を通るので、トークンを立てる前に用意する。
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = mha_nodes(&leaves, 1, 2);
        store
            .failure_token
            .set(BackendError::KernelLaunchFailed("late".into()));
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: ChainLoss::Mse,
            optimizer_entry: false,
        };
        let err = store
            .train_step_device_chain_nodes_once(&tape, &x, &y, &nodes, mode, true)
            .unwrap_err();
        assert!(matches!(err, BackendError::StorePoisoned), "{err:?}");
        assert_eq!(count(&c.fwd), 1, "2 回目は部品を呼ばない");
    }

    // ---- イシュー #4536: MHA と Linear・LayerNorm・Embedding・Flatten の混在列 ----

    const VOC: usize = 5;
    const HID: usize = 6;
    const OUT: usize = 3;

    fn setup_with(fault: Fault, shapes: &[Vec<usize>]) -> (Tape, DeviceParamStore, Arc<Counters>) {
        let c = Arc::new(Counters::default());
        let tape = Tape::new_with_ops(Box::new(Rec {
            c: Arc::clone(&c),
            fault,
        }));
        let ps: Vec<Tensor<f32>> = shapes.iter().map(|s| t(s)).collect();
        let refs: Vec<&Tensor<f32>> = ps.iter().collect();
        let store = DeviceParamStore::new(&tape, &refs).unwrap();
        (tape, store, c)
    }

    fn mha_shapes() -> Vec<Vec<usize>> {
        (0..4).flat_map(|_| [vec![E, E], vec![E]]).collect()
    }

    /// slot 0: Embedding `[VOC, E]`、1〜8: MHA、9〜12: Linear `[L*E, HID]`・`[HID, OUT]`（各 bias つき）。
    fn flatten_chain_shapes() -> Vec<Vec<usize>> {
        let mut v = vec![vec![VOC, E]];
        v.extend(mha_shapes());
        v.extend([vec![L * E, HID], vec![HID], vec![HID, OUT], vec![OUT]]);
        v
    }

    fn seq_ids_x(tape: &Tape, store: &DeviceParamStore) -> ResidentInput {
        let v: Vec<i32> = (0..B * L).map(|i| (i % VOC) as i32).collect();
        let ids = Tensor::new(v, &[B, L]).unwrap();
        super::super::upload_embedding_ids_seq(store, tape, &ids, VOC, B, L).unwrap()
    }

    fn mha_at<'a, 't>(leaves: &'a [ResidentLeaf<'t>], at: usize) -> ResidentChainNode<'a, 't> {
        let l = |j: usize| &leaves[at + j];
        ResidentChainNode::MultiheadAttention {
            q_weight: l(0),
            q_bias: Some(l(1)),
            k_weight: l(2),
            k_bias: Some(l(3)),
            v_weight: l(4),
            v_bias: Some(l(5)),
            out_weight: l(6),
            out_bias: Some(l(7)),
            num_heads: 2,
        }
    }

    fn lin_at<'a, 't>(
        leaves: &'a [ResidentLeaf<'t>],
        at: usize,
        act: Activation,
    ) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::Linear {
            weight: &leaves[at],
            bias: Some(&leaves[at + 1]),
            act,
        }
    }

    fn emb_at<'a, 't>(leaves: &'a [ResidentLeaf<'t>]) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::Embedding {
            weight: &leaves[0],
            padding_idx: Some(1),
        }
    }

    fn ln_at<'a, 't>(leaves: &'a [ResidentLeaf<'t>], at: usize) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::LayerNorm {
            weight: Some(&leaves[at]),
            bias: Some(&leaves[at + 1]),
            eps: 1e-5,
        }
    }

    fn flat_at<'a, 't>(start_dim: usize, end_dim: usize) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::Flatten { start_dim, end_dim }
    }

    /// `Embedding → MHA` の先頭に `mid` を続けた列。
    fn with_head<'a, 't>(
        leaves: &'a [ResidentLeaf<'t>],
        mid: Vec<ResidentChainNode<'a, 't>>,
    ) -> Vec<ResidentChainNode<'a, 't>> {
        let mut v = vec![emb_at(leaves), mha_at(leaves, 1)];
        v.extend(mid);
        v
    }

    fn go_nodes<'t>(
        tape: &'t Tape,
        store: &mut DeviceParamStore,
        (x, y): (&ResidentInput, &ResidentInput),
        nodes: &[ResidentChainNode<'_, 't>],
        loss: ChainLoss,
    ) -> Result<TrainStepLoss, BackendError> {
        let opt = ResidentChainOptimizer::Sgd(sgd());
        let mode = ChainMode {
            optimizer: &opt,
            loss_kind: loss,
            optimizer_entry: false,
        };
        store.train_step_device_chain_nodes_once(tape, x, y, nodes, mode, true)
    }

    fn calls(c: &Counters) -> Vec<String> {
        c.calls.lock().unwrap().clone()
    }

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// Embedding → MHA → Flatten → Linear(Relu) → Linear: 部品の呼び出し順・各部品へ渡る shape・
    /// 全 backward が行優先（`RowMajor`／dX は `Transposed` の W）であることを固定する。
    #[test]
    fn embedding_mha_flatten_linear_runs_row_major_with_reshaped_views() {
        let (tape, mut store, c) = setup_with(Fault::None, &flatten_chain_shapes());
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            emb_at(&leaves),
            mha_at(&leaves, 1),
            flat_at(1, 2),
            lin_at(&leaves, 9, Activation::Relu),
            lin_at(&leaves, 11, Activation::None),
        ];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "emb_fwd[6]",
                "mha_fwd[2, 3, 4]",
                "lin_fwd[2, 12]",
                "lin_fwd[2, 6]",
                "mse[2, 3]",
                "mse_bwd[2, 3]",
                "gemm_dw[2, 6]/[2, 3]:Transposed/RowMajor",
                "gemm_dx[2, 3]:Transposed",
                "mask[2, 6]:RowMajor",
                "gemm_dw[2, 12]/[2, 6]:Transposed/RowMajor",
                "gemm_dx[2, 6]:Transposed",
                "mha_bwd[2, 3, 4]",
                "emb_bwd[6]/[6, 4]:RowMajor",
                "sgd",
            ])
        );
        assert_eq!(store.step_count, 1);
        assert!(store.train_chain_grad_fresh);
        store.check_not_poisoned().unwrap();
        let offs = c.offsets.lock().unwrap().clone();
        assert_eq!(offs.len(), 1);
        assert_eq!(offs[0].q_weight, store.layout[1].offset);
        // 2 step 目（loss ハンドルの差し替え・退避）。
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(store.step_count, 2);
    }

    /// Flatten なし（トークンごと）: Embedding → MHA → Linear の行空間 `[B*L, E]` と、y `[B, L, n]`。
    #[test]
    fn token_wise_embedding_mha_linear_uses_the_row_space() {
        let mut shapes = vec![vec![VOC, E]];
        shapes.extend(mha_shapes());
        shapes.extend([vec![E, OUT], vec![OUT]]);
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let x = seq_ids_x(&tape, &store);
        let y = store
            .upload_resident_input(&tape, &t(&[B, L, OUT]))
            .unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            emb_at(&leaves),
            mha_at(&leaves, 1),
            lin_at(&leaves, 9, Activation::None),
        ];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "emb_fwd[6]",
                "mha_fwd[2, 3, 4]",
                "lin_fwd[6, 4]",
                "mse[2, 3, 3]",
                "mse_bwd[2, 3, 3]",
                "gemm_dw[6, 4]/[6, 3]:Transposed/RowMajor",
                "gemm_dx[6, 3]:Transposed",
                "mha_bwd[2, 3, 4]",
                "emb_bwd[6]/[6, 4]:RowMajor",
                "sgd",
            ])
        );
    }

    /// 先頭 LayerNorm（rank 3 の x）→ MHA → LayerNorm: LayerNorm は行空間 `[B*L, E]` の view で読み、
    /// backward は行優先の勾配を受ける。
    #[test]
    fn layer_norm_mha_layer_norm_reads_the_row_space_view() {
        let mut shapes = vec![vec![E], vec![E]];
        shapes.extend(mha_shapes());
        shapes.extend([vec![E], vec![E]]);
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [ln_at(&leaves, 0), mha_at(&leaves, 2), ln_at(&leaves, 10)];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "ln_fwd[6, 4]",
                "mha_fwd[2, 3, 4]",
                "ln_fwd[6, 4]",
                "mse[2, 3, 4]",
                "mse_bwd[2, 3, 4]",
                "ln_bwd[6, 4]:RowMajor",
                "mha_bwd[2, 3, 4]",
                "ln_bwd[6, 4]:RowMajor",
                "sgd",
            ])
        );
    }

    /// 範囲外の構成は部品を 1 つも呼ばず、store を変えない。
    #[test]
    fn mixed_chain_rejections_happen_before_any_part() {
        let (tape, mut store, c) = setup_with(Fault::None, &flatten_chain_shapes());
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let relu = Activation::Relu;
        let none = Activation::None;
        let cases: Vec<(&str, Vec<ResidentChainNode<'_, '_>>)> = vec![
            (
                "Flatten(1, 3)",
                with_head(
                    &leaves,
                    vec![
                        flat_at(1, 3),
                        lin_at(&leaves, 9, relu),
                        lin_at(&leaves, 11, none),
                    ],
                ),
            ),
            (
                "Flatten twice",
                with_head(
                    &leaves,
                    vec![
                        flat_at(1, 2),
                        flat_at(1, 2),
                        lin_at(&leaves, 9, relu),
                        lin_at(&leaves, 11, none),
                    ],
                ),
            ),
            (
                "Flatten last",
                with_head(
                    &leaves,
                    vec![
                        lin_at(&leaves, 9, relu),
                        lin_at(&leaves, 11, none),
                        flat_at(1, 2),
                    ],
                ),
            ),
            (
                "Flatten then MHA",
                with_head(&leaves, vec![flat_at(1, 2), mha_at(&leaves, 1)]),
            ),
            ("Flatten first", vec![flat_at(1, 2), emb_at(&leaves)]),
            (
                "Sigmoid Linear",
                with_head(
                    &leaves,
                    vec![
                        flat_at(1, 2),
                        lin_at(&leaves, 9, Activation::Sigmoid),
                        lin_at(&leaves, 11, none),
                    ],
                ),
            ),
            (
                "Embedding after the first node",
                vec![mha_at(&leaves, 1), emb_at(&leaves)],
            ),
            (
                "missing coverage",
                with_head(&leaves, vec![flat_at(1, 2), lin_at(&leaves, 9, relu)]),
            ),
        ];
        for (name, nodes) in &cases {
            let r = go_nodes(&tape, &mut store, (&x, &y), nodes, ChainLoss::Mse);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{name}: {r:?}"
            );
        }
        let ok = with_head(
            &leaves,
            vec![
                flat_at(1, 2),
                lin_at(&leaves, 9, relu),
                lin_at(&leaves, 11, none),
            ],
        );
        // CrossEntropy。
        let r = go_nodes(&tape, &mut store, (&x, &y), &ok, ChainLoss::CrossEntropy);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // y の shape（Flatten 後は `[B, n]`。系列の `[B, L, n]` は拒否）。
        let y_seq = store
            .upload_resident_input(&tape, &t(&[B, L, OUT]))
            .unwrap();
        let r = go_nodes(&tape, &mut store, (&x, &y_seq), &ok, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // x が検証済み ids ではない（生の resident 入力）。
        let raw = store.upload_resident_input(&tape, &t(&[B, L])).unwrap();
        let r = go_nodes(&tape, &mut store, (&raw, &y), &ok, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // rank 1 の ids は MHA へ届かない。
        let ids1 = Tensor::new(vec![0i32; B * L], &[B * L]).unwrap();
        let x1 = super::super::upload_embedding_ids(&store, &tape, &ids1, VOC, B * L).unwrap();
        let r = go_nodes(&tape, &mut store, (&x1, &y), &ok, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");

        assert!(calls(&c).is_empty(), "{:?}", calls(&c));
        assert_eq!(store.step_count, 0);
        assert!(!store.sgd_used);
        store.check_not_poisoned().unwrap();
    }

    /// 幅 0 の Linear（後続の embed_dim 0 の MHA を含む）は encode へ入る前に型付きエラーで拒否され、store を poison しない
    /// （Bugbot 指摘: 以前は `0.is_multiple_of(num_heads)` が真で事前検査を通り、後段の encode で
    /// `InvalidArgument` となって永続 poison になっていた）。
    #[test]
    fn zero_width_linear_or_mha_is_rejected_before_encode_without_poison() {
        // Embedding[VOC, E] → Linear[E, 0] → MHA（embed_dim 0）。
        let mut shapes = vec![vec![VOC, E], vec![E, 0], vec![0]];
        shapes.extend((0..4).flat_map(|_| [vec![0, 0], vec![0]]));
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, L, 0])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = vec![
            emb_at(&leaves),
            lin_at(&leaves, 1, Activation::None),
            mha_at(&leaves, 3),
        ];
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert!(calls(&c).is_empty(), "{:?}", calls(&c));
        store.check_not_poisoned().unwrap();
    }

    /// 先頭が Linear の列は rank 3 の x を受けない（rank 2 は MHA へ届かない）。
    #[test]
    fn a_leading_linear_does_not_take_a_sequence_input() {
        let mut shapes = mha_shapes();
        shapes.extend([vec![E, OUT], vec![OUT]]);
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [lin_at(&leaves, 8, Activation::None), mha_at(&leaves, 0)];
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let x2 = store.upload_resident_input(&tape, &t(&[B * L, E])).unwrap();
        let r = go_nodes(&tape, &mut store, (&x2, &y), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        assert!(calls(&c).is_empty());
        store.check_not_poisoned().unwrap();
    }

    /// 最終 Linear の dW（最初の書き込みより前）の `Unsupported` は poison せずそのまま返る。
    #[test]
    fn mixed_chain_first_dw_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup_with(Fault::GemmUnsupported(0), &flatten_chain_shapes());
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            emb_at(&leaves),
            mha_at(&leaves, 1),
            flat_at(1, 2),
            lin_at(&leaves, 9, Activation::Relu),
            lin_at(&leaves, 11, Activation::None),
        ];
        let err = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_grad_fresh);
        assert!(
            store.train_chain_hold.len() >= 5,
            "中間バッファが退避される"
        );
    }

    /// 前段の dW・Embedding backward（書き込み後）の `Unsupported` は `KernelLaunchFailed` へ変換して poison する。
    #[test]
    fn mixed_chain_post_write_unsupported_is_converted_and_poisons() {
        for fault in [Fault::GemmUnsupported(1), Fault::EmbBwdUnsupported] {
            let (tape, mut store, c) = setup_with(fault, &flatten_chain_shapes());
            let x = seq_ids_x(&tape, &store);
            let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
            let leaves = store.snapshot_resident_params(&tape).unwrap();
            let nodes = [
                emb_at(&leaves),
                mha_at(&leaves, 1),
                flat_at(1, 2),
                lin_at(&leaves, 9, Activation::Relu),
                lin_at(&leaves, 11, Activation::None),
            ];
            let err = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap_err();
            assert!(
                matches!(err, BackendError::KernelLaunchFailed(_)),
                "{err:?}"
            );
            assert!(matches!(
                store.check_not_poisoned(),
                Err(BackendError::StorePoisoned)
            ));
            assert_eq!(count(&c.sgd), 0);
            assert_eq!(store.step_count, 0);
            assert!(!store.train_chain_grad_fresh);
        }
    }
    // ---- イシュー #4497: MHA 列の残差ノード（TransformerEncoderLayer の内部合成） ----

    fn res_at<'a, 't>(start: usize) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::Residual { start }
    }

    /// TEL 1 層分の slot: 0〜7 MHA、8・9 norm1、10・11 linear1 `[E, HID]`、12・13 linear2 `[HID, E]`、14・15 norm2。
    fn tel_shapes() -> Vec<Vec<usize>> {
        let mut v = mha_shapes();
        v.extend([vec![E], vec![E]]);
        v.extend([vec![E, HID], vec![HID], vec![HID, E], vec![E]]);
        v.extend([vec![E], vec![E]]);
        v
    }

    /// TEL の 7 ノード列（`k = 0` に置く）。
    fn tel_nodes<'a, 't>(leaves: &'a [ResidentLeaf<'t>]) -> Vec<ResidentChainNode<'a, 't>> {
        vec![
            mha_at(leaves, 0),
            res_at(0),
            ln_at(leaves, 8),
            lin_at(leaves, 10, Activation::Relu),
            lin_at(leaves, 12, Activation::None),
            res_at(3),
            ln_at(leaves, 14),
        ]
    }

    fn tel_run(fault: Fault) -> (DeviceParamStore, Arc<Counters>, Result<(), BackendError>) {
        let (tape, mut store, c) = setup_with(fault, &tel_shapes());
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = tel_nodes(&leaves);
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).map(|_| ());
        drop(nodes);
        drop(leaves);
        (store, c, r)
    }

    /// TEL 1 層: 部品の呼び出し順・明示 shape `[rows, 幅]` の残差 view・skip 元（linear1）での合流を固定する。
    /// 先頭の残差（`start == 0`）は x の勾配を作らないので合流しない。
    #[test]
    fn transformer_encoder_layer_runs_forward_residuals_and_one_merge() {
        let (store, c, r) = tel_run(Fault::None);
        r.unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "mha_fwd[2, 3, 4]",
                "res[6, 4]/[6, 4]:RowMajor/RowMajor",
                "ln_fwd[6, 4]",
                "lin_fwd[6, 4]",
                "lin_fwd[6, 6]",
                "res[6, 4]/[6, 4]:RowMajor/RowMajor",
                "ln_fwd[6, 4]",
                "mse[2, 3, 4]",
                "mse_bwd[2, 3, 4]",
                "ln_bwd[6, 4]:RowMajor",
                "gemm_dw[6, 6]/[6, 4]:Transposed/RowMajor",
                "gemm_dx[6, 4]:Transposed",
                "mask[6, 6]:RowMajor",
                "gemm_dw[6, 4]/[6, 6]:Transposed/RowMajor",
                "gemm_dx[6, 6]:Transposed",
                "res[6, 4]/[6, 4]:RowMajor/RowMajor",
                "ln_bwd[6, 4]:RowMajor",
                "mha_bwd[2, 3, 4]",
                "sgd",
            ])
        );
        assert_eq!(store.step_count, 1);
        store.check_not_poisoned().unwrap();
    }

    /// 2 層重ね（2 層目の最初の残差は `start == 7`）。skip 元ごとに合流がちょうど 1 回。
    #[test]
    fn two_encoder_layers_merge_once_per_interior_skip_source() {
        let mut shapes = tel_shapes();
        shapes.extend(tel_shapes());
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let mut nodes = tel_nodes(&leaves);
        nodes.extend([
            mha_at(&leaves, 16),
            res_at(7),
            ln_at(&leaves, 24),
            lin_at(&leaves, 26, Activation::Relu),
            lin_at(&leaves, 28, Activation::None),
            res_at(10),
            ln_at(&leaves, 30),
        ]);
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        let n_res = calls(&c).iter().filter(|s| s.starts_with("res")).count();
        // forward 4 + 合流 3（層 2 の MHA 入力・層 2 の linear1・層 1 の linear1。層 1 の start == 0 は合流しない）。
        assert_eq!(n_res, 4 + 3, "{:?}", calls(&c));
        assert_eq!(count(&c.bwd), 2);
        store.check_not_poisoned().unwrap();
    }

    /// 末尾の残差（`Embedding → MHA → Residual{start: 1}`）: 上流勾配は dPred で、skip 元の MHA 入力（Embedding 出力）の
    /// 勾配は合流バッファから Embedding backward へ渡る。
    #[test]
    fn trailing_residual_uses_dpred_and_merges_into_the_embedding_gradient() {
        let mut shapes = vec![vec![VOC, E]];
        shapes.extend(mha_shapes());
        let (tape, mut store, c) = setup_with(Fault::None, &shapes);
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [emb_at(&leaves), mha_at(&leaves, 1), res_at(1)];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "emb_fwd[6]",
                "mha_fwd[2, 3, 4]",
                "res[6, 4]/[6, 4]:RowMajor/RowMajor",
                "mse[2, 3, 4]",
                "mse_bwd[2, 3, 4]",
                "mha_bwd[2, 3, 4]",
                "res[6, 4]/[6, 4]:RowMajor/RowMajor",
                "emb_bwd[6]/[6, 4]:RowMajor",
                "sgd",
            ])
        );
    }

    /// 不正な残差の配置は部品を 1 つも呼ばず、store を変えず、poison しない。
    #[test]
    fn residual_rejections_happen_before_any_part() {
        let (tape, mut store, c) = setup_with(Fault::None, &tel_shapes());
        let (x, y) = io(&tape, &store);
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let mha = || mha_at(&leaves, 0);
        let ln = |at| ln_at(&leaves, at);
        let invalid_cases: Vec<(&str, Vec<ResidentChainNode<'_, '_>>)> = vec![
            ("first node", vec![res_at(0), mha()]),
            ("start == position", vec![mha(), res_at(1)]),
            ("start > position", vec![mha(), res_at(2)]),
        ];
        for (name, nodes) in &invalid_cases {
            let r = go_nodes(&tape, &mut store, (&x, &y), nodes, ChainLoss::Mse);
            assert!(
                matches!(r, Err(BackendError::InvalidArgument(_))),
                "{name}: {r:?}"
            );
        }
        let unsupported_cases: Vec<(&str, Vec<ResidentChainNode<'_, '_>>)> = vec![
            (
                "overlapping start",
                vec![
                    mha(),
                    res_at(0),
                    ln(8),
                    lin_at(&leaves, 10, Activation::Relu),
                    res_at(0),
                ],
            ),
            (
                "nested start <= previous residual",
                vec![mha(), res_at(0), ln(8), res_at(1)],
            ),
            (
                "followed by a Linear",
                vec![mha(), res_at(0), lin_at(&leaves, 10, Activation::None)],
            ),
            ("followed by Flatten", vec![mha(), res_at(0), flat_at(1, 2)]),
        ];
        for (name, nodes) in &unsupported_cases {
            let r = go_nodes(&tape, &mut store, (&x, &y), nodes, ChainLoss::Mse);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{name}: {r:?}"
            );
        }
        // 幅の不一致（skip は E = 4、ブロック出力は HID = 6）。被覆を満たす別の store で確かめる。
        let mut shapes = mha_shapes();
        shapes.extend([vec![E, HID], vec![HID]]);
        let (tape2, mut store2, c2) = setup_with(Fault::None, &shapes);
        let (x2, y2) = io(&tape2, &store2);
        let leaves2 = store2.snapshot_resident_params(&tape2).unwrap();
        let nodes = [
            mha_at(&leaves2, 0),
            lin_at(&leaves2, 8, Activation::None),
            res_at(0),
        ];
        let r = go_nodes(&tape2, &mut store2, (&x2, &y2), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        assert!(calls(&c2).is_empty());
        store2.check_not_poisoned().unwrap();

        assert!(calls(&c).is_empty(), "{:?}", calls(&c));
        assert_eq!(store.step_count, 0);
        store.check_not_poisoned().unwrap();
    }

    /// Embedding 入力を skip にする残差（`start == 0`）と、Flatten より後ろの残差は `Unsupported`。
    #[test]
    fn residual_from_ids_and_after_flatten_are_unsupported() {
        let (tape, mut store, c) = setup_with(Fault::None, &flatten_chain_shapes());
        let x = seq_ids_x(&tape, &store);
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let cases: Vec<(&str, Vec<ResidentChainNode<'_, '_>>)> = vec![
            (
                "skip is the id input",
                vec![emb_at(&leaves), mha_at(&leaves, 1), res_at(0)],
            ),
            (
                "residual after Flatten",
                vec![
                    emb_at(&leaves),
                    mha_at(&leaves, 1),
                    flat_at(1, 2),
                    lin_at(&leaves, 9, Activation::Relu),
                    res_at(1),
                ],
            ),
        ];
        for (name, nodes) in &cases {
            let r = go_nodes(&tape, &mut store, (&x, &y), nodes, ChainLoss::Mse);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{name}: {r:?}"
            );
        }
        assert!(calls(&c).is_empty());
        store.check_not_poisoned().unwrap();
    }

    /// forward の残差が `Unsupported`（書き込み前）はそのまま返り、poison しない。
    #[test]
    fn residual_forward_unsupported_is_a_pre_write_failure() {
        let (store, c, r) = tel_run(Fault::ResUnsupported(0));
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.bwd) + count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_grad_fresh);
    }

    /// 合流の残差が `Unsupported`（勾配書き込み後。forward 2 回の次の 3 回目）は `KernelLaunchFailed` へ変換し poison する。
    #[test]
    fn residual_merge_unsupported_after_write_is_converted_and_poisons() {
        let (store, c, r) = tel_run(Fault::ResUnsupported(2));
        assert!(
            matches!(r, Err(BackendError::KernelLaunchFailed(_))),
            "{r:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
        assert_eq!(count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
        assert!(!store.train_chain_grad_fresh);
    }
    // ---- イシュー #4499: Mean（系列軸の平均）----

    /// slot 0〜7: MHA、8〜9: Linear `[E, OUT]`・`[OUT]`（Mean の後ろ）。
    fn mean_chain_shapes() -> Vec<Vec<usize>> {
        let mut v = mha_shapes();
        v.extend([vec![E, OUT], vec![OUT]]);
        v
    }

    fn mean_node<'a, 't>(dim: usize, keepdim: bool) -> ResidentChainNode<'a, 't> {
        ResidentChainNode::Mean { dim, keepdim }
    }

    /// MHA → Mean → Linear: 呼び出し順・各部品へ渡る明示 shape（Mean forward は `[B, L, E]`・backward は `[B, E]` と L）。
    #[test]
    fn mha_mean_linear_runs_with_explicit_shapes() {
        let (tape, mut store, c) = setup_with(Fault::None, &mean_chain_shapes());
        let x = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            mha_at(&leaves, 0),
            mean_node(1, false),
            lin_at(&leaves, 8, Activation::None),
        ];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "mha_fwd[2, 3, 4]",
                "mean_fwd[2, 3, 4]",
                "lin_fwd[2, 4]",
                "mse[2, 3]",
                "mse_bwd[2, 3]",
                "gemm_dw[2, 4]/[2, 3]:Transposed/RowMajor",
                "gemm_dx[2, 3]:Transposed",
                "mean_bwd[2, 4]/L3",
                "mha_bwd[2, 3, 4]",
                "sgd",
            ])
        );
        assert_eq!(store.step_count, 1);
        store.check_not_poisoned().unwrap();
    }

    /// 末尾の Mean（y は `[B, E]`）。
    #[test]
    fn mha_mean_at_the_end_uses_dpred_as_the_upstream() {
        let (tape, mut store, c) = setup_with(Fault::None, &mha_shapes());
        let x = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, E])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [mha_at(&leaves, 0), mean_node(1, false)];
        go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse).unwrap();
        assert_eq!(
            calls(&c),
            strs(&[
                "mha_fwd[2, 3, 4]",
                "mean_fwd[2, 3, 4]",
                "mse[2, 4]",
                "mse_bwd[2, 4]",
                "mean_bwd[2, 4]/L3",
                "mha_bwd[2, 3, 4]",
                "sgd",
            ])
        );
    }

    /// 範囲外の Mean は部品を 1 つも呼ばず、store を変えない。
    #[test]
    fn mean_rejections_happen_before_any_part() {
        let (tape, mut store, c) = setup_with(Fault::None, &mean_chain_shapes());
        let x = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let lin = || lin_at(&leaves, 8, Activation::None);
        let cases: Vec<(&str, Vec<ResidentChainNode<'_, '_>>)> = vec![
            (
                "dim = 2",
                vec![mha_at(&leaves, 0), mean_node(2, false), lin()],
            ),
            (
                "keepdim",
                vec![mha_at(&leaves, 0), mean_node(1, true), lin()],
            ),
            (
                "first node",
                vec![mean_node(1, false), mha_at(&leaves, 0), lin()],
            ),
            (
                "twice",
                vec![
                    mha_at(&leaves, 0),
                    mean_node(1, false),
                    mean_node(1, false),
                    lin(),
                ],
            ),
            (
                "with Flatten (Mean first)",
                vec![
                    mha_at(&leaves, 0),
                    mean_node(1, false),
                    flat_at(1, 2),
                    lin(),
                ],
            ),
            (
                "with Flatten (Flatten first)",
                vec![
                    mha_at(&leaves, 0),
                    flat_at(1, 2),
                    mean_node(1, false),
                    lin(),
                ],
            ),
            (
                "MHA after Mean",
                vec![mha_at(&leaves, 0), mean_node(1, false), mha_at(&leaves, 0)],
            ),
            (
                "Residual after Mean",
                vec![mha_at(&leaves, 0), mean_node(1, false), res_at(0)],
            ),
        ];
        for (name, nodes) in &cases {
            let r = go_nodes(&tape, &mut store, (&x, &y), nodes, ChainLoss::Mse);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{name}: {r:?}"
            );
        }
        assert!(calls(&c).is_empty(), "{:?}", calls(&c));
        assert_eq!(store.step_count, 0);
        store.check_not_poisoned().unwrap();
    }

    /// forward の Mean が `Unsupported`（書き込み前）はそのまま返り、poison しない。
    #[test]
    fn mean_forward_unsupported_is_a_pre_write_failure() {
        let (tape, mut store, c) = setup_with(Fault::MeanFwdUnsupported, &mean_chain_shapes());
        let x = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            mha_at(&leaves, 0),
            mean_node(1, false),
            lin_at(&leaves, 8, Activation::None),
        ];
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        store.check_not_poisoned().unwrap();
        assert_eq!(count(&c.bwd) + count(&c.sgd), 0);
        assert_eq!(store.step_count, 0);
    }

    /// backward の Mean が後段 Linear の dW 書き込み後に `Unsupported` なら `KernelLaunchFailed` へ変換し poison する。
    #[test]
    fn mean_backward_unsupported_after_write_is_converted_and_poisons() {
        let (tape, mut store, _c) = setup_with(Fault::MeanBwdUnsupported, &mean_chain_shapes());
        let x = store.upload_resident_input(&tape, &t(&[B, L, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [
            mha_at(&leaves, 0),
            mean_node(1, false),
            lin_at(&leaves, 8, Activation::None),
        ];
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse);
        assert!(
            matches!(r, Err(BackendError::KernelLaunchFailed(_))),
            "{r:?}"
        );
        assert!(matches!(
            store.check_not_poisoned(),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// MHA を含まない列の Mean は dense の計画が `Unsupported` で拒否し、部品を呼ばない。
    #[test]
    fn mean_without_mha_is_rejected_by_the_dense_planner() {
        let (tape, mut store, c) = setup_with(Fault::None, &[vec![E, OUT], vec![OUT]]);
        let x = store.upload_resident_input(&tape, &t(&[B, E])).unwrap();
        let y = store.upload_resident_input(&tape, &t(&[B, OUT])).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let nodes = [lin_at(&leaves, 0, Activation::None), mean_node(1, false)];
        let r = go_nodes(&tape, &mut store, (&x, &y), &nodes, ChainLoss::Mse);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert!(calls(&c).is_empty());
        store.check_not_poisoned().unwrap();
    }
}
