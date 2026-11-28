//! 常駐学習チェーンの Conv2d・MaxPool2d・Flatten・Linear ノード（イシュー #4381・#4384・#4385。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17 の #4381・#4384・#4385 の節）の事前検証と encode。
//!
//! # 役割と呼び出し文脈
//! 親モジュール `train_chain` の `precheck_train_chain_nodes`（事前検証）が Conv2d・MaxPool2d ノードを含む列を見つけると
//! [`DeviceParamStore::plan_conv_train_chain`] へ委譲し、`train_step_device_chain_nodes_once` が
//! [`DeviceParamStore::encode_conv_train_chain`] を Linear・LayerNorm 用の `encode_train_chain` の代わりに
//! 呼ぶ。SGD の更新・`step_count`・世代・poison の判定・バッファ退避は親の尾部を共有する（二重に書かない）。
//! 部品は `BackendOps::conv2d_forward_device_tracked`（#4380）・`conv2d_backward_weight_device_tracked`・
//! `conv2d_backward_input_device_tracked`（#4381）・`max_pool2d_forward_device_tracked`・
//! `max_pool2d_backward_device_tracked`（#4384。勝者の索引は持たず backward が入力から再計算する）。
//! Flatten 後の Linear は dense チェーンと同じ `linear_forward_device_tracked`・
//! `gemm_fp32_strict_into_device_tracked` と、行優先の d_input を作る `gemm_resident_lhs_device_tracked`
//! （#4385。下記）を使う。いずれも CPU が実装し、CUDA は Conv2d forward（#4502）・backward（#4503）と MaxPool2d の 2 部品（#4504）が、Metal は Conv2d forward（#4513）・backward（#4514）と MaxPool2d の 2 部品（#4515）が実装済み（実機 bit 比較は未検証。CUDA は #4509）。ROCm は既定の `Unsupported`。
//!
//! # 範囲（これ以外は書き込み・デバイス演算の前に型付きエラー）
//! - 層列は「Conv2d・MaxPool2d の並び」＋「Flatten 1 回＋Linear の並び（任意）」だけ。Flatten なしの
//!   Conv2d→Linear 混在・LayerNorm・Embedding は `Unsupported`。先頭ノードは Conv2d でなければならない
//!   （先頭の MaxPool2d は `Unsupported`）。MaxPool2d は Conv2d または MaxPool2d の直後に置け、Flatten なしなら
//!   末尾にも置ける。`H·W <= i32::MAX` を Tape と同じ条件で計画段階に検査する
//! - Flatten は `start_dim == 1`・`end_dim == 3`（`[N, C, H, W]` → `[N, C·H·W]`）だけで、Conv・Pool 領域の直後に
//!   1 回だけ置け、直後に Linear が 1 つ以上要る。Flatten は計画上の層にせず、直後の Linear の入力 shape
//!   `[N, F]` として吸収する（metadata だけの reshape。forward は直前の出力バッファの shape を
//!   `DeviceBuffer::reshape_in_place` で付け替える。データは動かない）。Linear の活性化は `None`・`Relu` だけ
//! - Flatten 境界の Linear の d_input は `gemm_resident_lhs_device_tracked(g [m,n], W [k,n], Transposed)` が返す
//!   **行優先 `[m, k]`**（dense チェーンの転置格納 `[k, m]` は使わない。Conv の dW・dX と MaxPool の backward が
//!   行優先 4 次元しか読めないため）。GPU 実装（U・M 系）もこの 2 点（metadata-only の Flatten・行優先 dX）に従う
//! - 損失は MSE（mean）、または CrossEntropy（mean。#4489）。CE は最終出力が rank 2（Flatten→Linear で終わる列）
//!   に限り、目標は `upload_class_targets` のハンドルで C は最終 Linear の幅（dense と共有の
//!   `check_class_target_handle`）。rank 4 の最終出力は演算発行前に `InvalidArgument`
//! - 活性化は `None`・`Relu` だけ（それ以外は `Unsupported`。末尾の `Relu` は `allow_final_activation` に従う）
//! - `x` は rank 4 `[N, Cin, H, W]`・`N > 0`・出力 numel > 0。MSE の `y` の shape は最終出力と完全一致
//! - バッファ再利用（`_into`）と Graph capture は使わない（部品は層ごとに確保する）
//!
//! # 失敗の境界（A08。親モジュールの doc と同じ契約）
//! 最初の dW を勾配バッファへ書く前の `Unsupported`（forward・損失・末尾 ReLU マスク・最終層の dW 部品）は
//! そのまま返り poison しない。書き込み後の `Unsupported`（dX・中間の ReLU マスク・前段の dW）は入口を問わず
//! `KernelLaunchFailed` へ変換する（Tape 経路への全体フォールバック条件と区別する。LayerNorm と同じ）。

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DeviceMatrixLayout, MseReduction, Pool2dParams,
    ShapeError, conv2d_out_shape, flatten_out_shape, pool2d_out_shape,
};

use crate::optim::resident_input::ResidentInput;
use crate::tape::Tape;

use super::{
    ChainLoss, ChainScratch, DeviceParamStore, EncodeFailure, PART_CE, PART_CE_BWD, PART_MSE,
    PART_MSE_BWD, ResidentChainNode, check_class_target_handle, invalid, produce_act_backward,
    produce_part,
};

/// 層の種別ごとの計画（Conv2d は重み slot・活性化を持ち、MaxPool2d はパラメータだけを持つ）。
#[derive(Debug, Clone)]
pub(super) enum ConvTrainOp {
    Conv {
        w_slot: usize,
        b_slot: Option<usize>,
        params: Conv2dParams,
        act: Activation,
    },
    MaxPool {
        params: Pool2dParams,
    },
    /// Flatten 以降の Linear（#4385）。`flatten_before` が真の層は直前の出力（rank 4）を `in_shape`（`[N, F]`）へ
    /// reshape してから読む（Flatten の吸収先）。
    Linear {
        w_slot: usize,
        b_slot: Option<usize>,
        act: Activation,
        flatten_before: bool,
    },
}

impl ConvTrainOp {
    /// 再利用鍵の種別コード（dense の 0〜3 と衝突させない。Conv は従来どおり 3、MaxPool は 4、Linear は 5）。
    pub(super) fn kind_code(&self) -> u8 {
        match self {
            Self::Conv { .. } => 3,
            Self::MaxPool { .. } => 4,
            Self::Linear { .. } => 5,
        }
    }
}

/// 検証済みの Conv2d・MaxPool2d・Linear 1 層分の計画。
#[derive(Debug, Clone)]
pub(super) struct ConvTrainLayer {
    pub(super) op: ConvTrainOp,
    /// この層の入力 shape（Conv・Pool は `[N, Cin, H, W]`、Linear は `[N, k]`）。
    pub(super) in_shape: Vec<usize>,
    /// この層の出力 shape（Conv・Pool は `[N, Cout, Hout, Wout]`、Linear は `[N, n]`）。
    pub(super) out_shape: Vec<usize>,
}

/// ノード列の位置の状態機械（`plan_conv_train_chain` の検査用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChainPos {
    Start,
    ConvRegion,
    AfterFlatten,
    LinearRegion,
}

/// 書き込み後の `Unsupported` を、書き込み前のそれ（Tape 経路への全体フォールバック条件）と区別できる
/// `KernelLaunchFailed` へ変換する。
fn after_write(e: BackendError, written: bool, what: &str) -> BackendError {
    match e {
        BackendError::Unsupported(msg) if written => BackendError::KernelLaunchFailed(format!(
            "DeviceParamStore::train_step_device_chain: {what} reported Unsupported after \
             the gradient write (do not fall back): {msg}"
        )),
        other => other,
    }
}

impl DeviceParamStore {
    /// Conv2d ノード列の事前検証（`self` を変更せず、デバイス演算を 1 つも積まない）。層の並び・活性化・
    /// 形状の連鎖・損失と目標の整合・パラメータ被覆を確かめ、encode に必要な情報だけを返す。
    pub(super) fn plan_conv_train_chain<'t>(
        &self,
        tape: &Tape,
        x: &ResidentInput,
        y: &ResidentInput,
        nodes: &[ResidentChainNode<'_, 't>],
        loss_kind: ChainLoss,
        allow_final_activation: bool,
    ) -> Result<Vec<ConvTrainLayer>, BackendError> {
        let last = nodes.len().saturating_sub(1);
        let mut seen = vec![false; self.layout.len()];
        let mut layers: Vec<ConvTrainLayer> = Vec::with_capacity(nodes.len());
        // 位置の状態機械（Start → ConvRegion → [Flatten] → LinearRegion）。Flatten は 1 回だけ。
        let mut pos = ChainPos::Start;
        // 先に構造（種別・活性化・テープ）を確かめ、形状はあとで連鎖させる。
        for (i, node) in nodes.iter().enumerate() {
            let (weight, bias, params, act) = match node {
                ResidentChainNode::Conv2d {
                    weight,
                    bias,
                    params,
                    act,
                } => {
                    if !matches!(pos, ChainPos::Start | ChainPos::ConvRegion) {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: a Conv2d node cannot follow \
                              Flatten or Linear"
                                .to_string(),
                        ));
                    }
                    pos = ChainPos::ConvRegion;
                    (weight, bias, params, act)
                }
                ResidentChainNode::MaxPool2d { params } => {
                    // 先頭の MaxPool2d は範囲外（Conv2d の出力を受ける位置にだけ置ける）。
                    if i == 0 {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: a MaxPool2d node cannot be \
                              the first node of a chain (it must follow a Conv2d)"
                                .to_string(),
                        ));
                    }
                    if pos != ChainPos::ConvRegion {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: a MaxPool2d node cannot follow \
                              Flatten or Linear"
                                .to_string(),
                        ));
                    }
                    layers.push(ConvTrainLayer {
                        op: ConvTrainOp::MaxPool {
                            params: (*params).clone(),
                        },
                        in_shape: Vec::new(),
                        out_shape: Vec::new(),
                    });
                    continue;
                }
                ResidentChainNode::Flatten { start_dim, end_dim } => {
                    if pos != ChainPos::ConvRegion {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: Flatten must directly follow \
                              a Conv2d/MaxPool2d node and appear only once"
                                .to_string(),
                        ));
                    }
                    // Conv・Pool 領域の出力は常に rank 4。`[N, C, H, W]` → `[N, C·H·W]` だけを受ける。
                    if (*start_dim, *end_dim) != (1, 3) {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: Flatten supports only \
                              start_dim = 1 and end_dim = 3, got ({start_dim}, {end_dim})"
                        )));
                    }
                    pos = ChainPos::AfterFlatten;
                    continue;
                }
                ResidentChainNode::Linear { weight, bias, act } => {
                    if !matches!(pos, ChainPos::AfterFlatten | ChainPos::LinearRegion) {
                        return Err(BackendError::Unsupported(
                            "DeviceParamStore::train_step_device_chain: Linear after Conv2d/MaxPool2d \
                              needs a Flatten node in between (Conv2d -> Flatten -> Linear)"
                                .to_string(),
                        ));
                    }
                    if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                        return Err(BackendError::TapeMismatch);
                    }
                    if weight.store_id != self.store_id
                        || bias.is_some_and(|b| b.store_id != self.store_id)
                    {
                        return Err(invalid(format!(
                            "Linear layer {i} parameter belongs to a different DeviceParamStore \
                              (store_id mismatch)"
                        )));
                    }
                    let act_ok = match act {
                        Activation::None => true,
                        Activation::Relu => i != last || allow_final_activation,
                        _ => false,
                    };
                    if !act_ok {
                        return Err(BackendError::Unsupported(format!(
                            "DeviceParamStore::train_step_device_chain: Linear layer {i} activation \
                              {act:?} is unsupported after Flatten (None or Relu only; a final Relu \
                              needs an entry that allows final activations)"
                        )));
                    }
                    for slot in std::iter::once(weight.slot).chain(bias.map(|b| b.slot)) {
                        match seen.get_mut(slot) {
                            Some(flag) if !*flag => *flag = true,
                            Some(_) => {
                                return Err(invalid(format!(
                                    "parameter slot {slot} is used more than once (weight tying is \
                                      unsupported)"
                                )));
                            }
                            None => {
                                return Err(invalid(format!(
                                    "parameter slot {slot} is out of range"
                                )));
                            }
                        }
                    }
                    layers.push(ConvTrainLayer {
                        op: ConvTrainOp::Linear {
                            w_slot: weight.slot,
                            b_slot: bias.map(|b| b.slot),
                            act: *act,
                            flatten_before: pos == ChainPos::AfterFlatten,
                        },
                        in_shape: Vec::new(),
                        out_shape: Vec::new(),
                    });
                    pos = ChainPos::LinearRegion;
                    continue;
                }
                _ => {
                    return Err(BackendError::Unsupported(
                        "DeviceParamStore::train_step_device_chain: mixing Conv2d/MaxPool2d with \
                          LayerNorm, Embedding, Residual or MultiheadAttention is not supported"
                            .to_string(),
                    ));
                }
            };
            if weight.tape_id != tape.id || bias.is_some_and(|b| b.tape_id != tape.id) {
                return Err(BackendError::TapeMismatch);
            }
            // 別の `DeviceParamStore` の葉は、slot が被覆条件を満たしても自 store のパラメータへ黙って
            // 置き換わって更新されるため、計画段階で拒否する（Linear 経路・`checked_resident_buffer` の
            // 所有元検証契約と同じ。A08）。
            if weight.store_id != self.store_id || bias.is_some_and(|b| b.store_id != self.store_id)
            {
                return Err(invalid(format!(
                    "Conv2d layer {i} parameter belongs to a different DeviceParamStore \
                      (store_id mismatch)"
                )));
            }
            let act_ok = match act {
                Activation::None => true,
                Activation::Relu => i != last || allow_final_activation,
                _ => false,
            };
            if !act_ok {
                return Err(BackendError::Unsupported(format!(
                    "DeviceParamStore::train_step_device_chain: Conv2d layer {i} activation {act:?} \
                      is unsupported (None or Relu only; a final Relu needs an entry that allows \
                      final activations)"
                )));
            }
            for slot in std::iter::once(weight.slot).chain(bias.map(|b| b.slot)) {
                match seen.get_mut(slot) {
                    Some(flag) if !*flag => *flag = true,
                    Some(_) => {
                        return Err(invalid(format!(
                            "parameter slot {slot} is used more than once (weight tying is \
                              unsupported)"
                        )));
                    }
                    None => {
                        return Err(invalid(format!("parameter slot {slot} is out of range")));
                    }
                }
            }
            layers.push(ConvTrainLayer {
                op: ConvTrainOp::Conv {
                    w_slot: weight.slot,
                    b_slot: bias.map(|b| b.slot),
                    params: (*params).clone(),
                    act: *act,
                },
                in_shape: Vec::new(),
                out_shape: Vec::new(),
            });
        }
        if pos == ChainPos::AfterFlatten {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: Flatten must be followed by a Linear node"
                    .to_string(),
            ));
        }
        if seen.iter().any(|s| !s) {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: steps do not cover every parameter \
                 of the store (the gradient workspace would keep stale values)"
                    .to_string(),
            ));
        }
        if x.shape().first().copied().unwrap_or(0) == 0 {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: empty batch (m == 0) is unsupported"
                    .to_string(),
            ));
        }
        // 形状の連鎖（weight の rank・kernel・bias の shape・`conv2d_out_shape`）。
        let mut shape = x.shape().to_vec();
        for l in &mut layers {
            let out = match &l.op {
                ConvTrainOp::Conv {
                    w_slot,
                    b_slot,
                    params,
                    ..
                } => {
                    let w = self.checked_resident_buffer(self.store_id, *w_slot)?;
                    let ws = w.shape();
                    if ws.len() != 4 {
                        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                            expected: 4,
                            actual: ws.len(),
                        }));
                    }
                    if [ws[2], ws[3]] != params.kernel_size() {
                        return Err(invalid(
                            "Conv2d weight kernel size does not match Conv2dParams".to_string(),
                        ));
                    }
                    let out = conv2d_out_shape(&shape, ws, params)
                        .map_err(BackendError::ShapeMismatch)?;
                    if let Some(s) = b_slot {
                        let b = self.checked_resident_buffer(self.store_id, *s)?;
                        if b.shape() != [ws[0]] {
                            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                                lhs: b.shape().to_vec(),
                                rhs: vec![ws[0]],
                            }));
                        }
                    }
                    out
                }
                ConvTrainOp::MaxPool { params } => {
                    let out =
                        pool2d_out_shape(&shape, params).map_err(BackendError::ShapeMismatch)?;
                    // Tape の `Var::max_pool2d` と同じ条件（`H·W <= i32::MAX`）。部品を 1 つも発行する前に拒否する。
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
                    out
                }
                ConvTrainOp::Linear {
                    w_slot,
                    b_slot,
                    flatten_before,
                    ..
                } => {
                    // Flatten の吸収: `[N, C, H, W]` → `[N, C·H·W]`（Tape の `Var::flatten` と同じ
                    // `flatten_out_shape`。判定の迂回経路を作らない）。
                    if *flatten_before {
                        shape =
                            flatten_out_shape(&shape, 1, 3).map_err(BackendError::ShapeMismatch)?;
                    }
                    let w = self.checked_resident_buffer(self.store_id, *w_slot)?;
                    let (k, n) = match w.shape() {
                        [k, n] => (*k, *n),
                        other => {
                            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                                expected: 2,
                                actual: other.len(),
                            }));
                        }
                    };
                    if shape.len() != 2 || shape[1] != k {
                        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                            lhs: shape.clone(),
                            rhs: w.shape().to_vec(),
                        }));
                    }
                    if let Some(s) = b_slot {
                        let b = self.checked_resident_buffer(self.store_id, *s)?;
                        if b.shape() != [n] {
                            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                                lhs: b.shape().to_vec(),
                                rhs: vec![n],
                            }));
                        }
                    }
                    vec![shape[0], n]
                }
            };
            l.in_shape = shape;
            l.out_shape = out.clone();
            shape = out;
        }
        if shape.iter().product::<usize>() == 0 {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::train_step_device_chain: zero-width output is unsupported"
                    .to_string(),
            ));
        }
        match loss_kind {
            ChainLoss::Mse => {
                if y.shape() != shape.as_slice() {
                    return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                        lhs: y.shape().to_vec(),
                        rhs: shape,
                    }));
                }
            }
            ChainLoss::CrossEntropy => {
                // CE の logits は `[N, C]`（class 軸 1。ホスト `fit` と同じ）。rank 4 の最終出力
                // （Flatten なしで終わる列）は意味論が無いので、演算発行前に拒否する（#4489）。
                if shape.len() != 2 {
                    return Err(invalid(format!(
                        "CrossEntropy on a Conv2d chain needs rank-2 logits (end the chain with \
                         Flatten -> Linear), got final shape {shape:?}"
                    )));
                }
                check_class_target_handle(shape[0], y, shape[1])?;
            }
        }
        Ok(layers)
    }

    /// forward → MSE → dPred →（層を後ろから）ReLU マスク・dW（＋db）・dX を encode のみで積む。SGD は呼ばない。
    /// 生成したバッファ（loss 含む）は成否に依らず `scratch` へ置く（呼び出し側が GPU 完了まで保持する）。
    pub(super) fn encode_conv_train_chain(
        &self,
        ops: &dyn BackendOps,
        io: (&ResidentInput, &ResidentInput),
        layers: &[ConvTrainLayer],
        grad: &mut DeviceBuffer<f32>,
        loss: (ChainLoss, f32),
        scratch: &mut ChainScratch,
    ) -> Result<(), EncodeFailure> {
        let (x, y) = io;
        let (loss_kind, scale) = loss;
        let token = &self.failure_token;
        let mut written = false;
        let n_layers = layers.len();
        let x_buf = x.buffer();
        let y_buf = y.buffer();

        // forward（層ごとに確保。出力はマスク元・次層の dW 入力として全部保持する）。
        scratch.outs.reserve(n_layers);
        for (i, l) in layers.iter().enumerate() {
            let out = match &l.op {
                ConvTrainOp::Conv {
                    w_slot,
                    b_slot,
                    params,
                    act,
                } => {
                    let w = self
                        .checked_resident_buffer(self.store_id, *w_slot)
                        .map_err(|e| (e, written))?;
                    let b = match b_slot {
                        Some(s) => Some(
                            self.checked_resident_buffer(self.store_id, *s)
                                .map_err(|e| (e, written))?,
                        ),
                        None => None,
                    };
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    ops.conv2d_forward_device_tracked(src, w, b, params, *act, token)
                        .map_err(|e| (e, written))?
                }
                ConvTrainOp::MaxPool { params } => {
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    ops.max_pool2d_forward_device_tracked(src, params, token)
                        .map_err(|e| (e, written))?
                }
                ConvTrainOp::Linear {
                    w_slot,
                    b_slot,
                    act,
                    flatten_before,
                } => {
                    // Flatten の吸収（#4385）。直前の rank 4 出力の shape メタデータだけを `[N, F]` へ付け替える
                    // （データは動かさない）。以後この出力を読む箇所（ReLU マスク・Pool backward・Conv の dW）は
                    // いずれも明示 shape の view で読むので影響しない。計画段階で numel の一致は検証済み。
                    if *flatten_before {
                        scratch.outs[i - 1]
                            .reshape_in_place(&l.in_shape)
                            .map_err(|e| (e, written))?;
                    }
                    let w = self
                        .checked_resident_buffer(self.store_id, *w_slot)
                        .map_err(|e| (e, written))?;
                    let b = match b_slot {
                        Some(s) => Some(
                            self.checked_resident_buffer(self.store_id, *s)
                                .map_err(|e| (e, written))?,
                        ),
                        None => None,
                    };
                    // 計画段階で先頭は Conv2d と確定しているので `i >= 1`。
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    // dense チェーンと同じ部品・同じ引数（`None`・`Relu` は epilogue 融合）。
                    ops.linear_forward_device_tracked(src, w, b, *act, token)
                        .map_err(|e| (e, written))?
                }
            };
            scratch.outs.push(out);
        }

        // 損失と dPred（MSE・mean、または CE・mean。親の `encode_train_chain` と同じ部品・同じ引数。#4489）。
        let pred = &scratch.outs[n_layers - 1];
        let reuse_loss = scratch.reuse.loss.take();
        let (loss_part, bwd_part) = match loss_kind {
            ChainLoss::Mse => (PART_MSE, PART_MSE_BWD),
            ChainLoss::CrossEntropy => (PART_CE, PART_CE_BWD),
        };
        let mut into_loss = |o: &mut DeviceBuffer<f32>| match loss_kind {
            ChainLoss::Mse => {
                ops.mse_loss_device_into_tracked(pred, y_buf, MseReduction::Mean, o, token)
            }
            ChainLoss::CrossEntropy => {
                ops.cross_entropy_loss_device_into_tracked(pred, y_buf, o, token)
            }
        };
        let mut alloc_loss = || match loss_kind {
            ChainLoss::Mse => ops.mse_loss_device_tracked(pred, y_buf, MseReduction::Mean, token),
            ChainLoss::CrossEntropy => ops.cross_entropy_loss_device_tracked(pred, y_buf, token),
        };
        scratch.loss = Some(
            produce_part(
                loss_part,
                &mut scratch.caps,
                reuse_loss,
                &mut scratch.hold,
                &mut into_loss,
                &mut alloc_loss,
            )
            .map_err(|e| (e, written))?,
        );
        let reuse_dpred = scratch.reuse.dpred.take();
        scratch.dpred = Some(
            produce_part(
                bwd_part,
                &mut scratch.caps,
                reuse_dpred,
                &mut scratch.hold,
                &mut |o| match loss_kind {
                    ChainLoss::Mse => {
                        ops.mse_loss_backward_device_into_tracked(pred, y_buf, scale, o, token)
                    }
                    ChainLoss::CrossEntropy => ops.cross_entropy_loss_backward_device_into_tracked(
                        pred, y_buf, scale, o, token,
                    ),
                },
                &mut || match loss_kind {
                    ChainLoss::Mse => {
                        ops.mse_loss_backward_device_tracked(pred, y_buf, scale, token)
                    }
                    ChainLoss::CrossEntropy => {
                        ops.cross_entropy_loss_backward_device_tracked(pred, y_buf, scale, token)
                    }
                },
            )
            .map_err(|e| (e, written))?,
        );

        for i in (0..n_layers).rev() {
            let l = &layers[i];
            // この層の出力についての勾配: 最終層は dPred、それ以外は直後の層の dX（どちらも行優先 4 次元）。
            let g_out = if i == n_layers - 1 {
                scratch.dpred.as_ref()
            } else {
                scratch.conv_dx.last()
            }
            .ok_or_else(|| {
                (
                    invalid("gradient chain buffer is missing (internal error)".to_string()),
                    written,
                )
            })?;
            let (w_slot, b_slot, params, act) = match &l.op {
                ConvTrainOp::Conv {
                    w_slot,
                    b_slot,
                    params,
                    act,
                } => (*w_slot, *b_slot, params, *act),
                ConvTrainOp::Linear {
                    w_slot,
                    b_slot,
                    act,
                    ..
                } => {
                    let (m, n) = (l.out_shape[0], l.out_shape[1]);
                    // ReLU は forward 出力でマスクする（`g` は行優先 `[m, n]`。dense チェーンの転置格納とは違い、
                    // Flatten 境界の Conv・Pool が行優先 4 次元しか読めないため d_input を行優先で作る）。
                    let g_pre: &DeviceBuffer<f32> = if *act == Activation::Relu {
                        let flat = [m, n];
                        let g_view =
                            DeviceBufferView::new(g_out, 0, &flat).map_err(|e| (e, written))?;
                        let v_view = DeviceBufferView::new(&scratch.outs[i], 0, &flat)
                            .map_err(|e| (e, written))?;
                        let masked = produce_act_backward(
                            ops,
                            token,
                            &mut scratch.caps,
                            &mut scratch.hold,
                            None,
                            Activation::Relu,
                            g_view,
                            DeviceMatrixLayout::RowMajor,
                            v_view,
                        )
                        .map_err(|e| (after_write(e, written, "Linear ReLU mask"), written))?;
                        scratch.gm.push(masked);
                        scratch.gm.last().ok_or_else(|| {
                            (
                                invalid("mask buffer is missing (internal error)".to_string()),
                                written,
                            )
                        })?
                    } else {
                        g_out
                    };
                    let g_view =
                        DeviceBufferView::new(g_pre, 0, &l.out_shape).map_err(|e| (e, written))?;
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    let src_view =
                        DeviceBufferView::new(src, 0, &l.in_shape).map_err(|e| (e, written))?;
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
                        .map_err(|e| {
                            (after_write(e, written, "Linear weight backward"), written)
                        })?;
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
                    // d_input = g · Wᵀ（行優先 `[m, k]`）。`gemm_resident_lhs` の `W @ op(B)` 形で g を左・W を
                    // 右（Transposed）に置く。Tape の `matmul_vjp` の `da` と同じ NT 核を呼ぶ。
                    let w = self
                        .checked_resident_buffer(self.store_id, *w_slot)
                        .map_err(|e| (e, written))?;
                    let dx = ops
                        .gemm_resident_lhs_device_tracked(
                            g_view,
                            w,
                            DeviceMatrixLayout::Transposed,
                            token,
                        )
                        .map_err(|e| (after_write(e, written, "Linear input backward"), written))?;
                    scratch.conv_dx.push(dx);
                    continue;
                }
                ConvTrainOp::MaxPool { params } => {
                    // forward 入力と g から dX を作る（索引は部品が再計算する）。先頭は必ず Conv2d なので `i >= 1`。
                    let g_view =
                        DeviceBufferView::new(g_out, 0, &l.out_shape).map_err(|e| (e, written))?;
                    let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
                    let in_view =
                        DeviceBufferView::new(src, 0, &l.in_shape).map_err(|e| (e, written))?;
                    let dx = ops
                        .max_pool2d_backward_device_tracked(in_view, g_view, params, token)
                        .map_err(|e| (after_write(e, written, "MaxPool2d backward"), written))?;
                    scratch.conv_dx.push(dx);
                    continue;
                }
            };
            let per_sample: usize = l.out_shape[1..].iter().product();
            // ReLU は forward 出力でマスクする（`g` は `[N, C·H·W]` の行優先ビュー。同じ numel の別 shape）。
            let g_pre: &DeviceBuffer<f32> = if act == Activation::Relu {
                let flat = [l.out_shape[0], per_sample];
                let g_view = DeviceBufferView::new(g_out, 0, &flat).map_err(|e| (e, written))?;
                let out_buf = &scratch.outs[i];
                let v_view = DeviceBufferView::new(out_buf, 0, &flat).map_err(|e| (e, written))?;
                let masked = produce_act_backward(
                    ops,
                    token,
                    &mut scratch.caps,
                    &mut scratch.hold,
                    None,
                    Activation::Relu,
                    g_view,
                    DeviceMatrixLayout::RowMajor,
                    v_view,
                )
                .map_err(|e| (after_write(e, written, "ReLU mask"), written))?;
                scratch.gm.push(masked);
                scratch.gm.last().ok_or_else(|| {
                    (
                        invalid("mask buffer is missing (internal error)".to_string()),
                        written,
                    )
                })?
            } else {
                g_out
            };
            let g_view = DeviceBufferView::new(g_pre, 0, &l.out_shape).map_err(|e| (e, written))?;
            let src = if i == 0 { x_buf } else { &scratch.outs[i - 1] };
            let in_view = DeviceBufferView::new(src, 0, &l.in_shape).map_err(|e| (e, written))?;
            let w_off = self.layout[w_slot].offset;
            let b_off = b_slot.map(|s| self.layout[s].offset);
            ops.conv2d_backward_weight_device_tracked(
                in_view,
                g_view,
                params,
                grad,
                (w_off, b_off),
                token,
            )
            .map_err(|e| (after_write(e, written, "Conv2d weight backward"), written))?;
            written = true;
            if i == 0 {
                // 第 1 層の dX は使わないので計算しない。
                continue;
            }
            let w = self
                .checked_resident_buffer(self.store_id, w_slot)
                .map_err(|e| (e, written))?;
            let dx = ops
                .conv2d_backward_input_device_tracked(w, g_view, &l.in_shape, params, token)
                .map_err(|e| (after_write(e, written, "Conv2d input backward"), written))?;
            scratch.conv_dx.push(dx);
        }
        Ok(())
    }
}
