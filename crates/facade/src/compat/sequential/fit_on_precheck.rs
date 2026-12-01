//! `Sequential::fit_on` 系の GPU 固有の静的事前検査（E1）のうち、モデル構造に関わる部分
//! （イシュー #4375。`docs/compat-gpu-fit-entry-decision.md` §4 E1・§9 段階 1）。
//!
//! # 役割
//! - 層の許可リスト判定: 段階 1 の表（Linear と ReLU・Sigmoid・Tanh・GELU）以外を
//!   `BackendError::Unsupported` で拒否し、通る場合は Linear ごとの結線計画
//!   （[`FitOnLayerPlan`]）を返す。`LayerSpec` を `_` 腕なしの網羅 match で分類するため、
//!   新しい層を足すとここがコンパイルエラーになり、判定の更新が強制される（許可リスト方式。
//!   `contains_resident_unsupported_layer` は拒否リスト方式で素通りがあるため、多層防御の
//!   併用にとどめる）。
//! - 常駐チェーンの静的検証（[`FitOnLayerPlan::check_chain_static`]）: チェーンの `plan_train_chain` が
//!   データを見ずに `Unsupported` にする条件（末尾以外に活性化がない中間 Linear・最終出力幅 0）を、
//!   autodiff の同じ述語（`check_chain_static_layout`）で判定する。述語が 1 か所のため両者は食い違わない。
//! - eval 経路（検証データ）の静的判定: `build_device_chain_steps` に相当する条件を store なしで
//!   判定する。ただし E1 は恒等層（p = 0 の Dropout 系）を除いた計画を検査するため
//!   `Linear → Dropout(0)` を通すのに対し、既存ビルダーは元の層列を見て `None` を返すという差がある。
//!   その計画は GPU の検証（`fit_on_evaluate`）が `chain_steps` として使う（#4377 で結線済み）。
//! - 段階 2（CNN。#4494）: Conv2d・MaxPool2d・Flatten を含む計画は CNN 経路（[`FitOnRoute::Conv`]）になり、
//!   CPU・CUDA・Metal が通る（[`DeviceFitCaps::cnn_layers`]。CUDA は #4510、Metal は #4521 で解除。CNN・ノード経路の Adam は CPU だけ）。静的規則は `Sequential::fit_on_conv_nodes`、store の生成は
//!   `init_fit_on_param_store`（P5 の公開入口は変えない）。
//! - デバイス能力（`MemoryOps`）の判定。
//!
//! # 呼び出し元
//! `compat/training.rs` の `fit_with_callbacks_named_path_to`（E1 の差し込み位置）だけ。
//! store の生成・転送・モデルとロガーへの副作用は一切ない（副作用なしの純関数）。
//! 計画からチェーンの `ChainStep` を組むのは #4376 の担当。

use super::fit_on_nodes::{self, FitOnNode};
use super::fit_on_report::FitOnFindings;
use super::*;
use crate::compat::Loss;
use fandhe_ai_autodiff::optim::DeviceParamStore;
use fandhe_ai_autodiff::optim::resident_train_chain::check_chain_static_layout;
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Device, Pool2dParams};

/// 結線計画の 1 要素（Linear 1 層と、その直後の活性化 1 つ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compat) struct FitOnLinearStep {
    /// `inner.layers()` 上の Linear 層の添字。
    pub(in crate::compat) layer_index: usize,
    /// bias を持つか（leaves の消費数が変わる）。
    pub(in crate::compat) has_bias: bool,
    /// 出力幅（重みの形状 `[in, out]` の `out`。最終層の幅 0 の静的拒否に使う）。
    pub(in crate::compat) out_features: usize,
    /// 直後の活性化（無ければ `Activation::None`）。
    pub(in crate::compat) activation: Activation,
}

/// E1 を通ったモデルの結線計画（p = 0 の Dropout 系は恒等写像として列から外してある）。
#[derive(Debug, Clone, PartialEq)]
pub(in crate::compat) struct FitOnLayerPlan {
    /// 経路。Dense（段階 1）のとき `steps` が結線計画、Conv（段階 2・CNN）のとき `steps` は空で
    /// [`FitOnRoute::Conv`] のノード列が結線計画になる（#4494）。ノード経路（#4495）のときは
    /// `route` は `Dense` のまま `nodes` が `Some` になる（`steps` は空）。
    pub(in crate::compat) route: FitOnRoute,
    /// Linear 経路（段階 1。Linear と直後の活性化だけ）の結線計画。ノード経路・CNN 経路のときは空。
    pub(in crate::compat) steps: Vec<FitOnLinearStep>,
    /// ノード経路（LayerNorm・Embedding・MHA を 1 つ以上含むモデル。イシュー #4495）の計画。
    /// `Some` のとき `steps` は空で、学習・検証・要約・幅の判定はこちらを使う。Linear だけのモデルは
    /// 従来どおり `None`（挙動を変えない）。
    pub(in crate::compat) nodes: Option<Vec<FitOnNode>>,
    /// ホスト forward が形状検査をする層（Linear と、p = 0 でも rank 4 を要求する Dropout2d）を
    /// 元の層順に並べたもの。`run_fit_on` が「ホストの `fit` と同じ形状エラー」を同じバッチ位置で返す
    /// ために使う（決定記録 §9。恒等層を列から外した `steps` だけでは再現できない）。
    pub(in crate::compat) forward_checks: Vec<ForwardCheck>,
}

/// 結線計画の経路（#4494）。
#[derive(Debug, Clone, PartialEq)]
pub(in crate::compat) enum FitOnRoute {
    /// 段階 1: Linear と活性化の列（`ChainStep` 列のチェーン）。
    Dense,
    /// 段階 2: Conv2d・MaxPool2d・Flatten・Linear のノード列（`ResidentChainNode` 列のチェーン。CPU だけ）。
    Conv(Vec<FitOnConvNode>),
}

/// CNN 経路の結線計画の 1 ノード。`layer_index` は `inner.layers()` 上の添字（理由文用）。
/// パラメータ（`Conv2dParams`・`Pool2dParams`）は計画が所有し、チェーンのノードは参照で持つ
/// （`ResidentChainNode` が `Copy` を保つため）。
#[derive(Debug, Clone, PartialEq)]
pub(in crate::compat) enum FitOnConvNode {
    /// `act(conv2d(x, w) + b)`。`act` は `None`・`Relu` のみ。
    Conv2d {
        layer_index: usize,
        has_bias: bool,
        params: Conv2dParams,
        act: Activation,
    },
    MaxPool2d {
        layer_index: usize,
        params: Pool2dParams,
    },
    /// `flatten(1, 3)` だけを受ける。
    Flatten { layer_index: usize },
    /// Flatten の後の Linear。`act` は `None`・`Relu` のみ。
    Linear {
        layer_index: usize,
        has_bias: bool,
        out_features: usize,
        act: Activation,
    },
}

/// ホスト forward の形状検査の対象（[`FitOnLayerPlan::forward_checks`]）。
#[derive(Debug, Clone, PartialEq)]
pub(in crate::compat) enum ForwardCheck {
    /// Conv2d（`Var::conv2d` と同じ `conv2d_out_shape`）。
    Conv2d {
        weight_shape: Vec<usize>,
        params: Conv2dParams,
    },
    /// MaxPool2d（`Var::max_pool2d` と同じ `pool2d_out_shape`）。
    MaxPool2d { params: Pool2dParams },
    /// Flatten（`Var::flatten` と同じ `flatten_out_shape`）。
    Flatten { start_dim: usize, end_dim: usize },
    /// Linear（重み `[in, out]`）。入力は rank 2 で列数が `in` と一致する必要がある。
    Linear {
        in_features: usize,
        out_features: usize,
    },
    /// p = 0 の Dropout2d。恒等写像だが `dropout2d_forward` は p = 0 でも rank 4 を要求する。
    Dropout2d,
    /// Embedding（イシュー #4495）。ids の shape の末尾へ `dim` を足す（`Embedding::forward`）。
    Embedding { dim: usize },
    /// LayerNorm（最終軸が `hidden` と一致する必要がある。`Var::layer_norm` の形状検査）。
    LayerNorm { hidden: usize },
    /// MultiheadAttention（rank 3 `[B, L, E]` で最終軸が `E`）。
    Mha { embed_dim: usize },
    /// Mean（#4499。`nn::Mean::forward` と同じ判定順: 軸範囲外 → 縮約長 0。ホストと同じ variant・payload）。
    Mean { dim: usize, keepdim: bool },
    /// TransformerEncoderLayer（#4498。rank 3 `[B, L, d_model]`。ホストの
    /// `TransformerEncoderLayerVars::forward` と同じ variant・payload を返す。出力 shape は入力と同じ）。
    TransformerEncoder { d_model: usize },
}

impl FitOnLayerPlan {
    /// 検証データの eval 経路が、恒等層（p = 0 の Dropout 系）を除いたこの結線計画で組めるか。
    /// eval チェーンは Linear と直後の ReLU・Sigmoid・Tanh・GELU（または活性化なし）に対応する
    /// （学習チェーンが許す集合と同じ。Sigmoid・Tanh・GELU は eval チェーンが `Linear(None)` →
    /// 活性化部品の 2 段で実行する。#4377。デバイスごとの可否は E1 の `check_device_activations` が先に判定する）。学習側と同じく
    /// 恒等層を外した列で判定する（決定記録 §9。`predict_chain_layout_is_buildable` は元の層列を
    /// 見るため p = 0 の Dropout を含むモデルを誤って拒否する。P1 指摘の是正）。
    pub(in crate::compat) fn eval_chain_is_buildable(&self) -> bool {
        // ノード経路（#4495）は、学習側の静的検証（`validate_nodes`）を通った計画だけがここへ来る。
        // 検証の eval 入口（`evaluate_device_chain_layers`）はその範囲を含む（一致テストで固定）。
        if let Some(nodes) = &self.nodes {
            // Flatten を含むノード計画（MHA 列。#4536）は eval チェーンが受けない（`dense_seq_eval` は Flatten を
            // 拒否する）。検証データ付きの `fit_on` は E1 で拒否し、1 epoch 目の更新後に eval で落ちるのを防ぐ。
            // 残差を含む TransformerEncoder（#4498）も eval チェーン（`mha_eval`・`dense_seq_eval`）が残差を
            // 受けないため同様に拒否する（eval への残差対応は別 issue）。Mean（#4499）も eval チェーンが
            // 受けないため同じ扱い（検証データ付きの `fit_on` は store 生成前に拒否する）。
            return !nodes.iter().any(|n| {
                matches!(
                    n,
                    FitOnNode::Flatten { .. }
                        | FitOnNode::TransformerEncoder { .. }
                        | FitOnNode::Mean { .. }
                )
            });
        }
        // CNN 経路の eval（`evaluate_device_chain_layers`）は学習チェーンと同じ範囲で、構造検査
        // （`fit_on_layer_plan`）を通った計画ならすべて組める。
        if matches!(self.route, FitOnRoute::Conv(_)) {
            return true;
        }
        !self.steps.is_empty()
            && self.steps.iter().all(|s| {
                matches!(
                    s.activation,
                    Activation::None
                        | Activation::Relu
                        | Activation::Sigmoid
                        | Activation::Tanh
                        | Activation::Gelu
                )
            })
    }

    /// ホストの `fit` の最初の forward と同じ形状エラーを、`x_batch` の形状から静的に再現する
    /// （`gemm_out_shape`・`dropout2d_forward` と同じ関数・同じ variant。決定記録 §9）。
    /// 通れば最終出力の形状を返す（損失の y の形状検査に使う）。バッチごとに呼ぶ（形状はバッチ内の行数以外で変わらない）。
    pub(in crate::compat) fn host_forward_shape_check(
        &self,
        x_shape: &[usize],
    ) -> Result<Vec<usize>, AutodiffError> {
        let mut cur: Vec<usize> = x_shape.to_vec();
        for c in &self.forward_checks {
            match c {
                ForwardCheck::Conv2d {
                    weight_shape,
                    params,
                } => {
                    cur = fandhe_ai_tensor_core::conv2d_out_shape(&cur, weight_shape, params)
                        .map_err(AutodiffError::Shape)?;
                }
                ForwardCheck::MaxPool2d { params } => {
                    cur = fandhe_ai_tensor_core::pool2d_out_shape(&cur, params)
                        .map_err(AutodiffError::Shape)?;
                }
                ForwardCheck::Flatten { start_dim, end_dim } => {
                    cur = fandhe_ai_tensor_core::flatten_out_shape(&cur, *start_dim, *end_dim)
                        .map_err(AutodiffError::Shape)?;
                }
                ForwardCheck::Linear {
                    in_features,
                    out_features,
                } => {
                    cur =
                        fandhe_ai_tensor_core::gemm_out_shape(&cur, &[*in_features, *out_features])
                            .map_err(AutodiffError::Shape)?;
                }
                ForwardCheck::Dropout2d => {
                    if cur.len() != 4 {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::RankMismatch {
                                expected: 4,
                                actual: cur.len(),
                            },
                        ));
                    }
                }
                ForwardCheck::Embedding { dim } => cur.push(*dim),
                ForwardCheck::LayerNorm { hidden } => {
                    // `Var::layer_norm` は最終軸を hidden とみなし、γ・β の shape `[normalized]` と照合する。
                    let Some(&last) = cur.last() else {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::RankMismatch {
                                expected: 1,
                                actual: 0,
                            },
                        ));
                    };
                    if last != *hidden {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: vec![*hidden],
                                rhs: vec![last],
                            },
                        ));
                    }
                }
                ForwardCheck::Mha { embed_dim } => {
                    if cur.len() != 3 {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::RankMismatch {
                                expected: 3,
                                actual: cur.len(),
                            },
                        ));
                    }
                    if cur[2] != *embed_dim {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: cur.clone(),
                                rhs: vec![*embed_dim],
                            },
                        ));
                    }
                }
                ForwardCheck::Mean { dim, keepdim } => {
                    // `Mean::forward` → `Var::mean_dims` と同じ順: 軸の範囲検査（`plan_reduce_dims`）→
                    // 縮約長 0 の拒否（`mean_reduced_len`）。出力 shape は縮約軸を消す（keepdim は 1 にする）。
                    let Some(&n) = cur.get(*dim) else {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::AxisOutOfRange {
                                axis: *dim,
                                rank: cur.len(),
                            },
                        ));
                    };
                    if n == 0 {
                        return Err(AutodiffError::InvalidArgument(
                            "Var::mean: 縮約対象の要素数が 0 です".to_string(),
                        ));
                    }
                    if *keepdim {
                        cur[*dim] = 1;
                    } else {
                        cur.remove(*dim);
                    }
                }
                ForwardCheck::TransformerEncoder { d_model } => {
                    if cur.len() != 3 {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::RankMismatch {
                                expected: 3,
                                actual: cur.len(),
                            },
                        ));
                    }
                    if cur[2] != *d_model {
                        return Err(AutodiffError::Shape(
                            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                                lhs: cur.clone(),
                                rhs: vec![cur[0], cur[1], *d_model],
                            },
                        ));
                    }
                }
            }
        }
        Ok(cur)
    }

    /// 計画（恒等層を除いた Linear＋活性化の列）から、常駐チェーンの `ChainStep` 列を組む。
    /// `leaves` は `snapshot_resident_params` が返す、`trainable_parameters()` と同じ順
    /// （層順に weight → bias〈ある場合のみ〉）の葉。過不足があれば `None`（呼び出し元は内部エラー扱い）。
    /// 既存の `build_device_chain_steps` は元の層列を見るため p = 0 の Dropout 系を含むモデルで `None` に
    /// なる（§17 項目 4）。学習・評価とも計画側で組んでその差を吸収する。
    pub(in crate::compat) fn chain_steps<'a, 't>(
        &self,
        leaves: &'a [ResidentLeaf<'t>],
    ) -> Option<
        Vec<(
            &'a ResidentLeaf<'t>,
            Option<&'a ResidentLeaf<'t>>,
            Activation,
        )>,
    > {
        let mut cursor = leaves.iter();
        let mut out = Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            let weight = cursor.next()?;
            let bias = if s.has_bias {
                Some(cursor.next()?)
            } else {
                None
            };
            out.push((weight, bias, s.activation));
        }
        cursor.next().is_none().then_some(out)
    }

    /// 最終出力が rank 2 `[N, C]` のときの C（最終 Linear の幅）。Dense は最終 Linear、CNN 経路は最終ノードが
    /// Linear のときだけ `Some`（Conv・Pool・Flatten 終わりの rank 4 出力などは `None`）。
    pub(in crate::compat) fn final_out_features(&self) -> Option<usize> {
        if let Some(nodes) = &self.nodes {
            return nodes.last().map(FitOnNode::out_width);
        }
        match &self.route {
            FitOnRoute::Dense => self.steps.last().map(|s| s.out_features),
            FitOnRoute::Conv(nodes) => match nodes.last() {
                Some(FitOnConvNode::Linear { out_features, .. }) => Some(*out_features),
                _ => None,
            },
        }
    }

    /// 計画が消費する学習パラメータの個数（層順に weight → bias〈ある場合のみ〉。
    /// `trainable_parameters().len()` との一致検査に使う）。
    pub(in crate::compat) fn param_count(&self) -> usize {
        // ノード経路（#4495）は `steps` が空なので、`nodes` を走査して数える（走査しないと常に 0 になり
        // 件数検査が効かない）。
        if let Some(nodes) = &self.nodes {
            return nodes
                .iter()
                .map(|n| match *n {
                    FitOnNode::Embedding { .. } => 1,
                    FitOnNode::LayerNorm {
                        has_weight,
                        has_bias,
                        ..
                    } => usize::from(has_weight) + usize::from(has_bias),
                    FitOnNode::Linear { has_bias, .. } => 1 + usize::from(has_bias),
                    // q・k・v・out の 4 射影それぞれが weight（+ bias）を持つ。
                    FitOnNode::Mha { has_bias, .. } => 4 * (1 + usize::from(has_bias)),
                    FitOnNode::Flatten { .. } | FitOnNode::Mean { .. } => 0,
                    // MHA 4 射影 + linear1 + linear2 + norm1 + norm2（#4498。`named_parameters` の順）。
                    FitOnNode::TransformerEncoder {
                        mha_bias,
                        linear1_bias,
                        linear2_bias,
                        norm1_weight,
                        norm1_bias,
                        norm2_weight,
                        norm2_bias,
                        ..
                    } => {
                        4 * (1 + usize::from(mha_bias))
                            + (1 + usize::from(linear1_bias))
                            + (1 + usize::from(linear2_bias))
                            + usize::from(norm1_weight)
                            + usize::from(norm1_bias)
                            + usize::from(norm2_weight)
                            + usize::from(norm2_bias)
                    }
                })
                .sum();
        }
        match &self.route {
            FitOnRoute::Dense => self.steps.iter().map(|s| 1 + usize::from(s.has_bias)).sum(),
            FitOnRoute::Conv(nodes) => nodes
                .iter()
                .map(|n| match n {
                    FitOnConvNode::Conv2d { has_bias, .. }
                    | FitOnConvNode::Linear { has_bias, .. } => 1 + usize::from(*has_bias),
                    FitOnConvNode::MaxPool2d { .. } | FitOnConvNode::Flatten { .. } => 0,
                })
                .sum(),
        }
    }

    /// 理由文・ログ用の 1 行要約（層添字・bias・活性化）。
    pub(in crate::compat) fn summary(&self) -> String {
        if let Some(nodes) = &self.nodes {
            return nodes
                .iter()
                .map(|n| format!("{}:{}", n.layer_index(), n.kind()))
                .collect::<Vec<_>>()
                .join(",");
        }
        self.steps
            .iter()
            .map(|s| {
                format!(
                    "{}:{}:{:?}",
                    s.layer_index,
                    if s.has_bias { "bias" } else { "nobias" },
                    s.activation
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn unsupported(msg: String) -> BackendError {
    BackendError::Unsupported(msg)
}

/// `LayerSpec` の Debug 表記から種別名（バリアント名）だけを取り出す。
fn spec_kind(spec: &LayerSpec) -> String {
    format!("{spec:?}")
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// 層 1 つの分類結果。
enum Class {
    Linear,
    Act(Activation),
    Conv2d(Conv2dParams),
    MaxPool2d(Pool2dParams),
    Flatten(usize, usize),
    /// 系列軸の平均 `Mean(dim, keepdim)`（#4499。MHA を含むノード経路でだけ受ける）。
    Mean(usize, bool),
    /// p = 0 の Dropout 系（恒等写像として列から外す）。
    Identity,
    /// LayerNorm・Embedding・MHA・TransformerEncoder（ノード経路。イシュー #4495・#4498）。
    LayerNorm,
    Embedding,
    Mha,
    TransformerEncoder,
}

/// LayerNorm の `hidden` がデバイス上限を超えるときの理由文（`scan_kept` と
/// `check_device_layers_collect` が同じ文面を共有する。#4639）。
fn ln_hidden_cap_msg(ctx: &str, layer_index: usize, hidden: usize, max: usize) -> String {
    format!(
        "{ctx}: 層 {layer_index}（LayerNorm）の hidden = {hidden} はこのデバイスの常駐チェーン部品が\
         受けない上限 {max} を超えるため GPU の学習ループでは未対応"
    )
}

/// Adam・AdamW の拒否理由に並べる層の種類（#4659）。計画あり・計画なしの両経路が同じ構造体から
/// 同じ文面を組み、「結線計画」の要約や空の名前を利用者向けの文へ出さない。
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::compat) struct AdamBlockingKinds {
    pub(in crate::compat) conv2d: bool,
    pub(in crate::compat) max_pool2d: bool,
    pub(in crate::compat) layer_norm: bool,
    pub(in crate::compat) embedding: bool,
    pub(in crate::compat) mha: bool,
    pub(in crate::compat) transformer_encoder: bool,
}

impl AdamBlockingKinds {
    /// 計画（CNN 経路・ノード経路）に含まれる層の種類。
    fn from_plan(plan: &FitOnLayerPlan) -> Self {
        let mut k = Self::default();
        if let FitOnRoute::Conv(ns) = &plan.route {
            for n in ns {
                match n {
                    FitOnConvNode::Conv2d { .. } => k.conv2d = true,
                    FitOnConvNode::MaxPool2d { .. } => k.max_pool2d = true,
                    _ => {}
                }
            }
        }
        if let Some(ns) = &plan.nodes {
            for n in ns {
                match n {
                    FitOnNode::LayerNorm { .. } => k.layer_norm = true,
                    FitOnNode::Embedding { .. } => k.embedding = true,
                    FitOnNode::Mha { .. } => k.mha = true,
                    FitOnNode::TransformerEncoder { .. } => k.transformer_encoder = true,
                    _ => {}
                }
            }
        }
        k
    }

    /// 理由文に並べる種類。`device_gate` が true（CUDA・Metal・ROCm のように Adam の更新段を持たない
    /// デバイス）なら含まれる種類を全部、false（CPU。MHA・TransformerEncoder だけが原因）なら
    /// その 2 種だけを並べる（CPU では CNN・LayerNorm・Embedding の Adam は通るため）。
    fn listed(&self, device_gate: bool) -> String {
        let mut out: Vec<String> = Vec::new();
        if device_gate && (self.conv2d || self.max_pool2d) {
            let mut inner = Vec::new();
            if self.conv2d {
                inner.push("Conv2d");
            }
            if self.max_pool2d {
                inner.push("MaxPool2d");
            }
            out.push(format!("CNN（{}）", inner.join("・")));
        }
        if device_gate && self.layer_norm {
            out.push("LayerNorm".to_string());
        }
        if device_gate && self.embedding {
            out.push("Embedding".to_string());
        }
        if self.mha {
            out.push("MultiheadAttention".to_string());
        }
        if self.transformer_encoder {
            out.push("TransformerEncoder".to_string());
        }
        if out.is_empty() {
            // 内部契約上は起きない。理由行は必ず出し、判定を落とさない（fail-closed）。
            return "CNN（Conv2d・MaxPool2d）・LayerNorm・Embedding・MultiheadAttention・TransformerEncoder のいずれか"
                .to_string();
        }
        out.join("・")
    }
}

/// Adam・AdamW を GPU の学習ループで使えない理由の 1 行（#4659）。計画あり・なしの両経路が共有する。
fn adam_optimizer_msg(ctx: &str, kinds: &str) -> String {
    format!(
        "{ctx}: Adam・AdamW は、{kinds} を含むモデルでは GPU の学習ループで未対応\
         （SGD〈momentum = 0〉だけ対応。CPU の `fit` では使える）"
    )
}

/// Adam・AdamW の拒否判定（既存述語の OR。#4659 で文を 1 件にまとめただけで拒否集合は不変）。
/// `has_mha` は caps によらず拒否（MHA・TransformerEncoder の更新段が SGD 専用）、`non_dense` は
/// `node_chain_adam` が false のデバイスだけ拒否する。
pub(in crate::compat) fn adam_optimizer_finding(
    has_mha: bool,
    non_dense: bool,
    kinds: AdamBlockingKinds,
    caps: DeviceFitCaps,
    ctx: &str,
) -> Option<String> {
    let device_gate = non_dense && !caps.node_chain_adam;
    if has_mha || device_gate {
        Some(adam_optimizer_msg(ctx, &kinds.listed(device_gate)))
    } else {
        None
    }
}

/// 層の種類ごとの GPU 学習ループの対応デバイス（ガイド `site/guides/gpu-training.md`「対応範囲」と同じ一覧）。
/// 知らない種類は `None`（どこで使えるかは書かない）。能力表との対応は `fit_on_reason_wording_tests_4660` が固定する。
pub(in crate::compat) fn layer_device_support(kind: &str) -> Option<&'static str> {
    match kind {
        "TransformerEncoder" | "Mean" => Some("CPU だけ"),
        "LayerNorm" | "Embedding" | "MultiheadAttention" | "Conv2d" | "MaxPool2d" | "Flatten" => {
            Some("CPU・CUDA・Metal")
        }
        _ => None,
    }
}

/// 層の種類ごとの「どこで使えるか」の文（種類名は含まない。`node_cap_msg`・`cnn_cap_msg` が共有）。
fn layer_support_clause(kind: &str) -> String {
    match layer_device_support(kind) {
        Some("CPU だけ") => "は CPU だけ対応し、GPU（CUDA・Metal・ROCm）の学習ループでは未対応\
             （CPU の `fit`、または `fit_on(Device::Cpu)` では使える。ガイドの「対応範囲」節）"
            .to_string(),
        Some(devices) => format!(
            "はこのデバイスの GPU の学習ループでは未対応（{devices} で対応。ガイドの「対応範囲」節）"
        ),
        None => "はこのデバイスの GPU の学習ループでは未対応".to_string(),
    }
}

/// ノード層（LayerNorm・Embedding・MHA・TransformerEncoder・Mean）をデバイスが受けないときの理由文。
/// 成功経路の `check_device_layers_with_caps` と、失敗経路の部分走査（[`LayerPlanFailure::scan_kept`]）が共有する。
fn node_cap_msg(ctx: &str, layer_index: usize, kind: &str) -> String {
    format!(
        "{ctx}: 層 {layer_index}（{kind}）{}",
        layer_support_clause(kind)
    )
}

/// CNN 層（Conv2d・MaxPool2d・Flatten）をデバイスが受けないときの理由文（`node_cap_msg` と同じ共有）。
fn cnn_cap_msg(ctx: &str, layer_index: usize, kind: &str) -> String {
    format!(
        "{ctx}: 層 {layer_index}（{kind}）{}（暗黙の CPU フォールバックはしない）",
        layer_support_clause(kind)
    )
}

/// MHA（MultiheadAttention・TransformerEncoder）を含むモデルの CrossEntropy を拒否する理由文。
/// 計画あり（`check_nodes_input`）・計画なし（`training.rs` の失敗経路）が共有する。理由を先頭に置き、
/// 出力 rank の条件とは混ぜない。どちらの種類も含まれない呼び出しは内部契約外だが、両方を並べて fail-closed にする。
pub(in crate::compat) fn mha_ce_msg(ctx: &str, has_mha: bool, has_tel: bool) -> String {
    let kinds = match (has_mha, has_tel) {
        (true, false) => "MultiheadAttention",
        (false, true) => "TransformerEncoder",
        _ => "MultiheadAttention・TransformerEncoder",
    };
    format!(
        "{ctx}: CrossEntropy は {kinds} を含むモデルでは GPU の学習ループでは未対応（出力が rank 2 \
         `[N, C]` でも同じ。トークン単位の CE の意味論が未定のため。Mse を使う）"
    )
}

/// Sigmoid・Tanh・Gelu をデバイスの常駐チェーンのフックが受けないときの理由文。受けるなら `None`。
fn act_cap_msg(
    caps: DeviceFitCaps,
    ctx: &str,
    layer_index: usize,
    act: Activation,
) -> Option<String> {
    let needs_hook = matches!(
        act,
        Activation::Sigmoid | Activation::Tanh | Activation::Gelu
    );
    if !needs_hook || caps.resident_activations && (act != Activation::Tanh || caps.resident_tanh) {
        return None;
    }
    if caps.resident_activations {
        // 活性化フック自体は開いているが Tanh だけ閉じているデバイス（Metal。所有者決定 #4602）。
        return Some(format!(
            "{ctx}: 層 {layer_index}（Linear 直後の活性化 {act:?}）はこのデバイスでは Tanh を開いていない\
             ため GPU の学習ループでは未対応（所有者決定 #4602。暗黙の CPU フォールバックはしない）"
        ));
    }
    Some(format!(
        "{ctx}: 層 {layer_index}（Linear 直後の活性化 {act:?}）はこのデバイスのバックエンドが\
         常駐チェーンの活性化フックを実装しないため GPU の学習ループでは未対応"
    ))
}

/// 層の拒否理由文（`fit_on_layer_plan_collect` の分類で使う）。設計記録の節番号は利用者向けの文字列に出さない。
fn reject_msg(ctx: &str, i: usize, spec: &LayerSpec, why: &str) -> String {
    format!("{ctx}: 層 {i}（{}）は {why}", spec_kind(spec))
}

/// Mean が MHA・TransformerEncoder なしの列にあるときの理由文（#4499）。
fn mean_reject_msg(ctx: &str, i: usize, spec: &LayerSpec) -> String {
    reject_msg(
        ctx,
        i,
        spec,
        "MultiheadAttention・TransformerEncoder を含まない列では GPU の学習ループでは未対応",
    )
}

/// 層判定の失敗（[`Sequential::fit_on_layer_plan_collect`]）。計画が作れなかったときに、`training.rs` の
/// `fit_on_static_check` が損失・optimizer の判定に使う手掛かりも運ぶ（#4639）。
#[derive(Debug)]
pub(in crate::compat) struct LayerPlanFailure {
    /// 集めた `Unsupported` の理由文（重複は除く）。
    pub(in crate::compat) findings: Vec<String>,
    /// `Unsupported` 以外の最初のエラー（`findings` が空のときだけ意味を持つ）。
    pub(in crate::compat) hard: Option<BackendError>,
    /// 層の並びの規則を評価できなかったか（分類で拒否した層があるとき true）。
    pub(in crate::compat) structure_unchecked: bool,
    /// 分類済みの層に MHA・TransformerEncoder があるか。
    pub(in crate::compat) has_mha_chain: bool,
    /// 分類済みの層がノード経路・CNN 経路か（Adam の `node_chain_adam` 判定に使う）。
    pub(in crate::compat) non_dense: bool,
    /// 分類済みの層の種類（Adam の理由文に並べる。#4659）。
    pub(in crate::compat) kinds: AdamBlockingKinds,
}

impl LayerPlanFailure {
    fn from_errors(errs: Vec<BackendError>) -> Self {
        let mut f = Self {
            findings: Vec::new(),
            hard: None,
            structure_unchecked: false,
            has_mha_chain: false,
            non_dense: false,
            kinds: AdamBlockingKinds::default(),
        };
        for e in errs {
            match e {
                BackendError::Unsupported(m) => f.push(m),
                other => {
                    if f.hard.is_none() {
                        f.hard = Some(other);
                    }
                }
            }
        }
        f
    }

    fn push(&mut self, m: String) {
        if !self.findings.contains(&m) {
            self.findings.push(m);
        }
    }

    /// 分類済みの層（`kept`）だけで判断できる、経路の手掛かりとデバイス能力・Mean の規則の拒否を足す。
    /// 判定の述語は成功経路の `check_device_*_with_caps` と同じフラグを引くだけで、理由文は共有ヘルパー経由。
    fn scan_kept(
        &mut self,
        ctx: &str,
        specs: &[LayerSpec],
        kept: &[(usize, Class)],
        caps: Option<DeviceFitCaps>,
    ) {
        let has_node = kept.iter().any(|(_, c)| {
            matches!(
                c,
                Class::LayerNorm | Class::Embedding | Class::Mha | Class::TransformerEncoder
            )
        });
        let has_cnn = kept
            .iter()
            .any(|(_, c)| matches!(c, Class::Conv2d(_) | Class::MaxPool2d(_)));
        self.has_mha_chain = kept
            .iter()
            .any(|(_, c)| matches!(c, Class::Mha | Class::TransformerEncoder));
        self.non_dense = has_node || has_cnn;
        let any = |f: fn(&Class) -> bool| kept.iter().any(|(_, c)| f(c));
        self.kinds = AdamBlockingKinds {
            conv2d: any(|c| matches!(c, Class::Conv2d(_))),
            max_pool2d: any(|c| matches!(c, Class::MaxPool2d(_))),
            layer_norm: any(|c| matches!(c, Class::LayerNorm)),
            embedding: any(|c| matches!(c, Class::Embedding)),
            mha: any(|c| matches!(c, Class::Mha)),
            transformer_encoder: any(|c| matches!(c, Class::TransformerEncoder)),
        };
        if !has_node && let Some((i, _)) = kept.iter().find(|(_, c)| matches!(c, Class::Mean(..))) {
            self.push(mean_reject_msg(ctx, *i, &specs[*i]));
        }
        let Some(caps) = caps else {
            return;
        };
        // 活性化の層番号は直前の Linear の番号（成功経路 `check_device_activations_collect` と同じ基準）。
        let mut last_linear: Option<usize> = None;
        for (i, c) in kept {
            if matches!(c, Class::Linear) {
                last_linear = Some(*i);
            }
            let flag = match c {
                Class::LayerNorm => Some(("LayerNorm", caps.layer_norm)),
                Class::Embedding => Some(("Embedding", caps.embedding)),
                Class::Mha => Some(("MultiheadAttention", caps.multihead_attention)),
                Class::TransformerEncoder => Some(("TransformerEncoder", caps.transformer_encoder)),
                Class::Mean(..) if has_node => Some(("Mean", caps.mean)),
                _ => None,
            };
            if let Some((kind, false)) = flag {
                self.push(node_cap_msg(ctx, *i, kind));
            }
            // 計画が作れない場合も LayerNorm の幅上限違反を収集する（`check_device_layers_collect` と同じ判定）。
            if matches!(c, Class::LayerNorm)
                && let (
                    Some(LayerSpec::LayerNorm {
                        normalized_size, ..
                    }),
                    Some(max),
                ) = (specs.get(*i), caps.layer_norm_max_hidden)
                && *normalized_size > max
            {
                self.push(ln_hidden_cap_msg(ctx, *i, *normalized_size, max));
            }
            if let Class::Act(a) = c
                && let Some(m) = act_cap_msg(caps, ctx, last_linear.unwrap_or(*i), *a)
            {
                self.push(m);
            }
        }
        if !has_node
            && has_cnn
            && !caps.cnn_layers
            && let Some((i, kind)) = kept.iter().find_map(|(i, c)| match c {
                Class::Conv2d(_) => Some((*i, "Conv2d")),
                Class::MaxPool2d(_) => Some((*i, "MaxPool2d")),
                Class::Flatten(..) => Some((*i, "Flatten")),
                _ => None,
            })
        {
            self.push(cnn_cap_msg(ctx, i, kind));
        }
    }

    /// 単独の層判定（`fit_on_layer_plan`）向け: 集めた理由を 1 つの `Unsupported` にする。
    /// `Unsupported` が 1 件もなく別の型のエラーだけならそれをそのまま返す。
    #[cfg(test)]
    pub(in crate::compat) fn into_error(self, ctx: &str) -> BackendError {
        let mut fs = FitOnFindings::new();
        for m in self.findings {
            fs.push(m);
        }
        if self.structure_unchecked {
            fs.mark_structure_unchecked();
        }
        if fs.is_empty() {
            return self.hard.unwrap_or_else(|| {
                unsupported(format!(
                    "{ctx}: 層判定が理由なしに失敗した（内部契約違反。fail-closed）"
                ))
            });
        }
        match fs.finish(ctx) {
            Err(e) => e,
            Ok(()) => unsupported(format!("{ctx}: 内部契約違反（fail-closed）")),
        }
    }
}

/// デバイス種別ごとの常駐学習チェーン向け静的能力（実装の有無だけ。初期化は伴わない）。
/// 決定記録 §4 E1・§6。バックエンドの実装状況（`memory_ops` と活性化フックの上書き）を写した表で、
/// `Device` は `non_exhaustive` で `_` 腕が新しいデバイスも受けるため、デバイスを足してもコンパイル
/// エラーにはならない。未登録のデバイスは既定で未対応（fail-closed）となり、対応するときは
/// 明示の腕を足す。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::compat) struct DeviceFitCaps {
    /// `MemoryOps` を実装するか（ROCm は未実装）。
    pub(in crate::compat) memory_ops: bool,
    /// 常駐チェーンの Sigmoid・Tanh・Gelu 用フック（`activation_forward_device_tracked` と
    /// backward）を実装するか。ROCm は既定の `Unsupported` のまま（#4376 の暫定エラーに
    /// 落とさず E1 で拒否する）。Metal は部品を #4522 で実装済みで、#4606 で Sigmoid・Gelu について
    /// 開けた（`fit_on` の層の結合テストを足したうえで。決定記録 §17）。Tanh は `resident_tanh` で別に
    /// 判定する。
    pub(in crate::compat) resident_activations: bool,
    /// 常駐チェーンの Tanh を受けるか（`resident_activations` が真のデバイスだけで意味を持つ）。
    /// 所有者決定（#4602）で Metal の Tanh は開けない。`resident_activations` を開いても Tanh を
    /// 黙って開かないための専用フラグで、他のフラグから導出しない。
    pub(in crate::compat) resident_tanh: bool,
    /// 常駐チェーンの LayerNorm ノード（forward・backward 部品）を実装するか（イシュー #4495。
    /// 所有者決定 2026-11-27: CPU → CUDA → Metal の順に段階的に解除する。CUDA は #4510、Metal は #4521 で解除済み）。
    pub(in crate::compat) layer_norm: bool,
    /// 常駐チェーンの Embedding ノードを実装するか。
    pub(in crate::compat) embedding: bool,
    /// 常駐チェーンの MultiheadAttention ノードを実装するか。
    pub(in crate::compat) multihead_attention: bool,
    /// TransformerEncoderLayer（MHA → 残差 → LayerNorm → FFN → 残差 → LayerNorm の内部合成。#4498）を
    /// 実装するか。残差部品（`ResidentChainNode::Residual`。`residual_add_device_tracked`）は CPU だけ
    /// 実装のため CPU だけ true（CUDA は #4510 で MHA・LayerNorm が開いても残差部品がなく false のまま）。
    /// `multihead_attention && layer_norm` から導出しない（CUDA・Metal の MHA・LayerNorm フラグが
    /// 開いたとき、残差部品のない TEL まで黙って開かないため）。
    pub(in crate::compat) transformer_encoder: bool,
    /// 常駐チェーンの Mean（系列軸の平均。#4499。部品 `mean_seq_{forward,backward}_device_tracked`）を
    /// 実装するか。CPU だけ true（CUDA は `mean_seq_{forward,backward}_device_tracked` が未実装のため
    /// #4510 後も false）。他のフラグから導出しない（CUDA・Metal の MHA・TEL が開いても、Mean の部品が
    /// ないまま黙って開かないため）。
    pub(in crate::compat) mean: bool,
    /// 常駐チェーンの CNN 部品（Conv2d・MaxPool2d の forward・backward。Flatten は metadata だけ）を
    /// 実装するか。CPU（#4494）・CUDA（#4510。RTX 3060・GB10 の実機結合テストで確認）・Metal（#4521）が true。
    /// ROCm は既定の `Unsupported` のまま E1 で拒否する。
    pub(in crate::compat) cnn_layers: bool,
    /// CNN 経路・ノード経路（LayerNorm・Embedding を含む計画）の Adam・AdamW を受けるか（#4490 の CPU 実測）。
    /// CPU だけ true。CUDA の SGD 解放（#4510）で黙って開かないよう他フラグから導出しない専用フラグで、
    /// CUDA は A2 の承認と実測の後に開く。Dense 経路（段階 1。#4369）の Adam は対象外でこのフラグを見ない。
    pub(in crate::compat) node_chain_adam: bool,
    /// LayerNorm の `hidden` の上限（超えると常駐チェーンの部品が受けない）。`None` は上限なし
    /// （または未対応デバイスで層フラグ側が拒否する）。Metal は `hidden <= 2^24`
    /// （`backend-metal/src/layer_norm_device_model.rs` の `LN_DEVICE_MAX_HIDDEN_EXACT_F32`）。
    pub(in crate::compat) layer_norm_max_hidden: Option<usize>,
}

/// Metal の LayerNorm の `hidden` 上限。macOS では backend-metal の
/// `LN_DEVICE_MAX_HIDDEN_EXACT_F32` への別名で、値を二重に持たない（閾値の分散定義の禁止）。
/// `backend-metal` は macOS 限定依存のため、非 macOS のテストビルド（能力表を Linux CI で検査する用）
/// だけは同値のテスト専用フォールバックを置く。
#[cfg(target_os = "macos")]
pub(in crate::compat) const METAL_LN_MAX_HIDDEN: usize =
    fandhe_ai_backend_metal::layer_norm_device_model::LN_DEVICE_MAX_HIDDEN_EXACT_F32;
#[cfg(all(test, not(target_os = "macos")))]
pub(in crate::compat) const METAL_LN_MAX_HIDDEN: usize = 1 << 24;

/// Metal の能力表（#4521）。`Device::Metal` は macOS でしか存在しないため、表を Linux CI でも
/// 検査できるよう cfg を外した関数に切り出す（非テストの Linux ビルドでは dead_code を避けて除外）。
/// 段階 2・3 の層（Conv2d・MaxPool2d・Flatten・LayerNorm・Embedding・MHA）は #4520 の Mac 実測で
/// 同一デバイスの Tape と bit 一致したため開く。`transformer_encoder`・`mean` は Metal に部品
/// （`residual_add_device_tracked`・`mean_seq_*`）がなく false のまま。活性化は #4606 で Sigmoid・Gelu
/// だけ開け（`resident_activations`）、Tanh は所有者決定（#4602）で拒否のまま（`resident_tanh = false`）。
#[cfg(any(target_os = "macos", test))]
pub(in crate::compat) fn metal_fit_caps() -> DeviceFitCaps {
    DeviceFitCaps {
        memory_ops: true,
        resident_activations: true,
        resident_tanh: false,
        layer_norm: true,
        embedding: true,
        multihead_attention: true,
        transformer_encoder: false,
        mean: false,
        cnn_layers: true,
        node_chain_adam: false,
        layer_norm_max_hidden: Some(METAL_LN_MAX_HIDDEN),
    }
}

pub(in crate::compat) fn device_fit_caps(device: Device) -> DeviceFitCaps {
    match device {
        Device::Cpu => DeviceFitCaps {
            memory_ops: true,
            resident_activations: true,
            resident_tanh: true,
            layer_norm: true,
            embedding: true,
            multihead_attention: true,
            transformer_encoder: true,
            mean: true,
            cnn_layers: true,
            node_chain_adam: true,
            layer_norm_max_hidden: None,
        },
        // CUDA は #4510 で段階 2・3 の層（Conv2d・MaxPool2d・Flatten・LayerNorm・Embedding・MHA）を開いた。
        // 残差・Mean の部品（`residual_add_device_tracked`・`mean_seq_*_device_tracked`）は CUDA に無いため
        // TEL・Mean は false のまま E1 で拒否する。CNN・ノード経路の Adam も未実測のため閉じたまま
        // （暗黙の CPU フォールバックはしない）。
        Device::Cuda(_) => DeviceFitCaps {
            memory_ops: true,
            resident_activations: true,
            resident_tanh: true,
            layer_norm: true,
            embedding: true,
            multihead_attention: true,
            transformer_encoder: false,
            mean: false,
            cnn_layers: true,
            node_chain_adam: false,
            layer_norm_max_hidden: None,
        },
        // Metal は段階 2・3 の層を開く（#4521。SGD だけ。表は `metal_fit_caps` に集約）。
        #[cfg(target_os = "macos")]
        Device::Metal => metal_fit_caps(),
        // 未実装の ROCm と、将来増えるデバイス（`Device` は `non_exhaustive`）は fail-closed で
        // 未対応として扱う（対応を足すときはここへ明示の腕を足す）。
        _ => DeviceFitCaps {
            memory_ops: false,
            resident_activations: false,
            resident_tanh: false,
            layer_norm: false,
            embedding: false,
            multihead_attention: false,
            transformer_encoder: false,
            mean: false,
            cnn_layers: false,
            node_chain_adam: false,
            layer_norm_max_hidden: None,
        },
    }
}

/// デバイス能力（`MemoryOps`）の判定。静的な対応可否（[`device_fit_caps`]）と、対応するデバイスの
/// 初期化結果を分ける: 未実装は `Unsupported`、実装済みなのに `memory_ops()` が `None`
/// （CUDA・Metal の初期化失敗）は `DeviceUnavailable`。
///
/// 注意（初期化の範囲）: `BackendOps::memory_ops()` の呼び出しは、CUDA・Metal では共有リソース
/// （コンテキスト・デバイスハンドルのプロセス内キャッシュ）を初めて使うときに初期化しうる。
/// 初期化はプロセス内の共有キャッシュに限られ、モデル・コールバック・ロガーへの副作用はない。
pub(in crate::compat) fn check_memory_ops(
    ops: &dyn BackendOps,
    device: Device,
    ctx: &str,
) -> Result<(), BackendError> {
    if !device_fit_caps(device).memory_ops {
        return Err(unsupported(format!(
            "{ctx}: このデバイスのバックエンドは MemoryOps を実装しないため GPU の学習ループ\
             （常駐 store）を構築できない（暗黙の CPU フォールバックはしない）"
        )));
    }
    if ops.memory_ops().is_none() {
        return Err(BackendError::DeviceUnavailable(format!(
            "{ctx}: デバイスの MemoryOps の初期化に失敗した（バックエンドは対応しているが\
             デバイスを使える状態にできない）"
        )));
    }
    Ok(())
}

impl FitOnLayerPlan {
    /// 常駐チェーンの静的検証（`plan_train_chain` が呼ぶ述語と同じ関数。活性化の位置規則と最終層の
    /// 出力幅 0。データ・バッファに触れない純粋な検査）を計画へ掛ける。`Linear → Linear`（末尾以外に
    /// 活性化がない）と最終出力幅 0 を store 生成前に `Unsupported` で拒否する（決定記録 §4 E1・§6）。
    /// 末尾活性化は fit の入口が許す側（`allow_final_activation = true`）で判定する。
    pub(in crate::compat) fn check_chain_static(&self, ctx: &str) -> Result<(), BackendError> {
        // ノード経路は `fit_on_nodes::validate_nodes`（`fit_on_layer_plan` が呼び済み）が同じ位置づけ。
        if self.nodes.is_some() {
            return Ok(());
        }
        let layers: Vec<(Activation, usize)> = self
            .steps
            .iter()
            .map(|s| (s.activation, s.out_features))
            .collect();
        check_chain_static_layout(&layers, true).map_err(|e| match e {
            BackendError::Unsupported(m) => unsupported(format!(
                "{ctx}: 常駐チェーンの静的検証で未対応（結線計画 {}）: {m}",
                self.summary()
            )),
            other => other,
        })
    }

    /// 計画に対象デバイスで Adam 系を使えるか（#4510。store 生成前）。MHA・TransformerEncoder を含む計画の
    /// 拒否（#4639）も同じ 1 件の理由文で返す（#4659）。
    /// `DeviceFitCaps::node_chain_adam` が false のデバイス（CUDA ほか）では SGD（momentum = 0）だけを受ける。
    /// Dense 経路は段階 1 の CUDA Adam（#4369）を退行させないため常に `Ok`。
    #[cfg(test)]
    pub(in crate::compat) fn check_device_optimizer(
        &self,
        device: Device,
        is_adam_family: bool,
        ctx: &str,
    ) -> Result<(), BackendError> {
        self.check_device_optimizer_with_caps(device_fit_caps(device), is_adam_family, ctx)
    }

    /// [`Self::check_device_optimizer`] の本体。能力表を引数に取り、Linux CI から Metal の表で
    /// 検査できるようにする（#4521）。
    pub(in crate::compat) fn check_device_optimizer_with_caps(
        &self,
        caps: DeviceFitCaps,
        is_adam_family: bool,
        ctx: &str,
    ) -> Result<(), BackendError> {
        if !is_adam_family {
            return Ok(());
        }
        let has_mha = self
            .nodes
            .as_ref()
            .is_some_and(|ns| fit_on_nodes::has_mha_chain_node(ns));
        let non_dense = self.nodes.is_some() || matches!(self.route, FitOnRoute::Conv(_));
        match adam_optimizer_finding(
            has_mha,
            non_dense,
            AdamBlockingKinds::from_plan(self),
            caps,
            ctx,
        ) {
            Some(m) => Err(unsupported(m)),
            None => Ok(()),
        }
    }

    /// CNN 経路（Conv2d・MaxPool2d・Flatten を含む計画）が、対象デバイスの常駐チェーンで処理できるか
    /// （#4494。決定記録 §6）。できなければ最初の CNN 層の添字・種別を示す `Unsupported` を返す
    /// （store 生成前。暗黙の CPU・Tape フォールバックはしない）。Dense 経路の計画は常に `Ok`。
    #[cfg(test)]
    pub(in crate::compat) fn check_device_layers(
        &self,
        device: Device,
        ctx: &str,
    ) -> Result<(), BackendError> {
        self.check_device_layers_with_caps(device_fit_caps(device), ctx)
    }

    /// [`Self::check_device_layers_collect`] の最初の 1 件だけを返す版（単体テスト向け。
    /// Linux CI から Metal の表で検査できるよう能力表を引数に取る。#4521）。
    #[cfg(test)]
    pub(in crate::compat) fn check_device_layers_with_caps(
        &self,
        caps: DeviceFitCaps,
        ctx: &str,
    ) -> Result<(), BackendError> {
        let mut out = Vec::new();
        self.check_device_layers_collect(caps, ctx, &mut out);
        match out.into_iter().next() {
            Some(m) => Err(unsupported(m)),
            None => Ok(()),
        }
    }

    /// デバイス能力が受けない層を全部 `out` へ集める（最初の 1 件で打ち切らない。#4639。
    /// 成功経路 `fit_on_static_check` が統合レポートへ流す）。
    pub(in crate::compat) fn check_device_layers_collect(
        &self,
        caps: DeviceFitCaps,
        ctx: &str,
        out: &mut Vec<String>,
    ) {
        // ノード経路（LayerNorm・Embedding・MHA。#4495）は `DeviceFitCaps` の層フラグで判定する。
        if let Some(nodes) = &self.nodes {
            for n in nodes {
                if let (FitOnNode::LayerNorm { hidden, .. }, Some(max)) =
                    (n, caps.layer_norm_max_hidden)
                    && *hidden > max
                {
                    out.push(ln_hidden_cap_msg(ctx, n.layer_index(), *hidden, max));
                }
                let ok = match n {
                    FitOnNode::Embedding { .. } => caps.embedding,
                    FitOnNode::LayerNorm { .. } => caps.layer_norm,
                    FitOnNode::Mha { .. } => caps.multihead_attention,
                    FitOnNode::TransformerEncoder { .. } => caps.transformer_encoder,
                    FitOnNode::Mean { .. } => caps.mean,
                    // Flatten は metadata だけ（MHA を必ず含む）。
                    FitOnNode::Linear { .. } | FitOnNode::Flatten { .. } => true,
                };
                if !ok {
                    out.push(node_cap_msg(ctx, n.layer_index(), n.kind()));
                }
            }
            return;
        }
        let FitOnRoute::Conv(nodes) = &self.route else {
            return;
        };
        if caps.cnn_layers {
            return;
        }
        let (idx, kind) = nodes
            .iter()
            .find_map(|n| match n {
                FitOnConvNode::Conv2d { layer_index, .. } => Some((*layer_index, "Conv2d")),
                FitOnConvNode::MaxPool2d { layer_index, .. } => Some((*layer_index, "MaxPool2d")),
                FitOnConvNode::Flatten { layer_index } => Some((*layer_index, "Flatten")),
                FitOnConvNode::Linear { .. } => None,
            })
            .unwrap_or((0, "Conv2d"));
        out.push(cnn_cap_msg(ctx, idx, kind));
    }

    /// 計画中の Sigmoid・Tanh・Gelu が、対象デバイスの常駐チェーンのフックで処理できるか。
    /// できなければ層と活性化を示す `Unsupported` を返す（store 生成前。#4376 の暫定エラーに
    /// 落とさない）。
    #[cfg(test)]
    pub(in crate::compat) fn check_device_activations(
        &self,
        device: Device,
        ctx: &str,
    ) -> Result<(), BackendError> {
        self.check_device_activations_with_caps(device_fit_caps(device), ctx)
    }

    /// [`Self::check_device_activations_collect`] の最初の 1 件だけを返す版（単体テスト向け。
    /// Linux CI から Metal の表を検査するため能力表を引数で受ける。#4606）。
    #[cfg(test)]
    pub(in crate::compat) fn check_device_activations_with_caps(
        &self,
        caps: DeviceFitCaps,
        ctx: &str,
    ) -> Result<(), BackendError> {
        let mut out = Vec::new();
        self.check_device_activations_collect(caps, ctx, &mut out);
        match out.into_iter().next() {
            Some(m) => Err(unsupported(m)),
            None => Ok(()),
        }
    }

    /// 計画中の活性化のうちデバイスが受けないものを全部 `out` へ集める（#4639）。ノード経路・Dense
    /// 経路の両方に同じ規則を掛ける: Sigmoid・Gelu は `resident_activations`、Tanh はさらに
    /// `resident_tanh` が要る。層番号は「活性化が付く Linear」の番号で、失敗経路の
    /// [`LayerPlanFailure::scan_kept`] も同じ基準にそろえる（同じ活性化の表示が経路で変わらない）。
    pub(in crate::compat) fn check_device_activations_collect(
        &self,
        caps: DeviceFitCaps,
        ctx: &str,
        out: &mut Vec<String>,
    ) {
        let mut check = |layer_index: usize, act: Activation| {
            if let Some(m) = act_cap_msg(caps, ctx, layer_index, act) {
                out.push(m);
            }
        };
        // ノード経路（#4495）の Linear 直後の活性化も同じ能力フラグで判定する。
        if let Some(nodes) = &self.nodes {
            for n in nodes {
                if let FitOnNode::Linear {
                    layer_index,
                    activation,
                    ..
                } = *n
                {
                    check(layer_index, activation);
                }
            }
            return;
        }
        for s in &self.steps {
            check(s.layer_index, s.activation);
        }
    }
}

/// E1 に渡す入力の shape（学習 x・検証 x。`validation_split` 後の実効値。イシュー #4495）。
#[derive(Debug, Clone, Copy)]
pub(in crate::compat) struct FitOnInputShapes<'a> {
    pub(in crate::compat) train_x: &'a [usize],
    pub(in crate::compat) validation_x: Option<&'a [usize]>,
}

impl FitOnLayerPlan {
    /// ノード経路の入力 shape の静的検査（イシュー #4495。計画 §4.3）。
    ///
    /// `Unsupported` にするのは「ホストの forward は通るが常駐チェーンが受けない」構成に限る:
    /// ids が rank 3 以上の Embedding 先頭、rank 2・3 以外の x の LayerNorm 先頭、出力が rank 2 でない
    /// CrossEntropy（MHA 列・系列出力のトークン単位 CE は意味論が未定で未対応）。ホストの forward が
    /// 拒否する shape は先取りせず、バッチごとの [`Self::host_forward_shape_check`] が同じ variant で
    /// 返す。Linear だけの計画では何もしない。
    pub(in crate::compat) fn check_nodes_input(
        &self,
        x_shape: &[usize],
        loss: Loss,
        ctx: &str,
        what: &str,
        fs: &mut FitOnFindings,
    ) {
        let Some(nodes) = &self.nodes else {
            return;
        };
        let Ok(out_shape) = self.host_forward_shape_check(x_shape) else {
            return;
        };
        let rank = x_shape.len();
        match nodes.first() {
            Some(FitOnNode::Embedding { layer_index, .. }) if rank > 2 => {
                fs.push(format!(
                    "{ctx}: {what}の ids が rank {rank}（層 {layer_index} の Embedding）。常駐チェーンは\
                     ids が rank 1 `[B]` か rank 2 `[B, L]` のときだけ対応（GPU の学習ループでは未対応）"
                ));
            }
            Some(FitOnNode::LayerNorm { layer_index, .. }) if !matches!(rank, 2 | 3) => {
                fs.push(format!(
                    "{ctx}: {what}の x が rank {rank}（層 {layer_index} の LayerNorm 先頭）。常駐チェーンは\
                     rank 2 `[N, D]` か rank 3 `[B, L, D]` のときだけ対応（GPU の学習ループでは未対応）"
                ));
            }
            _ => {}
        }
        // Flatten→Linear で終わる MHA 列は出力が rank 2 になるが、MHA を含む列の CE は常駐チェーンが
        // `InvalidArgument` で拒否する（トークン単位 CE の意味論は #4537）。store 生成前に同じ理由で拒否する。
        // 理由は MHA が先・rank は else（どちらの場合も 1 件だけ。#4660）。
        if loss == Loss::CrossEntropy {
            let kinds = AdamBlockingKinds::from_plan(self);
            if fit_on_nodes::has_mha_chain_node(nodes) {
                fs.push(mha_ce_msg(ctx, kinds.mha, kinds.transformer_encoder));
            } else if out_shape.len() != 2 {
                fs.push(format!(
                    "{ctx}: CrossEntropy は出力が rank 2 `[N, C]` のモデルだけ対応する（このモデルの出力は \
                     rank {}。系列出力のトークン単位の CE は GPU の学習ループでは未対応）",
                    out_shape.len()
                ));
            }
        }
    }
}

impl Sequential {
    /// CNN 経路の構造検査（store・データなし）。`plan_conv_train_chain`・`evaluate_device_chain_layers` の
    /// 範囲を写す: 先頭は Conv2d・Conv2d と Linear の直後の活性化は ReLU だけ・MaxPool2d は Conv 領域内・
    /// Flatten は `(1, 3)` を 1 回だけ（Conv 領域の直後）かつ直後に Linear が 1 つ以上・Flatten 後に
    /// Conv2d・MaxPool2d は置けない・最終 Linear の幅 0 は拒否。`seq` は恒等層を除いた (層添字, 分類) の列。
    /// 違反はすべて `Unsupported`（層種名と位置を含める）。dense の `check_chain_static_layout` は使わない
    /// （CNN の Linear 領域では活性化のない中間 Linear が合法なため）。
    fn fit_on_conv_nodes(
        ctx: &str,
        seq: &[&(usize, Class)],
        model: &Sequential,
    ) -> Result<Vec<FitOnConvNode>, BackendError> {
        #[derive(PartialEq, Clone, Copy)]
        enum Region {
            Conv,
            Linear,
        }
        let layers = model.inner.layers();
        let bad = |i: usize, why: &str| {
            unsupported(format!(
                "{ctx}: 層 {i}（{}）は {why}（CNN の常駐チェーンの範囲外）",
                spec_kind(&model.specs[i])
            ))
        };
        // 直後の活性化を 1 つだけ取る（ReLU のみ。ほかは拒否）。
        let take_act = |idx: &mut usize| -> Result<Activation, BackendError> {
            match seq.get(*idx + 1) {
                Some((_, Class::Act(Activation::Relu))) => {
                    *idx += 1;
                    Ok(Activation::Relu)
                }
                Some((j, Class::Act(_))) => Err(bad(
                    *j,
                    "Conv2d・Linear の直後の活性化は ReLU だけが対応（Sigmoid・Tanh・GELU は未対応）",
                )),
                _ => Ok(Activation::None),
            }
        };
        if !matches!(seq.first(), Some((_, Class::Conv2d(_)))) {
            let i = seq.first().map(|e| e.0).unwrap_or(0);
            return Err(bad(i, "CNN 経路の先頭は Conv2d でなければならない"));
        }
        let mut nodes: Vec<FitOnConvNode> = Vec::new();
        let mut region = Region::Conv;
        let mut need_linear = false;
        let mut idx = 0;
        while idx < seq.len() {
            let (i, class) = (seq[idx].0, &seq[idx].1);
            match class {
                Class::Conv2d(params) => {
                    if region != Region::Conv {
                        return Err(bad(i, "Flatten の後に Conv2d は置けない"));
                    }
                    // 再パラメータ化は分類で拒否済み。ここでも判定して多層防御にする（api_surface の下流消費ゲート）。
                    let has_bias = layers[i]
                        .as_conv2d()
                        .is_some_and(|c| !c.is_parametrized() && c.bias().is_some());
                    let act = take_act(&mut idx)?;
                    nodes.push(FitOnConvNode::Conv2d {
                        layer_index: i,
                        has_bias,
                        params: params.clone(),
                        act,
                    });
                }
                Class::MaxPool2d(params) => {
                    if region != Region::Conv {
                        return Err(bad(i, "Flatten の後に MaxPool2d は置けない"));
                    }
                    nodes.push(FitOnConvNode::MaxPool2d {
                        layer_index: i,
                        params: params.clone(),
                    });
                }
                Class::Flatten(start_dim, end_dim) => {
                    if region != Region::Conv {
                        return Err(bad(i, "Flatten は 1 回だけ置ける"));
                    }
                    if (*start_dim, *end_dim) != (1, 3) {
                        return Err(bad(
                            i,
                            "Flatten は start_dim = 1・end_dim = 3 だけが対応（[N, C, H, W] → [N, C·H·W]）",
                        ));
                    }
                    region = Region::Linear;
                    need_linear = true;
                    nodes.push(FitOnConvNode::Flatten { layer_index: i });
                }
                Class::Linear => {
                    if region != Region::Linear {
                        return Err(bad(
                            i,
                            "Linear は Flatten の後にだけ置ける（Flatten なしの Conv2d → Linear は未対応）",
                        ));
                    }
                    need_linear = false;
                    let has_bias = layers[i]
                        .as_linear()
                        .is_some_and(|l| !l.is_parametrized() && l.bias().is_some());
                    let out_features = layers[i]
                        .as_linear()
                        .and_then(|l| l.weight().shape().get(1).copied())
                        .unwrap_or(0);
                    let act = take_act(&mut idx)?;
                    nodes.push(FitOnConvNode::Linear {
                        layer_index: i,
                        has_bias,
                        out_features,
                        act,
                    });
                }
                Class::Act(_) => {
                    return Err(bad(
                        i,
                        "活性化が Conv2d・Linear の直後にない（連続する活性化、または MaxPool2d・Flatten 直後の活性化は未対応）",
                    ));
                }
                // 恒等層は呼び出し側が除いてある。
                Class::Identity => {}
                // ノード経路の層は `fit_on_node_plan` へ分岐済みで、Conv 経路には混在させない。
                Class::LayerNorm
                | Class::Embedding
                | Class::Mha
                | Class::TransformerEncoder
                | Class::Mean(..) => {
                    return Err(bad(
                        i,
                        "LayerNorm・Embedding・MultiheadAttention・Mean は CNN 経路と同じモデルに置けない",
                    ));
                }
            }
            idx += 1;
        }
        if need_linear {
            let i = seq.last().map(|e| e.0).unwrap_or(0);
            return Err(bad(i, "Flatten の直後に Linear が必要"));
        }
        if let Some(FitOnConvNode::Linear {
            layer_index,
            out_features: 0,
            ..
        }) = nodes.last()
        {
            return Err(bad(*layer_index, "最終 Linear の出力幅が 0"));
        }
        Ok(nodes)
    }

    /// `fit_on` 専用の store 生成（#4494）。Dense 経路は公開入口 `init_device_param_store` をそのまま呼ぶ
    /// （bit 同一。P5 の入口の挙動は変えない）。CNN 経路は、`init_device_param_store` が Conv2d・Pooling を
    /// 拒否するため、追跡外の学習可能層を拒否したうえで、計画が消費するパラメータ数と
    /// `trainable_parameters()` の一致を確かめてから `DeviceParamStore::new` を直接呼ぶ。
    pub(in crate::compat) fn init_fit_on_param_store(
        &self,
        tape: &Tape,
        plan: &FitOnLayerPlan,
    ) -> Result<DeviceParamStore, BackendError> {
        // ノード経路（LayerNorm・Embedding・MHA。#4495）は、公開入口が拒否する層を fit_on 専用の判定
        // （`contains_fit_on_unsupported_layer`）で絞って通す。
        if plan.nodes.is_some() {
            if self.contains_fit_on_unsupported_layer() {
                return Err(BackendError::Unsupported(
                    "Sequential::fit_on: 常駐チェーンが対応しない層を含む（内部契約違反）"
                        .to_string(),
                ));
            }
            self.reject_untracked_parametric_layer_resident("Sequential::fit_on")?;
            let params = self.trainable_parameters();
            if params.len() != plan.param_count() {
                return Err(BackendError::InvalidArgument(format!(
                    "Sequential::fit_on: 結線計画（パラメータ {} 個）と trainable_parameters（{} 個）が\
                     一致しない（内部契約違反。fail-closed）",
                    plan.param_count(),
                    params.len()
                )));
            }
            return DeviceParamStore::new(&tape.0, &params);
        }
        if matches!(plan.route, FitOnRoute::Dense) {
            return self.init_device_param_store(tape);
        }
        self.reject_untracked_parametric_layer_resident("Sequential::fit_on")?;
        let params = self.trainable_parameters();
        if params.len() != plan.param_count() {
            return Err(BackendError::InvalidArgument(format!(
                "Sequential::fit_on: 結線計画（パラメータ {} 個）と trainable_parameters（{} 個）が\
                 一致しない（内部契約違反。fail-closed）",
                plan.param_count(),
                params.len()
            )));
        }
        DeviceParamStore::new(&tape.0, &params)
    }

    /// E1 の層判定。許可する構成だけ [`FitOnLayerPlan`] を返し、それ以外は `Unsupported`
    /// （層の拒否は全層を分類したうえで 1 つの報告文にまとめる。#4639）。
    #[cfg(test)]
    pub(in crate::compat) fn fit_on_layer_plan(
        &self,
        ctx: &str,
    ) -> Result<FitOnLayerPlan, BackendError> {
        self.fit_on_layer_plan_collect(ctx, None)
            .map_err(|f| f.into_error(ctx))
    }

    /// [`Self::fit_on_layer_plan`] の本体。最初の拒否で打ち切らず、全層を分類して拒否を集める（#4639）。
    /// 失敗時は [`LayerPlanFailure`] に、集めた理由・経路の手掛かり・（`caps` があれば）分類済みの層だけで
    /// 判断できるデバイス能力の拒否を載せる。`fit_on_static_check`（training.rs）が損失・optimizer・
    /// 組合せの検査と合わせて 1 つの `Unsupported` にする。
    pub(in crate::compat) fn fit_on_layer_plan_collect(
        &self,
        ctx: &str,
        caps: Option<DeviceFitCaps>,
    ) -> Result<FitOnLayerPlan, LayerPlanFailure> {
        let layers = self.inner.layers();
        if self.specs.len() != layers.len() {
            return Err(LayerPlanFailure::from_errors(vec![unsupported(format!(
                "{ctx}: 層の構成記録（{}）と層数（{}）が一致しない（fail-closed）",
                self.specs.len(),
                layers.len()
            ))]));
        }
        let reject =
            |i: usize, spec: &LayerSpec, why: &str| unsupported(reject_msg(ctx, i, spec, why));
        let dropout = |i: usize, spec: &LayerSpec, p: f32| {
            if p == 0.0 {
                Ok(Class::Identity)
            } else {
                Err(reject(
                    i,
                    spec,
                    "学習中に p > 0 のため GPU の学習ループでは未対応",
                ))
            }
        };

        // 1) 層ごとの分類（網羅 match。`_` 腕を使わない）。拒否は集めて全層を見る（#4639）。
        let classify = |i: usize, spec: &LayerSpec| -> Result<Class, BackendError> {
            let layer = &layers[i];
            let class = match spec {
                LayerSpec::Linear { .. } => {
                    // 多層防御: spec と実体の食い違い・再パラメータ化は拒否する。
                    match layer.as_linear() {
                        Some(l) if !l.is_parametrized() => Class::Linear,
                        _ => {
                            return Err(reject(
                                i,
                                spec,
                                "実体が Linear でない、または再パラメータ化されているため未対応",
                            ));
                        }
                    }
                }
                LayerSpec::Relu if layer.as_relu() => Class::Act(Activation::Relu),
                LayerSpec::Sigmoid if layer.as_sigmoid() => Class::Act(Activation::Sigmoid),
                // Tanh は trait に判別子がないため spec だけで判別する。
                LayerSpec::Tanh => Class::Act(Activation::Tanh),
                // `as_gelu()` は誤差関数版だけ true（`GeluTanh` を GELU に写さない。#4372）。
                LayerSpec::Gelu if layer.as_gelu() => Class::Act(Activation::Gelu),
                LayerSpec::Relu | LayerSpec::Sigmoid | LayerSpec::Gelu => {
                    return Err(reject(i, spec, "構成記録と実体が食い違うため未対応"));
                }
                LayerSpec::Conv2d {
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    groups,
                    ..
                } => {
                    // 多層防御: 実体が Conv2d でない、または再パラメータ化されているものは拒否する。
                    if layer.as_conv2d().is_none_or(|c| c.is_parametrized()) {
                        return Err(reject(
                            i,
                            spec,
                            "実体が Conv2d でない、または再パラメータ化されているため未対応",
                        ));
                    }
                    let params =
                        Conv2dParams::new(*kernel_size, *stride, *padding, *dilation, *groups)
                            .map_err(|e| reject(i, spec, &format!("Conv2d の引数が不正: {e}")))?;
                    Class::Conv2d(params)
                }
                LayerSpec::MaxPool2d {
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                } => {
                    if !layer.is_pooling() {
                        return Err(reject(i, spec, "構成記録と実体が食い違うため未対応"));
                    }
                    let params = Pool2dParams::new(*kernel_size, *stride, *padding, *dilation)
                        .map_err(|e| reject(i, spec, &format!("MaxPool2d の引数が不正: {e}")))?;
                    Class::MaxPool2d(params)
                }
                // Flatten は trait に判別子がないため Tanh と同じく spec で判別する。
                LayerSpec::Flatten { start_dim, end_dim } => Class::Flatten(*start_dim, *end_dim),
                // Mean（#4499）は trait に判別子がないため spec で判別し、実体が Pooling 型であることを確認する
                // （`nn::Mean` は `is_pooling() == true`）。MHA を含まない列では下で拒否する。
                LayerSpec::Mean { dim, keepdim } if layer.is_pooling() => {
                    Class::Mean(*dim, *keepdim)
                }
                LayerSpec::Mean { .. } => {
                    return Err(reject(i, spec, "構成記録と実体が食い違うため未対応"));
                }
                // ノード経路（#4495）。実体との一致を多層防御する。
                LayerSpec::LayerNorm { .. } if layer.as_layer_norm().is_some() => Class::LayerNorm,
                LayerSpec::Embedding { .. } if layer.as_embedding().is_some() => Class::Embedding,
                LayerSpec::MultiheadAttention { .. }
                | LayerSpec::MultiheadAttentionConfig { .. }
                    if layer.as_multihead_attention().is_some() =>
                {
                    Class::Mha
                }
                LayerSpec::TransformerEncoder { .. }
                    if layer.as_transformer_encoder_layer().is_some() =>
                {
                    Class::TransformerEncoder
                }
                LayerSpec::TransformerEncoder { .. }
                | LayerSpec::LayerNorm { .. }
                | LayerSpec::Embedding { .. }
                | LayerSpec::MultiheadAttention { .. }
                | LayerSpec::MultiheadAttentionConfig { .. } => {
                    return Err(reject(i, spec, "構成記録と実体が食い違うため未対応"));
                }
                LayerSpec::Dropout { p }
                | LayerSpec::Dropout2d { p }
                | LayerSpec::AlphaDropout { p } => dropout(i, spec, *p)?,
                LayerSpec::Silu
                | LayerSpec::Hardswish
                | LayerSpec::GeluTanh
                | LayerSpec::LeakyRelu { .. }
                | LayerSpec::Elu { .. }
                | LayerSpec::Softmax { .. }
                | LayerSpec::LogSoftmax { .. }
                | LayerSpec::Softplus { .. }
                | LayerSpec::Conv3d { .. }
                | LayerSpec::ConvTranspose2d { .. }
                | LayerSpec::ConvTranspose3d { .. }
                | LayerSpec::Conv1d { .. }
                | LayerSpec::ConvTranspose1d { .. }
                | LayerSpec::Unflatten { .. }
                | LayerSpec::Permute { .. }
                | LayerSpec::Transpose { .. }
                | LayerSpec::RmsNorm { .. }
                | LayerSpec::BatchNorm1d { .. }
                | LayerSpec::BatchNorm2d { .. }
                | LayerSpec::BatchNorm3d { .. }
                | LayerSpec::Mish
                | LayerSpec::Selu
                | LayerSpec::Softsign
                | LayerSpec::Hardsigmoid
                | LayerSpec::LogSigmoid
                | LayerSpec::Tanhshrink
                | LayerSpec::Celu { .. }
                | LayerSpec::Hardshrink { .. }
                | LayerSpec::Softshrink { .. }
                | LayerSpec::Softmin { .. }
                | LayerSpec::Threshold { .. }
                | LayerSpec::RRelu { .. }
                | LayerSpec::Hardtanh { .. }
                | LayerSpec::Relu6
                | LayerSpec::Glu { .. }
                | LayerSpec::PRelu { .. }
                | LayerSpec::EmbeddingBag { .. }
                | LayerSpec::TransformerDecoderLayer { .. }
                | LayerSpec::Transformer { .. }
                | LayerSpec::MaxPool1d { .. }
                | LayerSpec::MaxPool3d { .. }
                | LayerSpec::AvgPool3d { .. }
                | LayerSpec::AvgPool2d { .. }
                | LayerSpec::AvgPool1d { .. }
                | LayerSpec::AdaptiveAvgPool2d { .. }
                | LayerSpec::AdaptiveAvgPool1d { .. }
                | LayerSpec::AdaptiveMaxPool2d { .. }
                | LayerSpec::AdaptiveMaxPool1d { .. }
                | LayerSpec::AdaptiveAvgPool3d { .. }
                | LayerSpec::AdaptiveMaxPool3d { .. }
                | LayerSpec::FractionalMaxPool2d { .. }
                | LayerSpec::FractionalMaxPool3d { .. }
                | LayerSpec::GlobalPool { .. }
                | LayerSpec::Upsample { .. }
                | LayerSpec::UpsampleScaleFactor { .. }
                | LayerSpec::ZeroPad2d { .. }
                | LayerSpec::Identity
                | LayerSpec::GroupNorm { .. }
                | LayerSpec::InstanceNorm { .. }
                | LayerSpec::LpPool1d { .. }
                | LayerSpec::LpPool2d { .. }
                | LayerSpec::LpPool3d { .. }
                | LayerSpec::ChannelShuffle { .. }
                | LayerSpec::PixelShuffle { .. }
                | LayerSpec::PixelUnshuffle { .. }
                | LayerSpec::Unfold { .. }
                | LayerSpec::Fold { .. }
                | LayerSpec::LocalResponseNorm { .. }
                | LayerSpec::Reparam { .. }
                | LayerSpec::Unsupported { .. } => {
                    return Err(reject(i, spec, "GPU の学習ループでは未対応"));
                }
            };
            Ok(class)
        };
        let mut kept: Vec<(usize, Class)> = Vec::new();
        let mut rejects: Vec<BackendError> = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            match classify(i, spec) {
                Ok(class) => kept.push((i, class)),
                Err(e) => rejects.push(e),
            }
        }
        if !rejects.is_empty() {
            let mut f = LayerPlanFailure::from_errors(rejects);
            f.structure_unchecked = true;
            f.scan_kept(ctx, &self.specs, &kept, caps);
            return Err(f);
        }
        self.fit_on_layer_plan_rest(ctx, &kept).map_err(|e| {
            let mut f = LayerPlanFailure::from_errors(vec![e]);
            f.scan_kept(ctx, &self.specs, &kept, caps);
            f
        })
    }

    /// [`Self::fit_on_layer_plan_collect`] の 2) 以降（分類を全層通ったあとの構造検査と計画の組み立て）。
    fn fit_on_layer_plan_rest(
        &self,
        ctx: &str,
        kept: &[(usize, Class)],
    ) -> Result<FitOnLayerPlan, BackendError> {
        let layers = self.inner.layers();

        // 2) 多層防御: 拒否リスト方式の既存判定にも掛ける。ノード経路の層（LayerNorm・Embedding・MHA）を
        // 含むときは、それらだけを許す fit_on 専用の判定、CNN 層（Conv2d・MaxPool2d）を含む計画は CNN 層だけを
        // 許す同じ述語（`layer_is_resident_unsupported(_, true)`）で判定する（共有の
        // `contains_resident_unsupported_layer` は P5 の公開入口が使うため変えない）。
        let has_node_layer = kept.iter().any(|(_, c)| {
            matches!(
                c,
                Class::LayerNorm | Class::Embedding | Class::Mha | Class::TransformerEncoder
            )
        });
        // Mean（#4499）はノード経路（MHA 列）の中だけで受ける。ノード層を含まないモデル（Linear・Conv だけ）では
        // 従来どおり Pooling 扱いの拒否（層種名つき）にする。
        if !has_node_layer
            && let Some((i, _)) = kept.iter().find(|(_, c)| matches!(c, Class::Mean(..)))
        {
            return Err(unsupported(mean_reject_msg(ctx, *i, &self.specs[*i])));
        }
        // Flatten だけでは CNN 経路にしない: ノード層（MHA 列。#4536）と同居する Flatten はノード経路で扱い、
        // Conv2d・MaxPool2d を含むときだけ CNN 経路にする。ノード層も Conv・Pool もない Flatten は従来どおり
        // CNN 経路の規則（`fit_on_conv_nodes`）が拒否する。
        let is_conv_route = kept.iter().any(|(_, c)| match c {
            Class::Conv2d(_) | Class::MaxPool2d(_) => true,
            Class::Flatten(..) => !has_node_layer,
            _ => false,
        });
        if has_node_layer && is_conv_route {
            return Err(unsupported(format!(
                "{ctx}: Conv2d・MaxPool2d・Flatten と LayerNorm・Embedding・MultiheadAttention を同じモデルに \
                 置く構成は GPU の学習ループでは未対応（fail-closed）"
            )));
        }
        let defence_hit = if has_node_layer {
            self.contains_fit_on_unsupported_layer()
        } else if is_conv_route {
            layers
                .iter()
                .any(|l| Self::layer_is_resident_unsupported(&**l, true))
        } else {
            self.contains_resident_unsupported_layer()
        };
        if defence_hit {
            return Err(unsupported(format!("{ctx}: 常駐経路が対応しない層を含む")));
        }

        // 3) 構造の検査（p = 0 の Dropout 系を外した列）。
        if has_node_layer {
            return self.fit_on_node_plan(ctx, kept);
        }
        let seq: Vec<&(usize, Class)> = kept
            .iter()
            .filter(|(_, c)| !matches!(c, Class::Identity))
            .collect();
        if seq.is_empty() {
            return Err(unsupported(format!(
                "{ctx}: 学習対象の層がない空モデルは GPU の学習ループでは未対応"
            )));
        }
        let route = if is_conv_route {
            FitOnRoute::Conv(Self::fit_on_conv_nodes(ctx, &seq, self)?)
        } else {
            FitOnRoute::Dense
        };
        let mut steps: Vec<FitOnLinearStep> = Vec::new();
        if !is_conv_route {
            let mut iter = seq.iter().peekable();
            while let Some((i, class)) = iter.next().map(|e| (&e.0, &e.1)) {
                match class {
                    Class::Linear => {
                        let has_bias = layers[*i].as_linear().is_some_and(|l| l.bias().is_some());
                        // 再パラメータ化は分類で拒否済みで、重みは `[in, out]`。形状が想定外なら
                        // 幅 0 扱い（fail-closed。最終層なら静的検査が拒否する）。
                        let out_features = layers[*i]
                            .as_linear()
                            .and_then(|l| l.weight().shape().get(1).copied())
                            .unwrap_or(0);
                        let activation = match iter.peek().map(|e| &e.1) {
                            Some(Class::Act(a)) => {
                                let a = *a;
                                iter.next();
                                a
                            }
                            _ => Activation::None,
                        };
                        steps.push(FitOnLinearStep {
                            layer_index: *i,
                            has_bias,
                            out_features,
                            activation,
                        });
                    }
                    Class::Act(_) => {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i} の活性化が Linear の直後にない（先頭または連続する活性化は \
                             GPU の学習ループでは未対応）"
                        )));
                    }
                    // Dense 経路では CNN 層を含まない（`is_conv_route` が偽）ため到達しない。
                    Class::Conv2d(_)
                    | Class::MaxPool2d(_)
                    | Class::Flatten(..)
                    | Class::Mean(..) => {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i} は内部の経路判定と食い違う（fail-closed）"
                        )));
                    }
                    Class::Identity => {}
                    // ノード経路の層は `fit_on_node_plan` へ分岐済みのため到達しない。
                    Class::LayerNorm
                    | Class::Embedding
                    | Class::Mha
                    | Class::TransformerEncoder => {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i} は内部の経路判定と食い違う（fail-closed）"
                        )));
                    }
                }
            }
        }
        // 4) ホスト forward の形状検査の対象を元の層順に並べる（Linear と Dropout2d）。
        let mut forward_checks = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            match spec {
                LayerSpec::Linear { .. } => {
                    if let Some(l) = layers[i].as_linear() {
                        let w = l.weight().shape();
                        forward_checks.push(ForwardCheck::Linear {
                            in_features: w.first().copied().unwrap_or(0),
                            out_features: w.get(1).copied().unwrap_or(0),
                        });
                    }
                }
                LayerSpec::Dropout2d { .. } => forward_checks.push(ForwardCheck::Dropout2d),
                LayerSpec::Conv2d { .. } => {
                    if let (Some(c), Some((_, Class::Conv2d(p)))) =
                        (layers[i].as_conv2d(), kept.iter().find(|(k, _)| *k == i))
                    {
                        forward_checks.push(ForwardCheck::Conv2d {
                            weight_shape: c.weight().shape().to_vec(),
                            params: p.clone(),
                        });
                    }
                }
                LayerSpec::MaxPool2d { .. } => {
                    if let Some((_, Class::MaxPool2d(p))) = kept.iter().find(|(k, _)| *k == i) {
                        forward_checks.push(ForwardCheck::MaxPool2d { params: p.clone() });
                    }
                }
                LayerSpec::Flatten { start_dim, end_dim } => {
                    forward_checks.push(ForwardCheck::Flatten {
                        start_dim: *start_dim,
                        end_dim: *end_dim,
                    });
                }
                _ => {}
            }
        }
        Ok(FitOnLayerPlan {
            route,
            steps,
            nodes: None,
            forward_checks,
        })
    }

    /// ノード経路（LayerNorm・Embedding・MHA を含むモデル。イシュー #4495）の計画を作る。
    /// `kept` は分類済みの層（添字つき）。p = 0 の Dropout 系は外し、Linear の直後の活性化を畳み込む。
    /// 構造の静的検証は [`fit_on_nodes::validate_nodes`]（チェーンの規則の写し）。
    fn fit_on_node_plan(
        &self,
        ctx: &str,
        kept: &[(usize, Class)],
    ) -> Result<FitOnLayerPlan, BackendError> {
        let layers = self.inner.layers();
        // 再パラメータ化（`LayerSpec::Reparam`）は分類（`fit_on_layer_plan`）で拒否済み。ノード計画でも
        // 実体を読む前に fail-closed で再確認する（生の重みを有効重みと誤読する経路を作らない。#3048）。
        if self
            .specs
            .iter()
            .any(|s| matches!(s, LayerSpec::Reparam { .. }))
            || layers.iter().any(|l| {
                l.as_linear().is_some_and(|lin| lin.is_parametrized())
                    || l.as_transformer_encoder_layer().is_some_and(|t| {
                        t.linear1().is_parametrized() || t.linear2().is_parametrized()
                    })
            })
        {
            return Err(unsupported(format!(
                "{ctx}: 再パラメータ化した層は GPU の学習ループでは未対応"
            )));
        }
        let mut nodes: Vec<FitOnNode> = Vec::new();
        let mut iter = kept
            .iter()
            .filter(|(_, c)| !matches!(c, Class::Identity))
            .peekable();
        while let Some((i, class)) = iter.next() {
            let i = *i;
            match class {
                Class::Linear => {
                    let (has_bias, out_features) = layers[i]
                        .as_linear()
                        .map(|l| {
                            (
                                l.bias().is_some(),
                                l.weight().shape().get(1).copied().unwrap_or(0),
                            )
                        })
                        .unwrap_or((false, 0));
                    let activation = match iter.peek() {
                        Some((_, Class::Act(a))) => {
                            let a = *a;
                            iter.next();
                            a
                        }
                        _ => Activation::None,
                    };
                    nodes.push(FitOnNode::Linear {
                        layer_index: i,
                        has_bias,
                        out_features,
                        activation,
                    });
                }
                Class::Act(_) => {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {i} の活性化が Linear の直後にない（先頭・連続する活性化・\
                         LayerNorm／Embedding／MHA の直後の活性化は GPU の学習ループでは未対応）"
                    )));
                }
                Class::LayerNorm => {
                    let (hidden, eps) = match &self.specs[i] {
                        LayerSpec::LayerNorm {
                            normalized_size,
                            eps,
                        } => (*normalized_size, *eps),
                        _ => (0, 0.0),
                    };
                    let (has_weight, has_bias) = layers[i]
                        .as_layer_norm()
                        .map(|l| (l.weight().is_some(), l.bias().is_some()))
                        .unwrap_or((false, false));
                    nodes.push(FitOnNode::LayerNorm {
                        layer_index: i,
                        hidden,
                        eps,
                        has_weight,
                        has_bias,
                    });
                }
                Class::Embedding => {
                    let (num_embeddings, dim, padding_idx) = layers[i]
                        .as_embedding()
                        .map(|e| (e.num_embeddings(), e.embedding_dim(), e.padding_idx()))
                        .unwrap_or((0, 0, None));
                    nodes.push(FitOnNode::Embedding {
                        layer_index: i,
                        num_embeddings,
                        dim,
                        padding_idx,
                    });
                }
                Class::Mha => {
                    let Some(m) = layers[i].as_multihead_attention() else {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（MultiheadAttention）の実体を取得できない（fail-closed）"
                        )));
                    };
                    if !m.batch_first() || m.kdim() != m.embed_dim() || m.vdim() != m.embed_dim() {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（MultiheadAttention）は batch_first = true かつ \
                             kdim = vdim = embed_dim の self-attention だけ GPU の学習ループに対応"
                        )));
                    }
                    let has_bias = m.q_proj().bias().is_some();
                    nodes.push(FitOnNode::Mha {
                        layer_index: i,
                        embed_dim: m.embed_dim(),
                        num_heads: m.num_heads(),
                        has_bias,
                    });
                }
                Class::TransformerEncoder => {
                    let Some(t) = layers[i].as_transformer_encoder_layer() else {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（TransformerEncoder）の実体を取得できない（fail-closed）"
                        )));
                    };
                    // チェーンの内部合成は FFN が ReLU の post-norm だけ（`add_transformer_encoder` は Relu 固定。
                    // 実体から読み直して fail-closed に再確認する）。
                    if t.activation() != FeedForwardActivation::Relu {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（TransformerEncoder）の FFN 活性化が ReLU でないため GPU の学習ループでは未対応"
                        )));
                    }
                    let m = t.self_attn();
                    let d = t.d_model();
                    if !m.batch_first()
                        || m.embed_dim() != d
                        || m.kdim() != d
                        || m.vdim() != d
                        || m.num_heads() != t.num_heads()
                    {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（TransformerEncoder）の self_attn は batch_first = true かつ \
                             kdim = vdim = d_model の self-attention だけ GPU の学習ループに対応"
                        )));
                    }
                    // 4 射影の bias は揃っていること（チェーンの MHA ノードは 4 つとも Some か None）。
                    let mha_bias = m.q_proj().bias().is_some();
                    if [m.k_proj().bias(), m.v_proj().bias(), m.out_proj().bias()]
                        .iter()
                        .any(|b| b.is_some() != mha_bias)
                    {
                        return Err(unsupported(format!(
                            "{ctx}: 層 {i}（TransformerEncoder）の MHA 射影の bias の有無が揃わない"
                        )));
                    }
                    nodes.push(FitOnNode::TransformerEncoder {
                        layer_index: i,
                        d_model: d,
                        num_heads: t.num_heads(),
                        dim_feedforward: t.dim_feedforward(),
                        mha_bias,
                        linear1_bias: t.linear1().bias().is_some(),
                        linear2_bias: t.linear2().bias().is_some(),
                        norm1_weight: t.norm1().weight().is_some(),
                        norm1_bias: t.norm1().bias().is_some(),
                        norm1_eps: t.norm1().eps(),
                        norm2_weight: t.norm2().weight().is_some(),
                        norm2_bias: t.norm2().bias().is_some(),
                        norm2_eps: t.norm2().eps(),
                    });
                }
                Class::Identity => {}
                Class::Mean(dim, keepdim) => {
                    // Mean は幅を変えない。直前ノードの出力幅を引き継ぐ（先頭の Mean は幅 0 で、
                    // `validate_nodes` が位置の規則で拒否する）。
                    let width = nodes.last().map_or(0, FitOnNode::out_width);
                    nodes.push(FitOnNode::Mean {
                        layer_index: i,
                        dim: *dim,
                        keepdim: *keepdim,
                        width,
                    });
                }
                Class::Flatten(start_dim, end_dim) => {
                    nodes.push(FitOnNode::Flatten {
                        layer_index: i,
                        start_dim: *start_dim,
                        end_dim: *end_dim,
                    });
                }
                Class::Conv2d(_) | Class::MaxPool2d(_) => {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {i} は LayerNorm・Embedding・MultiheadAttention と同じモデルに置けない\
                         （Conv2d・MaxPool2d は CNN 経路。fail-closed）"
                    )));
                }
            }
        }
        fit_on_nodes::validate_nodes(&nodes, ctx)?;

        // ホスト forward の形状検査の対象を元の層順に並べる。
        let mut forward_checks = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            match spec {
                LayerSpec::Linear { .. } => {
                    if let Some(l) = layers[i].as_linear() {
                        let w = l.weight().shape();
                        forward_checks.push(ForwardCheck::Linear {
                            in_features: w.first().copied().unwrap_or(0),
                            out_features: w.get(1).copied().unwrap_or(0),
                        });
                    }
                }
                LayerSpec::Dropout2d { .. } => forward_checks.push(ForwardCheck::Dropout2d),
                LayerSpec::Flatten { start_dim, end_dim } => {
                    forward_checks.push(ForwardCheck::Flatten {
                        start_dim: *start_dim,
                        end_dim: *end_dim,
                    });
                }
                LayerSpec::Embedding { embedding_dim, .. } => {
                    forward_checks.push(ForwardCheck::Embedding {
                        dim: *embedding_dim,
                    });
                }
                LayerSpec::LayerNorm {
                    normalized_size, ..
                } => forward_checks.push(ForwardCheck::LayerNorm {
                    hidden: *normalized_size,
                }),
                LayerSpec::MultiheadAttention { embed_dim, .. }
                | LayerSpec::MultiheadAttentionConfig { embed_dim, .. } => {
                    forward_checks.push(ForwardCheck::Mha {
                        embed_dim: *embed_dim,
                    });
                }
                LayerSpec::TransformerEncoder { d_model, .. } => {
                    forward_checks.push(ForwardCheck::TransformerEncoder { d_model: *d_model });
                }
                LayerSpec::Mean { dim, keepdim } => {
                    forward_checks.push(ForwardCheck::Mean {
                        dim: *dim,
                        keepdim: *keepdim,
                    });
                }
                _ => {}
            }
        }
        Ok(FitOnLayerPlan {
            route: FitOnRoute::Dense,
            steps: Vec::new(),
            nodes: Some(nodes),
            forward_checks,
        })
    }

    /// 検証データの eval 経路（`predict_device_chain`）が使えるかを store なしで判定する。
    /// 条件は `build_device_chain_steps` と同じ（層が空でなく、各層が Linear で、直後の ReLU だけ
    /// 融合できる）。#4377 で広げたのは fit の検証用（`Loss` 末尾）の eval だけで、Logits 末尾のこのビルダーは ReLU のまま変えない。
    #[cfg(test)]
    pub(in crate::compat) fn predict_chain_layout_is_buildable(&self) -> bool {
        let layers = self.inner.layers();
        if layers.is_empty() {
            return false;
        }
        let mut i = 0;
        while i < layers.len() {
            if layers[i].as_linear().is_none_or(|l| l.is_parametrized()) {
                return false;
            }
            i += if layers.get(i + 1).is_some_and(|n| n.as_relu()) {
                2
            } else {
                1
            };
        }
        true
    }
}
