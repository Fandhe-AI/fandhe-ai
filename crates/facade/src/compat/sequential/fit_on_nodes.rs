//! `Sequential::fit_on` の「ノード経路」（LayerNorm・Embedding・MHA・TransformerEncoder を含むモデル）の計画型・静的検証・
//! 葉からチェーン入力への写像（イシュー #4495・#4536。決定記録 `docs/compat-gpu-fit-entry-decision.md`
//! §9 段階 3・§17）。
//!
//! # 役割
//! - [`FitOnNode`]: E1（`fit_on_precheck.rs` の `fit_on_layer_plan`）が `Sequential` の層列から作る、
//!   常駐チェーン（`ResidentChainNode`／`ResidentChainLayer`）1 ノード分の計画。
//! - [`validate_nodes`]: チェーン（`autodiff::optim::device_store::train_chain` の `plan_train_chain`・
//!   `mha_train`）が**データを見ずに** `Unsupported` にする構造条件の写し。autodiff の述語は private で、
//!   本イシューは autodiff に新しい `pub` を足さないため facade に写す。ずれは
//!   `fit_on_seq_layers_tests_4495` の一致テスト（E1 の判定と実チェーンの判定の突き合わせ）で検出する。
//! - 葉からチェーン入力（`ResidentChainNode`・`ResidentChainLayer`）への写像 `chain_nodes`・`chain_layers` は
//!   `training/fit_on_loop.rs` に置く（内部入口の型を参照してよい facade ファイルを `api_surface` が固定しているため）。
//! - [`ids_from_f32`]: Embedding 先頭のときの x（f32）→ ids（i32）変換。autodiff の `ids_from_f32` は
//!   `pub(crate)` のため、同じ判定順・同じ文言をここへ写す。
//!
//! # 呼び出し元
//! `fit_on_precheck.rs`（計画の生成と静的検証）・`training/fit_on_loop.rs`（学習 step・検証）だけ。
//! 副作用なし。

use fandhe_ai_autodiff::AutodiffError;
use fandhe_ai_tensor_core::{Activation, BackendError, Tensor};

/// 1 ノード分の計画。`layer_index` は `Sequential::inner.layers()` 上の添字（理由文用）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::compat) enum FitOnNode {
    Embedding {
        layer_index: usize,
        num_embeddings: usize,
        dim: usize,
        padding_idx: Option<usize>,
    },
    LayerNorm {
        layer_index: usize,
        hidden: usize,
        eps: f32,
        has_weight: bool,
        has_bias: bool,
    },
    Linear {
        layer_index: usize,
        has_bias: bool,
        out_features: usize,
        activation: Activation,
    },
    Mha {
        layer_index: usize,
        embed_dim: usize,
        num_heads: usize,
        has_bias: bool,
    },
    /// Flatten（#4536。MHA を含む列でだけ `(1, 2)` を 1 回受ける。パラメータなし・metadata だけ）。
    Flatten {
        layer_index: usize,
        start_dim: usize,
        end_dim: usize,
    },
    /// 系列軸の平均 `Mean(dim, keepdim)`（#4499。MHA を含む列で `dim = 1`・`keepdim = false` だけを 1 回受ける。
    /// パラメータなし。`width` は直前ノードの出力幅（Mean は幅を変えない。最終層になったときの出力幅に使う）。
    Mean {
        layer_index: usize,
        dim: usize,
        keepdim: bool,
        width: usize,
    },
    /// TransformerEncoderLayer 1 層（#4498。post-norm・FFN は ReLU・dropout なし）。計画ではまとまりで持ち、
    /// 7 ノード列（MHA → Residual → LayerNorm → Linear(Relu) → Linear → Residual → LayerNorm）への展開は
    /// チェーン入力を組む `fit_on_loop::chain_nodes` の中だけで行う。E1 の理由文とデバイスフラグ
    /// （`DeviceFitCaps::transformer_encoder`）を 1 ノード単位で判定するためのまとまり。
    TransformerEncoder {
        layer_index: usize,
        d_model: usize,
        num_heads: usize,
        dim_feedforward: usize,
        mha_bias: bool,
        linear1_bias: bool,
        linear2_bias: bool,
        norm1_weight: bool,
        norm1_bias: bool,
        norm1_eps: f32,
        norm2_weight: bool,
        norm2_bias: bool,
        norm2_eps: f32,
    },
}

/// MHA 系のチェーン（`mha_train`）へ入るノードか（MHA・TransformerEncoder）。MHA 列に固有の規則
/// （Linear の活性化・CE と Adam 系の拒否・Flatten の後ろの配置）を 1 か所に集める述語。
pub(in crate::compat) fn has_mha_chain_node(nodes: &[FitOnNode]) -> bool {
    nodes.iter().any(|n| {
        matches!(
            n,
            FitOnNode::Mha { .. } | FitOnNode::TransformerEncoder { .. }
        )
    })
}

/// f32 で厳密に表せる整数の上限（2^24）。Embedding の id は f32 で GPU へ置くため、これを超える範囲の
/// 語彙は E1 で拒否する（`upload_embedding_ids` と同じ上限）。
const F32_EXACT_MAX: usize = 1 << 24;

impl FitOnNode {
    pub(in crate::compat) fn layer_index(&self) -> usize {
        match *self {
            FitOnNode::Embedding { layer_index, .. }
            | FitOnNode::LayerNorm { layer_index, .. }
            | FitOnNode::Linear { layer_index, .. }
            | FitOnNode::Mha { layer_index, .. }
            | FitOnNode::Flatten { layer_index, .. }
            | FitOnNode::Mean { layer_index, .. }
            | FitOnNode::TransformerEncoder { layer_index, .. } => layer_index,
        }
    }

    /// このノードの出力の最終軸の幅。
    pub(in crate::compat) fn out_width(&self) -> usize {
        match *self {
            FitOnNode::Embedding { dim, .. } => dim,
            FitOnNode::LayerNorm { hidden, .. } => hidden,
            FitOnNode::Linear { out_features, .. } => out_features,
            FitOnNode::Mha { embed_dim, .. } => embed_dim,
            FitOnNode::TransformerEncoder { d_model, .. } => d_model,
            FitOnNode::Mean { width, .. } => width,
            // 幅を持たない（`L*d` は入力の系列長に依存し静的に決まらない）。末尾の Flatten は
            // `validate_nodes` が先に拒否するので、誤って使われても幅 0 で fail-closed になる。
            FitOnNode::Flatten { .. } => 0,
        }
    }

    pub(in crate::compat) fn kind(&self) -> &'static str {
        match self {
            FitOnNode::Embedding { .. } => "Embedding",
            FitOnNode::LayerNorm { .. } => "LayerNorm",
            FitOnNode::Linear { .. } => "Linear",
            FitOnNode::Mha { .. } => "MultiheadAttention",
            FitOnNode::Flatten { .. } => "Flatten",
            FitOnNode::Mean { .. } => "Mean",
            FitOnNode::TransformerEncoder { .. } => "TransformerEncoder",
        }
    }
}

fn unsupported(msg: String) -> BackendError {
    BackendError::Unsupported(msg)
}

fn act_supported(act: Activation) -> bool {
    matches!(
        act,
        Activation::Relu | Activation::Sigmoid | Activation::Tanh | Activation::Gelu
    )
}

/// ノード列の構造検証（チェーンの `plan_train_chain`・`plan_mha_train_chain` の静的部分の写し）。
///
/// - MHA を含む列は MHA・Linear・LayerNorm・Embedding・Flatten(1, 2) の混在を受ける（#4536）。Linear の
///   活性化は `None`・`Relu` だけ（行優先の経路が持つ部品の範囲）。Flatten は先頭以外で 1 回だけ・直後に
///   Linear か LayerNorm が必要・後ろに MHA を置けない。MHA を含まない列に Flatten は置けない。
/// - Embedding は先頭にだけ置ける（入力が ids）。
/// - MHA を含まない列の Linear の活性化は、中間では Relu・Sigmoid・Tanh・Gelu が必須（直後が LayerNorm なら
///   `None` も可）、末尾は `None` か同じ 4 種。
/// - 幅 0 の Embedding・LayerNorm・最終出力、語彙が f32 で厳密に表せない Embedding は拒否する。
pub(in crate::compat) fn validate_nodes(
    nodes: &[FitOnNode],
    ctx: &str,
) -> Result<(), BackendError> {
    let Some(last) = nodes.last() else {
        return Err(unsupported(format!("{ctx}: ノード列が空（fail-closed）")));
    };
    let has_mha = has_mha_chain_node(nodes);
    validate_flatten(nodes, has_mha, ctx)?;
    validate_mean(nodes, has_mha, ctx)?;
    // 位置の規則は活性化の規則より先に判定する（原因として分かりやすい理由を先に返す）。
    if let Some((_, n)) = nodes
        .iter()
        .enumerate()
        .find(|(i, n)| *i != 0 && matches!(n, FitOnNode::Embedding { .. }))
    {
        return Err(unsupported(format!(
            "{ctx}: 層 {}（Embedding）は先頭にだけ置ける（入力が ids のため。GPU の学習ループでは未対応）",
            n.layer_index()
        )));
    }
    let n_last = nodes.len() - 1;
    for (i, node) in nodes.iter().enumerate() {
        match *node {
            FitOnNode::Embedding {
                layer_index,
                num_embeddings,
                dim,
                ..
            } => {
                if i != 0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Embedding）は先頭にだけ置ける（入力が ids のため。\
                         GPU の学習ループでは未対応）"
                    )));
                }
                if num_embeddings == 0 || dim == 0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Embedding）は行数 0 または幅 0 のため GPU の学習ループでは未対応"
                    )));
                }
                if num_embeddings - 1 > F32_EXACT_MAX {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Embedding）は語彙数 {num_embeddings} が 2^24 を超え、\
                         id を f32 で厳密に表せないため GPU の学習ループでは未対応"
                    )));
                }
            }
            FitOnNode::LayerNorm {
                layer_index,
                hidden,
                eps,
                ..
            } => {
                if hidden == 0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（LayerNorm）は幅 0 のため GPU の学習ループでは未対応"
                    )));
                }
                if !eps.is_finite() || eps < 0.0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（LayerNorm）の eps が有限かつ 0 以上でない"
                    )));
                }
            }
            FitOnNode::Linear {
                layer_index,
                activation,
                ..
            } => {
                let next_is_ln = matches!(nodes.get(i + 1), Some(FitOnNode::LayerNorm { .. }));
                let ok = if has_mha {
                    // MHA を含む列（#4536）は行優先の経路で、Linear は `None`・`Relu` だけ（中間の `None` も可）。
                    matches!(activation, Activation::None | Activation::Relu)
                } else if next_is_ln && activation == Activation::None {
                    true
                } else if i == n_last {
                    activation == Activation::None || act_supported(activation)
                } else {
                    act_supported(activation)
                };
                if !ok {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Linear）の活性化 {activation:?} は常駐チェーンの\
                         規則に合わない（中間の Linear は Relu・Sigmoid・Tanh・Gelu が必須で、\
                         直後が LayerNorm の場合だけ活性化なしも可。末尾は活性化なしか同じ 4 種。\
                         MultiheadAttention を含む列の Linear は活性化なしか Relu だけ）"
                    )));
                }
            }
            FitOnNode::Mha {
                layer_index,
                embed_dim,
                num_heads,
                ..
            } => {
                if embed_dim == 0 || num_heads == 0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（MultiheadAttention）は幅 0 のため GPU の学習ループでは未対応"
                    )));
                }
            }
            FitOnNode::TransformerEncoder {
                layer_index,
                d_model,
                num_heads,
                dim_feedforward,
                norm1_eps,
                norm2_eps,
                ..
            } => {
                if d_model == 0 || num_heads == 0 || dim_feedforward == 0 {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（TransformerEncoder）は幅 0 のため GPU の学習ループでは未対応"
                    )));
                }
                if !norm1_eps.is_finite()
                    || norm1_eps < 0.0
                    || !norm2_eps.is_finite()
                    || norm2_eps < 0.0
                {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（TransformerEncoder）の LayerNorm の eps が有限かつ 0 以上でない"
                    )));
                }
            }
            // 位置・次元の規則は `validate_flatten`・`validate_mean` が先に判定済み。
            FitOnNode::Flatten { .. } | FitOnNode::Mean { .. } => {}
        }
    }
    if last.out_width() == 0 {
        return Err(unsupported(format!(
            "{ctx}: 最終出力の幅が 0 のため GPU の学習ループでは未対応"
        )));
    }
    Ok(())
}

/// Flatten の構造検証（チェーン `mha_train::plan_mha_train_chain` の Flatten 規則の写し。#4536）。
/// 位置・回数・次元・前後の層だけを見て、データには依存しない。MHA を含まない列に Flatten があれば
/// 拒否する（dense チェーンは Flatten を持たない）。
fn validate_flatten(nodes: &[FitOnNode], has_mha: bool, ctx: &str) -> Result<(), BackendError> {
    let mut seen_flatten = false;
    for (i, node) in nodes.iter().enumerate() {
        match *node {
            FitOnNode::Flatten {
                layer_index,
                start_dim,
                end_dim,
            } => {
                if !has_mha {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Flatten）は MultiheadAttention を含む列でだけ置ける\
                         （常駐学習チェーンの Linear・LayerNorm・Embedding だけの列は Flatten 未対応）"
                    )));
                }
                if i == 0 || seen_flatten {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Flatten）は先頭以外で 1 回だけ置ける（系列ノードの後）"
                    )));
                }
                if (start_dim, end_dim) != (1, 2) {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Flatten）は start_dim = 1・end_dim = 2 だけが対応\
                         （[B, L, d] → [B, L·d]。実際は ({start_dim}, {end_dim})）"
                    )));
                }
                if !matches!(
                    nodes.get(i + 1),
                    Some(FitOnNode::Linear { .. } | FitOnNode::LayerNorm { .. })
                ) {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Flatten）の直後に Linear か LayerNorm が必要"
                    )));
                }
                seen_flatten = true;
            }
            FitOnNode::Mha { layer_index, .. } if seen_flatten => {
                return Err(unsupported(format!(
                    "{ctx}: 層 {layer_index}（MultiheadAttention）は Flatten の後に置けない"
                )));
            }
            FitOnNode::TransformerEncoder { layer_index, .. } if seen_flatten => {
                return Err(unsupported(format!(
                    "{ctx}: 層 {layer_index}（TransformerEncoder）は Flatten の後に置けない"
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Mean の構造検証（チェーン `mha_train::plan_mha_train_chain` の Mean 規則の写し。#4499）。
/// MHA を含む列でだけ置け、`dim = 1`・`keepdim = false` を先頭以外で 1 回だけ、Flatten とは同居させず、
/// 後ろに MultiheadAttention・TransformerEncoder を置けない（直後は Linear・LayerNorm か列末尾）。
fn validate_mean(nodes: &[FitOnNode], has_mha: bool, ctx: &str) -> Result<(), BackendError> {
    let mut seen_mean = false;
    let has_flatten = nodes.iter().any(|n| matches!(n, FitOnNode::Flatten { .. }));
    for (i, node) in nodes.iter().enumerate() {
        match *node {
            FitOnNode::Mean {
                layer_index,
                dim,
                keepdim,
                ..
            } => {
                if !has_mha {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Mean）は MultiheadAttention・TransformerEncoder を含む列でだけ\
                         置ける（常駐学習チェーンの系列平均は MHA 系列の後ろだけ対応）"
                    )));
                }
                if (dim, keepdim) != (1, false) {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Mean）は dim = 1・keepdim = false だけが対応\
                         （[B, L, D] → [B, D]。実際は ({dim}, {keepdim})）"
                    )));
                }
                if i == 0 || seen_mean {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Mean）は先頭以外で 1 回だけ置ける（系列ノードの後）"
                    )));
                }
                if has_flatten {
                    return Err(unsupported(format!(
                        "{ctx}: 層 {layer_index}（Mean）は Flatten と同じ列に置けない"
                    )));
                }
                seen_mean = true;
            }
            FitOnNode::Mha { layer_index, .. } if seen_mean => {
                return Err(unsupported(format!(
                    "{ctx}: 層 {layer_index}（MultiheadAttention）は Mean の後に置けない"
                )));
            }
            FitOnNode::TransformerEncoder { layer_index, .. } if seen_mean => {
                return Err(unsupported(format!(
                    "{ctx}: 層 {layer_index}（TransformerEncoder）は Mean の後に置けない"
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// x（f32）を Embedding の ids（i32）へ変換する。autodiff の `nn::embedding::ids_from_f32`
/// （`Embedding::forward_from_var` が使う。`pub(crate)`）と同じ判定順（非有限 → 非整数 → 負・`i32::MAX`
/// 超）・同じ文言で `InvalidArgument` を返し、ホストの `fit` と同じエラーにそろえる。
/// 範囲（`>= num_embeddings`）の検査は `upload_embedding_ids*` が行う。
pub(in crate::compat) fn ids_from_f32(x: &Tensor<f32>) -> Result<Tensor<i32>, AutodiffError> {
    let dense = x.contiguous();
    let values = dense.as_slice().ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "Embedding::forward_from_var: contiguous() 直後の as_slice() が None（内部不変条件 違反）"
                .to_string(),
        )
    })?;
    let mut ids = Vec::new();
    ids.try_reserve_exact(values.len())
        .map_err(|_| crate::compat::alloc_failed())?;
    for &v in values {
        if !v.is_finite() {
            return Err(AutodiffError::InvalidArgument(format!(
                "Embedding::forward_from_var: id は有限値のみ許容する（got {v}）"
            )));
        }
        if v.fract() != 0.0 {
            return Err(AutodiffError::InvalidArgument(format!(
                "Embedding::forward_from_var: id は整数値のみ許容する（got {v}）"
            )));
        }
        if v < 0.0 || (v as f64) > i32::MAX as f64 {
            return Err(AutodiffError::InvalidArgument(format!(
                "Embedding::forward_from_var: id は範囲 [0, {}] を外れている（got {v}）",
                i32::MAX
            )));
        }
        ids.push(v as i32);
    }
    Tensor::new(ids, x.shape()).map_err(AutodiffError::Shape)
}
