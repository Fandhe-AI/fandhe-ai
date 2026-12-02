//! `nn::Module` の層列（通常 `nn::Sequential::layers()`）から [`super::export::build_model_proto`]
//! が受け取れる [`Graph`] を組み立てる橋渡し（設計 `docs/facade-onnx-export-exposure-decision.md` §15）。
//! 本クレート内部限定で、facade `OnnxModel::from_sequential` が [`graph_from_layers`] を薄く
//! 委譲して呼ぶ。
//!
//! ## 対応層
//!
//! 型の判別手段は `as_linear()`／`as_relu()` 等の閉じたダウンキャストフック集合のみ
//! （`docs/compat-api-scope.md` §1）。次の 9 種に対応し、それ以外は
//! [`ExportError::UnsupportedLayer`] で fail-closed に拒否する。
//!
//! - `Linear`→[`ExportOp::Gemm`]・`ReLU`→`Relu`・`Sigmoid`→`Sigmoid`・`Conv2d`→`Conv`
//! - `Softmax`→`Softmax`（`axis = dim()`）・`LayerNorm`→`LayerNormalization`（`axis = -1`）
//! - `Permute`→`Transpose`（`perm = dims`）・`Transpose`→`Transpose`（恒等順列の 2 軸入れ替え）
//! - `GELU`: opset 17 に単体演算が無いため `Mul(x, 1/√2) → Erf → Add(1.0) → Mul(x, ·) → Mul(0.5)`
//!   の 5 ノード（+ `Constant` 3 ノード）へ合成する
//! - `LayerNorm::weight() == None`（`without_affine`）は `Scale` 必須制約と両立しないため
//!   [`ExportError::InvalidLayerParameter`] で拒否する（`docs/onnx-export-op-mapping.md` §7）
//! - `layer_kind` は、ダウンキャストフックで判別できれば具体名、できなければ `Module::type_name`
//!   の短縮名（表示用）

use std::collections::HashSet;

use fandhe_ai_autodiff::nn::Module;
use fandhe_ai_tensor_core::Tensor;

use super::export::ExportError;
use super::export_ops::{ConstantAttr, ExportNode, ExportOp};
use super::graph::{Graph, RawTensor};
use crate::ops::{ConvAttrs, GemmAttrs, LayerNormAttrs};

/// `gelu(x) = 0.5 · x · (1 + erf(x / √2))` の `1/√2` 定数（GELU 合成の 1 段目）。
const GELU_INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// graph input の固定名（`"input"`）。facade `OnnxModel::from_sequential` の公開契約が
/// 参照する定数（[`export_parts_from_layers`] の名前規約参照）。
pub const GRAPH_INPUT_NAME: &str = "input";
/// graph output の固定名（`"output"`）。同上。
pub const GRAPH_OUTPUT_NAME: &str = "output";

/// 層列を [`super::export::build_model_proto`] へ渡す前の中間結果
/// （[`ExportNode`] 列・initializer 列・graph input／output 名）。
/// テスト・[`graph_from_layers`] から検査・利用できるよう公開する。
#[derive(Debug)]
pub struct NnExportParts {
    /// 層順に並んだノード列（`to_node_proto` で `NodeProto` へ変換前）。
    pub nodes: Vec<ExportNode>,
    /// 層順に並んだ initializer（`(名前, RawTensor)`）。`Graph.initializers`
    /// は `HashMap` のため、ここでは決定的な層順の `Vec` として保持する。
    pub initializers: Vec<(String, RawTensor)>,
    /// graph input 名（常に [`GRAPH_INPUT_NAME`]）。
    pub input: String,
    /// graph output 名（常に [`GRAPH_OUTPUT_NAME`]）。
    pub output: String,
}

/// `usize` の shape 次元を `i64`（`TensorProto.dims`／`RawTensor` の shape
/// 表現）へ変換する。失敗（`i64::MAX` 超）は
/// [`ExportError::InvalidLayerParameter`] として層 index 付きで報告する
/// （`export.rs::element_count` と異なり、ここでは export 元テンソルの
/// 次元それぞれの範囲検査のみを担う）。
fn shape_to_i64_dims(index: usize, shape: &[usize]) -> Result<Vec<i64>, ExportError> {
    shape
        .iter()
        .map(|&d| {
            i64::try_from(d).map_err(|_| ExportError::InvalidLayerParameter {
                index,
                reason: format!("shape 次元 {d} が i64 の範囲に収まらない"),
            })
        })
        .collect()
}

/// `Tensor<f32>` を平坦な `Vec<f32>`（行優先・連続領域）へ複製する。
/// `contiguous()` は既に連続な場合はコピーを避ける実装だが、ここでは
/// 呼び出し元が `RawTensor::F32` として所有権を持つ独立バッファが必要な
/// ため `as_slice().to_vec()` で複製する（`Linear::weight()`／`bias()`
/// が返す `&Tensor<f32>` の借用寿命を export 後まで延ばさないため）。
fn tensor_to_f32_vec(index: usize, tensor: &Tensor<f32>) -> Result<Vec<f32>, ExportError> {
    let contiguous = tensor.contiguous();
    contiguous
        .as_slice()
        .map(<[f32]>::to_vec)
        .ok_or_else(|| ExportError::InvalidLayerParameter {
            index,
            reason: "contiguous() 後のテンソルが as_slice() で読み取れない（内部不変条件違反）"
                .to_string(),
        })
}

/// `usize` 列を `i64` 列へ checked 変換する（`perm` 用。失敗は
/// [`ExportError::InvalidLayerParameter`]）。
fn usize_slice_to_i64(index: usize, what: &str, values: &[usize]) -> Result<Vec<i64>, ExportError> {
    values
        .iter()
        .map(|&v| {
            i64::try_from(v).map_err(|_| ExportError::InvalidLayerParameter {
                index,
                reason: format!("{what} の値 {v} が i64 の範囲に収まらない"),
            })
        })
        .collect()
}

/// この層が判別可能な `Module` 実装のうち [`export_parts_from_layers`] が未対応のものであれば、
/// 報告用の種別名を返す。判別フックのない層は `Module::type_name` の短縮名（表示用の
/// ベストエフォート名）、短縮名が空のときだけ `"unknown"`。
fn layer_kind_name(layer: &dyn Module) -> &'static str {
    if layer.as_conv1d().is_some() {
        "Conv1d"
    } else if layer.as_rms_norm().is_some() {
        "RmsNorm"
    } else if layer.as_batch_norm1d().is_some() {
        "BatchNorm1d"
    } else if layer.as_batch_norm2d().is_some() {
        "BatchNorm2d"
    } else if layer.as_embedding().is_some() {
        "Embedding"
    } else if layer.as_multihead_attention().is_some() {
        "MultiheadAttention"
    } else if layer.as_permute().is_some() {
        "Permute"
    } else if layer.as_transpose().is_some() {
        "Transpose"
    } else {
        short_type_name(layer.type_name())
    }
}

/// `std::any::type_name` 由来の完全修飾名から、ジェネリクス部分とモジュール
/// パスを除いた末尾の型名を取り出す（`layer_kind_name` から呼ばれる）。
/// 出力形式は標準ライブラリが保証しないため表示専用。空になる異常時は `"unknown"`。
fn short_type_name(full: &'static str) -> &'static str {
    let head = full.split('<').next().unwrap_or(full);
    let name = head.rsplit("::").next().unwrap_or(head);
    if name.is_empty() { "unknown" } else { name }
}

/// 層が要求する入力ランクと現在のランクを照合し、通過後のランク（`expected`）を返す。
///
/// ONNX の `perm` は入力ランクが確定して初めて書けるため、層列を先頭から走査してランクを
/// 追跡する（`Linear`=2・`Conv2d`=4・`Permute`=`dims` の長さ。他の層はランクを保つ）。
/// `strict`（層列が軸入れ替え層を 1 つでも含む）のときだけ、確定済みランク ≠ `expected` を
/// [`ExportError::UnsupportedLayer`] で拒否する。含まない層列はランクを照合しない。
/// `Transpose` はランク未確定または `dim0`／`dim1` がランク以上なら拒否する。
/// ランク依存の `perm: None`（軸反転）は使わない（決定記録
/// `docs/compat-permute-mean-pool-fit-verbose-decision.md` §10）。
fn require_rank(
    index: usize,
    current: Option<usize>,
    strict: bool,
    expected: usize,
    layer_kind: &'static str,
) -> Result<usize, ExportError> {
    match current {
        Some(r) if strict && r != expected => {
            Err(ExportError::UnsupportedLayer { index, layer_kind })
        }
        _ => Ok(expected),
    }
}

/// 層 1 個分の export 計画（検証済み。全層の検証完了後にまとめてコミットする中間状態）。
struct PlannedLayer {
    /// 層 1 個分のノード列（GELU のみ複数ノードへ展開され、それ以外は要素数 1）。
    nodes: Vec<ExportNode>,
    initializers: Vec<(String, RawTensor)>,
}

/// `nn::Module` の層列から [`NnExportParts`] を組み立てる。
///
/// 全層の検証が完了してから初めて戻り値を構築する（1 層でも拒否されれば `Err` を返し、
/// 部分的な結果は返さない。`security.md` A08）。検証順:
/// 1. 層列が空でない（[`ExportError::EmptyModel`]）
/// 2. 各層が対応 9 種のいずれかで、ランクが矛盾しない（[`ExportError::UnsupportedLayer`]）
/// 3. `weight`／`bias` の rank・長さ整合、`LayerNorm` の `weight` が `Some`、shape 次元・
///    `Softmax::dim()` が `i64` に収まる（[`ExportError::InvalidLayerParameter`]）
/// 4. 生成するテンソル名がすべて一意（[`ExportError::DuplicateTensorName`]）
///
/// 名前規約: graph input／output は [`GRAPH_INPUT_NAME`]／[`GRAPH_OUTPUT_NAME`]、中間テンソル
/// `layer{i}_out`・ノード `layer{i}`・initializer `{i}.weight`／`{i}.bias`（`state_dict()` と同形式）。
/// GELU は中間名 `layer{i}_gelu_{k}`・ノード `layer{i}_{k}`・定数 `layer{i}_c_{inv_sqrt2,one,half}`。
///
/// 数値: roundtrip の bit 一致を主張できるのは `Linear`／`Relu`／`Permute`／`Transpose` のみの
/// モデルで、ReLU 入力に NaN・厳密な `±0.0` が現れないことが前提（符号が実装依存）。
/// `Sigmoid`（`predict` 側は x<0 で分岐し interp は全域 `1/(1+exp(-x))`）・Softmax・LayerNorm・
/// GELU・Conv2d を含むモデルは REQ-2 統一複合判定（相対 1e-3 未満または絶対 1e-5 未満）で検証する。
pub fn export_parts_from_layers(layers: &[Box<dyn Module>]) -> Result<NnExportParts, ExportError> {
    if layers.is_empty() {
        return Err(ExportError::EmptyModel);
    }

    let mut seen_names: HashSet<String> = HashSet::new();
    seen_names.insert(GRAPH_INPUT_NAME.to_string());

    let mut insert_name = |name: String| -> Result<(), ExportError> {
        if seen_names.insert(name.clone()) {
            Ok(())
        } else {
            Err(ExportError::DuplicateTensorName { name })
        }
    };

    let mut planned: Vec<PlannedLayer> = Vec::with_capacity(layers.len());
    let mut current_output = GRAPH_INPUT_NAME.to_string();
    // 入力ランクの追跡（`Permute`／`Transpose` の perm 確定用。`require_rank` 参照）。
    let mut rank: Option<usize> = None;
    // 2 段目の検査の要否。層列が軸入れ替え層を 1 つでも含むときだけ、走査全体で
    // `Linear`／`Conv2d`／軸入れ替え層のランクがそろうかを検査する（途中で状態を消さない）。
    // 含まない層列はランクを照合せず main と同じ挙動のまま（決定記録 §10 は軸入れ替え関連のみ許す）。
    let strict_rank = layers
        .iter()
        .any(|l| l.as_permute().is_some() || l.as_transpose().is_some());

    for (index, layer) in layers.iter().enumerate() {
        let is_last = index + 1 == layers.len();
        let out_name = if is_last {
            GRAPH_OUTPUT_NAME.to_string()
        } else {
            format!("layer{index}_out")
        };

        if let Some(linear) = layer.as_linear() {
            rank = Some(require_rank(index, rank, strict_rank, 2, "Linear")?);
            // 再パラメータ化済み（weight_norm／spectral_norm）の `weight()` は生の一次テンソルで
            // 有効重みではない。黙って誤った重みを出力しないよう fail-closed で拒否する。
            if linear.is_parametrized() {
                return Err(ExportError::InvalidLayerParameter {
                    index,
                    reason:
                        "Linear の weight が再パラメータ化（weight_norm／spectral_norm）済みのため \
                             ONNX export は非対応（有効重みを出力できない）"
                            .to_string(),
                });
            }
            let weight = linear.weight();
            if weight.rank() != 2 {
                return Err(ExportError::InvalidLayerParameter {
                    index,
                    reason: format!(
                        "Linear の weight は rank 2 でなければならない（実際 rank {}）",
                        weight.rank()
                    ),
                });
            }
            let weight_shape = weight.shape();
            let out_features = weight_shape[1];

            let weight_name = format!("{index}.weight");
            insert_name(weight_name.clone())?;
            let weight_data = tensor_to_f32_vec(index, weight)?;
            let weight_dims = shape_to_i64_dims(index, weight_shape)?;

            let mut inputs = vec![current_output.clone(), weight_name.clone()];
            let mut initializers = vec![(
                weight_name,
                RawTensor::F32 {
                    data: weight_data,
                    shape: weight_dims,
                },
            )];

            if let Some(bias) = linear.bias() {
                if bias.rank() != 1 {
                    return Err(ExportError::InvalidLayerParameter {
                        index,
                        reason: format!(
                            "Linear の bias は rank 1 でなければならない（実際 rank {}）",
                            bias.rank()
                        ),
                    });
                }
                let bias_shape = bias.shape();
                if bias_shape[0] != out_features {
                    return Err(ExportError::InvalidLayerParameter {
                        index,
                        reason: format!(
                            "Linear の bias 長 {} が weight の out_features {out_features} と一致しない",
                            bias_shape[0]
                        ),
                    });
                }
                let bias_name = format!("{index}.bias");
                insert_name(bias_name.clone())?;
                let bias_data = tensor_to_f32_vec(index, bias)?;
                let bias_dims = shape_to_i64_dims(index, bias_shape)?;
                inputs.push(bias_name.clone());
                initializers.push((
                    bias_name,
                    RawTensor::F32 {
                        data: bias_data,
                        shape: bias_dims,
                    },
                ));
            }

            insert_name(out_name.clone())?;

            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Gemm(GemmAttrs {
                        alpha: 1.0,
                        beta: 1.0,
                        trans_a: false,
                        trans_b: false,
                    }),
                    inputs,
                    outputs: vec![out_name.clone()],
                }],
                initializers,
            });
        } else if layer.as_relu() {
            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Relu,
                    inputs: vec![current_output.clone()],
                    outputs: vec![out_name.clone()],
                }],
                initializers: Vec::new(),
            });
        } else if layer.as_sigmoid() {
            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Sigmoid,
                    inputs: vec![current_output.clone()],
                    outputs: vec![out_name.clone()],
                }],
                initializers: Vec::new(),
            });
        } else if let Some(softmax) = layer.as_softmax() {
            let axis =
                i64::try_from(softmax.dim()).map_err(|_| ExportError::InvalidLayerParameter {
                    index,
                    reason: format!("Softmax の dim {} が i64 の範囲に収まらない", softmax.dim()),
                })?;
            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Softmax { axis },
                    inputs: vec![current_output.clone()],
                    outputs: vec![out_name.clone()],
                }],
                initializers: Vec::new(),
            });
        } else if let Some(layer_norm) = layer.as_layer_norm() {
            let weight = layer_norm
                .weight()
                .ok_or_else(|| ExportError::InvalidLayerParameter {
                    index,
                    reason: "ONNX LayerNormalization は Scale（weight）必須のため、\
                         without_affine（weight == None）の LayerNorm は export できない"
                        .to_string(),
                })?;
            let weight_shape = weight.shape();

            let weight_name = format!("{index}.weight");
            insert_name(weight_name.clone())?;
            let weight_data = tensor_to_f32_vec(index, weight)?;
            let weight_dims = shape_to_i64_dims(index, weight_shape)?;

            let mut inputs = vec![current_output.clone(), weight_name.clone()];
            let mut initializers = vec![(
                weight_name,
                RawTensor::F32 {
                    data: weight_data,
                    shape: weight_dims,
                },
            )];

            if let Some(bias) = layer_norm.bias() {
                let bias_name = format!("{index}.bias");
                insert_name(bias_name.clone())?;
                let bias_data = tensor_to_f32_vec(index, bias)?;
                let bias_dims = shape_to_i64_dims(index, bias.shape())?;
                inputs.push(bias_name.clone());
                initializers.push((
                    bias_name,
                    RawTensor::F32 {
                        data: bias_data,
                        shape: bias_dims,
                    },
                ));
            }

            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::LayerNormalization(LayerNormAttrs {
                        axis: -1,
                        epsilon: layer_norm.eps(),
                    }),
                    inputs,
                    outputs: vec![out_name.clone()],
                }],
                initializers,
            });
        } else if layer.as_gelu() {
            // `gelu(x) = 0.5 · x · (1 + erf(x / √2))` を 5 演算ノード（+ `Constant` 3 ノード）へ
            // 合成する（opset 17 に GELU 単体演算が無いため。`docs/onnx-export-op-mapping.md` §7）。
            let c_inv_sqrt2 = format!("layer{index}_c_inv_sqrt2");
            let c_one = format!("layer{index}_c_one");
            let c_half = format!("layer{index}_c_half");
            insert_name(c_inv_sqrt2.clone())?;
            insert_name(c_one.clone())?;
            insert_name(c_half.clone())?;

            let g0 = format!("layer{index}_gelu_0");
            let g1 = format!("layer{index}_gelu_1");
            let g2 = format!("layer{index}_gelu_2");
            insert_name(g0.clone())?;
            insert_name(g1.clone())?;
            insert_name(g2.clone())?;
            insert_name(out_name.clone())?;

            let x = current_output.clone();
            let nodes = vec![
                ExportNode {
                    name: c_inv_sqrt2.clone(),
                    op: ExportOp::Constant(ConstantAttr::Float(GELU_INV_SQRT2)),
                    inputs: Vec::new(),
                    outputs: vec![c_inv_sqrt2.clone()],
                },
                ExportNode {
                    name: c_one.clone(),
                    op: ExportOp::Constant(ConstantAttr::Float(1.0)),
                    inputs: Vec::new(),
                    outputs: vec![c_one.clone()],
                },
                ExportNode {
                    name: c_half.clone(),
                    op: ExportOp::Constant(ConstantAttr::Float(0.5)),
                    inputs: Vec::new(),
                    outputs: vec![c_half.clone()],
                },
                ExportNode {
                    name: format!("layer{index}_0"),
                    op: ExportOp::Mul,
                    inputs: vec![x.clone(), c_inv_sqrt2],
                    outputs: vec![g0.clone()],
                },
                ExportNode {
                    name: format!("layer{index}_1"),
                    op: ExportOp::Erf,
                    inputs: vec![g0],
                    outputs: vec![g1.clone()],
                },
                ExportNode {
                    name: format!("layer{index}_2"),
                    op: ExportOp::Add,
                    inputs: vec![g1, c_one],
                    outputs: vec![g2.clone()],
                },
                ExportNode {
                    name: format!("layer{index}_3"),
                    op: ExportOp::Mul,
                    inputs: vec![x, g2],
                    outputs: vec![format!("layer{index}_gelu_3")],
                },
                ExportNode {
                    name: format!("layer{index}_4"),
                    op: ExportOp::Mul,
                    inputs: vec![format!("layer{index}_gelu_3"), c_half],
                    outputs: vec![out_name.clone()],
                },
            ];
            insert_name(format!("layer{index}_gelu_3"))?;
            planned.push(PlannedLayer {
                nodes,
                initializers: Vec::new(),
            });
        } else if let Some(conv) = layer.as_conv2d() {
            rank = Some(require_rank(index, rank, strict_rank, 4, "Conv2d")?);
            // 再パラメータ化済み（weight_norm／spectral_norm）の `weight()` は生の一次テンソルで
            // 有効重みではない。黙って誤った重みを出力しないよう fail-closed で拒否する。
            if conv.is_parametrized() {
                return Err(ExportError::InvalidLayerParameter {
                    index,
                    reason: "Conv2d の weight が再パラメータ化（weight_norm／spectral_norm）済みの\
                             ため ONNX export は非対応（有効重みを出力できない）"
                        .to_string(),
                });
            }
            let weight = conv.weight();
            let weight_shape = weight.shape();
            let (cout, _cin_g, kh, kw) = (
                weight_shape[0],
                weight_shape[1],
                weight_shape[2],
                weight_shape[3],
            );

            let weight_name = format!("{index}.weight");
            insert_name(weight_name.clone())?;
            let weight_data = tensor_to_f32_vec(index, weight)?;
            let weight_dims = shape_to_i64_dims(index, weight_shape)?;

            let mut inputs = vec![current_output.clone(), weight_name.clone()];
            let mut initializers = vec![(
                weight_name,
                RawTensor::F32 {
                    data: weight_data,
                    shape: weight_dims,
                },
            )];

            if let Some(bias) = conv.bias() {
                if bias.rank() != 1 || bias.shape()[0] != cout {
                    return Err(ExportError::InvalidLayerParameter {
                        index,
                        reason: format!(
                            "Conv2d の bias は shape [{cout}]（rank 1）でなければならない\
                             （実際 {:?}）",
                            bias.shape()
                        ),
                    });
                }
                let bias_name = format!("{index}.bias");
                insert_name(bias_name.clone())?;
                let bias_data = tensor_to_f32_vec(index, bias)?;
                let bias_dims = shape_to_i64_dims(index, bias.shape())?;
                inputs.push(bias_name.clone());
                initializers.push((
                    bias_name,
                    RawTensor::F32 {
                        data: bias_data,
                        shape: bias_dims,
                    },
                ));
            }

            let [sh, sw] = conv.stride();
            let [ph, pw] = conv.padding();
            let [dh, dw] = conv.dilation();
            let group =
                i64::try_from(conv.groups()).map_err(|_| ExportError::InvalidLayerParameter {
                    index,
                    reason: format!(
                        "Conv2d の groups {} が i64 の範囲に収まらない",
                        conv.groups()
                    ),
                })?;
            let to_i64_pair = |name: &str, pair: [usize; 2]| -> Result<Vec<i64>, ExportError> {
                pair.iter()
                    .map(|&v| {
                        i64::try_from(v).map_err(|_| ExportError::InvalidLayerParameter {
                            index,
                            reason: format!("Conv2d の {name} 値 {v} が i64 の範囲に収まらない"),
                        })
                    })
                    .collect()
            };
            let strides = to_i64_pair("stride", [sh, sw])?;
            let dilations = to_i64_pair("dilation", [dh, dw])?;
            let pads_hw = to_i64_pair("padding", [ph, pw])?;
            let pads = vec![pads_hw[0], pads_hw[1], pads_hw[0], pads_hw[1]];
            let kernel_shape = to_i64_pair("kernel_size", [kh, kw])?;

            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Conv(ConvAttrs {
                        kernel_shape,
                        strides,
                        pads,
                        dilations,
                        group,
                        auto_pad: "NOTSET".to_string(),
                    }),
                    inputs,
                    outputs: vec![out_name.clone()],
                }],
                initializers,
            });
        } else if let Some(permute) = layer.as_permute() {
            let dims = permute.dims();
            rank = Some(require_rank(
                index,
                rank,
                strict_rank,
                dims.len(),
                "Permute",
            )?);
            let perm = usize_slice_to_i64(index, "Permute の dims", dims)?;
            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Transpose { perm: Some(perm) },
                    inputs: vec![current_output.clone()],
                    outputs: vec![out_name.clone()],
                }],
                initializers: Vec::new(),
            });
        } else if let Some(transpose) = layer.as_transpose() {
            let (dim0, dim1) = (transpose.dim0(), transpose.dim1());
            // ランク未確定は推測せず拒否。dim がランク以上でも拒否（forward でも Shape エラーになる構成）。
            let r = match rank {
                Some(r) if dim0 < r && dim1 < r => r,
                _ => {
                    return Err(ExportError::UnsupportedLayer {
                        index,
                        layer_kind: "Transpose",
                    });
                }
            };
            let mut perm: Vec<usize> = (0..r).collect();
            perm.swap(dim0, dim1);
            let perm = usize_slice_to_i64(index, "Transpose の perm", &perm)?;
            insert_name(out_name.clone())?;
            planned.push(PlannedLayer {
                nodes: vec![ExportNode {
                    name: format!("layer{index}"),
                    op: ExportOp::Transpose { perm: Some(perm) },
                    inputs: vec![current_output.clone()],
                    outputs: vec![out_name.clone()],
                }],
                initializers: Vec::new(),
            });
        } else {
            return Err(ExportError::UnsupportedLayer {
                index,
                layer_kind: layer_kind_name(layer.as_ref()),
            });
        }

        current_output = out_name;
    }

    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    for layer in planned {
        nodes.extend(layer.nodes);
        initializers.extend(layer.initializers);
    }

    Ok(NnExportParts {
        nodes,
        initializers,
        input: GRAPH_INPUT_NAME.to_string(),
        output: GRAPH_OUTPUT_NAME.to_string(),
    })
}

/// [`export_parts_from_layers`] の結果を [`super::export::build_model_proto`]
/// へ渡せる [`Graph`] へ組み立てる（`ExportNode` -> `NodeProto` の変換
/// 〈`super::export_ops::to_node_proto`〉を含む）。
///
/// `build_model_proto` は `Graph.nodes` に `export_ops::check_exportable` の allowlist 検査を
/// 再度行うため、本関数は前段の `ExportNode` -> `NodeProto` の変換のみを担う。
pub fn graph_from_layers(layers: &[Box<dyn Module>]) -> Result<Graph, ExportError> {
    let parts = export_parts_from_layers(layers)?;
    let mut nodes = Vec::with_capacity(parts.nodes.len());
    for node in &parts.nodes {
        nodes.push(super::export_ops::to_node_proto(node)?);
    }
    Ok(Graph {
        nodes,
        initializers: parts.initializers.into_iter().collect(),
        inputs: vec![parts.input],
        outputs: vec![parts.output],
    })
}
