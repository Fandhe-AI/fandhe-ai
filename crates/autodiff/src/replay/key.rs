//! 構造キー: 同じ形の step を束ね、別の形・設定では再生しないための鍵。値（ids・mask・重み等）は入れない。

use std::collections::{HashMap, HashSet};

use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolPrecheckArgs, precheck};
use fandhe_ai_tensor_core::{Device, ScalarDType};

use super::{Lowering, OptimizerKey, RecordSpec, UnsupportedReason as R};
use crate::tape::{Op, Tape, TapeNode};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum LeafRole {
    /// optimizer の順での位置。
    Param { slot: usize },
    /// `Conv1dReluAddMax` の `mask` としてだけ使われる、毎 step 変わる入力。
    StepAddMask,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum KeyOp {
    Leaf(LeafRole),
    Embedding {
        padding_idx: Option<usize>,
        index_shape: Vec<usize>,
    },
    Reshape,
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    Conv1dReluAddMax {
        padding: usize,
        has_bias: bool,
    },
    Concat {
        dim: usize,
    },
    Dropout,
    MatMul,
    Add,
    /// reduction は Mean のみ受け付ける。
    CrossEntropyLoss {
        class_dim: usize,
        targets_shape: Vec<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct KeyNode {
    pub(crate) op: KeyOp,
    pub(crate) inputs: Vec<usize>,
    pub(crate) shape: Vec<usize>,
    pub(crate) requires_grad: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct StructKey {
    pub(crate) nodes: Vec<KeyNode>,
    pub(crate) optimizer: OptimizerKey,
    pub(crate) dropout_p_bits: Option<u32>,
    pub(crate) lowering: Lowering,
    pub(crate) device: Device,
    pub(crate) device_generation: u64,
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Relu(_) => "relu",
        Op::Mul(..) => "mul",
        Op::Exp(_) => "exp",
        Op::Tanh(_) => "tanh",
        Op::Sigmoid(_) => "sigmoid",
        Op::Max { .. } => "max",
        Op::Sum { .. } => "sum",
        Op::Amax { .. } => "amax",
        Op::MaskedFill { .. } => "masked_fill",
        Op::Where { .. } => "where",
        Op::Softmax { .. } => "softmax",
        Op::Narrow { .. } => "narrow",
        Op::Permute { .. } => "permute",
        Op::Contiguous { .. } => "contiguous",
        _ => "other",
    }
}

fn rows<'a>(t: &'a fandhe_ai_tensor_core::Tensor<f32>) -> std::borrow::Cow<'a, [f32]> {
    t.host_slice()
}

impl StructKey {
    /// 組み立ての検査（fail-closed）を通した `Tape` からキーを作る。`Tape` は読むだけ。
    pub(crate) fn from_tape(tape: &Tape, spec: &RecordSpec<'_>) -> Result<Self, R> {
        if spec.create_graph {
            return Err(R::CreateGraph);
        }
        if tape.has_backward_hooks() {
            return Err(R::Hook);
        }
        if tape.has_registered_checkpoints() {
            return Err(R::Checkpoint);
        }
        let device = tape.ops().device();
        match device {
            Device::Cpu => {}
            #[cfg(target_os = "macos")]
            Device::Metal => {}
            _ => return Err(R::Backend),
        }
        let nodes = tape.nodes.borrow();
        for n in nodes.iter() {
            if n.recompute {
                return Err(R::Checkpoint);
            }
            if n.recompute_failed.get() {
                return Err(R::Poisoned);
            }
            if n.fp32_strict || n.low_precision {
                return Err(R::PrecisionFlag);
            }
            if matches!(n.op, Op::Custom { .. }) {
                return Err(R::Custom);
            }
        }
        let last = nodes.len().checked_sub(1).ok_or(R::PatternMismatch)?;
        if spec.loss.0 != last || !matches!(nodes[last].op, Op::CrossEntropyLoss { .. }) {
            return Err(R::PatternMismatch);
        }

        let mut slot_of: HashMap<usize, usize> = HashMap::new();
        for (slot, id) in spec.params.iter().enumerate() {
            let n = nodes.get(id.0).ok_or(R::ParamMismatch)?;
            if !matches!(n.op, Op::Leaf) || !n.requires_grad || slot_of.insert(id.0, slot).is_some()
            {
                return Err(R::ParamMismatch);
            }
        }
        let grad_leaves = nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Leaf) && n.requires_grad)
            .count();
        if grad_leaves != spec.params.len() {
            return Err(R::ParamMismatch);
        }
        let masks: HashSet<usize> = nodes
            .iter()
            .filter_map(|n| match &n.op {
                Op::Conv1dReluAddMax { mask, .. } => Some(mask.0),
                _ => None,
            })
            .collect();

        let mut dropouts = 0usize;
        let mut stray_leaf = false;
        let mut out = Vec::with_capacity(nodes.len());
        for (id, n) in nodes.iter().enumerate() {
            let op = match &n.op {
                Op::Leaf if slot_of.contains_key(&id) => {
                    KeyOp::Leaf(LeafRole::Param { slot: slot_of[&id] })
                }
                Op::Leaf if masks.contains(&id) && !n.requires_grad => {
                    KeyOp::Leaf(LeafRole::StepAddMask)
                }
                // 役割のない葉は、他の理由（表にない Op 等）を優先して報告するため最後に拒否する。
                Op::Leaf => {
                    stray_leaf = true;
                    continue;
                }
                Op::Embedding {
                    index, padding_idx, ..
                } => KeyOp::Embedding {
                    padding_idx: *padding_idx,
                    index_shape: index.shape().to_vec(),
                },
                Op::Reshape { .. } => KeyOp::Reshape,
                Op::Transpose { dim0, dim1, .. } => KeyOp::Transpose {
                    dim0: *dim0,
                    dim1: *dim1,
                },
                Op::Conv1dReluAddMax {
                    input,
                    weight,
                    bias,
                    mask,
                    padding,
                    fwd,
                    x_packed,
                } => {
                    // 順伝播が未確定なら密な逆伝播と同じく拒否する（fail-closed）。
                    let dense_bwd = fwd.aux().is_none_or(|a| a.dense_bwd);
                    check_conv(
                        tape, &nodes, *input, *weight, *bias, *mask, *padding, dense_bwd, x_packed,
                    )?;
                    KeyOp::Conv1dReluAddMax {
                        padding: *padding,
                        has_bias: bias.is_some(),
                    }
                }
                Op::Concat { dim, .. } => KeyOp::Concat { dim: *dim },
                Op::Dropout { mask, .. } => {
                    dropouts += 1;
                    check_dropout(spec.dropout_p, mask)?;
                    KeyOp::Dropout
                }
                Op::MatMul(..) => KeyOp::MatMul,
                Op::Add(..) => KeyOp::Add,
                Op::CrossEntropyLoss {
                    targets,
                    class_dim,
                    reduction,
                    ..
                } => {
                    if !matches!(reduction, crate::var::Reduction::Mean) {
                        return Err(R::UnsupportedOp("cross_entropy_reduction"));
                    }
                    KeyOp::CrossEntropyLoss {
                        class_dim: *class_dim,
                        targets_shape: targets.shape().to_vec(),
                    }
                }
                other => return Err(R::UnsupportedOp(op_name(other))),
            };
            let mut inputs = Vec::new();
            n.op.for_each_input(|i| inputs.push(i.0));
            out.push(KeyNode {
                op,
                inputs,
                shape: n.shape.clone(),
                requires_grad: n.requires_grad,
            });
        }
        if stray_leaf {
            return Err(R::PatternMismatch);
        }
        if dropouts == 0 && spec.dropout_p.is_some() {
            return Err(R::DropoutMismatch);
        }
        Ok(StructKey {
            nodes: out,
            optimizer: spec.optimizer,
            dropout_p_bits: spec.dropout_p.map(f32::to_bits),
            lowering: spec.lowering,
            device,
            device_generation: spec.device_generation,
        })
    }
}

/// 記録済みマスクが `+0.0` か `1/(1-p)`（bit 一致）だけで、p が `0 < p < 1` であること。
fn check_dropout(p: Option<f32>, mask: &fandhe_ai_tensor_core::Tensor<f32>) -> Result<(), R> {
    let p = p.ok_or(R::DropoutMismatch)?;
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(R::DropoutMismatch);
    }
    let keep = (1.0f32 / (1.0f32 - p)).to_bits();
    if rows(mask)
        .iter()
        .all(|v| v.to_bits() == 0.0f32.to_bits() || v.to_bits() == keep)
    {
        Ok(())
    } else {
        Err(R::DropoutMismatch)
    }
}

/// 融合 conv の gate・precheck を記録済みの値で再確認する（読むだけ）。
#[allow(clippy::too_many_arguments)]
fn check_conv(
    tape: &Tape,
    nodes: &[TapeNode],
    input: crate::tape::NodeId,
    weight: crate::tape::NodeId,
    bias: Option<crate::tape::NodeId>,
    mask: crate::tape::NodeId,
    padding: usize,
    dense_bwd: bool,
    x_packed: &fandhe_ai_tensor_core::Tensor<f32>,
) -> Result<(), R> {
    if dense_bwd {
        return Err(R::DenseBwd);
    }
    let get = |id: crate::tape::NodeId| nodes.get(id.0).ok_or(R::PatternMismatch);
    let (x, w, m) = (get(input)?, get(weight)?, get(mask)?);
    let b = bias.map(get).transpose()?;
    if !tape.ops().supports_conv1d_relu_add_max_forward(
        &x.shape,
        &w.shape,
        b.map(|b| b.shape.as_slice()),
        &m.shape,
        padding,
    ) {
        return Err(R::GateRejected);
    }
    let (wv, mv) = (w.value.get(), m.value.get());
    let bv = match b {
        Some(b) => Some(b.value.get().ok_or(R::PrecheckRejected)?),
        None => None,
    };
    let (Some(wv), Some(mv)) = (wv, mv) else {
        return Err(R::PrecheckRejected);
    };
    precheck(&ConvPoolPrecheckArgs {
        x: x_packed,
        w: wv,
        b: bv,
        mask: mv,
        padding,
        stride: 1,
        dilation: 1,
        groups: 1,
        mask_requires_grad: m.requires_grad,
        compute_dtype: ScalarDType::F32,
    })
    .map_err(|_| R::PrecheckRejected)
}
