//! 下ろし表: Tape のパターンを部品の列と論理バッファの割り当てへ写す（確保はしない）。
//!
//! 対象は C3 型の学習 step（Embedding → Reshape → Transpose → 融合 conv×k → Concat → Dropout → MatMul →
//! Add → CrossEntropy(Mean)）だけ。`Var::embedding` が 2 次元 ids で積む `Embedding` 直後の `Reshape` は
//! 1 つの Embedding 単位として扱い、それ以外の `Reshape` は拒否する。

use std::collections::HashMap;
use std::marker::PhantomData;

use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::replay_parts::multi_forward_layout;
use fandhe_ai_tensor_core::{ColumnBlock, GemmNnDims};

use super::key::StructKey;
use super::{Lowering, RecordSpec, UnsupportedReason as R};
use crate::tape::{NodeId, Op, Tape, TapeNode};

/// 論理バッファの番号（実体の確保は #5174）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotId(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotKind {
    Value,
    Grad,
    /// マスク・arg など step 内の補助。
    Aux,
    /// 全 params の平坦バッファ。
    Params,
    /// 全 params の勾配の平坦バッファ。
    Grads,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferSlot {
    pub(crate) len: usize,
    pub(crate) kind: SlotKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParamSlot {
    pub(crate) node: usize,
    pub(crate) shape: Vec<usize>,
    /// 平坦バッファ内の先頭位置（要素単位）。
    pub(crate) offset: usize,
}

/// 下ろした部品。`usize` の `*_param` は [`ReplayPlan::params`] の添字。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Part {
    EmbeddingForward {
        table_param: usize,
        out: SlotId,
        n: usize,
        d: usize,
    },
    /// `[B,T,C]` から `[B,C,T]` へのコピー。
    TransposeCopy {
        src: SlotId,
        dst: SlotId,
        b: usize,
        t: usize,
        c: usize,
    },
    ConvPoolForward {
        branch: usize,
        input: SlotId,
        weight_param: usize,
        bias_param: Option<usize>,
        padding: usize,
        pooled: SlotId,
        arg: SlotId,
    },
    ConcatDropout {
        branches: Vec<(SlotId, ColumnBlock)>,
        mask: SlotId,
        out: SlotId,
        rows: usize,
    },
    GemmNn {
        a: SlotId,
        b_param: usize,
        out: SlotId,
        dims: GemmNnDims,
    },
    /// Add と CE をホストで処理する区間。段 2a の 1 回目の待ちの境界。
    HostBiasAddCe {
        mm: SlotId,
        bias_param: usize,
        logits: SlotId,
        loss: SlotId,
    },
    HostCeVjpBiasGrad {
        logits: SlotId,
        grad: SlotId,
        bias_param: usize,
    },
    /// TN/NT の具体部品の選択は #5175・#5178。
    LinearBackward {
        input: SlotId,
        weight_param: usize,
        grad_out: SlotId,
        dw_param: usize,
        dx: SlotId,
        dims: GemmNnDims,
    },
    SplitDropoutBackward {
        grad_in: SlotId,
        mask: SlotId,
        branches: Vec<(SlotId, ColumnBlock)>,
    },
    ConvPoolBackward {
        branch: usize,
        need: ConvPoolNeed,
        input: SlotId,
        weight_param: usize,
        bias_param: Option<usize>,
        arg: SlotId,
        grad: SlotId,
        dx: Option<SlotId>,
        padding: usize,
    },
    /// `sources` の並びが加算順（`existing + contribution` の逐次和）。
    MergeAdd {
        target: SlotId,
        sources: Vec<SlotId>,
    },
    TransposeBackward {
        src: SlotId,
        dst: SlotId,
        b: usize,
        t: usize,
        c: usize,
    },
    EmbeddingBackwardCsr {
        grad_in: SlotId,
        table_param: usize,
        padding_idx: Option<usize>,
    },
    AdamWGrouped {
        params: Vec<usize>,
    },
    /// 下ろし方 B: embedding の gather・転置・全枝の conv を 1 部品にする。
    EmbedConvPoolMultiForward {
        table_param: usize,
        ids_shape: [usize; 2],
        branches: Vec<MultiBranchPart>,
        pooled3: SlotId,
        info: SlotId,
        bits: SlotId,
    },
    /// 下ろし方 B: 全枝の疎な逆伝播と dX の合流（`[N,T,C]` の `dx` へ書く）。
    ConvPoolMultiBackward {
        table_param: usize,
        branches: Vec<MultiBranchPart>,
        info: SlotId,
        bits: SlotId,
        merge_order: Vec<usize>,
        dx: SlotId,
    },
}

/// 下ろし方 B の 1 枝。`grad` は枝の上流勾配 `[rows, o]`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MultiBranchPart {
    pub(crate) branch: usize,
    pub(crate) weight_param: usize,
    pub(crate) bias_param: Option<usize>,
    pub(crate) padding: usize,
    pub(crate) o: usize,
    pub(crate) t_out: usize,
    pub(crate) need: ConvPoolNeed,
    pub(crate) grad: SlotId,
}

/// 再生計画。`!Send`（後続で `DeviceBuffer` を持つ）。
#[derive(Debug)]
pub(crate) struct ReplayPlan {
    pub(crate) key: StructKey,
    pub(crate) forward: Vec<Part>,
    pub(crate) backward: Vec<Part>,
    pub(crate) update: Vec<Part>,
    pub(crate) buffers: Vec<BufferSlot>,
    #[allow(dead_code, reason = "計画の検証テストが読む")]
    pub(crate) node_value: Vec<Option<SlotId>>,
    #[allow(dead_code, reason = "計画の検証テストが読む")]
    pub(crate) node_grad: Vec<Option<SlotId>>,
    pub(crate) params: Vec<ParamSlot>,
    pub(crate) params_slot: SlotId,
    pub(crate) grads_slot: SlotId,
    _not_send: PhantomData<*const ()>,
}

/// 受け入れ条件の入口: 作れなければ `None`。
#[cfg(test)]
pub(crate) fn try_build_plan(tape: &Tape, spec: &RecordSpec<'_>) -> Option<ReplayPlan> {
    build_plan(tape, spec).ok()
}

pub(crate) fn build_plan(tape: &Tape, spec: &RecordSpec<'_>) -> Result<ReplayPlan, R> {
    let key = StructKey::from_tape(tape, spec)?;
    let nodes = tape.nodes.borrow();
    Lowerer::new(&nodes, spec, key)?.run()
}

fn numel(shape: &[usize]) -> Result<usize, R> {
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(R::PatternMismatch)
}

struct Lowerer<'a> {
    nodes: &'a [TapeNode],
    spec: &'a RecordSpec<'a>,
    key: StructKey,
    consumers: Vec<Vec<usize>>,
    param_ix: HashMap<usize, usize>,
    param_used: Vec<u32>,
    used: Vec<bool>,
    buffers: Vec<BufferSlot>,
    node_value: Vec<Option<SlotId>>,
    node_grad: Vec<Option<SlotId>>,
}

impl<'a> Lowerer<'a> {
    fn new(nodes: &'a [TapeNode], spec: &'a RecordSpec<'a>, key: StructKey) -> Result<Self, R> {
        let mut consumers = vec![Vec::new(); nodes.len()];
        for (id, n) in nodes.iter().enumerate() {
            n.op.for_each_input(|i| {
                if let Some(c) = consumers.get_mut(i.0) {
                    c.push(id);
                }
            });
        }
        let param_ix = spec
            .params
            .iter()
            .enumerate()
            .map(|(i, id)| (id.0, i))
            .collect();
        Ok(Self {
            nodes,
            spec,
            key,
            consumers,
            param_ix,
            param_used: vec![0; spec.params.len()],
            used: vec![false; nodes.len()],
            buffers: Vec::new(),
            node_value: vec![None; nodes.len()],
            node_grad: vec![None; nodes.len()],
        })
    }

    fn alloc(&mut self, len: usize, kind: SlotKind) -> SlotId {
        self.buffers.push(BufferSlot { len, kind });
        SlotId(self.buffers.len() - 1)
    }

    fn alloc_shape(&mut self, shape: &[usize], kind: SlotKind) -> Result<SlotId, R> {
        Ok(self.alloc(numel(shape)?, kind))
    }

    fn node(&self, id: NodeId) -> Result<&'a TapeNode, R> {
        self.nodes.get(id.0).ok_or(R::PatternMismatch)
    }

    fn mark(&mut self, id: NodeId) {
        if let Some(u) = self.used.get_mut(id.0) {
            *u = true;
        }
    }

    /// 消費者がちょうど `want` だけであること。
    fn only_consumer(&self, id: NodeId, want: &[usize]) -> Result<(), R> {
        match self.consumers.get(id.0) {
            Some(c) if c == want => Ok(()),
            _ => Err(R::PatternMismatch),
        }
    }

    /// `rank` 次元の param 葉を 1 回だけ使う。
    fn param(&mut self, id: NodeId, rank: usize) -> Result<usize, R> {
        let ix = *self.param_ix.get(&id.0).ok_or(R::ParamMismatch)?;
        if self.node(id)?.shape.len() != rank {
            return Err(R::PatternMismatch);
        }
        self.param_used[ix] += 1;
        if self.param_used[ix] > 1 {
            return Err(R::ParamMismatch);
        }
        self.mark(id);
        Ok(ix)
    }

    fn run(mut self) -> Result<ReplayPlan, R> {
        // 末尾から連鎖をたどる。
        let ce_id = self.spec.loss;
        let ce = self.node(ce_id)?;
        let Op::CrossEntropyLoss {
            logits, class_dim, ..
        } = &ce.op
        else {
            return Err(R::PatternMismatch);
        };
        let logits_id = *logits;
        let logits_node = self.node(logits_id)?;
        if *class_dim != 1
            || logits_node.shape.len() != 2
            || self.key_targets_shape() != Some(&[logits_node.shape[0]][..])
        {
            return Err(R::PatternMismatch);
        }
        let (rows, classes) = (logits_node.shape[0], logits_node.shape[1]);
        self.only_consumer(logits_id, &[ce_id.0])?;
        self.mark(ce_id);

        let Op::Add(mm_id, bias_id) = &logits_node.op else {
            return Err(R::PatternMismatch);
        };
        let (mm_id, bias_id) = (*mm_id, *bias_id);
        self.mark(logits_id);
        let bias_param = self.param(bias_id, 1)?;
        if self.node(bias_id)?.shape != [classes] {
            return Err(R::PatternMismatch);
        }
        self.only_consumer(mm_id, &[logits_id.0])?;
        let mm = self.node(mm_id)?;
        let Op::MatMul(drop_id, fcw_id) = &mm.op else {
            return Err(R::PatternMismatch);
        };
        let (drop_id, fcw_id) = (*drop_id, *fcw_id);
        self.mark(mm_id);
        let fcw_param = self.param(fcw_id, 2)?;
        let hidden = self
            .node(drop_id)?
            .shape
            .get(1)
            .copied()
            .ok_or(R::PatternMismatch)?;
        if self.node(fcw_id)?.shape != [hidden, classes] || mm.shape != [rows, classes] {
            return Err(R::PatternMismatch);
        }
        self.only_consumer(drop_id, &[mm_id.0])?;
        let drop_node = self.node(drop_id)?;
        let Op::Dropout {
            input: concat_id,
            mask,
        } = &drop_node.op
        else {
            return Err(R::PatternMismatch);
        };
        let concat_id = *concat_id;
        if drop_node.shape != [rows, hidden] || mask.shape() != [rows, hidden] {
            return Err(R::PatternMismatch);
        }
        self.mark(drop_id);
        self.only_consumer(concat_id, &[drop_id.0])?;
        let concat = self.node(concat_id)?;
        let Op::Concat { inputs, dim: 1 } = &concat.op else {
            return Err(R::PatternMismatch);
        };
        if inputs.is_empty() || concat.shape != [rows, hidden] {
            return Err(R::PatternMismatch);
        }
        self.mark(concat_id);

        // 各枝。
        struct Branch {
            id: NodeId,
            weight: usize,
            bias: Option<usize>,
            padding: usize,
            o: usize,
            k: usize,
            mask_t: usize,
            need: ConvPoolNeed,
        }
        let mut branches = Vec::new();
        let mut t_id: Option<NodeId> = None;
        let mut width = 0usize;
        for &cid in inputs {
            self.only_consumer(cid, &[concat_id.0])?;
            let c = self.node(cid)?;
            let Op::Conv1dReluAddMax {
                input,
                weight,
                bias,
                mask,
                padding,
                ..
            } = &c.op
            else {
                return Err(R::PatternMismatch);
            };
            if *t_id.get_or_insert(*input) != *input {
                return Err(R::PatternMismatch);
            }
            let w_shape = &self.node(*weight)?.shape;
            if w_shape.len() != 3 || c.shape.len() != 2 || c.shape[1] != w_shape[0] {
                return Err(R::PatternMismatch);
            }
            let o = w_shape[0];
            let weight_param = self.param(*weight, 3)?;
            let bias_param = match bias {
                Some(b) => Some(self.param(*b, 1)?),
                None => None,
            };
            // mask は毎 step 差し替わる葉そのものだけを許す（導出ノードは再生で値が追従しない）。
            let m = self.node(*mask)?;
            if !matches!(m.op, Op::Leaf) || m.requires_grad {
                return Err(R::PatternMismatch);
            }
            self.mark(*mask);
            self.mark(cid);
            width = width.checked_add(o).ok_or(R::PatternMismatch)?;
            branches.push(Branch {
                id: cid,
                weight: weight_param,
                bias: bias_param,
                padding: *padding,
                o,
                k: w_shape[2],
                mask_t: m.shape.last().copied().unwrap_or(0),
                need: ConvPoolNeed {
                    dx: self.node(*input)?.requires_grad,
                    dw: self.node(*weight)?.requires_grad,
                    db: bias.is_some_and(|b| self.nodes[b.0].requires_grad),
                },
            });
        }
        if width != hidden {
            return Err(R::PatternMismatch);
        }
        let t_id = t_id.ok_or(R::PatternMismatch)?;
        let mut conv_ids: Vec<usize> = branches.iter().map(|b| b.id.0).collect();
        conv_ids.sort_unstable();
        self.only_consumer(t_id, &conv_ids)?;
        let t_node = self.node(t_id)?;
        let Op::Transpose {
            input: r_id,
            dim0: 1,
            dim1: 2,
        } = &t_node.op
        else {
            return Err(R::PatternMismatch);
        };
        let r_id = *r_id;
        if t_node.shape.len() != 3 {
            return Err(R::PatternMismatch);
        }
        let (b, c, t) = (t_node.shape[0], t_node.shape[1], t_node.shape[2]);
        if b != rows {
            return Err(R::PatternMismatch);
        }
        self.mark(t_id);
        self.only_consumer(r_id, &[t_id.0])?;
        let r_node = self.node(r_id)?;
        let Op::Reshape { input: e_id } = &r_node.op else {
            return Err(R::PatternMismatch);
        };
        let e_id = *e_id;
        if r_node.shape != [b, t, c] {
            return Err(R::PatternMismatch);
        }
        self.mark(r_id);
        self.only_consumer(e_id, &[r_id.0])?;
        let e_node = self.node(e_id)?;
        let Op::Embedding {
            weight,
            index,
            padding_idx,
        } = &e_node.op
        else {
            return Err(R::PatternMismatch);
        };
        let n = b.checked_mul(t).ok_or(R::PatternMismatch)?;
        // `Var::embedding` は ids を `[n, 1]` から `[n, c]` へ broadcast して
        // `Op::Embedding.index` に積むため、tape 上の index 形状は `[B*T, C]` になる。
        if e_node.shape != [n, c] || index.shape() != [n, c] {
            return Err(R::PatternMismatch);
        }
        let emb_param = self.param(*weight, 2)?;
        if self.node(*weight)?.shape[1] != c {
            return Err(R::PatternMismatch);
        }
        let padding_idx = *padding_idx;
        self.mark(e_id);

        // 下ろし方 B の前提（満たさなければ計画を作らない）。
        let is_b = self.spec.lowering == Lowering::B;
        let mut multi = None;
        if is_b {
            let unsupported = || R::LoweringUnsupported;
            if rows < 2 || branches.iter().any(|br| !br.need.dx) {
                return Err(unsupported());
            }
            let mut shapes = Vec::with_capacity(branches.len());
            for br in &branches {
                let t_out = br
                    .padding
                    .checked_mul(2)
                    .and_then(|p| t.checked_add(p))
                    .and_then(|v| v.checked_sub(br.k))
                    .and_then(|v| v.checked_add(1))
                    .filter(|&v| v >= 1 && v == br.mask_t)
                    .ok_or_else(unsupported)?;
                shapes.push((br.o, t_out));
            }
            multi = Some(multi_forward_layout(rows, &shapes).map_err(|_| unsupported())?);
        }

        // 使われないノード・使われない param があれば拒否する。
        for id in 0..self.nodes.len() {
            let is_param = self.param_ix.contains_key(&id);
            if !self.used[id] {
                return Err(if is_param {
                    R::ParamMismatch
                } else {
                    R::PatternMismatch
                });
            }
        }

        // params の平坦配置。
        let mut params = Vec::new();
        let mut total = 0usize;
        for id in self.spec.params {
            let shape = self.node(*id)?.shape.clone();
            let len = numel(&shape)?;
            params.push(ParamSlot {
                node: id.0,
                shape,
                offset: total,
            });
            total = total.checked_add(len).ok_or(R::PatternMismatch)?;
        }
        let params_slot = self.alloc(total, SlotKind::Params);
        let grads_slot = self.alloc(total, SlotKind::Grads);
        for id in self.spec.params {
            self.node_value[id.0] = Some(params_slot);
            self.node_grad[id.0] = Some(grads_slot);
        }

        // 論理バッファ（A・B 共通）。
        let drop_out = self.alloc(numel(&[rows, hidden])?, SlotKind::Value);
        let drop_mask = self.alloc(numel(&[rows, hidden])?, SlotKind::Aux);
        self.node_value[drop_id.0] = Some(drop_out);
        let mm_out = self.alloc(numel(&[rows, classes])?, SlotKind::Value);
        self.node_value[mm_id.0] = Some(mm_out);
        let logits_out = self.alloc(numel(&[rows, classes])?, SlotKind::Value);
        self.node_value[logits_id.0] = Some(logits_out);
        let loss = self.alloc(1, SlotKind::Value);
        self.node_value[ce_id.0] = Some(loss);

        let logits_grad = self.alloc(numel(&[rows, classes])?, SlotKind::Grad);
        self.node_grad[logits_id.0] = Some(logits_grad);
        self.node_grad[mm_id.0] = Some(logits_grad);
        let drop_grad = self.alloc(numel(&[rows, hidden])?, SlotKind::Grad);
        self.node_grad[drop_id.0] = Some(drop_grad);
        let emb_grad = self.alloc(numel(&[n, c])?, SlotKind::Grad);
        self.node_grad[e_id.0] = Some(emb_grad);
        self.node_grad[r_id.0] = Some(emb_grad);

        let mut blocks = Vec::new();
        let mut off = 0usize;
        for (i, br) in branches.iter().enumerate() {
            blocks.push((
                ColumnBlock {
                    col_offset: off,
                    total_cols: hidden,
                },
                i,
            ));
            off += br.o;
        }
        let branch_grads: Vec<SlotId> = branches
            .iter()
            .map(|br| self.alloc(rows * br.o, SlotKind::Grad))
            .collect();
        for (br, g) in branches.iter().zip(&branch_grads) {
            self.node_grad[br.id.0] = Some(*g);
        }
        // eager の逆走査（id 降順）で出会う順に dX を `existing + contribution` で合流する。
        let mut order: Vec<usize> = (0..branches.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(branches[i].id.0));

        let gemm = GemmNnDims {
            m: rows,
            n: classes,
            k: hidden,
        };
        let (mut forward, mut backward);
        if let Some(layout) = multi {
            // B: `[B,C,T]` の転置中間値・枝ごとの pooled／arg／dX は作らない。
            let pooled3 = self.alloc(layout.pooled_len, SlotKind::Value);
            let info = self.alloc(layout.info_len, SlotKind::Aux);
            let bits = self.alloc(layout.bits_len, SlotKind::Aux);
            self.node_value[concat_id.0] = Some(pooled3);
            let parts: Vec<MultiBranchPart> = branches
                .iter()
                .enumerate()
                .map(|(i, br)| MultiBranchPart {
                    branch: i,
                    weight_param: br.weight,
                    bias_param: br.bias,
                    padding: br.padding,
                    o: br.o,
                    t_out: layout.branches[i].t_out,
                    need: br.need,
                    grad: branch_grads[i],
                })
                .collect();
            forward = vec![
                Part::EmbedConvPoolMultiForward {
                    table_param: emb_param,
                    ids_shape: [b, t],
                    branches: parts.clone(),
                    pooled3,
                    info,
                    bits,
                },
                Part::ConcatDropout {
                    branches: vec![(
                        pooled3,
                        ColumnBlock {
                            col_offset: 0,
                            total_cols: hidden,
                        },
                    )],
                    mask: drop_mask,
                    out: drop_out,
                    rows,
                },
            ];
            backward = Vec::new();
            self.finish_head(
                &mut forward,
                &mut backward,
                (
                    drop_out,
                    mm_out,
                    logits_out,
                    loss,
                    logits_grad,
                    drop_grad,
                    drop_mask,
                ),
                (fcw_param, bias_param),
                gemm,
                blocks
                    .iter()
                    .map(|(blk, i)| (branch_grads[*i], *blk))
                    .collect(),
            );
            backward.push(Part::ConvPoolMultiBackward {
                table_param: emb_param,
                branches: parts,
                info,
                bits,
                merge_order: order,
                dx: emb_grad,
            });
        } else {
            let emb_out = self.alloc(numel(&[n, c])?, SlotKind::Value);
            self.node_value[e_id.0] = Some(emb_out);
            self.node_value[r_id.0] = Some(emb_out);
            let t_out = self.alloc_shape(&t_node.shape, SlotKind::Value)?;
            self.node_value[t_id.0] = Some(t_out);
            let t_grad = self.alloc_shape(&t_node.shape, SlotKind::Grad)?;
            self.node_grad[t_id.0] = Some(t_grad);
            let mut branch_slots = Vec::new();
            for (i, br) in branches.iter().enumerate() {
                let pooled = self.alloc(numel(&[rows, br.o])?, SlotKind::Value);
                let arg = self.alloc(numel(&[rows, br.o])?, SlotKind::Aux);
                let dx = if br.need.dx {
                    Some(self.alloc_shape(&t_node.shape, SlotKind::Aux)?)
                } else {
                    None
                };
                self.node_value[br.id.0] = Some(pooled);
                branch_slots.push((pooled, arg, branch_grads[i], dx));
            }
            forward = vec![
                Part::EmbeddingForward {
                    table_param: emb_param,
                    out: emb_out,
                    n,
                    d: c,
                },
                Part::TransposeCopy {
                    src: emb_out,
                    dst: t_out,
                    b,
                    t,
                    c,
                },
            ];
            for (i, br) in branches.iter().enumerate() {
                forward.push(Part::ConvPoolForward {
                    branch: i,
                    input: t_out,
                    weight_param: br.weight,
                    bias_param: br.bias,
                    padding: br.padding,
                    pooled: branch_slots[i].0,
                    arg: branch_slots[i].1,
                });
            }
            forward.push(Part::ConcatDropout {
                branches: blocks
                    .iter()
                    .map(|(blk, i)| (branch_slots[*i].0, *blk))
                    .collect(),
                mask: drop_mask,
                out: drop_out,
                rows,
            });
            backward = Vec::new();
            self.finish_head(
                &mut forward,
                &mut backward,
                (
                    drop_out,
                    mm_out,
                    logits_out,
                    loss,
                    logits_grad,
                    drop_grad,
                    drop_mask,
                ),
                (fcw_param, bias_param),
                gemm,
                blocks
                    .iter()
                    .map(|(blk, i)| (branch_slots[*i].2, *blk))
                    .collect(),
            );
            for &i in &order {
                let br = &branches[i];
                backward.push(Part::ConvPoolBackward {
                    branch: i,
                    need: br.need,
                    input: t_out,
                    weight_param: br.weight,
                    bias_param: br.bias,
                    arg: branch_slots[i].1,
                    grad: branch_slots[i].2,
                    dx: branch_slots[i].3,
                    padding: br.padding,
                });
            }
            let sources: Vec<SlotId> = order.iter().filter_map(|&i| branch_slots[i].3).collect();
            if sources.is_empty() {
                return Err(R::PatternMismatch);
            }
            backward.push(Part::MergeAdd {
                target: t_grad,
                sources,
            });
            backward.push(Part::TransposeBackward {
                src: t_grad,
                dst: emb_grad,
                b,
                t,
                c,
            });
        }
        backward.push(Part::EmbeddingBackwardCsr {
            grad_in: emb_grad,
            table_param: emb_param,
            padding_idx,
        });
        let update = vec![Part::AdamWGrouped {
            params: (0..params.len()).collect(),
        }];

        Ok(ReplayPlan {
            key: self.key,
            forward,
            backward,
            update,
            buffers: self.buffers,
            node_value: self.node_value,
            node_grad: self.node_grad,
            params,
            params_slot,
            grads_slot,
            _not_send: PhantomData,
        })
    }

    /// A・B 共通の部品: 順伝播の GEMM と bias＋CE、逆伝播の CE の VJP・linear・dropout の分配。
    #[allow(clippy::type_complexity)]
    fn finish_head(
        &self,
        forward: &mut Vec<Part>,
        backward: &mut Vec<Part>,
        slots: (SlotId, SlotId, SlotId, SlotId, SlotId, SlotId, SlotId),
        params: (usize, usize),
        gemm: GemmNnDims,
        split: Vec<(SlotId, ColumnBlock)>,
    ) {
        let (drop_out, mm_out, logits_out, loss, logits_grad, drop_grad, drop_mask) = slots;
        let (fcw_param, bias_param) = params;
        forward.push(Part::GemmNn {
            a: drop_out,
            b_param: fcw_param,
            out: mm_out,
            dims: gemm,
        });
        forward.push(Part::HostBiasAddCe {
            mm: mm_out,
            bias_param,
            logits: logits_out,
            loss,
        });
        backward.push(Part::HostCeVjpBiasGrad {
            logits: logits_out,
            grad: logits_grad,
            bias_param,
        });
        backward.push(Part::LinearBackward {
            input: drop_out,
            weight_param: fcw_param,
            grad_out: logits_grad,
            dw_param: fcw_param,
            dx: drop_grad,
            dims: gemm,
        });
        backward.push(Part::SplitDropoutBackward {
            grad_in: drop_grad,
            mask: drop_mask,
            branches: split,
        });
    }

    /// CE の targets の形（キーから読む）。
    fn key_targets_shape(&self) -> Option<&[usize]> {
        match &self.key.nodes.get(self.spec.loss.0)?.op {
            super::key::KeyOp::CrossEntropyLoss { targets_shape, .. } => Some(targets_shape),
            _ => None,
        }
    }
}
