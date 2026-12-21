//! 再生ループ（設計 §4.3・§6・§11.1）: 計画と常駐状態で学習 1 step を流し、完了待ちを 2 回にする。
//!
//! 1 step の流れ: 入力検査 → ホスト準備（dropout マスク・CSR）→ cb1 の encode → 待ち 1 → ホストの CE →
//! cb2 の encode（逆伝播・予備・grouped AdamW・後処理）→ 待ち 2 → 検査 → スカラー確定。
//!
//! `step` は前半 `submit`（cb2 の encode まで。任意で早期投入）と後半 `finish`（待ち 2・検査・確定）に分かれ、
//! 間に先読み（`StagedInput`）を挟める。`finish` までほかの `submit` は拒否する。
//!
//! 不変条件:
//! - 入力の検査は、デバイスへ何かを書く前にすべて済ませる（失敗は `NotRun`）。先読みの結果は指紋が入力と
//!   一致したときだけ使い、食い違えば捨てて検査し直す（検査を省く経路はない）。
//! - 最初の部品が encode される前の失敗は `NotRun`（計画・状態とも無傷）。以後の失敗は計画を、
//!   `encode_adamw` 以降の失敗は状態も poison する。ホストへ黙って落とさない。
//! - 非有限は `Diverged`（params・m・v・スカラーを step 前へ戻す。密な VJP への切替は再生に無い）。
//! - `commit_adamw` は、待ち・失敗トークン・非有限の検査がすべて通った後にだけ呼ぶ。
//! - dropout マスクはグローバル RNG から引く。`Diverged` や、マスク生成後の失敗でも消費は戻らない。
//! - 非有限の検査は [`NonFiniteMode`] で置き場を選ぶ（構築時に確定）。`Gpu` は検査部品がフラグへ立てた
//!   ビットを読む。部品が `Unsupported`・失敗・「走った」ビット欠落ならホスト検査へ戻らず `Err` にする。

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, PAD_FILL};
use fandhe_ai_tensor_core::replay_parts::{
    ConvPoolBranchBackwardArgs, ConvPoolBranchDeviceArgs, ConvPoolMultiBackwardArgs,
    EmbedConvPoolMultiForwardArgs, NONFINITE_RAN_BIT, NonFiniteRange,
};
use fandhe_ai_tensor_core::replay_ref::{DxHitsBuf, dx_hits_from_arg};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, ColumnBlock, ConvPoolBackwardDeviceArgs, ConvPoolForwardDeviceArgs,
    DeviceBuffer, DeviceBufferView, DeviceMatrixLayout, DispatchFailureCell, EmbeddingCsr,
    EmbeddingGradTarget, GemmNnDims, RowFill, Tensor,
};

use super::key::{KeyOp, LeafRole};
use super::lower::{Part, ReplayPlan, SlotId};
use super::prefetch_mask::StagedMask;
use super::state::{PlanBuffers, ResidentState};
use super::{Lowering, UnsupportedReason};
use crate::conv_pool_fused::additive_mask_from_valid;
use crate::error::AutodiffError;
use crate::eval::{dense_vec_i32, dense_vec_ref};
use crate::var::Reduction;

/// 埋め込み ids を f32 に符号化できる上限（`upload_embedding_ids_checked` と同じ）。
const MAX_EXACT_ID: usize = 1 << 24;

fn invalid(msg: impl Into<String>) -> AutodiffError {
    AutodiffError::InvalidArgument(format!("replay run: {}", msg.into()))
}

fn mul(a: usize, b: usize) -> Result<usize, AutodiffError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("size overflows usize"))
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().fold(true, |ok, x| ok & x.is_finite())
}

/// 非有限の検査の置き場。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NonFiniteMode {
    /// 待ちの後に値をホストへ読み出して調べる（Metal 以外の既定）。
    Host,
    /// 検査部品（`BackendOps::nonfinite_flags_or_tracked`）が cb の最後で調べ、ホストはフラグだけを読む（Metal の既定）。
    Gpu,
}

/// フラグの語 0（待ち 1 側）とそのカテゴリ。
const WORD_WAIT1: usize = 0;
const BIT_POOLED: u32 = 1;
/// フラグの語 1（待ち 2 側）とそのカテゴリ。
const WORD_WAIT2: usize = 1;
const BIT_UPSTREAM: u32 = 1;
const BIT_PARAMS: u32 = 2;
const BIT_MOMENTS: u32 = 4;
const FLAG_WORDS: usize = 2;

/// フラグの語を読み、カテゴリのビットだけを返す。
/// - `expect_ran`: その側に検査対象があるとき真。「走った」ビットが無ければ `Err`（有限と読まない）。
/// - 既知のカテゴリ以外のビットが立っていれば `Err`。
pub(super) fn read_flag_word(
    t: &Tensor<f32>,
    (word, known): (usize, u32),
    expect_ran: bool,
) -> Result<u32, AutodiffError> {
    let dense = dense_vec_ref(t);
    let bits = dense
        .get(word)
        .ok_or_else(|| invalid("non-finite flags are shorter than expected"))?
        .to_bits();
    if expect_ran && bits & NONFINITE_RAN_BIT == 0 {
        return Err(invalid("non-finite check did not run"));
    }
    if bits & !(known | NONFINITE_RAN_BIT) != 0 {
        return Err(invalid("non-finite flags carry unknown bits"));
    }
    Ok(bits & known)
}

/// 加算マスクの入力。
#[derive(Clone, Copy)]
pub(crate) enum MaskInput<'a> {
    /// 加算マスク葉ごと（葉の `NodeId` 昇順）の `[N, M, T_out]`。値は `0.0` か `PAD_FILL` だけ。
    Additive(&'a [Tensor<f32>]),
    /// 有効マスク `[N, T_out]`（`None` は全位置が有効）。`conv1d_relu_masked_max` と同じ変換を行う。
    Valid(Option<&'a Tensor<bool>>),
}

pub(crate) struct StepInput<'a> {
    /// `[B, T]`。
    pub(crate) ids: &'a Tensor<i32>,
    pub(crate) masks: MaskInput<'a>,
    /// `[B]`。
    pub(crate) targets: &'a Tensor<i32>,
    pub(crate) lr: f32,
    pub(crate) weight_decay: f32,
}

/// 更新後に 0 で埋める params の行（`rows` は行番号の範囲）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ZeroRows {
    pub(crate) param: usize,
    pub(crate) rows: Range<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PostUpdate {
    pub(crate) zero_rows: Vec<ZeroRows>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DivergePoint {
    AfterWait1Pooled,
    HostCe,
    AfterWait2Upstream,
    AfterWait2Params,
    AfterWait2Moments,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StepOutcome {
    Applied { loss: f32 },
    Diverged { at: DivergePoint },
}

/// 影の結果。`grads` は params の並び（`ParamLayout`）の平坦な勾配。
#[derive(Debug)]
pub(crate) enum ShadowOutcome {
    Ran { loss: f32, grads: Vec<f32> },
    Diverged,
}

#[derive(Debug)]
pub(crate) enum ReplayStepError {
    /// 書き込み前に止まった。計画も状態も無傷（RNG は dropout マスク生成後なら消費済み）。
    NotRun(AutodiffError),
    /// 書き込み後の失敗。計画（と、更新を始めていれば状態）は以後使えない。
    Poisoned(AutodiffError),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReplayCounters {
    pub(crate) waits_last_step: usize,
    pub(crate) waits_total: usize,
    pub(crate) steps_applied: usize,
    pub(crate) steps_diverged: usize,
    /// 直前の step が encode した部品数（`restore_reserve` の 3 回の d2d コピーを含む）。
    pub(crate) parts_last_step: usize,
    /// 直前の step が待ちで区切った論理的な cb の数（通常 2・復元で 3）。
    pub(crate) batches_last_step: usize,
    /// 影の実行回数（待ちは `waits_*` に数えない）。
    pub(crate) shadow_runs: usize,
    /// 先読みの置き場を使った回数と、指紋の不一致で捨てた回数。
    pub(crate) staged_hits: usize,
    pub(crate) staged_mismatches: usize,
    /// 先読みしたマスクを使った回数と、グローバル RNG の状態が合わず捨てた回数。
    pub(crate) mask_hits: usize,
    pub(crate) mask_mismatches: usize,
}

/// 失敗を `NotRun`／`Poisoned` のどちらにするかを決める進行段階。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// 入力検査・準備・アップロード。デバイスの計画・状態は変えていない。
    Pre,
    /// cb1 の encode 中で、まだ 1 つも部品を積んでいない。
    FirstPart,
    /// 部品を積んだ後（待ち 1 の後のホスト処理を含む）。計画は使えない。
    Active,
    /// `encode_adamw` 以降。状態も使えない。
    StateDirty,
}

struct BranchInfo {
    o: usize,
    weight_param: usize,
    bias_param: Option<usize>,
    padding: usize,
    grad: SlotId,
    need: ConvPoolNeed,
    block: ColumnBlock,
    mask_ix: usize,
    t_out: usize,
}

struct MaskLeaf {
    shape: Vec<usize>,
}

/// 下ろし方 A の枝ごとの中間スロット。
#[derive(Clone, Copy)]
struct ASlots {
    pooled: SlotId,
    arg: SlotId,
    dx: SlotId,
}

/// 下ろし方ごとの前段（embedding から dX の合流まで）のスロット。
enum Front {
    A {
        emb_out: SlotId,
        t_out_slot: SlotId,
        t_grad: SlotId,
        slots: Vec<ASlots>,
        /// 逆伝播で出会う順の枝番号。
        order: Vec<usize>,
    },
    B {
        pooled3: SlotId,
        info: SlotId,
        bits: SlotId,
        merge_order: Vec<usize>,
    },
}

/// 計画の部品列を、ループが使う形へ読み出したもの（部品の並びが想定と違えば作らない）。
struct Layout {
    emb_param: usize,
    front: Front,
    n: usize,
    b: usize,
    t: usize,
    c: usize,
    vocab: usize,
    branches: Vec<BranchInfo>,
    rows: usize,
    hidden: usize,
    classes: usize,
    drop_mask: SlotId,
    drop_out: SlotId,
    drop_grad: SlotId,
    fcw_param: usize,
    bias_param: usize,
    mm_out: SlotId,
    logits_grad: SlotId,
    emb_grad: SlotId,
    padding_idx: Option<usize>,
    masks: Vec<MaskLeaf>,
    poff: Vec<usize>,
    pshape: Vec<Vec<usize>>,
    p: f32,
}

impl Layout {
    /// cb1 が encode する部品数。A は embedding・転置・枝ごとの conv と concat・GEMM・bias の写し、
    /// B は融合順伝播・concat・GEMM・bias の写し。
    fn parts_cb1(&self) -> usize {
        match self.front {
            Front::A { .. } => 4 + 2 * self.branches.len(),
            Front::B { .. } => 4,
        }
    }

    /// 逆伝播の部品数。A は dX・dW・枝ごとの split と conv 逆伝播・dX の合流・転置・CSR、
    /// B は dX・dW・枝ごとの split・融合逆伝播・CSR。
    fn parts_backward(&self) -> usize {
        let k = self.branches.len();
        match self.front {
            Front::A { .. } => 4 + 2 * k + k.saturating_sub(1).max(1),
            Front::B { .. } => 4 + k,
        }
    }

    /// 更新・後処理の部品数（予備のコピー 3・grouped AdamW・行の埋め直し）。
    fn parts_update(&self, post: &PostUpdate) -> usize {
        4 + post.zero_rows.len()
    }
}

/// 待ち 1 の検査対象（A は枝ごとの pooled、B は pooled3）。
fn pooled_slots(lay: &Layout) -> Vec<SlotId> {
    match &lay.front {
        Front::A { slots, .. } => slots.iter().map(|s| s.pooled).collect(),
        Front::B { pooled3, .. } => vec![*pooled3],
    }
}

/// いずれかのスロットが空でないか。スロットの取得失敗は `Err` で返す（空と同一視しない）。
fn any_slot_nonempty(
    bufs: &PlanBuffers,
    slots: impl IntoIterator<Item = SlotId>,
) -> Result<bool, AutodiffError> {
    for s in slots {
        if bufs.slot(s)?.numel() > 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn bad_plan(what: &str) -> AutodiffError {
    invalid(format!(
        "plan does not match the replay loop ({what}): {}",
        UnsupportedReason::PatternMismatch.as_str()
    ))
}

impl Layout {
    fn from_plan(plan: &ReplayPlan) -> Result<Self, AutodiffError> {
        match plan.key.lowering {
            Lowering::A => Self::from_plan_a(plan),
            Lowering::B => Self::from_plan_b(plan),
        }
    }

    fn from_plan_a(plan: &ReplayPlan) -> Result<Self, AutodiffError> {
        let mut fwd = plan.forward.iter();
        let Some(Part::EmbeddingForward {
            table_param,
            out: emb_out,
            n,
            d,
        }) = fwd.next()
        else {
            return Err(bad_plan("embedding"));
        };
        let Some(Part::TransposeCopy {
            src,
            dst: t_out_slot,
            b,
            t,
            c,
        }) = fwd.next()
        else {
            return Err(bad_plan("transpose"));
        };
        if src != emb_out || *d != *c || mul(*b, *t)? != *n {
            return Err(bad_plan("embedding shape"));
        }
        let mut conv_fwd = Vec::new();
        let mut rest = Vec::new();
        for part in fwd {
            match part {
                Part::ConvPoolForward { .. } if rest.is_empty() => conv_fwd.push(part),
                other => rest.push(other),
            }
        }
        if conv_fwd.is_empty() {
            return Err(bad_plan("conv branches"));
        }
        let [
            Part::ConcatDropout {
                branches: cat_branches,
                mask: drop_mask,
                out: drop_out,
                rows,
            },
            Part::GemmNn {
                a,
                b_param: fcw_param,
                out: mm_out,
                dims,
            },
            Part::HostBiasAddCe {
                mm,
                bias_param,
                logits: _,
                loss: _,
            },
        ] = rest.as_slice()
        else {
            return Err(bad_plan("forward tail"));
        };
        if a != drop_out || mm != mm_out || cat_branches.len() != conv_fwd.len() || *rows != *b {
            return Err(bad_plan("forward wiring"));
        }
        let (hidden, classes) = (dims.k, dims.n);
        if dims.m != *rows {
            return Err(bad_plan("gemm dims"));
        }

        let mut bwd = plan.backward.iter();
        let (
            Some(Part::HostCeVjpBiasGrad {
                grad: logits_grad,
                bias_param: ce_bias,
                ..
            }),
            Some(Part::LinearBackward {
                input,
                weight_param: lin_w,
                grad_out,
                dw_param,
                dx: drop_grad,
                dims: lin_dims,
            }),
            Some(Part::SplitDropoutBackward {
                grad_in,
                mask: split_mask,
                branches: split_branches,
            }),
        ) = (bwd.next(), bwd.next(), bwd.next())
        else {
            return Err(bad_plan("backward head"));
        };
        if ce_bias != bias_param
            || input != drop_out
            || lin_w != fcw_param
            || dw_param != fcw_param
            || grad_out != logits_grad
            || lin_dims != dims
            || grad_in != drop_grad
            || split_mask != drop_mask
            || split_branches.len() != conv_fwd.len()
        {
            return Err(bad_plan("backward head wiring"));
        }
        let mut conv_bwd = Vec::new();
        let mut tail = Vec::new();
        for part in bwd {
            match part {
                Part::ConvPoolBackward { .. } if tail.is_empty() => conv_bwd.push(part),
                other => tail.push(other),
            }
        }
        let [
            Part::MergeAdd { target, sources },
            Part::TransposeBackward {
                src: tb_src,
                dst: emb_grad,
                b: tb_b,
                t: tb_t,
                c: tb_c,
            },
            Part::EmbeddingBackwardCsr {
                grad_in,
                table_param: emb_table,
                padding_idx,
            },
        ] = tail.as_slice()
        else {
            return Err(bad_plan("backward tail"));
        };
        if tb_src != target
            || (tb_b, tb_t, tb_c) != (b, t, c)
            || grad_in != emb_grad
            || emb_table != table_param
            || conv_bwd.len() != conv_fwd.len()
        {
            return Err(bad_plan("backward tail wiring"));
        }
        match plan.update.as_slice() {
            [Part::AdamWGrouped { params }] if params.iter().copied().eq(0..plan.params.len()) => {}
            _ => return Err(bad_plan("update")),
        }

        // 加算マスク葉と、枝ごとの葉の対応。
        let nodes = &plan.key.nodes;
        let mut leaf_nodes: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.op, KeyOp::Leaf(LeafRole::StepAddMask)))
            .map(|(i, _)| i)
            .collect();
        leaf_nodes.sort_unstable();
        let concat = nodes
            .iter()
            .find(|n| matches!(n.op, KeyOp::Concat { .. }))
            .ok_or_else(|| bad_plan("concat node"))?;
        if concat.inputs.len() != conv_fwd.len() {
            return Err(bad_plan("concat inputs"));
        }
        let masks: Vec<MaskLeaf> = leaf_nodes
            .iter()
            .map(|&i| MaskLeaf {
                shape: nodes[i].shape.clone(),
            })
            .collect();

        let mut branches = Vec::with_capacity(conv_fwd.len());
        let mut slots = Vec::with_capacity(conv_fwd.len());
        for (i, part) in conv_fwd.iter().enumerate() {
            let Part::ConvPoolForward {
                branch,
                input: fin,
                weight_param,
                bias_param: fb,
                padding,
                pooled,
                arg,
            } = part
            else {
                return Err(bad_plan("conv forward"));
            };
            if *branch != i || fin != t_out_slot || cat_branches[i].0 != *pooled {
                return Err(bad_plan("conv forward wiring"));
            }
            let conv_node = nodes
                .get(concat.inputs[i])
                .ok_or_else(|| bad_plan("conv node"))?;
            let mask_node = *conv_node
                .inputs
                .last()
                .ok_or_else(|| bad_plan("conv mask"))?;
            let mask_ix = leaf_nodes
                .binary_search(&mask_node)
                .map_err(|_| bad_plan("mask leaf"))?;
            let ms = &masks[mask_ix].shape;
            let o = plan
                .params
                .get(*weight_param)
                .and_then(|p| p.shape.first().copied())
                .ok_or_else(|| bad_plan("conv weight"))?;
            let [mn, mm_dim, t_out] = ms.as_slice() else {
                return Err(bad_plan("mask rank"));
            };
            if *mn != *b || (*mm_dim != 1 && *mm_dim != o) || *t_out == 0 {
                return Err(bad_plan("mask shape"));
            }
            let Some(bp) = conv_bwd.iter().find_map(|p| match p {
                Part::ConvPoolBackward {
                    branch,
                    need,
                    input,
                    weight_param: bw,
                    bias_param: bb,
                    arg: barg,
                    grad,
                    dx: Some(dx),
                    padding: bpad,
                } if *branch == i => Some((need, input, bw, bb, barg, grad, dx, bpad)),
                _ => None,
            }) else {
                return Err(bad_plan("conv backward"));
            };
            let (need, binput, bw, bb, barg, grad, dx, bpad) = bp;
            if binput != t_out_slot
                || bw != weight_param
                || bb != fb
                || barg != arg
                || bpad != padding
                || split_branches[i].0 != *grad
                || split_branches[i].1 != cat_branches[i].1
                || !need.dw
                || !need.dx
                || need.db != fb.is_some()
            {
                return Err(bad_plan("conv backward wiring"));
            }
            branches.push(BranchInfo {
                o,
                weight_param: *weight_param,
                bias_param: *fb,
                padding: *padding,
                grad: *grad,
                need: *need,
                block: cat_branches[i].1,
                mask_ix,
                t_out: *t_out,
            });
            slots.push(ASlots {
                pooled: *pooled,
                arg: *arg,
                dx: *dx,
            });
        }
        let order: Vec<usize> = conv_bwd
            .iter()
            .map(|p| match p {
                Part::ConvPoolBackward { branch, .. } => *branch,
                _ => usize::MAX,
            })
            .collect();
        let mut seen = vec![false; branches.len()];
        for &i in &order {
            match seen.get_mut(i) {
                Some(s) if !*s => *s = true,
                _ => return Err(bad_plan("conv backward order")),
            }
        }
        if sources.len() != order.len()
            || sources.iter().zip(&order).any(|(s, &i)| *s != slots[i].dx)
        {
            return Err(bad_plan("merge sources"));
        }
        Self::assemble(
            plan,
            Front::A {
                emb_out: *emb_out,
                t_out_slot: *t_out_slot,
                t_grad: *target,
                slots,
                order,
            },
            branches,
            masks,
            Head {
                table_param: *table_param,
                n: *n,
                b: *b,
                t: *t,
                c: *c,
                rows: *rows,
                hidden,
                classes,
                drop_mask: *drop_mask,
                drop_out: *drop_out,
                drop_grad: *drop_grad,
                fcw_param: *fcw_param,
                bias_param: *bias_param,
                mm_out: *mm_out,
                logits_grad: *logits_grad,
                emb_grad: *emb_grad,
                padding_idx: *padding_idx,
            },
        )
    }

    /// 前段（A・B 共通の後始末）: 幅・勾配の被覆・語彙・dropout の p を確かめて `Layout` にまとめる。
    fn assemble(
        plan: &ReplayPlan,
        front: Front,
        branches: Vec<BranchInfo>,
        masks: Vec<MaskLeaf>,
        h: Head,
    ) -> Result<Self, AutodiffError> {
        let width = branches.iter().try_fold(0usize, |a, br| {
            a.checked_add(br.o).ok_or_else(|| bad_plan("width"))
        })?;
        if width != h.hidden || branches.iter().any(|br| br.block.total_cols != h.hidden) {
            return Err(bad_plan("hidden width"));
        }

        // どの param の勾配も、この step でちょうど 1 回ずつ書かれる。
        let mut written = vec![0u32; plan.params.len()];
        let mut mark = |i: usize| -> Result<(), AutodiffError> {
            *written.get_mut(i).ok_or_else(|| bad_plan("param index"))? += 1;
            Ok(())
        };
        mark(h.table_param)?;
        mark(h.fcw_param)?;
        mark(h.bias_param)?;
        for br in &branches {
            mark(br.weight_param)?;
            if let Some(bp) = br.bias_param {
                mark(bp)?;
            }
        }
        if written.iter().any(|&w| w != 1) {
            return Err(bad_plan("gradient coverage"));
        }

        let vocab = plan
            .params
            .get(h.table_param)
            .and_then(|p| p.shape.first().copied())
            .ok_or_else(|| bad_plan("embedding table"))?;
        if vocab > MAX_EXACT_ID {
            return Err(invalid("vocabulary is too large to encode ids as f32"));
        }
        let p = plan
            .key
            .dropout_p_bits
            .map(f32::from_bits)
            .ok_or_else(|| bad_plan("dropout p"))?;
        Ok(Self {
            emb_param: h.table_param,
            front,
            n: h.n,
            b: h.b,
            t: h.t,
            c: h.c,
            vocab,
            branches,
            rows: h.rows,
            hidden: h.hidden,
            classes: h.classes,
            drop_mask: h.drop_mask,
            drop_out: h.drop_out,
            drop_grad: h.drop_grad,
            fcw_param: h.fcw_param,
            bias_param: h.bias_param,
            mm_out: h.mm_out,
            logits_grad: h.logits_grad,
            emb_grad: h.emb_grad,
            padding_idx: h.padding_idx,
            masks,
            poff: plan.params.iter().map(|p| p.offset).collect(),
            pshape: plan.params.iter().map(|p| p.shape.clone()).collect(),
            p,
        })
    }

    /// 加算マスク葉の一覧（葉の `NodeId` 昇順）と、Concat の入力数。
    fn mask_leaves(plan: &ReplayPlan) -> Result<(Vec<usize>, Vec<MaskLeaf>, usize), AutodiffError> {
        let nodes = &plan.key.nodes;
        let mut leaf_nodes: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| matches!(n.op, KeyOp::Leaf(LeafRole::StepAddMask)))
            .map(|(i, _)| i)
            .collect();
        leaf_nodes.sort_unstable();
        let concat = nodes
            .iter()
            .find(|n| matches!(n.op, KeyOp::Concat { .. }))
            .ok_or_else(|| bad_plan("concat node"))?;
        let masks = leaf_nodes
            .iter()
            .map(|&i| MaskLeaf {
                shape: nodes[i].shape.clone(),
            })
            .collect();
        Ok((leaf_nodes, masks, concat.inputs.len()))
    }

    fn from_plan_b(plan: &ReplayPlan) -> Result<Self, AutodiffError> {
        let [
            Part::EmbedConvPoolMultiForward {
                table_param,
                ids_shape,
                branches: fb,
                pooled3,
                info,
                bits,
            },
            Part::ConcatDropout {
                branches: cat_branches,
                mask: drop_mask,
                out: drop_out,
                rows,
            },
            Part::GemmNn {
                a,
                b_param: fcw_param,
                out: mm_out,
                dims,
            },
            Part::HostBiasAddCe {
                mm,
                bias_param,
                logits: _,
                loss: _,
            },
        ] = plan.forward.as_slice()
        else {
            return Err(bad_plan("forward (B)"));
        };
        let [b, t] = *ids_shape;
        let (hidden, classes) = (dims.k, dims.n);
        if a != drop_out
            || mm != mm_out
            || *rows != b
            || dims.m != *rows
            || cat_branches.len() != 1
            || cat_branches[0].0 != *pooled3
            || cat_branches[0].1
                != (ColumnBlock {
                    col_offset: 0,
                    total_cols: hidden,
                })
            || fb.is_empty()
        {
            return Err(bad_plan("forward wiring (B)"));
        }
        let [
            Part::HostCeVjpBiasGrad {
                grad: logits_grad,
                bias_param: ce_bias,
                ..
            },
            Part::LinearBackward {
                input,
                weight_param: lin_w,
                grad_out,
                dw_param,
                dx: drop_grad,
                dims: lin_dims,
            },
            Part::SplitDropoutBackward {
                grad_in,
                mask: split_mask,
                branches: split_branches,
            },
            Part::ConvPoolMultiBackward {
                table_param: bwd_table,
                branches: bb,
                info: b_info,
                bits: b_bits,
                merge_order,
                dx: emb_grad,
            },
            Part::EmbeddingBackwardCsr {
                grad_in: csr_in,
                table_param: emb_table,
                padding_idx,
            },
        ] = plan.backward.as_slice()
        else {
            return Err(bad_plan("backward (B)"));
        };
        if ce_bias != bias_param
            || input != drop_out
            || lin_w != fcw_param
            || dw_param != fcw_param
            || grad_out != logits_grad
            || lin_dims != dims
            || grad_in != drop_grad
            || split_mask != drop_mask
            || split_branches.len() != fb.len()
            || bwd_table != table_param
            || emb_table != table_param
            || csr_in != emb_grad
            || b_info != info
            || b_bits != bits
            || bb != fb
        {
            return Err(bad_plan("backward wiring (B)"));
        }
        match plan.update.as_slice() {
            [Part::AdamWGrouped { params }] if params.iter().copied().eq(0..plan.params.len()) => {}
            _ => return Err(bad_plan("update")),
        }
        let mut seen = vec![false; fb.len()];
        if merge_order.len() != fb.len()
            || merge_order.iter().any(|&i| match seen.get_mut(i) {
                Some(s) if !*s => {
                    *s = true;
                    false
                }
                _ => true,
            })
        {
            return Err(bad_plan("merge order"));
        }

        let nodes = &plan.key.nodes;
        let (leaf_nodes, masks, concat_inputs) = Self::mask_leaves(plan)?;
        if concat_inputs != fb.len() {
            return Err(bad_plan("concat inputs"));
        }
        let concat = nodes
            .iter()
            .find(|n| matches!(n.op, KeyOp::Concat { .. }))
            .ok_or_else(|| bad_plan("concat node"))?;
        let mut branches = Vec::with_capacity(fb.len());
        let mut off = 0usize;
        for (i, br) in fb.iter().enumerate() {
            let conv_node = nodes
                .get(concat.inputs[i])
                .ok_or_else(|| bad_plan("conv node"))?;
            let mask_node = *conv_node
                .inputs
                .last()
                .ok_or_else(|| bad_plan("conv mask"))?;
            let mask_ix = leaf_nodes
                .binary_search(&mask_node)
                .map_err(|_| bad_plan("mask leaf"))?;
            let o = plan
                .params
                .get(br.weight_param)
                .and_then(|p| p.shape.first().copied())
                .ok_or_else(|| bad_plan("conv weight"))?;
            let [mn, mm_dim, t_out] = masks[mask_ix].shape.as_slice() else {
                return Err(bad_plan("mask rank"));
            };
            if *mn != b
                || (*mm_dim != 1 && *mm_dim != o)
                || *t_out == 0
                || br.branch != i
                || br.o != o
                || br.t_out != *t_out
                || !br.need.dw
                || !br.need.dx
                || br.need.db != br.bias_param.is_some()
                || split_branches[i].0 != br.grad
                || split_branches[i].1
                    != (ColumnBlock {
                        col_offset: off,
                        total_cols: hidden,
                    })
            {
                return Err(bad_plan("conv wiring (B)"));
            }
            branches.push(BranchInfo {
                o,
                weight_param: br.weight_param,
                bias_param: br.bias_param,
                padding: br.padding,
                grad: br.grad,
                need: br.need,
                block: split_branches[i].1,
                mask_ix,
                t_out: *t_out,
            });
            off = off.checked_add(o).ok_or_else(|| bad_plan("width"))?;
        }
        let n = mul(b, t)?;
        let c = plan
            .params
            .get(*table_param)
            .and_then(|p| p.shape.get(1).copied())
            .ok_or_else(|| bad_plan("embedding table"))?;
        Self::assemble(
            plan,
            Front::B {
                pooled3: *pooled3,
                info: *info,
                bits: *bits,
                merge_order: merge_order.clone(),
            },
            branches,
            masks,
            Head {
                table_param: *table_param,
                n,
                b,
                t,
                c,
                rows: *rows,
                hidden,
                classes,
                drop_mask: *drop_mask,
                drop_out: *drop_out,
                drop_grad: *drop_grad,
                fcw_param: *fcw_param,
                bias_param: *bias_param,
                mm_out: *mm_out,
                logits_grad: *logits_grad,
                emb_grad: *emb_grad,
                padding_idx: *padding_idx,
            },
        )
    }
}

/// `Layout::assemble` へ渡す、下ろし方に依らない部品の配線。
struct Head {
    table_param: usize,
    n: usize,
    b: usize,
    t: usize,
    c: usize,
    rows: usize,
    hidden: usize,
    classes: usize,
    drop_mask: SlotId,
    drop_out: SlotId,
    drop_grad: SlotId,
    fcw_param: usize,
    bias_param: usize,
    mm_out: SlotId,
    logits_grad: SlotId,
    emb_grad: SlotId,
    padding_idx: Option<usize>,
}

/// ループ専用のバッファ（計画のスロットに無い入力と bias の写し）。
struct StepBuffers {
    ids: DeviceBuffer<f32>,
    masks: Vec<DeviceBuffer<f32>>,
    bias_stage: DeviceBuffer<f32>,
}

/// 1 step のホスト準備の結果。
struct Prepared {
    ids: Tensor<f32>,
    masks: Vec<Tensor<f32>>,
    offsets: Vec<u32>,
    perm: Vec<u32>,
}

/// 先読みで検査済みの入力。`Prepared` は入力とレイアウトだけから決まる。
/// - 使う前に `fp` を入力と全ビットで突き合わせる（ハッシュは使わない）。
/// - 破棄の規則は `set.rs`。ここでは実行器の識別子と指紋だけを見る。
pub(crate) struct StagedInput {
    runner: u64,
    fp: Fingerprint,
    prepared: Prepared,
    /// 先読みした dropout マスク。入力の指紋とは独立に、入口でグローバル RNG の状態で照合する。
    mask: Option<StagedMask>,
}

impl StagedInput {
    pub(crate) fn has_mask(&self) -> bool {
        self.mask.is_some()
    }
}

/// `check_inputs` が検証した入力の写し。`targets` は `Prepared` に入らないがここで検証済みなので含める。
struct Fingerprint {
    ids_shape: Vec<usize>,
    ids: Vec<i32>,
    targets_shape: Vec<usize>,
    targets: Vec<i32>,
    masks: MaskFingerprint,
}

enum MaskFingerprint {
    /// `Prepared::masks` が入力のコピーなので、そちらと突き合わせる。
    Additive,
    Valid(Option<(Vec<usize>, Vec<bool>)>),
}

impl Fingerprint {
    fn of(input: &StepInput<'_>) -> Self {
        Self {
            ids_shape: input.ids.shape().to_vec(),
            ids: dense_vec_i32(input.ids),
            targets_shape: input.targets.shape().to_vec(),
            targets: dense_vec_i32(input.targets),
            masks: match input.masks {
                MaskInput::Additive(_) => MaskFingerprint::Additive,
                MaskInput::Valid(v) => {
                    MaskFingerprint::Valid(v.map(|m| (m.shape().to_vec(), m.host_slice().to_vec())))
                }
            },
        }
    }

    fn matches(&self, prepared: &Prepared, input: &StepInput<'_>) -> bool {
        let masks_match = match (&self.masks, input.masks) {
            (MaskFingerprint::Additive, MaskInput::Additive(ts)) => {
                ts.len() == prepared.masks.len()
                    && ts.iter().zip(&prepared.masks).all(|(a, b)| {
                        a.shape() == b.shape()
                            && dense_vec_ref(a)
                                .iter()
                                .zip(dense_vec_ref(b).iter())
                                .all(|(x, y)| x.to_bits() == y.to_bits())
                    })
            }
            (MaskFingerprint::Valid(mine), MaskInput::Valid(theirs)) => match (mine, theirs) {
                (None, None) => true,
                (Some((shape, data)), Some(m)) => {
                    m.shape() == shape.as_slice() && m.host_slice() == data.as_slice()
                }
                _ => false,
            },
            _ => false,
        };
        masks_match
            && input.ids.shape() == self.ids_shape.as_slice()
            && input.targets.shape() == self.targets_shape.as_slice()
            && dense_vec_i32(input.ids) == self.ids
            && dense_vec_i32(input.targets) == self.targets
    }
}

/// `submit` の結果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Launched {
    /// cb2 を積み終えた。`finish` で待ち 2 以降を進める。
    InFlight,
    /// 待ち 1 の後の `Diverged` で、cb2 を積まずに終わった。
    Done(StepOutcome),
}

/// `submit` から `finish` の間に持ち越す値。
struct InFlight {
    _prep: Prepared,
    host: HostValues,
    pending: super::state::PendingAdamW,
    gpu: bool,
}

/// ids から embedding 逆伝播の CSR を作る（計数ソート。行ごとの添字は昇順）。
fn build_embedding_csr(ids: &[i32], vocab: usize) -> Result<(Vec<u32>, Vec<u32>), AutodiffError> {
    u32::try_from(ids.len()).map_err(|_| invalid("too many ids for a CSR"))?;
    let rows = vocab
        .checked_add(1)
        .filter(|&r| u32::try_from(r).is_ok())
        .ok_or_else(|| invalid("vocabulary is too large for a CSR"))?;
    let mut offsets = vec![0u32; rows];
    let row_of = |id: i32| -> Result<usize, AutodiffError> {
        usize::try_from(id)
            .ok()
            .filter(|&r| r < vocab)
            .ok_or_else(|| invalid(format!("id {id} is outside 0..{vocab}")))
    };
    for &id in ids {
        offsets[row_of(id)? + 1] += 1;
    }
    for r in 0..rows - 1 {
        offsets[r + 1] += offsets[r];
    }
    let mut next = offsets.clone();
    let mut perm = vec![0u32; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        let r = row_of(id)?;
        let slot = perm
            .get_mut(next[r] as usize)
            .ok_or_else(|| invalid("CSR position is out of range"))?;
        // `ids.len()` が u32 に収まることは確認済み。
        *slot = i as u32;
        next[r] += 1;
    }
    Ok((offsets, perm))
}

fn upload(
    ops: &dyn BackendOps,
    t: &Tensor<f32>,
    dst: &mut DeviceBuffer<f32>,
    offset: usize,
) -> Result<(), AutodiffError> {
    let mem = ops
        .memory_ops()
        .ok_or_else(|| BackendError::Unsupported("replay run: backend has no MemoryOps".into()))?;
    mem.upload_into(t, dst, offset)?;
    Ok(())
}

fn tensor(data: Vec<f32>, shape: &[usize]) -> Result<Tensor<f32>, AutodiffError> {
    Ok(Tensor::new(data, shape)?)
}

/// `slots` の出力バッファを取り出して `f` に渡し、必ず戻す（`f` の失敗でも戻す）。
fn with_taken<R>(
    bufs: &mut PlanBuffers,
    slots: &[SlotId],
    f: impl FnOnce(&PlanBuffers, &mut [DeviceBuffer<f32>]) -> Result<R, AutodiffError>,
) -> Result<R, AutodiffError> {
    let mut taken = Vec::with_capacity(slots.len());
    for &s in slots {
        match bufs.take(s) {
            Ok(b) => taken.push(b),
            Err(e) => {
                for (&s, b) in slots.iter().zip(taken) {
                    bufs.put(s, b)?;
                }
                return Err(e);
            }
        }
    }
    let r = f(bufs, &mut taken);
    for (&s, b) in slots.iter().zip(taken) {
        bufs.put(s, b)?;
    }
    r
}

fn view<'a>(
    b: &'a DeviceBuffer<f32>,
    offset: usize,
    shape: &'a [usize],
) -> Result<DeviceBufferView<'a>, AutodiffError> {
    Ok(DeviceBufferView::new(b, offset, shape)?)
}

/// 記録済みの 1 計画を再生する実行器。`!Send`。
pub(crate) struct ReplayRunner {
    plan: ReplayPlan,
    bufs: PlanBuffers,
    step: StepBuffers,
    lay: Layout,
    post: PostUpdate,
    poisoned: bool,
    counters: ReplayCounters,
    token: DispatchFailureCell,
    mode: NonFiniteMode,
    /// `Gpu` のときだけ持つ検査フラグ（語 0＝待ち 1 側・語 1＝待ち 2 側。`u32` のビット列）。
    /// 失敗トークンとは別にし、`Diverged` と `Poisoned` の区別を保つ。
    flags: Option<DeviceBuffer<f32>>,
    serial: u64,
    inflight: Option<InFlight>,
    /// 待ちを `synchronize_device_spin` で行うか（構築後に `with_wait_spin` で確定する）。
    wait_spin: bool,
}

static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);

impl ReplayRunner {
    /// 非有限の検査の置き場は診断用の切り替えと `ops` のバックエンドから決める（[`super::nonfinite_switch`]）。
    pub(crate) fn new(
        ops: &dyn BackendOps,
        plan: ReplayPlan,
        bufs: PlanBuffers,
        state: &ResidentState,
        post: PostUpdate,
    ) -> Result<Self, AutodiffError> {
        let mode = super::nonfinite_switch::choice().resolve(ops.device());
        Self::new_with_mode(ops, plan, bufs, state, post, mode)
    }

    /// 部品の並び・配線・勾配の被覆・後処理の範囲を検査し、ループ専用バッファを確保する。
    /// `Gpu` はフラグを確保し、検査部品の対応を空の呼び出しで確かめる（未対応は `Err`）。
    pub(crate) fn new_with_mode(
        ops: &dyn BackendOps,
        plan: ReplayPlan,
        bufs: PlanBuffers,
        state: &ResidentState,
        post: PostUpdate,
        mode: NonFiniteMode,
    ) -> Result<Self, AutodiffError> {
        bufs.validate_for(&plan, state)?;
        let lay = Layout::from_plan(&plan)?;
        for z in &post.zero_rows {
            let shape = lay
                .pshape
                .get(z.param)
                .ok_or_else(|| invalid("post-update param is out of range"))?;
            let [rows, _] = shape.as_slice() else {
                return Err(invalid("post-update param must be rank 2"));
            };
            if z.rows.start > z.rows.end || z.rows.end > *rows {
                return Err(invalid("post-update rows are out of range"));
            }
        }
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported("replay run: backend has no MemoryOps".into())
        })?;
        let alloc = |len: usize| -> Result<DeviceBuffer<f32>, AutodiffError> {
            let b = mem.alloc_zeroed(&[len])?;
            if b.device() != ops.device() || b.generation() != state.generation() {
                return Err(BackendError::DeviceMismatch.into());
            }
            Ok(b)
        };
        let masks = lay
            .masks
            .iter()
            .map(|m| alloc(m.shape.iter().try_fold(1usize, |a, &d| mul(a, d))?))
            .collect::<Result<Vec<_>, _>>()?;
        let step = StepBuffers {
            ids: alloc(lay.n)?,
            masks,
            bias_stage: alloc(lay.classes)?,
        };
        let flags = match mode {
            NonFiniteMode::Host => None,
            NonFiniteMode::Gpu => {
                let mut f = alloc(FLAG_WORDS)?;
                ops.nonfinite_flags_or_tracked(
                    &[],
                    &mut f,
                    WORD_WAIT1,
                    &DispatchFailureCell::new(),
                )?;
                Some(f)
            }
        };
        Ok(Self {
            plan,
            bufs,
            step,
            lay,
            post,
            poisoned: false,
            counters: ReplayCounters::default(),
            token: DispatchFailureCell::new(),
            mode,
            flags,
            serial: NEXT_SERIAL.fetch_add(1, Ordering::Relaxed),
            inflight: None,
            wait_spin: false,
        })
    }

    /// 待ち方を指定する。確認・検査・commit の順序は変わらず、待ちの primitive だけが替わる。
    pub(crate) fn with_wait_spin(mut self, spin: bool) -> Self {
        self.wait_spin = spin;
        self
    }

    pub(crate) fn wait_spin(&self) -> bool {
        self.wait_spin
    }

    pub(crate) fn nonfinite_mode(&self) -> NonFiniteMode {
        self.mode
    }

    pub(crate) fn counters(&self) -> ReplayCounters {
        self.counters
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub(crate) fn plan(&self) -> &ReplayPlan {
        &self.plan
    }

    /// 更新後の後処理（構造キーには含まれないので、再利用時に照合する）。
    pub(crate) fn post(&self) -> &PostUpdate {
        &self.post
    }

    /// 直前の step が読んだ GEMM 出力と lin_b（テスト用）。
    #[cfg(test)]
    pub(super) fn read_mm_and_bias(
        &self,
        ops: &dyn BackendOps,
    ) -> Result<(Tensor<f32>, Tensor<f32>), AutodiffError> {
        let mem = ops.memory_ops().ok_or_else(|| invalid("no MemoryOps"))?;
        let mm = mem.download(self.bufs.slot(self.lay.mm_out)?)?;
        let mm = tensor(
            dense_vec_ref(&mm).to_vec(),
            &[self.lay.rows, self.lay.classes],
        )?;
        Ok((mm, mem.download(&self.step.bias_stage)?))
    }

    /// 学習 1 step を流す（テスト用）。cb2 の commit を早めず、先読みの置き場も使わない。
    #[cfg(test)]
    pub(crate) fn step(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
    ) -> Result<StepOutcome, ReplayStepError> {
        match self.submit(ops, state, input, None, false)? {
            Launched::Done(outcome) => Ok(outcome),
            Launched::InFlight => self.finish(ops, state),
        }
    }

    /// 学習 1 step の前半（cb2 の encode まで）を流す。`InFlight` なら [`Self::finish`] で完了させる。
    /// - `staged`: 先読みの結果。指紋が入力と一致したときだけ使い、食い違えば捨てて入力から検査し直す。
    /// - `early_commit`: cb2 を待たずに投入する（`submit_device_work`）。
    /// - 失敗: `step` と同じ段階分け。`InFlight` の間はほかの `submit` を `NotRun` で拒否する。
    pub(crate) fn submit(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
        staged: Option<StagedInput>,
        early_commit: bool,
    ) -> Result<Launched, ReplayStepError> {
        if self.poisoned {
            return Err(ReplayStepError::Poisoned(invalid("runner is poisoned")));
        }
        if state.is_poisoned() {
            return Err(ReplayStepError::Poisoned(invalid("state is poisoned")));
        }
        if self.inflight.is_some() {
            return Err(ReplayStepError::NotRun(invalid(
                "a step is already in flight",
            )));
        }
        self.counters.waits_last_step = 0;
        self.counters.parts_last_step = 0;
        self.counters.batches_last_step = 0;
        let mut stage = Stage::Pre;
        match self.run_first(ops, state, input, staged, early_commit, &mut stage) {
            Ok(Launched::InFlight) => Ok(Launched::InFlight),
            Ok(Launched::Done(outcome)) => {
                self.counters.batches_last_step = self.counters.waits_last_step;
                self.count_outcome(outcome);
                Ok(Launched::Done(outcome))
            }
            Err(e) => {
                self.counters.batches_last_step = self.counters.waits_last_step;
                Err(self.fail(state, stage, e))
            }
        }
    }

    /// [`Self::submit`] が `InFlight` を返した step を、待ち 2・検査・確定まで進める。
    /// 失敗は `StateDirty` 相当（計画と状態を poison する）。
    pub(crate) fn finish(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
    ) -> Result<StepOutcome, ReplayStepError> {
        let Some(fl) = self.inflight.take() else {
            return Err(ReplayStepError::NotRun(invalid("no step is in flight")));
        };
        let ran = self.run_second(ops, state, fl);
        self.counters.batches_last_step = self.counters.waits_last_step;
        match ran {
            Ok(outcome) => {
                self.count_outcome(outcome);
                Ok(outcome)
            }
            Err(e) => Err(self.fail(state, Stage::StateDirty, e)),
        }
    }

    fn count_outcome(&mut self, outcome: StepOutcome) {
        match outcome {
            StepOutcome::Applied { .. } => self.counters.steps_applied += 1,
            StepOutcome::Diverged { .. } => self.counters.steps_diverged += 1,
        }
    }

    fn fail(
        &mut self,
        state: &mut ResidentState,
        stage: Stage,
        e: AutodiffError,
    ) -> ReplayStepError {
        match stage {
            Stage::Pre | Stage::FirstPart => ReplayStepError::NotRun(e),
            Stage::Active => {
                self.poisoned = true;
                ReplayStepError::Poisoned(e)
            }
            Stage::StateDirty => {
                self.poisoned = true;
                state.poison();
                ReplayStepError::Poisoned(e)
            }
        }
    }

    /// 実行器の識別子（先読みの置き場がどの実行器向けかを照合する）。
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// 先読みした入力を検査し、使える形の置き場を作る。デバイスと状態には触れず、RNG は進めない。
    /// 検査に失敗したら `None`（エラーは返さず、その step の入口が同じ検査をやり直して `NotRun` にする）。
    /// グローバル RNG の写しから次の dropout マスクも作って置く（グローバルは進めない。`prefetch_mask` の契約）。
    pub(crate) fn stage_input(&self, input: &StepInput<'_>) -> Option<StagedInput> {
        let prepared = self.check_inputs(input).ok()?;
        let mask = StagedMask::stage(&[self.lay.rows, self.lay.hidden], self.lay.p);
        Some(StagedInput {
            runner: self.serial,
            fp: Fingerprint::of(input),
            prepared,
            mask,
        })
    }

    fn wait(&mut self, ops: &dyn BackendOps) -> Result<(), AutodiffError> {
        self.counters.waits_last_step += 1;
        self.counters.waits_total += 1;
        self.wait_uncounted(ops)
    }

    fn wait_uncounted(&mut self, ops: &dyn BackendOps) -> Result<(), AutodiffError> {
        if self.wait_spin {
            ops.synchronize_device_spin()?;
        } else {
            ops.synchronize_device()?;
        }
        if let Some(e) = self.token.take() {
            return Err(e.into());
        }
        if self.token.is_set() {
            return Err(invalid("failure token is poisoned"));
        }
        Ok(())
    }

    /// 入力の検査と、アップロードするホスト値の準備。デバイスには触れない。
    fn check_inputs(&self, input: &StepInput<'_>) -> Result<Prepared, AutodiffError> {
        let lay = &self.lay;
        if input.ids.shape() != [lay.b, lay.t] {
            return Err(invalid(format!(
                "ids must be [{}, {}], got {:?}",
                lay.b,
                lay.t,
                input.ids.shape()
            )));
        }
        let ids = dense_vec_i32(input.ids);
        if let Some(id) = ids
            .iter()
            .find(|&&id| usize::try_from(id).map_or(true, |r| r >= lay.vocab))
        {
            return Err(invalid(format!("id {id} is outside 0..{}", lay.vocab)));
        }
        if input.targets.shape() != [lay.rows] {
            return Err(invalid(format!(
                "targets must be [{}], got {:?}",
                lay.rows,
                input.targets.shape()
            )));
        }
        if let Some(t) = dense_vec_i32(input.targets)
            .iter()
            .find(|&&t| usize::try_from(t).map_or(true, |c| c >= lay.classes))
        {
            return Err(invalid(format!("target {t} is outside 0..{}", lay.classes)));
        }
        let masks = match input.masks {
            MaskInput::Additive(ts) => {
                if ts.len() != lay.masks.len() {
                    return Err(invalid(format!(
                        "expected {} masks, got {}",
                        lay.masks.len(),
                        ts.len()
                    )));
                }
                ts.to_vec()
            }
            MaskInput::Valid(valid) => {
                let mut out = Vec::with_capacity(lay.masks.len());
                for m in &lay.masks {
                    let [n, 1, t_out] = m.shape.as_slice() else {
                        return Err(invalid("a valid mask needs [N, 1, T_out] mask leaves"));
                    };
                    let too_large = || invalid("mask is too large");
                    let data = additive_mask_from_valid(valid, *n, *t_out, &too_large)?;
                    out.push(tensor(data, &m.shape)?);
                }
                out
            }
        };
        for (m, leaf) in masks.iter().zip(&lay.masks) {
            if m.shape() != leaf.shape.as_slice() {
                return Err(invalid(format!(
                    "mask must be {:?}, got {:?}",
                    leaf.shape,
                    m.shape()
                )));
            }
            let t_out = leaf.shape[2];
            let data = dense_vec_ref(m);
            let (zero, pad) = (0.0f32.to_bits(), PAD_FILL.to_bits());
            if data
                .iter()
                .any(|v| v.to_bits() != zero && v.to_bits() != pad)
            {
                return Err(invalid("mask values must be 0.0 or PAD_FILL"));
            }
            if data
                .chunks_exact(t_out)
                .any(|row| row.iter().all(|v| v.to_bits() == pad))
            {
                return Err(invalid("a mask row has no valid position"));
            }
        }
        let (offsets, perm) = build_embedding_csr(&ids, lay.vocab)?;
        let ids_f32 = tensor(ids.iter().map(|&i| i as f32).collect(), &[lay.n])?;
        Ok(Prepared {
            ids: ids_f32,
            masks,
            offsets,
            perm,
        })
    }

    fn run_first(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
        staged: Option<StagedInput>,
        early_commit: bool,
        stage: &mut Stage,
    ) -> Result<Launched, AutodiffError> {
        let (prep, staged_mask) = self.begin_with(ops, state, input, staged)?;
        let pending = state.prepare_adamw(input.lr, input.weight_decay)?;
        let gpu = self.mode == NonFiniteMode::Gpu;

        // dropout マスクは eager と同じ位置（グローバル RNG の消費順を保つ）で得る。
        // 先読み済みなら、この位置の照合で一致したときだけそれを使い、違えば今と同じ手順で引く。
        let drop_mask = self.take_drop_mask(staged_mask)?;
        self.upload_inputs(ops, &prep, &drop_mask)?;
        if gpu {
            self.reset_flags(ops)?;
        }

        *stage = Stage::FirstPart;
        self.encode_cb1(ops, state, stage)?;
        if gpu {
            self.encode_check_wait1(ops)?;
        }
        self.counters.parts_last_step += self.lay.parts_cb1() + usize::from(gpu);
        self.wait(ops)?;

        let host = match self.host_phase(ops, state, input, &prep, gpu)? {
            Ok(h) => h,
            Err(at) => return Ok(Launched::Done(StepOutcome::Diverged { at })),
        };
        self.encode_backward(ops, state, &prep, &host)?;
        self.counters.parts_last_step += self.lay.parts_backward();
        self.encode_update(ops, state, &pending, stage)?;
        if gpu {
            self.encode_check_wait2(ops, state)?;
        }
        self.counters.parts_last_step += self.lay.parts_update(&self.post) + usize::from(gpu);
        if early_commit {
            ops.submit_device_work()?;
        }
        // cb2 が読むホスト配列（CSR など）は `finish` まで手放さない。
        self.inflight = Some(InFlight {
            _prep: prep,
            host,
            pending,
            gpu,
        });
        Ok(Launched::InFlight)
    }

    fn run_second(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        fl: InFlight,
    ) -> Result<StepOutcome, AutodiffError> {
        self.wait(ops)?;

        let diverged = if fl.gpu {
            self.check_after_wait2_gpu(ops, state)?
        } else {
            self.check_after_wait2(ops, state)?
        };
        if let Some(at) = diverged {
            // 予備から戻し、戻しの完了を待つ（このときだけ待ちが 3 回になる）。
            state.restore_reserve(ops, &self.token)?;
            self.counters.parts_last_step += 3;
            self.wait(ops)?;
            return Ok(StepOutcome::Diverged { at });
        }
        state.commit_adamw(fl.pending)?;
        Ok(StepOutcome::Applied { loss: fl.host.loss })
    }

    /// 状態・デバイスの照合と入力の検査（デバイスへは書かない）。
    fn begin(
        &mut self,
        ops: &dyn BackendOps,
        state: &ResidentState,
        input: &StepInput<'_>,
    ) -> Result<Prepared, AutodiffError> {
        self.begin_with(ops, state, input, None).map(|(p, _)| p)
    }

    /// この step の dropout マスク。先読みしたマスクはグローバル RNG の状態が一致したときだけ使い、
    /// 一致しなければ捨てて `dropout_mask` で引く（消費の位置・順・量は先読みなしと同じ）。
    fn take_drop_mask(&mut self, staged: Option<StagedMask>) -> Result<Tensor<f32>, AutodiffError> {
        if let Some(m) = staged {
            match m.claim() {
                Some(t) => {
                    self.counters.mask_hits += 1;
                    return Ok(t);
                }
                None => self.counters.mask_mismatches += 1,
            }
        }
        crate::grad::dropout_mask(&[self.lay.rows, self.lay.hidden], self.lay.p)
    }

    /// `begin` に先読みの置き場を足した版。照合（状態・デバイス）は置き場の有無によらず先に行う。
    /// 置き場は、実行器が一致し指紋が入力と一致したときだけ使う。それ以外は捨て、`check_inputs` をやり直す。
    fn begin_with(
        &mut self,
        ops: &dyn BackendOps,
        state: &ResidentState,
        input: &StepInput<'_>,
        staged: Option<StagedInput>,
    ) -> Result<(Prepared, Option<StagedMask>), AutodiffError> {
        self.bufs.validate(state)?;
        if ops.device() != self.plan.key.device {
            return Err(BackendError::DeviceMismatch.into());
        }
        if let Some(s) = staged {
            if s.runner == self.serial && s.fp.matches(&s.prepared, input) {
                self.counters.staged_hits += 1;
                return Ok((s.prepared, s.mask));
            }
            self.counters.staged_mismatches += 1;
        }
        Ok((self.check_inputs(input)?, None))
    }

    fn upload_inputs(
        &mut self,
        ops: &dyn BackendOps,
        prep: &Prepared,
        drop_mask: &Tensor<f32>,
    ) -> Result<(), AutodiffError> {
        upload(ops, &prep.ids, &mut self.step.ids, 0)?;
        for (m, buf) in prep.masks.iter().zip(self.step.masks.iter_mut()) {
            upload(ops, m, buf, 0)?;
        }
        upload(ops, drop_mask, self.bufs.slot_mut(self.lay.drop_mask)?, 0)?;
        Ok(())
    }

    /// 影: 更新前の params で 1 回流す（AdamW・後処理なし）。dropout マスクは呼び出し元が渡し、RNG は引かない。
    /// - 状態: params・m・v・スカラーには書かない（grads は上書きする）。状態は poison しない
    /// - 失敗: `step` と同じ段階分け（計画は poison しうる）
    pub(crate) fn shadow(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
        drop_mask: &Tensor<f32>,
    ) -> Result<ShadowOutcome, ReplayStepError> {
        if self.poisoned {
            return Err(ReplayStepError::Poisoned(invalid("runner is poisoned")));
        }
        if state.is_poisoned() {
            return Err(ReplayStepError::Poisoned(invalid("state is poisoned")));
        }
        self.counters.shadow_runs += 1;
        let mut stage = Stage::Pre;
        match self.run_shadow(ops, state, input, drop_mask, &mut stage) {
            Ok(o) => Ok(o),
            Err(e) => Err(match stage {
                Stage::Pre | Stage::FirstPart => ReplayStepError::NotRun(e),
                Stage::Active | Stage::StateDirty => {
                    self.poisoned = true;
                    ReplayStepError::Poisoned(e)
                }
            }),
        }
    }

    fn run_shadow(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
        drop_mask: &Tensor<f32>,
        stage: &mut Stage,
    ) -> Result<ShadowOutcome, AutodiffError> {
        let prep = self.begin(ops, state, input)?;
        if drop_mask.shape() != [self.lay.rows, self.lay.hidden] {
            return Err(invalid(format!(
                "dropout mask must be [{}, {}], got {:?}",
                self.lay.rows,
                self.lay.hidden,
                drop_mask.shape()
            )));
        }
        self.upload_inputs(ops, &prep, drop_mask)?;

        *stage = Stage::FirstPart;
        self.encode_cb1(ops, state, stage)?;
        self.wait_uncounted(ops)?;
        let host = match self.host_phase(ops, state, input, &prep, false)? {
            Ok(h) => h,
            Err(_) => return Ok(ShadowOutcome::Diverged),
        };
        self.encode_backward(ops, state, &prep, &host)?;
        self.wait_uncounted(ops)?;
        let mem = ops
            .memory_ops()
            .ok_or_else(|| BackendError::Unsupported("replay run: no MemoryOps".into()))?;
        let grads = mem.download(state.grads())?;
        Ok(ShadowOutcome::Ran {
            loss: host.loss,
            grads: dense_vec_ref(&grads).to_vec(),
        })
    }

    /// 入力の形が計画と一致するか（値・デバイスには触れない）。形ごとの計画の選択に使う。
    pub(crate) fn accepts(&self, input: &StepInput<'_>) -> bool {
        let lay = &self.lay;
        if input.ids.shape() != [lay.b, lay.t] || input.targets.shape() != [lay.rows] {
            return false;
        }
        match input.masks {
            MaskInput::Additive(ts) => {
                ts.len() == lay.masks.len()
                    && ts.iter().zip(&lay.masks).all(|(m, l)| m.shape() == l.shape)
            }
            MaskInput::Valid(valid) => lay.masks.iter().all(|l| match l.shape.as_slice() {
                [n, 1, t_out] => valid.is_none_or(|v| v.shape() == [*n, *t_out]),
                _ => false,
            }),
        }
    }

    fn encode_cb1(
        &mut self,
        ops: &dyn BackendOps,
        state: &ResidentState,
        stage: &mut Stage,
    ) -> Result<(), AutodiffError> {
        let Self {
            bufs,
            step,
            lay,
            token,
            ..
        } = self;
        let token = &*token;
        let (n, d, b, t, c) = (lay.n, lay.c, lay.b, lay.t, lay.c);
        let params = state.params();

        match &lay.front {
            Front::A {
                emb_out,
                t_out_slot,
                slots,
                ..
            } => {
                // Embedding。`_into` は出力の形が `[n, d]` であることを要るため付け替え、
                // 未対応なら確保版へ進む（どちらもデバイス上の部品）。
                let w = view(params, lay.poff[lay.emb_param], &lay.pshape[lay.emb_param])?;
                let ids_shape = [n];
                let ids = view(&step.ids, 0, &ids_shape)?;
                with_taken(bufs, &[*emb_out], |_, outs| {
                    outs[0].reshape_in_place(&[n, d])?;
                    match ops.embedding_forward_device_into_tracked(ids, w, &mut outs[0], token) {
                        Ok(()) => Ok(()),
                        Err(BackendError::Unsupported(_)) => {
                            outs[0] = ops.embedding_forward_device_tracked(ids, w, token)?;
                            Ok(())
                        }
                        Err(e) => Err(e.into()),
                    }
                })?;
                *stage = Stage::Active;

                let src_shape = [b, t, c];
                with_taken(bufs, &[*t_out_slot], |bufs, outs| {
                    let src = view(bufs.slot(*emb_out)?, 0, &src_shape)?;
                    ops.transpose_copy_tracked(src, &mut outs[0], 0, token)?;
                    Ok(())
                })?;

                let x_shape = [b, c, t];
                for (br, sl) in lay.branches.iter().zip(slots) {
                    let w = view(
                        params,
                        lay.poff[br.weight_param],
                        &lay.pshape[br.weight_param],
                    )?;
                    let bias = br
                        .bias_param
                        .map(|i| view(params, lay.poff[i], &lay.pshape[i]))
                        .transpose()?;
                    let mshape = &lay.masks[br.mask_ix].shape;
                    let mask = view(&step.masks[br.mask_ix], 0, mshape)?;
                    with_taken(bufs, &[sl.pooled, sl.arg], |bufs, outs| {
                        let x = view(bufs.slot(*t_out_slot)?, 0, &x_shape)?;
                        let args = ConvPoolForwardDeviceArgs {
                            x,
                            w,
                            b: bias,
                            mask,
                            padding: br.padding,
                        };
                        let [pooled, arg] = outs else {
                            return Err(invalid("conv outputs"));
                        };
                        ops.conv1d_relu_add_max_forward_tracked(args, pooled, arg, token)?;
                        Ok(())
                    })?;
                }

                let drop_shape = [lay.rows, lay.hidden];
                for (br, sl) in lay.branches.iter().zip(slots) {
                    let pshape = [lay.rows, br.o];
                    with_taken(bufs, &[lay.drop_out], |bufs, outs| {
                        let src = view(bufs.slot(sl.pooled)?, 0, &pshape)?;
                        let mask = view(bufs.slot(lay.drop_mask)?, 0, &drop_shape)?;
                        ops.concat_dropout_tracked(src, mask, br.block, &mut outs[0], 0, token)?;
                        Ok(())
                    })?;
                }
            }
            Front::B {
                pooled3,
                info,
                bits,
                ..
            } => {
                let ids_shape = [b, t];
                let ids = view(&step.ids, 0, &ids_shape)?;
                let table = view(params, lay.poff[lay.emb_param], &lay.pshape[lay.emb_param])?;
                let views = lay
                    .branches
                    .iter()
                    .map(|br| {
                        let mshape = &lay.masks[br.mask_ix].shape;
                        Ok(ConvPoolBranchDeviceArgs {
                            w: view(
                                params,
                                lay.poff[br.weight_param],
                                &lay.pshape[br.weight_param],
                            )?,
                            b: br
                                .bias_param
                                .map(|i| view(params, lay.poff[i], &lay.pshape[i]))
                                .transpose()?,
                            mask: view(&step.masks[br.mask_ix], 0, mshape)?,
                            padding: br.padding,
                        })
                    })
                    .collect::<Result<Vec<_>, AutodiffError>>()?;
                with_taken(bufs, &[*pooled3, *info, *bits], |_, outs| {
                    let [p3, inf, bt] = outs else {
                        return Err(invalid("multi forward outputs"));
                    };
                    let args = EmbedConvPoolMultiForwardArgs {
                        ids,
                        table,
                        branches: &views,
                    };
                    ops.embed_conv_pool_multi_forward_tracked(args, p3, inf, bt, token)?;
                    Ok(())
                })?;
                *stage = Stage::Active;
                let drop_shape = [lay.rows, lay.hidden];
                let block = ColumnBlock {
                    col_offset: 0,
                    total_cols: lay.hidden,
                };
                with_taken(bufs, &[lay.drop_out], |bufs, outs| {
                    let src = view(bufs.slot(*pooled3)?, 0, &drop_shape)?;
                    let mask = view(bufs.slot(lay.drop_mask)?, 0, &drop_shape)?;
                    ops.concat_dropout_tracked(src, mask, block, &mut outs[0], 0, token)?;
                    Ok(())
                })?;
            }
        }

        let (kshape, nshape) = ([lay.hidden, lay.classes], [lay.rows, lay.hidden]);
        let fcw = view(params, lay.poff[lay.fcw_param], &kshape)?;
        let dims = GemmNnDims {
            m: lay.rows,
            n: lay.classes,
            k: lay.hidden,
        };
        with_taken(bufs, &[lay.mm_out], |bufs, outs| {
            let a = view(bufs.slot(lay.drop_out)?, 0, &nshape)?;
            ops.gemm_nn_auto_tracked(a, fcw, dims, &mut outs[0], 0, token)?;
            Ok(())
        })?;

        // lin_b の現在値を小さなバッファへ写し、待ち 1 の後の読み出しに含める（待ちを増やさない）。
        let bshape = [1, lay.classes, 1];
        let bsrc = view(params, lay.poff[lay.bias_param], &bshape)?;
        ops.transpose_copy_tracked(bsrc, &mut step.bias_stage, 0, token)?;
        Ok(())
    }

    /// 待ち 1 の後: 読み出し・非有限の検査・ホストの CE・当たり表。非有限は `Err(at)`（状態は書いていない）。
    /// `gpu` のとき pooled は読まず、検査フラグの語 0 を同じ `download_many` で読む。
    fn host_phase(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        input: &StepInput<'_>,
        _prep: &Prepared,
        gpu: bool,
    ) -> Result<Result<HostValues, DivergePoint>, AutodiffError> {
        let Self {
            bufs,
            step,
            lay,
            flags,
            ..
        } = self;
        let mem = ops
            .memory_ops()
            .ok_or_else(|| BackendError::Unsupported("replay run: no MemoryOps".into()))?;
        let k = lay.branches.len();
        let mut reads: Vec<&DeviceBuffer<f32>> = Vec::with_capacity(2 * k + 3);
        match &lay.front {
            Front::A { slots, .. } => {
                if !gpu {
                    for sl in slots {
                        reads.push(bufs.slot(sl.pooled)?);
                    }
                }
                for sl in slots {
                    reads.push(bufs.slot(sl.arg)?);
                }
            }
            Front::B { pooled3, .. } => {
                if !gpu {
                    reads.push(bufs.slot(*pooled3)?);
                }
            }
        }
        let front_len = reads.len();
        reads.push(bufs.slot(lay.mm_out)?);
        reads.push(&step.bias_stage);
        if gpu {
            reads.push(
                flags
                    .as_ref()
                    .ok_or_else(|| invalid("non-finite flags are missing"))?,
            );
        }
        let got = mem.download_many(&reads)?;
        if got.len() != reads.len() {
            return Err(invalid("download_many returned a wrong count"));
        }
        let pooled_n = match lay.front {
            Front::A { .. } => k,
            Front::B { .. } => 1,
        };
        if gpu {
            let expect_ran = any_slot_nonempty(bufs, pooled_slots(lay))?;
            let bits = read_flag_word(&got[front_len + 2], (WORD_WAIT1, BIT_POOLED), expect_ran)?;
            if bits & BIT_POOLED != 0 {
                return Ok(Err(DivergePoint::AfterWait1Pooled));
            }
        } else {
            for t in &got[..pooled_n] {
                if !all_finite(&dense_vec_ref(t)) {
                    return Ok(Err(DivergePoint::AfterWait1Pooled));
                }
            }
        }
        // 当たり表は A だけがホストで作る（B は GPU の `bits` が持つ）。
        let mut hits = Vec::new();
        if matches!(lay.front, Front::A { .. }) {
            let arg_start = if gpu { 0 } else { k };
            for (br, t) in lay.branches.iter().zip(&got[arg_start..arg_start + k]) {
                let arg: Vec<i32> = dense_vec_ref(t)
                    .iter()
                    .map(|v| v.to_bits() as i32)
                    .collect();
                hits.push(dx_hits_from_arg(&arg, lay.rows, br.o, br.t_out)?);
            }
        }
        let mm = tensor(
            dense_vec_ref(&got[front_len]).to_vec(),
            &[lay.rows, lay.classes],
        )?;
        let bias = tensor(dense_vec_ref(&got[front_len + 1]).to_vec(), &[lay.classes])?;

        // CE は autodiff の既存関数をそのまま呼ぶ（式を写さない）。
        let logits = crate::eval::add(&mm, &bias);
        let loss = crate::eval::cross_entropy_loss(&logits, input.targets, 1, Reduction::Mean);
        let loss_v = dense_vec_ref(&loss).first().copied().unwrap_or(f32::NAN);
        let seed = Tensor::full(loss.shape(), 1.0f32)?;
        let dlogits =
            crate::grad::cross_entropy_loss_vjp(&logits, input.targets, 1, Reduction::Mean, &seed);
        if !loss_v.is_finite() || !all_finite(&dense_vec_ref(&dlogits)) {
            return Ok(Err(DivergePoint::HostCe));
        }
        let bias_grad = tensor(crate::eval::reduce_bias_grad_rows(&dlogits), &[lay.classes])?;

        // cb2 の前に書く（待ち 1 の後で実行中の仕事はない）。
        upload(ops, &dlogits, bufs.slot_mut(lay.logits_grad)?, 0)?;
        upload(ops, &bias_grad, state.grads_mut(), lay.poff[lay.bias_param])?;
        Ok(Ok(HostValues { loss: loss_v, hits }))
    }

    /// 逆伝播（logits の勾配から embedding の CSR まで）。更新・後処理は含まない。
    fn encode_backward(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        prep: &Prepared,
        host: &HostValues,
    ) -> Result<(), AutodiffError> {
        let Self {
            bufs, lay, token, ..
        } = self;
        let token = &*token;
        let (rows, hidden, classes) = (lay.rows, lay.hidden, lay.classes);
        let (b, t, c) = (lay.b, lay.t, lay.c);
        let drop_shape = [rows, hidden];
        let g_shape = [rows, classes];
        let w_shape = [hidden, classes];

        // linear の dX（drop_grad）と dW（grads の fc_w 区間）。
        {
            let (params, _) = state.split_params_grads()?;
            let fcw = view(params, lay.poff[lay.fcw_param], &w_shape)?;
            with_taken(bufs, &[lay.drop_grad], |bufs, outs| {
                let g = view(bufs.slot(lay.logits_grad)?, 0, &g_shape)?;
                ops.gemm_fp32_strict_into_device_tracked(
                    g,
                    DeviceMatrixLayout::RowMajor,
                    fcw,
                    DeviceMatrixLayout::Transposed,
                    &mut outs[0],
                    0,
                    None,
                    token,
                )?;
                Ok(())
            })?;
        }
        {
            let a = view(bufs.slot(lay.drop_out)?, 0, &drop_shape)?;
            let g = view(bufs.slot(lay.logits_grad)?, 0, &g_shape)?;
            ops.gemm_fp32_strict_into_device_tracked(
                a,
                DeviceMatrixLayout::Transposed,
                g,
                DeviceMatrixLayout::RowMajor,
                state.grads_mut(),
                lay.poff[lay.fcw_param],
                None,
                token,
            )?;
        }

        for br in &lay.branches {
            with_taken(bufs, &[br.grad], |bufs, outs| {
                let g = view(bufs.slot(lay.drop_grad)?, 0, &drop_shape)?;
                let mask = view(bufs.slot(lay.drop_mask)?, 0, &drop_shape)?;
                ops.split_dropout_backward_tracked(
                    g,
                    mask,
                    br.block,
                    br.o,
                    &mut outs[0],
                    0,
                    token,
                )?;
                Ok(())
            })?;
        }

        match &lay.front {
            Front::A {
                t_out_slot,
                t_grad,
                slots,
                order,
                ..
            } => {
                let x_shape = [b, c, t];
                for &i in order {
                    let br = &lay.branches[i];
                    let og = [rows, br.o];
                    let hit = host
                        .hits
                        .get(i)
                        .ok_or_else(|| invalid("missing hits for a branch"))?;
                    let (params, grads) = state.split_params_grads()?;
                    let w = view(
                        params,
                        lay.poff[br.weight_param],
                        &lay.pshape[br.weight_param],
                    )?;
                    with_taken(bufs, &[slots[i].dx], |bufs, outs| {
                        let args = ConvPoolBackwardDeviceArgs {
                            x: view(bufs.slot(*t_out_slot)?, 0, &x_shape)?,
                            w,
                            arg: view(bufs.slot(slots[i].arg)?, 0, &og)?,
                            g: view(bufs.slot(br.grad)?, 0, &og)?,
                            padding: br.padding,
                            need: br.need,
                            dw_offset: br.need.dw.then(|| lay.poff[br.weight_param]),
                            db_offset: br.bias_param.filter(|_| br.need.db).map(|i| lay.poff[i]),
                            dx_hits: Some(hit.view()),
                        };
                        ops.conv1d_relu_add_max_backward_tracked(
                            args,
                            grads,
                            Some((&mut outs[0], 0)),
                            token,
                        )?;
                        Ok(())
                    })?;
                }

                // dX の合流 `(s0 + s1) + s2`。
                let merge_shape = [mul(b, c)?, t];
                let Some((&first_i, rest)) = order.split_first() else {
                    return Err(bad_plan("conv backward order"));
                };
                let first = slots[first_i].dx;
                let acc = if let Some((&second_i, tail)) = rest.split_first() {
                    let mut acc = {
                        let a = view(bufs.slot(first)?, 0, &merge_shape)?;
                        let s1 = view(bufs.slot(slots[second_i].dx)?, 0, &merge_shape)?;
                        ops.residual_merge_add_device_tracked(
                            a,
                            DeviceMatrixLayout::RowMajor,
                            s1,
                            DeviceMatrixLayout::RowMajor,
                            token,
                        )?
                    };
                    for &i in tail {
                        let s = view(bufs.slot(slots[i].dx)?, 0, &merge_shape)?;
                        let a = view(&acc, 0, &merge_shape)?;
                        acc = ops.residual_merge_add_device_tracked(
                            a,
                            DeviceMatrixLayout::RowMajor,
                            s,
                            DeviceMatrixLayout::RowMajor,
                            token,
                        )?;
                    }
                    Some(acc)
                } else {
                    None
                };
                match acc {
                    Some(acc) => {
                        let _old = bufs.take(*t_grad)?;
                        bufs.put(*t_grad, acc)?;
                    }
                    None => {
                        let flat = [1, mul(mul(b, c)?, t)?, 1];
                        with_taken(bufs, &[*t_grad], |bufs, outs| {
                            let src = view(bufs.slot(first)?, 0, &flat)?;
                            ops.transpose_copy_tracked(src, &mut outs[0], 0, token)?;
                            Ok(())
                        })?;
                    }
                }
                with_taken(bufs, &[lay.emb_grad], |bufs, outs| {
                    let src = view(bufs.slot(*t_grad)?, 0, &x_shape)?;
                    ops.transpose_copy_tracked(src, &mut outs[0], 0, token)?;
                    Ok(())
                })?;
            }
            Front::B {
                info,
                bits,
                merge_order,
                ..
            } => {
                let ids_shape = [b, t];
                let (params, grads) = state.split_params_grads()?;
                let table = view(params, lay.poff[lay.emb_param], &lay.pshape[lay.emb_param])?;
                let ids = view(&self.step.ids, 0, &ids_shape)?;
                let og: Vec<[usize; 2]> = lay.branches.iter().map(|br| [rows, br.o]).collect();
                let info_shape = [mul(3, mul(rows, hidden)?)?];
                let bits_shape = [bufs.slot(*bits)?.numel()];
                with_taken(bufs, &[lay.emb_grad], |bufs, outs| {
                    let bwd = lay
                        .branches
                        .iter()
                        .zip(&og)
                        .map(|(br, og)| {
                            Ok(ConvPoolBranchBackwardArgs {
                                w: view(
                                    params,
                                    lay.poff[br.weight_param],
                                    &lay.pshape[br.weight_param],
                                )?,
                                g: view(bufs.slot(br.grad)?, 0, og)?,
                                padding: br.padding,
                                need: br.need,
                                dw_offset: br.need.dw.then(|| lay.poff[br.weight_param]),
                                db_offset: br
                                    .bias_param
                                    .filter(|_| br.need.db)
                                    .map(|i| lay.poff[i]),
                            })
                        })
                        .collect::<Result<Vec<_>, AutodiffError>>()?;
                    let args = ConvPoolMultiBackwardArgs {
                        ids,
                        table,
                        info: view(bufs.slot(*info)?, 0, &info_shape)?,
                        bits: view(bufs.slot(*bits)?, 0, &bits_shape)?,
                        branches: &bwd,
                        merge_order,
                    };
                    ops.conv_pool_multi_backward_tracked(args, grads, (&mut outs[0], 0), token)?;
                    Ok(())
                })?;
            }
        }
        {
            let g_shape = [lay.n, lay.c];
            let g = view(bufs.slot(lay.emb_grad)?, 0, &g_shape)?;
            ops.embedding_backward_csr_tracked(
                EmbeddingCsr {
                    offsets: &prep.offsets,
                    perm: &prep.perm,
                },
                g,
                EmbeddingGradTarget {
                    offset: lay.poff[lay.emb_param],
                    num_embeddings: lay.vocab,
                    padding_idx: lay.padding_idx,
                },
                state.grads_mut(),
                token,
            )?;
        }

        Ok(())
    }

    /// 予備の取得から AdamW・後処理まで。ここから状態を書き換える。
    fn encode_update(
        &mut self,
        ops: &dyn BackendOps,
        state: &mut ResidentState,
        pending: &super::state::PendingAdamW,
        stage: &mut Stage,
    ) -> Result<(), AutodiffError> {
        let Self {
            lay, token, post, ..
        } = self;
        let token = &*token;
        state.snapshot_reserve(ops, token)?;
        *stage = Stage::StateDirty;
        state.encode_adamw(ops, pending, token)?;
        for z in &post.zero_rows {
            let row_len = lay.pshape[z.param][1];
            state.encode_fill_rows(
                ops,
                RowFill {
                    offset: lay.poff[z.param],
                    row_len,
                    row_start: z.rows.start,
                    row_count: z.rows.end - z.rows.start,
                    value: 0.0,
                },
                token,
            )?;
        }
        Ok(())
    }

    /// 検査フラグの 2 語を 0 にする（上書きは GPU が止まっている cb の前だけ。`Gpu` 専用）。
    fn reset_flags(&mut self, ops: &dyn BackendOps) -> Result<(), AutodiffError> {
        let flags = self
            .flags
            .as_mut()
            .ok_or_else(|| invalid("non-finite flags are missing"))?;
        upload(
            ops,
            &tensor(vec![0.0; FLAG_WORDS], &[FLAG_WORDS])?,
            flags,
            0,
        )
    }

    /// cb1 の最後に、pooled の非有限検査を積む（語 0。`Gpu` 専用）。
    fn encode_check_wait1(&mut self, ops: &dyn BackendOps) -> Result<(), AutodiffError> {
        let Self {
            bufs,
            lay,
            flags,
            token,
            ..
        } = self;
        let flags = flags
            .as_mut()
            .ok_or_else(|| invalid("non-finite flags are missing"))?;
        let slots = pooled_slots(lay);
        let shapes = slots
            .iter()
            .map(|&s| Ok([bufs.slot(s)?.numel()]))
            .collect::<Result<Vec<_>, AutodiffError>>()?;
        let mut ranges = Vec::with_capacity(slots.len());
        for (&s, shape) in slots.iter().zip(&shapes) {
            ranges.push(NonFiniteRange {
                src: view(bufs.slot(s)?, 0, shape)?,
                bits: BIT_POOLED,
            });
        }
        ops.nonfinite_flags_or_tracked(&ranges, flags, WORD_WAIT1, token)?;
        Ok(())
    }

    /// cb2 の最後（`fill_rows` の後）に、上流勾配・params・m・v の非有限検査を積む（語 1。`Gpu` 専用）。
    fn encode_check_wait2(
        &mut self,
        ops: &dyn BackendOps,
        state: &ResidentState,
    ) -> Result<(), AutodiffError> {
        let Self {
            bufs,
            lay,
            flags,
            token,
            ..
        } = self;
        let flags = flags
            .as_mut()
            .ok_or_else(|| invalid("non-finite flags are missing"))?;
        let (m, v) = state.moments();
        let mut targets: Vec<(&DeviceBuffer<f32>, u32)> =
            Vec::with_capacity(lay.branches.len() + 3);
        for br in &lay.branches {
            targets.push((bufs.slot(br.grad)?, BIT_UPSTREAM));
        }
        targets.push((state.params(), BIT_PARAMS));
        targets.push((m, BIT_MOMENTS));
        targets.push((v, BIT_MOMENTS));
        let shapes: Vec<[usize; 1]> = targets.iter().map(|(b, _)| [b.numel()]).collect();
        let mut ranges = Vec::with_capacity(targets.len());
        for ((b, bits), shape) in targets.iter().zip(&shapes) {
            ranges.push(NonFiniteRange {
                src: view(b, 0, shape)?,
                bits: *bits,
            });
        }
        ops.nonfinite_flags_or_tracked(&ranges, flags, WORD_WAIT2, token)?;
        Ok(())
    }

    /// 待ち 2 の後: 検査フラグの語 1 を読む。`check_after_wait2` と同じ `DivergePoint`・同じ順で返す。
    fn check_after_wait2_gpu(
        &self,
        ops: &dyn BackendOps,
        state: &ResidentState,
    ) -> Result<Option<DivergePoint>, AutodiffError> {
        let mem = ops
            .memory_ops()
            .ok_or_else(|| BackendError::Unsupported("replay run: no MemoryOps".into()))?;
        let flags = self
            .flags
            .as_ref()
            .ok_or_else(|| invalid("non-finite flags are missing"))?;
        let got = mem.download_many(&[flags])?;
        let [word] = got.as_slice() else {
            return Err(invalid("download_many returned a wrong count"));
        };
        let expect_ran = state.params().numel() > 0
            || any_slot_nonempty(&self.bufs, self.lay.branches.iter().map(|br| br.grad))?;
        let bits = read_flag_word(
            word,
            (WORD_WAIT2, BIT_UPSTREAM | BIT_PARAMS | BIT_MOMENTS),
            expect_ran,
        )?;
        Ok(if bits & BIT_UPSTREAM != 0 {
            Some(DivergePoint::AfterWait2Upstream)
        } else if bits & BIT_PARAMS != 0 {
            Some(DivergePoint::AfterWait2Params)
        } else if bits & BIT_MOMENTS != 0 {
            Some(DivergePoint::AfterWait2Moments)
        } else {
            None
        })
    }

    /// 待ち 2 の後: 枝ごとの上流勾配と、更新後の params・m・v の非有限を調べる。
    fn check_after_wait2(
        &self,
        ops: &dyn BackendOps,
        state: &ResidentState,
    ) -> Result<Option<DivergePoint>, AutodiffError> {
        let mem = ops
            .memory_ops()
            .ok_or_else(|| BackendError::Unsupported("replay run: no MemoryOps".into()))?;
        let k = self.lay.branches.len();
        let mut reads: Vec<&DeviceBuffer<f32>> = Vec::with_capacity(k + 3);
        for br in &self.lay.branches {
            reads.push(self.bufs.slot(br.grad)?);
        }
        reads.push(state.params());
        let (m, v) = state.moments();
        reads.push(m);
        reads.push(v);
        let got = mem.download_many(&reads)?;
        if got.len() != reads.len() {
            return Err(invalid("download_many returned a wrong count"));
        }
        if got[..k].iter().any(|t| !all_finite(&dense_vec_ref(t))) {
            return Ok(Some(DivergePoint::AfterWait2Upstream));
        }
        if !all_finite(&dense_vec_ref(&got[k])) {
            return Ok(Some(DivergePoint::AfterWait2Params));
        }
        // v の overflow は params を有限に保ったまま以後の更新を止めるため、m・v も確定前に検査する。
        if got[k + 1..].iter().any(|t| !all_finite(&dense_vec_ref(t))) {
            return Ok(Some(DivergePoint::AfterWait2Moments));
        }
        Ok(None)
    }
}

struct HostValues {
    loss: f32,
    hits: Vec<DxHitsBuf>,
}

#[cfg(test)]
mod csr_tests {
    use super::build_embedding_csr;

    #[test]
    fn csr_is_ascending_and_covers_every_index() {
        let ids = [2, 0, 2, 1, 0, 2];
        let (off, perm) = build_embedding_csr(&ids, 4).unwrap();
        assert_eq!(off, vec![0, 2, 3, 6, 6]);
        assert_eq!(perm, vec![1, 4, 3, 0, 2, 5]);
    }

    #[test]
    fn csr_rejects_out_of_range_ids() {
        assert!(build_embedding_csr(&[0, 4], 4).is_err());
        assert!(build_embedding_csr(&[-1], 4).is_err());
    }

    #[test]
    fn csr_of_no_ids_is_all_zero() {
        let (off, perm) = build_embedding_csr(&[], 3).unwrap();
        assert_eq!(off, vec![0, 0, 0, 0]);
        assert!(perm.is_empty());
    }
}
