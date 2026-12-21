//! 形ごとの計画（`ReplaySet`）と影の突き合わせ（設計 §4.5・§11.1）。
//!
//! - 常駐状態は全計画で共有する。計画は形ごとに最大 `max_plans`、超えた形は eager で流す。
//! - 計画を採るのは、記録 step の入力と更新前の params で影を流した loss・全勾配が eager と
//!   `to_bits` で完全一致したときだけ。不一致・非有限・エラーはすべて拒否する（fail-closed）。
//! - 影はグローバル RNG を引かない。`step` の照合（状態・形）は何かを書く前に行う。
//! - 呼び出し元は eager の 1 step（backward・`AdamW::step`・行の 0 埋め）を済ませてから `try_record` を呼ぶ。
//!   `try_record` は、結果にかかわらず eager の更新後の値を常駐状態へ import する。

use std::collections::HashSet;

use fandhe_ai_tensor_core::{Device, DispatchFailureCell, Tensor};

use super::key::StructKey;
use super::lower::{ReplayPlan, build_plan};
use super::run::{
    Launched, NonFiniteMode, PostUpdate, ReplayRunner, ReplayStepError, ShadowOutcome, StagedInput,
    StepInput, StepOutcome,
};
use super::state::{ParamLayout, PlanBuffers, ResidentState};
use super::{Lowering, OptimizerKey, RecordSpec, UnsupportedReason};
use crate::error::AutodiffError;
use crate::eval::dense_vec_ref;
use crate::nn::optim::AdamW;
use crate::tape::{NodeId, Op, Tape};

/// `ReplaySet::new` の計画数の既定上限。
pub(crate) const DEFAULT_MAX_PLANS: usize = 4;

fn invalid(msg: impl Into<String>) -> AutodiffError {
    AutodiffError::InvalidArgument(format!("replay set: {}", msg.into()))
}

/// `try_record` の入力。eager の loss と勾配は呼び出し元が明示して渡す（`params` の順）。
pub(crate) struct RecordInput<'a> {
    pub(crate) tape: &'a Tape,
    pub(crate) params: &'a [NodeId],
    pub(crate) loss: NodeId,
    pub(crate) dropout_p: Option<f32>,
    pub(crate) eager_loss: f32,
    pub(crate) eager_grads: &'a [Tensor<f32>],
    /// eager が更新した後の params。
    pub(crate) post_params: &'a [Tensor<f32>],
    /// eager が 1 step 進めた後の optimizer。
    pub(crate) opt: &'a AdamW,
    pub(crate) input: StepInput<'a>,
    pub(crate) post: PostUpdate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SetStep {
    Applied {
        loss: f32,
    },
    /// 非有限で step 前へ戻した。常駐状態は正のまま。
    Diverged,
    /// 何も書かずに戻した。理由は `SetCounters::fallbacks` の鍵と同じ。
    Unsupported(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordOutcome {
    /// 影が一致して計画を足した。
    Accepted,
    /// 既知の構造キー。計画は足さず、更新後の値を import した。
    Imported,
    Rejected(&'static str),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SetCounters {
    pub(crate) waits_last_step: usize,
    pub(crate) waits_total: usize,
    pub(crate) parts_last_step: usize,
    pub(crate) batches_last_step: usize,
    pub(crate) steps_replayed: usize,
    pub(crate) steps_diverged: usize,
    pub(crate) shadows_matched: usize,
    pub(crate) shadows_mismatched: usize,
    pub(crate) plans: usize,
    /// 非有限検査を GPU 側で行う計画の数。
    pub(crate) nonfinite_gpu_plans: usize,
    /// 待ちを spin で行う計画の数。
    pub(crate) spin_wait_plans: usize,
    /// 計画を使わなかった（または採らなかった）理由ごとの回数。
    pub(crate) fallbacks: Vec<(&'static str, usize)>,
}

/// 先読みの結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefetchOutcome {
    /// 置き場に載せた。次の step の入口で指紋が一致すれば使う。
    Staged,
    /// 載せなかった（理由は `PrefetchCounters::discarded` の鍵と同じ）。次の step は入力から検査する。
    Discarded(&'static str),
}

/// `submit` の結果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SetSubmit {
    /// cb2 を積み終えた。`finish` を呼ぶまでほかの操作は拒否する。
    InFlight,
    /// 積まずに終わった（`Diverged`・`Unsupported`）。`finish` は不要。
    Done(SetStep),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PrefetchCounters {
    /// 置き場に載せた回数。
    pub(crate) staged: usize,
    /// 置き場を使った回数。
    pub(crate) hits: usize,
    /// 使わずに捨てた（載せなかった）理由ごとの回数。
    pub(crate) discarded: Vec<(&'static str, usize)>,
    /// dropout マスクを置き場へ載せた回数・使った回数・使わずに捨てた理由ごとの回数
    /// （理由の鍵は `discarded` と同じに、グローバル RNG の状態が合わなかった `rng_mismatch` を足す）。
    pub(crate) mask_staged: usize,
    pub(crate) mask_used: usize,
    pub(crate) mask_discarded: Vec<(&'static str, usize)>,
}

struct StagedSlot {
    input: StagedInput,
    epoch: u64,
}

/// `submit` 済みで `finish` を待つ step。
struct InFlightStep {
    runner: u64,
    waits_before: usize,
}

/// 記録で使う下ろし方の選び方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoweringChoice {
    /// 記録時の `ops` で決める。Metal は B（B が扱えない形は A）、ほかは A。
    Auto,
    /// 明示した下ろし方だけを使う。
    Fixed(Lowering),
}

impl LoweringChoice {
    /// 記録で最初に試す下ろし方。Metal 以外のバックエンドは A。
    pub(super) fn first(self, device: Device) -> Lowering {
        match self {
            Self::Fixed(l) => l,
            #[cfg(target_os = "macos")]
            Self::Auto if device == Device::Metal => Lowering::B,
            Self::Auto => {
                let _ = device;
                Lowering::A
            }
        }
    }
}

/// 計画を作る。自動で選んだ B が扱えない形は、eager へ戻さず A で作り直す（`fallbacks` には数えない）。
pub(super) fn build_plan_with_fallback(
    tape: &Tape,
    spec: &mut RecordSpec<'_>,
    choice: LoweringChoice,
) -> Result<ReplayPlan, UnsupportedReason> {
    let built = build_plan(tape, spec);
    if choice == LoweringChoice::Auto
        && spec.lowering == Lowering::B
        && matches!(built, Err(UnsupportedReason::LoweringUnsupported))
    {
        spec.lowering = Lowering::A;
        return build_plan(tape, spec);
    }
    built
}

pub(crate) struct ReplaySet {
    state: Option<ResidentState>,
    plans: Vec<ReplayRunner>,
    max_plans: usize,
    lowering: LoweringChoice,
    /// 自動のときの最初の下ろし方を device によらず固定する（Linux で Metal の経路を通すため）。
    #[cfg(test)]
    pub(super) auto_first_for_test: Option<Lowering>,
    /// 常駐状態が eager の最新値と一致しているか。`false` の間は `step` が何も書かず戻る。
    state_current: bool,
    /// 影で不一致になった構造キー（同じ形の再記録を繰り返さない）。
    rejected: HashSet<StructKey>,
    counters: SetCounters,
    /// 前倒し（先読み・submit/finish）を使えるか。構築時に診断スイッチから決める。
    prefetch: bool,
    /// 待ちを spin で行うか。構築時に確定し、これから作る計画へ渡す。
    wait_spin: bool,
    staged: Option<StagedSlot>,
    /// 状態・計画が変わりうる操作のたびに進める。置き場はこれが一致するときだけ使う。
    epoch: u64,
    in_flight: Option<InFlightStep>,
    prefetch_counters: PrefetchCounters,
}

/// 影を流す前の入力検査。違反は何も変えずに `InvalidArgument` で返す。
fn validate_record(a: &RecordInput<'_>) -> Result<(), AutodiffError> {
    let n = a.params.len();
    if a.eager_grads.len() != n || a.post_params.len() != n {
        return Err(invalid("eager_grads and post_params must match params"));
    }
    for z in &a.post.zero_rows {
        let Some(p) = a.post_params.get(z.param) else {
            return Err(invalid("post-update param is out of range"));
        };
        let [rows, _] = p.shape() else {
            return Err(invalid("post-update param must be rank 2"));
        };
        if z.rows.start > z.rows.end || z.rows.end > *rows {
            return Err(invalid("post-update rows are out of range"));
        }
    }
    Ok(())
}

fn probe_generation(ops: &dyn fandhe_ai_tensor_core::BackendOps) -> Option<u64> {
    let mem = ops.memory_ops()?;
    mem.alloc_zeroed(&[1]).ok().map(|b| b.generation())
}

/// 更新前の params（`Tape` の葉の値）。実体化されていない葉があれば `None`。
fn pre_params(tape: &Tape, ids: &[NodeId]) -> Option<Vec<Tensor<f32>>> {
    let nodes = tape.nodes.borrow();
    ids.iter()
        .map(|id| nodes.get(id.0)?.value.get().cloned())
        .collect()
}

/// 記録した dropout マスク（ちょうど 1 個）。
fn recorded_dropout_mask(tape: &Tape) -> Option<Tensor<f32>> {
    let nodes = tape.nodes.borrow();
    let mut masks = nodes.iter().filter_map(|n| match &n.op {
        Op::Dropout { mask, .. } => Some(mask.clone()),
        _ => None,
    });
    let first = masks.next()?;
    masks.next().is_none().then_some(first)
}

/// 影の loss・全勾配が eager と `to_bits` で一致するか。長さ・形の不一致も不一致。
fn shadow_matches(state: &ResidentState, loss: f32, grads: &[f32], a: &RecordInput<'_>) -> bool {
    if !loss.is_finite()
        || loss.to_bits() != a.eager_loss.to_bits()
        || a.eager_grads.len() != a.params.len()
    {
        return false;
    }
    let mut covered = 0usize;
    for (i, g) in a.eager_grads.iter().enumerate() {
        let (Some(off), Some(shape)) = (state.param_offset(i), state.param_shape(i)) else {
            return false;
        };
        let eager = dense_vec_ref(g);
        let Some(mine) = off
            .checked_add(eager.len())
            .and_then(|end| grads.get(off..end))
        else {
            return false;
        };
        if g.shape() != shape
            || mine
                .iter()
                .zip(eager.iter())
                .any(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
        {
            return false;
        }
        covered += eager.len();
    }
    covered == grads.len()
}

impl ReplaySet {
    pub(crate) fn new(max_plans: usize) -> Result<Self, AutodiffError> {
        if max_plans == 0 {
            return Err(invalid("max_plans must be at least 1"));
        }
        Ok(Self::build(max_plans, LoweringChoice::Auto))
    }

    /// 下ろし方を明示して作る（[`Self::new`] は記録時に自動で決める）。
    pub(crate) fn with_lowering(
        max_plans: usize,
        lowering: Lowering,
    ) -> Result<Self, AutodiffError> {
        if max_plans == 0 {
            return Err(invalid("max_plans must be at least 1"));
        }
        Ok(Self::build(max_plans, LoweringChoice::Fixed(lowering)))
    }

    /// 既定の計画数上限（`DEFAULT_MAX_PLANS`）で作る。失敗しない。
    pub(crate) fn with_default_plans() -> Self {
        Self::build(DEFAULT_MAX_PLANS, LoweringChoice::Auto)
    }

    fn build(max_plans: usize, lowering: LoweringChoice) -> Self {
        Self {
            state: None,
            plans: Vec::new(),
            max_plans,
            lowering,
            #[cfg(test)]
            auto_first_for_test: None,
            state_current: false,
            rejected: HashSet::new(),
            counters: SetCounters::default(),
            prefetch: super::prefetch_switch::on(),
            wait_spin: super::wait_switch::spin(),
            staged: None,
            epoch: 0,
            in_flight: None,
            prefetch_counters: PrefetchCounters::default(),
        }
    }

    /// 前倒しの有無をスイッチによらず指定する（テスト用）。
    #[cfg(test)]
    pub(super) fn with_prefetch_for_test(mut self, on: bool) -> Self {
        self.prefetch = on;
        self
    }

    /// 待ち方をスイッチによらず指定する（テスト用）。
    #[cfg(test)]
    pub(super) fn with_wait_spin_for_test(mut self, spin: bool) -> Self {
        self.wait_spin = spin;
        self
    }

    /// 構築済みの状態と実行器を置く（`try_record` の影の突き合わせを通さない。テスト用）。
    #[cfg(test)]
    pub(super) fn install_for_test(&mut self, state: ResidentState, runner: ReplayRunner) {
        self.state = Some(state);
        self.plans.push(runner);
        self.state_current = true;
    }

    #[cfg(test)]
    pub(super) fn state_for_test(&mut self) -> Option<&mut ResidentState> {
        self.state.as_mut()
    }

    pub(crate) fn prefetch_counters(&self) -> PrefetchCounters {
        self.prefetch_counters.clone()
    }

    fn count_discard(&mut self, why: &'static str) {
        let d = &mut self.prefetch_counters.discarded;
        match d.iter_mut().find(|(k, _)| *k == why) {
            Some((_, n)) => *n += 1,
            None => d.push((why, 1)),
        }
    }

    fn count_mask_discard(&mut self, why: &'static str) {
        let d = &mut self.prefetch_counters.mask_discarded;
        match d.iter_mut().find(|(k, _)| *k == why) {
            Some((_, n)) => *n += 1,
            None => d.push((why, 1)),
        }
    }

    /// 置き場があれば捨てて数える（マスクを載せていればそれも）。グローバル RNG は進んでいないので戻すものはない。
    fn discard_staged(&mut self, why: &'static str) {
        if let Some(slot) = self.staged.take() {
            self.count_discard(why);
            if slot.input.has_mask() {
                self.count_mask_discard(why);
            }
        }
    }

    /// 状態・計画が変わりうる操作の前に呼ぶ。
    fn invalidate_staged(&mut self, why: &'static str) {
        self.epoch += 1;
        self.discard_staged(why);
    }

    fn require_prefetch(&self) -> Result<(), AutodiffError> {
        if self.prefetch {
            Ok(())
        } else {
            Err(invalid("prefetch is off for this set"))
        }
    }

    fn reject_in_flight(&self) -> Result<(), AutodiffError> {
        if self.in_flight.is_some() {
            Err(invalid("a submitted step is not finished"))
        } else {
            Ok(())
        }
    }

    fn first_lowering(&self, ops: &dyn fandhe_ai_tensor_core::BackendOps) -> Lowering {
        #[cfg(test)]
        if let (LoweringChoice::Auto, Some(l)) = (self.lowering, self.auto_first_for_test) {
            return l;
        }
        self.lowering.first(ops.device())
    }

    #[cfg(test)]
    pub(super) fn lowering_for_test(&self) -> LoweringChoice {
        self.lowering
    }

    pub(crate) fn counters(&self) -> SetCounters {
        SetCounters {
            plans: self.plans.len(),
            nonfinite_gpu_plans: self
                .plans
                .iter()
                .filter(|r| r.nonfinite_mode() == NonFiniteMode::Gpu)
                .count(),
            spin_wait_plans: self.plans.iter().filter(|r| r.wait_spin()).count(),
            ..self.counters.clone()
        }
    }

    fn count(&mut self, why: &'static str) {
        match self.counters.fallbacks.iter_mut().find(|(k, _)| *k == why) {
            Some((_, n)) => *n += 1,
            None => self.counters.fallbacks.push((why, 1)),
        }
    }

    fn reject(&mut self, why: &'static str) -> RecordOutcome {
        self.count(why);
        RecordOutcome::Rejected(why)
    }

    fn drop_all(&mut self) {
        self.invalidate_staged("reset");
        self.in_flight = None;
        self.state = None;
        self.plans.clear();
        self.rejected.clear();
        self.state_current = false;
    }

    /// eager の更新後の params と optimizer を常駐状態へ書く。成功したら `state_current` になる。
    fn import_post(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        a: &RecordInput<'_>,
    ) -> bool {
        let Some(state) = self.state.as_mut().filter(|s| !s.is_poisoned()) else {
            return false;
        };
        self.state_current = state.import_from_host(ops, a.opt, a.post_params).is_ok();
        self.state_current
    }

    fn unsupported(&mut self, why: &'static str) -> SetStep {
        self.count(why);
        SetStep::Unsupported(why)
    }

    /// 学習 1 step を再生する。状態が最新でない・知らない形は、何も書かずに `Unsupported` を返す。
    /// 先読みの置き場があれば使う（指紋が一致したときだけ）。cb2 の commit は早めない。
    pub(crate) fn step(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        input: &StepInput<'_>,
    ) -> Result<SetStep, AutodiffError> {
        self.reject_in_flight()?;
        match self.launch(ops, input, false)? {
            SetSubmit::Done(step) => Ok(step),
            SetSubmit::InFlight => self.finish_inner(ops),
        }
    }

    /// `step` の前半。cb2 を積んで投入し、待たずに戻る。`InFlight` なら `finish` で完了させる。
    pub(crate) fn submit(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        input: &StepInput<'_>,
    ) -> Result<SetSubmit, AutodiffError> {
        self.require_prefetch()?;
        self.reject_in_flight()?;
        self.launch(ops, input, true)
    }

    /// `submit` した step の待ち 2 以降を進める。
    pub(crate) fn finish(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
    ) -> Result<SetStep, AutodiffError> {
        self.require_prefetch()?;
        self.finish_inner(ops)
    }

    /// `submit` → 次 step の先読み → `finish` を 1 回で行う。
    pub(crate) fn step_with_lookahead(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        input: &StepInput<'_>,
        next: Option<&StepInput<'_>>,
    ) -> Result<SetStep, AutodiffError> {
        self.require_prefetch()?;
        self.reject_in_flight()?;
        match self.launch(ops, input, true)? {
            SetSubmit::Done(step) => Ok(step),
            SetSubmit::InFlight => {
                if let Some(next) = next {
                    self.prefetch(next)?;
                }
                self.finish_inner(ops)
            }
        }
    }

    /// 次の step の入力を先に検査して置き場へ載せる（デバイスと状態には触れず、RNG は進めない）。
    /// - 次の dropout マスクもグローバル RNG の写しから作って載せる（使う条件は `prefetch_mask` の契約）。
    /// - 置き場は 1 つだけ。載せる前に古い置き場を捨てる。
    /// - 載せられない・検査に失敗した入力は載せず、エラーにもしない。次の step の入口が入力から検査し直す。
    /// - `submit` から `finish` の間に呼ぶと、GPU の実行と重なる。
    pub(crate) fn prefetch(
        &mut self,
        input: &StepInput<'_>,
    ) -> Result<PrefetchOutcome, AutodiffError> {
        self.require_prefetch()?;
        self.discard_staged("replaced");
        let ready = self.state_current && self.state.as_ref().is_some_and(|s| !s.is_poisoned());
        let outcome = if !ready {
            PrefetchOutcome::Discarded("state_not_imported")
        } else if let Some(runner) = self.plans.iter().find(|r| r.accepts(input)) {
            if runner.is_poisoned() {
                PrefetchOutcome::Discarded("poisoned")
            } else if let Some(input) = runner.stage_input(input) {
                if input.has_mask() {
                    self.prefetch_counters.mask_staged += 1;
                }
                self.staged = Some(StagedSlot {
                    input,
                    epoch: self.epoch,
                });
                self.prefetch_counters.staged += 1;
                PrefetchOutcome::Staged
            } else {
                PrefetchOutcome::Discarded("invalid_input")
            }
        } else {
            PrefetchOutcome::Discarded("new_shape")
        };
        if let PrefetchOutcome::Discarded(why) = outcome {
            self.count_discard(why);
        }
        Ok(outcome)
    }

    fn launch(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        input: &StepInput<'_>,
        early_commit: bool,
    ) -> Result<SetSubmit, AutodiffError> {
        self.counters.waits_last_step = 0;
        self.counters.parts_last_step = 0;
        self.counters.batches_last_step = 0;
        // 置き場は、使う・使わないにかかわらずこの step の入口で必ず消費する。
        let staged = match self.staged.take() {
            Some(slot) if slot.epoch == self.epoch => Some(slot.input),
            Some(slot) => {
                self.count_discard("stale");
                if slot.input.has_mask() {
                    self.count_mask_discard("stale");
                }
                None
            }
            None => None,
        };
        let staged_given = staged.is_some();
        let mask_given = staged.as_ref().is_some_and(|s| s.has_mask());
        let Some(state) = self.state.as_mut().filter(|_| self.state_current) else {
            if staged_given {
                self.count_discard("state_not_imported");
            }
            if mask_given {
                self.count_mask_discard("state_not_imported");
            }
            return Ok(SetSubmit::Done(self.unsupported("state_not_imported")));
        };
        let Some(idx) = self.plans.iter().position(|r| r.accepts(input)) else {
            if staged_given {
                self.count_discard("new_shape");
            }
            if mask_given {
                self.count_mask_discard("new_shape");
            }
            return Ok(SetSubmit::Done(self.unsupported("new_shape")));
        };
        let runner = &mut self.plans[idx];
        let before = runner.counters();
        let res = runner.submit(ops, state, input, staged, early_commit);
        let after = runner.counters();
        let serial = runner.serial();
        if staged_given {
            if after.staged_hits > before.staged_hits {
                self.prefetch_counters.hits += 1;
            } else if after.staged_mismatches > before.staged_mismatches {
                self.count_discard("mismatch");
            } else {
                self.count_discard("not_run");
            }
        }
        if mask_given {
            if after.mask_hits > before.mask_hits {
                self.prefetch_counters.mask_used += 1;
            } else if after.mask_mismatches > before.mask_mismatches {
                self.count_mask_discard("rng_mismatch");
            } else if after.staged_mismatches > before.staged_mismatches {
                self.count_mask_discard("mismatch");
            } else {
                self.count_mask_discard("not_run");
            }
        }
        match res {
            Ok(Launched::InFlight) => {
                self.in_flight = Some(InFlightStep {
                    runner: serial,
                    waits_before: before.waits_total,
                });
                Ok(SetSubmit::InFlight)
            }
            Ok(Launched::Done(outcome)) => self
                .conclude(idx, before.waits_total, Ok(outcome))
                .map(SetSubmit::Done),
            Err(e) => self
                .conclude(idx, before.waits_total, Err(e))
                .map(SetSubmit::Done),
        }
    }

    fn finish_inner(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
    ) -> Result<SetStep, AutodiffError> {
        let Some(info) = self.in_flight.take() else {
            return Err(invalid("no submitted step to finish"));
        };
        let (Some(state), Some(idx)) = (
            self.state.as_mut(),
            self.plans.iter().position(|r| r.serial() == info.runner),
        ) else {
            self.drop_all();
            return Err(invalid("the submitted step lost its plan or state"));
        };
        let res = self.plans[idx].finish(ops, state);
        self.conclude(idx, info.waits_before, res)
    }

    /// 1 step の結末を数え、失敗なら計画（と状態）を捨てる。`Diverged`・失敗では置き場も捨てる。
    fn conclude(
        &mut self,
        idx: usize,
        waits_before: usize,
        res: Result<StepOutcome, ReplayStepError>,
    ) -> Result<SetStep, AutodiffError> {
        let c = self.plans[idx].counters();
        self.counters.waits_last_step = c.waits_last_step;
        self.counters.waits_total += c.waits_total - waits_before;
        self.counters.parts_last_step = c.parts_last_step;
        self.counters.batches_last_step = c.batches_last_step;
        match res {
            Ok(StepOutcome::Applied { loss }) => {
                self.counters.steps_replayed += 1;
                Ok(SetStep::Applied { loss })
            }
            Ok(StepOutcome::Diverged { .. }) => {
                self.counters.steps_diverged += 1;
                self.discard_staged("diverged");
                Ok(SetStep::Diverged)
            }
            Err(ReplayStepError::NotRun(e)) => {
                self.count("not_run");
                self.discard_staged("not_run");
                Err(e)
            }
            Err(ReplayStepError::Poisoned(e)) => {
                self.count("poisoned");
                if self.state.as_ref().is_some_and(|s| s.is_poisoned()) {
                    self.drop_all();
                } else {
                    self.discard_staged("poisoned");
                    self.plans.remove(idx);
                }
                Err(e)
            }
        }
    }

    /// eager の 1 step 済みの `Tape` から計画を作り、影で eager と突き合わせて採否を決める。
    pub(crate) fn try_record(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        a: &RecordInput<'_>,
    ) -> Result<RecordOutcome, AutodiffError> {
        self.reject_in_flight()?;
        self.invalidate_staged("record");
        let out = self.record_inner(ops, a);
        if self.state.as_ref().is_some_and(|s| s.is_poisoned()) {
            self.drop_all();
        }
        out
    }

    fn record_inner(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        a: &RecordInput<'_>,
    ) -> Result<RecordOutcome, AutodiffError> {
        validate_record(a)?;
        let generation = match self.state.as_ref() {
            Some(s) => s.generation(),
            None => match probe_generation(ops) {
                Some(g) => g,
                None => return Ok(self.reject("backend")),
            },
        };
        let mut spec = RecordSpec {
            params: a.params,
            loss: a.loss,
            optimizer: OptimizerKey::from_adamw(a.opt),
            dropout_p: a.dropout_p,
            lowering: self.first_lowering(ops),
            device_generation: generation,
            create_graph: false,
        };
        let plan = match build_plan_with_fallback(a.tape, &mut spec, self.lowering) {
            Ok(p) => p,
            Err(r) => {
                // 再記録を拒否した形の旧計画は、変更前の演算を再生するので捨てる（eager へ戻す）。
                self.plans.retain(|p| !p.accepts(&a.input));
                self.import_post(ops, a);
                return Ok(self.reject(r.as_str()));
            }
        };
        // 後処理（zero_rows）は構造キーに入らない。違う後処理なら旧い計画を捨てて作り直す。
        if let Some(i) = self
            .plans
            .iter()
            .position(|r| r.plan().key == plan.key && *r.post() != a.post)
        {
            self.plans.remove(i);
        }
        if self.plans.iter().any(|r| r.plan().key == plan.key) {
            return Ok(if self.import_post(ops, a) {
                RecordOutcome::Imported
            } else {
                self.reject("import_failed")
            });
        }
        if self.rejected.contains(&plan.key) {
            self.plans.retain(|p| !p.accepts(&a.input));
            self.import_post(ops, a);
            return Ok(self.reject("shadow_mismatch_cached"));
        }
        // 入力の形が同じで構造キーが違う旧い計画は、新しい形として置き換える。
        if let Some(i) = self.plans.iter().position(|r| r.accepts(&a.input)) {
            self.plans.remove(i);
        }
        if self.plans.len() >= self.max_plans {
            self.import_post(ops, a);
            return Ok(self.reject("plan_limit"));
        }
        if self.state.as_ref().is_some_and(|s| !s.accepts_plan(&plan)) {
            self.import_post(ops, a);
            return Ok(self.reject("layout_mismatch"));
        }
        let (Some(pre), Some(mask)) = (pre_params(a.tape, a.params), recorded_dropout_mask(a.tape))
        else {
            self.import_post(ops, a);
            return Ok(self.reject("record_incomplete"));
        };

        let created = self.state.is_none();
        if created {
            let made = ParamLayout::from_plan(&plan)
                .and_then(|l| ResidentState::new(ops, l, plan.key.optimizer));
            match made {
                Ok(s) => self.state = Some(s),
                Err(_) => return Ok(self.reject("backend")),
            }
        }
        // 以後、常駐状態は更新前の params になる（最後に eager の更新後の値へ戻す）。
        self.state_current = false;
        let key = plan.key.clone();
        let Some(state) = self.state.as_mut() else {
            return Ok(self.reject("backend"));
        };
        let built = state
            .import_from_host(ops, a.opt, &pre)
            .and_then(|()| PlanBuffers::alloc(ops, &plan, state))
            .and_then(|bufs| ReplayRunner::new(ops, plan, bufs, state, a.post.clone()))
            .map(|r| r.with_wait_spin(self.wait_spin));
        let mut runner = match built {
            Ok(r) => r,
            Err(_) => {
                if created {
                    self.state = None;
                } else {
                    self.import_post(ops, a);
                }
                return Ok(self.reject("replay_setup"));
            }
        };

        let shadow = runner.shadow(ops, state, &a.input, &mask);
        let outcome = match shadow {
            Ok(ShadowOutcome::Ran { loss, grads }) if shadow_matches(state, loss, &grads, a) => {
                self.counters.shadows_matched += 1;
                self.plans.push(runner);
                RecordOutcome::Accepted
            }
            Ok(ShadowOutcome::Ran { .. }) => {
                self.counters.shadows_mismatched += 1;
                self.rejected.insert(key);
                self.reject("shadow_mismatch")
            }
            Ok(ShadowOutcome::Diverged) => {
                self.counters.shadows_mismatched += 1;
                self.rejected.insert(key);
                self.reject("shadow_diverged")
            }
            Err(_) => {
                self.counters.shadows_mismatched += 1;
                self.reject("shadow_error")
            }
        };
        if created && self.plans.is_empty() {
            self.state = None;
        } else if !self.import_post(ops, a) && outcome == RecordOutcome::Accepted {
            // 更新後の値を書けなかった計画は採らない。
            self.plans.pop();
            if created && self.plans.is_empty() {
                self.state = None;
            }
            return Ok(self.reject("import_failed"));
        }
        Ok(outcome)
    }

    /// 常駐状態を eager へ戻す（eager の前に呼ぶ）。以後 import されるまで `step` は何も書かず戻る。
    pub(crate) fn export(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        opt: &mut AdamW,
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.reject_in_flight()?;
        self.invalidate_staged("export");
        let Some(state) = self.state.as_ref() else {
            return Err(invalid("no resident state to export"));
        };
        if !self.state_current {
            return Err(invalid("resident state is not current"));
        }
        let token = DispatchFailureCell::new();
        match state.export_to_host(ops, &token, opt) {
            Ok(params) => {
                self.state_current = false;
                Ok(params)
            }
            Err(e) => {
                self.drop_all();
                Err(e)
            }
        }
    }

    /// eager の値を常駐状態へ書く。状態がなければ Err。
    pub(crate) fn import(
        &mut self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
        opt: &AdamW,
        params: &[Tensor<f32>],
    ) -> Result<(), AutodiffError> {
        self.reject_in_flight()?;
        self.invalidate_staged("import");
        let Some(state) = self.state.as_mut() else {
            return Err(invalid("no resident state to import into"));
        };
        self.state_current = false;
        if let Err(e) = state.import_from_host(ops, opt, params) {
            if state.is_poisoned() {
                self.drop_all();
            }
            return Err(e);
        }
        self.state_current = true;
        Ok(())
    }

    /// 直前の影または step の勾配を params ごとに取り出す（診断用）。
    pub(crate) fn last_grads(
        &self,
        ops: &dyn fandhe_ai_tensor_core::BackendOps,
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.reject_in_flight()?;
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("no resident state"))?;
        let mem = ops
            .memory_ops()
            .ok_or_else(|| invalid("backend has no MemoryOps"))?;
        let flat = mem.download(state.grads())?;
        let flat = dense_vec_ref(&flat);
        let mut out = Vec::new();
        let mut i = 0;
        while let (Some(off), Some(shape)) = (state.param_offset(i), state.param_shape(i)) {
            let n: usize = shape.iter().product();
            let part = flat
                .get(off..off + n)
                .ok_or_else(|| invalid("gradient range is out of bounds"))?;
            out.push(Tensor::new(part.to_vec(), shape)?);
            i += 1;
        }
        Ok(out)
    }
}
