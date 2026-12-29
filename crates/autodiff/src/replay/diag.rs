//! 診断入口 `__ReplayTrainer`（`#[doc(hidden)] pub`。facade では再公開しない）。
//!
//! 本番の経路で呼ぶのは facade の `models::TextCnnTrainer`（Metal）だけ。ほかは診断用で既定 OFF。
//! 環境変数は読まない。呼び出し元のループは次の形:
//! - `step` が `Applied` なら次の step へ。
//! - `Unsupported(why)`: `why != "state_not_imported"` なら `export` してから eager の 1 step を流し、
//!   `try_record` を呼ぶ（`state_not_imported` は eager のまま `try_record` でよい）。
//! - `Diverged`: `export` → eager でやり直す → `try_record`（既知の形なので import だけ行う）。
//!
//! `try_record` の規約: eager の 1 step を流した直後（`Tape` が生きている間）に呼ぶ。`params`・
//! `eager_grads`・`post_params` は同じ順・同じ長さ。`zero_rows` の param 番号は `params` の添字、
//! 行範囲は 2 軸 param の行数内（違反は `InvalidArgument`）。RNG は eager と同じ dropout 乱数を
//! 使った記録でなければ影が不一致になる。詳細は `docs/metal-train-step-single-wait-design.md`。
//!
//! Metal の実際の cb 数・dispatch 数は backend-metal の `__diagnostic_batch_counters_snapshot`
//! で読む（`BackendOps` にメソッドは足さない）。`__ReplayCounters::parts_last_step` は encode した
//! 部品の呼び出し数、`batches_last_step` は待ちで区切った論理的な cb の数。

use std::ops::Range;

use fandhe_ai_tensor_core::{BackendOps, Tensor};

use super::Lowering;
use super::run::{MaskInput, NonFiniteMode, PostUpdate, StepInput, ZeroRows};
use super::set::{PrefetchOutcome, RecordInput, RecordOutcome, ReplaySet, SetStep, SetSubmit};
use crate::error::AutodiffError;
use crate::nn::optim::AdamW;
use crate::var::Var;

/// 診断専用: 再生の非有限検査の置き場を明示する（`true` は GPU 側の検査部品、`false` はホスト検査）。
/// 未指定の既定は記録時のバックエンドで決まる（Metal は GPU 側、ほかはホスト。[`__reset_replay_nonfinite`] で戻す）。
/// これから作る計画にだけ効く。明示した GPU 検査で部品が未対応のバックエンドは計画を作れず eager のままになる（ホスト検査へは戻らない）。
/// プロセス全体の値で、並列テストは呼び出し側で直列化する。
#[doc(hidden)]
pub fn __set_replay_nonfinite_gpu(on: bool) {
    super::nonfinite_switch::set_gpu(on);
}

/// 診断専用: [`__set_replay_nonfinite_gpu`] の明示を外し、既定（バックエンドで決める）へ戻す。
#[doc(hidden)]
pub fn __reset_replay_nonfinite() {
    super::nonfinite_switch::reset();
}

/// [`__set_replay_nonfinite_gpu`] の現在の明示（テスト・診断専用）。未指定は `None`。
#[doc(hidden)]
pub fn __replay_nonfinite_gpu() -> Option<bool> {
    match super::nonfinite_switch::choice() {
        super::nonfinite_switch::NonFiniteChoice::Auto => None,
        super::nonfinite_switch::NonFiniteChoice::Fixed(m) => Some(m == NonFiniteMode::Gpu),
    }
}

/// 診断専用: 次 step の準備の前倒し（`prefetch`・`step_with_lookahead`・`step_submit`・`step_finish`）を
/// 有効にする（既定 false。無効の間これらは `Err` を返し、`step` は今のままの経路を通る）。
/// これから作る `__ReplayTrainer` にだけ効く。プロセス全体の値で、並列テストは呼び出し側で直列化する。
#[doc(hidden)]
pub fn __set_replay_prefetch(on: bool) {
    super::prefetch_switch::set_on(on);
}

/// [`__set_replay_prefetch`] の現在値（テスト・診断専用）。
#[doc(hidden)]
pub fn __replay_prefetch() -> bool {
    super::prefetch_switch::on()
}

/// 診断専用: 再生の 2 回の待ちの待ち方を選ぶ（`true` は `synchronize_device_spin`、`false` は `synchronize_device`。既定 false）。
/// 待ち方だけを替え、確認・非有限検査・状態の commit の順序は変えない。これから作る `__ReplayTrainer` にだけ効く。
/// プロセス全体の値で、並列テストは呼び出し側で直列化する。
#[doc(hidden)]
pub fn __set_replay_wait(spin: bool) {
    super::wait_switch::set_spin(spin);
}

/// [`__set_replay_wait`] の現在値（テスト・診断専用）。
#[doc(hidden)]
pub fn __replay_wait() -> bool {
    super::wait_switch::spin()
}

/// 加算マスクの入力（`MaskInput` の公開用）。
#[derive(Clone, Copy)]
pub enum __ReplayMasks<'a> {
    /// 加算マスク葉ごと（葉の `NodeId` 昇順）の `[N, M, T_out]`。
    Additive(&'a [Tensor<f32>]),
    /// 有効マスク `[N, T_out]`（`None` は全位置が有効）。
    Valid(Option<&'a Tensor<bool>>),
}

/// 1 step の入力（`StepInput` の公開用）。
pub struct __ReplayStepInput<'a> {
    /// `[B, T]`。
    pub ids: &'a Tensor<i32>,
    /// マスク入力（加算または有効）。
    pub masks: __ReplayMasks<'a>,
    /// `[B]`。
    pub targets: &'a Tensor<i32>,
    /// 学習率。
    pub lr: f32,
    /// weight decay。
    pub weight_decay: f32,
}

impl<'a> __ReplayStepInput<'a> {
    fn to_inner(&self) -> StepInput<'a> {
        StepInput {
            ids: self.ids,
            masks: match self.masks {
                __ReplayMasks::Additive(t) => MaskInput::Additive(t),
                __ReplayMasks::Valid(v) => MaskInput::Valid(v),
            },
            targets: self.targets,
            lr: self.lr,
            weight_decay: self.weight_decay,
        }
    }
}

/// `try_record` の入力。eager の loss・勾配（`params` の順）は呼び出し元が明示して渡す。
pub struct __RecordArgs<'a, 't> {
    /// optimizer の順に並べた学習対象の葉。
    pub params: &'a [&'a Var<'t>],
    /// loss の変数。
    pub loss: &'a Var<'t>,
    /// dropout 確率（なければ `None`）。
    pub dropout_p: Option<f32>,
    /// eager の loss。
    pub eager_loss: f32,
    /// eager の勾配（`params` の順・同じ長さ）。
    pub eager_grads: &'a [Tensor<f32>],
    /// eager が更新した後の params（`params` の順・同じ長さ）。
    pub post_params: &'a [Tensor<f32>],
    /// eager が 1 step 進めた後の optimizer。
    pub opt: &'a AdamW,
    pub input: __ReplayStepInput<'a>,
    /// 更新後に 0 で埋める `(param の番号〈params の添字〉, 行の範囲)`。範囲外は `InvalidArgument`。
    pub zero_rows: &'a [(usize, Range<usize>)],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum __ReplayStep {
    Applied { loss: f32 },
    Diverged,
    Unsupported(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum __RecordOutcome {
    Accepted,
    Imported,
    Rejected(&'static str),
}

/// [`__ReplayTrainer::prefetch`] の結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum __ReplayPrefetch {
    /// 置き場に載せた。次の step の入口で入力と一致すれば使う。
    Staged,
    /// 載せなかった。次の step は入力から検査する。
    Discarded(&'static str),
}

/// [`__ReplayTrainer::step_submit`] の結果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum __ReplaySubmit {
    /// cb2 を投入した。`step_finish` で完了させる。
    InFlight,
    /// 投入せずに終わった。`step_finish` は不要。
    Done(__ReplayStep),
}

/// 前倒しの診断カウンタ。`discarded` の鍵は `new_shape`・`state_not_imported`・`invalid_input`・`poisoned`・
/// `replaced`・`mismatch`（指紋の不一致）・`stale`・`diverged`・`not_run`・`reset`・`record`・`import`・`export`。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct __ReplayPrefetchCounters {
    pub staged: usize,
    pub hits: usize,
    pub discarded: Vec<(&'static str, usize)>,
    /// 次の dropout マスクの先読み。置き場へ載せた回数・使った回数・捨てた理由ごとの回数
    /// （鍵は `discarded` と同じに `rng_mismatch`〈グローバル RNG の状態が合わなかった〉を足す）。
    pub mask_staged: usize,
    pub mask_used: usize,
    pub mask_discarded: Vec<(&'static str, usize)>,
}

/// 診断カウンタ。`fallbacks` の鍵は `UnsupportedReason::as_str` の値と、
/// `new_shape`・`plan_limit`・`state_not_imported`・`shadow_mismatch`・`shadow_mismatch_cached`・
/// `shadow_diverged`・`shadow_error`・`not_run`・`poisoned` など。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct __ReplayCounters {
    pub waits_last_step: usize,
    pub waits_total: usize,
    pub parts_last_step: usize,
    pub batches_last_step: usize,
    pub steps_replayed: usize,
    pub steps_diverged: usize,
    pub shadows_matched: usize,
    pub shadows_mismatched: usize,
    pub plans: usize,
    /// 非有限検査を GPU 側で行う計画の数（`plans` の内数）。
    pub nonfinite_gpu_plans: usize,
    /// 待ちを spin で行う計画の数（`plans` の内数）。
    pub spin_wait_plans: usize,
    pub fallbacks: Vec<(&'static str, usize)>,
}

/// 再生計画の下ろし方。`with_lowering` で明示して選ぶ（`new` は記録時に自動で決める）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum __ReplayLowering {
    A,
    B,
}

/// 形ごとの計画と常駐状態を持つ診断用の入口。`!Send`。
pub struct __ReplayTrainer {
    set: ReplaySet,
}

impl Default for __ReplayTrainer {
    fn default() -> Self {
        Self::new()
    }
}

impl __ReplayTrainer {
    /// 計画数の上限は 4。下ろし方は記録時に決める（Metal は B、ほかと B が扱えない形は A）。
    pub fn new() -> Self {
        Self {
            set: ReplaySet::with_default_plans(),
        }
    }

    /// 計画数の上限を指定する（0 は Err）。下ろし方は `new` と同じ自動。
    pub fn with_max_plans(n: usize) -> Result<Self, AutodiffError> {
        Ok(Self {
            set: ReplaySet::new(n)?,
        })
    }

    /// 下ろし方と計画数の上限を指定する（0 は Err）。指定した下ろし方だけを使う。
    pub fn with_lowering(n: usize, lowering: __ReplayLowering) -> Result<Self, AutodiffError> {
        let l = match lowering {
            __ReplayLowering::A => Lowering::A,
            __ReplayLowering::B => Lowering::B,
        };
        Ok(Self {
            set: ReplaySet::with_lowering(n, l)?,
        })
    }

    /// eager の 1 step 済みの `Tape` から計画を作り、影で突き合わせて採否を決める。
    pub fn try_record(
        &mut self,
        ops: &dyn BackendOps,
        args: __RecordArgs<'_, '_>,
    ) -> Result<__RecordOutcome, AutodiffError> {
        for v in args.params {
            v.check_same_tape(args.loss)?;
        }
        let params: Vec<_> = args.params.iter().map(|v| v.node_id()).collect();
        let post = PostUpdate {
            zero_rows: args
                .zero_rows
                .iter()
                .map(|(param, rows)| ZeroRows {
                    param: *param,
                    rows: rows.clone(),
                })
                .collect(),
        };
        let rec = RecordInput {
            tape: args.loss.tape(),
            params: &params,
            loss: args.loss.node_id(),
            dropout_p: args.dropout_p,
            eager_loss: args.eager_loss,
            eager_grads: args.eager_grads,
            post_params: args.post_params,
            opt: args.opt,
            input: args.input.to_inner(),
            post,
        };
        Ok(match self.set.try_record(ops, &rec)? {
            RecordOutcome::Accepted => __RecordOutcome::Accepted,
            RecordOutcome::Imported => __RecordOutcome::Imported,
            RecordOutcome::Rejected(why) => __RecordOutcome::Rejected(why),
        })
    }

    /// 学習 1 step を再生する。`Unsupported` は何も書かずに戻った印。
    pub fn step(
        &mut self,
        ops: &dyn BackendOps,
        input: &__ReplayStepInput<'_>,
    ) -> Result<__ReplayStep, AutodiffError> {
        Ok(match self.set.step(ops, &input.to_inner())? {
            SetStep::Applied { loss } => __ReplayStep::Applied { loss },
            SetStep::Diverged => __ReplayStep::Diverged,
            SetStep::Unsupported(why) => __ReplayStep::Unsupported(why),
        })
    }

    /// 次の step の入力を先に検査して置き場へ載せる（デバイスと状態には触れない）。
    /// 次の dropout マスクも、そのときのグローバル RNG の写しから作って載せる（RNG は進めない）。
    /// - 前提: `__set_replay_prefetch(true)` の後に作った trainer。そうでなければ `Err`。
    /// - 置き場は 1 つで、載せる前に古いものを捨てる。次の step の入口は入力と全ビットで突き合わせ、
    ///   食い違えば捨てて入力から検査し直す。
    /// - 検査に失敗した入力は載せず、`Err` にもしない（次の step の入口が `Err` にする）。
    /// - マスクが使われるのは、次の step の入口でグローバル RNG の状態が載せたときと同じ場合だけ。
    ///   次の seed を先に設定してから呼べば使われ、後から設定すると捨てて今と同じに引く（値・消費順は不変）。
    /// - `step_submit` と `step_finish` の間に呼ぶと GPU の実行と重なる。
    pub fn prefetch(
        &mut self,
        input: &__ReplayStepInput<'_>,
    ) -> Result<__ReplayPrefetch, AutodiffError> {
        Ok(match self.set.prefetch(&input.to_inner())? {
            PrefetchOutcome::Staged => __ReplayPrefetch::Staged,
            PrefetchOutcome::Discarded(why) => __ReplayPrefetch::Discarded(why),
        })
    }

    /// `step_submit` → 次 step の先読み → `step_finish` を続けて行う（先読みの最小形）。
    /// - 前提・エラー: `prefetch` と同じ。`next` が `None` なら先読みしない。
    /// - `Diverged`・失敗のとき先読みは捨てる。
    pub fn step_with_lookahead(
        &mut self,
        ops: &dyn BackendOps,
        input: &__ReplayStepInput<'_>,
        next: Option<&__ReplayStepInput<'_>>,
    ) -> Result<__ReplayStep, AutodiffError> {
        let next = next.map(|n| n.to_inner());
        Ok(
            match self
                .set
                .step_with_lookahead(ops, &input.to_inner(), next.as_ref())?
            {
                SetStep::Applied { loss } => __ReplayStep::Applied { loss },
                SetStep::Diverged => __ReplayStep::Diverged,
                SetStep::Unsupported(why) => __ReplayStep::Unsupported(why),
            },
        )
    }

    /// `step` の前半: cb2 まで積んで投入し、待たずに戻る。
    /// - 前提: `prefetch` と同じ。`InFlight` の間は `step`・`step_submit`・`try_record`・`export`・`import`・
    ///   `last_grads` を状態を変えず `Err` で拒否し、`prefetch` と `step_finish` だけを受ける。
    /// - 呼び出し元の seed 設定・バッチ準備は `InFlight` の間に行ってよい（`step_finish` は RNG を引かない）。
    ///   `step_finish` が `Diverged` なら、その間に変えた RNG の状態を戻すのは呼び出し元。
    pub fn step_submit(
        &mut self,
        ops: &dyn BackendOps,
        input: &__ReplayStepInput<'_>,
    ) -> Result<__ReplaySubmit, AutodiffError> {
        Ok(match self.set.submit(ops, &input.to_inner())? {
            SetSubmit::InFlight => __ReplaySubmit::InFlight,
            SetSubmit::Done(SetStep::Applied { loss }) => {
                __ReplaySubmit::Done(__ReplayStep::Applied { loss })
            }
            SetSubmit::Done(SetStep::Diverged) => __ReplaySubmit::Done(__ReplayStep::Diverged),
            SetSubmit::Done(SetStep::Unsupported(why)) => {
                __ReplaySubmit::Done(__ReplayStep::Unsupported(why))
            }
        })
    }

    /// `step_submit` が `InFlight` を返した step の待ち 2・検査・確定を行う。`InFlight` でなければ `Err`。
    /// 失敗すると計画と状態が使えなくなる（`step` の待ち 2 以降の失敗と同じ）。
    pub fn step_finish(&mut self, ops: &dyn BackendOps) -> Result<__ReplayStep, AutodiffError> {
        Ok(match self.set.finish(ops)? {
            SetStep::Applied { loss } => __ReplayStep::Applied { loss },
            SetStep::Diverged => __ReplayStep::Diverged,
            SetStep::Unsupported(why) => __ReplayStep::Unsupported(why),
        })
    }

    pub fn prefetch_counters(&self) -> __ReplayPrefetchCounters {
        let c = self.set.prefetch_counters();
        __ReplayPrefetchCounters {
            staged: c.staged,
            hits: c.hits,
            discarded: c.discarded,
            mask_staged: c.mask_staged,
            mask_used: c.mask_used,
            mask_discarded: c.mask_discarded,
        }
    }

    /// 常駐状態を eager へ戻す。更新後の params を返し、`opt` を常駐状態の値へ更新する。
    pub fn export(
        &mut self,
        ops: &dyn BackendOps,
        opt: &mut AdamW,
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.set.export(ops, opt)
    }

    /// eager の値を常駐状態へ書く。常駐状態がなければ Err。
    pub fn import(
        &mut self,
        ops: &dyn BackendOps,
        opt: &AdamW,
        params: &[Tensor<f32>],
    ) -> Result<(), AutodiffError> {
        self.set.import(ops, opt, params)
    }

    /// 直前の影または step の勾配を params ごとに取り出す。
    pub fn last_grads(&self, ops: &dyn BackendOps) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.set.last_grads(ops)
    }

    pub fn counters(&self) -> __ReplayCounters {
        let c = self.set.counters();
        __ReplayCounters {
            waits_last_step: c.waits_last_step,
            waits_total: c.waits_total,
            parts_last_step: c.parts_last_step,
            batches_last_step: c.batches_last_step,
            steps_replayed: c.steps_replayed,
            steps_diverged: c.steps_diverged,
            shadows_matched: c.shadows_matched,
            shadows_mismatched: c.shadows_mismatched,
            plans: c.plans,
            nonfinite_gpu_plans: c.nonfinite_gpu_plans,
            spin_wait_plans: c.spin_wait_plans,
            fallbacks: c.fallbacks,
        }
    }
}
