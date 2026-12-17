//! 診断入口 `__ReplayTrainer`（`#[doc(hidden)] pub`。facade では再公開しない）。
//!
//! 本番の経路からは呼ばない（既定 OFF）。環境変数も読まない。呼び出し元のループは次の形:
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
use super::run::{MaskInput, PostUpdate, StepInput, ZeroRows};
use super::set::{RecordInput, RecordOutcome, ReplaySet, SetStep};
use crate::error::AutodiffError;
use crate::nn::optim::AdamW;
use crate::var::Var;

/// 診断専用: 再生の非有限検査を GPU 側（検査部品）に切り替える（既定 false＝ホスト検査）。
/// これから作る計画にだけ効く。部品が未対応のバックエンドでは計画を作れず eager のままになる（ホスト検査へは戻らない）。
/// プロセス全体の値で、並列テストは呼び出し側で直列化する。
#[doc(hidden)]
pub fn __set_replay_nonfinite_gpu(on: bool) {
    super::nonfinite_switch::set_gpu(on);
}

/// [`__set_replay_nonfinite_gpu`] の現在値（テスト・診断専用）。
#[doc(hidden)]
pub fn __replay_nonfinite_gpu() -> bool {
    super::nonfinite_switch::gpu()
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
            fallbacks: c.fallbacks,
        }
    }
}
