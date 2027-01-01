//! 学習 1 step の記録と再生（Metal）。
//!
//! 形ごとの最初の 1 step は通常の計算で流して記録し、loss・全勾配が bit 一致した計画だけを採る。
//! 同じ形の次の step からは計画を GPU で流す。採れないとき・流せないときは `Err` にし、通常の計算を
//! 続ける道へは移らない。設計は `docs/metal-train-step-single-wait-design.md`。

use fandhe_ai_autodiff::{
    __RecordArgs, __RecordOutcome, __ReplayLowering, __ReplayMasks, __ReplayStep,
    __ReplayStepInput, __ReplayTrainer,
};
use fandhe_ai_tensor_core::BackendOps;

use crate::optim::AdamW;
use crate::{AutodiffError, Device, Tensor, Var};

use super::super::{EMBEDDING_PARAM, TextCnnConfig, invalid};
use super::{Batch, non_finite};

/// 計画を持てる `[行数, 長さ]` の種類の数。
pub(super) const MAX_SHAPES: usize = 4;

/// 重みと optimizer の状態の、最新の値がある場所。
#[derive(Clone, Copy, PartialEq)]
enum Latest {
    Host,
    Device,
    /// GPU から読み戻せなかった。もう使えない。
    Lost,
}

pub(super) struct Replay {
    ops: Box<dyn BackendOps + Send>,
    trainer: __ReplayTrainer,
    /// 計画を採った形。
    shapes: Vec<[usize; 2]>,
    latest: Latest,
}

/// 融合部品の下ろし方だけを使う。それ以外の計画は遅いので採らない。
fn new_trainer() -> Result<__ReplayTrainer, AutodiffError> {
    __ReplayTrainer::with_lowering(MAX_SHAPES, __ReplayLowering::B)
}

fn step_input<'a>(batch: &Batch<'a>, opt: &AdamW) -> __ReplayStepInput<'a> {
    __ReplayStepInput {
        ids: batch.ids,
        masks: __ReplayMasks::Valid(Some(batch.valid)),
        targets: batch.targets,
        lr: opt.config().lr,
        weight_decay: opt.config().weight_decay,
    }
}

impl Replay {
    /// 再生できない構成を、学習を始める前に断る。
    pub(super) fn check_config(config: &TextCnnConfig) -> Result<(), AutodiffError> {
        if config.dropout == 0.0 {
            return Err(invalid(
                "TextCnn::into_trainer: Metal での学習は dropout が 0 より大きい構成だけに対応する",
            ));
        }
        // Metal の融合カーネルは 8x8 の行列命令で計算する（核の幅は奇数なので、割り切れるかは次元で決まる）。
        if !config.embed_dim.is_multiple_of(8) || !config.channels.is_multiple_of(8) {
            return Err(invalid(format!(
                "TextCnn::into_trainer: Metal での学習は embed_dim と channels が 8 の倍数の構成だけに対応する（実際 {} と {}）",
                config.embed_dim, config.channels
            )));
        }
        Ok(())
    }

    pub(super) fn new(device: Device) -> Result<Self, AutodiffError> {
        Ok(Self {
            ops: crate::resolve_ops(device)?,
            trainer: new_trainer()?,
            shapes: Vec::new(),
            latest: Latest::Host,
        })
    }

    /// 計画があれば 1 step 流して loss を返す。`None` は初めての形で、`params`・`opt` を最新にしてある。
    /// 呼び出し元は通常の計算で 1 step 流し、[`Replay::record`] を呼ぶ。
    pub(super) fn step(
        &mut self,
        batch: &Batch<'_>,
        params: &mut Vec<Tensor<f32>>,
        opt: &mut AdamW,
    ) -> Result<Option<f32>, AutodiffError> {
        let shape = batch.shape();
        if shape[0] < 2 {
            return Err(invalid(
                "TextCnnTrainer: Metal では 1 行だけのバッチを学習できない（2 行以上が必要）",
            ));
        }
        let known = self.shapes.contains(&shape);
        if !known && self.shapes.len() >= MAX_SHAPES {
            return Err(invalid(format!(
                "TextCnnTrainer: Metal で学習できる [行数, 長さ] は {MAX_SHAPES} 種類まで（{shape:?} は {} 種類目）",
                MAX_SHAPES + 1
            )));
        }
        if !known || self.latest != Latest::Device {
            self.pull(params, opt)?;
            return Ok(None);
        }
        let err = match self.trainer.step(&*self.ops, &step_input(batch, opt)) {
            Ok(__ReplayStep::Applied { loss }) => return Ok(Some(loss)),
            // 状態は step の前の値へ戻っている。
            Ok(__ReplayStep::Diverged) => return Err(non_finite()),
            Ok(__ReplayStep::Unsupported(why)) => {
                invalid(format!("TextCnnTrainer: 記録した形を再生できない（{why}）"))
            }
            Err(e) => e,
        };
        // 読み戻せれば次の step は記録からやり直せる。読み戻せなければ `Lost` になる。
        if self.pull(params, opt).is_ok() {
            self.forget()?;
        }
        Err(err)
    }

    /// 通常の計算で進めた 1 step から計画を作り、更新後の値を GPU へ置く。
    pub(super) fn record(&mut self, step: &EagerStep<'_, '_>) -> Result<(), AutodiffError> {
        let leaves: Vec<&Var<'_>> = step.leaves.iter().collect();
        let zero_rows: Vec<_> = step
            .config
            .padding_idx
            .iter()
            .map(|&p| (EMBEDDING_PARAM, p..p + 1))
            .collect();
        let outcome = self.trainer.try_record(
            &*self.ops,
            __RecordArgs {
                params: &leaves,
                loss: step.loss,
                dropout_p: Some(step.config.dropout),
                eager_loss: step.loss_value,
                eager_grads: step.grads,
                post_params: step.updated,
                opt: step.opt,
                input: step_input(step.batch, step.opt),
                zero_rows: &zero_rows,
            },
        )?;
        if let __RecordOutcome::Rejected(why) = outcome {
            return Err(invalid(format!(
                "TextCnnTrainer: この形の学習を Metal で再生できない（{why}。この step は反映していない）"
            )));
        }
        let shape = step.batch.shape();
        if !self.shapes.contains(&shape) {
            self.shapes.push(shape);
        }
        self.latest = Latest::Device;
        Ok(())
    }

    /// 計画と GPU 側の状態を捨てる。最新の値がホストにあるときに呼ぶ。
    pub(super) fn forget(&mut self) -> Result<(), AutodiffError> {
        self.shapes.clear();
        self.trainer = new_trainer()?;
        Ok(())
    }

    /// 最新の値をホストへ読み戻す。ホストが最新なら何もしない。
    pub(super) fn pull(
        &mut self,
        params: &mut Vec<Tensor<f32>>,
        opt: &mut AdamW,
    ) -> Result<(), AutodiffError> {
        match self.latest {
            Latest::Host => Ok(()),
            Latest::Lost => Err(invalid(
                "TextCnnTrainer: 前の GPU の失敗で重みを読み戻せなかったため、もう使えない",
            )),
            Latest::Device => {
                self.latest = Latest::Lost;
                *params = self.trainer.export(&*self.ops, opt)?;
                self.latest = Latest::Host;
                Ok(())
            }
        }
    }

    /// [`Replay::pull`] の後に、同じ値で GPU での続きを始められるようにする。
    /// 失敗したときは計画を捨てる（最新の値はホストに残り、次の step は記録からやり直す）。
    pub(super) fn push(
        &mut self,
        params: &[Tensor<f32>],
        opt: &AdamW,
    ) -> Result<(), AutodiffError> {
        if self.shapes.is_empty() {
            return Ok(());
        }
        if let Err(e) = self.trainer.import(&*self.ops, opt, params) {
            // 計画を残すと、次の呼び出しも同じ書き直しで失敗する。
            self.forget()?;
            return Err(e);
        }
        self.latest = Latest::Device;
        Ok(())
    }
}

#[cfg(test)]
impl Replay {
    /// 試験用。GPU 側の状態がないまま `shape` の計画がある形にする（書き直しが失敗する）。
    pub(super) fn plan_without_state(&mut self, shape: [usize; 2]) {
        self.shapes.push(shape);
    }
}

/// 通常の計算で進めた 1 step の記録。並びはどれも `TextCnn::params` と同じ。
pub(super) struct EagerStep<'a, 't> {
    pub(super) config: &'a TextCnnConfig,
    pub(super) batch: &'a Batch<'a>,
    pub(super) leaves: &'a [Var<'t>],
    pub(super) loss: &'a Var<'t>,
    pub(super) loss_value: f32,
    pub(super) grads: &'a [Tensor<f32>],
    pub(super) updated: &'a [Tensor<f32>],
    pub(super) opt: &'a AdamW,
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
