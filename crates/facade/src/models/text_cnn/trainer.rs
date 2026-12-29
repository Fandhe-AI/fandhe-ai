//! [`TextCnn`] の学習器。1 step の計算と、更新を採るかどうかの判定を持つ。

use fandhe_ai_autodiff::Reduction;

use crate::optim::{AdamW, OptimizerStateDict};
use crate::{AutodiffError, Device, Tape, Tensor, Var};

use super::{TextCnn, TextCnnConfig, check_ids, forward, invalid, read};

/// [`TextCnn`] を AdamW と平均 cross entropy で学習する。
///
/// 重みと optimizer の状態を持ち、[`TextCnnTrainer::step`] のたびに両方を進める。エラーを返した
/// step は重みにも optimizer にも反映しない（dropout の乱数の消費だけは戻らない）。
pub(crate) struct TextCnnTrainer {
    config: TextCnnConfig,
    device: Device,
    params: Vec<Tensor<f32>>,
    opt: AdamW,
}

impl TextCnn {
    /// `device` で学習する学習器にする。`opt` は状態を読み込んだ続きのものでもよい。
    ///
    /// # Errors
    ///
    /// `device` が CPU でないとき（`AutodiffError::InvalidArgument`）。
    pub(crate) fn into_trainer(
        self,
        device: Device,
        opt: AdamW,
    ) -> Result<TextCnnTrainer, AutodiffError> {
        if device != Device::Cpu {
            return Err(invalid(format!(
                "TextCnn::into_trainer: {device:?} での学習には対応していない"
            )));
        }
        Ok(TextCnnTrainer {
            config: self.config,
            device,
            params: self.params,
            opt,
        })
    }
}

impl TextCnnTrainer {
    /// 1 バッチで重みを 1 回更新し、更新前の重みでの loss を返す。
    ///
    /// `ids` は `[B, T]`、`valid` は `[B, T]`（`true` = 有効。`None` は全位置が有効）、`targets` は
    /// `[B]` のクラス番号。dropout はプロセス全体の乱数（[`crate::manual_seed`]）から引く。
    /// `padding_idx` の行は、更新のたびに 0 へ戻す。
    ///
    /// # Errors
    ///
    /// 形・番号が範囲外のとき、有効な位置がない行があるとき（計算の前に断る）、loss・勾配・更新後の
    /// 重みか optimizer の状態が有限でないとき（以上 `AutodiffError::InvalidArgument`）、
    /// バックエンドが失敗したとき。
    pub(crate) fn step(
        &mut self,
        ids: &Tensor<i32>,
        valid: Option<&Tensor<bool>>,
        targets: &Tensor<i32>,
    ) -> Result<f32, AutodiffError> {
        check_ids(&self.config, ids, valid)?;
        self.check_targets(ids.shape()[0], targets)?;

        let tape: Tape = crate::tape_for(self.device)?;
        let leaves: Vec<Var<'_>> = self.params.iter().map(|p| tape.var(p)).collect();
        let loss = forward(&self.config, &leaves, ids, valid, true)?.cross_entropy_loss(
            targets,
            1,
            Reduction::Mean,
        )?;
        let grads = tape.backward(&loss)?;
        let grads = leaves
            .iter()
            .map(|v| {
                let g = grads.get(v)?;
                g.cloned()
                    .ok_or_else(|| invalid("TextCnnTrainer: 勾配のない重みがある"))
            })
            .collect::<Result<Vec<_>, AutodiffError>>()?;
        let loss_tensor = read(&loss)?;
        if !all_finite(&loss_tensor) || !grads.iter().all(all_finite) {
            return Err(non_finite());
        }

        let before = self.opt.state_dict()?;
        match self.updated(&grads) {
            Ok(params) => self.params = params,
            Err(e) => {
                self.opt.load_state_dict(before)?;
                return Err(e);
            }
        }
        Ok(loss_tensor.host_slice()[0])
    }

    /// 次の step からの学習率を変える。
    ///
    /// # Errors
    ///
    /// `lr` が負か有限でないとき（`AutodiffError::InvalidArgument`）。
    pub(crate) fn set_lr(&mut self, lr: f32) -> Result<(), AutodiffError> {
        self.opt.set_lr(lr)
    }

    /// いまの重みを写したモデルを返す。学習はそのまま続けられる。
    ///
    /// # Errors
    ///
    /// 重みを読み戻せないとき。
    pub(crate) fn snapshot(&mut self) -> Result<TextCnn, AutodiffError> {
        Ok(TextCnn {
            config: self.config.clone(),
            params: self.params.clone(),
        })
    }

    /// optimizer を 1 回進め、更新後の重みを返す。`Err` のとき optimizer は途中まで進んでいることがある。
    fn updated(&mut self, grads: &[Tensor<f32>]) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        let pairs: Vec<_> = self.params.iter().zip(grads).collect();
        let mut params = self.opt.step(&pairs)?;
        if let Some(row) = self.config.padding_idx {
            let dim = self.config.embed_dim;
            let mut emb = params[0].contiguous().host_slice().into_owned();
            emb[row * dim..(row + 1) * dim].fill(0.0);
            params[0] = Tensor::new(emb, &[self.config.vocab_size, dim])?;
        }
        // state_dict の回数・累乗の項は有限な符号で入るので、まとめて調べてよい。
        if !params.iter().all(all_finite) || !self.opt.state_dict()?.values().all(all_finite) {
            return Err(non_finite());
        }
        Ok(params)
    }

    fn check_targets(&self, rows: usize, targets: &Tensor<i32>) -> Result<(), AutodiffError> {
        if targets.shape() != [rows] {
            return Err(invalid(format!(
                "TextCnnTrainer: targets は [{rows}] が必要（実際 {:?}）",
                targets.shape()
            )));
        }
        let classes = self.config.num_classes;
        if let Some(c) = targets
            .contiguous()
            .host_slice()
            .iter()
            .find(|&&c| usize::try_from(c).map_or(true, |v| v >= classes))
        {
            return Err(invalid(format!(
                "TextCnnTrainer: クラス番号 {c} が 0..{classes} の外"
            )));
        }
        Ok(())
    }
}

fn all_finite(t: &Tensor<f32>) -> bool {
    t.contiguous().host_slice().iter().all(|v| v.is_finite())
}

fn non_finite() -> AutodiffError {
    invalid(
        "TextCnnTrainer: loss・勾配・更新後の値のどれかが有限でない（この step は反映していない）",
    )
}

#[cfg(test)]
mod tests;
