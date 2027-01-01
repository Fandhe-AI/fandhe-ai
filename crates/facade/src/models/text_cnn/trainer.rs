//! [`TextCnn`] の学習器。1 step の計算と、更新を採るかどうかの判定を持つ。

use fandhe_ai_autodiff::Reduction;

use crate::optim::{AdamW, OptimizerStateDict};
use crate::{AutodiffError, Device, Tape, Tensor, Var};

use super::{EMBEDDING_PARAM, TextCnn, TextCnnConfig, check_ids, forward, invalid};
use replay::{EagerStep, Replay};

mod replay;

/// [`TextCnn`] を AdamW と平均 cross entropy で学習する。
///
/// 重みと optimizer の状態を持ち、[`TextCnnTrainer::step`] のたびに両方を進める。エラーを返した
/// step は重みにも optimizer にも反映しない（dropout の乱数の消費だけは戻らない）。
///
/// # デバイスごとの流し方
///
/// どちらも、同じ計算を `Var` の公開メソッドで手組みした学習と loss・重みが `to_bits` で一致する。
///
/// - CPU: 毎 step を通常の計算で流す（記録と再生は使わない。CPU では通常の計算のほうが速い）。
/// - Metal: バッチの `[行数, 長さ]` ごとに、最初の 1 step を通常の計算で流して記録し、次からは記録を
///   GPU で再生する。再生できない形は、通常の計算で続けずにエラーで断る。断るのは次のとき。
///   - [`TextCnn::into_trainer`]: dropout が 0、`embed_dim` か `channels` が 8 の倍数でない構成
///   - [`TextCnnTrainer::step`]: 1 行だけのバッチ、5 種類目の `[行数, 長さ]`、再生した loss か勾配が
///     通常の計算と bit 一致しない形
/// - CUDA・ROCm: [`TextCnn::into_trainer`] が断る。
///
/// GPU の状態を持つため、別のスレッドへは渡せない（`Send` ではない）。
///
/// ```compile_fail,E0277
/// fn needs_send<T: Send>() {}
/// needs_send::<fandhe_ai::models::TextCnnTrainer>();
/// ```
pub struct TextCnnTrainer {
    config: TextCnnConfig,
    device: Device,
    /// `replay` が `Some` のとき、最新の値は GPU 側にだけあることがある（[`Replay::pull`] で読み戻す）。
    params: Vec<Tensor<f32>>,
    opt: AdamW,
    replay: Option<Replay>,
}

/// 検査済みの 1 バッチ。
struct Batch<'a> {
    ids: &'a Tensor<i32>,
    valid: &'a Tensor<bool>,
    targets: &'a Tensor<i32>,
}

impl Batch<'_> {
    fn shape(&self) -> [usize; 2] {
        [self.ids.shape()[0], self.ids.shape()[1]]
    }
}

/// `device` が `Device::Metal` か（この種類は macOS にしかない）。
fn is_metal(device: Device) -> bool {
    #[cfg(target_os = "macos")]
    {
        matches!(device, Device::Metal)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = device;
        false
    }
}

impl TextCnn {
    /// `device` で学習する学習器にする。`opt` は状態を読み込んだ続きのものでもよい。
    ///
    /// # Errors
    ///
    /// `device` が CPU でも Metal でもないとき、Metal で再生できない構成のとき（[`TextCnnTrainer`] を参照。
    /// 以上 `AutodiffError::InvalidArgument`）、Metal が使えないとき（`AutodiffError::Backend`）。
    pub fn into_trainer(self, device: Device, opt: AdamW) -> Result<TextCnnTrainer, AutodiffError> {
        let replay = match device {
            Device::Cpu => None,
            d if is_metal(d) => {
                Replay::check_config(&self.config)?;
                Some(Replay::new(d)?)
            }
            // `Device` は `#[non_exhaustive]`。知らない種類も対応外にする。
            _ => {
                return Err(invalid(format!(
                    "TextCnn::into_trainer: {device:?} での学習には対応していない"
                )));
            }
        };
        Ok(TextCnnTrainer {
            config: self.config,
            device,
            params: self.params,
            opt,
            replay,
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
    /// 形・番号が範囲外のとき、有効な位置がない行があるとき、Metal で断る形のとき、loss・勾配・更新後の
    /// 重みか optimizer の状態が有限でないとき（以上 `AutodiffError::InvalidArgument`）、
    /// バックエンドが失敗したとき。GPU の失敗で重みを読み戻せなくなると、以後の呼び出しもエラーになる。
    pub fn step(
        &mut self,
        ids: &Tensor<i32>,
        valid: Option<&Tensor<bool>>,
        targets: &Tensor<i32>,
    ) -> Result<f32, AutodiffError> {
        check_ids(&self.config, ids, valid)?;
        self.check_targets(ids.shape()[0], targets)?;
        // 記録した形のマスクの有無が step ごとに変わらないよう、いつも渡す。
        let all;
        let valid = match valid {
            Some(v) => v,
            None => {
                all = Tensor::new(vec![true; ids.numel()], ids.shape())?;
                &all
            }
        };
        let batch = Batch {
            ids,
            valid,
            targets,
        };
        if let Some(r) = &mut self.replay
            && let Some(loss) = r.step(&batch, &mut self.params, &mut self.opt)?
        {
            return Ok(loss);
        }
        self.eager_step(&batch)
    }

    /// 通常の計算で 1 step 進める。Metal ではその step を記録する。
    fn eager_step(&mut self, batch: &Batch<'_>) -> Result<f32, AutodiffError> {
        let tape: Tape = crate::tape_for(self.device)?;
        let leaves: Vec<Var<'_>> = self.params.iter().map(|p| tape.var(p)).collect();
        let loss = forward(&self.config, &leaves, batch.ids, Some(batch.valid), true)?
            .cross_entropy_loss(batch.targets, 1, Reduction::Mean)?;
        let grads = tape.backward(&loss)?;
        let grads = leaves
            .iter()
            .map(|v| {
                let g = grads.get(v)?;
                g.cloned()
                    .ok_or_else(|| invalid("TextCnnTrainer: 勾配のない重みがある"))
            })
            .collect::<Result<Vec<_>, AutodiffError>>()?;
        // `read` は記録するテープにノードを足すので使わない。読み出しの失敗は NaN になり、下で断る。
        let loss_value = scalar_loss(&loss.to_tensor())?;
        if !loss_value.is_finite() || !grads.iter().all(all_finite) {
            return Err(non_finite());
        }

        let before = self.opt.state_dict()?;
        let next = self.updated(&grads).and_then(|updated| {
            if let Some(r) = &mut self.replay {
                r.record(&EagerStep {
                    config: &self.config,
                    batch,
                    leaves: &leaves,
                    loss: &loss,
                    loss_value,
                    grads: &grads,
                    updated: &updated,
                    opt: &self.opt,
                })?;
            }
            Ok(updated)
        });
        match next {
            Ok(params) => {
                self.params = params;
                Ok(loss_value)
            }
            Err(e) => {
                self.opt.load_state_dict(before)?;
                // 採らなかった更新後の値が GPU 側に残りうる。
                if let Some(r) = &mut self.replay {
                    r.forget()?;
                }
                Err(e)
            }
        }
    }

    /// 次の step からの学習率を変える。
    ///
    /// # Errors
    ///
    /// `lr` が負か有限でないとき（`AutodiffError::InvalidArgument`）。
    pub fn set_lr(&mut self, lr: f32) -> Result<(), AutodiffError> {
        self.opt.set_lr(lr)
    }

    /// いまの重みを写したモデルを返す。学習はそのまま続けられる。
    ///
    /// # Errors
    ///
    /// GPU から重みを読み戻せないとき、読み戻した後に GPU での続きの準備に失敗したとき（このときは
    /// もう一度呼べば重みを取れる）。
    pub fn snapshot(&mut self) -> Result<TextCnn, AutodiffError> {
        if let Some(r) = &mut self.replay {
            r.pull(&mut self.params, &mut self.opt)?;
            r.push(&self.params, &self.opt)?;
        }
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
            let mut emb = params[EMBEDDING_PARAM]
                .contiguous()
                .host_slice()
                .into_owned();
            emb[row * dim..(row + 1) * dim].fill(0.0);
            params[EMBEDDING_PARAM] = Tensor::new(emb, &[self.config.vocab_size, dim])?;
        }
        // state_dict の値のうち、回数と beta の累乗は 0〜65535 の整数 4 語で入るので常に有限。
        // 非有限になりうるのは m と v だけなので、分けずに全部を調べてよい。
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

/// loss の値を取り出す。空なら `Err`。
fn scalar_loss(loss: &Tensor<f32>) -> Result<f32, AutodiffError> {
    loss.host_slice()
        .first()
        .copied()
        .ok_or_else(|| invalid("TextCnnTrainer: loss が空"))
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
