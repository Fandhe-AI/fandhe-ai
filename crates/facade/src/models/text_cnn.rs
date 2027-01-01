//! 文章分類モデル `TextCnn`（文字・単語の番号列を畳み込みで分類する CNN）。
//!
//! # 構成
//!
//! ```text
//! x      = embedding(ids)                               # [B, T] -> [B, C, T]
//! h_i    = max_t(relu(conv1d_i(x)))  （有効な位置だけ）  # 核ごとに [B, channels]
//! logits = linear(dropout(cat(h_1, h_2, ...)))          # [B, num_classes]
//! ```
//!
//! 演算は `Var` の公開メソッドだけで組む。同じ重みと入力なら、利用者が同じメソッドで手組みした
//! 順伝播と `to_bits` で一致する。設計は `docs/metal-train-step-single-wait-design.md`。

use fandhe_ai_autodiff::nn::{Conv1d, Embedding, Linear};

use crate::{AutodiffError, Device, Tape, Tensor, Var};

use super::train_support::check_model_size;

mod trainer;

pub use trainer::TextCnnTrainer;

/// 畳み込みの枝の数の上限（Metal の再生部品がまとめて扱える数）。
const MAX_BRANCHES: usize = 3;

/// `TextCnn::params` の並びでの埋め込みの位置。
const EMBEDDING_PARAM: usize = 0;

fn invalid(msg: impl Into<String>) -> AutodiffError {
    AutodiffError::InvalidArgument(msg.into())
}

/// [`TextCnn`] の構成値。[`TextCnnConfig::new`] で作り、`with_*` かフィールドへの代入で変える。
///
/// `#[non_exhaustive]`: 項目を後から足せるよう、クレートの外では構造体リテラルで作れない。
/// 足す項目は、`new` の既定がそれまでの動きと同じになるものに限る。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TextCnnConfig {
    /// 番号の種類の数。入力の番号は `0..vocab_size`。
    pub vocab_size: usize,
    /// 埋め込みの次元。
    pub embed_dim: usize,
    /// 枝ごとの出力チャネル数。
    pub channels: usize,
    /// 枝ごとの核の幅。1〜3 個で、どれも奇数（出力の長さを入力と同じにするため）。
    pub kernel_sizes: Vec<usize>,
    /// 分類クラス数。
    pub num_classes: usize,
    /// 学習時の dropout 確率（`0.0` 以上 `1.0` 未満）。
    pub dropout: f32,
    /// 詰め物の番号。この行の埋め込みには勾配を流さず、学習の更新のたびに 0 へ戻す。
    pub padding_idx: Option<usize>,
}

impl TextCnnConfig {
    /// 必須の値から作る。`dropout` は `0.0`、`padding_idx` は `None`（詰め物なし）になる。
    ///
    /// 値はここでは検査せず、[`TextCnn::new`]・[`TextCnn::from_parameters`] が検査する。
    /// Metal で学習するときは [`Self::with_dropout`] で 0 より大きい値が要る。
    pub fn new(
        vocab_size: usize,
        embed_dim: usize,
        channels: usize,
        kernel_sizes: Vec<usize>,
        num_classes: usize,
    ) -> Self {
        Self {
            vocab_size,
            embed_dim,
            channels,
            kernel_sizes,
            num_classes,
            dropout: 0.0,
            padding_idx: None,
        }
    }

    /// 学習時の dropout 確率を設定する。
    pub fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    /// 詰め物の番号を設定する。
    pub fn with_padding_idx(mut self, padding_idx: usize) -> Self {
        self.padding_idx = Some(padding_idx);
        self
    }

    fn validate(&self) -> Result<(), AutodiffError> {
        let dims = [
            self.vocab_size,
            self.embed_dim,
            self.channels,
            self.num_classes,
        ];
        if dims.contains(&0) {
            return Err(invalid(
                "TextCnnConfig: vocab_size・embed_dim・channels・num_classes は 1 以上が必要",
            ));
        }
        if self.kernel_sizes.is_empty() || self.kernel_sizes.len() > MAX_BRANCHES {
            return Err(invalid(format!(
                "TextCnnConfig: kernel_sizes は 1〜{MAX_BRANCHES} 個が必要（実際 {} 個）",
                self.kernel_sizes.len()
            )));
        }
        if let Some(k) = self.kernel_sizes.iter().find(|&&k| k.is_multiple_of(2)) {
            return Err(invalid(format!(
                "TextCnnConfig: kernel_sizes は奇数だけを受ける（実際 {k}）"
            )));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(invalid(format!(
                "TextCnnConfig: dropout は 0.0 以上 1.0 未満が必要（実際 {}）",
                self.dropout
            )));
        }
        if let Some(p) = self.padding_idx.filter(|&p| p >= self.vocab_size) {
            return Err(invalid(format!(
                "TextCnnConfig: padding_idx {p} が 0..{} の外",
                self.vocab_size
            )));
        }
        // 確保より前に総要素数を抑える（桁あふれは飽和させて上限超えにする）。
        let conv = self.kernel_sizes.iter().fold(0usize, |acc, &k| {
            acc.saturating_add(
                self.embed_dim
                    .saturating_mul(k)
                    .saturating_add(1)
                    .saturating_mul(self.channels),
            )
        });
        let head = self
            .channels
            .saturating_mul(self.kernel_sizes.len())
            .saturating_add(1)
            .saturating_mul(self.num_classes);
        let total = self
            .vocab_size
            .saturating_mul(self.embed_dim)
            .saturating_add(conv)
            .saturating_add(head);
        check_model_size("TextCnnConfig", total)
    }

    /// パラメータの名前と形。並びは `TextCnn::params` と同じ。検査済みの構成値で呼ぶ。
    fn param_specs(&self) -> Vec<(String, Vec<usize>)> {
        let mut out = vec![(
            "embedding.weight".to_string(),
            vec![self.vocab_size, self.embed_dim],
        )];
        for (i, &k) in self.kernel_sizes.iter().enumerate() {
            out.push((
                format!("convs.{i}.weight"),
                vec![self.channels, self.embed_dim, k],
            ));
            out.push((format!("convs.{i}.bias"), vec![self.channels]));
        }
        let hidden = self.channels * self.kernel_sizes.len();
        out.push(("fc.weight".to_string(), vec![hidden, self.num_classes]));
        out.push(("fc.bias".to_string(), vec![self.num_classes]));
        out
    }
}

/// 文章分類の CNN。重みだけを持ち、デバイスには結びつかない。
#[derive(Debug)]
pub struct TextCnn {
    config: TextCnnConfig,
    /// 埋め込み、枝ごとの（重み, bias）、最後の全結合の（重み, bias）の順。
    params: Vec<Tensor<f32>>,
}

impl TextCnn {
    /// 乱数で初期化したモデルを作る。`seed` が同じなら同じ重みになる。
    ///
    /// 埋め込みは標準正規分布（詰め物の行は 0）、畳み込みと全結合は `±1/sqrt(fan_in)` の一様分布。
    ///
    /// # Errors
    ///
    /// 構成値が範囲外のとき（`AutodiffError::InvalidArgument`）。
    pub fn new(config: TextCnnConfig, seed: u64) -> Result<Self, AutodiffError> {
        config.validate()?;
        let emb = Embedding::new(
            config.vocab_size,
            config.embed_dim,
            config.padding_idx,
            seed,
        )?;
        let mut params = vec![emb.weight().clone()];
        let missing = || invalid("TextCnn::new: bias が作られていない");
        for (i, &k) in config.kernel_sizes.iter().enumerate() {
            let conv = Conv1d::new(
                config.embed_dim,
                config.channels,
                k,
                1,
                k / 2,
                1,
                1,
                true,
                seed.wrapping_add(1 + i as u64),
            )?;
            params.push(conv.weight().clone());
            params.push(conv.bias().ok_or_else(missing)?.clone());
        }
        let hidden = config.channels * config.kernel_sizes.len();
        let fc = Linear::new(hidden, config.num_classes, true, seed.wrapping_add(100))?;
        params.push(fc.weight().clone());
        params.push(fc.bias().ok_or_else(missing)?.clone());
        Ok(Self { config, params })
    }

    /// 既にある重みから作る。`params` は [`TextCnn::named_parameters`] と同じ並びと形。
    ///
    /// 値はそのまま使う（詰め物の行も 0 にしない。0 に戻るのは学習で最初に更新したとき）。
    ///
    /// # Errors
    ///
    /// 構成値が範囲外のとき、`params` の数か形が構成値と合わないとき（`AutodiffError::InvalidArgument`）。
    pub fn from_parameters(
        config: TextCnnConfig,
        params: Vec<Tensor<f32>>,
    ) -> Result<Self, AutodiffError> {
        config.validate()?;
        let specs = config.param_specs();
        if params.len() != specs.len() {
            return Err(invalid(format!(
                "TextCnn::from_parameters: パラメータは {} 個が必要（実際 {} 個）",
                specs.len(),
                params.len()
            )));
        }
        for ((name, shape), p) in specs.iter().zip(&params) {
            if p.shape() != shape.as_slice() {
                return Err(invalid(format!(
                    "TextCnn::from_parameters: {name} は {shape:?} が必要（実際 {:?}）",
                    p.shape()
                )));
            }
        }
        let params = params.iter().map(Tensor::contiguous).collect();
        Ok(Self { config, params })
    }

    /// 名前つきのパラメータ一覧。`embedding.weight` `[vocab_size, embed_dim]`、枝ごとの
    /// `convs.{i}.weight` `[channels, embed_dim, k]` と `convs.{i}.bias` `[channels]`、
    /// `fc.weight` `[channels * 枝の数, num_classes]`、`fc.bias` `[num_classes]` の順。
    pub fn named_parameters(&self) -> Vec<(String, &Tensor<f32>)> {
        self.config
            .param_specs()
            .into_iter()
            .map(|(name, _)| name)
            .zip(&self.params)
            .collect()
    }

    /// `device` で予測し、logits `[B, num_classes]` を返す。dropout は掛けない。
    ///
    /// `ids` は `[B, T]`、`valid` は `[B, T]`（`true` = 有効）で、`None` は全位置が有効。
    /// 詰め物の位置は `valid` で外す（`padding_idx` だけでは最大値の対象から外れない）。
    ///
    /// # Errors
    ///
    /// デバイスが使えないとき（`AutodiffError::Backend`）、形・番号が範囲外のとき、有効な位置が
    /// ない行があるとき（`AutodiffError::InvalidArgument`）。
    pub fn predict(
        &self,
        device: Device,
        ids: &Tensor<i32>,
        valid: Option<&Tensor<bool>>,
    ) -> Result<Tensor<f32>, AutodiffError> {
        check_ids(&self.config, ids, valid)?;
        let tape: Tape = crate::tape_for(device)?;
        let leaves: Vec<Var<'_>> = self.params.iter().map(|p| tape.var_no_grad(p)).collect();
        read(&forward(&self.config, &leaves, ids, valid, false)?)
    }
}

/// `v` の値を読む。バックエンドの実行失敗は `Err` で返す（`Var::to_tensor` は失敗を NaN や
/// ホスト計算で吸収しうるため使わない）。
fn read(v: &Var<'_>) -> Result<Tensor<f32>, AutodiffError> {
    Ok(crate::tape().transfer(v)?.to_tensor())
}

/// `ids`・`valid` の形と番号の範囲を、計算より前に確かめる。
fn check_ids(
    config: &TextCnnConfig,
    ids: &Tensor<i32>,
    valid: Option<&Tensor<bool>>,
) -> Result<(), AutodiffError> {
    let &[b, t] = ids.shape() else {
        return Err(invalid(format!(
            "TextCnn: ids は [B, T] が必要（実際 {:?}）",
            ids.shape()
        )));
    };
    if b == 0 || t == 0 {
        return Err(invalid(format!("TextCnn: ids が空（{:?}）", ids.shape())));
    }
    if let Some(id) = ids
        .contiguous()
        .host_slice()
        .iter()
        .find(|&&id| usize::try_from(id).map_or(true, |v| v >= config.vocab_size))
    {
        return Err(invalid(format!(
            "TextCnn: 番号 {id} が 0..{} の外",
            config.vocab_size
        )));
    }
    let Some(valid) = valid else { return Ok(()) };
    if valid.shape() != [b, t] {
        return Err(invalid(format!(
            "TextCnn: valid は [{b}, {t}] が必要（実際 {:?}）",
            valid.shape()
        )));
    }
    if valid
        .contiguous()
        .host_slice()
        .chunks_exact(t)
        .any(|row| !row.contains(&true))
    {
        return Err(invalid("TextCnn: 有効な位置が 1 つもない行がある"));
    }
    Ok(())
}

/// 順伝播。`leaves` は `TextCnn::params` と同じ並び。
/// 数が `1 + 2 × 枝の数 + 2` でなければ `AutodiffError::InvalidArgument`。
fn forward<'t>(
    config: &TextCnnConfig,
    leaves: &[Var<'t>],
    ids: &Tensor<i32>,
    valid: Option<&Tensor<bool>>,
    training: bool,
) -> Result<Var<'t>, AutodiffError> {
    let want = 1 + 2 * config.kernel_sizes.len() + 2;
    let (true, [emb, convs @ .., fc_w, fc_b]) = (leaves.len() == want, leaves) else {
        return Err(invalid(format!(
            "TextCnn: パラメータは {want} 個が必要（実際 {} 個）",
            leaves.len()
        )));
    };
    let x = emb.embedding(ids, config.padding_idx)?.transpose(1, 2)?;
    let pooled = config
        .kernel_sizes
        .iter()
        .zip(convs.as_chunks::<2>().0)
        .map(|(&k, [w, b])| x.conv1d_relu_masked_max(w, Some(b), k / 2, valid))
        .collect::<Result<Vec<_>, _>>()?;
    Var::cat(&pooled, 1)?
        .dropout(config.dropout, training)?
        .matmul(fc_w)?
        .add(fc_b)
}

#[cfg(test)]
mod tests;
