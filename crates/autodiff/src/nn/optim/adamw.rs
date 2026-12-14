//! AdamW（decoupled weight decay。Loshchilov & Hutter, 2019）。
//!
//! `torch.optim.AdamW` の単一テンソル実装（`step_size = lr /
//! bias_correction1`・`denom = sqrt(v) / sqrt(bias_correction2) + eps`
//! の演算順）と同一系列を再現する（イシュー #194・受け入れ条件
//! 「PyTorch AdamW と同一系列の更新値一致テストが green」。
//! `tests/nn_optim_adamw.rs::adamw_matches_pytorch_reference` が
//! `tests/fixtures/adamw-pytorch-reference/` の実測値と突合する）。
//!
//! `nn/optim/mod.rs` の doc が示す通り、`step()` は `(param, grad)` の
//! 参照列を受け取り更新後 `Tensor<f32>` の列を返す。呼び出し元
//! （学習ループ）は `Linear::from_parameters` 等で層を再構築する
//! 既存の不変更新パターン（`tests/nn_train_convergence.rs`）にそのまま
//! 差し込める。

use std::collections::HashMap;

use fandhe_ai_tensor_core::{ShapeError, Tensor};

use crate::error::AutodiffError;
use crate::eval::dense_vec_ref;

/// `torch.optim.AdamW` と同一の既定値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> AdamWConfig {
        AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// パラメータスロット（1 パラメータテンソルに対応）ごとの 1 次
/// （`m`）・2 次（`v`）モーメント推定値。初回 `step()` 呼び出しで
/// 渡された `param` の shape から遅延初期化する（`AdamW::new` の
/// 時点ではパラメータ数・shape を知らないため）。
struct SlotState {
    shape: Vec<usize>,
    m: Vec<f32>,
    v: Vec<f32>,
}

/// AdamW optimizer 本体。ハイパーパラメータ（[`AdamWConfig`]）と、
/// step 数・bias correction 用の `beta^t` 逐次積・スロットごとの
/// モーメント推定値（`SlotState`）を保持する。
pub struct AdamW {
    config: AdamWConfig,
    /// `false` で補正なし（MLX 既定の式）。[`AdamW::with_bias_correction`] だけが変える。
    /// `AdamWConfig` は exhaustive な公開構造体のため、フィールドを足さず本体側に持つ。
    bias_correction: bool,
    step_count: u64,
    // β^t の逐次積を f64 で保持する（PyTorch の Python float は f64）。
    // `beta.powi(t as i32)` の毎 step 再計算だと t が大きい場合に
    // `i32` へのキャストが問題になりうる上、逐次積のほうが PyTorch の
    // `bias_correction1 = 1 - beta1 ** step`（Python の整数べき乗を
    // 都度評価する実装）と丸め挙動が近い（f64 の乗算を step 回
    // 繰り返す点で一致する）。要素演算自体は f32・`f32::mul_add`
    // （FMA 契約。`.claude/rules/coding-rust.md`）で行うが、bias
    // correction 係数のみ f64 で保持し PyTorch の丸め挙動へ寄せる。
    beta1_pow_t: f64,
    beta2_pow_t: f64,
    states: Vec<SlotState>,
}

/// 補正係数 `(bias_correction1, bias_correction2_sqrt)`。補正なしは `(1.0, 1.0)`。
/// ホスト経路と常駐経路（`replay::state`）が共有する唯一の導出式。
pub(crate) fn bias_terms(bias_correction: bool, beta1_pow_t: f64, beta2_pow_t: f64) -> (f64, f32) {
    if bias_correction {
        let bias_correction2 = 1.0 - beta2_pow_t;
        (1.0 - beta1_pow_t, (bias_correction2.sqrt()) as f32)
    } else {
        (1.0, 1.0)
    }
}

/// スロットごとの `(step_size, decay_factor)`（[`bias_terms`] と同じく両経路で共有）。
pub(crate) fn slot_scalars(lr: f32, weight_decay: f32, bias_correction1: f64) -> (f32, f32) {
    (
        (lr as f64 / bias_correction1) as f32,
        1.0 - lr * weight_decay,
    )
}

impl AdamW {
    /// ハイパーパラメータを検証して構築する。`lr`/`weight_decay` は
    /// 有限かつ非負、`beta1`/`beta2` は `[0, 1)`、`eps` は有限かつ正
    /// （0 を許すと `v` が 0 のスロット・step でゼロ除算になるため
    /// `Linear::new` の `in_features == 0` 検証と同様、テンソル生成に
    /// 進む前に構築不可能な引数として弾く。`error.rs` の
    /// `InvalidArgument` doc 参照）。
    pub fn new(config: AdamWConfig) -> Result<AdamW, AutodiffError> {
        if !(config.lr.is_finite() && config.lr >= 0.0) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::new: lr must be finite and >= 0.0, got {}",
                config.lr
            )));
        }
        if !(config.beta1.is_finite() && (0.0..1.0).contains(&config.beta1)) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::new: beta1 must be in [0.0, 1.0), got {}",
                config.beta1
            )));
        }
        if !(config.beta2.is_finite() && (0.0..1.0).contains(&config.beta2)) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::new: beta2 must be in [0.0, 1.0), got {}",
                config.beta2
            )));
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::new: eps must be finite and > 0.0, got {}",
                config.eps
            )));
        }
        if !(config.weight_decay.is_finite() && config.weight_decay >= 0.0) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::new: weight_decay must be finite and >= 0.0, got {}",
                config.weight_decay
            )));
        }
        Ok(AdamW {
            config,
            bias_correction: true,
            step_count: 0,
            beta1_pow_t: 1.0,
            beta2_pow_t: 1.0,
            states: Vec::new(),
        })
    }

    pub fn config(&self) -> &AdamWConfig {
        &self.config
    }

    /// 補正の有無（再生の構造キー用。公開面には出さない）。
    pub(crate) fn bias_correction(&self) -> bool {
        self.bias_correction
    }

    /// 補正（bias correction）の有無を切り替えた AdamW を返す（ビルダー。イシュー #4703）。
    ///
    /// `true`（[`AdamW::new`] の既定）は torch 式の補正で、従来と bit 一致。`false` は MLX の
    /// `bias_correction=False` と同じ更新式（`lr * m / (sqrt(v) + eps)`）。後者でも m・v の更新は
    /// FMA 契約（`f32::mul_add`）のため MLX と bit 一致はしない。`AdamWConfig` は
    /// 変更せず（既存の構造体リテラルを壊さない）、host 版 `AdamW` 限定の設定である。
    /// state_dict の形式は補正の有無で変わらない。
    pub fn with_bias_correction(mut self, bias_correction: bool) -> Self {
        self.bias_correction = bias_correction;
        self
    }

    /// 学習率のみを書き換える（LR scheduler 連携用。イシュー #1763・
    /// 親 #1618）。`beta1`／`beta2`／`eps`／`weight_decay` は不変の
    /// まま保つ（`AdamWConfig { lr, ..self.config }`）。
    ///
    /// PyTorch の `param_group["lr"] = new_lr` と同じ意味論——
    /// `step_count`／`beta*_pow_t`／`m`／`v`（bias correction・
    /// モーメント推定値）には一切触れない（状態をリセットしない。
    /// 次の `step()` から新しい `lr` が適用される）。
    ///
    /// # Errors
    ///
    /// `new_lr` が非有限または負値の場合は
    /// `AutodiffError::InvalidArgument`（[`AdamW::new`] の `lr` 検査と
    /// 同一基準。fail-closed）。検証失敗時は `self.config` を変更しない。
    pub fn set_lr(&mut self, new_lr: f32) -> Result<(), AutodiffError> {
        if !(new_lr.is_finite() && new_lr >= 0.0) {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::set_lr: lr must be finite and >= 0.0, got {new_lr}"
            )));
        }
        self.config.lr = new_lr;
        Ok(())
    }

    /// 実行済み `step()` 回数（bias correction の `t`）。
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// `params_and_grads` と同順で更新後の `Tensor<f32>` を返す。
    ///
    /// 初回呼び出しでスロット数・各スロットの shape を確定し
    /// （`param.shape()` から `m`/`v` を 0 初期化する）、2 回目以降は
    /// スロット数・shape の一致を検査する（呼び出し元がパラメータ集合を
    /// step 間で変えるのは大抵バグであり、`Linear::from_parameters` が
    /// 外部由来パラメータの shape を検証するのと同じ理由で、ここでも
    /// 黙って状態を破棄・再初期化せずエラーにする。`.claude/rules/
    /// security.md` A03）。grad が存在しないパラメータ（PyTorch の
    /// `grad=None` 相当）は呼び出し元がそもそも本メソッドへ渡さない
    /// 契約とする（本メソッドは常に全スロットを更新する）。
    pub fn step(
        &mut self,
        params_and_grads: &[(&Tensor<f32>, &Tensor<f32>)],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        // 既定 config の `lr`／`weight_decay` を全スロットへ一様に適用
        // する `SlotHparams` 列を組んで委譲する（イシュー #2173。
        // `step_with_slot_hparams` doc「`step()` との bit 一致契約」
        // 参照）。
        let hparams = vec![
            super::SlotHparams {
                lr: self.config.lr,
                weight_decay: self.config.weight_decay,
            };
            params_and_grads.len()
        ];
        self.step_with_slot_hparams(params_and_grads, &hparams)
    }

    /// [`AdamW::step`] の実装本体（イシュー #2173。param groups 対応の
    /// ため `lr`／`weight_decay` をスロット単位の [`super::SlotHparams`]
    /// として受け取る形へ抽出した）。`hparams[i]` はスロット `i`
    /// （`params_and_grads[i]`）へ適用する `lr`／`weight_decay`。
    ///
    /// **`step()` との bit 一致契約**: `hparams` の全要素が
    /// `self.config.lr`／`self.config.weight_decay` と等しいとき
    /// （＝ [`AdamW::step`] からの呼び出し、または
    /// [`super::ParamGroupStep::step_with_groups`] を空グループ列で
    /// 呼んだとき）、本メソッドの出力は [`AdamW::step`] 単体の出力と
    /// bit 完全一致する（式の形・演算順を変えていないため）。
    ///
    /// `beta1`／`beta2`／`eps`（bias correction を含む）はグループで
    /// 上書きしない共有ハイパーパラメータのまま（モジュール doc
    /// 「追加しないもの」節）。
    pub(crate) fn step_with_slot_hparams(
        &mut self,
        params_and_grads: &[(&Tensor<f32>, &Tensor<f32>)],
        hparams: &[super::SlotHparams],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        if hparams.len() != params_and_grads.len() {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::step_with_slot_hparams: hparams.len() ({}) != params_and_grads.len() ({})",
                hparams.len(),
                params_and_grads.len()
            )));
        }

        // `load_state_dict` は
        // `step_count` の値域を検査せず、`step()` の到達可能な全域（`0..=
        // u64::MAX`）をそのまま受理する（overflow 判定は本 `checked_add` に
        // 一元化。`state_dict.rs` モジュール冒頭 doc「符号化」節）。この判定を
        // `self.states` の遅延初期化より前に確定させ、Err 時に状態（`self.
        // states`・`step_count`）が一切変化しないアトミック性を保証する
        // （states 初期化を先に行うと、初回 step かつ step_count が
        // u64::MAX のとき空スロットが書き込まれたまま Err を返してしまう）。
        let next_step_count = self.step_count.checked_add(1).ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "AdamW::step: step_count overflow: too many step() calls (or a restored step_count too \
                 close to u64::MAX) for this optimizer to advance further"
                    .to_string(),
            )
        })?;

        if self.states.is_empty() && !params_and_grads.is_empty() {
            self.states = params_and_grads
                .iter()
                .map(|(param, _)| SlotState {
                    shape: param.shape().to_vec(),
                    m: vec![0.0f32; param.numel()],
                    v: vec![0.0f32; param.numel()],
                })
                .collect();
        }

        if params_and_grads.len() != self.states.len() {
            return Err(AutodiffError::InvalidArgument(format!(
                "AdamW::step: slot count changed across calls (expected {}, got {}); \
                 AdamW state (m/v) is keyed by call-order slot index and cannot be \
                 resized after the first step()",
                self.states.len(),
                params_and_grads.len()
            )));
        }

        // 副作用（step_count・beta*_pow_t・m/v の更新）を一切加えない
        // 検証専用フェーズ。全スロットの shape を先に確認しきってから
        // 状態変更フェーズへ進む（形状エラー発生時に
        // step_count・bias-correction・m/v が部分更新のまま残ると、
        // 後続の成功する step が誤った t を適用し破損した状態から
        // 学習してしまうため。検証と状態変更を分離して防ぐ）。
        for (slot, (param, grad)) in self.states.iter().zip(params_and_grads.iter()) {
            if param.shape() != slot.shape.as_slice() {
                return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                    lhs: param.shape().to_vec(),
                    rhs: slot.shape.clone(),
                }));
            }
            if grad.shape() != param.shape() {
                return Err(AutodiffError::Shape(ShapeError::ShapeMismatch {
                    lhs: grad.shape().to_vec(),
                    rhs: param.shape().to_vec(),
                }));
            }
        }

        self.step_count = next_step_count;
        self.beta1_pow_t *= self.config.beta1 as f64;
        self.beta2_pow_t *= self.config.beta2 as f64;
        // 補正 OFF でも `beta*_pow_t` は進める（state_dict 形式を変えないため）。
        let (bias_correction1, bias_correction2_sqrt) =
            bias_terms(self.bias_correction, self.beta1_pow_t, self.beta2_pow_t);

        let mut out = Vec::with_capacity(params_and_grads.len());
        for ((slot, (param, grad)), hp) in self
            .states
            .iter_mut()
            .zip(params_and_grads.iter())
            .zip(hparams.iter())
        {
            // スロット単位の `lr`／`weight_decay`（既定グループでは
            // `self.config.lr`／`self.config.weight_decay` と同値になり、
            // 元の `step()` が外側で 1 回だけ計算していた値と同じ結果
            // になる。イシュー #2173）。
            let (step_size, decay_factor) = slot_scalars(hp.lr, hp.weight_decay, bias_correction1);

            // `param`/`grad` は読み取り専用の走査のみ（m/v・new_param は
            // 別バッファへ積む）なので、contiguous 入力に対する
            // `slice.to_vec()` コピーが不要な `dense_vec_ref`
            // （`Cow<[f32]>`）を使う（イシュー #1026・`eval.rs::
            // dense_vec_ref` doc、`optim/sgd.rs::Sgd::step` と同じ変更）。
            let param_data = dense_vec_ref(param);
            let grad_data = dense_vec_ref(grad);
            let mut new_param = Vec::with_capacity(param_data.len());

            for i in 0..param_data.len() {
                let g = grad_data[i];
                // decoupled weight decay（Loshchilov & Hutter, 2019）:
                // 勾配へ加算せず（L2 正則化ではない）、パラメータへ直接
                // 乗算で適用する。PyTorch AdamW と同じ演算順（更新式
                // 全体より前）で行う。
                let p_decayed = param_data[i] * decay_factor;

                let m = f32::mul_add(self.config.beta1, slot.m[i], (1.0 - self.config.beta1) * g);
                let v = f32::mul_add(
                    self.config.beta2,
                    slot.v[i],
                    (1.0 - self.config.beta2) * g * g,
                );
                slot.m[i] = m;
                slot.v[i] = v;

                let denom = v.sqrt() / bias_correction2_sqrt + self.config.eps;
                new_param.push(p_decayed - step_size * m / denom);
            }

            out.push(Tensor::new(new_param, &slot.shape)?);
        }

        Ok(out)
    }
}

/// [`super::OptimizerStateDict`]（イシュー #2174。`state_dict` モジュール
/// 冒頭 doc「キー配置」節）。`kind = "adamw"`・バッファ名 `m`／`v`・
/// `beta1_pow_t`／`beta2_pow_t` あり・`mu_product` なし。検証本体は
/// `super::state_dict::decode_state_dict` へ委譲する薄い shim。
impl super::OptimizerStateDict for AdamW {
    fn state_dict(&self) -> Result<HashMap<String, Tensor<f32>>, AutodiffError> {
        let mut out = HashMap::with_capacity(5 + self.states.len() * 2);
        out.insert(
            super::state_dict::marker_key("adamw"),
            Tensor::new(vec![super::state_dict::FORMAT_VERSION], &[1])?,
        );
        out.insert(
            super::state_dict::STEP_COUNT_KEY.to_string(),
            super::state_dict::encode_u16x4_tensor(self.step_count)?,
        );
        out.insert(
            super::state_dict::NUM_SLOTS_KEY.to_string(),
            super::state_dict::encode_u16x4_tensor(self.states.len() as u64)?,
        );
        out.insert(
            super::state_dict::BETA1_POW_T_KEY.to_string(),
            super::state_dict::encode_f64_tensor(self.beta1_pow_t)?,
        );
        out.insert(
            super::state_dict::BETA2_POW_T_KEY.to_string(),
            super::state_dict::encode_f64_tensor(self.beta2_pow_t)?,
        );
        for (i, slot) in self.states.iter().enumerate() {
            out.insert(
                super::state_dict::slot_key(i, "m"),
                Tensor::new(slot.m.clone(), &slot.shape)?,
            );
            out.insert(
                super::state_dict::slot_key(i, "v"),
                Tensor::new(slot.v.clone(), &slot.shape)?,
            );
        }
        Ok(out)
    }

    fn load_state_dict(
        &mut self,
        state: HashMap<String, Tensor<f32>>,
    ) -> Result<(), AutodiffError> {
        let decoded =
            super::state_dict::decode_state_dict("adamw", &state, &["m", "v"], true, true, false)?;
        let states = decoded
            .slots
            .into_iter()
            .map(|(shape, mut buffers)| {
                let m = buffers.remove("m").unwrap_or_default();
                let v = buffers.remove("v").unwrap_or_default();
                SlotState { shape, m, v }
            })
            .collect();
        // ここまでの検証（`decode_state_dict`）を全件通過した後にのみ
        // 自身のフィールドを一括代入する（途中で `Err` の場合 `self` は
        // 一切変わらない。`state_dict` モジュール冒頭 doc「検証順」節）。
        self.step_count = decoded.step_count;
        self.beta1_pow_t = decoded.beta1_pow_t.unwrap_or(1.0);
        self.beta2_pow_t = decoded.beta2_pow_t.unwrap_or(1.0);
        self.states = states;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
        Tensor::new(data, shape).expect("test fixture: shape とデータ長は事前に一致させている")
    }

    #[test]
    fn rejects_negative_lr() {
        let cfg = AdamWConfig {
            lr: -1.0,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            AdamW::new(cfg),
            Err(AutodiffError::InvalidArgument(_))
        ));
    }

    #[test]
    fn rejects_beta_out_of_range() {
        let cfg = AdamWConfig {
            beta1: 1.0,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            AdamW::new(cfg),
            Err(AutodiffError::InvalidArgument(_))
        ));
        let cfg = AdamWConfig {
            beta2: -0.1,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            AdamW::new(cfg),
            Err(AutodiffError::InvalidArgument(_))
        ));
    }

    #[test]
    fn rejects_non_positive_eps() {
        let cfg = AdamWConfig {
            eps: 0.0,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            AdamW::new(cfg),
            Err(AutodiffError::InvalidArgument(_))
        ));
    }

    #[test]
    fn rejects_nan_hyperparameter() {
        let cfg = AdamWConfig {
            weight_decay: f32::NAN,
            ..AdamWConfig::default()
        };
        assert!(matches!(
            AdamW::new(cfg),
            Err(AutodiffError::InvalidArgument(_))
        ));
    }

    #[test]
    fn rejects_param_grad_shape_mismatch() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        let param = t(vec![1.0, 2.0], &[2]);
        let grad = t(vec![1.0, 2.0, 3.0], &[3]);
        let result = opt.step(&[(&param, &grad)]);
        assert!(matches!(result, Err(AutodiffError::Shape(_))));
    }

    #[test]
    fn rejects_slot_count_change_after_first_step() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        let param = t(vec![1.0], &[1]);
        let grad = t(vec![0.1], &[1]);
        opt.step(&[(&param, &grad)]).unwrap();
        // 2 回目に空スロット列を渡すとスロット数不一致でエラーになる。
        let result = opt.step(&[]);
        assert!(matches!(result, Err(AutodiffError::InvalidArgument(_))));
    }

    /// 回帰テスト: 形状エラーで `step` が失敗した場合、
    /// `step_count`／`beta*_pow_t`／`m`／`v` のいずれも部分更新されず
    /// 呼び出し前の状態のまま残ることを確認する（状態変更前に全形状
    /// 検証を完了させる。crates/autodiff/src/nn/optim/adamw.rs 内の
    /// 検証専用フェーズのコメント参照）。
    #[test]
    fn state_not_mutated_after_failed_step() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        let param1 = t(vec![1.0, 2.0], &[2]);
        let grad1 = t(vec![0.1, 0.1], &[2]);
        opt.step(&[(&param1, &grad1)]).unwrap();
        let step_count_before = opt.step_count();

        // 2 回目呼び出しで shape 不一致を発生させる（grad の shape が
        // param と一致しない）。
        let param2 = t(vec![1.0, 2.0], &[2]);
        let bad_grad = t(vec![0.1, 0.1, 0.1], &[3]);
        let result = opt.step(&[(&param2, &bad_grad)]);
        assert!(matches!(result, Err(AutodiffError::Shape(_))));
        assert_eq!(
            opt.step_count(),
            step_count_before,
            "shape エラー発生時に step_count が進んではならない"
        );

        // 状態が破損していないことを、同じ入力で 3 回目 step() を
        // 呼んだ結果が「shape エラーが起きなかった場合の 2 回目の
        // step()」と一致することで間接的に確認する。
        let mut opt_ref = AdamW::new(AdamWConfig::default()).unwrap();
        opt_ref.step(&[(&param1, &grad1)]).unwrap();
        let param3 = t(vec![1.0, 2.0], &[2]);
        let grad3 = t(vec![0.1, 0.1], &[2]);
        let out_after_failed = opt.step(&[(&param3, &grad3)]).unwrap();
        let out_ref = opt_ref.step(&[(&param3, &grad3)]).unwrap();
        assert_eq!(
            crate::eval::dense_vec(&out_after_failed[0]),
            crate::eval::dense_vec(&out_ref[0])
        );
    }

    #[test]
    fn rejects_slot_shape_change_after_first_step() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        let param1 = t(vec![1.0, 2.0], &[2]);
        let grad1 = t(vec![0.1, 0.1], &[2]);
        opt.step(&[(&param1, &grad1)]).unwrap();

        let param2 = t(vec![1.0, 2.0, 3.0], &[3]);
        let grad2 = t(vec![0.1, 0.1, 0.1], &[3]);
        let result = opt.step(&[(&param2, &grad2)]);
        assert!(matches!(result, Err(AutodiffError::Shape(_))));
    }

    /// 回帰検査:
    /// `state_dict` からの復元で `step_count` が `u64::MAX` 近傍に
    /// なった状態を模し、2 回目の `step()` で `self.step_count += 1`
    /// の素朴な加算がオーバーフロー panic しないこと（`checked_add`
    /// により型付きエラーへ落ちること）を固定する。`load_state_dict`
    /// は `step_count` の値域を検査しないため、overflow 判定は本テスト
    /// が固定する `step()` 側の `checked_add` にのみ依存する。
    #[test]
    fn step_returns_typed_error_instead_of_panicking_on_step_count_overflow() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        opt.step_count = u64::MAX - 1;
        let param = t(vec![1.0, 2.0], &[2]);
        let grad = t(vec![0.1, 0.1], &[2]);

        // 1 回目: `step_count` が `u64::MAX - 1` → `u64::MAX` へ進み成功
        // する。
        assert!(opt.step(&[(&param, &grad)]).is_ok());
        assert_eq!(opt.step_count(), u64::MAX);

        // 2 回目: `step_count` が既に `u64::MAX` のため素朴な `+= 1` なら
        // panic する。`checked_add` により panic せず型付きエラーを
        // 返すことを確認する。
        let result = opt.step(&[(&param, &grad)]);
        assert!(matches!(result, Err(AutodiffError::InvalidArgument(_))));
    }

    /// decoupled 性の直接確認: 勾配が常に 0 のとき `m`/`v` は 0 のまま
    /// 保たれ、パラメータは `p *= (1 - lr * weight_decay)` のみで
    /// 更新される（Adam 由来の適応的スケーリング項が寄与しないため、
    /// 減衰が「勾配に混ぜた L2 正則化」ではないことを固定する）。
    #[test]
    fn decoupled_weight_decay_without_grad() {
        let cfg = AdamWConfig {
            lr: 0.1,
            weight_decay: 0.2,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(cfg).unwrap();
        let mut param = t(vec![1.0, -2.0], &[2]);
        let grad = t(vec![0.0, 0.0], &[2]);

        let decay_factor = 1.0 - cfg.lr * cfg.weight_decay;
        for _ in 0..5 {
            let out = opt.step(&[(&param, &grad)]).unwrap();
            let expected: Vec<f32> = (0..param.numel())
                .map(|i| param.get(&[i]).unwrap() * decay_factor)
                .collect();
            let actual: Vec<f32> = (0..out[0].numel())
                .map(|i| out[0].get(&[i]).unwrap())
                .collect();
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert!(
                    (a - e).abs() < 1e-6,
                    "decoupled weight decay の期待値と不一致: {a} vs {e}"
                );
            }
            param = out.into_iter().next().unwrap();
        }
    }

    /// `weight_decay = 0` のとき decay 項が完全に消えること（乗算係数が
    /// 厳密に 1.0 になる）を確認する。
    #[test]
    fn weight_decay_zero_reduces_to_adam() {
        let cfg = AdamWConfig {
            weight_decay: 0.0,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(cfg).unwrap();
        let param = t(vec![1.0], &[1]);
        let grad = t(vec![0.0], &[1]);
        let out = opt.step(&[(&param, &grad)]).unwrap();
        // grad=0 なら m=v=0 のままなので update 項も 0 になり、
        // decay=0 のパラメータは不変のはず。
        assert_eq!(out[0].get(&[0]).unwrap(), 1.0);
    }

    /// t=1 の bias correction 込み閉形式との一致を固定する
    /// （`bias_correction1 = 1 - beta1`・`bias_correction2 = 1 - beta2`
    /// のため、`m = (1-beta1)*g`・`v = (1-beta2)*g^2` から
    /// `step_size = lr/(1-beta1)`・`denom = sqrt(v)/sqrt(1-beta2) + eps`
    /// が閉形式で計算できる）。
    #[test]
    fn first_step_matches_closed_form() {
        let cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        };
        let mut opt = AdamW::new(cfg).unwrap();
        let p0 = 0.5f32;
        let g0 = 0.3f32;
        let param = t(vec![p0], &[1]);
        let grad = t(vec![g0], &[1]);
        let out = opt.step(&[(&param, &grad)]).unwrap();

        let m = (1.0 - cfg.beta1) * g0;
        let v = (1.0 - cfg.beta2) * g0 * g0;
        let bc1 = 1.0 - cfg.beta1 as f64;
        let bc2 = 1.0 - cfg.beta2 as f64;
        let step_size = (cfg.lr as f64 / bc1) as f32;
        let denom = v.sqrt() / (bc2.sqrt() as f32) + cfg.eps;
        let expected = p0 - step_size * m / denom;

        let actual = out[0].get(&[0]).unwrap();
        assert!(
            (actual - expected).abs() < 1e-6,
            "閉形式との不一致: actual={actual} expected={expected}"
        );
    }

    // =====================================================================
    // set_lr（イシュー #1763。LR scheduler 結線用 API）
    // =====================================================================

    #[test]
    fn set_lr_updates_config_lr_and_keeps_other_fields() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        opt.set_lr(0.01).unwrap();
        let cfg = opt.config();
        assert_eq!(cfg.lr, 0.01);
        assert_eq!(cfg.beta1, AdamWConfig::default().beta1);
        assert_eq!(cfg.beta2, AdamWConfig::default().beta2);
        assert_eq!(cfg.weight_decay, AdamWConfig::default().weight_decay);
    }

    #[test]
    fn set_lr_rejects_negative_and_non_finite() {
        let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
        for bad in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = opt.set_lr(bad).unwrap_err();
            assert!(matches!(err, AutodiffError::InvalidArgument(_)));
            assert_eq!(opt.config().lr, AdamWConfig::default().lr);
        }
    }

    #[test]
    fn set_lr_does_not_reset_step_count_or_moments() {
        let cfg = AdamWConfig {
            lr: 0.05,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(cfg).unwrap();
        let param = t(vec![0.5], &[1]);
        let grad = t(vec![0.3], &[1]);
        opt.step(&[(&param, &grad)]).unwrap();
        assert_eq!(opt.step_count(), 1);

        opt.set_lr(0.01).unwrap();
        // step_count は set_lr の影響を受けない（moment/バイアス補正の
        // 状態はリセットされない）。
        assert_eq!(opt.step_count(), 1);
    }

    // =====================================================================
    // bias_correction（補正を切る設定）
    // =====================================================================

    fn off(cfg: AdamWConfig) -> AdamW {
        AdamW::new(cfg).unwrap().with_bias_correction(false)
    }

    fn run(mut opt: AdamW, steps: usize) -> Vec<u32> {
        let mut p = t(vec![0.5, -1.0, 2.0], &[3]);
        for s in 0..steps {
            let g = t(vec![0.3 + 0.01 * s as f32, -0.2, 0.05 * s as f32], &[3]);
            p = opt.step(&[(&p, &g)]).unwrap().remove(0);
        }
        (0..3).map(|i| p.get(&[i]).unwrap().to_bits()).collect()
    }

    #[test]
    fn default_has_bias_correction_and_explicit_true_is_identical() {
        let new = || AdamW::new(AdamWConfig::default()).unwrap();
        assert_eq!(run(new(), 20), run(new().with_bias_correction(true), 20));
        assert_ne!(run(new(), 1), run(off(AdamWConfig::default()), 1));
    }

    /// MLX `Adam(bias_correction=False)` の式を独立に再実装した参照（実 MLX の実行値ではない）。
    /// m・v の FMA だけ異なるため統一複合判定で突合する。
    #[test]
    fn without_bias_correction_matches_mlx_formula_reimpl() {
        for (lr, wd) in [(1e-3f32, 0.0f32), (1e-2, 0.01), (1e-3, 0.1)] {
            let cfg = AdamWConfig {
                lr,
                weight_decay: wd,
                ..AdamWConfig::default()
            };
            let (b1, b2, eps) = (cfg.beta1, cfg.beta2, cfg.eps);
            let mut opt = off(cfg);
            let mut p = t(vec![0.5, -1.0, 2.0, 0.0], &[4]);
            let mut rp = [0.5f32, -1.0, 2.0, 0.0];
            let (mut m, mut v) = ([0.0f32; 4], [0.0f32; 4]);
            for s in 0..40 {
                let g: Vec<f32> = (0..4)
                    .map(|i| ((s * 7 + i * 3) % 11) as f32 * 0.05 - 0.25)
                    .collect();
                p = opt.step(&[(&p, &t(g.clone(), &[4]))]).unwrap().remove(0);
                for i in 0..4 {
                    rp[i] *= 1.0 - lr * wd;
                    m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                    v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                    rp[i] -= lr * m[i] / (v[i].sqrt() + eps);
                    let a = p.get(&[i]).unwrap();
                    let d = (a - rp[i]).abs();
                    assert!(
                        d < 1e-5 || d / rp[i].abs().max(f32::MIN_POSITIVE) < 1e-3,
                        "lr={lr} wd={wd} step={s} i={i}: {a} vs {}",
                        rp[i]
                    );
                }
            }
        }
    }

    #[test]
    fn first_step_without_bias_correction_matches_closed_form() {
        let cfg = AdamWConfig {
            weight_decay: 0.0,
            ..AdamWConfig::default()
        };
        let mut opt = off(cfg);
        let (p0, g0) = (0.5f32, 0.3f32);
        let out = opt
            .step(&[(&t(vec![p0], &[1]), &t(vec![g0], &[1]))])
            .unwrap();
        let m = (1.0 - cfg.beta1) * g0;
        let v = (1.0 - cfg.beta2) * g0 * g0;
        let expected = p0 - cfg.lr * m / (v.sqrt() + cfg.eps);
        assert!((out[0].get(&[0]).unwrap() - expected).abs() < 1e-7);
    }

    #[test]
    fn state_dict_resume_without_bias_correction_is_bit_identical() {
        use super::super::OptimizerStateDict;
        let g = |s: usize| t(vec![0.3 + 0.01 * s as f32, -0.2], &[2]);
        let mut a = off(AdamWConfig::default());
        let mut pa = t(vec![1.0, 2.0], &[2]);
        for s in 0..3 {
            pa = a.step(&[(&pa, &g(s))]).unwrap().remove(0);
        }
        let mut b = off(AdamWConfig::default());
        b.load_state_dict(a.state_dict().unwrap()).unwrap();
        let mut pb = pa.clone();
        for s in 3..6 {
            pa = a.step(&[(&pa, &g(s))]).unwrap().remove(0);
            pb = b.step(&[(&pb, &g(s))]).unwrap().remove(0);
        }
        for i in 0..2 {
            assert_eq!(
                pa.get(&[i]).unwrap().to_bits(),
                pb.get(&[i]).unwrap().to_bits()
            );
        }
    }
}
