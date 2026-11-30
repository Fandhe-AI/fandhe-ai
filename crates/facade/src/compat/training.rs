//! Keras 風 `compile()`／`fit()`／`evaluate()` 最小版（イシュー #1761・
//! 親 #1618・`docs/compat-api-scope.md` §1.2「Keras 風 `Sequential` の層
//! 追加と `compile()`／`fit()`／`evaluate()`／callbacks の最小版」行）。
//!
//! `Sequential::bind → forward → loss → backward → trainable_grads →
//! optimizer.step → apply_parameters` という定型（`sequential.rs`
//! モジュール doc の doctest・`tests/compat_sequential_train.rs`）を
//! `compile`／`fit`／`evaluate` の 3 メソッドへ畳み込む。**新規
//! `Op`／`BackendOps` メソッド／VJP／カーネルは一切追加しない**——
//! 既存公開 API（`Sequential::bind` 等・[`crate::optim`] の
//! optimizer・[`crate::data::DataLoader`]・`Var::mse_loss`／
//! `cross_entropy_loss`）の合成のみで実装する（REQ-9「薄いラッパーに
//! 徹する」）。
//!
//! callbacks（`EarlyStopping`／`ModelCheckpoint`／LR スケジューラ連携）・
//! `validation_data` は [`Sequential::fit_with_callbacks`]（イシュー
//! #1763・親 #1618・`super::callbacks`）で実装済み。[`Sequential::fit`]
//! は引き続き既存契約のまま（`fit_with_callbacks(x, y, config, None,
//! &mut [])` への委譲）。分類 metrics（accuracy・precision・recall・
//! F1・confusion matrix）は [`Sequential::fit_with_metrics`]（イシュー
//! #2072・親 #2059・`super::metrics`）で実装済み。`DataLoader` を直接
//! 受ける `fit` 入口は対象外のまま（`docs/compat-callbacks-design.md`
//! §8 参照）。
//!
//! `PrefetchDataLoader` で学習バッチを先読みする入口 [`Sequential::fit_with_prefetch`]
//! （イシュー #2605・親 #2603）は [`Sequential::fit_with_metrics`] と bit 一致する
//! 追加入口で、他の入口との合成は提供しない。
//!
//! **カスタム学習 step フック（イシュー #2184・親 #2131・#2568）について**:
//! [`Sequential::run_fit`] の既定バッチ処理を丸ごと差し替える内部
//! フック（`CustomStepHook`）を、公開入口
//! [`Sequential::fit_with_train_step`]（Keras `Model.train_step()` 相当。
//! 公開型は [`TrainStepFn`]／[`TrainStepOptimizer`]／[`TrainStepOutput`]）
//! として facade へ公開済み（`docs/compat-train-step-hook-decision.md`
//! §8.1 の確定形）。既存 3 入口（[`Sequential::fit`]／
//! [`Sequential::fit_with_callbacks`]／[`Sequential::fit_with_metrics`]）は
//! いずれもフック `None` で `Sequential::run_fit` へ委譲するため挙動は
//! 変わらない。

use super::progress::{StderrLineWriter, emit_epoch_line, format_epoch_line};

// イシュー #4376: `fit_on` 系の GPU 学習ループ本体。
mod fit_on_loop;
use crate::optim::{
    Adadelta, AdadeltaConfig, Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, AdamWConfig, Adamax,
    AdamaxConfig, GradScaler, GradScalerConfig, Lamb, LambConfig, LbfgsConfig, NAdam, NAdamConfig,
    RAdam, RAdamConfig, RmsProp, RmsPropConfig, Sgd, SgdConfig,
};
use crate::{AutodiffError, Tensor};
use fandhe_ai_autodiff::Reduction;
use fit_on_loop::FitOnHooks;
use std::io::Write;
use std::time::Instant;
// 非 `pub` の use のみ（`loss_ops` モジュール自体は facade へ公開しない。
// `LossOpsHoldDoctestGuard` の保留を維持。#2509。`Var::l1_loss` は #2538 で
// 委譲メソッドとして公開済みだが、本ファイルは自由関数呼び出しのまま）。
use fandhe_ai_autodiff::loss_ops::l1_loss;
// `Lbfgs` は #2502 で `crate::optim` から公開済み（同一型）。本ファイルの
// `OptimizerState::Lbfgs` は内部クレートの型を直接 import して保持する
// （非 `pub use`。再エクスポートは `optim.rs` が担う）。
use fandhe_ai_autodiff::nn::optim::Lbfgs;
// param groups（#2553）: `step_with_groups` を `OptimizerState::step_grouped` から呼ぶための
// 非 `pub` の import（再エクスポートは `optim.rs`。facade 内で `fn step_with_groups` は宣言しない）。
use fandhe_ai_autodiff::nn::optim::{ParamGroup, ParamGroupStep as _};
// イシュー #2372: `save_model`／`load_model` が optimizer 内部状態と GradScaler の
// 状態を往復させるための内部専用 import（`pub use` にしない。`grad_scaler_from_state`
// が facade 公開面へ出ないことは `tests/api_surface.rs` のガードが固定する。
// `OptimizerStateDict` は #2556 で `optim.rs` から公開済みで、本 import はそれとは別の
// 内部利用）。
use fandhe_ai_autodiff::nn::optim::OptimizerStateDict;
use fandhe_ai_autodiff::nn::optim::amp::grad_scaler_from_state;
use fandhe_ai_tensor_core::Element;
use fandhe_ai_tensor_core::ScalarDType;
use fandhe_ai_tensor_core::data::{
    DataLoader, DataLoaderConfig, Dataset, PrefetchConfig, PrefetchDataLoader, RandomSampler,
    SequentialSampler, TensorDataset,
};
use std::collections::HashMap;

use super::callbacks::Callback;
use super::metrics::{ConfusionAccumulator, Metrics, MetricsResult};

use super::sequential::Sequential;
use super::sequential::fit_on_nodes;
use super::sequential::fit_on_precheck::{
    DeviceFitCaps, FitOnInputShapes, FitOnLayerPlan, FitOnRoute, check_memory_ops, device_fit_caps,
};
use super::sequential::fit_on_report::FitOnFindings;
use fandhe_ai_autodiff::optim::resident_train_chain::chain_sgd_uses_velocity;
use fandhe_ai_tensor_core::{BackendError, Device};

/// `fit` 系の共有本体 `fit_with_callbacks_named_path_to` が走る経路（非公開）。
/// 既存の 6 入口は `Host`（CPU の Tape 経路）、`fit_on` 系は `Device`（GPU 固有の静的事前検査 E1 を
/// 検証群の直後に差し込む。イシュー #4375）。
#[derive(Debug, Clone, Copy)]
enum FitPath {
    Host,
    Device(Device),
}

/// `compile_with_amp()` の低精度 forward dtype 指定（イシュー #1961・
/// 親 #1958。`docs/autodiff-low-precision-linear-design.md` §7「facade
/// 統合（#1961）」）。
///
/// **facade ローカルに閉じる理由**: `fandhe_ai_tensor_core::ScalarDType`
/// 自体は #1939（`docs/compat-api-scope.md` §5 経路 2 承認）で
/// `crate::ScalarDType` として facade 再エクスポート済みだが、
/// `compile_with_amp` が受理する dtype は F16／Bf16 の 2 種のみに限る
/// （`ScalarDType` は `#[non_exhaustive]` で他 variant にも将来拡張
/// されうる）ため、本 enum は受理集合をこの 2 種へ型で狭める facade
/// 専用の薄い写像として維持する（`to_scalar_dtype` が内部でのみ
/// 変換する）。`AmpDType` 自体を `ScalarDType` へ置換する統合は本
/// 変更のスコープ外（イシュー #1939 実装記録参照）。`#[non_exhaustive]`
/// は `ScalarDType` 自体のバリアント追加余地に追従するため。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmpDType {
    /// IEEE 754 半精度（仮数 10bit）。
    F16,
    /// bfloat16（仮数 7bit・指数幅は f32 と同一）。
    Bf16,
}

impl AmpDType {
    fn to_scalar_dtype(self) -> ScalarDType {
        match self {
            AmpDType::F16 => ScalarDType::F16,
            AmpDType::Bf16 => ScalarDType::Bf16,
        }
    }
}

/// [`Sequential::compile_with_amp`] の構成（イシュー #1961）。
///
/// `compute_dtype`（[`AmpDType`]。`Linear` 層 forward の低精度化）と
/// `grad_scaler`（[`GradScalerConfig`]。損失スケーリングのハイパー
/// パラメータ）を束ねる。両者は独立の機構——`compute_dtype` は
/// forward 経路（`linear_forward_low_precision`。backward は常に f32）、
/// `grad_scaler` は backward 後の勾配スケーリング（`GradScaler`）——
/// であり、本 struct は `fit` へ渡す前にこれらをまとめて検証・保持する
/// ための単なる入れ物（新規数値ロジックなし）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmpConfig {
    compute_dtype: AmpDType,
    grad_scaler: GradScalerConfig,
}

impl AmpConfig {
    /// `grad_scaler` は [`GradScalerConfig::default`]（PyTorch
    /// `torch.cuda.amp.GradScaler` の既定と同一値）で初期化する。
    pub fn new(compute_dtype: AmpDType) -> Self {
        AmpConfig {
            compute_dtype,
            grad_scaler: GradScalerConfig::default(),
        }
    }

    /// `grad_scaler` を明示的に差し替える（ビルダー）。
    pub fn grad_scaler(mut self, config: GradScalerConfig) -> Self {
        self.grad_scaler = config;
        self
    }
}

/// [`Compiled`] が AMP 有効時のみ保持する状態（`dtype` は `compile_with_amp`
/// 呼び出し時点で固定・`scaler` は `fit` 呼び出しをまたいで継続する
/// `GradScaler` 本体）。`GradScaler` は `Debug` を実装しないため
/// [`OptimizerState`] と同様に手書き `Debug` を用意する。
pub(super) struct AmpState {
    dtype: ScalarDType,
    /// `dtype` の元になった facade 公開型。`save_model` が manifest の
    /// `amp.dtype`（`f16`／`bf16` の allowlist）へ書くために保持する
    /// （`ScalarDType` は `#[non_exhaustive]` で逆写像が全域でないため）。
    amp_dtype: AmpDType,
    /// `GradScaler` は config の getter を持たない（公開面を広げないため
    /// autodiff へ足さない）ので、構築時の [`GradScalerConfig`] をここへ記録する
    /// （`save_model` の manifest `amp.grad_scaler_config`。イシュー #2372）。
    grad_scaler_config: GradScalerConfig,
    scaler: GradScaler,
}

impl std::fmt::Debug for AmpState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmpState")
            .field("dtype", &self.dtype)
            .field("scale", &self.scaler.scale())
            .finish()
    }
}

/// `compile()` の `loss` 引数（`Reduction::Mean` 固定の 9 種。`#[non_exhaustive]`
/// のため後続の損失追加が既存呼び出し元の非網羅的 `match` を破壊しない）。
///
/// target の dtype は `Mse`・`L1`・`Bce`・`BceWithLogits`・`KlDiv`・`Huber`・
/// `SmoothL1` が `Tensor<f32>`、`CrossEntropy`・`Nll` が `Tensor<i32>`
/// （クラス添字）。不整合は fit／evaluate 時に `InvalidArgument` で拒否する。
/// パラメータ付き損失は固定値（`Huber` の delta・`SmoothL1` の beta は 1.0、
/// `KlDiv` は `log_target = false`）で、可変化は本 enum の範囲外。
///
/// 縮約は [`Reduction::Mean`](crate::nn::loss::Reduction::Mean) 固定で、選べない。`Var` の損失
/// メソッドや `nn::loss` の構造体で縮約を選ぶときは [`crate::nn::loss::Reduction`]
/// （`use fandhe_ai::nn::loss::Reduction;`）を import する。
///
/// 決定記録は `docs/facade-compile-loss-variants-decision.md`（イシュー #2509）。
///
/// # 例
///
/// ```
/// use fandhe_ai::compat::{Loss, Optimizer, Sequential};
/// use fandhe_ai::optim::SgdConfig;
///
/// let model = Sequential::new()
///     .add_linear(2, 1, 0)
///     .unwrap()
///     .add_sigmoid()
///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Bce)
///     .unwrap();
/// let _ = model;
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// [`crate::Var::mse_loss`]（`Reduction::Mean`）。`target` は
    /// `Tensor<f32>`（`pred` と同 shape）。
    Mse,
    /// [`crate::Var::cross_entropy_loss`]（`class_dim = 1`・
    /// `Reduction::Mean`）。`logits` は `[N, C]`・`target` は
    /// `Tensor<i32>` `[N]`（クラス添字）。
    CrossEntropy,
    /// 平均絶対誤差（内部クレートの `loss_ops::l1_loss`・`Reduction::Mean`）。
    /// `target` は `Tensor<f32>`（`pred` と同 shape）。
    L1,
    /// [`crate::Var::bce_loss`]（`Reduction::Mean`）。`pred` は `[0, 1]` の
    /// 確率・`target` は `Tensor<f32>`（同 shape）。範囲外は型付きエラー。
    Bce,
    /// [`crate::Var::bce_with_logits_loss`]（`Reduction::Mean`）。`pred` は
    /// logits・`target` は `Tensor<f32>`（同 shape）。
    BceWithLogits,
    /// [`crate::Var::nll_loss`]（`class_dim = 1`・`Reduction::Mean`）。`pred` は
    /// `[N, C]` の log 確率・`target` は `Tensor<i32>` `[N]`（クラス添字）。
    Nll,
    /// [`crate::Var::kl_div_loss`]（`log_target = false`・`Reduction::Mean`）。
    /// `pred` は log 確率・`target` は確率の `Tensor<f32>`（同 shape）。
    KlDiv,
    /// [`crate::Var::huber_loss`]（`delta = 1.0`・`Reduction::Mean`）。
    /// `target` は `Tensor<f32>`（同 shape）。
    Huber,
    /// [`crate::Var::smooth_l1_loss`]（`beta = 1.0`・`Reduction::Mean`）。
    /// `target` は `Tensor<f32>`（同 shape）。
    SmoothL1,
}

/// `compile()` の `optimizer` 引数（既存 [`crate::optim`] の
/// `*Config` 型を保持する variant のみ。ハイパーパラメータ検証は
/// `compile()` 内で各 `*::new` へ委譲する）。
///
/// **`RmsProp`／`Adagrad`／`Lamb`（イシュー #2170・親 #2131）の LR
/// スケジューラ非対応について**: [`crate::optim::RmsProp`]／
/// [`crate::optim::Adagrad`]／[`crate::optim::Lamb`] は（`Sgd`／
/// `AdamW`／`Adam` と異なり）`set_lr` を持たない値型のため、これら 3
/// variant を compile した状態で [`super::callbacks::Callback::LrSchedule`]
/// を含む `callbacks` を渡すと [`Sequential::fit_with_callbacks`] は
/// `InvalidArgument` を返す（`OptimizerState::set_lr` doc 参照）。
/// `set_lr` の追加は facade 公開面の拡張のためユーザー承認事項であり
/// 本イシューのスコープ外（`docs/compat-api-scope.md` §1.3 参照）。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    Sgd(SgdConfig),
    AdamW(AdamWConfig),
    Adam(AdamConfig),
    /// RMSprop（イシュー #1743・親 #1610。`docs/compat-api-scope.md`
    /// §1.3）。LR スケジューラ非対応（本 enum doc 参照）。
    RmsProp(RmsPropConfig),
    /// Adagrad（イシュー #1743・親 #1610）。LR スケジューラ非対応
    /// （本 enum doc 参照）。
    Adagrad(AdagradConfig),
    /// LAMB（layer-wise adaptive、イシュー #1744・親 #1610）。LR
    /// スケジューラ非対応（本 enum doc 参照）。
    Lamb(LambConfig),
    /// L-BFGS（closure・strong Wolfe line search。イシュー #2197・親
    /// #2172。2026-09-27 所有者承認〈#2172 コメント〉で本 variant・
    /// `LbfgsConfig` の facade 再エクスポート・`compile()`/`fit()` 統合を
    /// 実装した）。
    ///
    /// 他 6 者と異なり、`fandhe_ai_autodiff::nn::optim::Lbfgs` は
    /// 「パラメータ列 → `(損失, 勾配列)`」を返す closure を内部で複数回
    /// 評価する形（1 step あたり勾配評価 1 回を前提とする既存 optimizer
    /// とは API 形状が異なる。`lbfgs.rs` モジュール doc 参照）。
    /// `Sequential::run_fit`（内部専用。facade 公開 API ではない）は
    /// この variant のみ既定バッチ処理（`forward → backward →
    /// optimizer.step`）を迂回し、専用ヘルパー `lbfgs_batch_step` へ
    /// 分岐する（本ファイル「L-BFGS（closure 駆動 optimizer）」節参照）。
    ///
    /// **非対応の組み合わせ（いずれも fail-closed に `InvalidArgument`）**:
    /// [`Sequential::compile_with_amp`]（AMP。損失スケーリングが closure
    /// 複数回評価と両立しないため）・`FitConfig` の `accumulate_steps >
    /// 1`（勾配累積のウィンドウ処理が closure ベースの outer step と
    /// 意味的に合わないため）・カスタム学習 step フック（フックは
    /// `&Sequential`〈不変参照〉しか受け取らないため、trial パラメータを
    /// 書き込む closure を内部で駆動できない）。`Callback::LrSchedule`
    /// は [`Lbfgs::set_lr`] へ委譲できるため対応する。`OptimizerStateDict`
    /// （#2304）・param groups（#2173）は facade 側がいずれも別途保留中
    /// のため、本 variant 固有の追加対応は不要（保留解除時に横断対応
    /// する）。
    ///
    /// **line search**: `Lbfgs`／`LbfgsLineSearch` は #2502 で facade
    /// （`crate::optim`）から公開済みのため、`LbfgsConfig::line_search` に
    /// `LbfgsLineSearch::StrongWolfe` を指定できる（既定は固定ステップの
    /// `LbfgsLineSearch::None`。`crate::optim` モジュール doc「L-BFGS」節）。
    Lbfgs(LbfgsConfig),
    /// Adadelta（Zeiler 2012。`torch.optim.Adadelta` 相当。イシュー #3839・
    /// 設計 #3757。承認 #3769）。`LrSchedule`・param groups・AMP・EMA/SWA と
    /// 併用できる（`set_lr` あり）。
    Adadelta(AdadeltaConfig),
    /// Adamax（Kingma & Ba 2015 §7.1。`torch.optim.Adamax` 相当。イシュー
    /// #3839・設計 #3757。承認 #3769）。`LrSchedule`・param groups・AMP と
    /// 併用できる。
    ///
    /// ```
    /// use fandhe_ai::compat::{Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::AdamaxConfig;
    /// let mut model = Sequential::new();
    /// model.compile(Optimizer::Adamax(AdamaxConfig::default()), Loss::Mse)?;
    /// # Ok::<(), fandhe_ai::AutodiffError>(())
    /// ```
    Adamax(AdamaxConfig),
    /// NAdam（Dozat 2016。`torch.optim.NAdam` 相当。イシュー #3840・設計
    /// #3757。承認 #3769）。`LrSchedule`・param groups・AMP と併用できる。
    /// param groups は `decoupled_weight_decay` を group で上書きしない
    /// （group の `weight_decay` は config のフラグが決める意味で適用される）。
    ///
    /// ```
    /// use fandhe_ai::compat::{Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::NAdamConfig;
    /// let mut model = Sequential::new();
    /// model.compile(Optimizer::NAdam(NAdamConfig::default()), Loss::Mse)?;
    /// # Ok::<(), fandhe_ai::AutodiffError>(())
    /// ```
    NAdam(NAdamConfig),
    /// RAdam（Liu et al. 2019/2020。`torch.optim.RAdam` 相当。イシュー
    /// #3840・設計 #3757。承認 #3769）。`LrSchedule`・param groups・AMP と
    /// 併用できる。`decoupled_weight_decay` の扱いは [`Optimizer::NAdam`] と同じ。
    RAdam(RAdamConfig),
}

/// `fit` の進捗表示の水準（イシュー #4408・親 #4399。承認: #4401
/// <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>。
/// `docs/compat-permute-mean-pool-fit-verbose-decision.md` §12）。
/// [`FitConfig::verbose`] で指定する。
///
/// ```
/// use fandhe_ai::compat::Verbosity;
///
/// assert_eq!(Verbosity::default(), Verbosity::Silent);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Verbosity {
    /// 何も表示しない（既定。既存の `fit` の挙動と戻り値を変えない）。
    #[default]
    Silent,
    /// 各 epoch の末（validation の後・epoch 末 callbacks の前）に 1 行を標準エラー
    /// 出力へ表示する。
    Epoch,
}

/// `fit()` の構成（Keras `fit(epochs=, batch_size=, shuffle=)` の
/// サブセット）。
///
/// **`shuffle` の既定値（`false`）について**: Keras `fit` の既定
/// `shuffle=True` とは異なり、[`fandhe_ai_tensor_core::data::
/// DataLoaderConfig::new`] と同じ「既定でサンプル順序のシャッフルにグローバル RNG
/// を消費しない」側へ揃えた（Dropout など学習時に乱数を使う層は別で、`shuffle = false`
/// でも消費する）（`docs/compat-fit-evaluate-design.md` 参照）。Keras
/// 相当にしたい呼び出し元は [`Self::shuffle`]`(true)` を明示する。
///
/// # 既定値（`FitConfig::default()`）
///
/// イシュー #4352（承認 #4350。`docs/facade-handson-usability-decision.md` §4）。
/// `FitConfig::default() == FitConfig::new(1, 32)` で、各項目は次のとおり。
///
/// - `epochs = 1`
/// - `batch_size = 32`（Keras `fit` の既定に揃えた）
/// - `shuffle = false`（Keras の `True` とは異なる。上の「`shuffle` の既定値」節）
/// - `drop_last = false`
/// - `accumulate_steps = 1`
/// - `validation_split` は未指定（自動分割なし）
///
/// フィールドは非公開のため、構造体更新構文（`FitConfig { shuffle: true, ..Default::default() }`）
/// は下流クレートからは書けない。ビルダーの連鎖で組み立てる。
///
/// - `verbose = Verbosity::Silent`（進捗を表示しない。[`FitConfig::verbose`]）
///
/// ```
/// use fandhe_ai::compat::FitConfig;
///
/// let cfg = FitConfig::default().epochs(10).batch_size(64);
/// assert_eq!(cfg, FitConfig::new(10, 64));
/// assert_ne!(cfg, FitConfig::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitConfig {
    pub(super) epochs: usize,
    pub(super) batch_size: usize,
    pub(super) shuffle: bool,
    pub(super) drop_last: bool,
    /// 勾配累積のウィンドウ幅（イシュー #2180・親 #2131）。既定 `1`
    /// （既存挙動と bit 完全一致。R3）。`1` より大きい場合、
    /// [`Sequential::run_fit`] は `accumulate_steps` 回の backward ごとに
    /// 1 回だけ `optimizer.step` → `apply_parameters` を行う（PyTorch の
    /// `.grad +=` に相当する f32 逐次和で累積。正規化〈N で割る処理〉は
    /// 行わない——大バッチ相当にしたい呼び出し元は学習率を `1/N` にする
    /// 必要がある）。
    ///
    /// [`Self::accumulate_steps`] で設定する（イシュー #2508 で公開。
    /// フィールド自体は非公開のまま。`Copy + Eq` も維持）。
    pub(super) accumulate_steps: u32,
    /// 学習データ末尾の自動検証分割の割合（Keras `fit(validation_split=)`。
    /// イシュー #2564）。`f32::to_bits` で保持して `Copy + Eq` derive を維持する
    /// （`f32` は `Eq` を持たないため。`docs/compat-fit-sample-weighting-decision.md`
    /// §11.1）。`None` は分割指定なし。範囲検査は fit 呼び出し時
    /// （[`Sequential::fit_with_weights`] doc）。
    pub(super) validation_split_bits: Option<u32>,
    /// epoch ごとの進捗表示の水準（イシュー #4408。既定 `Silent`）。
    /// [`Self::verbose`] で設定する。
    pub(super) verbose: Verbosity,
}

impl FitConfig {
    /// `epochs`（学習を繰り返す回数）・`batch_size`（[`Sequential::fit`] へ
    /// 渡す `x`／`y` を分割する 1 バッチあたりのサンプル数）を指定して
    /// 構築する（Keras `fit(epochs=, batch_size=)` 相当）。
    ///
    /// `epochs`／`batch_size` の既定は [`Default`] を参照（`1`／`32`）。
    ///
    /// 既定値: [`Self::shuffle`] は `false`（型ドキュメント冒頭の
    /// 「`shuffle` の既定値」節を参照）・[`Self::drop_last`] も `false`
    /// （末尾の端数バッチも切り捨てずに使う）・[`Self::accumulate_steps`] は
    /// `1`（勾配累積なし）。
    ///
    /// `epochs == 0`／`batch_size == 0` はここでは検査しない
    /// （両者とも `usize` の有効値であり、この時点では「不正な引数」
    /// ではなく「呼び出し方によっては無意味な設定」であるため）。
    /// 実際の検査は [`Sequential::fit`] 呼び出し時に行う: `epochs == 0` は
    /// `AutodiffError::InvalidArgument` を即座に返し、`batch_size == 0`
    /// は [`fandhe_ai_tensor_core::data::DataLoaderConfig::new`] 経由で
    /// 検査され同様に `InvalidArgument` へマッピングされる。
    pub fn new(epochs: usize, batch_size: usize) -> Self {
        FitConfig {
            epochs,
            batch_size,
            shuffle: false,
            drop_last: false,
            accumulate_steps: 1,
            validation_split_bits: None,
            verbose: Verbosity::Silent,
        }
    }

    /// 進捗表示の水準を設定する（ビルダー。イシュー #4408。既定 [`Verbosity::Silent`]）。
    ///
    /// [`Verbosity::Epoch`] では各 epoch の末に次の 1 行を **標準エラー出力**へ書く
    /// （`Sequential` の fit 6 入口と `FunctionalModel::fit` が対象）。
    ///
    /// ```text
    /// Epoch 1/3 - 0.012s - loss: 0.5 - lr: 0.1 - val_loss: 0.6 - val_accuracy: 0.8
    /// ```
    ///
    /// - 列の集合と順序は `CsvLogger` と同じ（`loss`・`lr`、validation があれば
    ///   `val_loss` と指定した metrics の `val_*`）。値は `f32::to_string()`。
    ///   進捗行に出る metrics はスカラー指標（accuracy・precision・recall・f1）だけで、
    ///   [`Metrics::ConfusionMatrix`] は `History::val_metrics` には記録されるが
    ///   進捗行には出ない。
    /// - 所要時間はその epoch の開始から進捗行の組み立て直前までの実時間（累積ではない）。validation がある場合はその時間を含み、検証データなしの fit でも表示される。
    /// - 書き込みエラーは無視し、`fit` を失敗させない。
    /// - 学習結果（`History`・パラメータ・乱数消費）は `Silent` と変わらない。
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Verbosity};
    ///
    /// assert_ne!(
    ///     FitConfig::default().verbose(Verbosity::Epoch),
    ///     FitConfig::default()
    /// );
    /// assert_eq!(
    ///     FitConfig::new(1, 32).verbose(Verbosity::Silent),
    ///     FitConfig::new(1, 32)
    /// );
    /// ```
    pub fn verbose(mut self, level: Verbosity) -> Self {
        self.verbose = level;
        self
    }

    /// `epochs`（学習を繰り返す回数）を設定する（ビルダー。イシュー #4352）。
    /// `0` はここでは検査せず、[`Sequential::fit`] 呼び出し時に
    /// `AutodiffError::InvalidArgument` で拒否される（[`Self::new`] と同じ方針）。
    ///
    /// ```
    /// use fandhe_ai::compat::FitConfig;
    ///
    /// let cfg = FitConfig::default().epochs(10);
    /// assert_eq!(cfg, FitConfig::new(10, 32));
    /// assert_ne!(cfg, FitConfig::default());
    /// ```
    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// `batch_size`（1 バッチあたりのサンプル数）を設定する（ビルダー。イシュー #4352）。
    /// `0` はここでは検査せず、[`Sequential::fit`] 呼び出し時に
    /// `AutodiffError::InvalidArgument` で拒否される（[`Self::new`] と同じ方針）。
    ///
    /// ```
    /// use fandhe_ai::compat::FitConfig;
    ///
    /// let cfg = FitConfig::default().batch_size(64);
    /// assert_eq!(cfg, FitConfig::new(1, 64));
    /// assert_ne!(cfg, FitConfig::default());
    /// ```
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// `true` で各 epoch 開始前にサンプル順をシャッフルする
    /// （[`fandhe_ai_tensor_core::data::DataLoaderConfig::shuffle`] への
    /// 委譲。グローバル RNG〈[`crate::manual_seed`]〉を消費する）。
    pub fn shuffle(mut self, on: bool) -> Self {
        self.shuffle = on;
        self
    }

    /// `true` で `batch_size` に満たない末尾バッチを切り捨てる
    /// （[`fandhe_ai_tensor_core::data::DataLoaderConfig::drop_last`]
    /// への委譲）。
    pub fn drop_last(mut self, on: bool) -> Self {
        self.drop_last = on;
        self
    }

    /// 勾配累積のウィンドウ幅を `n` にする（PyTorch の gradient
    /// accumulation〈`.grad +=`〉相当。イシュー #2508 で公開。#2180 の
    /// 実装を `docs/compat-grad-accumulation-decision.md` §5 の承認形で
    /// 公開した追加 API）。
    ///
    /// `n` 回の backward ごとに 1 回だけ `optimizer.step` を呼ぶ。epoch 末の
    /// 端数ウィンドウ（`n` に満たないマイクロステップ）も flush する。
    /// 正規化〈`N` で割る処理〉は行わないため、大バッチ相当にしたい場合は
    /// 呼び出し元が学習率を `1/N` にする（等価になるのは SGD〈momentum
    /// なし〉で各ウィンドウのサイズがそろう場合に限る。決定記録 §3）。
    ///
    /// 既定は `1` で、既存の `fit` と bit 完全一致する。`n > 1` では optimizer へ渡す
    /// 累積勾配（累積境界・epoch 末の端数 flush）に NaN／±inf があると、重みなしの `fit`
    /// 系でも更新前に `InvalidArgument` を返す（f32 加算の overflow がパラメータや
    /// optimizer 状態を黙って汚染するのを防ぐ。イシュー #2855）。`n == 0` はここでは
    /// 検査せず（[`Self::new`] の `epochs == 0` と同じ方針）、
    /// [`Sequential::fit`] 呼び出し時に `AutodiffError::InvalidArgument` を
    /// 返す。`n > 1` は AMP（`compile_with_amp`）・`Optimizer::Lbfgs`・
    /// カスタム step フックとの併用を fail-closed で
    /// `InvalidArgument` として拒否する。
    ///
    /// ```
    /// use fandhe_ai::compat::FitConfig;
    ///
    /// let cfg = FitConfig::new(10, 32).accumulate_steps(4);
    /// assert_ne!(cfg, FitConfig::new(10, 32));
    /// assert_eq!(FitConfig::new(10, 32).accumulate_steps(1), FitConfig::new(10, 32));
    /// ```
    pub fn accumulate_steps(mut self, n: u32) -> Self {
        self.accumulate_steps = n;
        self
    }

    /// 学習データ末尾の割合 `fraction` を検証データとして自動分割する
    /// （Keras `fit(validation_split=)` 相当。イシュー #2564。
    /// `docs/compat-fit-sample-weighting-decision.md` §11.1）。
    ///
    /// シャッフルの前に `split_at = floor(N × (1 − fraction))` を求め、先頭
    /// `split_at` 件を学習・末尾を検証に使う（`x`／`y` の第 0 軸の分割。
    /// `sample_weight` も同位置で切り、学習側にだけ使う）。`fraction` の
    /// 範囲検査は [`Self::new`] の `epochs == 0` や [`Self::accumulate_steps`]
    /// の `n == 0` と同じ方針で fit 呼び出し時に行い、非有限・負値・`1` 以上・
    /// 分割後の学習側／検証側が 0 件になる値・明示 `validation` との併用は
    /// `AutodiffError::InvalidArgument` で拒否する（学習側・検証側の両方に少なくとも 1 件
    /// 必要で、例えば N = 1・`fraction = 0.25` は学習側が 0 件になり拒否）。`0.0`（`-0.0` を
    /// 含む）は明示 `validation` との併用検査より先に処理され、自動分割を無効にするだけで、
    /// 明示 `validation` と併用しても拒否されない（拒否は非ゼロの有効な分割率との併用のみ）。
    ///
    /// 内部表現は `f32::to_bits` のため、`Eq` はビット比較になる:
    /// `validation_split(0.0)` は未指定の [`Self::new`] と等しくなく、
    /// `+0.0` と `-0.0` も別値（挙動はどちらも分割なし）。損失・optimizer に
    /// 依存しないデータ分割のため、全ての fit 入口で同じ意味で働く。
    ///
    /// ```
    /// use fandhe_ai::compat::FitConfig;
    ///
    /// let cfg = FitConfig::new(10, 32).validation_split(0.2);
    /// assert_ne!(cfg, FitConfig::new(10, 32));
    /// assert_eq!(cfg, FitConfig::new(10, 32).validation_split(0.2));
    /// assert_ne!(FitConfig::new(10, 32).validation_split(0.0), FitConfig::new(10, 32));
    /// ```
    pub fn validation_split(mut self, fraction: f32) -> Self {
        self.validation_split_bits = Some(fraction.to_bits());
        self
    }
}

/// `FitConfig::new(1, 32)` へ委譲する既定値（イシュー #4352・承認 #4350）。
/// `#[derive(Default)]` にしないのは、0／0 が fit で拒否される値だから。
/// 委譲にしておくと `new` に足したフィールドの既定が自動で引き継がれる。
///
/// ```
/// use fandhe_ai::compat::FitConfig;
///
/// assert_eq!(FitConfig::default(), FitConfig::new(1, 32));
/// ```
impl Default for FitConfig {
    fn default() -> Self {
        Self::new(1, 32)
    }
}

#[cfg(test)]
mod fit_verbose_tests;

// イシュー #4375: `fit_on` 系の公開入口を通すテスト。
#[cfg(test)]
mod fit_on_tests_4375;
#[cfg(test)]
mod fit_on_validation_split_tests_4420;

// イシュー #4639: E1 の静的な未対応をまとめて報告する（複数箇所・対応表の案内）。
#[cfg(test)]
mod fit_on_report_tests_4639;

// イシュー #4376: `fit_on` 系の学習ループ（epoch ループ・転送の計数・E2・学習率）のテスト。
#[cfg(test)]
mod fit_on_loop_tests_4376;

// イシュー #4377: `fit_on` 系の callbacks・スナップショット・検証の評価経路のテスト。
#[cfg(test)]
mod fit_on_callbacks_tests_4377;

// イシュー #4378: `fit_on` 系を同一デバイスの Tape 参照・CPU の `fit` と比べるテスト（実機は `#[ignore]`）。
#[cfg(test)]
mod fit_on_parity_tests_4378;

// イシュー #4495: LayerNorm・Embedding・MHA の E1 解除（CPU）の結合テスト。
#[cfg(test)]
mod fit_on_seq_layers_tests_4495;

// イシュー #4536: MHA と Linear・LayerNorm・Embedding・Flatten の混在モデルの E1 解除（CPU）の結合テスト。
#[cfg(test)]
mod fit_on_mha_mix_tests_4536;

// イシュー #4494: CNN 層（Conv2d・MaxPool2d・Flatten）の E1 を CPU で解除した `fit_on` のテスト。
#[cfg(test)]
mod fit_on_cnn_tests_4494;

// イシュー #4510: Embedding・LayerNorm・MHA の E1 を CUDA で解除した `fit_on` の実機結合テスト（`#[ignore]`）。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(test, not(target_os = "macos")))]
mod fit_on_cuda_seq_tests_4510;

// イシュー #4498: TransformerEncoderLayer（Mean を含まない構成）の E1 を CPU で解除した `fit_on` のテスト。
#[cfg(test)]
mod fit_on_transformer_encoder_tests_4498;

// イシュー #4499: Mean（系列軸の平均）を含む構成（ハンズオン形）の E1 を CPU で解除した `fit_on` のテスト。
#[cfg(test)]
mod fit_on_mean_tests_4499;

// イシュー #4523: CNN・Transformer の GPU fit parity の集約テスト（実機は `#[ignore]`）。
#[cfg(test)]
mod fit_on_parity_tests_4523;

// イシュー #4622: GPU fit の step ごとの loss 読み出し時間の記録テスト（記録専用。実機は `#[ignore]`）。
#[cfg(test)]
mod fit_on_d2h_timing_tests_4622;

#[cfg(test)]
mod fit_config_default_tests {
    use super::{FitConfig, Verbosity};

    fn lit(
        epochs: usize,
        batch_size: usize,
        shuffle: bool,
        drop_last: bool,
        accumulate_steps: u32,
        bits: Option<u32>,
    ) -> FitConfig {
        FitConfig {
            epochs,
            batch_size,
            shuffle,
            drop_last,
            accumulate_steps,
            validation_split_bits: bits,
            verbose: Verbosity::Silent,
        }
    }

    fn nondefault() -> FitConfig {
        lit(5, 7, true, true, 3, Some(0.25f32.to_bits()))
    }

    #[test]
    fn default_matches_documented_values() {
        assert_eq!(FitConfig::default(), lit(1, 32, false, false, 1, None));
        assert_eq!(FitConfig::default(), FitConfig::new(1, 32));
    }

    #[test]
    fn builders_change_only_target_field() {
        let q = Some(0.25f32.to_bits());
        assert_eq!(nondefault().epochs(9), lit(9, 7, true, true, 3, q));
        assert_eq!(nondefault().batch_size(11), lit(5, 11, true, true, 3, q));
        assert_eq!(nondefault().shuffle(false), lit(5, 7, false, true, 3, q));
        assert_eq!(lit(5, 7, false, true, 3, q).shuffle(true), nondefault());
        assert_eq!(nondefault().drop_last(false), lit(5, 7, true, false, 3, q));
        assert_eq!(lit(5, 7, true, false, 3, q).drop_last(true), nondefault());
        assert_eq!(
            nondefault().accumulate_steps(4),
            lit(5, 7, true, true, 4, q)
        );
        assert_eq!(
            nondefault().validation_split(0.5),
            lit(5, 7, true, true, 3, Some(0.5f32.to_bits()))
        );
        let mut with_verbose = nondefault();
        with_verbose.verbose = Verbosity::Epoch;
        assert_eq!(nondefault().verbose(Verbosity::Epoch), with_verbose);
        assert_eq!(with_verbose.verbose(Verbosity::Silent), nondefault());
    }

    #[test]
    fn zero_builders_keep_value_without_panic() {
        let c = FitConfig::default().epochs(0).batch_size(0);
        assert_eq!(c, lit(0, 0, false, false, 1, None));
    }
}

/// [`Sequential::fit_with_weights`] へ渡すクラス別・サンプル別の損失重み
/// （Keras `fit(class_weight=, sample_weight=)` 相当。イシュー #2564。
/// `docs/compat-fit-sample-weighting-decision.md` §11.1）。
///
/// [`FitConfig`] は `Copy + Eq` を公開契約にしているため、`HashMap` や借用
/// スライスを持つ重みは別型として切り出した（`fandhe-ai =0.10.0` の公開 API を
/// 壊さない）。フィールドは非公開で、[`Self::new`]・[`Self::class_weight`]・
/// [`Self::sample_weight`] で組み立てる。`FitWeights::default()` と
/// `FitWeights::new()` は等しく、重みなしを表す。
///
/// # 意味論
///
/// サンプル `i` の重みは `w_i = sample_weight[i] × class_weight.get(y_i)
/// .unwrap_or(1.0)`、バッチ損失は `Σ w_i·l_i / N_batch`（Keras 流。`Σw` での
/// 正規化ではない）。`History::loss` は重み付き値で、`val_loss`／`val_metrics`
/// は重みなし（[`Sequential::evaluate`] と bit 一致。Keras 3 の `val_*` が
/// `sample_weight` を使う挙動とは異なる）。
///
/// # 有効な組み合わせ（式が定義されていないものは fail-closed）
///
/// | 重み | 有効な損失 |
/// |---|---|
/// | `class_weight` | [`Loss::CrossEntropy`]（`i32` target）のみ |
/// | `sample_weight` | [`Loss::CrossEntropy`]・[`Loss::Mse`] |
///
/// 上記以外の損失と、非既定の重み × [`Optimizer::Lbfgs`] は
/// `AutodiffError::InvalidArgument` で拒否する。勾配累積・AMP との併用は
/// 有効（重み付き損失を使うだけ）。
///
/// ```
/// use fandhe_ai::compat::FitWeights;
/// use std::collections::HashMap;
///
/// let sw = [1.0_f32, 2.0, 0.5];
/// let w = FitWeights::new()
///     .class_weight(HashMap::from([(1_u32, 3.0_f32)]))
///     .sample_weight(&sw);
/// assert_ne!(w, FitWeights::default());
/// assert_eq!(FitWeights::new(), FitWeights::default());
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FitWeights<'a> {
    class_weight: Option<HashMap<u32, f32>>,
    sample_weight: Option<&'a [f32]>,
}

impl<'a> FitWeights<'a> {
    /// 重みなし（`FitWeights::default()` と同じ）。
    pub fn new() -> Self {
        Self::default()
    }

    /// クラス添字 → 重みの対応を指定する（キー無しのクラスは `1.0`。
    /// `Loss::CrossEntropy` 限定）。キーは logits のクラス数 `C` 未満、値は
    /// 有限かつ非負でなければならない（fit 呼び出し時に検査）。
    pub fn class_weight(mut self, weights: HashMap<u32, f32>) -> Self {
        self.class_weight = Some(weights);
        self
    }

    /// 学習データ `x` と同じ長さのサンプル別重みを指定する（有限かつ非負。
    /// `Loss::CrossEntropy`／`Loss::Mse` 限定。`validation_split` 併用時は
    /// 分割前の長さを渡す）。
    pub fn sample_weight(mut self, weights: &'a [f32]) -> Self {
        self.sample_weight = Some(weights);
        self
    }

    /// `FitWeights::default()` と異なる（いずれかが `Some`。空の
    /// `HashMap` も `Some`）かどうか。重み付き経路へ入る境界。
    fn is_non_default(&self) -> bool {
        self.class_weight.is_some() || self.sample_weight.is_some()
    }
}

/// `fit()`／`fit_with_callbacks()` の戻り値（Keras `History.history`
/// 相当。`["loss", "val_loss", "lr"]` の 3 キーに対応する 3 フィールドに、`val_metrics`
/// と `stopped_epoch`（#4353）を加えた 5 フィールド）。
///
/// `loss[i]` は epoch `i`（0-indexed）の学習損失を、各バッチの
/// サンプル数で重み付けした平均（`Σ(batch_loss * batch_n) / Σ batch_n`。
/// `f64` で集計し最後に 1 回 `f32` へ downcast）として記録する。
///
/// `val_loss[i]`（イシュー #1763）は実効的な検証データがある場合のみ
/// epoch `i` 末の検証損失
/// （[`Sequential::evaluate`] と同じサンプル数重み付き平均集計方式）で
/// 埋まる。検証データは、明示の `validation` 引数（`fit_with_callbacks`・
/// `fit_with_metrics`・`fit_with_weights`・`fit_with_train_step` 等の
/// 各 `fit` 入口で共通）が `Some` の場合、または `config` の実効的な
/// [`FitConfig::validation_split`] が末尾を検証データに割り当てた場合に
/// 得られる。どちらも無い場合（[`Sequential::fit`] を含む）は空のまま
/// （`Vec::new()`）。なお `metrics` を引数に取る入口（[`Sequential::fit_with_metrics`]・
/// `fit_with_weights`・`fit_with_train_step`・`fit_with_prefetch`）では、`metrics` が
/// 非空で検証データも無い場合は空で返らず `AutodiffError::InvalidArgument` で失敗する
/// （指標は検証データ上で定義されるため）。[`Sequential::fit`]・`fit_with_callbacks` は
/// 内部へ常に空の `metrics` を渡すので、この条件では失敗しない。
///
/// `lr[i]`（イシュー #1763）は epoch `i` の**全バッチが実際に使った**
/// optimizer の学習率（`callbacks` の有無に関わらず常に記録する。
/// [`super::callbacks::LrSchedule`] が存在しない場合は `compile()` 時に
/// 設定した学習率が epoch を通じて一定のまま記録される）。
///
/// `val_metrics[i]`（イシュー #2072）は、`val_loss` を記録する場合（実効的な
/// 検証データがある）に加えて、各 `fit` 入口の `metrics` 引数（共通処理へ渡る）
/// が非空のときのみ epoch `i` 末の検証 metrics（[`MetricsResult`]。`val_loss`
/// と同じ validation バッチ列から算出）で埋まる。正常終了時に次のいずれかなら
/// 空のまま（`Vec::new()`）で、2 条件（metrics の要求・検証データの有無）は
/// 独立に効く（`metrics` を指定できる入口では、`metrics` 非空かつ検証データ無しは
/// エラーであり空では返らない）:
/// - `metrics` が空（[`Sequential::fit`]／`fit_with_callbacks` は内部へ空の
///   `metrics` を渡すため、`validation_split` で `val_loss` が記録されても
///   `val_metrics` は空。`fit_with_metrics`・`fit_with_weights`・
///   `fit_with_train_step` は渡された `metrics` に従う）
/// - 検証データが無い（`metrics` も空の場合に限る）
///
/// いずれの `Vec` も `i` は `fit_with_callbacks` 呼び出し内のローカル
/// epoch 番号（0-indexed。`super::callbacks` モジュール doc「epoch
/// 番号の数え方」節が定義する callback 側の通算 epoch 番号とは別物）。
///
/// `stopped_epoch`（イシュー #4353）は [`super::callbacks::EarlyStopping`] が
/// 学習を打ち切った fit ローカル epoch 番号（0 始まり）で、完走した場合は
/// `None`。最終 epoch で止まった場合も `Some(epochs - 1)` になる（`loss.len()`
/// からは区別できない）。値は epoch 末の全 callback を処理し終えた後に確定する
/// ため、callback に渡される `&History` では `None` のまま。`Ok(History)` を
/// 返すときだけ記録され（`Err` では `History` を返さない）、callback を受けない
/// 入口（[`Sequential::fit`]・`FunctionalModel::fit`）は常に `None`。
/// `==` の比較には停止 epoch も含まれる。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct History {
    pub loss: Vec<f32>,
    pub val_loss: Vec<f32>,
    pub lr: Vec<f32>,
    pub val_metrics: Vec<MetricsResult>,
    /// `EarlyStopping` が止めた fit ローカル epoch 番号（0 始まり）。完走時は `None`。
    ///
    /// `fit_with_callbacks` の戻り値から直接読める。`&cbs[i]` を
    /// `Callback::EarlyStopping(es)` でマッチして `es.stopped_epoch()` を読む
    /// 方法でも同じ値が得られる（読めるのは停止を要求した `EarlyStopping` 自身。
    /// 複数登録して後ろの callback だけが停止を要求した場合、履歴は `Some(epoch)` でも
    /// 先頭の `EarlyStopping` は `None` を返す）。
    ///
    /// ```
    /// use fandhe_ai::compat::{Callback, EarlyStopping, FitConfig, Loss, Monitor, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::Tensor;
    ///
    /// let mut model = Sequential::new().add_linear(1, 1, 7).unwrap();
    /// model.compile(Optimizer::Sgd(SgdConfig::new(0.0)), Loss::Mse).unwrap();
    /// let x = Tensor::new(vec![0.0f32; 4], &[4, 1]).unwrap();
    /// let y = Tensor::new(vec![0.0f32; 4], &[4, 1]).unwrap();
    /// let es = EarlyStopping::new(1)
    ///     .monitor(Monitor::Loss)
    ///     .min_delta(1e30)
    ///     .unwrap();
    /// let mut cbs = vec![Callback::EarlyStopping(es)];
    /// let history = model
    ///     .fit_with_callbacks(&x, &y, FitConfig::new(10, 2), None, &mut cbs)
    ///     .unwrap();
    /// assert_eq!(history.stopped_epoch, Some(1));
    /// if let Callback::EarlyStopping(es) = &cbs[0] {
    ///     assert_eq!(es.stopped_epoch(), history.stopped_epoch);
    /// }
    /// ```
    pub stopped_epoch: Option<usize>,
}

/// `fit()`／`evaluate()` の target 要素型（sealed。[`crate::CastElement`]
/// と同型の非公開 `private::Sealed` 経由）。`f32`（[`Loss::Mse`] 等の f32 系 7 種）・
/// `i32`（[`Loss::CrossEntropy`]・[`Loss::Nll`]）のみ実装する——他の型を受け付ける
/// 誤用をコンパイル時に排除する（`.claude/rules/security.md` A03 の
/// 精神を型で担保する）。
pub trait FitTarget: Element + private::Sealed {
    /// `pred`（forward 出力）と `target_batch`（このバッチの正解値）から
    /// `loss` に応じた損失 `Var` を構築する。`loss` と `Self` の組が
    /// 対応しない場合（例: `Loss::Mse` × `i32` target）は
    /// `AutodiffError::InvalidArgument` を返す（fail-closed。loss と
    /// target の dtype 不整合は compile 時点では target 型が未知のため
    /// fit／evaluate 呼び出し時にのみ検出できる）。
    #[doc(hidden)]
    fn loss_for<'t>(
        loss: Loss,
        tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<Self>,
    ) -> Result<crate::Var<'t>, AutodiffError>;

    /// `fit_with_metrics`（イシュー #2072）の metrics は分類（クラス
    /// 添字 target）でのみ定義される指標のため、`T = f32`
    /// （[`Loss::Mse`]）での呼び出しを演算列に入る前に拒否する型
    /// ゲート。`i32`（[`Loss::CrossEntropy`]）は既定（`Ok(())`）のまま
    /// 許可、`f32` のみ上書きして拒否する（sealed のため実装追加は
    /// 非破壊）。戻り値自体に意味はなく成否のみを表す。
    #[doc(hidden)]
    fn require_metrics_support() -> Result<(), AutodiffError> {
        Ok(())
    }

    /// `target_batch` をクラス添字 `Tensor<i32>` として参照できるなら
    /// `Some` を返す（`i32` 実装のみ上書き。`Self = i32` のときは
    /// `Tensor<Self> = Tensor<i32>` のため型変換なしでそのまま返せる）。
    /// [`Self::require_metrics_support`] が `Ok` を返す呼び出し経路
    /// （`run_evaluate_with_metrics`）でのみ使い、`None` は「呼び出し元
    /// の事前検査が抜けている」ことを示す防御的分岐として扱う
    /// （`.claude/rules/coding-rust.md` 本番経路 panic 禁止のため
    /// `unwrap`／`expect` ではなく `Option` のまま返し、呼び出し元が
    /// `InvalidArgument` へ写像する）。
    #[doc(hidden)]
    fn as_class_targets(target_batch: &Tensor<Self>) -> Option<&Tensor<i32>> {
        let _ = target_batch;
        None
    }

    /// `fit_with_weights` が最初の forward でクラス数 `c` を知った時点で、`y` 全体（全バッチ・
    /// 全 epoch 分）の target がクラス範囲 `[0, c)` に収まることを検査する（パラメータ更新前の
    /// 拒否。決定記録 §14.1）。クラス添字を持たない `f32` は既定の `Ok(())`。
    #[doc(hidden)]
    fn check_class_range(y: &Tensor<Self>, c: usize) -> Result<(), AutodiffError> {
        let _ = (y, c);
        Ok(())
    }

    /// [`Sequential::fit_with_weights`]（イシュー #2564）が非既定の重みで使う
    /// 重み付き損失（`Σ w_i·l_i / N_batch`）。`sample` はこのバッチの
    /// サンプル別重み（`[N_batch]`）、`class` は `Loss::CrossEntropy` のクラス別
    /// 重み。許可する `loss`×`Self` の組（`Mse`×`f32`・`CrossEntropy`×`i32`）以外は
    /// 既定どおり `InvalidArgument`（fail-closed。式が定義されていない組み合わせ）。
    /// 重みが既定の経路はこのメソッドを通らず [`Self::loss_for`] を不変で使う
    /// （bit 一致契約）。
    #[doc(hidden)]
    fn weighted_loss_for<'t>(
        loss: Loss,
        tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<Self>,
        sample: Option<&Tensor<f32>>,
        class: Option<&HashMap<u32, f32>>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        let _ = (tape, pred, target_batch, sample, class);
        Err(AutodiffError::InvalidArgument(format!(
            "Sequential::fit_with_weights: Loss::{loss:?} と target 型の組には重み付き損失が定義されていない"
        )))
    }
}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
}

impl FitTarget for f32 {
    fn loss_for<'t>(
        loss: Loss,
        tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<f32>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        let t = || tape.var_no_grad(target_batch);
        match loss {
            Loss::Mse => pred.mse_loss_with(&t(), Reduction::Mean),
            Loss::L1 => l1_loss(pred, &t(), Reduction::Mean),
            Loss::Bce => pred.bce_loss(&t(), Reduction::Mean),
            Loss::BceWithLogits => pred.bce_with_logits_loss(&t(), Reduction::Mean),
            Loss::KlDiv => pred.kl_div_loss(&t(), Reduction::Mean),
            Loss::Huber => pred.huber_loss(&t(), 1.0, Reduction::Mean),
            Loss::SmoothL1 => pred.smooth_l1_loss(&t(), 1.0, Reduction::Mean),
            Loss::CrossEntropy | Loss::Nll => Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<i32> の \
                 target（クラス添字）が必要（Tensor<f32> が渡された）"
            ))),
        }
    }

    fn weighted_loss_for<'t>(
        loss: Loss,
        tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<f32>,
        sample: Option<&Tensor<f32>>,
        class: Option<&HashMap<u32, f32>>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        match loss {
            Loss::Mse if class.is_none() => weighted_mse_loss(tape, pred, target_batch, sample),
            _ => Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit_with_weights: Loss::{loss:?}（Tensor<f32> target）には \
                 重み付き損失が定義されていない（sample_weight は Mse のみ・class_weight は \
                 CrossEntropy のみ）"
            ))),
        }
    }

    fn require_metrics_support() -> Result<(), AutodiffError> {
        Err(AutodiffError::InvalidArgument(
            "Sequential::fit_with_metrics: metrics はクラス添字 target（Loss::CrossEntropy／\
             Loss::Nll・Tensor<i32>）でのみ計算できる（Tensor<f32> target が渡された）"
                .to_string(),
        ))
    }
}

impl FitTarget for i32 {
    fn loss_for<'t>(
        loss: Loss,
        _tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<i32>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        match loss {
            Loss::CrossEntropy => pred.cross_entropy_loss(target_batch, 1, Reduction::Mean),
            // Nll の pred は log 確率。その argmax は logits の argmax と一致するため
            // metrics（分類指標）もそのまま有効（`as_class_targets` が Some を返す）。
            Loss::Nll => pred.nll_loss(target_batch, 1, Reduction::Mean),
            Loss::Mse
            | Loss::L1
            | Loss::Bce
            | Loss::BceWithLogits
            | Loss::KlDiv
            | Loss::Huber
            | Loss::SmoothL1 => Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<f32> の target が必要\
                 （Tensor<i32> が渡された）"
            ))),
        }
    }

    fn as_class_targets(target_batch: &Tensor<i32>) -> Option<&Tensor<i32>> {
        Some(target_batch)
    }

    fn check_class_range(y: &Tensor<i32>, c: usize) -> Result<(), AutodiffError> {
        for (i, &yi) in y.host_slice().iter().enumerate() {
            if usize::try_from(yi).ok().filter(|&k| k < c).is_none() {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::fit_with_weights: target[{i}] = {yi} がクラス範囲 [0, {c}) の外"
                )));
            }
        }
        Ok(())
    }

    fn weighted_loss_for<'t>(
        loss: Loss,
        tape: &'t crate::Tape,
        pred: &crate::Var<'t>,
        target_batch: &Tensor<i32>,
        sample: Option<&Tensor<f32>>,
        class: Option<&HashMap<u32, f32>>,
    ) -> Result<crate::Var<'t>, AutodiffError> {
        match loss {
            Loss::CrossEntropy => {
                weighted_cross_entropy_loss(tape, pred, target_batch, sample, class)
            }
            _ => Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit_with_weights: Loss::{loss:?}（Tensor<i32> target）には \
                 重み付き損失が定義されていない（CrossEntropy のみ）"
            ))),
        }
    }
}

/// `FitLoader::iter` が返すバッチ（`(x, y, サンプル別重み)`。重みなしは `None`）。
type FitBatch<T> =
    Result<(Tensor<f32>, Tensor<T>, Option<Tensor<f32>>), fandhe_ai_tensor_core::data::DataError>;

/// [`Sequential::run_fit`] が使うバッチ供給源の 3 形態（サンプル別重みなし／あり／
/// prefetch 付き重みなし）。成分数が異なる型を 1 つのバッチ反復へ正規化し、
/// 重みなしの経路は従来の 2 成分ローダのまま保つ（イシュー #2564）。
/// `Prefetch` は `fit_with_prefetch`（イシュー #2605・親 #2603）専用で、
/// `PrefetchDataLoader` が同一 seed・同一バッチ列を worker で先読みする
/// （`docs/tensor-core-data-prefetch-decision.md` §4）。
enum FitLoader<T: Element> {
    Plain(DataLoader<(TensorDataset<f32>, TensorDataset<T>)>),
    Weighted(DataLoader<(TensorDataset<f32>, TensorDataset<T>, TensorDataset<f32>)>),
    Prefetch(PrefetchDataLoader<(TensorDataset<f32>, TensorDataset<T>)>),
}

impl<T: Element> FitLoader<T> {
    /// `PrefetchDataLoader::iter` が `&mut self` のため全形態で `&mut self`。
    /// epoch ごとに呼ばれ、返したイテレータは epoch の `for` を抜けた時点で drop される。
    fn iter(&mut self) -> Box<dyn Iterator<Item = FitBatch<T>> + '_> {
        match self {
            FitLoader::Plain(l) => Box::new(l.iter().map(|b| b.map(|(x, y)| (x, y, None)))),
            FitLoader::Weighted(l) => {
                Box::new(l.iter().map(|b| b.map(|(x, y, w)| (x, y, Some(w)))))
            }
            FitLoader::Prefetch(l) => Box::new(l.iter().map(|b| b.map(|(x, y)| (x, y, None)))),
        }
    }
}

/// `validation_split`（[`FitConfig::validation_split`]）を検査し、分割位置
/// `split_at = floor(N × (1 − s))` を返す（分割なしは `None`）。`±0.0` は分割なし。
/// 非有限・負・`1` 以上・`split_at ∈ {0, N}`・明示 `validation` との併用・`x`／`y` の
/// 第 0 軸不一致は `InvalidArgument`（モード変更前に呼ぶ）。
fn resolve_validation_split(
    method: &str,
    bits: Option<u32>,
    x_len: Option<usize>,
    y_len: Option<usize>,
    has_explicit_validation: bool,
) -> Result<Option<usize>, AutodiffError> {
    let Some(bits) = bits else {
        return Ok(None);
    };
    let s = f32::from_bits(bits);
    if s == 0.0 {
        return Ok(None);
    }
    if !s.is_finite() || !(0.0..1.0).contains(&s) {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: validation_split は 0 以上 1 未満の有限値が必要（{s} が渡された）"
        )));
    }
    if has_explicit_validation {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: validation_split と明示の validation は併用できない"
        )));
    }
    let (Some(n), Some(ny)) = (x_len, y_len) else {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: validation_split には rank 1 以上の x／y が必要"
        )));
    };
    if n != ny {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: x のサンプル数 {n} と y のサンプル数 {ny} が一致しない"
        )));
    }
    let split_at = (n as f64 * (1.0 - s as f64)).floor() as usize;
    if split_at == 0 || split_at >= n {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: validation_split = {s} は N = {n} では学習側（{split_at} 件）か\
             検証側が 0 件になる"
        )));
    }
    Ok(Some(split_at))
}

/// `x`／`y` を第 0 軸で `[0, at)`（学習）と `[at, N)`（検証）へ分ける（zero-copy の
/// `narrow` view。`TensorDataset`／検証の `host_slice` が offset を扱える）。
#[allow(clippy::type_complexity)]
fn split_for_validation<T: FitTarget>(
    method: &str,
    x: &Tensor<f32>,
    y: &Tensor<T>,
    at: usize,
) -> Result<(Tensor<f32>, Tensor<T>, Tensor<f32>, Tensor<T>), AutodiffError> {
    let to_err = |e: crate::ShapeError| {
        AutodiffError::InvalidArgument(format!("Sequential::{method}: validation_split: {e}"))
    };
    let n = x.shape().first().copied().unwrap_or(0);
    let rest = n.saturating_sub(at);
    Ok((
        x.narrow(0, 0, at).map_err(to_err)?,
        y.narrow(0, 0, at).map_err(to_err)?,
        x.narrow(0, at, rest).map_err(to_err)?,
        y.narrow(0, at, rest).map_err(to_err)?,
    ))
}

/// `weights`（[`FitWeights`]）の入力検証と、損失・optimizer・フックとの組み合わせ検査
/// （`docs/compat-fit-sample-weighting-decision.md` §11.1・§11.3。いずれも
/// モード変更・パラメータ更新より前の fail-closed 拒否）。`n` は分割前のサンプル数。
/// 許可リスト方式（`CrossEntropy`／`Mse` のみ）で、`Loss` の将来 variant は拒否側に倒れる。
fn validate_fit_weights(
    method: &str,
    weights: &FitWeights<'_>,
    n: usize,
    loss: Loss,
    is_lbfgs: bool,
    has_custom_step: bool,
) -> Result<(), AutodiffError> {
    if !weights.is_non_default() {
        return Ok(());
    }
    let bad = |msg: String| {
        Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: {msg}"
        )))
    };
    if let Some(sw) = weights.sample_weight {
        if sw.len() != n {
            return bad(format!(
                "sample_weight の長さ {} が x のサンプル数 {n} と一致しない",
                sw.len()
            ));
        }
        if let Some((i, v)) = sw
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite() || **v < 0.0)
        {
            return bad(format!(
                "sample_weight[{i}] = {v} は有限かつ非負でなければならない"
            ));
        }
        if !matches!(loss, Loss::CrossEntropy | Loss::Mse) {
            return bad(format!(
                "sample_weight は Loss::CrossEntropy／Loss::Mse でのみ有効（Loss::{loss:?} には重み付き式が定義されていない）"
            ));
        }
    }
    if let Some(cw) = &weights.class_weight {
        if let Some((k, v)) = cw.iter().find(|(_, v)| !v.is_finite() || **v < 0.0) {
            return bad(format!(
                "class_weight[{k}] = {v} は有限かつ非負でなければならない"
            ));
        }
        if !matches!(loss, Loss::CrossEntropy) {
            return bad(format!(
                "class_weight は Loss::CrossEntropy でのみ有効（Loss::{loss:?} が compile されている）"
            ));
        }
    }
    if is_lbfgs {
        return bad("非既定の重みは Optimizer::Lbfgs と併用できない".to_string());
    }
    if has_custom_step {
        return bad("非既定の重みはカスタム学習 step フックと併用できない".to_string());
    }
    Ok(())
}

/// 重み付き損失の係数テンソル用バッファを `try_reserve_exact` で確保する
/// （巨大入力で abort しない。`.claude/rules/security.md` A03/A04）。
fn alloc_coef(len: usize) -> Result<Vec<f32>, AutodiffError> {
    let mut v: Vec<f32> = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| super::alloc_failed())?;
    v.resize(len, 0.0);
    Ok(v)
}

/// f64 で確定した損失係数を f32 へ落とす。有限な f64 が f32 で非有限になる
/// （表現不能な）場合は、パラメータ更新前に型付きエラーで拒否する
/// （`inf` 係数が loss・backward へ NaN を伝播するのを防ぐ）。
fn checked_f32_coef(v: f64, what: &str) -> Result<f32, AutodiffError> {
    let c = v as f32;
    // 非ゼロの真値が f32 でゼロへアンダーフローする場合も、真のゼロ重み（損失から除外）と
    // 区別できないため更新前に拒否する（レビュー指摘 #2823）。
    if v.is_finite() && c.is_finite() && !(v != 0.0 && c == 0.0) {
        Ok(c)
    } else {
        Err(AutodiffError::InvalidArgument(format!(
            "Sequential::fit_with_weights: {what} から導出した損失係数 {v} が f32 で表現できない\
             （overflow またはゼロへのアンダーフロー）"
        )))
    }
}

/// `Loss::CrossEntropy` の係数 `w_i·cw(y_i)/N_batch` が、全サンプル・全バッチで f32 表現可能か
/// を最初の更新前に検査する（バッチ内だけの検証では、後続バッチの表現不能な係数が先行バッチの
/// 更新後に初めて見つかり「更新前に拒否する」契約を破るため。レビュー指摘 #2823）。
/// 係数は `N_batch` に反比例して大きくなる。`shuffle = true` は所属バッチが epoch ごとに
/// 変わるため、実際に現れうる最小の実バッチサイズ（端数バッチを含む。`drop_last` なら端数なし）
/// で全サンプルを評価する。`shuffle = false` は所属バッチが固定なので各サンプルをその実バッチ
/// サイズで評価し、`drop_last` で捨てられる端数バッチのサンプルは検査しない
/// （最小バッチサイズで一律検査すると有限な入力を誤って拒否する。レビュー指摘 #2823）。
fn check_ce_coefs_for_all_batches(
    classes: &[i32],
    batch_size: usize,
    drop_last: bool,
    shuffle: bool,
    weights: &FitWeights<'_>,
) -> Result<(), AutodiffError> {
    let total = classes.len();
    if total == 0 || batch_size == 0 {
        return Ok(());
    }
    let rem = total % batch_size;
    let max_nb = batch_size.min(total);
    let min_nb = if rem > 0 && !drop_last { rem } else { max_nb };
    for (i, &yi) in classes.iter().enumerate() {
        let nb = if shuffle {
            // overflow は最小サイズ・ゼロへのアンダーフローは最大サイズで最悪になる
            // （係数は `N_batch` に反比例）。中間サイズはこの 2 端点の間に収まる。
            if max_nb != min_nb {
                let cw = class_weight_of(weights, yi);
                let sw = sample_weight_at(weights.sample_weight, i) as f64;
                checked_f32_coef(
                    -(sw * cw as f64) / max_nb as f64,
                    "sample_weight × class_weight",
                )?;
            }
            min_nb
        } else {
            let start = (i / batch_size) * batch_size;
            let actual = batch_size.min(total - start);
            if drop_last && actual < batch_size {
                continue;
            }
            actual
        };
        let cw = class_weight_of(weights, yi);
        let sw = sample_weight_at(weights.sample_weight, i) as f64;
        checked_f32_coef(
            -(sw * cw as f64) / nb as f64,
            "sample_weight × class_weight",
        )?;
    }
    Ok(())
}

/// クラス `yi` の `class_weight`（未指定・未登録は `1.0`）。
fn class_weight_of(weights: &FitWeights<'_>, yi: i32) -> f32 {
    weights
        .class_weight
        .as_ref()
        .and_then(|m| u32::try_from(yi).ok().and_then(|k| m.get(&k).copied()))
        .unwrap_or(1.0)
}

/// サンプル別重みの `i` 番目（`sample` 未指定は `1.0`）。
fn sample_weight_at(sample: Option<&[f32]>, i: usize) -> f32 {
    sample.and_then(|t| t.get(i).copied()).unwrap_or(1.0)
}

/// 重み付き MSE: `(√(w_i / (N·M))·(pred − target))²` を総和する（`w_i / (N·M)` を `(pred − target)²` へ掛ける式と数学的に等価）
/// （`mse_loss_with(Mean)` は `Σ_ij d_ij² / (N·M)` のため、`w_i = 1` で等価）。
/// 既存 `Var` 演算（`sub`・`mul`・`sum`）の合成のみ（新規 `Op` なし）。
fn weighted_mse_loss<'t>(
    tape: &'t crate::Tape,
    pred: &crate::Var<'t>,
    target: &Tensor<f32>,
    sample: Option<&Tensor<f32>>,
) -> Result<crate::Var<'t>, AutodiffError> {
    let shape = pred.to_tensor().shape().to_vec();
    if shape.as_slice() != target.shape() || shape.is_empty() {
        return Err(AutodiffError::InvalidArgument(
            "Sequential::fit_with_weights: 重み付き MSE は pred と target の shape が一致し \
             rank 1 以上であることが必要"
                .to_string(),
        ));
    }
    let n = shape[0];
    let numel = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "Sequential::fit_with_weights: 要素数が usize を超える".to_string(),
            )
        })?;
    if n == 0 || numel == 0 {
        return Err(AutodiffError::InvalidArgument(
            "Sequential::fit_with_weights: 空のバッチには重み付き損失を定義できない".to_string(),
        ));
    }
    let m = numel / n;
    let sw = sample.map(|t| t.host_slice());
    let mut coef = alloc_coef(numel)?;
    // 係数 0（重み 0 または f32 でアンダーフロー）のサンプルは損失計算から除外する
    // （非有限の差分に 0 を掛けると `inf × 0 = NaN` になるため。レビュー指摘 #2823）。
    let mut zero_mask = vec![false; numel];
    for i in 0..n {
        let w = sample_weight_at(sw.as_deref(), i);
        // 損失は `Σ (d·s_i)²`（`s_i = √(w_i/(N·M))`）で評価する。`d²` を先に f32 で作ると
        // 最終結果が有限でも中間が overflow し、係数 `w_i/(N·M)` を先に f32 へ落とすと
        // 小さい正の重みが 0 に丸められるため、平方根側の係数を f64 で確定する
        // （レビュー指摘 #2823）。
        let s = checked_f32_coef((w as f64 / (n as f64 * m as f64)).sqrt(), "sample_weight")?;
        coef[i * m..(i + 1) * m].fill(s);
        if s == 0.0 {
            zero_mask[i * m..(i + 1) * m].fill(true);
        }
    }
    let coef_t = Tensor::new(coef, &shape).map_err(AutodiffError::Shape)?;
    let coef_v = tape.var_no_grad(&coef_t);
    // 有限な残差 `pred − target` を先に求めて係数を掛ける（pred・target を別々に縮めてから
    // 減算すると、大きな値同士の差で精度を失い、`s_i > 1` では積が overflow して残差 0 でも
    // NaN になるため。レビュー指摘 #2823）。残差自体が f32 で overflow する行
    // （例 pred=3e38, target=-3e38）が係数非 0 の行に存在する場合に限り、両オペランドを先に
    // `s_i` で縮めてから減算する経路へ切り替える。
    let target_v = tape.var_no_grad(target);
    let pred_t = pred.to_tensor();
    // 経路は要素ごとに選ぶ（別行の overflow が有限な行の計算を壊さないため。
    // 例: 他行が overflow していても pred=target=3e38・s_i 大の行は残差 0 のまま）。
    let overflow_mask: Vec<bool> = pred_t
        .host_slice()
        .iter()
        .zip(target.host_slice().iter())
        .zip(zero_mask.iter())
        .map(|((&p, &t), &z)| !z && !(p - t).is_finite())
        .collect();
    let mut scaled = if overflow_mask.iter().any(|&b| b) {
        // 残差先行側は overflow 要素を 0 へ置換し、縮小先行側は非 overflow 要素を 0 へ
        // 置換して和を取る（`masked_fill` の VJP は置換位置の勾配を 0 にする）。
        let keep: Vec<bool> = overflow_mask.iter().map(|&b| !b).collect();
        let ov_t = Tensor::new(overflow_mask, &shape).map_err(AutodiffError::Shape)?;
        let keep_t = Tensor::new(keep, &shape).map_err(AutodiffError::Shape)?;
        let a = pred.sub(&target_v)?.mul(&coef_v)?.masked_fill(&ov_t, 0.0)?;
        let b = pred
            .mul(&coef_v)?
            .sub(&target_v.mul(&coef_v)?)?
            .masked_fill(&keep_t, 0.0)?;
        a.add(&b)?
    } else {
        pred.sub(&target_v)?.mul(&coef_v)?
    };
    if zero_mask.iter().any(|&b| b) {
        let mask_t = Tensor::new(zero_mask, &shape).map_err(AutodiffError::Shape)?;
        scaled = scaled.masked_fill(&mask_t, 0.0)?;
    }
    scaled.mul(&scaled)?.sum(None)
}

/// 重み付き交差エントロピー: `−Σ_i w_i·cw(y_i)·log_softmax(pred)_{i,y_i} / N`。
/// target 列の `log_softmax` を `gather` で選び `−w_i·cw(y_i)/N` を掛けて総和する
/// （既存 `Var` 演算の合成のみ）。`pred` は `[N, C]`、`target` は `N` 要素。
/// `class` のキーが `C` 以上・target が `[0, C)` 外は、添字 panic を避けるため
/// 更新前（forward 後・backward 前）に `InvalidArgument` で拒否する。
fn weighted_cross_entropy_loss<'t>(
    tape: &'t crate::Tape,
    pred: &crate::Var<'t>,
    target: &Tensor<i32>,
    sample: Option<&Tensor<f32>>,
    class: Option<&HashMap<u32, f32>>,
) -> Result<crate::Var<'t>, AutodiffError> {
    let shape = pred.to_tensor().shape().to_vec();
    let (n, c) = match shape.as_slice() {
        [n, c] if *n > 0 && *c > 0 => (*n, *c),
        _ => {
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::fit_with_weights: 重み付き CrossEntropy の logits は shape [N, C]\
                 （N, C > 0）が必要（{shape:?} が渡された）"
            )));
        }
    };
    if target.numel() != n {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::fit_with_weights: target の要素数 {} が logits の N = {n} と一致しない",
            target.numel()
        )));
    }
    if let Some(class) = class
        && let Some(bad) = class.keys().find(|&&k| k as usize >= c)
    {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::fit_with_weights: class_weight のキー {bad} がクラス数 C = {c} 以上"
        )));
    }
    let total = n.checked_mul(c).ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "Sequential::fit_with_weights: N×C が usize を超える".to_string(),
        )
    })?;
    let _ = total;
    let sw = sample.map(|t| t.host_slice());
    let mut coef = alloc_coef(n)?;
    let mut zero_mask = vec![false; n];
    let mut idx: Vec<i32> = Vec::new();
    idx.try_reserve_exact(n)
        .map_err(|_| super::alloc_failed())?;
    let ys = target.host_slice();
    for (i, &yi) in ys.iter().enumerate() {
        let cls = usize::try_from(yi).ok().filter(|&k| k < c).ok_or_else(|| {
            AutodiffError::InvalidArgument(format!(
                "Sequential::fit_with_weights: target[{i}] = {yi} がクラス範囲 [0, {c}) の外"
            ))
        })?;
        let cw = class
            .and_then(|m| m.get(&(cls as u32)).copied())
            .unwrap_or(1.0);
        // 両因子を先に f64 へ昇格し、積と N での除算を終えてから 1 回だけ f32 へ落とす
        // （f32 の積が除算前に overflow するのを避ける）。
        let sw_i = sample_weight_at(sw.as_deref(), i) as f64;
        let c = checked_f32_coef(
            -(sw_i * cw as f64) / n as f64,
            "sample_weight × class_weight",
        )?;
        coef[i] = c;
        zero_mask[i] = c == 0.0;
        idx.push(yi);
    }
    let coef_t = Tensor::new(coef, &[n, 1]).map_err(AutodiffError::Shape)?;
    let idx_t = Tensor::new(idx, &[n, 1]).map_err(AutodiffError::Shape)?;
    let coef_v = tape.var_no_grad(&coef_t);
    // target の log_softmax のみを gather で選ぶ（非 target クラスへ 0 を掛けると
    // `0 × -inf` が NaN になるため、疎な係数行列との積は使わない）。
    // 係数 0 のサンプルは選択された log_softmax が非有限でも `-inf × 0 = NaN` に
    // ならないよう、積の前に 0 へ置換して除外する（レビュー指摘 #2823）。
    // 係数 0 の行は logits 自体を `log_softmax` の前に有限定数 0 へ置換する。gather 後の
    // 置換だけでは `log_softmax` の VJP が未加工の forward 値（`inf` 行は NaN）を使うため、
    // 勾配が NaN になり optimizer 経由でパラメータを汚染する（レビュー指摘 #2823）。
    // `masked_fill` の VJP は置換位置の勾配を 0 にする。
    let any_zero = zero_mask.iter().any(|&b| b);
    let mask_t = Tensor::new(zero_mask, &[n, 1]).map_err(AutodiffError::Shape)?;
    let logits = if any_zero {
        pred.masked_fill(&mask_t, 0.0)?
    } else {
        *pred
    };
    let mut picked = logits.log_softmax(1)?.gather(1, &idx_t)?;
    if any_zero {
        picked = picked.masked_fill(&mask_t, 0.0)?;
    }
    picked.mul(&coef_v)?.sum(None)
}

/// `compile()` で構築した optimizer 本体（[`crate::optim::Sgd`]／
/// [`crate::optim::AdamW`]／[`crate::optim::Adam`]／
/// [`crate::optim::RmsProp`]／[`crate::optim::Adagrad`]／
/// [`crate::optim::Lamb`]／`Lbfgs`〈内部クレート限定。イシュー #2172〉
/// のいずれか。イシュー #2170 で `RmsProp`／`Adagrad`／`Lamb` を、
/// イシュー #2172 で `Lbfgs` を追加）。先頭 6 者（および #3839 で追加した `Adadelta`／`Adamax`・#3840 で追加した `NAdam`／`RAdam`）は `step` のシグネチャが
/// 異なる（`Sgd::step` は位置対応スライス 2 本・他の `step` は
/// タプルスライス 1 本）ため、ここで [`Sequential::trainable_parameters`]／
/// `grad_refs` から共通の `Result<Vec<Tensor<f32>>, AutodiffError>` へ
/// 橋渡しする。`Lbfgs` はさらに異なり、`step`（本 impl）経由では更新
/// できず closure 駆動の `lbfgs_batch_step`（本ファイル下部）のみが
/// 呼べる——[`Sequential::run_fit`] がバッチ処理の入口で分岐するため
/// （本モジュール冒頭 doc 参照）。
pub(super) enum OptimizerState {
    Sgd(Sgd),
    AdamW(AdamW),
    Adam(Adam),
    RmsProp(RmsProp),
    Adagrad(Adagrad),
    Lamb(Lamb),
    Lbfgs(Lbfgs),
    Adadelta(Adadelta),
    Adamax(Adamax),
    NAdam(NAdam),
    RAdam(RAdam),
}

impl std::fmt::Debug for OptimizerState {
    // `AdamW`／`Adam`／`RmsProp`／`Adagrad`／`Lamb`／`Lbfgs` は `Debug` を
    // 実装していない（内部のモーメント・累積バッファ・L-BFGS 履歴を
    // 丸ごと出力する `Debug` 導出をあえて設けていない設計。
    // `nn::optim::{adamw, adam, rmsprop, adagrad, lamb, lbfgs}` 参照）
    // ため、variant 名のみを出す非網羅的な `Debug` を手書きする
    // （`derive` 不可）。
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OptimizerState::Sgd(sgd) => f.debug_tuple("Sgd").field(sgd).finish(),
            OptimizerState::AdamW(_) => f.debug_tuple("AdamW").finish(),
            OptimizerState::Adam(_) => f.debug_tuple("Adam").finish(),
            OptimizerState::RmsProp(_) => f.debug_tuple("RmsProp").finish(),
            OptimizerState::Adagrad(_) => f.debug_tuple("Adagrad").finish(),
            OptimizerState::Lamb(_) => f.debug_tuple("Lamb").finish(),
            OptimizerState::Lbfgs(_) => f.debug_tuple("Lbfgs").finish(),
            OptimizerState::Adadelta(_) => f.debug_tuple("Adadelta").finish(),
            OptimizerState::Adamax(_) => f.debug_tuple("Adamax").finish(),
            OptimizerState::NAdam(_) => f.debug_tuple("NAdam").finish(),
            OptimizerState::RAdam(_) => f.debug_tuple("RAdam").finish(),
        }
    }
}

impl OptimizerState {
    pub(super) fn new(optimizer: Optimizer) -> Result<Self, AutodiffError> {
        match optimizer {
            Optimizer::Sgd(config) => Ok(OptimizerState::Sgd(Sgd::new(config)?)),
            Optimizer::AdamW(config) => Ok(OptimizerState::AdamW(AdamW::new(config)?)),
            Optimizer::Adam(config) => Ok(OptimizerState::Adam(Adam::new(config)?)),
            Optimizer::RmsProp(config) => Ok(OptimizerState::RmsProp(RmsProp::new(config)?)),
            Optimizer::Adagrad(config) => Ok(OptimizerState::Adagrad(Adagrad::new(config)?)),
            Optimizer::Lamb(config) => Ok(OptimizerState::Lamb(Lamb::new(config)?)),
            Optimizer::Lbfgs(config) => Ok(OptimizerState::Lbfgs(Lbfgs::new(config)?)),
            Optimizer::Adadelta(config) => Ok(OptimizerState::Adadelta(Adadelta::new(config)?)),
            Optimizer::Adamax(config) => Ok(OptimizerState::Adamax(Adamax::new(config)?)),
            Optimizer::NAdam(config) => Ok(OptimizerState::NAdam(NAdam::new(config)?)),
            Optimizer::RAdam(config) => Ok(OptimizerState::RAdam(RAdam::new(config)?)),
        }
    }

    /// 現在の学習率（LR scheduler 連携用。イシュー #1763）。`RmsProp`／
    /// `Adagrad`／`Lamb` は `set_lr` を持たないが `lr()`（`history.lr`
    /// 記録用）は `config().lr` で常に取得できる。`Lbfgs` も
    /// `config().lr` で取得できる（`Lbfgs::set_lr` あり）。
    pub(super) fn lr(&self) -> f32 {
        match self {
            OptimizerState::Sgd(sgd) => sgd.config().lr,
            OptimizerState::AdamW(adamw) => adamw.config().lr,
            OptimizerState::Adam(adam) => adam.config().lr,
            OptimizerState::RmsProp(rmsprop) => rmsprop.config().lr,
            OptimizerState::Adagrad(adagrad) => adagrad.config().lr,
            OptimizerState::Lamb(lamb) => lamb.config().lr,
            OptimizerState::Lbfgs(lbfgs) => lbfgs.config().lr,
            OptimizerState::Adadelta(o) => o.config().lr,
            OptimizerState::Adamax(o) => o.config().lr,
            OptimizerState::NAdam(o) => o.config().lr,
            OptimizerState::RAdam(o) => o.config().lr,
        }
    }

    /// 学習率のみを書き換える（各 optimizer の `set_lr` へ委譲。
    /// イシュー #1763。`Sgd`／`AdamW`／`Adam::set_lr` doc の「PyTorch の
    /// `param_group["lr"]` 書き換えと同じ意味論」節を参照——momentum
    /// バッファ／moment 推定値／`step_count` は一切リセットしない）。
    /// `Lbfgs::set_lr`（イシュー #2172）も同じ意味論（`n_iter`／履歴／
    /// `d`／`t` 等は不変）。
    ///
    /// **`RmsProp`／`Adagrad`／`Lamb`（イシュー #2170）**: いずれも
    /// `set_lr` を持たない値型のため常に `InvalidArgument` を返す。
    /// 呼び出し元 [`Sequential::fit_with_callbacks_named`] は「compiled
    /// optimizer がこの 3 者かつ `callbacks` に
    /// [`super::callbacks::Callback::LrSchedule`] を含む」場合を
    /// バッチループ・モード変更より前の引数検査で既に拒否しているため、
    /// 本 arm は通常到達しない防御的二重化（fail-closed）である。
    fn set_lr(&mut self, new_lr: f32) -> Result<(), AutodiffError> {
        match self {
            OptimizerState::Sgd(sgd) => sgd.set_lr(new_lr),
            OptimizerState::AdamW(adamw) => adamw.set_lr(new_lr),
            OptimizerState::Adam(adam) => adam.set_lr(new_lr),
            OptimizerState::Lbfgs(lbfgs) => lbfgs.set_lr(new_lr),
            OptimizerState::Adadelta(o) => o.set_lr(new_lr),
            OptimizerState::Adamax(o) => o.set_lr(new_lr),
            OptimizerState::NAdam(o) => o.set_lr(new_lr),
            OptimizerState::RAdam(o) => o.set_lr(new_lr),
            OptimizerState::RmsProp(_) | OptimizerState::Adagrad(_) | OptimizerState::Lamb(_) => {
                Err(AutodiffError::InvalidArgument(
                    "OptimizerState::set_lr: RmsProp／Adagrad／Lamb は set_lr を \
                     提供しないため LrSchedule callback と併用できない \
                     （Sequential::fit_with_callbacks_named の引数検査で \
                     通常は事前に拒否される）"
                        .to_string(),
                ))
            }
        }
    }

    /// `params.len() != grads.len()` を各 `step` 実装（`Sgd::step` は
    /// 検査済み）へ委譲する前に、タプルスライスを要求する 5 者
    /// （`AdamW`／`Adam`／`RmsProp`／`Adagrad`／`Lamb::step`）が要求する
    /// `&[(&Tensor, &Tensor)]` への zip 変換自体が短い側で黙って
    /// 切り詰められてしまう（fail-closed 違反）のを防ぐため、ここで
    /// 明示的に事前検査する。
    ///
    /// **`Lbfgs`（イシュー #2172）は本メソッド経由では更新できない**
    /// （closure 駆動の `try_step_closure` のみが更新経路のため、
    /// `(param, grad)` の 1 回評価を前提とする本メソッドのシグネチャに
    /// 収まらない）。[`Sequential::run_fit`] は `OptimizerState::Lbfgs`
    /// を検出した時点でバッチ処理そのものを `lbfgs_batch_step` へ分岐
    /// させ、本メソッドを一切呼ばないため、この arm は通常到達しない
    /// 防御的フォールバック（fail-closed。黙って no-op にしない）。
    pub(super) fn step(
        &mut self,
        params: &[&Tensor<f32>],
        grads: &[&Tensor<f32>],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        if params.len() != grads.len() {
            return Err(AutodiffError::InvalidArgument(format!(
                "optimizer step: params.len() ({}) != \
                 grads.len() ({})",
                params.len(),
                grads.len()
            )));
        }
        match self {
            OptimizerState::Sgd(sgd) => sgd.step(params, grads),
            OptimizerState::AdamW(adamw) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                adamw.step(&pairs)
            }
            OptimizerState::Adam(adam) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                adam.step(&pairs)
            }
            OptimizerState::RmsProp(rmsprop) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                rmsprop.step(&pairs)
            }
            OptimizerState::Adagrad(adagrad) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                adagrad.step(&pairs)
            }
            OptimizerState::Lamb(lamb) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                lamb.step(&pairs)
            }
            OptimizerState::Adadelta(o) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                o.step(&pairs)
            }
            OptimizerState::Adamax(o) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                o.step(&pairs)
            }
            OptimizerState::NAdam(o) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                o.step(&pairs)
            }
            OptimizerState::RAdam(o) => {
                let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> =
                    params.iter().copied().zip(grads.iter().copied()).collect();
                o.step(&pairs)
            }
            OptimizerState::Lbfgs(_) => Err(AutodiffError::InvalidArgument(
                "OptimizerState::step: Lbfgs は closure 駆動の \
                 try_step_closure のみで更新するため、この汎用 step 経由の \
                 呼び出しには非対応（Sequential::run_fit は Lbfgs 専用の \
                 lbfgs_batch_step 経路へ分岐する）"
                    .to_string(),
            )),
        }
    }

    /// [`Self::step`] の param groups 版（イシュー #2553。決定記録
    /// `docs/autodiff-param-groups-decision.md` §9）。各 optimizer の
    /// `ParamGroupStep::step_with_groups` へ委譲する。groups の検証違反は
    /// optimizer 状態を変える前に `InvalidArgument` で返る。`Lbfgs` は
    /// `compile_with_param_groups` が拒否済みのため通常到達しない防御的拒否。
    fn step_grouped(
        &mut self,
        params: &[&Tensor<f32>],
        grads: &[&Tensor<f32>],
        groups: &[ParamGroup],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        match self {
            OptimizerState::Sgd(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::AdamW(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Adam(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::RmsProp(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Adagrad(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Lamb(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Adadelta(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Adamax(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::NAdam(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::RAdam(o) => o.step_with_groups(params, grads, groups),
            OptimizerState::Lbfgs(_) => Err(AutodiffError::InvalidArgument(
                "OptimizerState::step_grouped: Lbfgs は param groups と併用できない \
                 （compile_with_param_groups が compile 時に拒否する）"
                    .to_string(),
            )),
        }
    }

    /// `groups` が空なら既存の [`Self::step`]（`compile()` 経路と bit 一致）、
    /// 空でなければ [`Self::step_grouped`] を呼ぶ。`run_fit` と functional の
    /// 全 optimizer step 呼び出しがこの入口を通る（groups の迂回経路を作らない。
    /// `Compiled::param_groups` と同じフィールド単位の借用で呼べる形にしている）。
    pub(super) fn step_dispatch(
        &mut self,
        params: &[&Tensor<f32>],
        grads: &[&Tensor<f32>],
        groups: &[ParamGroup],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        if groups.is_empty() {
            self.step(params, grads)
        } else {
            self.step_grouped(params, grads, groups)
        }
    }

    /// compiled optimizer が `set_lr` を持たない 3 者（`RmsProp`／
    /// `Adagrad`／`Lamb`。イシュー #2170）かどうか（`callbacks` に
    /// [`super::callbacks::Callback::LrSchedule`] が含まれる場合の
    /// fail-closed 拒否判定に使う。`OptimizerState::set_lr` doc 参照）。
    /// `Lbfgs`（イシュー #2172）は `set_lr` を持つため対応（`true`）。
    fn supports_lr_schedule(&self) -> bool {
        // 網羅 match（肯定形）。`set_lr` を持たない variant が将来足されたとき
        // fail-open にならないようコンパイルエラーで気付けるようにする（#3757 論点 6）。
        match self {
            OptimizerState::Sgd(_)
            | OptimizerState::AdamW(_)
            | OptimizerState::Adam(_)
            | OptimizerState::Lbfgs(_)
            | OptimizerState::Adadelta(_)
            | OptimizerState::Adamax(_)
            | OptimizerState::NAdam(_)
            | OptimizerState::RAdam(_) => true,
            OptimizerState::RmsProp(_) | OptimizerState::Adagrad(_) | OptimizerState::Lamb(_) => {
                false
            }
        }
    }
}

/// [`Sequential::compiled`] が保持する optimizer／loss の組
/// （非公開・`pub(super)` で `sequential.rs` からのみ到達可能）。
#[derive(Debug)]
pub(super) struct Compiled {
    pub(super) optimizer: OptimizerState,
    pub(super) loss: Loss,
    /// [`Sequential::compile_with_amp`] で設定された AMP 状態（既定
    /// `None`。イシュー #1961）。`GradScaler` は fit 呼び出しをまたいで
    /// 継続する状態のため `FitConfig`（`Copy`＋`Eq` 導出済み）ではなく
    /// ここに保持する（`optimizer` と同じ理由）。
    pub(super) amp: Option<AmpState>,
    /// [`Sequential::compile_with_param_groups`] で渡された param groups
    /// （イシュー #2553。既定は空 = 従来の `compile()` 経路）。step 時の検証
    /// （`resolve_slot_hparams`）が使うため compile 時には中身を検証しない。
    /// `save_model`／`load_model` で保存・復元される（#3835。決定記録 §18）。
    pub(super) param_groups: Vec<ParamGroup>,
    /// compile 時点の optimizer config の lr の控え（イシュー #3834・決定記録
    /// §15.0／§15.3）。`Callback::LrSchedule` と param groups の併用時に、
    /// epoch 開始時の group の有効 lr を `group.lr × (現在の optimizer lr ／
    /// base_lr)` で求める分母になる。epoch ごとに `set_lr` で上書きされる
    /// `optimizer.lr()` は基準にできないため別に持つ（`LrScheduler` trait は
    /// 破壊的変更になるため拡張しない）。
    pub(super) base_lr: f32,
}

/// `save_model` が取り出す compile 状態の写し（イシュー #2372）。
///
/// `optimizer` は `set_lr` 反映後の**現在の config**、`optimizer_state` は
/// `OptimizerStateDict::state_dict()` のキー（`optimizer.` 接頭辞なし）そのまま。
/// `Lbfgs`（#2373）は `Lbfgs::state_dict()`（接頭辞なしキー）と履歴ペア件数
/// `lbfgs_history_len`（`Lbfgs` のときだけ `Some`。load 側の照合・`load_state_dict` の
/// `expected_history_len` に使う）を持つ。AMP との併用は `compile_with_amp` が拒否済みで、
/// 保存・復元の両側でも `amp` が `Some` の `Lbfgs` を拒否する。
pub(super) struct CompiledSnapshot {
    pub(super) loss: Loss,
    pub(super) optimizer: Optimizer,
    pub(super) optimizer_state: HashMap<String, Tensor<f32>>,
    pub(super) lbfgs_history_len: Option<usize>,
    pub(super) amp: Option<AmpSnapshot>,
    /// [`Sequential::compile_with_param_groups`] 系の param groups（#3835。空 = 従来経路）。
    /// manifest の `compiled.param_groups`（CSR 形。決定記録 §18）へ往復する。
    pub(super) param_groups: Vec<ParamGroup>,
    /// 保存時点の [`Compiled::base_lr`]（#3835）。manifest には書かず、`LrSchedule` で lr が
    /// 変わった後の groups 付き保存を `from_snapshot` が拒否する判定にだけ使う（決定記録 §18.12）。
    pub(super) base_lr: f32,
}

/// [`CompiledSnapshot`] の AMP 部分（`GradScaler` の save 時点の状態）。
pub(super) struct AmpSnapshot {
    pub(super) dtype: AmpDType,
    pub(super) grad_scaler_config: GradScalerConfig,
    pub(super) scale: f32,
    pub(super) growth_tracker: u64,
}

impl Sequential {
    /// compile 状態を取り出す（未 compile は `None`）。`save_model` から呼ばれる。
    /// 本体は [`snapshot_of_compiled`]（Functional モデルの保存〈#2667〉と共有する自由関数）。
    pub(super) fn snapshot_compiled(&self) -> Result<Option<CompiledSnapshot>, AutodiffError> {
        self.compiled.as_ref().map(snapshot_of_compiled).transpose()
    }

    /// 訓練対象パラメータの shape 列（`Lbfgs::load_state_dict` の `slot_shapes`）。
    fn lbfgs_slot_shapes(&self) -> Vec<Vec<usize>> {
        self.trainable_parameters()
            .iter()
            .map(|p| p.shape().to_vec())
            .collect()
    }

    /// 保存側の「書いたものは読める」検証（#2373）。`Lbfgs` の snapshot を新しい `Lbfgs` へ
    /// 試験復元する。`check_slot_shapes` は `state.` 接頭辞のキーしか見ないため `Lbfgs` には
    /// 効かず、fit 後の `add_*` によるパラメータ構成のずれや非有限の状態を保存前に拒否する
    /// ために `model_io::prepare_save` が呼ぶ。`Lbfgs` 以外は何もしない。
    pub(super) fn check_lbfgs_restorable(
        &self,
        snap: &CompiledSnapshot,
    ) -> Result<(), AutodiffError> {
        let Optimizer::Lbfgs(config) = snap.optimizer else {
            return Ok(());
        };
        let Some(n) = snap.lbfgs_history_len else {
            return Err(AutodiffError::InvalidArgument(
                "Lbfgs の snapshot に履歴件数がありません".to_string(),
            ));
        };
        Lbfgs::new(config)?.load_state_dict(
            snap.optimizer_state.clone(),
            &self.lbfgs_slot_shapes(),
            n,
        )
    }

    /// [`Self::snapshot_compiled`] の写しから compile 状態を復元する（`load_model` から呼ばれる）。
    ///
    /// construct-before-assign: optimizer の構築・状態の load・GradScaler の復元が
    /// すべて成功してから `self.compiled` へ代入する（失敗時は変更しない）。本体は
    /// [`compiled_from_snapshot`]（Functional モデルの復元〈#2667〉と共有する自由関数）。
    pub(super) fn restore_compiled(&mut self, snap: CompiledSnapshot) -> Result<(), AutodiffError> {
        let slot_shapes = self.lbfgs_slot_shapes();
        self.compiled = Some(compiled_from_snapshot(snap, &slot_shapes)?);
        Ok(())
    }
}

/// `compiled`（optimizer／loss／AMP）の写しを作る（`Sequential::snapshot_compiled` の本体）。
/// Functional モデルの保存（`model_io::functional_io`。イシュー #2667）も共有する。
///
/// `config()` は `set_lr` 反映後の現在値を返す（LR scheduler の書き換えを含む）。
pub(super) fn snapshot_of_compiled(compiled: &Compiled) -> Result<CompiledSnapshot, AutodiffError> {
    let (optimizer, optimizer_state, lbfgs_history_len) = match &compiled.optimizer {
        OptimizerState::Sgd(o) => (Optimizer::Sgd(*o.config()), o.state_dict()?, None),
        OptimizerState::AdamW(o) => (Optimizer::AdamW(*o.config()), o.state_dict()?, None),
        OptimizerState::Adam(o) => (Optimizer::Adam(*o.config()), o.state_dict()?, None),
        OptimizerState::RmsProp(o) => (Optimizer::RmsProp(*o.config()), o.state_dict()?, None),
        OptimizerState::Adagrad(o) => (Optimizer::Adagrad(*o.config()), o.state_dict()?, None),
        OptimizerState::Lamb(o) => (Optimizer::Lamb(*o.config()), o.state_dict()?, None),
        OptimizerState::Adadelta(o) => (Optimizer::Adadelta(*o.config()), o.state_dict()?, None),
        OptimizerState::Adamax(o) => (Optimizer::Adamax(*o.config()), o.state_dict()?, None),
        OptimizerState::NAdam(o) => (Optimizer::NAdam(*o.config()), o.state_dict()?, None),
        OptimizerState::RAdam(o) => (Optimizer::RAdam(*o.config()), o.state_dict()?, None),
        OptimizerState::Lbfgs(o) => (
            Optimizer::Lbfgs(*o.config()),
            o.state_dict()?,
            Some(o.history_len()),
        ),
    };
    let amp = compiled.amp.as_ref().map(|a| AmpSnapshot {
        dtype: a.amp_dtype,
        grad_scaler_config: a.grad_scaler_config,
        scale: a.scaler.scale(),
        growth_tracker: a.scaler.growth_tracker(),
    });
    Ok(CompiledSnapshot {
        loss: compiled.loss,
        optimizer,
        optimizer_state,
        lbfgs_history_len,
        amp,
        param_groups: compiled.param_groups.clone(),
        base_lr: compiled.base_lr,
    })
}

/// [`snapshot_of_compiled`] の写しから [`Compiled`] を構築する（`Sequential::restore_compiled` の
/// 本体。値の範囲検証は各コンストラクタ〈`*::new`・`grad_scaler_from_state`〉へ委ねる）。
/// `slot_shapes` は訓練対象パラメータの shape 列で `Lbfgs::load_state_dict` だけが使う。
/// `Lbfgs`（#2373）は `load_state_dict` が履歴件数・shape・有限性・到達可能性を検証する。
pub(super) fn compiled_from_snapshot(
    snap: CompiledSnapshot,
    slot_shapes: &[Vec<usize>],
) -> Result<Compiled, AutodiffError> {
    let CompiledSnapshot {
        loss,
        optimizer,
        optimizer_state,
        lbfgs_history_len,
        amp,
        param_groups,
        base_lr: _,
    } = snap;
    // 多層防御: 履歴件数は Lbfgs のときだけ持つ。AMP との併用は compile_with_amp が拒否する組合せ。
    let is_lbfgs = matches!(optimizer, Optimizer::Lbfgs(_));
    if is_lbfgs != lbfgs_history_len.is_some() || (is_lbfgs && amp.is_some()) {
        return Err(AutodiffError::InvalidArgument(
            "Sequential の compile 状態の復元: Lbfgs の履歴件数・AMP の組合せが不正です"
                .to_string(),
        ));
    }
    let mut state = OptimizerState::new(optimizer)?;
    match &mut state {
        OptimizerState::Sgd(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::AdamW(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Adam(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::RmsProp(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Adagrad(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Lamb(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Adadelta(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Adamax(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::NAdam(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::RAdam(o) => o.load_state_dict(optimizer_state)?,
        OptimizerState::Lbfgs(o) => {
            o.load_state_dict(optimizer_state, slot_shapes, lbfgs_history_len.unwrap_or(0))?
        }
    }
    let amp = match amp {
        None => None,
        Some(a) => Some(AmpState {
            dtype: a.dtype.to_scalar_dtype(),
            amp_dtype: a.dtype,
            grad_scaler_config: a.grad_scaler_config,
            scaler: grad_scaler_from_state(a.grad_scaler_config, a.scale, a.growth_tracker)?,
        }),
    };
    // 読込後の基準 lr は復元した現在 lr（決定記録 §15.12 の申し送り）。groups は絶対値で
    // 保存されるため、保存時に現在 lr ≠ compile 時 lr の状態は `from_snapshot` が拒否済み
    // （§18.12。読込後に倍率が 1 へ戻って黙って学習率が変わるのを防ぐ）。
    let base_lr = state.lr();
    Ok(Compiled {
        optimizer: state,
        loss,
        amp,
        // 保存された groups（空なら従来経路）。値の検証は parse 側と `check_param_group_slots`。
        param_groups,
        base_lr,
    })
}

/// 未 compile のモデルへ `fit`／`evaluate` を呼んだ場合の共通エラー。
fn not_compiled(method: &str) -> AutodiffError {
    AutodiffError::InvalidArgument(format!(
        "Sequential::{method}: compile() が呼ばれていない（optimizer／loss が未設定）"
    ))
}

/// `Sequential::fit_with_train_step` へ渡すカスタム学習 step フックの型
/// （イシュー #2568・親 #2499。Keras `Model.train_step()` 相当）。
///
/// 引数は `(&Sequential, x_batch, y_batch, &mut TrainStepOptimizer)`。
/// `&Sequential`（`&mut` ではない）にしているのは、フック内からの
/// `compile`／`fit`／`set_training` 再入を型で防ぐため。パラメータ更新は
/// [`TrainStepOutput::with_updated`] で返し、`fit_with_train_step` 側が
/// `apply_parameters`（個数・shape 検査付き）で反映する。`FnMut` なので
/// 状態を持つクロージャも渡せる。型エイリアスは `T: FitTarget` 境界を
/// 持たない（強制されないため）。境界は `fit_with_train_step` 側にある。
pub type TrainStepFn<'h, T> = dyn FnMut(
        &Sequential,
        &Tensor<f32>,
        &Tensor<T>,
        &mut TrainStepOptimizer<'_>,
    ) -> Result<TrainStepOutput, AutodiffError>
    + 'h;

/// [`TrainStepFn`] へ渡される optimizer ハンドル（イシュー #2568）。
/// `compile` で選んだ optimizer の内部状態（momentum・step_count 等）を
/// 借用し、`step`／`lr` だけを公開する。構築は facade 内部のみで、
/// 公開コンストラクタ・`set_lr`・派生 trait は持たない
/// （`docs/compat-train-step-hook-decision.md` §8.1）。
pub struct TrainStepOptimizer<'a> {
    state: &'a mut OptimizerState,
    /// epoch 開始時の有効 param groups（#2553。#3834 で学習率スケジュールの倍率を反映。空なら従来どおり `step`）。
    groups: &'a [ParamGroup],
}

impl TrainStepOptimizer<'_> {
    /// optimizer を 1 step 進め、更新後パラメータを新しい `Vec` で返す
    /// （モデルは書き換えない。反映は [`TrainStepOutput::with_updated`] で
    /// 返して `fit_with_train_step` に任せる）。
    ///
    /// `params`／`grads` は位置対応で、`Sequential::trainable_parameters`／
    /// `SequentialVars::trainable_grads` と同じ順序契約。長さ不一致は
    /// `InvalidArgument`（黙って切り詰めない）。呼ぶたびに optimizer の
    /// 内部状態（momentum・step_count 等）が進む。1 バッチ内の呼び出し
    /// 回数に制限はない。
    ///
    /// # Errors
    ///
    /// 長さ不一致・optimizer 内部の検査失敗で `AutodiffError` を返す。
    pub fn step(
        &mut self,
        params: &[&Tensor<f32>],
        grads: &[&Tensor<f32>],
    ) -> Result<Vec<Tensor<f32>>, AutodiffError> {
        self.state.step_dispatch(params, grads, self.groups)
    }

    /// 現在の学習率。epoch 開始時に `LrSchedule` callback が同期した値。
    #[must_use]
    pub fn lr(&self) -> f32 {
        self.state.lr()
    }
}

/// [`TrainStepFn`] の戻り値（イシュー #2568）。そのバッチの損失スカラーと、
/// 任意の更新後パラメータを持つ。フィールドは非公開で、`new`／
/// `with_updated` でのみ構築する（`#[non_exhaustive]`）。
#[non_exhaustive]
pub struct TrainStepOutput {
    loss: f32,
    updated: Option<Vec<Tensor<f32>>>,
}

impl TrainStepOutput {
    /// 損失 `loss` だけを持つ出力を作る（更新スキップ。パラメータは
    /// 変更されず、損失のみ `History.loss` の集計へ合流する）。
    #[must_use]
    pub fn new(loss: f32) -> Self {
        Self {
            loss,
            updated: None,
        }
    }

    /// 更新後パラメータ（`TrainStepOptimizer::step` の戻り値等。位置は
    /// `trainable_parameters` と同順）を持たせる。反映時に個数・shape が
    /// 検査される。
    #[must_use]
    pub fn with_updated(mut self, params: Vec<Tensor<f32>>) -> Self {
        self.updated = Some(params);
        self
    }
}

/// [`CustomStepHook`] の戻り値（`clippy::type_complexity` 回避。損失と任意の更新後パラメータ）。
type CustomStepOutcome = Result<(f32, Option<Vec<Tensor<f32>>>), AutodiffError>;

/// カスタム学習 step フック（イシュー #2184・親 #2131。Keras
/// `Model.train_step()` 相当）。[`Sequential::run_fit`] の既定バッチ
/// 処理（`bind → forward → T::loss_for → backward → trainable_grads →
/// optimizer.step → apply_parameters`）を、このフックの呼び出しへ
/// 丸ごと差し替える。
///
/// 本エイリアス自体は `pub` にしない crate 内部専用の型で、公開入口
/// [`Sequential::fit_with_train_step`]（イシュー #2568）が公開型
/// （[`TrainStepFn`]／[`TrainStepOptimizer`]／[`TrainStepOutput`]）を
/// 本型へ写す shim クロージャ経由で委譲する
/// （`docs/compat-train-step-hook-decision.md` §8.1）。
///
/// 引数は `(&Sequential, x_batch, y_batch, &mut OptimizerState)`。
/// `&Sequential`（`&mut` ではない）にしているのは、フック内から
/// `compile`／`fit`／`set_training` を再入呼び出しする事故を型で防ぐ
/// ため——`&Sequential` からは `apply_parameters`（`&mut self` 必須）を
/// 呼べないため、パラメータ更新は戻り値の `Option<Vec<Tensor<f32>>>`
/// 経由で [`Sequential::run_fit`] 側が行う（`Some` で反映・`None` で
/// スキップ。AMP の非有限勾配スキップと同じ意味論）。戻り値タプルの
/// 第 1 要素はそのバッチの損失スカラーで、既存経路と同じ
/// サンプル数重み付き平均集計（`weighted_sum += loss as f64 * n_batch
/// as f64`）へそのまま合流する。
///
/// `FnMut`（`Fn` ではない）にしているのは、状態を持つ自作 optimizer や
/// 呼び出し回数の計測など、呼び出しごとに内部状態を変える利用を許す
/// ため。
type CustomStepHook<'h, T> = dyn FnMut(
        &Sequential,
        &Tensor<f32>,
        &Tensor<T>,
        &mut OptimizerState,
        &[ParamGroup],
    ) -> CustomStepOutcome
    + 'h;

/// 勾配累積（イシュー #2180）: `acc`（累積中の勾配。位置は
/// [`Sequential::trainable_grads`] と同じ順序契約）へ `grads`（このマイクロ
/// バッチの勾配）を要素ごとに f32 で逐次加算する（`acc[i] += grads[i]`。
/// PyTorch `.grad +=` と同じ意味論——[`crate::Tape::backward_accumulate`]
/// が使う `vjp_elementwise_add`〈f32 の `a + b`〉と同じ数値形式。
/// `docs/autodiff-retain-graph-accumulate-decision.md`）。正規化（`N` で
/// 割る処理）は行わない。
///
/// `.claude/rules/coding-rust.md` の「勾配の長軸縮約は `f64` アキュムレータ」
/// 原則は、カーネル内の行方向縮約（dw・bias・rstd 等、1 要素あたり多数の
/// 項を畳み込む縮約）が対象であり、本関数は縮約済みの勾配テンソルを
/// 高々 `accumulate_steps` 回（実用上小さい回数）だけ足すだけのホスト側
/// 加算のため対象外——新たな `f64` アキュムレータ契約は導入しない。
///
/// 新しい `Vec` を組み立て終えてから `*acc` へ書き戻す（原子的。途中で
/// shape 不一致等により失敗しても `acc` は変更前のまま残る）。累積
/// バッファ・加算結果バッファの確保（`try_reserve_exact`）が失敗した
/// 場合は非アロケーションな `AutodiffError::Shape(ShapeError::
/// ElementCountOverflow)`（`super::alloc_failed`。イシュー #2249）を
/// 返す。長さ不一致・shape 不一致（内部不変条件違反）は引き続き
/// `InvalidArgument` を使う。
fn accumulate_grads_into(
    acc: &mut Vec<Tensor<f32>>,
    grads: &[&Tensor<f32>],
    method: &str,
) -> Result<(), AutodiffError> {
    if acc.len() != grads.len() {
        return Err(AutodiffError::InvalidArgument(format!(
            "Sequential::{method}: 勾配累積バッファの長さ ({}) が今回の \
             勾配数 ({}) と一致しない（内部不変条件違反）",
            acc.len(),
            grads.len()
        )));
    }
    let mut next: Vec<Tensor<f32>> = Vec::new();
    next.try_reserve_exact(acc.len())
        .map_err(|_| super::alloc_failed())?;
    for (a, g) in acc.iter().zip(grads.iter()) {
        if a.shape() != g.shape() {
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: 勾配累積の shape が一致しない \
                 (累積側: {:?}, 今回: {:?})",
                a.shape(),
                g.shape()
            )));
        }
        let a_slice = a.host_slice();
        let g_slice = g.host_slice();
        let mut summed: Vec<f32> = Vec::new();
        summed
            .try_reserve_exact(a_slice.len())
            .map_err(|_| super::alloc_failed())?;
        summed.extend(a_slice.iter().zip(g_slice.iter()).map(|(x, y)| x + y));
        next.push(Tensor::new(summed, a.shape())?);
    }
    *acc = next;
    Ok(())
}

/// optimizer へ渡す直前の勾配に非有限値（NaN／±inf）がないことを確認する。
///
/// 呼び出し元は `run_fit` のみ。検査位置は 2 系統:
/// (a) 重み付き fit（`fit_with_weights` の非既定重み。イシュー #2564・レビュー指摘 #2823）では
/// 各マイクロバッチの `grad_refs`（内部層 overflow の `inf × 0`）と、累積境界・epoch 末端数
/// flush の累積勾配の 2 段、(b) 重みなしを含む累積経路（`accumulate_steps > 1`。イシュー
/// #2855）では累積境界・epoch 末端数 flush の累積勾配のみ（各マイクロバッチが有限でも
/// [`accumulate_grads_into`] の f32 加算で overflow しうるため）。
/// `weighted` はエラー文言の主語と原因だけを切り替える（重み付きの文言は #2823 のまま不変）。
/// 失敗は更新前に `InvalidArgument` を返すだけで、パラメータ・optimizer 状態へ触れない。
fn ensure_finite_grads<'a>(
    grads: impl IntoIterator<Item = &'a Tensor<f32>>,
    method: &str,
    stage: &str,
    weighted: bool,
) -> Result<(), AutodiffError> {
    if grads
        .into_iter()
        .any(|g| g.host_slice().iter().any(|v| !v.is_finite()))
    {
        return Err(AutodiffError::InvalidArgument(if weighted {
            format!(
                "Sequential::{method}: 重み付き損失の勾配（{stage}）に非有限値（NaN／inf）が\
                 含まれるためパラメータ更新を拒否した（重み×勾配の overflow の疑い）"
            )
        } else {
            format!(
                "Sequential::{method}: 累積勾配（{stage}）に非有限値（NaN／inf）が\
                 含まれるためパラメータ更新を拒否した（勾配累積の f32 加算 overflow の疑い）"
            )
        }));
    }
    Ok(())
}

/// L-BFGS（イシュー #2172・親 #2131。2026-09-27 所有者承認）: 1 バッチ
/// あたりの outer step を 1 回実行する（[`Sequential::run_fit`] の
/// `OptimizerState::Lbfgs` 分岐から呼ばれる）。
///
/// 手順（`docs/autodiff-lbfgs-decision.md` §9・`crates/facade/tests/
/// compat_sequential_lbfgs_manual.rs::lbfgs_step_with_closure` と同じ
/// fail-closed 復元契約）:
///
/// 1. [`Sequential::trainable_parameters`] を snapshot として保持する。
/// 2. `lbfgs.try_step_closure` へ snapshot と closure を渡す。closure は
///    呼ばれるたびに `model.apply_parameters(trial)`（trial パラメータの
///    書き込み）→ `bind` → `forward_with_precision`（AMP 非対応のため
///    低精度 dtype は常に `None`）→ `T::loss_for` → `tape.backward` →
///    `trainable_grads` の owned clone、を行い `(損失, 勾配列)` を返す
///    （既存の非 L-BFGS 経路と同じ演算列。`nn::Dropout`／`BatchNorm` の
///    RNG・running stats は closure 評価のたびに更新される——PyTorch と
///    同じ意味論であり拒否しない。`compat::training::Optimizer::Lbfgs`
///    doc「Dropout／BatchNorm」相当の注記）。
/// 3. `Ok(updated)`: `model.apply_parameters(updated)` を行い、
///    `lbfgs.last_loss()`（その step の**初回評価**損失。PyTorch
///    `orig_loss` 相当）を返す。
/// 4. `Err(e)`: closure が既に trial パラメータを書き込んでいる可能性が
///    あるため、必ず `model.apply_parameters(snapshot)` で復元してから
///    `e` を返す（trainable params のみ復元——running stats は他
///    optimizer の失敗経路と同じく復元しない）。
fn lbfgs_batch_step<T: FitTarget>(
    model: &mut Sequential,
    lbfgs: &mut Lbfgs,
    loss: Loss,
    x_batch: &Tensor<f32>,
    y_batch: &Tensor<T>,
    method: &str,
) -> Result<f32, AutodiffError> {
    let snapshot: Vec<Tensor<f32>> = model.trainable_parameters().into_iter().cloned().collect();

    let result = lbfgs.try_step_closure(&snapshot, |trial| {
        model.apply_parameters(trial.to_vec())?;
        let tape = crate::tape();
        let bound = model.bind(&tape);
        let x_var = tape.var(x_batch);
        let pred = bound.forward_with_precision(&tape, &x_var, None)?;
        let loss_var = T::loss_for(loss, &tape, &pred, y_batch)?;
        let loss_scalar = loss_var.to_tensor().get(&[]).ok_or_else(|| {
            AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: loss の shape が [] ではない\
                 （loss 演算の契約違反）"
            ))
        })?;
        let grads = tape.backward(&loss_var)?;
        let grad_refs = bound.trainable_grads(&grads)?;
        let grads_owned: Vec<Tensor<f32>> = grad_refs.into_iter().cloned().collect();
        Ok((loss_scalar, grads_owned))
    });

    match result {
        Ok(updated) => {
            model.apply_parameters(updated)?;
            lbfgs.last_loss().ok_or_else(|| {
                AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: Lbfgs::try_step_closure 成功後に \
                     last_loss が None（内部不変条件違反）"
                ))
            })
        }
        Err(err) => {
            // closure が既に試行パラメータを書き込んでいる可能性が
            // あるため、元のエラーを返す前に snapshot へ復元する
            // （fail-closed。復元自体が失敗した場合は復元エラーを
            // 優先して返す——`self.compiled` 書き戻し等、他の復元処理と
            // 同じ「復元不能は隠さず表に出す」方針）。
            model.apply_parameters(snapshot)?;
            Err(err)
        }
    }
}

impl Sequential {
    /// optimizer／loss を設定する（Keras `model.compile(optimizer, loss)`
    /// 相当）。ハイパーパラメータ検証（`lr < 0.0` 等）は各
    /// optimizer の `*::new` へ委譲する。
    ///
    /// 既に compile 済みのモデルへ再度呼ぶと、それまでの optimizer
    /// 状態（momentum バッファ・m/v 等）を破棄して新しい `optimizer`／
    /// `loss` へ置き換える（Keras の再 `compile()` と同じ挙動）。
    pub fn compile(&mut self, optimizer: Optimizer, loss: Loss) -> Result<(), AutodiffError> {
        let optimizer_state = OptimizerState::new(optimizer)?;
        let base_lr = optimizer_state.lr();
        self.compiled = Some(Compiled {
            optimizer: optimizer_state,
            loss,
            amp: None,
            param_groups: Vec::new(),
            base_lr,
        });
        Ok(())
    }

    /// [`Self::compile`] の param groups 版（イシュー #2553・親 #2499。層別の
    /// 学習率・weight decay。PyTorch の `param_groups` 相当。形は決定記録
    /// `docs/autodiff-param-groups-decision.md` §9.2・§9.3、承認はルート #2499 の
    /// コメント〈issuecomment-6033824965〉）。
    ///
    /// `param_groups` を [`Self::fit`] 系の全 optimizer step へ適用する。groups が
    /// 空（`&[]`）なら [`Self::compile`] と同じ経路を通り bit 一致する。
    ///
    /// # スロット添字
    ///
    /// [`crate::optim::ParamGroup`] の `params` は、step に渡る
    /// [`Self::trainable_parameters`] の位置（スロット添字）。これは
    /// [`Self::named_parameters`] の列挙位置と同じ（層順・層内は weight → bias）。
    /// どのグループにも属さないスロットは optimizer の config（`lr`・
    /// `weight_decay`）を使う。
    ///
    /// # 検証の時点
    ///
    /// compile 後に層を足せるため、compile 時は groups の中身を検証しない。
    /// [`Self::fit`] 系の入口で範囲外の添字（スロット数以上）を拒否し、step 時に
    /// 空 `params`・重複・非有限・負値を optimizer 状態を変える前に拒否する。
    ///
    /// 公開面（本メソッドが `impl Sequential` 内に 1 件だけ存在すること）は
    /// `crates/facade/tests/api_surface.rs` の
    /// `facade_param_groups_public_surface_matches_approved_contract`（#2554）が固定している。
    ///
    /// # 学習率スケジュールとの関係
    ///
    /// `Callback::LrSchedule`（[`Self::fit_with_callbacks`] 系。決定記録
    /// `docs/autodiff-param-groups-decision.md` §15）は、全 group 共通の倍率として働く。
    /// epoch 開始時の group の有効 lr は `group.lr × (現在の optimizer lr ／ base_lr)`
    /// （f64 で計算し最後に 1 回だけ f32 へ downcast）。`base_lr` は compile 時の
    /// optimizer config の lr。
    ///
    /// - `weight_decay` には倍率を掛けない。`lr = 0` の group は 0 のまま（凍結を保つ）。
    /// - `base_lr` が 0 または非有限のとき、groups とスケジュールの併用は fit 入口で
    ///   `InvalidArgument`（スケジュールなしなら従来どおり動く）。
    /// - `History::lr` は従来どおり同期後の optimizer の lr で、group の lr は
    ///   `group.lr × history.lr[e] ／ base_lr` で導ける。
    /// - スケジュールつき fit の後の素の [`Self::fit`] でも倍率は持ち越される
    ///   （グループ外スロットが現在の optimizer lr を使うのと同じ）。
    /// - 加法項を持つスケジュール（`eta_min > 0` の Cosine・CyclicLr・OneCycleLr・
    ///   Plateau の下限など）が PyTorch の group ごとの評価と一致するかは**未確認**。
    /// - AMP 版（[`Self::compile_with_amp_and_param_groups`]）では引き続き拒否する。
    /// - `Lbfgs`・`Callback::Swa`・`set_lr` を持たない 3 種（`RmsProp`／`Adagrad`／
    ///   `Lamb`）の扱いは不変。
    ///
    /// # 制約
    ///
    /// - `Optimizer::Lbfgs` と空でない groups は併用できない。
    /// - AMP と併用するときは [`Self::compile_with_amp_and_param_groups`] を使う
    ///   （本メソッドは AMP なし）。
    /// - groups が空でないときの `Callback::LrSchedule` は共通倍率で受理する
    ///   （次節「学習率スケジュールとの関係」）。`History::lr` の意味は従来どおり
    ///   optimizer の config の学習率。
    /// - groups が空でない compile 状態も `save_model`／`load_model` で保存・復元される
    ///   （形式は決定記録 §18。manifest の `compiled.param_groups`、`format_version` は据え置き）。
    ///   ただし `Callback::LrSchedule` で lr が compile 時から変わった後の保存は
    ///   `ModelIoError::UnsupportedModel`（groups は絶対値で保存され、読込後に倍率が 1 へ
    ///   戻って学習率が黙って変わるため。§18.12）。groups 付きファイルは 0.13.0 以前の
    ///   リーダーでは読めない（fail-closed。`docs/migration/0.14.0.md`）。
    /// - [`Self::fit_with_train_step`] のフック内 `opt.step` には epoch 開始時の
    ///   有効 groups（学習率スケジュールの倍率を反映）が適用される（スロット添字は
    ///   `step` に渡した `params` の位置）。
    /// - 再 compile は groups も置き換える。下流が同名メソッドを自前 trait で
    ///   `Sequential` に実装していると、この inherent メソッドが優先される。
    ///
    /// # Errors
    ///
    /// `Lbfgs` と空でない groups の併用、optimizer のハイパーパラメータ検証違反で
    /// `InvalidArgument`。失敗時は `self.compiled` を変更しない。
    ///
    /// # Examples
    ///
    /// 1 層目を `lr = 0`・`weight_decay = 0` のグループへ入れて凍結する。
    ///
    /// ```
    /// use fandhe_ai::Tensor;
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::{ParamGroup, SgdConfig};
    ///
    /// let mut model = Sequential::new()
    ///     .add_linear(2, 3, 1)
    ///     .unwrap()
    ///     .add_relu()
    ///     .add_linear(3, 1, 2)
    ///     .unwrap();
    /// // named_parameters の列挙位置がスロット添字（"0." 接頭辞 = 1 層目）。
    /// let first_layer: Vec<usize> = model
    ///     .named_parameters()
    ///     .iter()
    ///     .enumerate()
    ///     .filter_map(|(i, (name, _))| name.starts_with("0.").then_some(i))
    ///     .collect();
    /// let frozen = ParamGroup::new(first_layer.clone(), 0.0, 0.0);
    /// model
    ///     .compile_with_param_groups(
    ///         Optimizer::Sgd(SgdConfig::new(0.1)),
    ///         Loss::Mse,
    ///         &[frozen],
    ///     )
    ///     .unwrap();
    ///
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &[3, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32, 1.0, 0.5], &[3, 1]).unwrap();
    /// let before: Vec<Vec<f32>> = model
    ///     .trainable_parameters()
    ///     .iter()
    ///     .map(|t| t.as_slice().unwrap().to_vec())
    ///     .collect();
    /// model.fit(&x, &y, FitConfig::new(2, 3)).unwrap();
    /// let after = model.trainable_parameters();
    /// for &i in &first_layer {
    ///     assert_eq!(after[i].as_slice().unwrap(), before[i].as_slice());
    /// }
    /// // 2 層目の bias（グループ外）は config の lr で更新される。
    /// assert_ne!(after[3].as_slice().unwrap(), before[3].as_slice());
    /// ```
    ///
    /// 学習率スケジュール（`StepLr`）と併用すると group の lr も共通倍率で追従する。
    /// 毎 epoch 倍率適用済みの groups で compile し直した場合と bit 一致する
    /// （`Sgd`・momentum なしは状態を持たない）。
    ///
    /// ```
    /// use fandhe_ai::Tensor;
    /// use fandhe_ai::compat::{Callback, FitConfig, Loss, LrSchedule, Optimizer, Sequential};
    /// use fandhe_ai::optim::{ParamGroup, SgdConfig, StepLr};
    ///
    /// let build = || {
    ///     Sequential::new()
    ///         .add_linear(2, 3, 1)
    ///         .unwrap()
    ///         .add_relu()
    ///         .add_linear(3, 1, 2)
    ///         .unwrap()
    /// };
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &[3, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32, 1.0, 0.5], &[3, 1]).unwrap();
    /// // 1 層目（スロット 0・1）だけ lr 0.02 の group にする。
    /// let group = ParamGroup::new(vec![0, 1], 0.02, 0.0);
    ///
    /// let mut model = build();
    /// model
    ///     .compile_with_param_groups(
    ///         Optimizer::Sgd(SgdConfig::new(0.1)),
    ///         Loss::Mse,
    ///         std::slice::from_ref(&group),
    ///     )
    ///     .unwrap();
    /// let mut callbacks = [Callback::LrSchedule(LrSchedule::per_epoch(
    ///     StepLr::new(0.1, 1, 0.5).unwrap(),
    /// ))];
    /// let history = model
    ///     .fit_with_callbacks(&x, &y, FitConfig::new(2, 3), None, &mut callbacks)
    ///     .unwrap();
    /// assert_eq!(history.lr, vec![0.1, 0.05]);
    ///
    /// // 手動側: epoch ごとに「現在 lr」と倍率適用済みの group で compile し直す。
    /// let mut reference = build();
    /// for &cur in &history.lr {
    ///     let scaled = ((0.02f32 as f64) * (cur as f64) / (0.1f32 as f64)) as f32;
    ///     reference
    ///         .compile_with_param_groups(
    ///             Optimizer::Sgd(SgdConfig::new(cur)),
    ///             Loss::Mse,
    ///             &[ParamGroup::new(vec![0, 1], scaled, 0.0)],
    ///         )
    ///         .unwrap();
    ///     reference.fit(&x, &y, FitConfig::new(1, 3)).unwrap();
    /// }
    /// let a = model.trainable_parameters();
    /// let b = reference.trainable_parameters();
    /// for (p, q) in a.iter().zip(b.iter()) {
    ///     assert_eq!(p.as_slice().unwrap(), q.as_slice().unwrap());
    /// }
    /// ```
    ///
    /// groups は `save_model`／`load_model` で保存・復元され、読み込んだモデルの続き
    /// の学習は保存しない連続 `fit` と bit 一致する（形式は決定記録 §18）。
    ///
    /// ```
    /// use fandhe_ai::Tensor;
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential, load_model, save_model};
    /// use fandhe_ai::optim::{ParamGroup, SgdConfig};
    ///
    /// let mut model = Sequential::new()
    ///     .add_linear(2, 3, 1)
    ///     .unwrap()
    ///     .add_relu()
    ///     .add_linear(3, 1, 2)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &[3, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32, 1.0, 0.5], &[3, 1]).unwrap();
    /// model
    ///     .compile_with_param_groups(
    ///         Optimizer::Sgd(SgdConfig::new(0.1)),
    ///         Loss::Mse,
    ///         &[ParamGroup::new(vec![0, 1], 0.02, 0.0)],
    ///     )
    ///     .unwrap();
    /// model.fit(&x, &y, FitConfig::new(2, 3)).unwrap();
    ///
    /// let dir = std::env::temp_dir().join(format!("fandhe_ai_doc_3835_{}", std::process::id()));
    /// let _ = std::fs::remove_dir_all(&dir);
    /// save_model(&model, &dir).unwrap();
    /// let mut restored = load_model(&dir).unwrap();
    /// let _ = std::fs::remove_dir_all(&dir);
    ///
    /// model.fit(&x, &y, FitConfig::new(2, 3)).unwrap();
    /// restored.fit(&x, &y, FitConfig::new(2, 3)).unwrap();
    /// for (p, q) in model
    ///     .trainable_parameters()
    ///     .iter()
    ///     .zip(restored.trainable_parameters().iter())
    /// {
    ///     assert_eq!(p.as_slice().unwrap(), q.as_slice().unwrap());
    /// }
    /// ```
    pub fn compile_with_param_groups(
        &mut self,
        optimizer: Optimizer,
        loss: Loss,
        param_groups: &[ParamGroup],
    ) -> Result<(), AutodiffError> {
        // `OptimizerState::new` より前に拒否（`compile_with_amp` の Lbfgs 拒否と同形）。
        // Lbfgs は closure 駆動で `step_with_groups` を持たない。
        if !param_groups.is_empty() && matches!(optimizer, Optimizer::Lbfgs(_)) {
            return Err(AutodiffError::InvalidArgument(
                "Sequential::compile_with_param_groups: Optimizer::Lbfgs は空でない \
                 param_groups と併用できない（closure 駆動のため step_with_groups を持たない）"
                    .to_string(),
            ));
        }
        // construct-before-assign: 全構築成功後に代入し、失敗時は直前の compile 状態を残す。
        let optimizer_state = OptimizerState::new(optimizer)?;
        let base_lr = optimizer_state.lr();
        self.compiled = Some(Compiled {
            optimizer: optimizer_state,
            loss,
            amp: None,
            param_groups: param_groups.to_vec(),
            base_lr,
        });
        Ok(())
    }

    /// [`Self::compile`] の AMP（自動混合精度）版（イシュー #1961・親
    /// #1958）。`optimizer`／`loss` は [`Self::compile`] と同じ意味だが、
    /// 追加で `amp`（[`AmpConfig`]）を渡すことで [`Self::fit`]／
    /// [`Self::fit_with_callbacks`] の 1 step が次の演算列になる
    /// （`crate::optim` モジュール doc「AMP（GradScaler）を使う場合」
    /// 節・`docs/autodiff-low-precision-linear-design.md` §7 参照）:
    ///
    /// 1. `Linear`・`Conv2d`・`MultiheadAttention` 層 forward を
    ///    `amp.compute_dtype`（f32 master weight・backward は常に f32）
    ///    で計算する（イシュー #2071 で `Conv2d`／`MultiheadAttention`
    ///    へ拡張済み。それ以外の層〈`Conv1d`／`LayerNorm`／
    ///    `TransformerEncoderLayer` 等〉は f32 のまま。`crate::compat::
    ///    SequentialVars::forward_with_precision` doc 参照）
    /// 2. **scale 前**の素の loss を `History::loss` へ記録する（非有限
    ///    でも overflow を可視化するためそのまま記録する）
    /// 3. `scale_loss → backward → unscale`（非有限検出込み）
    /// 4. `should_skip_step()` が `true` ならこの step の
    ///    `optimizer.step`／`apply_parameters` を**両方**スキップする
    ///    （`optimizer` の `step_count` も進めない）
    /// 5. `false` なら unscale 済み勾配で `optimizer.step` →
    ///    `apply_parameters`
    /// 6. 最後に必ず `scaler.update(found_non_finite)`
    ///
    /// [`Self::evaluate`]・`validation_data`（[`Self::fit_with_callbacks`]）・
    /// [`Self::predict`][crate::compat::Sequential::predict] は f32 の
    /// ままで AMP の対象外（2h 粒度のスコープ外。実装計画 §8）。
    ///
    /// 再度 [`Self::compile`]／[`Self::compile_with_amp`]／
    /// [`Self::compile_with_amp_and_param_groups`] を呼ぶと
    /// optimizer 状態と同様に AMP 状態（`GradScaler` のスケール値・
    /// backoff 履歴）も破棄される（`Self::compile` doc の再 compile
    /// 契約と同じ）。
    ///
    /// # Errors
    ///
    /// `optimizer`（`OptimizerState::new`）または `amp.grad_scaler`
    /// （[`GradScaler::new`]）の検証に失敗した場合 `InvalidArgument`
    /// （fail-closed。いずれかが失敗した場合 `self.compiled` は
    /// 変更しない——[`Self::compile`] と同じ construct-before-assign
    /// 〈`?` が構造体リテラル内で先に評価されるため代入前に return
    /// する〉により、本メソッドも「全構築成功後にのみ代入する」規約
    /// で揃えている）。
    pub fn compile_with_amp(
        &mut self,
        optimizer: Optimizer,
        loss: Loss,
        amp: AmpConfig,
    ) -> Result<(), AutodiffError> {
        // イシュー #2172（L-BFGS）: AMP（損失スケーリング・非有限検出）は
        // closure 駆動の `Lbfgs::try_step_closure`（1 outer step 内で
        // forward／backward を複数回やり直す）と両立しない
        // （`GradScaler` は「1 step = 1 回の scale_loss→backward→unscale」
        // を前提とするが、L-BFGS の 1 outer step は複数回評価するため
        // scale／unscale をどの評価に適用するかが定義できない。PyTorch の
        // `GradScaler` も closure 型 `LBFGS` を公式に非対応としている）。
        // `OptimizerState::new`／`GradScaler::new` を呼ぶ前に拒否し、
        // 失敗時 `self.compiled` を変更しない（construct-before-assign。
        // `Self::compile_with_amp` doc 冒頭の契約と同じ）。
        if matches!(optimizer, Optimizer::Lbfgs(_)) {
            return Err(AutodiffError::InvalidArgument(
                "Sequential::compile_with_amp: Optimizer::Lbfgs は AMP \
                 （損失スケーリング）と併用できない（イシュー #2172。\
                 closure 駆動の outer step 内で forward／backward を \
                 複数回評価するため scale／unscale の適用箇所が定義でき \
                 ない）"
                    .to_string(),
            ));
        }
        let optimizer_state = OptimizerState::new(optimizer)?;
        let base_lr = optimizer_state.lr();
        let scaler = GradScaler::new(amp.grad_scaler)?;
        self.compiled = Some(Compiled {
            optimizer: optimizer_state,
            loss,
            amp: Some(AmpState {
                dtype: amp.compute_dtype.to_scalar_dtype(),
                amp_dtype: amp.compute_dtype,
                grad_scaler_config: amp.grad_scaler,
                scaler,
            }),
            param_groups: Vec::new(),
            base_lr,
        });
        Ok(())
    }

    /// [`Self::compile_with_amp`] と param groups の併用版（イシュー #3832・設計
    /// #3752。形は `docs/autodiff-param-groups-decision.md` §14、承認は #3769 の
    /// 所有者の回答コメント〈issuecomment-6554564758〉）。層別の学習率・weight
    /// decay を AMP の 1 step（scale → backward → unscale → step）へ適用する。
    ///
    /// groups が空（`&[]`）なら [`Self::compile_with_amp`] と bit 一致する。
    ///
    /// # skip は全 group 一括
    ///
    /// 非有限勾配の検出（`should_skip_step`）は全パラメータに対して 1 回だけ判定する。
    /// 1 つでも非有限があれば**全 group とグループ外スロット**の更新と optimizer の
    /// `step_count` の前進を飛ばし、`scaler.update(true)` を 1 回だけ呼ぶ
    /// （scaler の backoff の意味を保つため group ごとの skip にはしない）。
    ///
    /// # スロット添字
    ///
    /// [`Self::compile_with_param_groups`] と同じ（[`Self::trainable_parameters`] の位置。
    /// グループ外のスロットは optimizer の config を使う）。
    ///
    /// # 検証の時点
    ///
    /// compile 時は groups の中身を検証しない。[`Self::fit`] 系の入口で範囲外の
    /// 添字を拒否し、step 時に空 `params`・重複・非有限・負値を拒否する。skip した
    /// step では `step_dispatch` を呼ばないため、groups の中身の不正は最初の skip
    /// しない step で `Err` になる（その前の `scaler.update(true)` は残る）。
    ///
    /// # 制約
    ///
    /// - `Optimizer::Lbfgs` は groups の空・非空にかかわらず拒否する（#2172）。
    /// - `Callback::LrSchedule` は AMP 入口では拒否を維持する（決定記録 §14.10 点 4・
    ///   §15.10 点 6。非 AMP の [`Self::compile_with_param_groups`] は #3834 で共通倍率として受理）。
    /// - `save_model`・`accumulate_steps > 1`・[`Self::fit_with_train_step`]・
    ///   `Callback::Swa` は従来どおり拒否される。
    /// - 再 compile は AMP 状態と groups の両方を置き換える。
    ///
    /// # Errors
    ///
    /// `Lbfgs`、optimizer／`amp.grad_scaler` の検証違反で `InvalidArgument`。
    /// 失敗時は `self.compiled` を変更しない（construct-before-assign）。
    ///
    /// # Examples
    ///
    /// 1 層目を `lr = 0`・`weight_decay = 0` のグループで凍結して AMP で学習する。
    ///
    /// ```
    /// use fandhe_ai::Tensor;
    /// use fandhe_ai::compat::{AmpConfig, AmpDType, FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::{ParamGroup, SgdConfig};
    ///
    /// let mut model = Sequential::new()
    ///     .add_linear(2, 3, 1)
    ///     .unwrap()
    ///     .add_relu()
    ///     .add_linear(3, 1, 2)
    ///     .unwrap();
    /// let first_layer: Vec<usize> = model
    ///     .named_parameters()
    ///     .iter()
    ///     .enumerate()
    ///     .filter_map(|(i, (name, _))| name.starts_with("0.").then_some(i))
    ///     .collect();
    /// let frozen = ParamGroup::new(first_layer.clone(), 0.0, 0.0);
    /// model
    ///     .compile_with_amp_and_param_groups(
    ///         Optimizer::Sgd(SgdConfig::new(0.1)),
    ///         Loss::Mse,
    ///         AmpConfig::new(AmpDType::F16),
    ///         &[frozen],
    ///     )
    ///     .unwrap();
    ///
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &[3, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32, 1.0, 0.5], &[3, 1]).unwrap();
    /// let before: Vec<Vec<f32>> = model
    ///     .trainable_parameters()
    ///     .iter()
    ///     .map(|t| t.as_slice().unwrap().to_vec())
    ///     .collect();
    /// model.fit(&x, &y, FitConfig::new(2, 3)).unwrap();
    /// let after = model.trainable_parameters();
    /// for &i in &first_layer {
    ///     assert_eq!(after[i].as_slice().unwrap(), before[i].as_slice());
    /// }
    /// ```
    pub fn compile_with_amp_and_param_groups(
        &mut self,
        optimizer: Optimizer,
        loss: Loss,
        amp: AmpConfig,
        param_groups: &[ParamGroup],
    ) -> Result<(), AutodiffError> {
        // AMP 側の規則（#2172）: groups の空・非空にかかわらず Lbfgs を拒否する。
        if matches!(optimizer, Optimizer::Lbfgs(_)) {
            return Err(AutodiffError::InvalidArgument(
                "Sequential::compile_with_amp_and_param_groups: Optimizer::Lbfgs は AMP \
                 （損失スケーリング）と併用できない（イシュー #2172。closure 駆動の \
                 outer step 内で forward／backward を複数回評価するため scale／unscale の \
                 適用箇所が定義できない）"
                    .to_string(),
            ));
        }
        // construct-before-assign: 全構築成功後に 1 回だけ代入する。
        let optimizer_state = OptimizerState::new(optimizer)?;
        let base_lr = optimizer_state.lr();
        let scaler = GradScaler::new(amp.grad_scaler)?;
        self.compiled = Some(Compiled {
            optimizer: optimizer_state,
            loss,
            amp: Some(AmpState {
                dtype: amp.compute_dtype.to_scalar_dtype(),
                amp_dtype: amp.compute_dtype,
                grad_scaler_config: amp.grad_scaler,
                scaler,
            }),
            param_groups: param_groups.to_vec(),
            base_lr,
        });
        Ok(())
    }

    /// [`Self::compile`] 済みかどうか。
    pub fn is_compiled(&self) -> bool {
        self.compiled.is_some()
    }

    /// 現在の AMP スケール値（[`GradScaler::scale`]）。AMP 未使用
    /// （[`Self::compile`] のみ・[`Self::compile_with_amp`] 未呼び出し）
    /// または未 compile の場合は `None`（イシュー #1961。AC-a を facade
    /// のみで観測するための読み取り専用アクセサ）。
    pub fn amp_loss_scale(&self) -> Option<f32> {
        self.compiled
            .as_ref()?
            .amp
            .as_ref()
            .map(|amp| amp.scaler.scale())
    }

    /// `x`（`[N, ...]`）・`y`（`[N, ...]`）を `config.epochs` 回学習する
    /// （Keras `model.fit(x, y, epochs=, batch_size=)` 相当）。
    ///
    /// [`Self::fit_with_callbacks`]（`validation=None`・`callbacks=&mut
    /// []`）への薄い委譲——`fit_with_callbacks_empty_matches_fit_bit_
    /// exact` が両者の演算列・戻り値の完全一致を検証する。callbacks／
    /// `validation_data`／LR スケジューラ連携（イシュー #1763）が
    /// 必要な場合は [`Self::fit_with_callbacks`] を直接使う。
    ///
    /// 1 バッチあたりの演算列・train／eval モードの扱い・エラー契約は
    /// [`Self::fit_with_callbacks`] doc を参照（本メソッドはそのうち
    /// `validation`／`callbacks` を使わないサブセット）。ただし `config` に
    /// [`FitConfig::validation_split`] があり、有効な分割が成立する場合（学習側・検証側の両方に
    /// 1 件以上）は、`fit` でも末尾の分割で検証し `History::val_loss` を積む。
    /// ただし `fit` は空の `metrics` を内部へ渡すため、分割が有効でも
    /// `History::val_metrics` は空のまま（値を得るには [`Self::fit_with_metrics`]）。
    ///
    /// # 乱数（shuffle と `manual_seed`）
    ///
    /// - 既定（[`FitConfig::new`]）は `shuffle = false` で、サンプル順序のシャッフルでは
    ///   グローバル RNG を消費しない（Dropout などの層は学習モードで別途消費する。下記参照）。
    /// - [`FitConfig::shuffle`]`(true)` のとき、各 epoch の開始時に、[`crate::manual_seed`] で
    ///   初期化されるグローバル RNG から、サンプル添字の順列を 1 回引き、バッチに分割する。
    ///   `fit` の前に `fandhe_ai::manual_seed(seed)` を呼べば、同じ消費順であるかぎり
    ///   **再現されるのはシャッフル順とグローバル RNG の乱数列**である。
    ///   `History` と最終パラメータの一致までは保証しない。それには、同じデータ・同じモデル構築・
    ///   同じ呼び出し列に加えて、層などの計算が決定的であること（`Sequential::add_module` の
    ///   利用者定義層が独自の乱数源・非決定的な計算を使う場合は変わりうる）が必要になる。
    /// - グローバル RNG はプロセス全体で共有されるため、「`manual_seed` から `fit` の終了までの間に、
    ///   他スレッドが RNG を消費・再シードしない」ことも前提になる（介入があるとシャッフル順が
    ///   変わる。契約は `docs/rng-global-contract-design.md`）。並列実行するテストでは
    ///   RNG を使う処理を直列化すること。
    /// - Dropout など、学習時に同じグローバル RNG を使う層があれば、その消費も同じ列に入る。
    /// - `add_linear(.., seed)` 等の個別 seed による初期化は `manual_seed` と独立している。
    /// - `validation_split` の分割はシャッフル前に行い、末尾を検証側にするため乱数に依らない。
    ///   検証用のサンプル順序は shuffle せず、順序の決定ではグローバル RNG を消費しない。
    ///   ただしこれは層の forward による乱数消費とは別の話で、
    ///   [`Sequential::add_fractional_max_pool2d`]／[`Sequential::add_fractional_max_pool3d`] の層は
    ///   eval モードでも forward ごとにグローバル RNG から標本を引く。これらを含むモデルでは、
    ///   検証フェーズの forward（`validation`／`validation_split`）でも RNG の状態が進み、
    ///   後続 epoch のシャッフル順序や再現性に影響しうる。
    /// - RNG は再現性のための決定的な乱数で、暗号用途には使えない。
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::{manual_seed, Tensor};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let xs: Vec<f32> = (0..16).map(|i| i as f32 / 16.0).collect();
    /// let ys: Vec<f32> = (0..8).map(|i| i as f32 / 8.0).collect();
    /// let x = Tensor::new(xs, &[8, 2])?;
    /// let y = Tensor::new(ys, &[8, 1])?;
    ///
    /// let mut run = || -> Result<_, Box<dyn std::error::Error>> {
    ///     manual_seed(42);
    ///     let mut model = Sequential::new().add_linear(2, 1, 7)?;
    ///     model.compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)?;
    ///     Ok(model.fit(&x, &y, FitConfig::new(3, 2).shuffle(true))?)
    /// };
    /// // 同じ seed なら shuffle の順列も同じになる。この例のモデルは `add_linear` のみで
    /// // 計算が決定的なため History も一致する（他スレッドが RNG を操作しない前提。上記参照）。
    /// assert_eq!(run()?, run()?);
    /// # Ok(())
    /// # }
    /// ```
    pub fn fit<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named(
            "fit",
            x,
            y,
            config,
            &FitWeights::default(),
            None,
            &mut [],
            &[],
            None,
            None,
        )
    }

    /// [`Self::fit`] の拡張版（イシュー #1763・親 #1618）:
    /// `validation`（検証データ。`Some((x_val, y_val))`）・
    /// `callbacks`（[`super::callbacks::Callback`] の可変スライス）を
    /// 追加で受け取る。`validation=None`・`callbacks=&mut []` のとき
    /// [`Self::fit`] と完全に同一の演算列・戻り値になる。
    ///
    /// # 1 epoch の処理順序
    ///
    /// 1. **epoch 開始 LR 同期**: `callbacks` 中の
    ///    [`super::callbacks::Callback::LrSchedule`] それぞれについて
    ///    `lr_for_epoch_begin()`（`callbacks` モジュール doc
    ///    「LR 同期のタイミング」節）を読み `compiled.optimizer.set_lr`
    ///    へ書き込む（複数存在する場合は `callbacks` の並び順で最後の
    ///    ものが勝つ）。この時点の optimizer の学習率を
    ///    `history.lr` へ記録する（`LrSchedule` が 1 つもない場合も
    ///    常に記録する。既存学習率が epoch を通じて一定のまま
    ///    記録される）。
    /// 2. [`Self::fit`] と同一のバッチループ（`bind → forward →
    ///    T::loss_for → backward → trainable_grads → optimizer.step →
    ///    apply_parameters`）を回し `history.loss` へ記録する。
    /// 3. 検証データ（`validation` が `Some`、または `config` の実効的な
    ///    [`FitConfig::validation_split`] による末尾の分割）があれば
    ///    eval モードへ一時的に切り替えて
    ///    [`Self::evaluate`] と同じ演算列（`run_evaluate`。
    ///    `config.batch_size` を使う）で評価し `history.val_loss` へ
    ///    記録する。
    /// 4. **epoch 末 callbacks**: `callbacks` を**スライス順**で処理
    ///    する（いずれかが学習打ち切りを要求しても、当該 epoch の他の
    ///    callback は必ず処理してから打ち切る）。
    ///    - [`super::callbacks::Callback::ModelCheckpoint`][]: 監視値と
    ///      `self` から `observe`（スナップショット更新）する（GPU の `fit_on` 系では、ホストの
    ///      `state_dict()` ではなく常駐 store の現在の重みから取る。
    ///      [`Self::fit_on`] の「現在の状態（段階的導入）」参照）。
    ///      [`super::callbacks::ModelCheckpoint::to_file`] でパスを
    ///      指定していれば、スナップショット更新時に safetensors
    ///      ファイルへも書き出す（イシュー #2073。失敗した場合は
    ///      下記「エラー」節参照）。
    ///    - [`super::callbacks::Callback::LrSchedule`]: `advance` して
    ///      内部状態（`Plateau` なら `ReduceLrOnPlateau::step`）を
    ///      進める（optimizer への書き戻しは次 epoch 開始時のみ。
    ///      「LR 同期のタイミング」節参照）。
    ///    - [`super::callbacks::Callback::EarlyStopping`]: `observe` し、
    ///      学習打ち切りを要求されたら（同一 epoch の他 callback 処理
    ///      後に）ループを抜ける。止めた epoch は戻り値の
    ///      [`History::stopped_epoch`] で読める（#4353）。
    ///    - [`super::callbacks::Callback::CsvLogger`]・
    ///      [`super::callbacks::Callback::JsonLogger`]（イシュー #2571）:
    ///      その epoch の 1 行／1 要素を書く。ファイルの準備（truncate／
    ///      ヘッダ・既存ファイルの検証）は fit の開始時（引数検査の後・
    ///      モード変更の前）に行い、失敗は `InvalidArgument`。停止要求が
    ///      あった epoch でも書く。
    ///    - [`super::callbacks::Callback::Lambda`]（イシュー #2571）:
    ///      fit ローカル epoch 番号と `&History` を渡してクロージャを
    ///      呼ぶ。`Err` はそのまま返して fit を打ち切る（下記「エラー」節）。
    ///
    /// # fit 呼び出しをまたぐ状態の扱い
    ///
    /// - [`super::callbacks::Callback::EarlyStopping`][]: 本メソッド
    ///   呼び出しのたびに内部状態（`best`／`wait`／`stopped_epoch` 等）
    ///   を**リセット**する（Keras `on_train_begin` と同じ。前回の
    ///   呼び出しで停止済みの `EarlyStopping` を再利用しても即座には
    ///   停止しない）。
    /// - [`super::callbacks::Callback::ModelCheckpoint`]・
    ///   [`super::callbacks::Callback::LrSchedule`]: 内部状態は
    ///   **継続**する（optimizer 状態が `fit` 呼び出しをまたいで継続
    ///   する既存契約——`fit(1)+fit(1) == fit(2)`——と整合する）。
    /// - [`super::callbacks::Callback::CsvLogger`]・
    ///   [`super::callbacks::Callback::JsonLogger`]・
    ///   [`super::callbacks::Callback::Lambda`]（イシュー #2571）:
    ///   epoch 番号は常に fit ローカル。ロガーのファイルは呼び出しごとに
    ///   開き直し（`append(false)` なら truncate）、終了時に閉じる。
    ///
    /// # `restore_best_weights`
    ///
    /// `callbacks` 中に `restore_best_weights(true)` の
    /// [`super::callbacks::Callback::EarlyStopping`] があり、かつ
    /// best スナップショットが記録されていれば、本メソッドが返る
    /// 直前に [`Self::load_state_dict`] でそこへ復元する（Keras 3 の
    /// `restore_best_weights=True` と同じ意味論）。**この復元は
    /// 学習打ち切り・完走・下記「エラー」節のエラーによる早期終了
    /// （`Err` を返す経路）のいずれでも必ず行われる**——PR #1883
    /// レビュー指摘の是正（イシュー #1763）: `EarlyStopping` が既に
    /// 保持していたベストスナップショットが、epoch 途中のエラーに
    /// よって黙って失われることはない。複数の `EarlyStopping` が
    /// 該当する場合は `callbacks` の並び順で最後のものが勝つ。
    ///
    /// # EMA（イシュー #2560）
    ///
    /// `callbacks` に [`super::callbacks::Callback::Ema`] があると、optimizer の更新を
    /// `apply_parameters` した直後（`accumulate_steps > 1` では実際に step した時のみ）に
    /// shadow を更新し、epoch 末の validation と callbacks は shadow へ差し替えた重みの下で
    /// 実行して全経路で生の重みへ復帰する。fit 終了時にモデルの重みは上書きしない
    /// （[`super::callbacks::EmaCallback::shadow_state_dict`] を呼び出し側が適用する）。
    /// `Callback::Ema` の複数指定・`Optimizer::Lbfgs`・カスタム
    /// train_step フックとの併用は `InvalidArgument`（決定記録
    /// `docs/autodiff-ema-decision.md` §10.2・§13）。`compile_with_amp` とは併用でき、
    /// AMP が非有限勾配で skip した step では shadow と `num_updates` を更新しない
    /// （`num_updates` は実際に適用した step の数）。validation と epoch 末の差し替えは
    /// skip の有無に関係なく実行する（決定記録 §17・イシュー #3831）。
    ///
    /// `Monitor::Loss` を監視する `ModelCheckpoint`／`EarlyStopping` を `Callback::Ema` と併用すると、改善判定にはその epoch の訓練損失
    /// （各バッチ時点の生の重みで計算した値。EMA 重みで計算した値ではない）を使い、保存・`restore_best_weights` で戻す重みは EMA 重みになる。
    /// 判定値と保存重みは対応しない。EMA 重みで評価した値で判定したい場合は `Monitor::ValLoss`／`Monitor::ValMetric` を使う（決定記録 §15。イシュー #2844）。
    ///
    /// # SWA（イシュー #3058）
    ///
    /// `callbacks` に [`super::callbacks::Callback::Swa`] があると、epoch 末（validation・
    /// epoch 末 callbacks より前。それらは生の重みで実行する）に `epochs_seen >= swa_start` の
    /// epoch で等重み平均を更新し、fit が `Ok` で終わったとき（学習打ち切りを含む）モデルの重みを
    /// 平均化重みで上書きする。上書き直前の生の重み（`restore_best_weights` の書き戻し後）は
    /// [`super::callbacks::SwaCallback::raw_state_dict`] から取り出せる。`Err` 終了では上書きしない。
    ///
    /// ## SWA の学習率と拒否条件（イシュー #3059）
    ///
    /// `epochs_seen >= swa_start` の epoch は、epoch 開始時（`LrSchedule` の同期後）に `SwaLr` の
    /// 学習率を optimizer へ書き `history.lr` に記録する（`LrSchedule` と併用した場合は SWA 区間で
    /// SWA が優先し、`LrSchedule` の内部カウンタは進む）。次は fit 開始前に
    /// [`AutodiffError::InvalidArgument`] で拒否し、モデル・compile 状態・callback は変えない:
    /// `Callback::Swa` の複数指定・`Optimizer::Lbfgs`・`fit_with_train_step`・`compile_with_amp`・
    /// `Callback::Ema` との併用・`EarlyStopping::restore_best_weights(true)` との併用・
    /// `set_lr` 非対応 optimizer（RmsProp／Adagrad／Lamb）・param groups 設定時。
    /// 基準 lr が 0 以下になった場合は fit 中に `InvalidArgument`（決定記録 §16・§17・§18）。
    ///
    /// # エラー
    ///
    /// [`Self::fit`] の既存エラー契約に加え:
    /// - `config.epochs` が巨大で `History`（`loss`／`val_loss`／`lr`／
    ///   `val_metrics`）や勾配累積バッファの確保に失敗した場合（イシュー
    ///   #2249）→ 非アロケーションな `AutodiffError::Shape(ShapeError::
    ///   ElementCountOverflow)`（`super::alloc_failed`。以前の
    ///   `InvalidArgument(String)` から変更）。train／eval モードの
    ///   復元・`compiled` の書き戻しは他のエラーと同様に行われる
    /// - `config.accumulate_steps > 1` で、optimizer へ渡す累積勾配（累積境界・
    ///   epoch 末の端数 flush）に NaN／±inf が含まれる場合（f32 加算の overflow。
    ///   イシュー #2855）→ 更新前に `InvalidArgument`。拒否した更新は適用されず、
    ///   モード復元・`compiled` の書き戻しは他のエラーと同様に行われる
    /// - `CsvLogger`／`JsonLogger` のファイル準備（開始時）・書き込み
    ///   （epoch 末）の失敗、および append 時の既存ファイルの不整合
    ///   → `InvalidArgument`。`LambdaCallback` が返した `Err` はそのまま
    ///   返る。いずれも `restore_best_weights` の復元・モード復元・
    ///   `compiled` の書き戻しは通常どおり行われる（開始時の失敗は
    ///   学習前のため `compiled` の書き戻しのみ）
    /// - `callbacks` のいずれかが `monitor == Monitor::ValLoss`
    ///   （[`super::callbacks::EarlyStopping`]／
    ///   [`super::callbacks::ModelCheckpoint`] の既定・
    ///   [`super::callbacks::LrSchedule::plateau`] の既定）で
    ///   検証データ（明示の `validation` も実効的な `validation_split` も）が無い
    ///   場合 → `InvalidArgument`
    ///   （train／eval モード変更前に検査するため復元は不要）
    /// - compile 済み optimizer が `RmsProp`／`Adagrad`／`Lamb`
    ///   （イシュー #2170。いずれも `set_lr` 非対応）で `callbacks` に
    ///   [`super::callbacks::Callback::LrSchedule`] を含む場合 →
    ///   `InvalidArgument`（train／eval モード変更前に検査するため
    ///   復元は不要。[`Optimizer`] enum doc 参照）
    /// - param groups が空でなく `Callback::LrSchedule` を含む場合（#3834）:
    ///   compile 時の optimizer の lr が 0 または非有限、または AMP 入口
    ///   （[`Self::compile_with_amp_and_param_groups`]）で compile 済みの場合 →
    ///   `InvalidArgument`（モード変更前）。epoch 開始時の group の有効 lr が
    ///   非有限になった場合も、その epoch の step 前に `InvalidArgument`
    /// - `LrSchedule::advance`／`optimizer.set_lr` が失敗した場合
    ///   （例: ユーザー定義 `LrScheduler` が非有限値を返した）→
    ///   `restore_best_weights` を（該当すれば）適用したうえで、
    ///   その時点のエラーをそのまま返す（[`Self::fit`] と同じ
    ///   fail-closed 契約: compile 済み状態は維持したまま返す）
    /// - `ModelCheckpoint::to_file` 指定時にファイル保存が失敗した
    ///   場合（イシュー #2073）→ `InvalidArgument`。in-memory
    ///   スナップショット（`best`／`best_epoch`／`state`）は永続化に
    ///   成功した場合のみ前進させる契約のため、保存失敗した epoch の
    ///   更新はコミットされず改善前の値のまま据え置かれる
    ///   （`ModelCheckpoint::observe` 節参照。一時的な保存失敗が
    ///   解消した次回以降の `fit_with_callbacks` 呼び出しで再試行
    ///   できる）。上記と同じく `restore_best_weights` を（該当すれば）
    ///   適用したうえで返す
    pub fn fit_with_callbacks<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named(
            "fit_with_callbacks",
            x,
            y,
            config,
            &FitWeights::default(),
            validation,
            callbacks,
            &[],
            None,
            None,
        )
    }

    /// [`Self::fit_with_callbacks`] の拡張版（イシュー #2072・親
    /// #2059）: `metrics`（[`super::metrics::Metrics`] の集合）を追加で
    /// 受け取り、検証データ（`validation` が `Some`、または `config` の実効的な
    /// [`FitConfig::validation_split`] による分割）がある場合のみ epoch 末に
    /// [`super::metrics::MetricsResult`] を計算して
    /// [`History::val_metrics`] へ積む。`metrics = &[]` のとき
    /// [`Self::fit_with_callbacks`] と完全に同一の演算列・戻り値になる
    /// （`fit_with_metrics_empty_matches_fit_with_callbacks_bit_exact`
    /// で検証）。
    ///
    /// metrics 計算は validation フェーズ（[`Self::evaluate`] と同じ
    /// eval モード）でのみ行うため、学習の演算列（`bind → forward →
    /// T::loss_for → backward → trainable_grads → optimizer.step →
    /// apply_parameters`）・`history.loss`／`lr` は
    /// [`Self::fit_with_callbacks`] と bit 完全一致する。
    ///
    /// [`super::callbacks::Callback::ModelCheckpoint`]／
    /// [`super::callbacks::Callback::EarlyStopping`]／
    /// [`super::callbacks::Callback::LrSchedule`] は
    /// [`super::callbacks::Monitor::ValMetric`] で metrics を監視
    /// できる（`MonitorMode` の既定は `Min` のまま——accuracy 等を
    /// 監視する場合は呼び出し側が `.mode(MonitorMode::Max)` を明示する
    /// 必要がある。自動推定はしない）。
    ///
    /// # `validation_split` との併用
    ///
    /// `validation: None` と [`FitConfig::validation_split`]`(f)`（`f` は 0 より大きく 1 未満）
    /// を組み合わせると、末尾の分割が検証データになる。`metrics`・`Monitor::ValMetric`／
    /// `ValLoss` 監視・`History::val_loss` はその分割に対して有効になる。`Some(..)` の
    /// `validation` と非ゼロの有効な `validation_split` の併用は `InvalidArgument`。
    /// `validation_split(0.0)`（`-0.0` を含む）は併用検査より先に処理され、自動分割を無効に
    /// するだけなので、`validation: Some(..)` と併用しても明示の検証データで評価される。
    /// 分割は学習側・検証側に少なくとも 1 件ずつ必要で、満たさない値は `InvalidArgument`。
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Loss, Metrics, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::{AutodiffError, Tensor};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let xs: Vec<f32> = (0..24).map(|i| i as f32 / 24.0).collect();
    /// let ys: Vec<i32> = (0..12).map(|i| i % 2).collect();
    /// let x = Tensor::new(xs, &[12, 2])?;
    /// let y = Tensor::new(ys, &[12])?;
    /// let mut model = Sequential::new().add_linear(2, 2, 3)?;
    /// model.compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::CrossEntropy)?;
    ///
    /// // validation: None + validation_split: 末尾 25% が検証データになる。
    /// let h = model.fit_with_metrics(
    ///     &x,
    ///     &y,
    ///     FitConfig::new(2, 4).validation_split(0.25),
    ///     None,
    ///     &mut [],
    ///     &[Metrics::Accuracy],
    /// )?;
    /// assert_eq!(h.val_loss.len(), 2);
    /// assert_eq!(h.val_metrics.len(), 2);
    /// assert!(h.val_metrics[0].accuracy.is_some());
    ///
    /// // 明示の validation との併用は拒否される。
    /// let err = model.fit_with_metrics(
    ///     &x,
    ///     &y,
    ///     FitConfig::new(2, 4).validation_split(0.25),
    ///     Some((&x, &y)),
    ///     &mut [],
    ///     &[Metrics::Accuracy],
    /// );
    /// assert!(matches!(err, Err(AutodiffError::InvalidArgument(_))));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # エラー
    ///
    /// [`Self::fit_with_callbacks`] の既存エラー契約に加え:
    /// - `metrics` が非空で、明示の `validation` も実効的な `validation_split`
    ///   も無い場合 → `InvalidArgument`（metrics は検証データ上で定義される
    ///   指標のため）
    /// - `callbacks` のいずれかが `Monitor::ValMetric(m)` を監視し、
    ///   `m` が `metrics` に含まれない、または `m ==
    ///   Metrics::ConfusionMatrix`（非スカラーのため監視値として
    ///   定義できない）の場合 → `InvalidArgument`（callback が黙って
    ///   スキップされる穴を防ぐ）
    /// - `metrics` が非空かつ `T = f32`（[`Loss::Mse`]）の場合 →
    ///   `InvalidArgument`（metrics は分類 target（`Tensor<i32>`）
    ///   でのみ定義される）
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_metrics<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named(
            "fit_with_metrics",
            x,
            y,
            config,
            &FitWeights::default(),
            validation,
            callbacks,
            metrics,
            None,
            None,
        )
    }

    /// `PrefetchDataLoader`（バックグラウンド worker によるバッチ先読み）で学習バッチを
    /// 供給する [`Self::fit_with_metrics`]（イシュー #2605・親 #2603・ルート #2499。
    /// 公開形は `docs/tensor-core-data-prefetch-decision.md` §4 の推奨案）。
    ///
    /// 引数は [`Self::fit_with_metrics`] の並びに `prefetch`（[`crate::data::PrefetchConfig`]。
    /// 値渡し）を `config` の直後へ加えたものだけで、新しい設定型・[`FitConfig`] への
    /// フィールド追加はない。**意味論契約**: 任意の `(num_workers, prefetch_depth)` で
    /// [`Self::fit_with_metrics`] と bit 一致する（`History`・最終パラメータ・epoch 後の
    /// グローバル RNG 状態）。適用は学習ローダーのみで、validation／`evaluate` の
    /// ローダーは従来どおり。
    ///
    /// [`Self::fit_with_train_step`]・[`Self::fit_with_weights`] とは併用できない
    /// （合成入口は提供しない）。エラーは既存の `AutodiffError::InvalidArgument` へ
    /// 写す（worker の起動失敗・panic を含む。失敗後もモデルの train／eval モードと
    /// `compile` 状態は復元される）。epoch ごとに最大 `num_workers` 本のスレッドを
    /// 生成・破棄する。
    ///
    /// **性能改善は保証しない**: 計測では worker 化による純粋な高速化は確認できていない
    /// （`docs/perf/logs/data-loader-prefetch-2183/README.md`）。
    ///
    /// # 例
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::data::PrefetchConfig;
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::Tensor;
    ///
    /// let mut model = Sequential::new().add_linear(2, 1, 7).unwrap();
    /// model
    ///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], &[4, 2]).unwrap();
    /// let y = Tensor::new(vec![0.5f32, 0.7, 0.9, 1.1], &[4, 1]).unwrap();
    /// let history = model
    ///     .fit_with_prefetch(
    ///         &x,
    ///         &y,
    ///         FitConfig::new(2, 2),
    ///         PrefetchConfig::new(2, 2).unwrap(),
    ///         None,
    ///         &mut [],
    ///         &[],
    ///     )
    ///     .unwrap();
    /// assert_eq!(history.loss.len(), 2);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_prefetch<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        prefetch: PrefetchConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named(
            "fit_with_prefetch",
            x,
            y,
            config,
            &FitWeights::default(),
            validation,
            callbacks,
            metrics,
            None,
            Some(prefetch),
        )
    }

    /// カスタム学習 step フック付きの `fit`（イシュー #2568・親 #2499。
    /// Keras `Model.train_step()` 相当）。既定のバッチ処理（`bind →
    /// forward → loss → backward → trainable_grads → optimizer.step →
    /// apply_parameters`）を `train_step` の呼び出しへ丸ごと差し替える。
    /// epoch ループ・バッチ分割・callbacks・validation・metrics・
    /// `History` 集計は [`Self::fit_with_metrics`] と共通
    /// （`docs/compat-train-step-hook-decision.md` §8.1）。
    ///
    /// フックは `(&Sequential, x_batch, y_batch, &mut TrainStepOptimizer)`
    /// を受け取り、[`TrainStepOutput`] を返す。`Some(updated)`（
    /// [`TrainStepOutput::with_updated`]）は `apply_parameters` の個数・
    /// shape 検査を経て適用され、`None`（[`TrainStepOutput::new`] のみ）
    /// なら更新をスキップする。損失はサンプル数で重み付けした平均として
    /// `History.loss` に記録される。
    ///
    /// # 意味論
    ///
    /// - フック実行中は `is_compiled()` が `false` になる（内部で compiled
    ///   状態を一時的に取り出すため）。
    /// - train モードは fit 開始時に `true` にし、終了時に必ず元へ戻す。
    /// - `lr` は epoch 開始時に `LrSchedule` callback が同期した値で、
    ///   [`TrainStepOptimizer::lr`] から読める。
    /// - validation は `compile` 時の [`Loss`] で評価される。
    /// - フックが `Err` を返した場合は fit が `Err` になり、compiled 状態と
    ///   モードは維持される。
    ///
    /// # Panics
    ///
    /// フックが panic した場合は捕捉しない。モデルは未 compile 状態に落ち
    /// （compiled を取り出した後のため）、以後の `fit` 系は
    /// `InvalidArgument` を返す。
    ///
    /// # エラー
    ///
    /// [`Self::fit_with_metrics`] の既存エラー契約に加え、次はいずれも
    /// `InvalidArgument`:
    /// - 未 compile
    /// - AMP（`compile_with_amp`）との併用
    /// - `accumulate_steps > 1`
    /// - `Optimizer::Lbfgs`（closure 駆動のためフックの `step` 経路と
    ///   併用できない）
    ///
    /// # param groups との関係（イシュー #2553）
    ///
    /// [`Self::compile_with_param_groups`] で groups を設定していると、フック内
    /// `opt.step` に epoch 開始時の有効 groups（学習率スケジュールの倍率を反映。#3834）が適用される。スロット添字は `step` に
    /// 渡した `params` の位置。
    ///
    /// # 例
    ///
    /// ```
    /// use fandhe_ai::compat::{
    ///     FitConfig, Loss, Optimizer, Sequential, TrainStepFn, TrainStepOptimizer,
    ///     TrainStepOutput,
    /// };
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::{AutodiffError, Tensor};
    ///
    /// let mut model = Sequential::new().add_linear(2, 1, 7).unwrap();
    /// model
    ///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &[3, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32, 1.0, 0.5], &[3, 1]).unwrap();
    ///
    /// let mut step = |m: &Sequential,
    ///                 xb: &Tensor<f32>,
    ///                 yb: &Tensor<f32>,
    ///                 opt: &mut TrainStepOptimizer<'_>|
    ///  -> Result<TrainStepOutput, AutodiffError> {
    ///     let tape = fandhe_ai::tape();
    ///     let bound = m.bind(&tape);
    ///     let pred = bound.forward(&tape, &tape.var(xb))?;
    ///     let loss = pred.mse_loss(&tape.var(yb))?;
    ///     let loss_value = loss.to_tensor().get(&[]).unwrap_or(f32::NAN);
    ///     let grads = tape.backward(&loss)?;
    ///     let grad_refs = bound.trainable_grads(&grads)?;
    ///     let stepped = opt.step(&m.trainable_parameters(), &grad_refs)?;
    ///     Ok(TrainStepOutput::new(loss_value).with_updated(stepped))
    /// };
    /// let hook: &mut TrainStepFn<'_, f32> = &mut step;
    /// let history = model
    ///     .fit_with_train_step(&x, &y, FitConfig::new(2, 2), None, &mut [], &[], hook)
    ///     .unwrap();
    /// assert_eq!(history.loss.len(), 2);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_train_step<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        train_step: &mut TrainStepFn<'_, T>,
    ) -> Result<History, AutodiffError> {
        // 公開型を内部フック型（`CustomStepHook`）へ写す shim。`OptimizerState`
        // は `TrainStepOptimizer` に包んで渡し、出力は `(loss, updated)` へ分解する。
        let mut shim = |m: &Sequential,
                        xb: &Tensor<f32>,
                        yb: &Tensor<T>,
                        opt: &mut OptimizerState,
                        groups: &[ParamGroup]|
         -> CustomStepOutcome {
            let mut handle = TrainStepOptimizer { state: opt, groups };
            let out = train_step(m, xb, yb, &mut handle)?;
            Ok((out.loss, out.updated))
        };
        let hook: &mut CustomStepHook<'_, T> = &mut shim;
        self.fit_with_callbacks_named(
            "fit_with_train_step",
            x,
            y,
            config,
            &FitWeights::default(),
            validation,
            callbacks,
            metrics,
            Some(hook),
            None,
        )
    }

    /// クラス別・サンプル別の損失重みと [`FitConfig::validation_split`] に対応した
    /// `fit`（Keras `fit(class_weight=, sample_weight=)` 相当。イシュー #2564・
    /// 親 #2562。公開形は `docs/compat-fit-sample-weighting-decision.md` §11.1）。
    ///
    /// [`Self::fit_with_metrics`] と同じ引数に `weights`（[`FitWeights`]）を加えた入口で、
    /// 同じ非公開経路（`fit_with_callbacks_named`）へ委譲する。`weights` が
    /// `FitWeights::default()` で `config` に `validation_split` が無いとき、演算列・
    /// RNG 消費・戻り値は [`Self::fit_with_metrics`] と bit 完全一致する。
    ///
    /// 非既定の重みでは、バッチ損失を `Σ w_i·l_i / N_batch`
    /// （`w_i = sample_weight[i] × class_weight.get(y_i).unwrap_or(1.0)`）にする。
    /// `History::loss` は重み付き値、`val_loss`／`val_metrics` は重みなし
    /// （[`Self::evaluate`] と bit 一致）。勾配累積・AMP とは併用できる。
    /// 新規 `Op`／カーネルは追加せず、既存 `Var` 演算の合成のみのため CPU／CUDA／Metal
    /// のいずれのバックエンドでも動く。
    ///
    /// # エラー（いずれも `InvalidArgument`。モード変更・パラメータ更新の前に拒否する）
    ///
    /// [`Self::fit_with_metrics`] の既存検査に加え:
    /// - `sample_weight` の長さが `x` の第 0 軸と異なる・要素が非有限／負
    /// - `class_weight` の値が非有限／負・キーが logits のクラス数 `C` 以上
    ///   （最初のバッチで検出）・target が `[0, C)` の外
    /// - `class_weight` が `Loss::CrossEntropy` 以外（`Nll` を含む）、`sample_weight` が
    ///   `Loss::CrossEntropy`／`Loss::Mse` 以外、非既定の重みと `Optimizer::Lbfgs`
    ///   の併用（式が定義されていない組み合わせは fail-closed）
    /// - `validation_split` が非有限・負・`1` 以上・学習側／検証側が 0 件になる値、
    ///   明示 `validation` との併用（[`FitConfig::validation_split`]）
    ///
    /// # 非有限値の拒否（イシュー #2564・レビュー指摘 #2823）
    ///
    /// 非既定の重みでは、optimizer へ渡す前に (1) 重み付き損失、(2) 各マイクロバッチの勾配、
    /// (3) 累積境界・epoch 末の端数 flush で実際に渡す累積勾配（f32 加算の overflow を含む）を
    /// 検査し、NaN／±inf があれば `InvalidArgument` を返す。(3) は既定の重みでも
    /// `accumulate_steps > 1` なら適用される（イシュー #2855）。拒否した更新は適用されず、
    /// パラメータ・optimizer 状態は拒否時点の直前の状態のまま（それまでに成功した step は
    /// 既存 `fit` 系と同じく巻き戻さない）。train／eval モードは呼び出し前へ復元する。
    ///
    /// # 例
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, FitWeights, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::Tensor;
    /// use std::collections::HashMap;
    ///
    /// let mut model = Sequential::new().add_linear(2, 2, 7).unwrap();
    /// model
    ///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::CrossEntropy)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], &[4, 2]).unwrap();
    /// let y = Tensor::new(vec![0i32, 1, 1, 0], &[4]).unwrap();
    /// let sw = [1.0f32, 1.0, 2.0, 0.5];
    /// let weights = FitWeights::new()
    ///     .class_weight(HashMap::from([(1u32, 2.0f32)]))
    ///     .sample_weight(&sw);
    /// let history = model
    ///     .fit_with_weights(&x, &y, FitConfig::new(2, 2), &weights, None, &mut [], &[])
    ///     .unwrap();
    /// assert_eq!(history.loss.len(), 2);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_weights<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        weights: &FitWeights<'_>,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named(
            "fit_with_weights",
            x,
            y,
            config,
            weights,
            validation,
            callbacks,
            metrics,
            None,
            None,
        )
    }

    /// GPU（または CPU）の常駐 store 上で学習する `fit` の専用入口
    /// （イシュー #4375。決定記録 `docs/compat-gpu-fit-entry-decision.md` §4。案 B）。
    ///
    /// [`Self::fit`] と同じ引数に `device` を足した形で、明示の検証データ・callbacks・metrics を引数に取らない
    /// [`Self::fit_on_with_callbacks`] と同じ経路を通る。[`FitConfig::validation_split`] で
    /// 学習データ末尾を自動分割した場合は検証データが生成され、`History.val_loss` に記録される。`Device::Cpu` も受け付けるが、CPU の
    /// [`Self::fit`] へは委譲しない（常駐 store の経路を CPU で動かす）。事前に
    /// [`Self::compile`] を呼ぶこと。
    ///
    /// # 現在の状態（段階的導入）
    ///
    /// 学習ループ本体（epoch ループ・shuffle・バッチ転送・`History`・終了時のホストへの書き戻し）は
    /// #4376 で入った。段階 1 の構成は常駐 store 上のチェーンで学習し、`Err` のときは呼び出し前の
    /// モデル重み・optimizer の状態・学習率が残る（暗黙に CPU の [`Self::fit`] へ落とさない）。
    /// callbacks（`LrSchedule`・`EarlyStopping`〈`restore_best_weights = true` を含む〉・`ModelCheckpoint`・
    /// `CsvLogger`・`JsonLogger`・`Lambda`）は #4377 で使えるようになった。`ModelCheckpoint` と最良 epoch の
    /// 重みの復元が使うスナップショットは、ホストの `state_dict()`（終了時まで学習前の重みのまま）ではなく
    /// **常駐 store の現在の重み**から取る（連結バッファ 1 本の取得は、epoch ごとに、
    /// 取得が要る callback が 1 つ以上あるときに 1 回だけ行い、同じ epoch の callback 間で共有する。
    /// 取得が要るのは `EarlyStopping` は `restore_best_weights` が
    /// 有効で、その epoch が改善のときだけ、`ModelCheckpoint` は改善のとき、または
    /// `save_best_only = false` のときに取得する。取得に失敗したら `Err` で、最良値を確定せず
    /// ファイルも書かない）。`Ema`・`Swa` は `Unsupported`。
    /// 検証データ・metrics の評価（GPU 上のチェーン）は Linear と ReLU に加え、Sigmoid・Tanh・GELU にも
    /// 対応する。ただし Sigmoid・GELU は CPU・CUDA・Metal、Tanh は CPU・CUDA でだけ使える（Metal の Tanh と ROCm は層検査が拒否する。
    /// Metal の Tanh は所有者決定 #4602）
    /// （新しい公開入口は足さない。`evaluate`・`predict` の GPU 版は `fit_on` 系の内部経路）。
    /// 学習後の推論は、`Linear`・活性化だけの MLP に限り `tape_for` → `init_device_param_store` →
    /// `predict_resident` の公開経路がある（#4637。`site/guides/gpu-training.md`）。CNN などは CPU の `predict`。
    ///
    /// **段階 3（#4495。`Device::Cpu`・#4510 から `Device::Cuda`・#4521 から `Device::Metal`）**: `LayerNorm`・
    /// `Embedding`・`MultiheadAttention`（`batch_first = true`）を含むモデルも学習・検証できる（CUDA・Metal は
    /// SGD〈momentum = 0〉だけで、Adam・AdamW、`TransformerEncoder`、`Mean` は `Unsupported` のまま。CPU の `TransformerEncoder`・`Mean` は下記のとおり所定の構成に対応する。
    /// Metal は Tanh が `Unsupported`（Sigmoid・GELU は #4606 で対応）、LayerNorm の `hidden` は 2^24 まで。ROCm は `Unsupported`）。
    /// 受理する構成は、Embedding は先頭にだけ置き（x は ids の f32 整数値で rank 1 か 2）、LayerNorm・Linear が
    /// 続く列（Linear の直後に活性化 1 つ。LayerNorm の直後には置けない）か、先頭が LayerNorm の列、
    /// MultiheadAttention だけの列（x・y は rank 3）、MultiheadAttention と Linear・LayerNorm・Embedding・
    /// Flatten の混在（#4536。CUDA は #4510。例: `Embedding → MultiheadAttention → Flatten → Linear`、
    /// `MultiheadAttention → Flatten → Linear`〈`[N, 28, 28]` を行の系列とみなす形〉）。MHA を含む列では
    /// Linear の活性化は ReLU だけで、Flatten は `(1, 2)` を 1 回だけ・先頭以外・直後が Linear か LayerNorm・
    /// MHA の後ろにだけ置け、Flatten を含むモデルは検証データ付きだと `Unsupported`。
    /// 次は `Unsupported`: 系列出力（rank 3）の `CrossEntropy`、MHA 列の `CrossEntropy`（出力が rank 2 でも。
    /// トークン単位 CE は #4537 の範囲外）、MHA 列の Adam・AdamW、CUDA・Metal の Adam・AdamW、
    /// CUDA・Metal の `TransformerEncoder`・`Mean`、ROCm（CPU の `TransformerEncoder`・`Mean` は所定の構成〈Mse・SGD・検証データなし〉に対応する）。
    /// 受理するのは SGD〈momentum = 0〉と `Mse`、MHA を含まない出力が rank 2 の構成の `CrossEntropy` だけ。
    ///
    /// `Err` のとき、それまでに `ModelCheckpoint` が書いたファイルは残り、戻されたホストモデルより
    /// 新しい重みを含みうる（呼び出し前の状態へ戻すのはホストのモデル・optimizer の状態・学習率で、
    /// callback の副作用〈ファイル・ログ・最良値〉は巻き戻さない。確実に分けたい場合は呼び出しごとに新しい
    /// `ModelCheckpoint`・保存先を用意する）。
    ///
    /// # Errors
    ///
    /// - 既存の [`Self::fit_with_callbacks`] が返す引数・組合せの検査（未 compile・`epochs == 0`・
    ///   `accumulate_steps == 0` 等）は、同じ位置で同じ型・同じ variant を返す（E1 より先）。
    /// - CPU・CUDA（#4510）・Metal（#4521）だけ、`Conv2d`・`MaxPool2d`・`Flatten`（`start_dim = 1`・`end_dim = 3`）と
    ///   `Linear` の列（CNN。#4494）を学習できる。CUDA・Metal は SGD〈`momentum = 0`〉だけ（CPU は Adam・AdamW も可）。
    ///   ROCm では `Unsupported`。
    /// - GPU 固有の未対応（段階 1・段階 3 の表にない層・`Mse`／`CrossEntropy` 以外の損失・
    ///   `Sgd`／`Adam`／`AdamW` 以外の optimizer・`momentum != 0` の `Sgd`（速度バッファを書き戻す
    ///   経路がない）・活性化のない中間 `Linear`・最終出力幅 0 の `Linear`（常駐チェーンの静的検証と
    ///   同じ述語）・AMP・param groups・`accumulate_steps > 1`・
    ///   `Callback::Ema`／`Callback::Swa`・空モデル・学習中に p > 0 の
    ///   Dropout 系・`gelu_tanh`）は `AutodiffError::Backend(BackendError::Unsupported(_))`。
    ///   静的に分かる未対応は最初の 1 件で止めず、1 つの `Unsupported` に層の添字つきで**まとめて列挙**し、
    ///   `site/guides/gpu-training.md` の「対応範囲」節を案内する（#4639）。
    ///   p = 0 の Dropout 系は恒等写像として通る。
    /// - `FitConfig::validation_split` は既存 `fit_with_callbacks` と同じ分割（シャッフル前に末尾を
    ///   検証側へ）で使える。不正値（非有限・負・`1` 以上・分割後に学習側／検証側が 0 件になる値）と、
    ///   非ゼロの有効な分割率と明示 validation の併用は E1 より前に `InvalidArgument`
    ///   （`0.0`／`-0.0` は自動分割を無効にするだけで、明示 validation と併用しても拒否されない）。
    /// - デバイスの不在・範囲外の ordinal は `AutodiffError::Backend(e)`（`e` は
    ///   [`tape_for`](crate::tape_for) が返すものと同じ）。
    /// - `batch_size == 0`・x と y の行数不一致は E1 の後に既存と同じ `InvalidArgument`
    ///   （未対応モデルではその前に `Unsupported`）。ただし正の `validation_split` を指定した場合は、
    ///   分割の解決（`resolve_validation_split`）が E1 より前に行数不一致を `InvalidArgument` として返す
    ///   （分割なしでは E1 の後）。
    ///
    /// # `ModelCheckpoint` の注記
    ///
    /// `Err` のとき、`ModelCheckpoint` が書いたファイルは残り、戻されたホストモデルより新しい
    /// 重みを含みうる。分けたい場合は呼び出しごとに新しい `ModelCheckpoint`・保存先を用意する。
    ///
    /// # Examples
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::{AutodiffError, BackendError, Device, Tensor};
    ///
    /// // 段階 1 の対象外の層（SiLU）は静的事前検査で型付きエラーになる。
    /// let mut model = Sequential::new()
    ///     .add_linear(2, 2, 1)
    ///     .unwrap()
    ///     .add_silu();
    /// model
    ///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.0f32; 8], &[4, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32; 8], &[4, 2]).unwrap();
    /// let r = model.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, 2));
    /// assert!(matches!(
    ///     r,
    ///     Err(AutodiffError::Backend(BackendError::Unsupported(_)))
    /// ));
    /// ```
    pub fn fit_on<T: FitTarget>(
        &mut self,
        device: Device,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named_path_to(
            "fit_on",
            x,
            y,
            config,
            &FitWeights::default(),
            None,
            &mut [],
            &[],
            None,
            None,
            FitPath::Device(device),
            &mut StderrLineWriter,
        )
    }

    /// [`Self::fit_on`] に検証データ・callbacks・metrics を足した入口
    /// （[`Self::fit_with_metrics`] の GPU 版。イシュー #4375。決定記録 §4）。
    ///
    /// 引数・組合せの検査は [`Self::fit_with_metrics`] と共有し、E1（GPU 固有の静的事前検査）は
    /// その直後・`EarlyStopping` のリセットより前に走る。拒否一覧・エラーの型・
    /// `ModelCheckpoint` の注記は [`Self::fit_on`] と同じ。`Callback::Lambda` と
    /// [`FitConfig::drop_last`] は拒否しない。検証データを指定した場合は、検証の評価経路
    /// （Linear と ReLU・Sigmoid・Tanh・GELU。デバイスごとの対応は E1 の層検査）が使えない構成を E1 で拒否する。
    ///
    /// 学習ループ本体は #4376、callbacks（`ModelCheckpoint`・`restore_best_weights = true` の
    /// `EarlyStopping` を含む）と検証の評価経路の拡張は #4377 で入った。`Err` のときの
    /// `ModelCheckpoint` のファイルの扱いは [`Self::fit_on`] と同じ。
    ///
    /// # Examples
    ///
    /// ```
    /// use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
    /// use fandhe_ai::optim::SgdConfig;
    /// use fandhe_ai::{AutodiffError, BackendError, Device, Tensor};
    ///
    /// let mut model = Sequential::new()
    ///     .add_linear(2, 2, 1)
    ///     .unwrap()
    ///     .add_silu();
    /// model
    ///     .compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
    ///     .unwrap();
    /// let x = Tensor::new(vec![0.0f32; 8], &[4, 2]).unwrap();
    /// let y = Tensor::new(vec![0.0f32; 8], &[4, 2]).unwrap();
    /// let r = model.fit_on_with_callbacks(
    ///     Device::Cpu,
    ///     &x,
    ///     &y,
    ///     FitConfig::new(1, 2),
    ///     None,
    ///     &mut [],
    ///     &[],
    /// );
    /// assert!(matches!(
    ///     r,
    ///     Err(AutodiffError::Backend(BackendError::Unsupported(_)))
    /// ));
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn fit_on_with_callbacks<T: FitTarget>(
        &mut self,
        device: Device,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named_path_to(
            "fit_on_with_callbacks",
            x,
            y,
            config,
            &FitWeights::default(),
            validation,
            callbacks,
            metrics,
            None,
            None,
            FitPath::Device(device),
            &mut StderrLineWriter,
        )
    }

    /// GPU 固有の静的事前検査（E1。決定記録 §4）。副作用なし（store 生成・転送・モデル／
    /// ロガーへの書き込みをしない）。順序は決定記録の列挙順: デバイス → 能力 → モデル →
    /// 損失 → optimizer → 組合せ → eval 経路。デバイスの解決と能力（`MemoryOps`）は利用者が先に
    /// 直す問題が違うため単独で早期に返し、その後の静的な未対応は [`Self::fit_on_static_check`] が
    /// まとめて 1 つの `Unsupported` にする（#4639）。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_on_precheck(
        &self,
        device: Device,
        method: &'static str,
        config: &FitConfig,
        compiled: &Compiled,
        callbacks: &[Callback],
        shapes: FitOnInputShapes<'_>,
        has_metrics: bool,
    ) -> Result<FitOnLayerPlan, AutodiffError> {
        let ctx = format!("Sequential::{method}");
        let bk = AutodiffError::Backend;
        // 1) デバイスの解決（不在・範囲外 ordinal は tape_for と同じ BackendError）。
        let ops = crate::resolve_ops(device).map_err(bk)?;
        // 2) デバイス能力（MemoryOps）。
        check_memory_ops(&*ops, device, &ctx).map_err(bk)?;
        // 3) 以降はデバイスの静的能力表だけで決まる検査（副作用なし）。
        self.fit_on_static_check(
            device_fit_caps(device),
            method,
            config,
            compiled,
            callbacks,
            shapes,
            has_metrics,
        )
        .map_err(bk)
    }

    /// [`Self::fit_on_precheck`] の静的な検査の本体（層・損失・optimizer・組合せ・eval 経路）。
    /// 能力表を引数に取るため、Linux CI から CUDA・Metal・CPU の表で複数箇所の報告を検査できる
    /// （`check_device_*_with_caps` と同じ方針）。最初の 1 件で打ち切らず、`Unsupported` を全部集めて
    /// 1 つの報告文にする（イシュー #4639。拒否する構成の集合・エラーの型は変えない）。`Unsupported`
    /// 以外のエラーは、先に `Unsupported` が集まっていなければ従来どおりそのまま返す。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_on_static_check(
        &self,
        caps: DeviceFitCaps,
        method: &'static str,
        config: &FitConfig,
        compiled: &Compiled,
        callbacks: &[Callback],
        shapes: FitOnInputShapes<'_>,
        has_metrics: bool,
    ) -> Result<FitOnLayerPlan, BackendError> {
        let has_validation = shapes.validation_x.is_some();
        let ctx = format!("Sequential::{method}");
        let mut fs = FitOnFindings::new();
        // 3) モデル（層の許可リスト）。計画が作れなくても、分類済みの層だけで分かる拒否は集める。
        let mut fail_has_mha = false;
        let mut fail_non_dense = false;
        let plan = match self.fit_on_layer_plan_collect(&ctx, Some(caps)) {
            Ok(plan) => Some(plan),
            Err(f) => {
                if f.findings.is_empty()
                    && let Some(hard) = f.hard
                {
                    return Err(hard);
                }
                for m in f.findings {
                    fs.push(m);
                }
                if f.structure_unchecked {
                    fs.mark_structure_unchecked();
                }
                fail_has_mha = f.has_mha_chain;
                fail_non_dense = f.non_dense;
                None
            }
        };
        if let Some(plan) = &plan {
            let mut cap_msgs = Vec::new();
            plan.check_device_activations_collect(caps, &ctx, &mut cap_msgs);
            // ノード経路（LayerNorm・Embedding・MHA。#4495）と CNN 層（Conv2d・MaxPool2d・Flatten。#4494）は、
            // デバイスの層フラグ（CPU・CUDA・Metal が開いた層だけ true。#4510・#4521）を常駐チェーンの静的検証より先に判定する。
            plan.check_device_layers_collect(caps, &ctx, &mut cap_msgs);
            for m in cap_msgs {
                fs.push(m);
            }
            // 常駐チェーン（`plan_train_chain`）と同じ静的検証（活性化の位置規則・最終出力幅 0）。CNN 経路の
            // 構造検査は `fit_on_layer_plan` 内で済ませてある（Linear 領域に活性化のない中間 Linear が合法なため
            // dense の述語は使わない）。ノード経路は `validate_nodes` が済ませてある（`check_chain_static` が
            // 何もしない）。
            if matches!(plan.route, FitOnRoute::Dense) {
                fs.absorb(plan.check_chain_static(&ctx))?;
            }
        }
        // 4) 損失。
        match compiled.loss {
            Loss::Mse | Loss::CrossEntropy => {}
            Loss::L1
            | Loss::Bce
            | Loss::BceWithLogits
            | Loss::Nll
            | Loss::KlDiv
            | Loss::Huber
            | Loss::SmoothL1 => {
                fs.push(format!(
                    "{ctx}: 損失 {:?} は GPU の学習ループでは未対応（Mse・CrossEntropy のみ）",
                    compiled.loss
                ));
            }
        }
        // 5) optimizer。
        match &compiled.optimizer {
            OptimizerState::Adam(_) | OptimizerState::AdamW(_) => {
                // ノード列のチェーンは #4490 で Adam・AdamW に対応した（CNN・LayerNorm・Embedding）。
                // MultiheadAttention を含む計画だけは `mha_train` の更新段が SGD 専用のため、チェーンが
                // store 生成後に拒否する構成を通さず、ここで store 生成前に拒否する。
                let has_mha = match &plan {
                    Some(p) => p
                        .nodes
                        .as_ref()
                        .is_some_and(|ns| fit_on_nodes::has_mha_chain_node(ns)),
                    None => fail_has_mha,
                };
                if has_mha {
                    fs.push(format!(
                        "{ctx}: MultiheadAttention を含むモデルの GPU の学習ループは SGD（momentum = 0）\
                         だけ対応（Adam・AdamW の MHA 更新段は未対応）"
                    ));
                }
                // CNN・ノード経路の Adam はデバイスの専用フラグで判定する（CUDA・Metal は A2 の承認まで SGD だけ。#4510・#4521）。
                match &plan {
                    Some(p) => fs.absorb(p.check_device_optimizer_with_caps(caps, true, &ctx))?,
                    None => {
                        if fail_non_dense && !caps.node_chain_adam {
                            fs.push(format!(
                                "{ctx}: CNN・LayerNorm・Embedding・MultiheadAttention・TransformerEncoder を含むモデルの \
                                 Adam・AdamW はこのデバイスの GPU の学習ループでは未対応（SGD〈momentum = 0〉だけ対応）"
                            ));
                        }
                    }
                }
            }
            // momentum != 0 は更新のたびに速度バッファが変わるが、常駐 store にはそれをホストの SGD へ
            // 書き戻す経路がない（`export_adam_state` は Adam 系だけ。決定記録 §4・§17 項目 7）。
            // 呼び出し間で状態を持ち越せないため書き戻しが入るまで拒否する。述語はチェーンの更新段と共有。
            OptimizerState::Sgd(sgd) => {
                if chain_sgd_uses_velocity(sgd.config()) {
                    fs.push(format!(
                        "{ctx}: momentum != 0 の SGD は GPU の学習ループでは未対応（速度バッファを\
                         ホストの optimizer へ書き戻す経路がない。momentum = 0 の SGD・Adam・AdamW は対応）"
                    ));
                }
            }
            OptimizerState::RmsProp(_)
            | OptimizerState::Adagrad(_)
            | OptimizerState::Lamb(_)
            | OptimizerState::Lbfgs(_)
            | OptimizerState::Adadelta(_)
            | OptimizerState::Adamax(_)
            | OptimizerState::NAdam(_)
            | OptimizerState::RAdam(_) => {
                fs.push(format!(
                    "{ctx}: optimizer {:?} は GPU の学習ループでは未対応（Sgd〈momentum = 0〉・Adam・AdamW のみ）",
                    compiled.optimizer
                ));
            }
        }
        // 5.5) ノード経路の入力 shape（学習 x・検証 x）。ホストも受け付けるがチェーンが受けない構成
        // だけを `Unsupported` にする（ホストが拒否する shape は従来どおりバッチごとの
        // `host_forward_shape_check` が同じ variant で返す。#4495 計画 §4.3）。
        match &plan {
            Some(plan) => {
                plan.check_nodes_input(shapes.train_x, compiled.loss, &ctx, "学習データ", &mut fs);
                if let Some(vx) = shapes.validation_x {
                    plan.check_nodes_input(vx, compiled.loss, &ctx, "検証データ", &mut fs);
                }
            }
            None => {
                // 出力 rank が要る判定は計画があるときだけ。MHA 列の CE は rank によらず拒否なので先に出せる。
                if compiled.loss == Loss::CrossEntropy && fail_has_mha {
                    fs.push(format!(
                        "{ctx}: CrossEntropy は MultiheadAttention・TransformerEncoder を含むモデルでは GPU の学習\
                         ループでは未対応（トークン単位 CE の意味論が未定）"
                    ));
                }
            }
        }
        // 6) 組合せ。
        if compiled.amp.is_some() {
            fs.push(format!(
                "{ctx}: AMP（compile_with_amp）は GPU の学習ループでは未対応"
            ));
        }
        if !compiled.param_groups.is_empty() {
            fs.push(format!("{ctx}: param groups は GPU の学習ループでは未対応"));
        }
        if config.accumulate_steps > 1 {
            fs.push(format!(
                "{ctx}: accumulate_steps > 1（勾配累積）は GPU の学習ループでは未対応"
            ));
        }
        for cb in callbacks {
            match cb {
                Callback::Ema(_) => {
                    fs.push(format!(
                        "{ctx}: Callback::Ema は GPU の学習ループでは未対応"
                    ));
                }
                Callback::Swa(_) => {
                    fs.push(format!(
                        "{ctx}: Callback::Swa は GPU の学習ループでは未対応"
                    ));
                }
                // 重みのスナップショットを要する `ModelCheckpoint`・`restore_best_weights = true` の
                // `EarlyStopping` は #4377 で対応した（常駐 store の現在の重みから取る。ホストの
                // `state_dict()` は終了時まで学習前の重みのため使わない）。
                Callback::ModelCheckpoint(_)
                | Callback::EarlyStopping(_)
                | Callback::LrSchedule(_)
                | Callback::CsvLogger(_)
                | Callback::JsonLogger(_)
                | Callback::Lambda(_) => {}
            }
        }
        // `validation_split` は拒否しない（#4420 で解除）。分割は呼び出し側の (1.9) がホスト側で
        // 済ませ、`has_validation` には分割後の検証データの有無が渡る。よって次の 7)・8) は
        // 分割による検証データにも明示の validation と同じく適用される。計画がないと静的に決まらないため
        // 計画があるときだけ判定する。
        if let Some(plan) = &plan {
            // 7) eval 経路（検証データ。決定記録 §17 項目 4）。
            if has_validation && !plan.eval_chain_is_buildable() {
                fs.push(format!(
                    "{ctx}: 検証データの評価経路は Linear と直後の ReLU・Sigmoid・Tanh・GELU だけに\
                    対応する（このモデルの構成では GPU で評価できない）"
                ));
            }
            // 8) 分類 metrics のクラス幅（決定記録 §4・§6）。検証でデバイス行 argmax を使うのは、検証データと
            // metrics がともにあるときだけ。予測クラスは f32 の添字で表すため C <= 2^24 でなければならず、
            // 最終 Linear の幅（ホストの形状メタデータ）から静的に判定できる。ログ初期化・store 作成・最初の
            // epoch の更新より前に拒否する（検証の argmax で初めて落ちると、更新後のエラーになる）。
            if has_validation
                && has_metrics
                && let Some(c) = plan.final_out_features()
                && c > fandhe_ai_tensor_core::ARGMAX_ROWS_MAX_CLASSES
            {
                fs.push(format!(
                    "{ctx}: 分類 metrics はクラス数 C <= {}（予測クラスを f32 の添字で表すため）でなければ GPU の\
                     学習ループでは未対応（最終層の幅 {}）",
                    fandhe_ai_tensor_core::ARGMAX_ROWS_MAX_CLASSES,
                    c
                ));
            }
        }
        let empty = fs.is_empty();
        fs.finish(&ctx)?;
        match plan {
            Some(plan) if empty => Ok(plan),
            _ => Err(BackendError::Unsupported(format!(
                "{ctx}: 静的検査の結果が不整合（内部契約違反。fail-closed）"
            ))),
        }
    }
    /// `method`（呼び出し元の公開メソッド名。[`Self::fit`]／
    /// [`Self::fit_with_callbacks`]／[`Self::fit_with_metrics`] の
    /// いずれか）を渡し、エラーメッセージが実際に呼ばれた公開メソッド
    /// 名を名乗るようにする（イシュー #1763 PR #1883 レビュー指摘の
    /// 是正を踏襲）。`metrics` はイシュー #2072 で追加した引数——
    /// [`Self::fit`]／[`Self::fit_with_callbacks`] は `&[]` で委譲する
    /// ため、両者の演算列・戻り値は本引数追加の前後で変化しない。
    /// `custom_step`（イシュー #2184）は [`CustomStepHook`] doc 参照——
    /// 既存 3 入口はいずれも `None` で委譲するため、本引数追加自体は
    /// それらの演算列・戻り値を一切変えない（R3）。
    #[allow(clippy::too_many_arguments)]
    fn fit_with_callbacks_named<T: FitTarget>(
        &mut self,
        method: &'static str,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        weights: &FitWeights<'_>,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        custom_step: Option<&mut CustomStepHook<'_, T>>,
        prefetch: Option<PrefetchConfig>,
    ) -> Result<History, AutodiffError> {
        // 進捗表示（イシュー #4408）の出力先は stderr 固定。差し替え口は
        // [`Self::fit_with_callbacks_named_to`] のみ（テスト用。公開面には出さない）。
        self.fit_with_callbacks_named_to(
            method,
            x,
            y,
            config,
            weights,
            validation,
            callbacks,
            metrics,
            custom_step,
            prefetch,
            &mut StderrLineWriter,
        )
    }

    /// [`Self::fit_with_callbacks_named_path_to`] を [`FitPath::Host`]（既存の CPU Tape 経路）で呼ぶ
    /// 薄い入口。`progress` は [`Verbosity::Epoch`] のときだけ書かれる進捗行の出力先
    /// （イシュー #4408。テストが `Vec<u8>` へ差し替える）。既存 6 入口の演算列・エラー・
    /// 順序は経路引数の追加前後で変わらない。
    #[allow(clippy::too_many_arguments)]
    fn fit_with_callbacks_named_to<T: FitTarget>(
        &mut self,
        method: &'static str,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        weights: &FitWeights<'_>,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        custom_step: Option<&mut CustomStepHook<'_, T>>,
        prefetch: Option<PrefetchConfig>,
        progress: &mut dyn Write,
    ) -> Result<History, AutodiffError> {
        self.fit_with_callbacks_named_path_to(
            method,
            x,
            y,
            config,
            weights,
            validation,
            callbacks,
            metrics,
            custom_step,
            prefetch,
            FitPath::Host,
            progress,
        )
    }

    /// [`Self::fit_with_callbacks_named`] の本体。`path` が [`FitPath::Device`] のときだけ、
    /// 引数・組合せの検証群の後・`EarlyStopping` のリセットの前に GPU 固有の静的事前検査
    /// （E1。`docs/compat-gpu-fit-entry-decision.md` §4）を差し込む。検証群を 1 つの関数で
    /// 共有することで、既存の検査が E1 より先に同じエラーを返す順序を構造で保つ
    /// （イシュー #4375）。`progress` は [`Verbosity::Epoch`] のときだけ書かれる進捗行の
    /// 出力先（イシュー #4408）。
    #[allow(clippy::too_many_arguments)]
    fn fit_with_callbacks_named_path_to<T: FitTarget>(
        &mut self,
        method: &'static str,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        weights: &FitWeights<'_>,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        custom_step: Option<&mut CustomStepHook<'_, T>>,
        prefetch: Option<PrefetchConfig>,
        path: FitPath,
        progress: &mut dyn Write,
    ) -> Result<History, AutodiffError> {
        // (1) 未 compile 検査・compiled の一時取り出し（借用衝突回避。
        // `run_fit` 内で `bind`〈&self 借用〉と `self.compiled`〈&mut
        // self 借用〉を同時に持てないため、compiled を一旦取り外して
        // 別変数として扱う。結果を問わず必ず書き戻す）。
        let mut compiled = self.compiled.take().ok_or_else(|| not_compiled(method))?;

        // (2) 引数検査（モード変更・DataLoader 構築より前。早期 Err は
        // モード変更前のため復元不要——ただし compiled は既に take 済み
        // なのでここで明示的に書き戻す）。
        if config.epochs == 0 {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: epochs == 0"
            )));
        }
        // イシュー #2398: `add_module` で積んだパラメータ持ちの独自層は `bind` が追跡せず
        // 学習されないため、モード変更・DataLoader 構築より前に型付き拒否する。
        if let Err(e) = self.reject_untracked_parametric_layer(&format!("Sequential::{method}")) {
            self.compiled = Some(compiled);
            return Err(e);
        }
        // イシュー #2530: batch_first=false の MHA は DataLoader の第 0 軸分割と不整合のため拒否。
        if let Err(e) = self.reject_seq_first_layer_for_fit(&format!("Sequential::{method}")) {
            self.compiled = Some(compiled);
            return Err(e);
        }
        // (1.5) 勾配累積（イシュー #2180）の引数検査。`accumulate_steps
        // == 0` はウィンドウ幅として意味を持たない（fail-closed）。
        if config.accumulate_steps == 0 {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: accumulate_steps == 0"
            )));
        }
        // AMP（[`Self::compile_with_amp`]）と `accumulate_steps > 1` の
        // 組み合わせは未実装（実装計画 §3.4「代替」方式）。AMP は
        // `GradScaler::update` を「窓ごとに 1 回」呼ぶ必要があるが、
        // 現在の実装は `accumulate_steps == 1` の場合と bit 同一を保つ
        // ため各マイクロバッチで step／update するAMP 経路をそのまま
        // 維持しており、`accumulate_steps > 1` と組み合わせると
        // `scaler.update` が窓ごとではなくマイクロバッチごとに呼ばれて
        // しまう（scale の意味論が崩れる）。fail-closed に拒否する。
        if config.accumulate_steps > 1 && compiled.amp.is_some() {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: accumulate_steps > 1 は \
                 compile_with_amp（AMP）と併用できない（イシュー #2180 \
                 スコープ外）"
            )));
        }
        // (1.6) カスタム学習 step フック（イシュー #2184）の組み合わせ
        // 検査。いずれも fail-closed（実装計画 §3.4）:
        // - AMP: `GradScaler::scale_loss`／`unscale`／`update` は既定
        //   step の一部で、フックが迂回すると scaler 状態が崩れる。
        // - 勾配累積: 更新の粒度をフック側が持つため、`accumulate_steps`
        //   のウィンドウ処理と両立しない。
        if custom_step.is_some() && compiled.amp.is_some() {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: カスタム学習 step フックは \
                 compile_with_amp（AMP）と併用できない（イシュー #2184）"
            )));
        }
        if custom_step.is_some() && config.accumulate_steps > 1 {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: カスタム学習 step フックは \
                 accumulate_steps > 1（勾配累積）と併用できない \
                 （イシュー #2184）"
            )));
        }
        // (1.7) L-BFGS（イシュー #2172）の組み合わせ検査。いずれも
        // fail-closed（`compat::training::Optimizer::Lbfgs` doc「非対応の
        // 組み合わせ」節参照）:
        // - `accumulate_steps > 1`: L-BFGS の 1 outer step は closure を
        //   複数回評価して 1 回のパラメータ更新を行う独自のウィンドウ
        //   処理を内包しており、マイクロバッチ勾配の逐次加算という
        //   `accumulate_steps` の意味論とかみ合わない。
        // - カスタム学習 step フック: フックのシグネチャは `&Sequential`
        //   （不変参照）しかモデルへ渡さないため、trial パラメータを
        //   都度書き込む L-BFGS の closure（`model.apply_parameters`
        //   に `&mut Sequential` を要求する）をフック内から駆動できない。
        if config.accumulate_steps > 1 && matches!(compiled.optimizer, OptimizerState::Lbfgs(_)) {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: accumulate_steps > 1 は \
                 Optimizer::Lbfgs と併用できない（イシュー #2172）"
            )));
        }
        if custom_step.is_some() && matches!(compiled.optimizer, OptimizerState::Lbfgs(_)) {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: カスタム学習 step フックは \
                 Optimizer::Lbfgs と併用できない（イシュー #2172。フックは \
                 &Sequential〈不変参照〉しか受け取らず closure 駆動の \
                 trial パラメータ書き込みを実行できない）"
            )));
        }
        // (1.8) EMA（イシュー #2560。決定記録 `docs/autodiff-ema-decision.md` §10.2 (g)・
        // §10.3）の組み合わせ検査。いずれも fit 開始前の fail-closed 拒否:
        // - `Callback::Ema` の複数指定（shadow が二重になり意味が定まらない）
        // - L-BFGS（1 outer step 内の複数回評価で「step 直後」が定義できない）
        // - カスタム train_step フック（更新位置をフック側が持つ）
        // AMP は拒否しない（イシュー #3831。決定記録 §17）。skip step では `updated == None` と
        // なり shadow と `num_updates` は更新されない。
        // `Monitor::Loss` の `ModelCheckpoint`／`EarlyStopping` との併用は拒否しない
        // （決定記録 §15。イシュー #2844）。
        let ema_count = callbacks
            .iter()
            .filter(|cb| matches!(cb, Callback::Ema(_)))
            .count();
        if ema_count > 0 {
            let reason = if ema_count > 1 {
                Some("Callback::Ema は複数指定できない")
            } else if matches!(compiled.optimizer, OptimizerState::Lbfgs(_)) {
                Some("Callback::Ema は Optimizer::Lbfgs と併用できない")
            } else if custom_step.is_some() {
                Some("Callback::Ema はカスタム学習 step フックと併用できない")
            } else {
                None
            };
            if let Some(reason) = reason {
                self.compiled = Some(compiled);
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: {reason}（イシュー #2560）"
                )));
            }
        }
        // (1.8b) SWA（イシュー #3059。決定記録 `docs/autodiff-swa-decision.md` §16.4）の併用検査。
        // いずれも fit 開始前の fail-closed 拒否（最初に当たった理由を採用）。位置は
        // `begin_fit`・モード切替・DataLoader 構築より前のため、拒否時はモデル・callback は不変。
        let swa_count = callbacks
            .iter()
            .filter(|cb| matches!(cb, Callback::Swa(_)))
            .count();
        if swa_count > 0 {
            let has_ema = callbacks.iter().any(|cb| matches!(cb, Callback::Ema(_)));
            let es_restores = callbacks
                .iter()
                .any(|cb| matches!(cb, Callback::EarlyStopping(es) if es.restores_best_weights()));
            let reason = if swa_count > 1 {
                Some("Callback::Swa は複数指定できない")
            } else if matches!(compiled.optimizer, OptimizerState::Lbfgs(_)) {
                Some("Callback::Swa は Optimizer::Lbfgs と併用できない")
            } else if custom_step.is_some() {
                Some("Callback::Swa はカスタム学習 step フックと併用できない")
            } else if compiled.amp.is_some() {
                Some(
                    "Callback::Swa は compile_with_amp（AMP）と併用できない（skip step と平均の関係が未決のため）",
                )
            } else if has_ema {
                Some(
                    "Callback::Swa は Callback::Ema と併用できない（fit 終了時の重みの意味が衝突するため）",
                )
            } else if es_restores {
                Some("Callback::Swa は EarlyStopping::restore_best_weights(true) と併用できない")
            } else if !compiled.optimizer.supports_lr_schedule() {
                Some(
                    "Callback::Swa は set_lr を提供しない optimizer（RmsProp／Adagrad／Lamb）と併用できない",
                )
            } else if !compiled.param_groups.is_empty() {
                Some(
                    "Callback::Swa は compile_with_param_groups で param groups を設定した状態では併用できない",
                )
            } else {
                None
            };
            if let Some(reason) = reason {
                self.compiled = Some(compiled);
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: {reason}（イシュー #3059）"
                )));
            }
        }
        // (1.9) validation_split（イシュー #2564）の解決。実際に検証データを生成する分割
        // のときだけ「validation あり」として扱い（`docs/compat-fit-sample-weighting-
        // decision.md` §11.4）、以降の validation 参照（callbacks／metrics／ロガー／
        // `run_fit`）はすべて分割後の実効値を見る。`±0.0` は分割なし。
        let split_at = match resolve_validation_split(
            method,
            config.validation_split_bits,
            x.shape().first().copied(),
            y.shape().first().copied(),
            validation.is_some(),
        ) {
            Ok(v) => v,
            Err(e) => {
                self.compiled = Some(compiled);
                return Err(e);
            }
        };
        let split_owned = match split_at {
            Some(at) => match split_for_validation(method, x, y, at) {
                Ok(v) => Some(v),
                Err(e) => {
                    self.compiled = Some(compiled);
                    return Err(e);
                }
            },
            None => None,
        };
        let (x, y, validation) = match &split_owned {
            Some((x_tr, y_tr, x_val, y_val)) => (x_tr, y_tr, Some((x_val, y_val))),
            None => (x, y, validation),
        };
        // 学習側の `sample_weight` も同じ位置で切る（検証側には使わない）。
        let n_total = split_owned
            .as_ref()
            .map(|(x_tr, _, x_val, _)| {
                x_tr.shape().first().copied().unwrap_or(0)
                    + x_val.shape().first().copied().unwrap_or(0)
            })
            .or_else(|| x.shape().first().copied())
            .unwrap_or(0);
        if let Err(e) = validate_fit_weights(
            method,
            weights,
            n_total,
            compiled.loss,
            matches!(compiled.optimizer, OptimizerState::Lbfgs(_)),
            custom_step.is_some(),
        ) {
            self.compiled = Some(compiled);
            return Err(e);
        }
        let sliced_weights;
        let weights: &FitWeights<'_> = match (split_at, weights.sample_weight) {
            (Some(at), Some(sw)) => {
                sliced_weights = FitWeights {
                    class_weight: weights.class_weight.clone(),
                    sample_weight: sw.get(..at),
                };
                &sliced_weights
            }
            _ => weights,
        };
        if validation.is_none()
            && let Some(offending) = callbacks.iter().find(|cb| cb.requires_validation())
        {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: callback {offending:?} は \
                 Monitor::ValLoss または Monitor::ValMetric を監視するが \
                 validation が None"
            )));
        }
        // (2.05) LrSchedule × set_lr 非対応 optimizer の fail-closed
        // 拒否（イシュー #2170）: `RmsProp`／`Adagrad`／`Lamb` は
        // `set_lr` を提供しないため、`Callback::LrSchedule` と組み
        // 合わせても黙って LR 更新が効かないまま学習が進んでしまう
        // （`Optimizer` enum doc・`OptimizerState::set_lr` doc 参照）。
        // モード変更・パラメータ更新より前に検査する。
        if !compiled.optimizer.supports_lr_schedule()
            && callbacks
                .iter()
                .any(|cb| matches!(cb, Callback::LrSchedule(_)))
        {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: compile() した optimizer（RmsProp／\
                 Adagrad／Lamb のいずれか）は set_lr を提供しないため \
                 Callback::LrSchedule と併用できない"
            )));
        }
        // (2.06) param groups（イシュー #2553・#3834。決定記録 §15.3）:
        // groups が空でないとき `Callback::LrSchedule` は、AMP 入口だけ拒否を
        // 維持する（§14.10 点 4・§15.10 点 6）。非 AMP 入口では全 group 共通の
        // 倍率（group.lr × 現在 lr ／ base_lr）で受理し、epoch 開始時に有効
        // groups を組み立てる。
        let has_lr_schedule = callbacks
            .iter()
            .any(|cb| matches!(cb, Callback::LrSchedule(_)));
        if !compiled.param_groups.is_empty() {
            if compiled.amp.is_some() && has_lr_schedule {
                self.compiled = Some(compiled);
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: compile_with_amp_and_param_groups（AMP）で param \
                     groups を設定した状態では Callback::LrSchedule と併用できない"
                )));
            }
            // (2.06a) 倍率の分母 base_lr が 0／非有限なら倍率が定義できない。
            // compile 時には拒否しない（スケジュールなしの lr = 0 は現行で合法）。
            if has_lr_schedule && (compiled.base_lr == 0.0 || !compiled.base_lr.is_finite()) {
                let base = compiled.base_lr;
                self.compiled = Some(compiled);
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: compile 時の optimizer の lr（{base}）が 0 または \
                     非有限のため、param groups と Callback::LrSchedule は併用できない"
                )));
            }
            let n_slots = self.trainable_parameters().len();
            if let Some(slot) = compiled
                .param_groups
                .iter()
                .flat_map(|g| g.params.iter().copied())
                .find(|&slot| slot >= n_slots)
            {
                self.compiled = Some(compiled);
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: param_groups がスロット添字 {slot} を参照して \
                     いるが、学習対象パラメータは {n_slots} 件"
                )));
            }
        }
        // (2.1) metrics（イシュー #2072）: validation set 上でのみ定義
        // される指標のため、metrics 非空かつ validation が None なら
        // 拒否する。
        if !metrics.is_empty() && validation.is_none() {
            self.compiled = Some(compiled);
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: metrics が非空だが validation が None\
                 （metrics は validation set 上で定義される指標のため）"
            )));
        }
        // (2.2) callbacks が Monitor::ValMetric(m) を監視する場合、
        // `m` が `metrics` に含まれる（`value_at` が黙って `None` を
        // 返し callback がスキップされる穴を防ぐ）・非スカラー
        // （`Metrics::ConfusionMatrix`）でないことを検査する。
        for cb in callbacks.iter() {
            if let Some(super::callbacks::Monitor::ValMetric(m)) = cb.monitor() {
                if m == Metrics::ConfusionMatrix {
                    self.compiled = Some(compiled);
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: callback {cb:?} は \
                         Monitor::ValMetric(Metrics::ConfusionMatrix)（非スカラー）を \
                         監視できない"
                    )));
                }
                if !metrics.contains(&m) {
                    self.compiled = Some(compiled);
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: callback {cb:?} は Monitor::ValMetric({m:?}) を \
                         監視するが、{m:?} が metrics 引数に含まれない"
                    )));
                }
            }
        }
        // (2.3) metrics（イシュー #2072）は分類 target（`Tensor<i32>`）
        // でのみ定義される。`T = f32`（`Loss::Mse`）での呼び出しを
        // 演算列に入る前に拒否する。
        if !metrics.is_empty()
            && let Err(e) = T::require_metrics_support()
        {
            self.compiled = Some(compiled);
            return Err(e);
        }

        // (2.4) GPU 固有の静的事前検査（E1。イシュー #4375・決定記録 §4）。位置は既存の検証群の
        // 直後・`EarlyStopping` のリセット／ロガー／EMA／SWA の `begin_fit` より前（モード変更前）。
        // 失敗時は既存の早期 return と同じく `compiled` を書き戻すだけでよい。通った後は Host と
        // 同じ順（リセット → `begin_fit` → train モード → 本体 → `end_fit` → 復元。#4376 で処理順を戻した）。
        let fit_on_plan = if let FitPath::Device(device) = path {
            match self.fit_on_precheck(
                device,
                method,
                &config,
                &compiled,
                callbacks,
                FitOnInputShapes {
                    train_x: x.shape(),
                    validation_x: validation.map(|(xv, _)| xv.shape()),
                },
                !metrics.is_empty(),
            ) {
                Ok(plan) => Some((device, plan)),
                Err(e) => {
                    self.compiled = Some(compiled);
                    return Err(e);
                }
            }
        } else {
            None
        };

        // (2.5) EarlyStopping はこの fit 呼び出しの開始時に必ずリセット
        // する（本メソッド doc「fit 呼び出しをまたぐ状態の扱い」節）。
        for cb in callbacks.iter_mut() {
            if let Callback::EarlyStopping(es) = cb {
                es.reset_for_fit();
            }
        }
        // (2.6) ロガーの fit 開始準備（列集合の確定・truncate／ヘッダ・既存
        // ファイルの検証。イシュー #2571）。失敗時は開いた分を解放し、
        // モード変更前なので `compiled` の書き戻しだけで `Err` を返す。
        for cb in callbacks.iter_mut() {
            let r = match cb {
                Callback::CsvLogger(l) => l.begin_fit(method, validation.is_some(), metrics),
                Callback::JsonLogger(l) => l.begin_fit(method, validation.is_some(), metrics),
                _ => Ok(()),
            };
            if let Err(e) = r {
                for cb in callbacks.iter_mut() {
                    cb.end_fit();
                }
                self.compiled = Some(compiled);
                return Err(e);
            }
        }

        // (2.7) EMA の shadow 初期化（イシュー #2560。初回のみ現在の重みから作り、
        // 以降の fit では継続する）。失敗時はロガーと同じ後始末で `Err`。
        for i in 0..callbacks.len() {
            let r = match &mut callbacks[i] {
                Callback::Ema(e) => e.begin_fit(&*self),
                _ => Ok(()),
            };
            if let Err(e) = r {
                for cb in callbacks.iter_mut() {
                    cb.end_fit();
                }
                self.compiled = Some(compiled);
                return Err(e);
            }
        }

        // (2.8) SWA の初期化・継続時の退避復元（イシュー #3058。生の重みの書き戻しを
        // 含むため train モード切替前の最後の前処理）。失敗時は EMA と同じ後始末で `Err`。
        for i in 0..callbacks.len() {
            let r = match &mut callbacks[i] {
                Callback::Swa(s) => s.begin_fit(self),
                _ => Ok(()),
            };
            if let Err(e) = r {
                for cb in callbacks.iter_mut() {
                    cb.end_fit();
                }
                self.compiled = Some(compiled);
                return Err(e);
            }
        }

        // (3) train モードへ切り替え（Dropout 入りモデルのマスク適用の
        // ため）。復元は成功・失敗いずれの経路でも必ず行う。
        let prev_training = self.training();
        self.set_training(true);

        let result = match &fit_on_plan {
            Some((device, plan)) => self.run_fit_on(
                method,
                &mut compiled,
                *device,
                plan,
                x,
                y,
                config,
                validation,
                callbacks,
                metrics,
                progress,
                &FitOnHooks::current(),
            ),
            None => self.run_fit(
                method,
                &mut compiled,
                x,
                y,
                config,
                weights,
                validation,
                callbacks,
                metrics,
                custom_step,
                prefetch,
                progress,
            ),
        };

        // SWA: `Err` 終了時は begin_fit で戻した生の重みから平均化重みへ復帰する（イシュー #3058）。
        if result.is_err() {
            for cb in callbacks.iter_mut() {
                if let Callback::Swa(s) = cb {
                    s.abort_fit(self);
                }
            }
        }

        // ロガーのハンドル解放（イシュー #2571。全経路で必ず行う）。
        for cb in callbacks.iter_mut() {
            cb.end_fit();
        }

        // (4) モード復元・compiled の書き戻し（結果を問わず必ず行う。
        // fail-closed: 失敗した fit の後もモデルを「未 compile」状態へ
        // 落とさない）。
        self.set_training(prev_training);
        self.compiled = Some(compiled);
        result
    }

    /// [`Self::fit_with_callbacks`]／[`Self::fit_with_metrics`] の本体
    /// （compiled を取り出し済みの状態で呼ばれる。`&mut self` と
    /// `compiled: &mut Compiled` を独立した借用として受け取ることで、
    /// `self.bind(&tape)`〈`&self`〉と `compiled.optimizer.step`〈`&mut
    /// compiled`〉を同時に生かせる）。`method`（呼び出し元の公開
    /// メソッド名。イシュー #1763 PR #1883 レビュー指摘の是正）・
    /// `metrics`（イシュー #2072）を追加したことで引数が 9 個になり、
    /// `custom_step`（イシュー #2184。[`CustomStepHook`] doc 参照）で
    /// 10 個になり、`progress`（進捗行の出力先。イシュー #4408）で 11 個になった。呼び出し元は [`Self::fit_with_callbacks_named_to`]
    /// の 1 箇所のみのため、引数の構造体化は現状維持とする
    /// （`docs/compat-train-step-hook-decision.md` §6）。
    #[allow(clippy::too_many_arguments)]
    fn run_fit<T: FitTarget>(
        &mut self,
        method: &'static str,
        compiled: &mut Compiled,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        weights: &FitWeights<'_>,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        mut custom_step: Option<&mut CustomStepHook<'_, T>>,
        prefetch: Option<PrefetchConfig>,
        progress: &mut dyn Write,
    ) -> Result<History, AutodiffError> {
        let to_invalid_arg = |e: fandhe_ai_tensor_core::data::DataError| {
            AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
        };
        let x_dataset = TensorDataset::new(x.clone()).map_err(to_invalid_arg)?;
        let y_dataset = TensorDataset::new(y.clone()).map_err(to_invalid_arg)?;
        let loader_config = DataLoaderConfig::new(config.batch_size)
            .shuffle(config.shuffle)
            .drop_last(config.drop_last);
        // サンプル別重み（イシュー #2564）がある場合だけ第 3 成分として載せる。無い場合は
        // 従来の 2 成分ローダのまま（成分数はシャッフルの RNG 消費に影響しない）。
        let mut loader = match (weights.sample_weight, prefetch) {
            // prefetch は `fit_with_prefetch`（常に `FitWeights::default()`）専用で
            // サンプル別重みとは併用しない（下の `Some(sw)` 腕は prefetch を無視する）。
            (None, Some(cfg)) => {
                let len = Dataset::len(&x_dataset);
                let dataset = (x_dataset, y_dataset);
                // sampler を先に作る（`ZeroBatchSize` → `validate` の順は `DataLoader::new` と同じ）。
                let built = if config.shuffle {
                    let sampler = RandomSampler::new(len, config.batch_size, config.drop_last)
                        .map_err(to_invalid_arg)?;
                    PrefetchDataLoader::new(dataset, sampler, cfg)
                } else {
                    let sampler = SequentialSampler::new(len, config.batch_size, config.drop_last)
                        .map_err(to_invalid_arg)?;
                    PrefetchDataLoader::new(dataset, sampler, cfg)
                };
                FitLoader::Prefetch(built.map_err(to_invalid_arg)?)
            }
            (Some(sw), _) => {
                let mut buf: Vec<f32> = Vec::new();
                buf.try_reserve_exact(sw.len())
                    .map_err(|_| super::alloc_failed())?;
                buf.extend_from_slice(sw);
                let w_tensor = Tensor::new(buf, &[sw.len()]).map_err(AutodiffError::Shape)?;
                let w_dataset = TensorDataset::new(w_tensor).map_err(to_invalid_arg)?;
                FitLoader::Weighted(
                    DataLoader::new((x_dataset, y_dataset, w_dataset), loader_config)
                        .map_err(to_invalid_arg)?,
                )
            }
            (None, None) => FitLoader::Plain(
                DataLoader::new((x_dataset, y_dataset), loader_config).map_err(to_invalid_arg)?,
            ),
        };
        let weighted = weights.is_non_default();
        // 非有限勾配の検査（イシュー #2855）。fit 系の全入口（重みなしの `fit`／
        // `fit_with_callbacks`／`fit_with_metrics`／`fit_with_prefetch` と
        // `fit_with_weights`）は本ループを共有し、`weighted == false` では (1) 損失スカラー、
        // (2) マイクロバッチ単体の勾配、(3) 累積境界、(4) epoch 末の端数 flush の 4 検査が
        // 走らない。うち (3)(4) だけを `accumulate_steps > 1` でも有効化する（optimizer へ
        // 渡す累積勾配の f32 加算 overflow が黙ってパラメータを汚染するのを防ぐ）。
        // (1)(2) は重み付き専用のままで、累積を使わない直接 step は挙動・bit とも不変。
        let check_accumulated = weighted || config.accumulate_steps > 1;

        // `Vec::with_capacity` は capacity overflow（`config.epochs`
        // が巨大・`usize::MAX` 近辺等）で panic する（本番経路の panic
        // 禁止。`.claude/rules/security.md` A03 の精神）。`try_reserve_exact`
        // で失敗可能にし、確保失敗は非アロケーションな
        // `AutodiffError::Shape(ShapeError::ElementCountOverflow)`
        // （[`super::alloc_failed`]。イシュー #2249）へマッピングして
        // 呼び出し元（[`Self::fit_with_callbacks`]）の既存復元経路
        // （train／eval モード巻き戻し・`compiled` 復元）へ返す。確保
        // 失敗の*報告*自体が新たなヒープ確保（`format!` の `String`）を
        // 行わないようにするため、診断メッセージは持たせない。
        let mut loss = Vec::new();
        loss.try_reserve_exact(config.epochs)
            .map_err(|_| super::alloc_failed())?;
        // `val_loss` は `validation.is_some()` のときのみ epochs 分
        // 確保する（`None` の場合は空のまま。`History::val_loss` doc
        // 参照）。
        let mut val_loss = Vec::new();
        if validation.is_some() {
            val_loss
                .try_reserve_exact(config.epochs)
                .map_err(|_| super::alloc_failed())?;
        }
        let mut lr = Vec::new();
        lr.try_reserve_exact(config.epochs)
            .map_err(|_| super::alloc_failed())?;
        // `val_metrics` は `validation.is_some() && !metrics.is_empty()`
        // のときのみ epochs 分確保する（`History::val_metrics` doc
        // 参照）。
        let mut val_metrics = Vec::new();
        if validation.is_some() && !metrics.is_empty() {
            val_metrics
                .try_reserve_exact(config.epochs)
                .map_err(|_| super::alloc_failed())?;
        }
        let mut history = History {
            loss,
            val_loss,
            lr,
            val_metrics,
            stopped_epoch: None,
        };

        // 本体は `'epochs_block` ラベル付きブロックへ包み、`?` による
        // 早期 return を `break 'epochs_block Err(..)` に置き換える
        // （イシュー #1763 PR #1883 レビュー指摘: 従来はここで直接
        // `return Err(..)`／`?` していたため、epoch 途中のエラー
        // （`LrSchedule::advance` の失敗・バリデーション失敗・
        // `count == 0` 等）が下記「fit 終了時」の `restore_best_weights`
        // を素通りしてしまい、`EarlyStopping` が既に保持していたベスト
        // 重みスナップショットが失われたまま次回 `fit_with_callbacks`
        // 呼び出しで `reset_for_fit` により消えていた）。この block 式
        // により、正常完走・`break 'epochs`（patience 打ち切り）・
        // エラーのいずれの経路でも必ずブロック直後の
        // `restore_best_weights` 処理へ到達する。
        let mut targets_checked = false;
        // 進捗表示（イシュー #4408）の列集合は fit 開始時に 1 回だけ求める。
        // `Silent` では確保も `Instant::now()` も行わない。
        let verbose_cols: Vec<&'static str> = if config.verbose == Verbosity::Silent {
            Vec::new()
        } else {
            super::logger_io::columns(validation.is_some(), metrics)
        };
        let epoch_result: Result<(), AutodiffError> = 'epochs_block: {
            'epochs: for epoch_local in 0..config.epochs {
                // 進捗表示の所要時間は最初のバッチ・LR 同期の前から測る（#4408）。
                let epoch_start = (config.verbose != Verbosity::Silent).then(Instant::now);
                // (1) epoch 開始 LR 同期（[`Self::fit_with_callbacks`] doc
                // 「1 epoch の処理順序」節）。`LrSchedule` が 1 つもなくても
                // `history.lr` は常に記録する。
                for cb in callbacks.iter() {
                    if let Callback::LrSchedule(ls) = cb
                        && let Err(e) = compiled.optimizer.set_lr(ls.lr_for_epoch_begin())
                    {
                        break 'epochs_block Err(e);
                    }
                }
                // (1b) SWA の学習率（イシュー #3059。決定記録 §16.2）。`LrSchedule` の同期の後に
                // 別パスで書くため、callback の並び順に依らず SWA 区間では SWA が優先する。
                for cb in callbacks.iter_mut() {
                    if let Callback::Swa(s) = cb {
                        match s.lr_for_epoch(compiled.optimizer.lr()) {
                            Ok(Some(lr)) => {
                                if let Err(e) = compiled.optimizer.set_lr(lr) {
                                    break 'epochs_block Err(e);
                                }
                            }
                            Ok(None) => {}
                            Err(e) => break 'epochs_block Err(e),
                        }
                    }
                }
                history.lr.push(compiled.optimizer.lr());

                // (1c) 有効 param groups（イシュー #3834・決定記録 §15.3／§15.10 点 5）:
                // 現在 lr が compile 時の lr と異なるとき、各 group の lr に共通倍率
                // `現在 lr ／ base_lr` を掛ける（f64 計算・最後に 1 回 f32 へ downcast。
                // weight_decay には掛けない。lr = 0 の group は 0 のまま）。スケジュール
                // の有無によらず毎 epoch 評価し、素の fit でも倍率を持ち越す。一致時は
                // compile 時の groups をそのまま使い、既定経路を bit 同一に保つ。
                let cur_lr = compiled.optimizer.lr();
                let scaled_groups: Option<Vec<ParamGroup>> = if compiled.param_groups.is_empty()
                    || cur_lr.to_bits() == compiled.base_lr.to_bits()
                {
                    None
                } else {
                    let base = compiled.base_lr;
                    if base == 0.0 || !base.is_finite() {
                        break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                            "Sequential::{method}: compile 時の optimizer の lr（{base}）が 0 \
                             または非有限のため param groups の学習率倍率を定義できない"
                        )));
                    }
                    let mut v = Vec::with_capacity(compiled.param_groups.len());
                    for g in &compiled.param_groups {
                        // 倍率適用前の group.lr も検証する（負値×0 倍率が -0.0 となり
                        // `resolve_slot_hparams` の lr >= 0 検査をすり抜けるのを防ぐ）。
                        if !g.lr.is_finite() || g.lr < 0.0 {
                            break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                "Sequential::{method}: param group の学習率（{}）が負または非有限",
                                g.lr
                            )));
                        }
                        let lr = ((g.lr as f64) * (cur_lr as f64) / (base as f64)) as f32;
                        if !lr.is_finite() {
                            break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                "Sequential::{method}: param group の有効学習率が非有限（\
                                 group.lr={}・現在 lr={cur_lr}・基準 lr={base}）",
                                g.lr
                            )));
                        }
                        v.push(ParamGroup::new(g.params.clone(), lr, g.weight_decay));
                    }
                    Some(v)
                };
                let eff_groups: &[ParamGroup] =
                    scaled_groups.as_deref().unwrap_or(&compiled.param_groups);

                // (2) バッチループ（[`Self::fit`] と同一の演算列）。
                let mut weighted_sum = 0.0f64;
                let mut count = 0usize;
                // 勾配累積（イシュー #2180）: `acc` は累積中の勾配
                // （[`Sequential::trainable_grads`] と同じ位置対応順序）・
                // `micro` はこのウィンドウで処理したマイクロバッチ数。
                // 各 epoch の開始時に必ず空の状態から始まり、ウィンドウの
                // 境界（`micro == config.accumulate_steps`）または epoch
                // 末の端数フラッシュで必ず消費し尽くされる（fit 呼び出し
                // をまたいで持ち越さない）。`accumulate_steps == 1`
                // （既定）のとき、1 マイクロバッチ目で常に境界へ到達する
                // ため毎回 clone のみ（加算は一度も走らない）で
                // `compiled.optimizer.step` を呼ぶ——既存の非累積経路と
                // bit 完全一致する（R3）。
                let mut acc: Option<Vec<Tensor<f32>>> = None;
                let mut micro: u32 = 0;

                for batch in loader.iter() {
                    let (x_batch, y_batch, w_batch) = match batch {
                        Ok(v) => v,
                        Err(e) => {
                            break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                "Sequential::{method}: {e}"
                            )));
                        }
                    };
                    #[cfg(test)]
                    fit_on_loop::record_train_batch(&x_batch);
                    let n_batch = x_batch.shape().first().copied().unwrap_or(0);

                    // `updated == None` は AMP 有効時に非有限勾配で
                    // この step をスキップしたことを表す（イシュー
                    // #1961 実装計画 §2.3 手順 4。`optimizer.step`／
                    // `apply_parameters` を両方スキップし、`optimizer`
                    // の `step_count` も進めない）。AMP 無効
                    // （`compiled.amp.is_none()`）のときは常に `Some`
                    // であり、下記のブロック全体・エラー経路は
                    // AMP 導入前の実装と完全に同一（bit 同一契約）。
                    // EMA の shadow 更新もこの `Some` の内側でのみ走るため、skip step
                    // では shadow・`num_updates` とも変わらない（イシュー #3831）。
                    // カスタム学習 step フック（イシュー #2184）: `Some`
                    // なら既定のバッチ処理（このブロック直下の
                    // `else`）を丸ごと迂回し、フックの呼び出しだけで
                    // このバッチの loss・パラメータ更新を決める。
                    // AMP・勾配累積との併用は引数検査で fail-closed
                    // 拒否済み（本関数の呼び出し元 doc 参照）のため、
                    // フック使用時に `compiled.amp`／`micro`／`acc` へ
                    // 触れることはない。
                    let updated: Option<Vec<Tensor<f32>>> = if let Some(hook) = custom_step.as_mut()
                    {
                        let (loss_scalar, updated_from_hook) = match hook(
                            &*self,
                            &x_batch,
                            &y_batch,
                            &mut compiled.optimizer,
                            eff_groups,
                        ) {
                            Ok(v) => v,
                            Err(e) => break 'epochs_block Err(e),
                        };
                        // 既存経路（本関数 doc「適用順序契約」節）と同一の
                        // サンプル数重み付き平均集計式。非有限値もそのまま
                        // 記録する（既存経路と同じ）。
                        weighted_sum += loss_scalar as f64 * n_batch as f64;
                        count += n_batch;
                        updated_from_hook
                    } else if let OptimizerState::Lbfgs(lbfgs) = &mut compiled.optimizer {
                        // L-BFGS（イシュー #2172）: `lbfgs_batch_step` が
                        // snapshot 取得・closure 駆動の outer step・
                        // 成功時の `apply_parameters`／失敗時の snapshot
                        // 復元までを一元的に担う（`compat::training::
                        // Optimizer::Lbfgs` doc 参照）。AMP・勾配累積との
                        // 併用は引数検査で fail-closed 拒否済みのため、
                        // この分岐で `compiled.amp`／`micro`／`acc` へ
                        // 触れることはない（`compiled.amp` は
                        // `compile_with_amp` が `Optimizer::Lbfgs` を拒否
                        // するため常に `None`）。
                        let loss_scalar = match lbfgs_batch_step(
                            self,
                            lbfgs,
                            compiled.loss,
                            &x_batch,
                            &y_batch,
                            method,
                        ) {
                            Ok(v) => v,
                            Err(e) => break 'epochs_block Err(e),
                        };
                        weighted_sum += loss_scalar as f64 * n_batch as f64;
                        count += n_batch;
                        // パラメータは `lbfgs_batch_step` 内で既に
                        // `apply_parameters` 済みのため、本ループ末尾の
                        // 共通 `apply_parameters` 呼び出し（`updated` が
                        // `Some` の場合のみ実行）を起動しないよう `None`
                        // を返す。
                        None
                    } else {
                        let tape = crate::tape();
                        let bound = self.bind(&tape);
                        let x_var = tape.var(&x_batch);

                        let low_precision_dtype = compiled.amp.as_ref().map(|amp| amp.dtype);
                        let pred = match bound.forward_with_precision(
                            &tape,
                            &x_var,
                            low_precision_dtype,
                        ) {
                            Ok(v) => v,
                            Err(e) => break 'epochs_block Err(e),
                        };
                        // 非既定の重みでは、最初の forward でクラス数 C が判明した時点で
                        // `y` 全体の target を検査する（最初の optimizer.step より前。
                        // 後続バッチの不正 target で先行バッチが更新済みになるのを防ぐ）。
                        if weighted
                            && !targets_checked
                            && let [_, c] = pred.to_tensor().shape()
                        {
                            if let Err(e) = T::check_class_range(y, *c) {
                                break 'epochs_block Err(e);
                            }
                            if compiled.loss == Loss::CrossEntropy
                                && let Some(cls) = T::as_class_targets(y)
                                && let Err(e) = check_ce_coefs_for_all_batches(
                                    &cls.host_slice(),
                                    config.batch_size,
                                    config.drop_last,
                                    config.shuffle,
                                    weights,
                                )
                            {
                                break 'epochs_block Err(e);
                            }
                            targets_checked = true;
                        }
                        // 重みが既定なら従来どおり `T::loss_for`（bit 一致契約）。非既定の
                        // ときだけ重み付き損失（イシュー #2564）。
                        let loss_result = if weighted {
                            T::weighted_loss_for(
                                compiled.loss,
                                &tape,
                                &pred,
                                &y_batch,
                                w_batch.as_ref(),
                                weights.class_weight.as_ref(),
                            )
                        } else {
                            T::loss_for(compiled.loss, &tape, &pred, &y_batch)
                        };
                        let loss_var = match loss_result {
                            Ok(v) => v,
                            Err(e) => break 'epochs_block Err(e),
                        };
                        // 適用順序契約（手順 2）: **scale 前**の素の loss
                        // を常に記録する（非有限でも overflow をそのまま
                        // 可視化する。AMP 無効時は scale が存在しない
                        // ためこの値がそのまま記録対象）。
                        let loss_scalar = match loss_var.to_tensor().get(&[]) {
                            Some(v) => v,
                            None => {
                                break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                    "Sequential::{method}: loss の shape が [] ではない\
                                         （loss 演算の契約違反）"
                                )));
                            }
                        };
                        // 非既定の重み: 非有限の損失は History へ記録せず更新前に拒否する
                        // （重み付き和の f32 overflow 等。重みなし経路は従来どおり）。
                        if weighted && !loss_scalar.is_finite() {
                            break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                "Sequential::{method}: 重み付き損失が非有限（{loss_scalar}）の\
                                 ためパラメータ更新を拒否した（重み×損失の overflow の疑い）"
                            )));
                        }
                        weighted_sum += loss_scalar as f64 * n_batch as f64;
                        count += n_batch;

                        if let Some(amp) = compiled.amp.as_mut() {
                            // 適用順序契約（手順 3）: scale_loss → backward → unscale。
                            let scaled_loss = match amp.scaler.scale_loss(&loss_var) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            let grads = match tape.backward(&scaled_loss) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            let grad_refs = match bound.trainable_grads(&grads) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            let unscale_result = match amp.scaler.unscale(&grad_refs) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            if unscale_result.should_skip_step() {
                                // 適用順序契約（手順 4）: skip でも
                                // `scaler.update` は必ず呼ぶ。
                                if let Err(e) = amp.scaler.update(true) {
                                    break 'epochs_block Err(e);
                                }
                                None
                            } else {
                                // 適用順序契約（手順 5）: unscale 済み
                                // 勾配で optimizer.step。
                                let unscaled_refs: Vec<&Tensor<f32>> =
                                    unscale_result.grads.iter().collect();
                                let param_refs = self.trainable_parameters();
                                let stepped = match compiled.optimizer.step_dispatch(
                                    &param_refs,
                                    &unscaled_refs,
                                    eff_groups,
                                ) {
                                    Ok(v) => v,
                                    Err(e) => break 'epochs_block Err(e),
                                };
                                // 適用順序契約（手順 6）: 非 skip step も
                                // `scaler.update` を必ず呼ぶ（`amp` は
                                // `compiled.amp.as_mut()` から借用済みの
                                // まま・再取得しない）。
                                if let Err(e) = amp.scaler.update(false) {
                                    break 'epochs_block Err(e);
                                }
                                Some(stepped)
                            }
                        } else {
                            let grads = match tape.backward(&loss_var) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            let grad_refs = match bound.trainable_grads(&grads) {
                                Ok(v) => v,
                                Err(e) => break 'epochs_block Err(e),
                            };
                            // 非既定の重み: ゼロ重み行を出力側でマスクしても、内部層の overflow
                            // （`inf × 0 = NaN`）が勾配へ混入しうる。optimizer.step より前に
                            // 非有限勾配を拒否し、パラメータ汚染を防ぐ（レビュー指摘 #2823）。
                            if weighted
                                && let Err(e) = ensure_finite_grads(
                                    grad_refs.iter().copied(),
                                    method,
                                    "マイクロバッチ",
                                    weighted,
                                )
                            {
                                break 'epochs_block Err(e);
                            }

                            // 勾配累積（イシュー #2180）。AMP は
                            // `accumulate_steps > 1` と併用できない
                            // （引数検査で fail-closed 拒否済み）ため、
                            // この分岐にのみ累積ロジックを持つ。
                            micro += 1;
                            if micro == 1 {
                                // R3: 1 マイクロステップ目は clone のみ
                                // （算術を一切行わない）。
                                // `accumulate_steps == 1` のときは常に
                                // ここで境界に到達し、加算は一度も
                                // 起きないため既存経路と bit 同一になる。
                                let mut cloned: Vec<Tensor<f32>> = Vec::new();
                                if cloned.try_reserve_exact(grad_refs.len()).is_err() {
                                    break 'epochs_block Err(super::alloc_failed());
                                }
                                cloned.extend(grad_refs.iter().map(|g| (*g).clone()));
                                acc = Some(cloned);
                            } else {
                                let acc_buf = match acc.as_mut() {
                                    Some(buf) => buf,
                                    None => {
                                        break 'epochs_block Err(AutodiffError::InvalidArgument(
                                            format!(
                                                "Sequential::{method}: 勾配累積バッファが\
                                                 初期化されていない（内部不変条件違反）"
                                            ),
                                        ));
                                    }
                                };
                                if let Err(e) = accumulate_grads_into(acc_buf, &grad_refs, method) {
                                    break 'epochs_block Err(e);
                                }
                            }

                            if micro == config.accumulate_steps {
                                let param_refs = self.trainable_parameters();
                                let acc_buf = match acc.as_ref() {
                                    Some(buf) => buf,
                                    None => {
                                        break 'epochs_block Err(AutodiffError::InvalidArgument(
                                            format!(
                                                "Sequential::{method}: 勾配累積バッファが\
                                                 初期化されていない（内部不変条件違反）"
                                            ),
                                        ));
                                    }
                                };
                                // 累積後の f32 加算 overflow は個々のマイクロバッチ検査では
                                // 検出できないため、実際に渡す累積勾配を更新前に検査する。
                                if check_accumulated
                                    && let Err(e) = ensure_finite_grads(
                                        acc_buf.iter(),
                                        method,
                                        "累積境界",
                                        weighted,
                                    )
                                {
                                    break 'epochs_block Err(e);
                                }
                                let acc_refs: Vec<&Tensor<f32>> = acc_buf.iter().collect();
                                let stepped = match compiled.optimizer.step_dispatch(
                                    &param_refs,
                                    &acc_refs,
                                    eff_groups,
                                ) {
                                    Ok(v) => v,
                                    Err(e) => break 'epochs_block Err(e),
                                };
                                acc = None;
                                micro = 0;
                                Some(stepped)
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(updated) = updated {
                        if let Err(e) = self.apply_parameters(updated) {
                            break 'epochs_block Err(e);
                        }
                        // EMA（イシュー #2560）: 実際に step した時だけ shadow を更新する。
                        if let Err(e) = self.ema_update_after_step(callbacks) {
                            break 'epochs_block Err(e);
                        }
                    }
                }

                // 勾配累積（イシュー #2180）: epoch 末の端数ウィンドウ
                // flush。`micro > 0` は「`accumulate_steps` に満たない
                // まま epoch が終わった」ことを表す（例: `N = 3` でバッチ
                // 数 7 の場合、最後の 1 バッチ分）。validation・callbacks・
                // `ModelCheckpoint`／`EarlyStopping` が epoch 末に必ず
                // 更新済みのパラメータを見られるよう、ここで強制的に
                // step する（fit 呼び出しをまたいで持ち越さない契約。
                // 実装計画 §3.3「step の境界」参照）。
                if micro > 0 {
                    let param_refs = self.trainable_parameters();
                    let acc_buf = match acc.as_ref() {
                        Some(buf) => buf,
                        None => {
                            break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                                "Sequential::{method}: 勾配累積バッファが初期化されていない\
                                 （内部不変条件違反）"
                            )));
                        }
                    };
                    if check_accumulated
                        && let Err(e) = ensure_finite_grads(
                            acc_buf.iter(),
                            method,
                            "epoch 末の端数 flush",
                            weighted,
                        )
                    {
                        break 'epochs_block Err(e);
                    }
                    let acc_refs: Vec<&Tensor<f32>> = acc_buf.iter().collect();
                    let stepped =
                        match compiled
                            .optimizer
                            .step_dispatch(&param_refs, &acc_refs, eff_groups)
                        {
                            Ok(v) => v,
                            Err(e) => break 'epochs_block Err(e),
                        };
                    if let Err(e) = self.apply_parameters(stepped) {
                        break 'epochs_block Err(e);
                    }
                    if let Err(e) = self.ema_update_after_step(callbacks) {
                        break 'epochs_block Err(e);
                    }
                }

                if count == 0 {
                    // `drop_last = true` で全バッチが落ちた場合（0 除算を
                    // 黙って NaN にしない。fail-closed）。
                    break 'epochs_block Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: この epoch で処理されたサンプルが 0 件\
                         （drop_last により全バッチが切り捨てられた可能性がある）"
                    )));
                }
                history.loss.push((weighted_sum / count as f64) as f32);

                // SWA（イシュー #3058）: 生の重みで epoch 末の平均を更新する。validation と
                // callbacks は生の重みで走り、EMA の差し替えより前に行う。
                if let Err(e) = self.swa_update_after_epoch(callbacks) {
                    break 'epochs_block Err(e);
                }

                // EMA（イシュー #2560）: epoch 末の validation と callbacks は shadow へ
                // 差し替えた重みの下で実行し、成功・`Err`・打ち切りのどの経路でも
                // 生の重みへ復帰してから抜ける。内側の `break 'eval Err(..)` は
                // 必ず下の復帰処理を通る（`'epochs_block` へ素通りさせない）。
                let ema_backup = match self.ema_swap_in(callbacks) {
                    Ok(b) => b,
                    Err(e) => break 'epochs_block Err(e),
                };
                let eval_outcome: Result<bool, AutodiffError> = 'eval: {
                    // (3) validation（[`Self::fit_with_callbacks`] doc「1 epoch
                    // の処理順序」節。metrics 計算はイシュー #2072・
                    // `run_evaluate_with_metrics` doc 参照）。
                    if let Some((x_val, y_val)) = validation {
                        self.set_training(false);
                        let v = self.run_evaluate_with_metrics::<T>(
                            x_val,
                            y_val,
                            config.batch_size,
                            compiled.loss,
                            metrics,
                            method,
                        );
                        self.set_training(true);
                        match v {
                            Ok((loss_v, metrics_v)) => {
                                history.val_loss.push(loss_v);
                                if let Some(m) = metrics_v {
                                    history.val_metrics.push(m);
                                }
                            }
                            Err(e) => break 'eval Err(e),
                        }
                    }

                    // 進捗 1 行（イシュー #4408）。validation の後・epoch 末 callbacks の前。
                    // 所要時間は行の組み立て前に確定し、書き込みと callbacks を含めない。
                    // 値が揃わない（内部契約違反）ときは行を出さず先へ進む。
                    if let Some(t0) = epoch_start {
                        let elapsed = t0.elapsed();
                        if let Ok(values) =
                            super::logger_io::collect_values(&verbose_cols, &history, epoch_local)
                        {
                            let line = format_epoch_line(
                                epoch_local,
                                config.epochs,
                                elapsed,
                                &verbose_cols,
                                &values,
                            );
                            emit_epoch_line(progress, &line);
                        }
                    }

                    // (4) epoch 末 callbacks（スライス順。いずれかが学習打ち切り
                    // を要求しても、当該 epoch の他 callback はすべて処理して
                    // から打ち切る）。
                    let mut stop = false;
                    for cb in callbacks.iter_mut() {
                        match cb {
                            Callback::ModelCheckpoint(mc) => {
                                if let Some(value) = mc.monitor_value_at(&history, epoch_local)
                                    && let Err(e) = mc.observe(value, self)
                                {
                                    // `to_file` 指定時のファイル保存失敗
                                    // （イシュー #2073）。`observe` は永続化
                                    // に成功した場合のみ in-memory 側
                                    // （`best`／`best_epoch`／`state`）を
                                    // 前進させる契約のため、この epoch の
                                    // 更新はコミットされず改善前の値のまま
                                    // 据え置かれた状態で `'epochs_block` を
                                    // 抜ける（次回以降の
                                    // `fit_with_callbacks` 呼び出しで再試行
                                    // できる）。後続の `EarlyStopping::
                                    // restore_best_weights` 復元・train／
                                    // eval モード復元・`compiled` 書き戻しは
                                    // 通常どおり実行される（`callbacks.rs`
                                    // モジュール冒頭 doc「`ModelCheckpoint`
                                    // のファイル保存」節参照）。
                                    break 'eval Err(AutodiffError::InvalidArgument(format!(
                                        "Sequential::{method}: ModelCheckpoint::to_file の保存に失敗した: {e}"
                                    )));
                                }
                            }
                            Callback::LrSchedule(ls) => {
                                let value = ls.monitor_value_at(&history, epoch_local);
                                if let Err(e) = ls.advance(value) {
                                    break 'eval Err(e);
                                }
                            }
                            Callback::CsvLogger(l) => {
                                if let Err(e) = l.write_epoch(method, &history, epoch_local) {
                                    break 'eval Err(e);
                                }
                            }
                            Callback::JsonLogger(l) => {
                                if let Err(e) = l.write_epoch(method, &history, epoch_local) {
                                    break 'eval Err(e);
                                }
                            }
                            // EMA は epoch 末の動作を持たない（更新・差し替えは本ブロックの外側）。
                            Callback::Ema(_) => {}
                            // SWA の更新は epoch 末 callbacks ループの外（上の `swa_update_after_epoch`）。
                            Callback::Swa(_) => {}
                            Callback::Lambda(l) => {
                                if let Err(e) = l.invoke(epoch_local, &history) {
                                    break 'eval Err(e);
                                }
                            }
                            Callback::EarlyStopping(es) => {
                                if let Some(value) = es.monitor_value_at(&history, epoch_local)
                                    && es.observe(value, epoch_local, || self.state_dict())
                                {
                                    stop = true;
                                }
                            }
                        }
                    }
                    Ok(stop)
                };
                if let Some(backup) = ema_backup
                    && let Err(e) = self.load_state_dict(backup)
                {
                    // 復帰失敗は評価側のエラーより優先して顕在化する（fail-closed）。
                    break 'epochs_block Err(e);
                }
                match eval_outcome {
                    Ok(true) => {
                        // 全 callback 処理後に確定させる（#4353。callback へ渡す
                        // `&History` には見せない・`Err` 時は History ごと返らない）。
                        history.stopped_epoch = Some(epoch_local);
                        break 'epochs;
                    }
                    Ok(false) => {}
                    Err(e) => break 'epochs_block Err(e),
                }
            }
            Ok(())
        };

        // fit 終了時: `restore_best_weights`（[`Self::fit_with_callbacks`]
        // doc「`restore_best_weights`」節）。学習打ち切り・完走・
        // エラーによる早期終了（`epoch_result` が `Err`）いずれの
        // 経路でもここへ到達する（イシュー #1763 PR #1883 レビュー
        // 指摘の是正）。エラー経路でも `EarlyStopping` が既に保持して
        // いたベストスナップショットをベストエフォートで適用してから
        // 元のエラーを返す——復元自体が失敗した場合（`load_state_dict`
        // が架構不一致等で `Err` を返す。通常は同一モデル自身の
        // スナップショットのため発生しない）のみ、その復元エラーで
        // `epoch_result` を上書きする（呼び出し元へ「復元にも失敗した」
        // ことを fail-closed に伝える）。
        let mut restore_err: Option<AutodiffError> = None;
        for cb in callbacks.iter_mut() {
            if let Callback::EarlyStopping(es) = cb
                && let Some(state) = es.take_restore_state()
                && let Err(e) = self.load_state_dict(state)
            {
                restore_err = Some(e);
            }
        }

        epoch_result?;
        if let Some(e) = restore_err {
            return Err(e);
        }

        // SWA（イシュー #3058）: `Ok` 終了時のみ平均化重みを適用する（`restore_best_weights` の
        // 書き戻しの後なので、退避される生の重みは復元後のもの）。
        self.swa_finish_fit(callbacks)?;

        Ok(history)
    }

    /// `Callback::Swa` があれば epoch 末の平均を更新する（イシュー #3058。`run_fit` から呼ぶ）。
    fn swa_update_after_epoch(&self, callbacks: &mut [Callback]) -> Result<(), AutodiffError> {
        for cb in callbacks.iter_mut() {
            if let Callback::Swa(s) = cb {
                s.update_after_epoch(self)?;
            }
        }
        Ok(())
    }

    /// `Callback::Swa` があれば fit 正常終了時に平均化重みを適用する（イシュー #3058）。
    fn swa_finish_fit(&mut self, callbacks: &mut [Callback]) -> Result<(), AutodiffError> {
        for cb in callbacks.iter_mut() {
            if let Callback::Swa(s) = cb {
                s.finish_fit(self)?;
            }
        }
        Ok(())
    }
    /// `Callback::Ema` があれば、直前に適用した重みで shadow を更新する
    /// （イシュー #2560。`run_fit` の step 直後 2 か所から呼ぶ。EMA が無ければ何もしない）。
    fn ema_update_after_step(&self, callbacks: &mut [Callback]) -> Result<(), AutodiffError> {
        for cb in callbacks.iter_mut() {
            if let Callback::Ema(e) = cb {
                e.update(self)?;
            }
        }
        Ok(())
    }

    /// `Callback::Ema` があれば、モデルの重みを shadow へ差し替えて差し替え前の
    /// `state_dict` を返す（無ければ `None`）。復帰は呼び出し側が全経路で行う。
    fn ema_swap_in(
        &mut self,
        callbacks: &[Callback],
    ) -> Result<Option<std::collections::HashMap<String, Tensor<f32>>>, AutodiffError> {
        for cb in callbacks {
            if let Callback::Ema(e) = cb {
                let shadow = e.shadow_for_eval()?;
                let backup = self.state_dict();
                self.load_state_dict(shadow)?;
                return Ok(Some(backup));
            }
        }
        Ok(None)
    }

    /// `x`／`y` に対する平均損失を評価する（Keras
    /// `model.evaluate(x, y, batch_size=)` 相当。学習は行わない）。
    ///
    /// `batch_size == x.shape()[0]`（全件 1 バッチ）のとき、
    /// [`Sequential::forward`] → `T::loss_for` の直接計算と bit 完全
    /// 一致する。`batch_size` を分割した場合はサンプル数重み付き平均
    /// （[`Self::fit`] の `History::loss` と同じ集計方式）。
    ///
    /// # train／eval モード
    ///
    /// [`Self::fit`] と同様、呼び出し前のモードを記憶し評価中は eval
    /// モード（[`Self::eval`]）へ切り替える（Dropout 入りモデルでも
    /// 決定的な評価を得るため）。成功・失敗いずれの場合も元のモードへ
    /// 復元する。
    ///
    /// # エラー
    /// [`Self::fit`] と同じ検査（未 compile・サンプル数不一致・
    /// `batch_size == 0`・`loss` と `T` の不整合）に従う。
    pub fn evaluate<T: FitTarget>(
        &mut self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        batch_size: usize,
    ) -> Result<f32, AutodiffError> {
        let loss = self
            .compiled
            .as_ref()
            .ok_or_else(|| not_compiled("evaluate"))?
            .loss;

        let prev_training = self.training();
        self.set_training(false);
        let result = self
            .run_evaluate_with_metrics::<T>(x, y, batch_size, loss, &[], "evaluate")
            .map(|(loss_v, _metrics_v)| loss_v);
        self.set_training(prev_training);
        result
    }

    /// `method` には呼び出し元の公開メソッド名（`"evaluate"`、または
    /// [`Self::fit_with_callbacks_named`] の validation フェーズ経由
    /// なら `"fit"`／`"fit_with_callbacks"`／`"fit_with_metrics"`）を
    /// 渡し、エラーメッセージが実際に呼ばれた公開メソッド名を名乗る
    /// ようにする（イシュー #1763 PR #1883 レビュー指摘の是正）。
    ///
    /// `metrics`（イシュー #2072）が空の場合、loss の演算列
    /// （`forward → T::loss_for → to_tensor().get(&[])`）は本引数追加
    /// 前と完全に同一（bit 一致契約）。非空の場合のみ、同じ `pred`
    /// （forward 出力。`cross_entropy_loss` は融合対象外のため既に
    /// 実体化済み）に対して `pred.argmax(Some(1))`（非微分・[`crate::
    /// Var::argmax`] 契約）を追加で計算し
    /// [`super::metrics::ConfusionAccumulator`] へ蓄積する。
    fn run_evaluate_with_metrics<T: FitTarget>(
        &self,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        batch_size: usize,
        loss: Loss,
        metrics: &[Metrics],
        method: &str,
    ) -> Result<(f32, Option<MetricsResult>), AutodiffError> {
        self.reject_seq_first_layer_for_fit(&format!("Sequential::{method}"))?;
        let to_invalid_arg = |e: fandhe_ai_tensor_core::data::DataError| {
            AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
        };
        let x_dataset = TensorDataset::new(x.clone()).map_err(to_invalid_arg)?;
        let y_dataset = TensorDataset::new(y.clone()).map_err(to_invalid_arg)?;
        let loader = DataLoader::new((x_dataset, y_dataset), DataLoaderConfig::new(batch_size))
            .map_err(to_invalid_arg)?;

        let mut weighted_sum = 0.0f64;
        let mut count = 0usize;
        let mut accumulator: Option<ConfusionAccumulator> = None;

        for batch in &loader {
            let (x_batch, y_batch) = batch.map_err(|e| {
                AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
            })?;
            let n_batch = x_batch.shape().first().copied().unwrap_or(0);

            let tape = crate::tape();
            let x_var = tape.var(&x_batch);
            let pred = self.forward(&tape, &x_var)?;
            let loss_var = T::loss_for(loss, &tape, &pred, &y_batch)?;
            let loss_scalar = loss_var.to_tensor().get(&[]).ok_or_else(|| {
                AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: loss の shape が [] ではない\
                     （loss 演算の契約違反）"
                ))
            })?;
            weighted_sum += loss_scalar as f64 * n_batch as f64;
            count += n_batch;

            if !metrics.is_empty() {
                let target_batch = T::as_class_targets(&y_batch).ok_or_else(|| {
                    AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: metrics はクラス添字 target（Loss::CrossEntropy／\
                         Loss::Nll・Tensor<i32>）でのみ計算できる"
                    ))
                })?;
                // `Var::shape` は `pub(crate)`（autodiff クレート内限定）
                // のため facade からは到達できず、`to_tensor()`
                // （公開 API）で実体化した `Tensor<f32>` 経由で shape を
                // 読む（`loss_var` 計算で `pred` は既に実体化済みのため
                // 追加の演算コストはメモリコピー相当のみ）。
                let pred_tensor = pred.to_tensor();
                let pred_shape = pred_tensor.shape();
                if pred_shape.len() != 2 {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: metrics には pred（logits）が rank 2 [N, C] \
                         である必要がある (実際は {pred_shape:?})"
                    )));
                }
                let num_classes = pred_shape[1];
                let pred_classes = pred.argmax(Some(1))?;
                // テスト専用の観測（#4378）: 検証バッチの実際の logits と予測クラスを記録する。
                #[cfg(test)]
                fit_on_loop::record_val_batch(
                    pred_tensor.contiguous(),
                    pred_classes.contiguous().as_slice().map(<[i32]>::to_vec),
                );
                match accumulator.as_mut() {
                    Some(acc) => acc.observe(&pred_classes, target_batch)?,
                    None => {
                        let mut acc = ConfusionAccumulator::new(num_classes)?;
                        acc.observe(&pred_classes, target_batch)?;
                        accumulator = Some(acc);
                    }
                }
            } else {
                #[cfg(test)]
                fit_on_loop::record_val_batch(pred.to_tensor().contiguous(), None);
            }
        }

        if count == 0 {
            return Err(AutodiffError::InvalidArgument(format!(
                "Sequential::{method}: 処理されたサンプルが 0 件"
            )));
        }
        let avg_loss = (weighted_sum / count as f64) as f32;
        let metrics_result = match accumulator {
            Some(acc) => Some(acc.finish(metrics)?),
            None => None,
        };
        Ok((avg_loss, metrics_result))
    }
}

/// `Sequential::run_fit` の `OptimizerState::Lbfgs` 分岐（`lbfgs_batch_step`）
/// の失敗時復元契約を固定する単体テスト（codex-review 指摘・PR #2319:
/// closure を 1 回以上評価した後に失敗する経路の復元・`compiled` 状態
/// 維持・再度 fit/evaluate 可能であることが未検証だった）。
///
/// `lbfgs_batch_step` は crate 内部専用の非公開関数（`pub` にできない
/// 契約はない——単に facade 公開面に含めない設計。`compat::training::
/// Optimizer::Lbfgs` doc 参照）のため、外部統合テストクレート
/// （`crates/facade/tests/*`）からは到達できず、本ファイル内の
/// `#[cfg(test)]` から `Sequential::fit`（公開 API）経由で間接的に
/// 検証する。
#[cfg(test)]
mod lbfgs_fit_failure_tests {
    use super::*;

    const D_IN: usize = 3;
    const D_HIDDEN: usize = 4;
    const D_OUT: usize = 2;
    const N: usize = 4;
    const SEED_L1: u64 = 0x1BF6_1111;
    const SEED_L2: u64 = 0x1BF6_2222;

    fn build_model() -> Sequential {
        Sequential::new()
            .add_linear(D_IN, D_HIDDEN, SEED_L1)
            .unwrap_or_else(|e| panic!("test fixture: 層 1 の構築に失敗: {e}"))
            .add_relu()
            .add_linear(D_HIDDEN, D_OUT, SEED_L2)
            .unwrap_or_else(|e| panic!("test fixture: 層 2 の構築に失敗: {e}"))
    }

    /// `tests/compat_sequential_accumulate.rs` の `deterministic_fill` と同型の局所実装
    /// （splitmix64。値域 `(-0.5, 0.5)`）。
    fn deterministic_fill(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
            })
            .collect()
    }

    fn gen_regression_data(seed: u64) -> (Tensor<f32>, Tensor<f32>) {
        let x = deterministic_fill(seed, N * D_IN);
        let y = deterministic_fill(seed ^ 0x5555_5555_5555_5555, N * D_OUT);
        (
            Tensor::new(x, &[N, D_IN])
                .unwrap_or_else(|e| panic!("test fixture: x の shape 構築に失敗: {e}")),
            Tensor::new(y, &[N, D_OUT])
                .unwrap_or_else(|e| panic!("test fixture: y の shape 構築に失敗: {e}")),
        )
    }

    fn params_bit_exact(a: &[&Tensor<f32>], b: &[&Tensor<f32>]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        a.iter().zip(b.iter()).all(|(x, y)| {
            let xd = x.contiguous();
            let yd = y.contiguous();
            let xs = xd.as_slice().expect("test fixture: contiguous 化済み");
            let ys = yd.as_slice().expect("test fixture: contiguous 化済み");
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        })
    }

    /// `docs/autodiff-lbfgs-decision.md` §8「`run_fit` のバッチ処理」節が
    /// 予定する復元契約: L-BFGS の 1 outer step 内で closure を 2 回以上
    /// 評価した後（＝ 1 回目の評価は成功し、内部反復の固定ステップ更新後
    /// の 2 回目以降の評価で失敗する）に `Lbfgs::try_step_closure` が
    /// `Err` を返した場合、`lbfgs_batch_step` は
    /// （1）`fit` 呼び出しが `Err` を返す・
    /// （2）`Sequential::trainable_parameters()` が `fit` 呼び出し前
    ///    （この step 開始前と同じ。1 epoch・フルバッチのため両者は
    ///    一致する）と bit 完全一致で復元される・
    /// （3）`Sequential::is_compiled()` が維持される・
    /// （4）同じモデルで再度 `fit`／`evaluate` が呼び出し可能である
    /// ことを満たす。
    ///
    /// **決定的な失敗誘発の仕組み**: `LbfgsConfig::line_search`
    /// （既定 `LbfgsLineSearch::None`。固定ステップ）でも、固定ステップの
    /// 反復は「`x += t·d` 更新直後の反復末尾で closure を再評価し次反復の
    /// `loss`／`flat_grad` を得る」契約（`lbfgs.rs` モジュール doc）を
    /// 持つため `max_iter >= 2` で closure が複数回呼ばれる。極端に大きい
    /// `lr`（`1e30`）を与えると、1 回目の評価（元のパラメータ・有限）で
    /// 得た勾配方向へ 1 回目のステップを踏んだ時点でパラメータが桁違いに
    /// 巨大化する（それ自体はまだ有限）。この巨大パラメータで forward
    /// した 2 回目の closure 評価は、MSE loss の二乗項が `f32::MAX`
    /// （約 3.4e38）を超えて `inf` になる（`(1e30)^2 = 1e60`）ため
    /// 非有限となり、`Lbfgs` 内部の closure 戻り値検証（`lbfgs.rs`
    /// モジュール doc「closure 戻り値の検証」節）が `InvalidArgument` を
    /// 返す。パラメータ自体（`x += t·d` 直後の値）は有限のままのため、
    /// `Lbfgs::try_step_closure` はこの巨大パラメータで closure を実際に
    /// 呼び出す（`lbfgs_batch_step` の closure が
    /// `model.apply_parameters(trial)` を実行してから forward する）ため、
    /// 「trial 書き込み後の失敗」という復元経路を確実に踏む。
    #[test]
    fn lbfgs_fit_restores_params_and_keeps_compiled_after_multi_eval_failure() {
        let (x, y) = gen_regression_data(0x1BF6_D474);
        let mut model = build_model();
        model
            .compile(
                Optimizer::Lbfgs(LbfgsConfig {
                    lr: 1e30,
                    max_iter: 2,
                    ..LbfgsConfig::default()
                }),
                Loss::Mse,
            )
            .unwrap_or_else(|e| panic!("test fixture: compile に失敗: {e}"));

        let snapshot_before: Vec<Tensor<f32>> =
            model.trainable_parameters().into_iter().cloned().collect();
        let eval_before = model
            .evaluate(&x, &y, N)
            .unwrap_or_else(|e| panic!("test fixture: 事前 evaluate に失敗: {e}"));

        let result = model.fit(&x, &y, FitConfig::new(1, N));
        let err = result.expect_err(
            "極端に大きい lr による非有限 loss は Lbfgs::try_step_closure を \
             Err にするはず（テスト前提が崩れている場合はここで失敗する）",
        );
        assert!(
            matches!(err, AutodiffError::InvalidArgument(_)),
            "非有限 loss の検出は InvalidArgument のはず: {err:?}"
        );
        // テスト前提の固定: 失敗が 1 回目の closure 評価（元パラメータ・
        // 有限）ではなく、固定ステップ更新後の 2 回目以降の評価
        // （非有限 loss）で起きていることをエラーメッセージで確認する
        // （`Lbfgs::try_step_closure` の非有限検出メッセージは
        // `lbfgs.rs` 側で "closure returned non-finite loss" を含む）。
        let msg = err.to_string();
        assert!(
            msg.contains("non-finite loss"),
            "想定した失敗経路（2 回目以降の closure 評価での非有限 loss \
             検出）ではない可能性がある: {msg}"
        );

        // (2) パラメータは fit 呼び出し前と bit 完全一致で復元される
        // （trial 書き込み〈`model.apply_parameters(trial)`〉が発生した
        // 後の失敗でも、`lbfgs_batch_step` の Err 経路が
        // `model.apply_parameters(snapshot)` で元へ戻すため）。
        let snapshot_after = model.trainable_parameters();
        assert_eq!(snapshot_before.len(), snapshot_after.len());
        let before_refs: Vec<&Tensor<f32>> = snapshot_before.iter().collect();
        assert!(
            params_bit_exact(&before_refs, &snapshot_after),
            "L-BFGS closure 失敗後にパラメータが fit 呼び出し前の snapshot \
             から変化している"
        );

        // (3) compiled 状態が維持される。
        assert!(
            model.is_compiled(),
            "L-BFGS closure 失敗後も is_compiled() が true のまま維持される \
             はず"
        );

        // (4) 同じモデルで再度 evaluate が呼べ、パラメータ復元により
        // fit 呼び出し前と同じ損失が得られる（bit 完全一致は要求しない
        // ——evaluate 自体は決定的だが余分な許容誤差を持ち込まないため
        // 数値比較で十分）。
        let eval_after = model
            .evaluate(&x, &y, N)
            .unwrap_or_else(|e| panic!("L-BFGS closure 失敗後の evaluate に失敗: {e}"));
        assert_eq!(
            eval_before, eval_after,
            "パラメータが復元されているなら fit 前後で evaluate の損失は \
             完全一致するはず"
        );

        // (4) 続けて正常な学習率で fit を再実行できる（compiled 状態が
        // 壊れていないことの追加確認。`Lbfgs` 内部状態〈n_iter 等〉は
        // 失敗時不変契約により初回呼び出し前のまま残っているため、
        // 新しい outer step として正常に走る）。
        model
            .compile(Optimizer::Lbfgs(LbfgsConfig::default()), Loss::Mse)
            .unwrap_or_else(|e| panic!("test fixture: 再 compile に失敗: {e}"));
        let history = model
            .fit(&x, &y, FitConfig::new(1, N))
            .unwrap_or_else(|e| panic!("再 compile 後の fit に失敗: {e}"));
        assert_eq!(history.loss.len(), 1);
        assert!(history.loss[0].is_finite());
    }
}

/// イシュー #2530・PR #2724 レビュー指摘: `batch_first=false` の MultiheadAttention を含む
/// モデルは、DataLoader の第 0 軸分割と不整合になるため `fit`／`evaluate` が型付きで拒否する。
#[cfg(test)]
mod seq_first_mha_fit_rejection_tests {
    use super::super::MultiheadAttentionConfig;
    use super::*;

    fn data() -> (Tensor<f32>, Tensor<f32>) {
        (
            Tensor::new(vec![0.1; 4 * 2 * 8], &[4, 2, 8]).unwrap(),
            Tensor::new(vec![0.2; 4 * 2 * 8], &[4, 2, 8]).unwrap(),
        )
    }

    fn compiled(batch_first: bool) -> Sequential {
        let cfg = MultiheadAttentionConfig::new(8, 2).with_batch_first(batch_first);
        let mut m = Sequential::new()
            .add_multihead_attention_with_config(cfg, 1)
            .unwrap();
        m.compile(Optimizer::Sgd(SgdConfig::new(0.01)), Loss::Mse)
            .unwrap();
        m
    }

    #[test]
    fn fit_and_evaluate_reject_batch_first_false() {
        let (x, y) = data();
        let mut m = compiled(false);
        let err = m.fit(&x, &y, FitConfig::new(1, 2)).unwrap_err();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)));
        assert!(m.is_compiled(), "拒否後も compiled を保持する");
        let err = m.evaluate(&x, &y, 2).unwrap_err();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)));
    }

    #[test]
    fn batch_first_true_still_accepted() {
        let (x, y) = data();
        let mut m = compiled(true);
        m.fit(&x, &y, FitConfig::new(1, 2)).unwrap();
        m.evaluate(&x, &y, 2).unwrap();
    }
}
