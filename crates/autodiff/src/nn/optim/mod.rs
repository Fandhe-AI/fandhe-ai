//! optimizer 周辺の最小構成部品（親イシュー #192・REQ-9・M3）。
//!
//! `Tape::backward` が返す `Gradients` を消費し、パラメータの `Tensor<f32>` を更新後の値へ
//! 差し替える。`step()` は `(param, grad)` の参照列を受け取り更新後 `Tensor<f32>` の列を
//! 返す（`Linear::from_parameters` で層を再構築する不変更新パターン。`adamw.rs` の doc 参照）。
//! SGD は `crate::optim` にあり AdamW（本モジュール）と置き場所が異なる。共通 `Optimizer`
//! trait は定義せず、親 #192 の統合時に判断する。[`clip::clip_grad_norm`]／
//! [`lr_scheduler::LrScheduler`] は `Gradients`／`Var` に依存しない純関数・純データ構造で、
//! `crate::optim::Sgd`・[`AdamW`] 等の optimizer からそのまま呼べる。
//!
//! **適用順序契約**: 1 学習ステップは必ず
//! `scale_loss（AMP 使用時）→ backward → unscale＋非有限検出（AMP 使用時）
//! → 非有限なら clip・optimizer step の両方をスキップ
//! → 非有限でなければ clip → optimizer step → GradScaler::update（AMP 使用時）` の順。
//! 非有限検出（[`amp::UnscaleResult::should_skip_step`]）が clip より先である理由:
//! [`clip::clip_grad_norm`]／[`clip::global_grad_norm`]／[`clip::clip_grad_value`] は
//! 非有限勾配に `Err` を返す（fail-closed）ため、先に clip を呼ぶと AMP の通常運用である
//! overflow だけで学習ループが失敗する（その step をスキップし `GradScaler` を backoff
//! させるのが正しい）。clip は unscale 後の生勾配にだけ適用する（scale が残ると
//! `max_norm` の意味が変わる）。正順・逆順の不一致は [`clip`] のテスト
//! （`nn_optim_clip.rs`）が回帰化する。AMP を使わないループは `scale_loss`／`unscale`／
//! `GradScaler` を呼ばず `backward → clip → optimizer step` のまま動く。
//!
//! **学習率更新 API**: [`AdamW::set_lr`]／[`adam::Adam::set_lr`]（`crate::optim::Sgd::set_lr`
//! も同型）が `LrScheduler::lr_at` の学習率を optimizer へ書き戻す。`set_lr` は
//! `step_count`／moment 推定値／momentum バッファ等の内部状態をリセットしない
//! （PyTorch の `param_group["lr"] = new_lr` と同じ）。epoch ごとの結線は
//! `facade::compat`（`Sequential::fit_with_callbacks`／`LrSchedule`）の責務。

mod adadelta;
mod adafactor;
mod adagrad;
mod adam;
mod adamax;
mod adamw;
mod asgd;
mod lamb;
mod lbfgs;
mod lion;
mod nadam;
pub(crate) mod param_group;
mod radam;
mod rmsprop;
mod rprop;
pub(crate) mod state_dict;

pub mod amp;
pub mod clip;
pub mod lr_scheduler;
pub mod reduce_lr_on_plateau;

pub use adadelta::{Adadelta, AdadeltaConfig};
pub use adafactor::{Adafactor, AdafactorConfig};
pub use adagrad::{Adagrad, AdagradConfig};
pub use adam::{Adam, AdamConfig};
pub use adamax::{Adamax, AdamaxConfig};
pub use adamw::{AdamW, AdamWConfig};
pub(crate) use adamw::{bias_terms, slot_scalars};
pub use asgd::{Asgd, AsgdConfig};
// イシュー #2173（親 #2131）: param groups（層別学習率・weight decay）。
// `ParamGroup`／`ParamGroupStep` は #2553 で facade（`fandhe_ai::optim`）へ
// 公開済み（`param_group` モジュール冒頭 doc・
// `docs/autodiff-param-groups-decision.md` §9・§12 参照）。`SlotHparams` は
// 各 optimizer ファイルの `step_with_slot_hparams` 実装が使う内部専用
// ヘルパーのため `pub(crate)` に留める（facade はもとより、クレート外
// からも到達不能）。`resolve_slot_hparams` は `param_group.rs` 内の
// `ParamGroupStep` 実装からしか呼ばれないため mod.rs では再エクスポート
// しない。
pub use amp::{
    GradScaler, GradScalerConfig, UnscaleResult, has_non_finite, scale_grads, scale_loss,
    unscale_grads,
};
pub use clip::{ClipGradResult, clip_grad_norm, clip_grad_value, global_grad_norm};
pub use lamb::{Lamb, LambConfig};
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsLineSearch};
pub use lion::{Lion, LionConfig};
pub use lr_scheduler::{
    ChainedScheduler, ConstantLr, CosineAnnealingLr, CosineAnnealingWarmRestarts, CyclicLr,
    ExponentialLr, LambdaLr, LinearWarmupLr, LrScheduler, MultiStepLr, OneCycleAnneal, OneCycleLr,
    OneCycleLrConfig, PolynomialLr, SequentialLr, StepLr, SwaAnneal, SwaLr,
};
pub use nadam::{NAdam, NAdamConfig};
pub(crate) use param_group::SlotHparams;
pub use param_group::{ParamGroup, ParamGroupStep};
pub use radam::{RAdam, RAdamConfig};
pub use reduce_lr_on_plateau::{
    PlateauMode, ReduceLrOnPlateau, ReduceLrOnPlateauConfig, ThresholdMode,
};
pub use rmsprop::{RmsProp, RmsPropConfig};
pub use rprop::{Rprop, RpropConfig};
pub use state_dict::OptimizerStateDict;

// イシュー #1721: 損失スケーリング（`amp::scale_loss`/`amp::GradScaler::
// scale_loss`）・unscale＋非有限検出（`amp::unscale_grads`/
// `amp::GradScaler::unscale`）・スケール更新契約（`amp::GradScaler::
// update`）のコア関数を追加した。新規 `Op`／`BackendOps` メソッド／VJP
// は追加していない（`amp` モジュール冒頭 doc 参照。`scale_loss` は
// 既存 `Var::mul` の合成のみ）。facade（`fandhe_ai::optim`）への公開・
// `crates/facade/tests/api_surface.rs` の期待集合更新・
// `docs/compat-api-scope.md` §1.3 AMP 行の更新はイシュー #1722 で
// 完了済み（純再エクスポート。`crates/facade/src/optim.rs` 参照）。
// 真の混合精度（f16 forward／f32 master weight）は対象外
// （`docs/backend-dtype-dispatch-design.md` §8）。

// RMSprop（[`RmsProp`]）・Adagrad（[`Adagrad`]）: `AdamW`・`crate::optim::Sgd` と同じく
// `Tape`／`Var`／`BackendOps` に依存しない値型・純関数の optimizer（カーネルなし。
// 詳細は `rmsprop.rs`／`adagrad.rs` の冒頭 doc）。facade（`fandhe_ai::optim`）へは
// `crates/facade/src/optim.rs` の素の再エクスポートで公開
// （純再エクスポート契約は `docs/facade-optimizer-promotion-decision.md` §4 案 A）。
// `crate::optim::device_store::DeviceParamStore::step_rmsprop`／`step_adagrad` は
// `BackendOps::rmsprop_step_device`／`adagrad_step_device` へ結線済み
// （CPU 実装のみ・CUDA／Metal は `Unsupported` のまま）。
//
// Adam（coupled L2 weight decay。PyTorch `torch.optim.Adam(weight_decay>0)` 相当。
// `adam` モジュール doc 参照）: `AdamW`（decoupled）とハイパーパラメータの構造・
// `step()` シグネチャは同一で、decay を勾配へ加算するか（coupled・`Adam`）
// パラメータへ直接乗算するか（decoupled・`AdamW`）が異なる。`weight_decay == 0` では
// 両者は bit 完全一致する（`crates/autodiff/tests/nn_optim_adam.rs::
// adam_wd_zero_bit_matches_adamw_wd_zero`）。facade へは `Adam`／`AdamConfig` を
// 純再エクスポートで公開（`crates/facade/src/optim.rs`）。`DeviceParamStore` へは
// `crate::optim::device_store::DeviceParamStore::step_adam`／`step_adamw` で結線済み
// （`adam` モジュール doc「`DeviceParamStore` 結線済み」節・
// `facade::Tape::step_device_param_store_adam`／`_adamw`）。

// イシュー #1744（親 #1610）: LAMB（layer-wise adaptive trust ratio。
// You et al., 2019）を追加した（`lamb` モジュール doc 参照）。`AdamW`・
// `Adam` と同じく `(param, grad)` の参照列を受け取り更新後
// `Tensor<f32>` の列を返す値型・純関数。weight decay は paper 定義
// どおり更新方向 `u` へ coupled で織り込む（`AdamW` の decoupled 乗算
// 減衰とは構造が異なる）。新規 `Op`／`BackendOps`／`Var` メソッド／
// VJP は追加していない。facade（`fandhe_ai::optim`）への公開・
// `crates/facade/tests/api_surface.rs` の期待集合更新・
// `docs/compat-api-scope.md` §1.3 optimizer 行の更新も本イシューで完了
// 済み（`Lamb`／`LambConfig` の純再エクスポート。`crates/facade/src/
// optim.rs` 参照）。`DeviceParamStore` への結線はイシュー #2175 で
// 完了済み（`lamb` モジュール doc「`DeviceParamStore` 結線済み」節。
// layer-wise trust ratio は `segment_numels` で表現する）。#1610 配下の
// optimizer sub-issue のうち LAMB（本イシュー）で Adam〈#1742〉に
// 続き完了する（RMSprop／Adagrad は #1743 が別途対応。常駐化は
// いずれも #2175）。

// イシュー #1745（親 #1611）: CosineAnnealingLr／ExponentialLr／
// LinearWarmupLr（式ベース・stateless 純関数の LR スケジューラ 3 種）を
// 追加した（`lr_scheduler` モジュール doc 参照）。新規 `Op`／
// `BackendOps` メソッド／`Var`／VJP は追加していない（テンソル演算では
// なくホスト側 `f32` 純関数のため）。facade（`fandhe_ai::optim`）への
// 公開・`crates/facade/tests/api_surface.rs` の期待集合更新・
// `docs/compat-api-scope.md` §1.2 scheduler 行の更新も本イシューで
// 完了済み（純再エクスポート。`crates/facade/src/optim.rs` 参照）。
// イシュー #1746（親 #1611）: 検証指標の停滞を検知して学習率を下げる
// 状態保持型スケジューラ（`ReduceLrOnPlateau`）を追加した。既存
// `ConstantLr`／`StepLr`（stateless 純関数）とは異なり、内部に
// patience／best／cooldown カウンタを持つ唯一の例外である
// （詳細は `reduce_lr_on_plateau` モジュール冒頭 doc）。`LrScheduler`
// は実装するが、状態を進める入口は `ReduceLrOnPlateau::step(metric)`
// のみで `lr_at` は現在値を返すだけ（`ConstantLr` と同型）。新規
// `Op`／`BackendOps`／`Var` メソッド／VJP は追加していない
// （`Tape`／`Var` に一切依存しない値型・純関数）。facade
// （`fandhe_ai::optim`）への公開は `crates/facade/src/optim.rs` の
// 素の再エクスポート。

// イシュー #1747（親 #1611）: OneCycleLr／OneCycleLrConfig／
// OneCycleAnneal（PyTorch `torch.optim.lr_scheduler.OneCycleLR` 相当）を
// 追加した（`lr_scheduler` モジュール doc・`OneCycleLr` doc 参照）。
// `new` 構築時にフェーズ境界を事前計算して保持することで `lr_at` 自体
// は参照のみの stateless 純関数として実装した（内部可変状態を持たない
// ため他のスケジューラと同じ `LrScheduler` trait を実装できる）。
// momentum cycling（`cycle_momentum` 等）は対象外。新規 `Op`／
// `BackendOps` メソッド／`Var`／VJP は追加していない。facade
// （`fandhe_ai::optim`）への公開・`crates/facade/tests/api_surface.rs`
// の期待集合更新・`docs/compat-api-scope.md` §1.2 scheduler 行の更新
// も本イシューで完了済み（純再エクスポート。`crates/facade/src/
// optim.rs` 参照）。これにより「scheduler（Cosine／Exponential／
// Plateau／OneCycle）」行のうち `ReduceLROnPlateau`／`OneCycleLR` も
// 実装済みとなり、状態保持型のスケジューラは 2 種とも出揃った。

// イシュー #2197（親 #2172「LBFGS」）: L-BFGS（closure・strong Wolfe
// line search。[`Lbfgs`]／[`LbfgsConfig`]／[`LbfgsLineSearch`]）を
// 追加した（`lbfgs` モジュール doc 参照）。既存 optimizer が前提とする
// 「`(param, grad)` 参照列 → 更新後 `Tensor<f32>` 列」の 1 step 1 勾配
// 評価パターンでは line search 中の複数回評価を表現できないため、
// `Lbfgs::try_step_closure`／`step_closure` は「パラメータ列 →
// `(損失, 勾配列)`」を返す closure を受け取り内部で複数回評価する形と
// した（`torch.optim.LBFGS.step(closure)` 相当）。新規 `Op`／
// `BackendOps` メソッド／`Var`／VJP は追加していない（ホスト側の値型・
// 純関数。カーネルなし）。facade（`fandhe_ai::optim`）への `LbfgsConfig`
// 再エクスポート・`compile()`/`fit()` 統合は実装済み
// （`crates/facade/src/optim.rs`・`crates/facade/src/compat/
// training.rs::OptimizerState::Lbfgs`）。`Lbfgs`（本体）・
// `LbfgsLineSearch`（line search 方式選択）の facade 再エクスポートも
// #2502（ルート #2499 本文「承認範囲」節の一括承認）で実装済み
// （`docs/autodiff-lbfgs-decision.md` §8・§9）。`DeviceParamStore` 非対応（デバイス常駐化は親 #2172 のスコープ外）。

// イシュー #2366: `Lbfgs` の状態保存・復元（専用 inherent API
// `Lbfgs::state_dict`／`load_state_dict`／`history_len`。`lbfgs` モジュール
// doc「状態の保存・復元」節・`docs/autodiff-lbfgs-decision.md` §10）。
// `OptimizerStateDict` は実装しない（`Lbfgs` 自体は #2502 で facade 公開済みのため
// inherent API は `fandhe_ai::optim::Lbfgs` から到達可能。trait は #2556 で公開済み）。

// イシュー #2367: `crate::optim::Sgd` が `OptimizerStateDict` を実装した
// （momentum の velocity を `state.<i>.momentum_buffer` として保存・復元。
// `step_count` は持たない。`state_dict` モジュール doc・
// `docs/autodiff-optimizer-state-dict-decision.md` §7）。`state_dict`
// モジュールは `crate::optim::sgd` から共通ヘルパーへ到達するため
// `pub(crate)` にした（trait の facade 再エクスポートは #2556 で実施）。

// param groups（層別学習率・weight decay。`param_group` モジュール冒頭 doc 参照）:
// `ParamGroup`／`ParamGroupStep` を `AdamW`／`Adam`／`RmsProp`／`Adagrad`／`Lamb`／
// `Adadelta`／`Adamax`／`NAdam`／`RAdam`（本モジュール）と `crate::optim::Sgd` の
// 計 10 optimizer が実装する。各 `step()` は `step_with_slot_hparams`（`pub(crate)`）
// への薄い委譲で、`groups = &[]` は既存 `step()` と bit 完全一致する
// （`crates/autodiff/tests/nn_optim_param_groups.rs` が固定）。
// `crate::optim::device_store::DeviceParamStore` の group 対応は対象外。
// facade（`fandhe_ai::optim`）へ公開済み（`docs/autodiff-param-groups-decision.md` §9・§12）。
//
// Adadelta（[`Adadelta`]・[`AdadeltaConfig`]。Zeiler, 2012）・Adamax（[`Adamax`]・
// [`AdamaxConfig`]。Kingma & Ba, 2015 §7.1）・NAdam（[`NAdam`]・[`NAdamConfig`]。
// Dozat, 2016）・RAdam（[`RAdam`]・[`RAdamConfig`]。Liu et al., 2019）:
// `Tape`／`Var`／`BackendOps` に依存しない値型・純関数の optimizer（カーネルなし。
// 詳細は各モジュール冒頭 doc）。演算順は PyTorch 2.14.0+cpu の
// `torch/optim/{adadelta,adamax,nadam,radam}.py::_single_tensor_*` に合わせる
// （各 fixture README 参照）。対応する `BackendOps` メソッドが無く
// **`DeviceParamStore` 非対応**（ホスト `Tensor<f32>` 経由の `step()` のみ）。
// facade（`fandhe_ai::optim`）へは素の再エクスポートで公開済み（`crates/facade/src/optim.rs`。
// 承認形は `docs/autodiff-optimizer-adadelta-adamax-nadam-radam-decision.md` §8）。

// イシュー #2174（親 #2131）: optimizer state_dict（[`state_dict::
// OptimizerStateDict`]。save/load・safetensors 経由）を追加した
// （`state_dict` モジュール冒頭 doc「キー配置」「符号化」節参照）。
// `AdamW`・`Adam`・`RmsProp`・`Adagrad`・`Lamb`・`Adadelta`・`Adamax`・
// `NAdam`・`RAdam`（9 optimizer 全種）が実装する。既存 `step()`／
// `step_with_slot_hparams` の演算列には一切触れていない（bit
// ドリフトなし。新規 `Op`／`BackendOps`／カーネル／`unsafe`／依存は
// 追加していない）。facade（`fandhe_ai::optim`）へは #2556 で素の
// 再エクスポートとして公開済み（`state_dict` モジュール冒頭 doc
// 「facade 公開」節・`docs/autodiff-optimizer-state-dict-decision.md`
// §9・§11 参照）。

// イシュー #2176（親 #2131）: LR scheduler 5 種（[`MultiStepLr`]・
// [`CosineAnnealingWarmRestarts`]・[`CyclicLr`]・[`LambdaLr`]・
// [`SequentialLr`]）を追加した（`lr_scheduler` モジュール冒頭 doc・
// 各型の doc 参照）。既存 6 種（`ConstantLr`〜`OneCycleLr`）と同じく
// 式ベース・stateless 純関数であり、新規 `Op`／`BackendOps`／`Var`／
// VJP は追加していない（テンソル演算ではなくホスト側の `f32` 純関数の
// ため）。`CosineAnnealingWarmRestarts` の周期位置決定は整数演算
// （`usize`／`u128` の `checked_add`／`checked_mul`）で行い、PyTorch の
// epoch 引数経路が使う浮動小数 `log` 由来の周期誤判定を再現しない
// （意図的な逸脱。`CosineAnnealingWarmRestarts` doc「PyTorch との
// 意図的な相違」節参照）。
//
// **facade（`fandhe_ai::optim`）へ公開済み**（`crates/facade/src/optim.rs` の
// 純再エクスポート。実装記録は `docs/autodiff-lr-scheduler-ext-decision.md` §8）。

// イシュー #2655（親 #2654・ルート #2499 Phase 4）: Rprop（[`Rprop`]・
// [`RpropConfig`]。Riedmiller & Braun, 1993）と ASGD（[`Asgd`]・
// [`AsgdConfig`]。Polyak & Juditsky, 1992）を追加した。#2171 の 4 種と
// 同じく `Tape`／`Var`／`BackendOps` に一切依存しない値型・純関数で、新規
// `Op`／`BackendOps` メソッド／VJP／カーネル／`unsafe`／依存は追加して
// いない。演算順は実 PyTorch 2.14.0+cpu の `torch/optim/{rprop,asgd}.py::
// _single_tensor_*` を実装前に読んで確認済み（各 fixture README 参照）。
// 上記 #2174 ブロックの「9 optimizer 全種」は当時の記述であり、本 2 種へ
// の `ParamGroupStep`／`OptimizerStateDict` は未実装（別イシューで設計。
// ASGD の `eta`／`mu`／`ax`・Rprop の `prev`／`step_size` は既存
// `decode_state_dict` のフラグ構成に載らないため）。`DeviceParamStore`
// 非対応（ホスト `Tensor<f32>` 経由の `step()` のみ）。
//
// **facade（`fandhe_ai::optim`）へは #2679 で公開済み**（素の再エクスポート。
// `docs/autodiff-optimizer-rprop-asgd-decision.md` §8・§11 参照）。

// イシュー #2656（親 #2654・ルート #2499 Phase 4）: Adafactor（[`Adafactor`]・
// [`AdafactorConfig`]。Shazeer & Stern, 2018）と Lion（[`Lion`]・
// [`LionConfig`]。Chen et al., 2023）を追加した。#2655 の Rprop・ASGD と
// 同じく `Tape`／`Var`／`BackendOps` に一切依存しない値型・純関数で、新規
// `Op`／`BackendOps` メソッド／VJP／カーネル／`unsafe`／依存は追加していない。
// Adafactor の演算順は実 PyTorch 2.14.0+cpu の `torch/optim/_adafactor.py::
// _single_tensor_adafactor` を実装前に読んで確認済み。**`torch.optim` 2.14.0
// に Lion は存在しない**ため、Lion の参照値は公式参照実装（google/automl
// `lion_pytorch.py`）の更新則を torch 2.14.0 のテンソル演算で実行した値
// （各 fixture README 参照）。両種とも `ParamGroupStep`／
// `OptimizerStateDict` は未実装（Adafactor の `row_var`／`col_var`／
// `variance` は既存 `decode_state_dict` のフラグ構成に載らない）。
// `DeviceParamStore` 非対応（ホスト `Tensor<f32>` 経由の `step()` のみ）。
//
// **facade（`fandhe_ai::optim`）へは #2679 で公開済み**（素の再エクスポート。
// `docs/autodiff-optimizer-adafactor-lion-decision.md` §8・§11 参照）。

// イシュー #2659（親 #2657・ルート #2499 Phase 4）: LR scheduler の
// [`PolynomialLr`]（PyTorch `PolynomialLR` 相当）と [`ChainedScheduler`]
// （同 `ChainedScheduler` 相当。係数の積）を追加した。既存の `lr_scheduler`
// 群と同じく式ベース・stateless 純関数で、新規 `Op`／`BackendOps`／`Var`／
// VJP／カーネル／`unsafe`／依存は追加していない。`LrScheduler` trait は
// 変更していない。`ChainedScheduler` が PyTorch と一致するメンバーは乗算型
// に限る（`lr_scheduler` の [`ChainedScheduler`] doc 参照）。
//
// **facade（`fandhe_ai::optim`）へは #2679 で公開済み**（素の再エクスポート。
// `docs/autodiff-lr-scheduler-poly-chained-decision.md` §8・§14 参照）。
