//! `Sequential::fit_on` 系の GPU 学習ループ本体（イシュー #4376。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §4・§6・§9・§12。親 #4357）。
//!
//! # 役割
//! E1（`fit_on_precheck`）を通ったモデルを、常駐 store 上のチェーン
//! （`optim::resident_train_chain`。facade は再エクスポートしない内部入口）で epoch ループとして回す。
//! `run_fit`（CPU の Tape 経路）と同じ学習のバッチ分割・端数バッチ・shuffle（`manual_seed` のグローバル
//! RNG の消費順）・`History` の集計式を使い、実行時に Tape 経路・CPU へ落ちない（書き込み前の
//! `Unsupported` もそのまま返す）。
//!
//! # 呼び出し元
//! `training.rs` の `fit_with_callbacks_named_path_to`（E1 → `EarlyStopping` のリセット → ロガーの
//! `begin_fit` → `set_training(true)` の後に [`Sequential::run_fit_on`] を呼ぶ。`FitPath::Device` のとき）。
//!
//! # 契約の要点
//! - **E2（`Err` のとき呼び出し前の状態が残る）**: ホストのモデルと optimizer の状態は終了時の書き戻しまで
//!   変更しない。例外は学習率で、epoch ごとに `set_lr` を呼ぶため、開始時の値を控えて `Err` の全経路で戻す。
//!   終了時の書き戻しが途中で失敗したときは、控えた重み・optimizer 状態を戻してから `Err` にする
//! - **E4（書き戻しは終了時だけ）**: `sync_params_and_optimizer_state_to_host` が 1 回の同期でパラメータと
//!   Adam 系の `m`・`v` をまとめて取り出す（`MemoryOps::download_many`。待ち ≤ 1）。キー・形状は
//!   `state_dict()` と同じ。Adam 系の状態は呼び出し開始時に `import_adam_state` で取り込み、持ち越す
//! - **学習率**: その epoch 開始時の値を、その epoch のすべての更新へ渡す（`History.lr` と同じ値）
//! - **転送（§12）**: 学習 1 step は H2D 2・D2H 1・待ち 1（x・y の upload と loss の読み出し）。
//!   検証 1 バッチは H2D 1（x）・D2H 1（出力 logits）・待ち 1
//! - **検証の損失・metrics**: 検証の forward はチェーン（`predict_device_chain_resident`）で行い、損失の
//!   平均は取り出した logits からホストで計算する（Tape 経路は使わない。`Var::argmax` だけは非微分の
//!   読み取り演算として `run_evaluate_with_metrics` と同じタイブレークのために使う）。metrics の方式は
//!   決定記録 §12 の (a2)（予測クラスは取り出した logits のホスト `argmax`。クラス添字・カウントは
//!   `u64`/`i32` のままホストが持つため f32 の丸めを通さない）
//! - **callbacks**: `LrSchedule`・`CsvLogger`・`JsonLogger`・`Lambda`・`restore_best_weights = false` の
//!   `EarlyStopping` は `run_fit` と同じ順・同じ回数で処理する。重みのスナップショットを要する
//!   `ModelCheckpoint`・`restore_best_weights = true` の `EarlyStopping` は #4377 の担当で、E1 が拒否する

use super::*;
use crate::compat::sequential::fit_on_precheck::FitOnLayerPlan;
use fandhe_ai_autodiff::nn::optim::{AdamConfig, AdamWConfig};
use fandhe_ai_autodiff::optim::resident_input::{ResidentInput, TrainStepLoss};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainOptimizer, import_adam_state,
    sync_params_and_optimizer_state_to_host, train_step_device_chain_with_optimizer,
    upload_class_targets, validate_train_step_device_chain_with_optimizer,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_tensor_core::Activation;

/// チェーン実行部分の型（本番は `train_step_device_chain_with_optimizer`。テストだけが差し替える）。
pub(in crate::compat) type FitOnChainRunner = for<'a, 't> fn(
    &mut DeviceParamStore,
    &'t fandhe_ai_autodiff::Tape,
    &ResidentInput,
    &ResidentInput,
    &[(
        &'a ResidentLeaf<'t>,
        Option<&'a ResidentLeaf<'t>>,
        Activation,
    )],
    &ResidentChainOptimizer,
    ResidentChainLoss,
)
    -> Result<TrainStepLoss, BackendError>;

/// `run_fit_on` の差し替え点（公開面には出さない）。本番は `crate::tape_for` と
/// `train_step_device_chain_with_optimizer`。テストは転送・待ちを数える Tape と、chain へ渡った
/// optimizer（学習率）を記録するランナーを、スレッドローカルの上書き
/// （[`FitOnHooks::current`]）で注入する。
pub(in crate::compat) struct FitOnHooks {
    pub(in crate::compat) make_tape:
        std::rc::Rc<dyn Fn(Device) -> Result<crate::Tape, BackendError>>,
    pub(in crate::compat) run_chain: FitOnChainRunner,
}

#[cfg(test)]
thread_local! {
    /// テスト専用の上書き（`cfg(test)` のみ。本番ビルドには存在しない）。
    pub(in crate::compat) static HOOKS_OVERRIDE: std::cell::RefCell<Option<FitOnHooks>> =
        const { std::cell::RefCell::new(None) };
}

impl FitOnHooks {
    /// 本番の差し替え点（`tape_for`・内部入口そのまま）。
    fn production() -> Self {
        FitOnHooks {
            make_tape: std::rc::Rc::new(crate::tape_for),
            run_chain: train_step_device_chain_with_optimizer,
        }
    }

    /// 現在有効な差し替え点。`cfg(test)` でテストが上書きしていればそれ、なければ本番。
    pub(in crate::compat) fn current() -> Self {
        #[cfg(test)]
        {
            let overridden = HOOKS_OVERRIDE.with(|h| {
                h.borrow().as_ref().map(|o| FitOnHooks {
                    make_tape: std::rc::Rc::clone(&o.make_tape),
                    run_chain: o.run_chain,
                })
            });
            if let Some(h) = overridden {
                return h;
            }
        }
        Self::production()
    }
}

/// 損失と target 型の不整合（`T::loss_for` と同じ本文。E1 が損失を Mse／CrossEntropy に絞っている）。
fn loss_target_mismatch(loss: Loss, target_is_f32: bool) -> AutodiffError {
    if target_is_f32 {
        AutodiffError::InvalidArgument(format!(
            "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<i32> の \
             target（クラス添字）が必要（Tensor<f32> が渡された）"
        ))
    } else {
        AutodiffError::InvalidArgument(format!(
            "Sequential::fit/evaluate: Loss::{loss:?} には Tensor<f32> の target が必要\
             （Tensor<i32> が渡された）"
        ))
    }
}

fn as_f32_targets<T: FitTarget>(y: &Tensor<T>) -> Option<&Tensor<f32>> {
    (y as &dyn std::any::Any).downcast_ref::<Tensor<f32>>()
}

/// 現在の学習率をチェーンの optimizer 指定へ写す（E1 が Sgd〈momentum = 0〉・Adam・AdamW に絞っている）。
fn resident_optimizer(
    opt: &OptimizerState,
    lr: f32,
) -> Result<ResidentChainOptimizer, AutodiffError> {
    Ok(match opt {
        OptimizerState::Sgd(s) => ResidentChainOptimizer::Sgd(SgdConfig { lr, ..*s.config() }),
        OptimizerState::Adam(a) => {
            let c: AdamConfig = *a.config();
            ResidentChainOptimizer::Adam(AdamConfig { lr, ..c })
        }
        OptimizerState::AdamW(a) => {
            let c: AdamWConfig = *a.config();
            ResidentChainOptimizer::AdamW(AdamWConfig { lr, ..c })
        }
        _ => {
            return Err(AutodiffError::Backend(BackendError::Unsupported(
                "Sequential::fit_on: optimizer は GPU の学習ループでは未対応（内部契約違反）"
                    .to_string(),
            )));
        }
    })
}

/// ホスト optimizer の `state_dict()`（Adam 系だけ。SGD〈momentum = 0〉は持ち越す状態がない）。
fn host_optimizer_state(
    opt: &OptimizerState,
) -> Result<Option<HashMap<String, Tensor<f32>>>, AutodiffError> {
    match opt {
        OptimizerState::Adam(a) => a.state_dict().map(Some),
        OptimizerState::AdamW(a) => a.state_dict().map(Some),
        _ => Ok(None),
    }
}

fn load_host_optimizer_state(
    opt: &mut OptimizerState,
    state: HashMap<String, Tensor<f32>>,
) -> Result<(), AutodiffError> {
    match opt {
        OptimizerState::Adam(a) => a.load_state_dict(state),
        OptimizerState::AdamW(a) => a.load_state_dict(state),
        _ => Ok(()),
    }
}

/// 損失の平均を取り出した出力（logits）からホストで求める（検証用。Tape 経路は使わない）。
/// MSE は f64 で二乗和を蓄積して 1 回だけ f32 へ丸める。CE は行ごとの logsumexp を f64 で求める。
fn host_loss_mean<T: FitTarget>(
    loss: Loss,
    pred: &Tensor<f32>,
    y: &Tensor<T>,
) -> Result<f32, AutodiffError> {
    let p = pred.contiguous();
    let ps = p.as_slice().ok_or_else(|| {
        AutodiffError::InvalidArgument("fit_on: 出力の実体化に失敗した".to_string())
    })?;
    match loss {
        Loss::Mse => {
            let y = as_f32_targets(y).ok_or_else(|| loss_target_mismatch(loss, false))?;
            fandhe_ai_tensor_core::require_same_shape(pred.shape(), y.shape())?;
            let yc = y.contiguous();
            let ys = yc.as_slice().unwrap_or(&[]);
            if ps.is_empty() {
                return Ok(f32::NAN);
            }
            let sum: f64 = ps
                .iter()
                .zip(ys)
                .map(|(a, b)| {
                    let d = f64::from(*a) - f64::from(*b);
                    d * d
                })
                .sum();
            Ok((sum / ps.len() as f64) as f32)
        }
        Loss::CrossEntropy => {
            let cls = T::as_class_targets(y).ok_or_else(|| loss_target_mismatch(loss, true))?;
            let [n, c] = pred.shape() else {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::fit_on: CrossEntropy には出力が rank 2 [N, C] である必要がある \
                     (実際は {:?})",
                    pred.shape()
                )));
            };
            fandhe_ai_tensor_core::require_same_shape(cls.shape(), &[*n])?;
            let cc = cls.contiguous();
            let ts = cc.as_slice().unwrap_or(&[]);
            let mut sum = 0.0f64;
            for (row, &t) in ps.chunks(*c).zip(ts) {
                let Some(t) = usize::try_from(t).ok().filter(|&t| t < *c) else {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::fit_on: クラス添字 {t} が範囲 [0, {c}) の外"
                    )));
                };
                let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                let lse = m + row
                    .iter()
                    .map(|&v| (f64::from(v) - m).exp())
                    .sum::<f64>()
                    .ln();
                sum += lse - f64::from(row[t]);
            }
            if *n == 0 {
                return Ok(f32::NAN);
            }
            Ok((sum / *n as f64) as f32)
        }
        other => Err(AutodiffError::Backend(BackendError::Unsupported(format!(
            "Sequential::fit_on: 損失 {other:?} は GPU の学習ループでは未対応"
        )))),
    }
}

impl Sequential {
    /// `fit_on` 系の本体。`Err` の全経路で学習率を呼び出し前へ戻す（E2）。ホストのモデル・optimizer の
    /// 状態は [`Self::fit_on_epochs`] が終了時の書き戻しまで触らない。
    #[allow(clippy::too_many_arguments)]
    pub(in crate::compat) fn run_fit_on<T: FitTarget>(
        &mut self,
        method: &'static str,
        compiled: &mut Compiled,
        device: Device,
        plan: &FitOnLayerPlan,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        progress: &mut dyn Write,
        hooks: &FitOnHooks,
    ) -> Result<History, AutodiffError> {
        let lr0 = compiled.optimizer.lr();
        let result = self.fit_on_epochs(
            method, compiled, device, plan, x, y, config, validation, callbacks, metrics, progress,
            hooks,
        );
        if result.is_err() {
            // 失敗時にも optimizer の学習率を呼び出し前へ戻す。`set_lr` は開始時に成功した値の再設定で、
            // 失敗しない（失敗しても元のエラーを優先する）。
            let _ = compiled.optimizer.set_lr(lr0);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_on_epochs<T: FitTarget>(
        &mut self,
        method: &'static str,
        compiled: &mut Compiled,
        device: Device,
        plan: &FitOnLayerPlan,
        x: &Tensor<f32>,
        y: &Tensor<T>,
        config: FitConfig,
        validation: Option<(&Tensor<f32>, &Tensor<T>)>,
        callbacks: &mut [Callback],
        metrics: &[Metrics],
        progress: &mut dyn Write,
        hooks: &FitOnHooks,
    ) -> Result<History, AutodiffError> {
        let to_invalid_arg = |e: fandhe_ai_tensor_core::data::DataError| {
            AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
        };
        let x_dataset = TensorDataset::new(x.clone()).map_err(to_invalid_arg)?;
        let y_dataset = TensorDataset::new(y.clone()).map_err(to_invalid_arg)?;
        let loader_config = DataLoaderConfig::new(config.batch_size)
            .shuffle(config.shuffle)
            .drop_last(config.drop_last);
        let loader =
            DataLoader::new((x_dataset, y_dataset), loader_config).map_err(to_invalid_arg)?;

        let mut loss_hist = Vec::new();
        loss_hist
            .try_reserve_exact(config.epochs)
            .map_err(|_| crate::compat::alloc_failed())?;
        let mut val_loss = Vec::new();
        let mut val_metrics = Vec::new();
        let mut lr_hist = Vec::new();
        lr_hist
            .try_reserve_exact(config.epochs)
            .map_err(|_| crate::compat::alloc_failed())?;
        if validation.is_some() {
            val_loss
                .try_reserve_exact(config.epochs)
                .map_err(|_| crate::compat::alloc_failed())?;
            if !metrics.is_empty() {
                val_metrics
                    .try_reserve_exact(config.epochs)
                    .map_err(|_| crate::compat::alloc_failed())?;
            }
        }
        let mut history = History {
            loss: loss_hist,
            val_loss,
            lr: lr_hist,
            val_metrics,
            stopped_epoch: None,
        };

        // store の生成（H2D 1 回）と、ホストの Adam 系の状態の取り込み（持ち越し。状態がなければ no-op）。
        let tape = (hooks.make_tape)(device).map_err(AutodiffError::Backend)?;
        let mut store = self.init_device_param_store(&tape)?;
        if matches!(
            compiled.optimizer,
            OptimizerState::Adam(_) | OptimizerState::AdamW(_)
        ) {
            let opt = resident_optimizer(&compiled.optimizer, compiled.optimizer.lr())?;
            if let Some(state) = host_optimizer_state(&compiled.optimizer)? {
                import_adam_state(&mut store, &tape.0, &opt, &state)?;
            }
        }

        let verbose_cols: Vec<&'static str> = if config.verbose == Verbosity::Silent {
            Vec::new()
        } else {
            crate::compat::logger_io::columns(validation.is_some(), metrics)
        };

        for epoch_local in 0..config.epochs {
            let epoch_start = (config.verbose != Verbosity::Silent).then(Instant::now);
            // (1) epoch 開始 LR 同期（`run_fit` と同じ。`history.lr` は常に記録する）。
            for cb in callbacks.iter() {
                if let Callback::LrSchedule(ls) = cb {
                    compiled.optimizer.set_lr(ls.lr_for_epoch_begin())?;
                }
            }
            let epoch_lr = compiled.optimizer.lr();
            history.lr.push(epoch_lr);
            let opt = resident_optimizer(&compiled.optimizer, epoch_lr)?;

            // (2) バッチループ。
            let mut weighted_sum = 0.0f64;
            let mut count = 0usize;
            let leaves = store.snapshot_resident_params(&tape.0)?;
            for batch in loader.iter() {
                let (x_batch, y_batch) = batch.map_err(|e| {
                    AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
                })?;
                let n_batch = x_batch.shape().first().copied().unwrap_or(0);
                let loss_scalar = self.fit_on_train_step::<T>(
                    &mut store,
                    &tape,
                    plan,
                    &leaves,
                    compiled.loss,
                    &opt,
                    &x_batch,
                    &y_batch,
                    hooks.run_chain,
                )?;
                weighted_sum += loss_scalar as f64 * n_batch as f64;
                count += n_batch;
            }
            drop(leaves);
            if count == 0 {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Sequential::{method}: この epoch で処理されたサンプルが 0 件\
                     （drop_last により全バッチが切り捨てられた可能性がある）"
                )));
            }
            history.loss.push((weighted_sum / count as f64) as f32);

            // (3) validation（`run_evaluate_with_metrics` と同じ分割・集計・エラー順）。
            if let Some((x_val, y_val)) = validation {
                let (loss_v, metrics_v) = self.fit_on_evaluate::<T>(
                    &store,
                    &tape,
                    plan,
                    x_val,
                    y_val,
                    config.batch_size,
                    compiled.loss,
                    metrics,
                    method,
                )?;
                history.val_loss.push(loss_v);
                if let Some(m) = metrics_v {
                    history.val_metrics.push(m);
                }
            }

            // 進捗 1 行（`run_fit` と同じ位置・形式）。
            if let Some(t0) = epoch_start {
                let elapsed = t0.elapsed();
                if let Ok(values) =
                    crate::compat::logger_io::collect_values(&verbose_cols, &history, epoch_local)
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

            // (4) epoch 末 callbacks（スライス順。停止要求は全 callback を処理してから）。
            let mut stop = false;
            for cb in callbacks.iter_mut() {
                match cb {
                    Callback::LrSchedule(ls) => {
                        let value = ls.monitor_value_at(&history, epoch_local);
                        ls.advance(value)?;
                    }
                    Callback::CsvLogger(l) => l.write_epoch(method, &history, epoch_local)?,
                    Callback::JsonLogger(l) => l.write_epoch(method, &history, epoch_local)?,
                    Callback::Lambda(l) => l.invoke(epoch_local, &history)?,
                    Callback::EarlyStopping(es) => {
                        if let Some(value) = es.monitor_value_at(&history, epoch_local)
                            // `restore_best_weights = false` だけが E1 を通る。スナップショットは取らない
                            // （呼ばれない。ホストの重みは終了時まで古いため、取ると誤った重みになる）。
                            && es.observe(value, epoch_local, HashMap::new)
                        {
                            stop = true;
                        }
                    }
                    // E1 が拒否する構成（#4377 の担当）。到達したら内部契約違反として fail-closed。
                    Callback::ModelCheckpoint(_) | Callback::Ema(_) | Callback::Swa(_) => {
                        return Err(AutodiffError::Backend(BackendError::Unsupported(format!(
                            "Sequential::{method}: この callback は GPU の学習ループでは未対応\
                             （E1 が拒否する構成。内部契約違反）"
                        ))));
                    }
                }
            }
            if stop {
                history.stopped_epoch = Some(epoch_local);
                break;
            }
        }

        // (5) 終了時の書き戻し（E4。D2H・待ちは `download_many` の 1 回）。
        let (params, adam_state) = sync_params_and_optimizer_state_to_host(&store, &tape.0)?;
        let param_backup: Vec<Tensor<f32>> =
            self.trainable_parameters().into_iter().cloned().collect();
        let opt_backup = host_optimizer_state(&compiled.optimizer)?;
        self.apply_parameters(params)?;
        if let Some(state) = adam_state
            && let Err(e) = load_host_optimizer_state(&mut compiled.optimizer, state)
        {
            // 重みだけ新しくならないよう、控えから戻す（戻しの失敗は元のエラーを優先して握る）。
            let _ = self.apply_parameters(param_backup);
            if let Some(b) = opt_backup {
                let _ = load_host_optimizer_state(&mut compiled.optimizer, b);
            }
            return Err(e);
        }
        Ok(history)
    }

    /// 学習 1 step（H2D 2・D2H 1・待ち 1）。ホスト forward と同じ形状エラー → 損失と `T` の整合 →
    /// y の upload（CE は範囲検証 → E5 → H2D）→ 事前検証 → チェーン → loss の読み出し。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_train_step<T: FitTarget>(
        &self,
        store: &mut DeviceParamStore,
        tape: &crate::Tape,
        plan: &FitOnLayerPlan,
        leaves: &[ResidentLeaf<'_>],
        loss: Loss,
        opt: &ResidentChainOptimizer,
        x_batch: &Tensor<f32>,
        y_batch: &Tensor<T>,
        run_chain: FitOnChainRunner,
    ) -> Result<f32, AutodiffError> {
        let out_shape = plan.host_forward_shape_check(x_batch.shape())?;
        let n_batch = x_batch.shape().first().copied().unwrap_or(0);
        let (y_res, chain_loss) = match loss {
            Loss::Mse => {
                let y = as_f32_targets(y_batch).ok_or_else(|| loss_target_mismatch(loss, false))?;
                fandhe_ai_tensor_core::require_same_shape(&out_shape, y.shape())?;
                (
                    store.upload_resident_input(&tape.0, y)?,
                    ResidentChainLoss::Mse,
                )
            }
            Loss::CrossEntropy => {
                let cls =
                    T::as_class_targets(y_batch).ok_or_else(|| loss_target_mismatch(loss, true))?;
                let [_, c] = out_shape.as_slice() else {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::fit_on: CrossEntropy には出力が rank 2 [N, C] である必要が\
                         ある (実際は {out_shape:?})"
                    )));
                };
                (
                    upload_class_targets(store, &tape.0, cls, *c, n_batch)?,
                    ResidentChainLoss::CrossEntropyMean,
                )
            }
            other => {
                return Err(AutodiffError::Backend(BackendError::Unsupported(format!(
                    "Sequential::fit_on: 損失 {other:?} は GPU の学習ループでは未対応"
                ))));
            }
        };
        let x_res = store.upload_resident_input(&tape.0, x_batch)?;
        let steps = plan.chain_steps(leaves).ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                    .to_string(),
            )
        })?;
        validate_train_step_device_chain_with_optimizer(
            store, &tape.0, &x_res, &y_res, &steps, opt, chain_loss,
        )?;
        // 書き込み前の `Unsupported` もそのまま返す（Tape 経路・CPU へ落とさない。§6・§9）。
        let handle = run_chain(store, &tape.0, &x_res, &y_res, &steps, opt, chain_loss)?;
        Ok(store.read_train_step_loss(&tape.0, &handle)?)
    }

    /// 検証（`run_evaluate_with_metrics` と同じ分割・集計・エラー順）。forward はチェーンで行い、
    /// 損失・metrics は取り出した logits からホストで求める。store は読み取り専用で使う
    /// （`predict_device_chain_resident` は params・Adam の状態・`step_count` を変えない）。
    #[allow(clippy::too_many_arguments)]
    fn fit_on_evaluate<T: FitTarget>(
        &self,
        store: &DeviceParamStore,
        tape: &crate::Tape,
        plan: &FitOnLayerPlan,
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

        let leaves = store.snapshot_resident_params(&tape.0)?;
        let mut weighted_sum = 0.0f64;
        let mut count = 0usize;
        let mut accumulator: Option<ConfusionAccumulator> = None;
        for batch in &loader {
            let (x_batch, y_batch) = batch.map_err(|e| {
                AutodiffError::InvalidArgument(format!("Sequential::{method}: {e}"))
            })?;
            let n_batch = x_batch.shape().first().copied().unwrap_or(0);
            plan.host_forward_shape_check(x_batch.shape())?;
            let x_res = store.upload_resident_input(&tape.0, &x_batch)?;
            let steps = plan.chain_steps(&leaves).ok_or_else(|| {
                AutodiffError::InvalidArgument(
                    "Sequential::fit_on: 結線計画と常駐パラメータの個数が一致しない（内部契約違反）"
                        .to_string(),
                )
            })?;
            let pred = store.predict_device_chain_resident(&tape.0, &x_res, &steps)?;
            let loss_scalar = host_loss_mean::<T>(loss, &pred, &y_batch)?;
            weighted_sum += loss_scalar as f64 * n_batch as f64;
            count += n_batch;

            if !metrics.is_empty() {
                let target_batch = T::as_class_targets(&y_batch).ok_or_else(|| {
                    AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: metrics はクラス添字 target（Loss::CrossEntropy／\
                         Loss::Nll・Tensor<i32>）でのみ計算できる"
                    ))
                })?;
                let pred_shape = pred.shape();
                if pred_shape.len() != 2 {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "Sequential::{method}: metrics には pred（logits）が rank 2 [N, C] \
                         である必要がある (実際は {pred_shape:?})"
                    )));
                }
                let num_classes = pred_shape[1];
                // 非微分の読み取り演算（`run_evaluate_with_metrics` と同じタイブレーク）。ホストの
                // 計算グラフ（学習・損失）には使わない。
                let host_tape = crate::tape();
                let pred_classes = host_tape.var_no_grad(&pred).argmax(Some(1))?;
                match accumulator.as_mut() {
                    Some(acc) => acc.observe(&pred_classes, target_batch)?,
                    None => {
                        let mut acc = ConfusionAccumulator::new(num_classes)?;
                        acc.observe(&pred_classes, target_batch)?;
                        accumulator = Some(acc);
                    }
                }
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
