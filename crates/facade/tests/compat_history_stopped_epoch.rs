//! `History::stopped_epoch`（イシュー #4353・親 #4347。決定記録
//! `docs/facade-handson-usability-decision.md` §5.3・§7.4）の公開経路テスト。
//!
//! 役割: `EarlyStopping` が止めた fit ローカル epoch 番号が fit の戻り値から読めること
//! （完走時 `None`・最終 epoch の停止も `Some`・5 入口で同値・callback 内では `None`・
//! `Err` 時の `EarlyStopping` 側 3 区分・`==` に含まれること）を固定する。
//! 停止条件は `min_delta(1e30)` により「初回のみ改善・以降は必ず非改善」となるため、
//! 学習の更新内容に依存しない（どの入口でも epoch `patience` で止まる）。
//!
//! `#[ignore]` 分離は行わない（CPU バックエンドのみで実行可能）。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard};

use fandhe_ai::compat::{
    Callback, EarlyStopping, FitConfig, FitWeights, FunctionalBuilder, History, LambdaCallback,
    Loss, Metrics, Monitor, MonitorMode, Optimizer, Sequential, TrainStepFn, TrainStepOptimizer,
    TrainStepOutput,
};
use fandhe_ai::data::PrefetchConfig;
use fandhe_ai::optim::SgdConfig;
use fandhe_ai::{AutodiffError, Tensor};
use fandhe_ai_autodiff::Reduction;

const N: usize = 8;
const D_IN: usize = 3;
const D_OUT: usize = 2;

fn test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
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

fn reg_data() -> (Tensor<f32>, Tensor<f32>) {
    (
        Tensor::new(fill(1, N * D_IN), &[N, D_IN]).unwrap(),
        Tensor::new(fill(2, N * D_OUT), &[N, D_OUT]).unwrap(),
    )
}

fn model(lr: f32, loss: Loss) -> Sequential {
    let mut m = Sequential::new()
        .add_linear(D_IN, 4, 11)
        .unwrap()
        .add_relu()
        .add_linear(4, D_OUT, 12)
        .unwrap();
    m.compile(Optimizer::Sgd(SgdConfig::new(lr)), loss).unwrap();
    m
}

fn stopper(patience: usize) -> EarlyStopping {
    EarlyStopping::new(patience)
        .monitor(Monitor::Loss)
        .min_delta(1e30)
        .unwrap()
}

fn es_of(cbs: &[Callback], i: usize) -> &EarlyStopping {
    match &cbs[i] {
        Callback::EarlyStopping(es) => es,
        _ => panic!("EarlyStopping ではない"),
    }
}

fn boom() -> AutodiffError {
    AutodiffError::InvalidArgument("boom".into())
}

fn run_callbacks(epochs: usize, patience: usize) -> (History, Option<usize>) {
    let (x, y) = reg_data();
    let mut m = model(0.1, Loss::Mse);
    let mut cbs = [Callback::EarlyStopping(stopper(patience))];
    let h = m
        .fit_with_callbacks(&x, &y, FitConfig::new(epochs, 4), None, &mut cbs)
        .unwrap();
    (h, es_of(&cbs, 0).stopped_epoch())
}

#[test]
fn stopped_run_records_some_and_matches_callback() {
    let _g = test_lock();
    let (h, es) = run_callbacks(10, 2);
    assert_eq!(h.stopped_epoch, Some(2));
    assert_eq!(h.loss.len(), 3);
    assert_eq!(es, h.stopped_epoch);
}

#[test]
fn completed_run_records_none() {
    let _g = test_lock();
    let (h, es) = run_callbacks(4, 4);
    assert_eq!(h.stopped_epoch, None);
    assert_eq!(h.loss.len(), 4);
    assert_eq!(es, None);
}

#[test]
fn stop_at_last_epoch_is_some_not_inferred_from_length() {
    let _g = test_lock();
    let (h, _) = run_callbacks(3, 2);
    assert_eq!(h.loss.len(), 3);
    assert_eq!(h.stopped_epoch, Some(2));
}

// ---- 5 入口の等価性 ----

fn default_step_hook(
    m: &Sequential,
    x_batch: &Tensor<f32>,
    y_batch: &Tensor<f32>,
    opt: &mut TrainStepOptimizer<'_>,
) -> Result<TrainStepOutput, AutodiffError> {
    let tape = fandhe_ai::tape();
    let bound = m.bind(&tape);
    let x_var = tape.var(x_batch);
    let pred = bound.forward(&tape, &x_var)?;
    let target_var = tape.var(y_batch);
    let loss_var = pred.mse_loss_with(&target_var, Reduction::Mean)?;
    let loss_scalar = loss_var.to_tensor().get(&[]).unwrap();
    let grads = tape.backward(&loss_var)?;
    let grad_refs = bound.trainable_grads(&grads)?;
    let param_refs = m.trainable_parameters();
    let stepped = opt.step(&param_refs, &grad_refs)?;
    Ok(TrainStepOutput::new(loss_scalar).with_updated(stepped))
}

#[test]
fn five_entry_points_agree_on_stopped_epoch() {
    let _g = test_lock();
    let epochs = 10;
    let cfg = || FitConfig::new(epochs, 4);
    let (x, y) = reg_data();
    let cb = || [Callback::EarlyStopping(stopper(2))];

    let base = model(0.1, Loss::Mse)
        .fit_with_callbacks(&x, &y, cfg(), None, &mut cb())
        .unwrap()
        .stopped_epoch;
    assert_eq!(base, Some(2));
    assert!(base.unwrap() < epochs - 1);

    let metrics = model(0.1, Loss::Mse)
        .fit_with_metrics(&x, &y, cfg(), None, &mut cb(), &[])
        .unwrap();
    assert_eq!(metrics.stopped_epoch, base, "fit_with_metrics");

    let prefetch = model(0.1, Loss::Mse)
        .fit_with_prefetch(
            &x,
            &y,
            cfg(),
            PrefetchConfig::new(2, 2).unwrap(),
            None,
            &mut cb(),
            &[],
        )
        .unwrap();
    assert_eq!(prefetch.stopped_epoch, base, "fit_with_prefetch");

    let mut hook: Box<TrainStepFn<'_, f32>> = Box::new(default_step_hook);
    let step = model(0.1, Loss::Mse)
        .fit_with_train_step(&x, &y, cfg(), None, &mut cb(), &[], &mut *hook)
        .unwrap();
    assert_eq!(step.stopped_epoch, base, "fit_with_train_step");

    let weights = model(0.1, Loss::Mse)
        .fit_with_weights(&x, &y, cfg(), &FitWeights::new(), None, &mut cb(), &[])
        .unwrap();
    assert_eq!(weights.stopped_epoch, base, "fit_with_weights");

    // 全要素 1.0 の sample_weight で重み付き経路（is_non_default）へ実際に入る。
    let sw = vec![1.0f32; N];
    let weighted = model(0.1, Loss::Mse)
        .fit_with_weights(
            &x,
            &y,
            cfg(),
            &FitWeights::new().sample_weight(&sw),
            None,
            &mut cb(),
            &[],
        )
        .unwrap();
    assert_eq!(
        weighted.stopped_epoch, base,
        "fit_with_weights(sample_weight)"
    );
}

#[test]
fn entry_points_without_callbacks_are_always_none() {
    let _g = test_lock();
    let (x, y) = reg_data();
    let h = model(0.1, Loss::Mse)
        .fit(&x, &y, FitConfig::new(3, 4))
        .unwrap();
    assert_eq!(h.stopped_epoch, None);

    let mut b = FunctionalBuilder::new();
    let inp = b.input().unwrap();
    let block = Sequential::new().add_linear(D_IN, D_OUT, 13).unwrap();
    let out = b.apply(block, inp).unwrap();
    let mut fm = b.build(&[inp], &[out]).unwrap();
    fm.compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)
        .unwrap();
    let fh = fm.fit(&[&x], &[&y], FitConfig::new(3, 4)).unwrap();
    assert_eq!(fh.stopped_epoch, None);
}

// ---- == ----

#[test]
fn equality_includes_stopped_epoch() {
    let _g = test_lock();
    let (a, _) = run_callbacks(3, 2);
    let mut b = a.clone();
    assert_eq!(a, b);
    b.stopped_epoch = Some(0);
    assert_eq!(a.loss, b.loss);
    assert_eq!(a.val_loss, b.val_loss);
    assert_eq!(a.lr, b.lr);
    assert_eq!(a.val_metrics, b.val_metrics);
    assert_ne!(a, b);
    assert!(format!("{a:?}").contains("stopped_epoch"));

    // 最終 epoch で止まった履歴と完走した履歴は、既存 4 フィールドが等しくても別物。
    let (stopped, _) = run_callbacks(3, 2);
    let (done, _) = run_callbacks(3, 3);
    assert_eq!(stopped.loss, done.loss);
    assert_eq!(stopped.lr, done.lr);
    assert_eq!(stopped.val_loss, done.val_loss);
    assert_eq!(stopped.val_metrics, done.val_metrics);
    assert_ne!(stopped, done);
}

// ---- callback から見える値 ----

#[test]
fn callbacks_see_none_but_return_value_is_some() {
    let _g = test_lock();
    let (x, y) = reg_data();
    let seen: Rc<RefCell<Vec<Option<usize>>>> = Rc::default();
    let sink = Rc::clone(&seen);
    let mut cbs = [
        Callback::EarlyStopping(stopper(2)),
        Callback::Lambda(LambdaCallback::on_epoch_end(move |_, h| {
            sink.borrow_mut().push(h.stopped_epoch);
            Ok(())
        })),
    ];
    let h = model(0.1, Loss::Mse)
        .fit_with_callbacks(&x, &y, FitConfig::new(10, 4), None, &mut cbs)
        .unwrap();
    assert_eq!(h.stopped_epoch, Some(2));
    let seen = seen.borrow();
    assert_eq!(seen.len(), 3);
    assert!(seen.iter().all(|v| v.is_none()));
}

#[test]
fn multiple_early_stoppings_record_the_one_that_stopped() {
    let _g = test_lock();
    let (x, y) = reg_data();
    let mut cbs = [
        Callback::EarlyStopping(stopper(8)),
        Callback::EarlyStopping(stopper(2)),
    ];
    let h = model(0.1, Loss::Mse)
        .fit_with_callbacks(&x, &y, FitConfig::new(10, 4), None, &mut cbs)
        .unwrap();
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), None);
    assert_eq!(es_of(&cbs, 1).stopped_epoch(), Some(2));
    assert_eq!(h.stopped_epoch, Some(2));
}

// ---- Err 時の EarlyStopping 側 3 区分 ----

fn cls_data() -> (Tensor<f32>, Tensor<i32>) {
    let x = Tensor::new(fill(5, N * D_IN), &[N, D_IN]).unwrap();
    let y = Tensor::new((0..N).map(|i| (i % D_OUT) as i32).collect(), &[N]).unwrap();
    (x, y)
}

/// (1) リセット前の拒否。入口は `fit_with_metrics`（`fit_with_callbacks` は
/// `metrics` 引数を持たず再現できない）。前回の停止値が残る。
#[test]
fn err_before_reset_via_fit_with_metrics_keeps_previous_value() {
    let _g = test_lock();
    let (x, y) = cls_data();
    let (vx, vy) = cls_data();
    let es = EarlyStopping::new(1)
        .monitor(Monitor::ValMetric(Metrics::Accuracy))
        .mode(MonitorMode::Max);
    let mut cbs = [Callback::EarlyStopping(es)];
    let mut m = model(0.0, Loss::CrossEntropy);
    let h = m
        .fit_with_metrics(
            &x,
            &y,
            FitConfig::new(6, 4),
            Some((&vx, &vy)),
            &mut cbs,
            &[Metrics::Accuracy],
        )
        .unwrap();
    assert_eq!(h.stopped_epoch, Some(1));
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), Some(1));

    let err = m.fit_with_metrics(
        &x,
        &y,
        FitConfig::new(6, 4),
        Some((&vx, &vy)),
        &mut cbs,
        &[],
    );
    assert!(matches!(err, Err(AutodiffError::InvalidArgument(_))));
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), Some(1));
}

/// (2) リセット後・停止要求前の失敗。入口は `fit_with_callbacks`。None に戻る。
#[test]
fn err_after_reset_before_stop_via_fit_with_callbacks_clears_value() {
    let _g = test_lock();
    let (x, y) = reg_data();
    let mut cbs = [Callback::EarlyStopping(stopper(1))];
    let mut m = model(0.1, Loss::Mse);
    m.fit_with_callbacks(&x, &y, FitConfig::new(6, 4), None, &mut cbs)
        .unwrap();
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), Some(1));

    let [es] = cbs;
    let mut cbs = [
        es,
        Callback::Lambda(LambdaCallback::on_epoch_end(|e, _| {
            if e == 0 { Err(boom()) } else { Ok(()) }
        })),
    ];
    let r = m.fit_with_callbacks(&x, &y, FitConfig::new(6, 4), None, &mut cbs);
    assert!(r.is_err());
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), None);
}

/// (3) 停止要求後に後続 callback が失敗。入口は `fit_with_callbacks`。今回の値が残る。
#[test]
fn err_after_stop_request_via_fit_with_callbacks_keeps_current_value() {
    let _g = test_lock();
    let (x, y) = reg_data();
    let mut cbs = [
        Callback::EarlyStopping(stopper(2)),
        Callback::Lambda(LambdaCallback::on_epoch_end(|e, _| {
            if e == 2 { Err(boom()) } else { Ok(()) }
        })),
    ];
    let r = model(0.1, Loss::Mse).fit_with_callbacks(&x, &y, FitConfig::new(10, 4), None, &mut cbs);
    assert!(r.is_err());
    assert_eq!(es_of(&cbs, 0).stopped_epoch(), Some(2));
}
