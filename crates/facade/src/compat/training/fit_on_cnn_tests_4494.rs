//! イシュー #4494: `Sequential::fit_on` 系の E1 を CNN 層（Conv2d・MaxPool2d・Flatten）について CPU デバイスで
//! 解除したことのテスト（親 #4485 の A6。決定記録 `docs/compat-gpu-fit-entry-decision.md` §6・§9・§10・§13・§17。
//! 承認記録 #4361 コメント 7088709078 の決定 2・4）。
//!
//! # 構成
//! 1. 同一デバイス（CPU）の独立した Tape 参照経路との**bit 一致**（NaN はクラス一致）。参照経路はテスト内で
//!    層ごとに組む（チェーンの部品を共有しない）。比べる量: step ごとの loss・勾配・`History`・最終パラメータ・
//!    `predict`・検証の logits と予測クラス（離散結果は直接比較。§10 (iii)）
//! 2. `EarlyStopping`（`restore_best_weights`）・`ModelCheckpoint` が参照の判定列・重みと一致する
//! 3. CPU 版 `fit` との比較（REQ-2 統一複合判定。短い学習だけを合否に使い、長い学習は観測として出力する。決定 4）
//! 4. E1 の拒否（store 生成前・副作用なし）・デバイス層フラグ・Adam 系の拒否・ホストと同じ形状エラー
//! 5. E1 の静的規則と実チェーンの一致（drift 防止）
//!
//! bit 不一致が出た構成は黙って緩めず、実測を §17 に記録してから REQ-2 判定へ切り替える（承認記録 決定 2）。
//! tolerance 定数・判定式・baseline は変えない。`tests/api_surface.rs` が監視する内部名はここに書かない。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（#4385 と同じ理由）。

use super::fit_on_loop::{
    FitOnHooks, HOOKS_OVERRIDE, TRAIN_BATCH_LOG, TRAIN_STEP_GRAD_LOG, TRAIN_STEP_LOSS_LOG,
    VAL_BATCH_LOG, ValBatchRecord,
};
use super::fit_on_loop_tests_4376::{TmpDir, compiled, labels, rng_lock};
use super::*;
use crate::compat::callbacks::{EarlyStopping, LrSchedule, ModelCheckpoint, Monitor};
use crate::optim::{AdamConfig, LrScheduler, SgdConfig, StepLr};
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::DeviceParamStore;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;
use std::cell::Cell;
use std::rc::Rc;

thread_local! {
    /// このテストスレッドが `fit_on` と Tape 参照で使うデバイス（既定 CPU。`mod cuda`（#4510）・`mod metal`（#4521）が切り替える。
    /// テストごとに別スレッドで動くため、切り替えは他のテストへ漏れない）。
    pub(super) static TEST_DEVICE: Cell<Device> = const { Cell::new(Device::Cpu) };
}

fn test_device() -> Device {
    TEST_DEVICE.with(Cell::get)
}

thread_local! {
    /// true のとき `same_bits` を BitOrComposite（bit 一致、または REQ-2 統一複合判定）に切り替える（#4510。
    /// CUDA の CrossEntropy 構成だけ。bit 一致を既定とし、実測で外れた構成に限って使う。定数・判定式は不変）。
    pub(super) static COMPOSITE: Cell<bool> = const { Cell::new(false) };
    /// BitOrComposite で比べた要素数・bit 不一致の要素数・最大絶対差（記録用。§17 へ転記する）。
    pub(super) static CMP_STATS: Cell<(usize, usize, f64)> = const { Cell::new((0, 0, 0.0)) };
}

pub(super) fn composite_mode() -> bool {
    COMPOSITE.with(Cell::get)
}

/// CE の `fit_on` を同一デバイスの Tape 参照と REQ-2 統一複合判定（BitOrComposite）で比べてよい機材キー
/// （`fit_on_parity_tests_4378::device_key` の書式）。実測と人間承認のある機材だけを載せ、未登録機材
/// （M4 Max・`cuda:unknown`・`metal:unknown` 等）は bit 一致のまま（RULE §3・§6。tolerance・判定式は不変）。
pub(super) const CE_REQ2_MEASURED_KEYS: &[&str] = &[
    // #4595 の決定記録（`docs/compat-gpu-fit-entry-decision.md` §17 の #4510 の節・
    // `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §26.4）。RTX 3060 の参考実行、最大絶対差 4.77e-7。
    "cuda:NVIDIA GeForce RTX 3060:sm_86",
    // 2026-11-29・main 0d1732afa の実測。4494 cuda の CE は bit 不一致 389・422・476/1172（最大絶対誤差 1.19e-7）、
    // 4510 の node-chain-ce は 583/1599（2.09e-7）でいずれも pass。
    "cuda:NVIDIA GB10:sm_121",
    // 2026-11-29 の実測。4494 metal の CE は bit 不一致 395・316・320/1172、4495 構成 A は 19・29/156、
    // validation つきは 666303094 で pass（`docs/backend-metal-resident-stage23-unsafe-audit.md` §24）。
    "metal:Apple M4",
];

/// 機材キーが [`CE_REQ2_MEASURED_KEYS`] に完全一致するか（純関数。CPU の CI で固定する）。
pub(super) fn ce_req2_allowed_for_key(key: &str) -> bool {
    CE_REQ2_MEASURED_KEYS.contains(&key)
}

/// CE を REQ-2 判定へ切り替えてよいデバイスか。CPU は常に bit 一致。GPU は実測済み機材キーに一致するときだけ true。
pub(super) fn ce_req2_allowed(device: Device) -> bool {
    device != Device::Cpu
        && ce_req2_allowed_for_key(&super::fit_on_parity_tests_4378::device_key(device))
}

pub(super) const SEED: u64 = 20261127;
pub(super) const N_TRAIN: usize = 10;
pub(super) const N_VAL: usize = 5;
pub(super) const BATCH: usize = 4;

// ---------------------------------------------------------------- 入力とモデル

pub(super) fn images(n: usize, salt: f32) -> Tensor<f32> {
    let v: Vec<f32> = (0..n * 36)
        .map(|k| ((k as f32) * 0.37 + salt).sin())
        .collect();
    Tensor::new(v, &[n, 1, 6, 6]).expect("images")
}

pub(super) fn mse_target(n: usize, out: usize, salt: f32) -> Tensor<f32> {
    let v: Vec<f32> = (0..n * out)
        .map(|k| ((k as f32) * 0.61 + salt).cos())
        .collect();
    Tensor::new(v, &[n, out]).expect("mse target")
}

/// `conv2d(1→2, 3×3)+ReLU → conv2d(2→3, 3×3, padding 1)+ReLU → max_pool2d(2) → flatten(1,3) → linear(12→out)`。
pub(super) fn cnn(out: usize) -> Sequential {
    Sequential::new()
        .add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 21)
        .unwrap()
        .add_relu()
        .add_conv2d(2, 3, [3, 3], [1, 1], [1, 1], [1, 1], 1, 22)
        .unwrap()
        .add_relu()
        .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
        .unwrap()
        .add_flatten(1, 3)
        .add_linear(12, out, 23)
        .unwrap()
}

fn sgd(lr: f32) -> Optimizer {
    Optimizer::Sgd(SgdConfig::new(lr))
}

pub(super) fn bits_of(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("slice")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

pub(super) fn flat(ts: &[Tensor<f32>]) -> Vec<f32> {
    ts.iter()
        .flat_map(|t| t.contiguous().as_slice().expect("slice").to_vec())
        .collect()
}

/// bit 一致（NaN 同士はクラス一致）。
pub(super) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let composite = composite_mode();
    let mut ok = true;
    let (mut total, mut mismatch, mut max_abs) = CMP_STATS.with(Cell::get);
    for (x, y) in a.iter().zip(b) {
        total += 1;
        if x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) {
            continue;
        }
        mismatch += 1;
        max_abs = max_abs.max((f64::from(*x) - f64::from(*y)).abs());
        if !(composite && composite_close_f32(*x, *y)) {
            ok = false;
        }
    }
    CMP_STATS.with(|c| c.set((total, mismatch, max_abs)));
    ok
}

/// テンソル同士の `same_bits`（predict・検証 logits 用）。
pub(super) fn tensors_same(a: &Tensor<f32>, b: &Tensor<f32>) -> bool {
    same_bits(
        a.contiguous().as_slice().expect("slice"),
        b.contiguous().as_slice().expect("slice"),
    )
}

/// `state_dict` 同士の `same_bits`（`ModelCheckpoint` の保存物用）。
pub(super) fn state_dicts_same(
    a: &std::collections::HashMap<String, Tensor<f32>>,
    b: &std::collections::HashMap<String, Tensor<f32>>,
) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, t)| b.get(k).is_some_and(|u| tensors_same(t, u)))
}

fn finite_count(a: &[f32]) -> usize {
    a.iter().filter(|v| v.is_finite()).count()
}

/// 参照経路の目標の型ごとの損失（`fit` と同じ意味。CE は mean・クラス軸 1）。
pub(super) trait RefTarget:
    FitTarget + Fixture + Sized + fandhe_ai_tensor_core::Element
{
    const CE: bool;
    fn loss<'t>(tape: &'t crate::Tape, pred: &crate::Var<'t>, y: &Tensor<Self>) -> crate::Var<'t>;
}

impl RefTarget for f32 {
    const CE: bool = false;
    fn loss<'t>(tape: &'t crate::Tape, pred: &crate::Var<'t>, y: &Tensor<f32>) -> crate::Var<'t> {
        pred.mse_loss(&tape.var_no_grad(y)).expect("mse_loss")
    }
}

impl RefTarget for i32 {
    const CE: bool = true;
    fn loss<'t>(_tape: &'t crate::Tape, pred: &crate::Var<'t>, y: &Tensor<i32>) -> crate::Var<'t> {
        pred.cross_entropy_loss(y, 1, Reduction::Mean)
            .expect("cross_entropy_loss")
    }
}

pub(super) fn out_dim<T: RefTarget>() -> usize {
    if T::CE { 3 } else { 2 }
}

pub(super) fn loss_kind<T: RefTarget>() -> Loss {
    if T::CE { Loss::CrossEntropy } else { Loss::Mse }
}

// ---------------------------------------------------------------- fit_on 側

pub(super) struct Setup<'a, T: fandhe_ai_tensor_core::Element> {
    pub(super) x: &'a Tensor<f32>,
    pub(super) y: &'a Tensor<T>,
    pub(super) val: Option<(&'a Tensor<f32>, &'a Tensor<T>)>,
    pub(super) shuffle: bool,
    pub(super) step_lr: bool,
    pub(super) epochs: usize,
}

pub(super) struct DevRun {
    pub(super) hist: History,
    pub(super) model: Sequential,
    pub(super) step_loss: Vec<f32>,
    pub(super) step_grad: Vec<Vec<f32>>,
    pub(super) batches: Vec<Vec<u32>>,
    pub(super) val_log: Vec<ValBatchRecord>,
}

pub(super) fn fit_on_run<T: RefTarget>(
    s: &Setup<'_, T>,
    extra: Vec<Callback>,
    metrics: &[Metrics],
) -> Result<DevRun, AutodiffError> {
    TRAIN_BATCH_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_LOSS_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    TRAIN_STEP_GRAD_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
    VAL_BATCH_LOG.with(|l| *l.borrow_mut() = s.val.is_some().then(Vec::new));
    crate::manual_seed(SEED);
    let mut model = compiled(cnn(out_dim::<T>()), sgd(0.05), loss_kind::<T>());
    let mut cbs: Vec<Callback> = Vec::new();
    if s.step_lr {
        cbs.push(Callback::LrSchedule(LrSchedule::per_epoch(
            StepLr::new(0.1, 1, 0.5).expect("StepLr"),
        )));
    }
    cbs.extend(extra);
    let cfg = FitConfig::new(s.epochs, BATCH).shuffle(s.shuffle);
    let hist =
        model.fit_on_with_callbacks(test_device(), s.x, s.y, cfg, s.val, &mut cbs, metrics)?;
    Ok(DevRun {
        hist,
        model,
        step_loss: TRAIN_STEP_LOSS_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        step_grad: TRAIN_STEP_GRAD_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        batches: TRAIN_BATCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
        val_log: VAL_BATCH_LOG.with(|l| l.borrow_mut().take().unwrap_or_default()),
    })
}

// ---------------------------------------------------------------- Tape 参照側

pub(super) struct RefRun {
    pub(super) step_loss: Vec<f32>,
    pub(super) step_grad: Vec<Vec<f32>>,
    pub(super) batches: Vec<Vec<u32>>,
    pub(super) loss: Vec<f32>,
    pub(super) val_loss: Vec<f32>,
    pub(super) val_logits: Vec<Tensor<f32>>,
    pub(super) epoch_params: Vec<Vec<Tensor<f32>>>,
}

fn ref_forward<'t>(tape: &'t crate::Tape, v: &[crate::Var<'t>], x: &Tensor<f32>) -> crate::Var<'t> {
    let h = tape.var_no_grad(x);
    let h = h
        .conv2d(&v[0], Some(&v[1]), [1, 1], [0, 0], [1, 1], 1)
        .unwrap()
        .relu();
    let h = h
        .conv2d(&v[2], Some(&v[3]), [1, 1], [1, 1], [1, 1], 1)
        .unwrap()
        .relu();
    let h = h.max_pool2d([2, 2], None, [0, 0], [1, 1], false).unwrap().0;
    let h = h.flatten(1, 3).unwrap();
    h.matmul(&v[4]).unwrap().add(&v[5]).unwrap()
}

pub(super) fn ref_run<T: RefTarget>(s: &Setup<'_, T>) -> RefRun {
    crate::manual_seed(SEED);
    let model = cnn(out_dim::<T>());
    let tape = crate::tape_for(test_device()).unwrap();
    let params = model.trainable_parameters();
    let mut store = DeviceParamStore::new(&tape.0, &params).unwrap();
    let ds = (
        TensorDataset::new(s.x.clone()).unwrap(),
        TensorDataset::new(s.y.clone()).unwrap(),
    );
    let loader = DataLoader::new(
        ds,
        DataLoaderConfig::new(BATCH)
            .shuffle(s.shuffle)
            .drop_last(false),
    )
    .unwrap();
    let sched = StepLr::new(0.1, 1, 0.5).unwrap();
    let mut out = RefRun {
        step_loss: vec![],
        step_grad: vec![],
        batches: vec![],
        loss: vec![],
        val_loss: vec![],
        val_logits: vec![],
        epoch_params: vec![],
    };
    for e in 0..s.epochs {
        let lr = if s.step_lr { sched.lr_at(e) } else { 0.05 };
        let cfg = SgdConfig::new(lr);
        let (mut wsum, mut count) = (0.0f64, 0usize);
        for b in loader.iter() {
            let (xb, yb) = b.unwrap();
            out.batches.push(bits_of(&xb));
            let n = xb.shape()[0];
            let t = crate::tape_for(test_device()).unwrap();
            let vars = store.register_resident_leaves(&t.0).unwrap();
            let pred = ref_forward(&t, &vars, &xb);
            let loss = T::loss(&t, &pred, &yb);
            let l = loss.to_tensor().get(&[]).unwrap();
            out.step_loss.push(l);
            wsum += l as f64 * n as f64;
            count += n;
            let grads = t.backward_device_param_store(&loss, &store).unwrap();
            out.step_grad
                .push(flat(&t.param_grads_to_host(&store, &grads).unwrap()));
            t.step_device_param_store(&mut store, &grads, &cfg).unwrap();
        }
        out.loss.push((wsum / count as f64) as f32);
        let synced = tape.sync_device_param_store_to_host(&store).unwrap();
        if let Some((xv, yv)) = s.val {
            // 検証: 現在の重みを別 store に置き、同じ Tape 演算で forward・損失を求める。
            let refs: Vec<&Tensor<f32>> = synced.iter().collect();
            let vstore_src = DeviceParamStore::new(&tape.0, &refs).unwrap();
            let vds = (
                TensorDataset::new(xv.clone()).unwrap(),
                TensorDataset::new(yv.clone()).unwrap(),
            );
            let vloader = DataLoader::new(vds, DataLoaderConfig::new(BATCH)).unwrap();
            let (mut vw, mut vc) = (0.0f64, 0usize);
            for b in &vloader {
                let (xb, yb) = b.unwrap();
                let n = xb.shape()[0];
                let mut vs = vstore_src_clone(&vstore_src, &tape);
                let t = crate::tape_for(test_device()).unwrap();
                let vars = vs.register_resident_leaves(&t.0).unwrap();
                let pred = ref_forward(&t, &vars, &xb);
                let loss = T::loss(&t, &pred, &yb);
                vw += loss.to_tensor().get(&[]).unwrap() as f64 * n as f64;
                vc += n;
                out.val_logits.push(pred.to_tensor().contiguous());
            }
            out.val_loss.push((vw / vc as f64) as f32);
        }
        out.epoch_params.push(synced);
    }
    out
}

/// 検証用 store の作り直し（`register_resident_leaves` は store を pending 状態にするため、バッチごとに
/// 同じ重みで新しく作る）。
pub(super) fn vstore_src_clone(src: &DeviceParamStore, tape: &crate::Tape) -> DeviceParamStore {
    let host = tape.sync_device_param_store_to_host(src).unwrap();
    let refs: Vec<&Tensor<f32>> = host.iter().collect();
    DeviceParamStore::new(&tape.0, &refs).unwrap()
}

pub(super) fn argmax_rows(logits: &Tensor<f32>) -> Vec<i32> {
    let (n, c) = (logits.shape()[0], logits.shape()[1]);
    let v = logits.contiguous();
    let s = v.as_slice().unwrap();
    (0..n)
        .map(|r| {
            let mut best = 0usize;
            for k in 1..c {
                if s[r * c + k] > s[r * c + best] {
                    best = k;
                }
            }
            best as i32
        })
        .collect()
}

/// 1 構成を fit_on と Tape 参照で走らせ、量ごとに比較する。bit 不一致は失敗にする（黙って緩めない）。
fn compare_with_tape<T: RefTarget>(label: &str, s: &Setup<'_, T>, metrics: &[Metrics]) {
    let _g = rng_lock();
    CMP_STATS.with(|c| c.set((0, 0, 0.0)));
    let dev = fit_on_run::<T>(s, vec![], metrics).expect("fit_on");
    let r = ref_run::<T>(s);
    let tag = |q: &str| format!("{label} / {q}");

    assert_eq!(dev.batches, r.batches, "{}", tag("バッチ列"));
    assert!(
        same_bits(&dev.step_loss, &r.step_loss),
        "{}",
        tag("step loss")
    );
    assert!(finite_count(&dev.step_loss) == dev.step_loss.len() && !dev.step_loss.is_empty());
    assert_eq!(dev.step_grad.len(), r.step_grad.len());
    for (i, (a, b)) in dev.step_grad.iter().zip(&r.step_grad).enumerate() {
        assert!(same_bits(a, b), "{} step {i}", tag("step 勾配"));
        assert!(
            finite_count(a) * 2 > a.len(),
            "比較の空振り防止（有限値が少ない）"
        );
    }
    assert!(
        same_bits(&dev.hist.loss, &r.loss),
        "{}",
        tag("History.loss")
    );
    let last = r.epoch_params.last().unwrap();
    assert!(
        same_bits(
            &flat(
                &dev.model
                    .trainable_parameters()
                    .into_iter()
                    .cloned()
                    .collect::<Vec<_>>()
            ),
            &flat(last)
        ),
        "{}",
        tag("最終パラメータ")
    );
    let (total, mismatch, max_abs) = CMP_STATS.with(Cell::get);
    println!(
        "FIT_ON_PARITY_CNN case={label} step_loss={} grads={} epochs={} elems={total} bit_mismatch={mismatch} max_abs_diff={max_abs:e} verdict={}",
        dev.step_loss.len(),
        dev.step_grad.len(),
        dev.hist.loss.len(),
        if composite_mode() {
            "bit-or-composite"
        } else {
            "bit-exact"
        }
    );

    // predict（学習後のホストモデル）。参照は同じ重みを持つ別モデルの predict。
    let mut refm = cnn(out_dim::<T>());
    refm.apply_parameters(last.clone()).unwrap();
    let xv = images(N_VAL, 2.5);
    let pa = dev.model.predict(&xv).unwrap();
    let pb = refm.predict(&xv).unwrap();
    assert!(tensors_same(&pa, &pb), "{}", tag("predict"));

    if s.val.is_some() {
        assert!(
            same_bits(&dev.hist.val_loss, &r.val_loss),
            "{}",
            tag("val_loss")
        );
        assert_eq!(
            dev.val_log.len(),
            r.val_logits.len(),
            "{}",
            tag("検証バッチ件数")
        );
        for (i, (rec, lg)) in dev.val_log.iter().zip(&r.val_logits).enumerate() {
            assert!(
                tensors_same(&rec.logits, lg),
                "{} batch {i}",
                tag("val logits")
            );
            if !metrics.is_empty() {
                // 離散結果（予測クラス）は直接比較する（§10 (iii)）。
                assert_eq!(
                    rec.classes.as_deref(),
                    Some(argmax_rows(lg).as_slice()),
                    "{} batch {i}",
                    tag("予測クラス")
                );
            }
        }
    }
}

fn mse_setup<'a>(
    x: &'a Tensor<f32>,
    y: &'a Tensor<f32>,
    val: Option<(&'a Tensor<f32>, &'a Tensor<f32>)>,
    shuffle: bool,
    step_lr: bool,
) -> Setup<'a, f32> {
    Setup {
        x,
        y,
        val,
        shuffle,
        step_lr,
        epochs: 3,
    }
}

#[test]
fn cnn_mse_matches_tape_reference_bit_exact() {
    let x = images(N_TRAIN, 0.0);
    let y = mse_target(N_TRAIN, 2, 0.3);
    for shuffle in [false, true] {
        compare_with_tape::<f32>(
            &format!("mse shuffle={shuffle}"),
            &mse_setup(&x, &y, None, shuffle, false),
            &[],
        );
    }
}

#[test]
fn cnn_ce_matches_tape_reference_bit_exact_with_step_lr() {
    let x = images(N_TRAIN, 0.0);
    let y = labels(N_TRAIN, 3);
    for shuffle in [false, true] {
        let s = Setup {
            x: &x,
            y: &y,
            val: None,
            shuffle,
            step_lr: true,
            epochs: 3,
        };
        compare_with_tape::<i32>(&format!("ce step_lr shuffle={shuffle}"), &s, &[]);
    }
}

#[test]
fn cnn_validation_and_accuracy_match_tape_reference_bit_exact() {
    cnn_validation_ce_matches_tape_reference();
    cnn_validation_mse_matches_tape_reference();
}

fn cnn_validation_ce_matches_tape_reference() {
    let x = images(N_TRAIN, 0.0);
    let xv = images(N_VAL, 2.5);
    let y = labels(N_TRAIN, 3);
    let yv = labels(N_VAL, 3);
    let s = Setup {
        x: &x,
        y: &y,
        val: Some((&xv, &yv)),
        shuffle: true,
        step_lr: false,
        epochs: 3,
    };
    compare_with_tape::<i32>("ce validation accuracy", &s, &[Metrics::Accuracy]);
}

fn cnn_validation_mse_matches_tape_reference() {
    let x = images(N_TRAIN, 0.0);
    let xv = images(N_VAL, 2.5);
    let ym = mse_target(N_TRAIN, 2, 0.3);
    let yvm = mse_target(N_VAL, 2, 0.9);
    let sm = mse_setup(&x, &ym, Some((&xv, &yvm)), false, false);
    compare_with_tape::<f32>("mse validation", &sm, &[]);
}

// ---------------------------------------------------------------- callbacks

#[test]
fn early_stopping_restore_and_checkpoint_match_reference_epochs() {
    let _g = rng_lock();
    let x = images(N_TRAIN, 0.0);
    let xv = images(N_VAL, 2.5);
    let y = labels(N_TRAIN, 3);
    let yv = labels(N_VAL, 3);
    let s = Setup {
        x: &x,
        y: &y,
        val: Some((&xv, &yv)),
        shuffle: false,
        step_lr: false,
        epochs: 5,
    };
    let tmp = TmpDir::new();
    let path = tmp.path("cnn-ckpt.safetensors");
    let cbs = vec![
        // 値の大きな min_delta で最初の epoch だけが改善になる（最良 epoch 0・patience 2 で停止）。
        Callback::EarlyStopping(
            EarlyStopping::new(2)
                .monitor(Monitor::Loss)
                .min_delta(1.0e6)
                .expect("min_delta")
                .restore_best_weights(true),
        ),
        Callback::ModelCheckpoint(ModelCheckpoint::new().to_file(&path)),
    ];
    let dev = fit_on_run::<i32>(&s, cbs, &[]).expect("fit_on");
    let r = ref_run::<i32>(&s);
    // loss 列は既定で bit 一致。CE の Metal（#4521・決定 2）では REQ-2 統一複合判定になる（COMPOSITE）。
    assert!(same_bits(&dev.hist.loss, &r.loss[..dev.hist.loss.len()]));
    // 停止 epoch は loss 列が bit 一致でなくても決まるように、REQ-2 の差で改善判定が変わらないことを示す:
    // 全 epoch の loss が有限で |loss| < 1e3 なら、最良との差は min_delta（1e6）に届かず、参照・device の
    // どちらでも epoch 0 以外は改善にならない。この前提のもとで停止 epoch・長さを直接比べる。
    for v in dev.hist.loss.iter().chain(&r.loss) {
        assert!(
            v.is_finite() && v.abs() < 1.0e3,
            "min_delta 判定の余裕がない: {v}"
        );
    }
    let stopped_by_ref_rule = {
        // 参照の loss 列へ同じ規則（min_delta 1e6・patience 2・最良は epoch 0）を当てる。
        let (mut best, mut wait, mut stop) = (r.loss[0], 0usize, None);
        for (e, v) in r.loss.iter().enumerate().skip(1) {
            if best - *v > 1.0e6 {
                best = *v;
                wait = 0;
            } else {
                wait += 1;
                if wait >= 2 {
                    stop = Some(e);
                    break;
                }
            }
        }
        stop
    };
    assert_eq!(dev.hist.stopped_epoch, stopped_by_ref_rule, "停止 epoch");
    assert_eq!(dev.hist.stopped_epoch, Some(2), "{:?}", dev.hist);
    assert_eq!(dev.hist.loss.len(), 3);
    // restore_best_weights: 最良 epoch（0）の重みへ戻る。
    assert!(
        same_bits(
            &flat(
                &dev.model
                    .trainable_parameters()
                    .into_iter()
                    .cloned()
                    .collect::<Vec<_>>()
            ),
            &flat(&r.epoch_params[0])
        ),
        "restore_best_weights の重みが参照の epoch 0 と一致しない"
    );
    // ModelCheckpoint（監視 ValLoss・最小）: 参照の val_loss が最小の epoch の重みが保存されている。
    let best = r.val_loss[..dev.hist.val_loss.len()]
        .iter()
        .enumerate()
        .fold((0usize, f32::INFINITY), |(bi, bv), (i, v)| {
            if *v < bv { (i, *v) } else { (bi, bv) }
        })
        .0;
    // 最良 epoch（離散）は device の val_loss 列からも同じ index になる（REQ-2 の差で順位が入れ替わらない）。
    let best_dev = dev
        .hist
        .val_loss
        .iter()
        .enumerate()
        .fold((0usize, f32::INFINITY), |(bi, bv), (i, v)| {
            if *v < bv { (i, *v) } else { (bi, bv) }
        })
        .0;
    assert_eq!(best_dev, best, "ModelCheckpoint の最良 epoch");
    let saved = crate::interop::safetensors::load_safetensors_f32(&path).expect("保存物の読み戻し");
    let mut refm = cnn(3);
    refm.apply_parameters(r.epoch_params[best].clone()).unwrap();
    assert!(
        state_dicts_same(&saved, &refm.state_dict()),
        "保存重みが参照の最良 epoch と一致しない"
    );
}

// ---------------------------------------------------------------- CPU 版 fit との比較

fn close_all(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| composite_close_f32(*x, *y))
}

fn fit_vs_fit_on<T: RefTarget>(label: &str, epochs: usize, gate: bool) {
    let _g = rng_lock();
    let x = images(N_TRAIN, 0.0);
    let xv = images(N_VAL, 2.5);
    let (y, yv): (Tensor<T>, Tensor<T>) = T::fixture(N_TRAIN, N_VAL);
    let s = Setup {
        x: &x,
        y: &y,
        val: Some((&xv, &yv)),
        shuffle: true,
        step_lr: false,
        epochs,
    };
    let dev = fit_on_run::<T>(&s, vec![], &[]).expect("fit_on");
    crate::manual_seed(SEED);
    let mut host = compiled(cnn(out_dim::<T>()), sgd(0.05), loss_kind::<T>());
    let h = host
        .fit_with_callbacks(
            &x,
            &y,
            FitConfig::new(epochs, BATCH).shuffle(true),
            Some((&xv, &yv)),
            &mut [],
        )
        .expect("fit");
    let ok = close_all(&dev.hist.loss, &h.loss) && close_all(&dev.hist.val_loss, &h.val_loss);
    println!("FIT_ON_PARITY_CNN case={label} epochs={epochs} vs=cpu-fit req2={ok} gate={gate}");
    if gate {
        assert!(
            ok,
            "{label}: History が CPU の fit と REQ-2 統一複合判定を満たさない: {:?} / {:?}",
            dev.hist, h
        );
    }
}

pub(super) trait Fixture: Sized + fandhe_ai_tensor_core::Element {
    fn fixture(n: usize, nv: usize) -> (Tensor<Self>, Tensor<Self>);
}
impl Fixture for f32 {
    fn fixture(n: usize, nv: usize) -> (Tensor<f32>, Tensor<f32>) {
        (mse_target(n, 2, 0.3), mse_target(nv, 2, 0.9))
    }
}
impl Fixture for i32 {
    fn fixture(n: usize, nv: usize) -> (Tensor<i32>, Tensor<i32>) {
        (labels(n, 3), labels(nv, 3))
    }
}

#[test]
fn cnn_fit_on_matches_cpu_fit_short_run() {
    fit_vs_fit_on_dispatch(2, true);
}

/// 長い学習は合否に使わず、観測として 1 行出力する（承認記録 決定 4）。
#[test]
fn cnn_fit_on_long_run_is_observed_only() {
    fit_vs_fit_on_dispatch(15, false);
}

fn fit_vs_fit_on_dispatch(epochs: usize, gate: bool) {
    fit_vs_fit_on::<f32>(&format!("mse epochs={epochs}"), epochs, gate);
    fit_vs_fit_on::<i32>(&format!("ce epochs={epochs}"), epochs, gate);
}

// ---------------------------------------------------------------- E1 の拒否

fn fit_on_err(
    m: &mut Sequential,
    device: Device,
    x: &Tensor<f32>,
    y: &Tensor<f32>,
) -> AutodiffError {
    m.fit_on(device, x, y, FitConfig::new(1, BATCH))
        .expect_err("拒否されるはず")
}

fn unsupported_msg(e: &AutodiffError) -> String {
    match e {
        AutodiffError::Backend(BackendError::Unsupported(m)) => m.clone(),
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

fn mse_model(m: Sequential) -> Sequential {
    compiled(m, sgd(0.05), Loss::Mse)
}

/// 呼び出しごとに `make_tape` の回数を数える（store・tape を作る前に拒否されたことの確認）。
struct HookGuard;
impl HookGuard {
    fn counting(counter: &Rc<Cell<usize>>) -> HookGuard {
        let base = FitOnHooks::current();
        let c = Rc::clone(counter);
        HOOKS_OVERRIDE.with(|h| {
            *h.borrow_mut() = Some(FitOnHooks {
                make_tape: Rc::new(move |d| {
                    c.set(c.get() + 1);
                    crate::tape_for(d)
                }),
                run_chain: base.run_chain,
            });
        });
        HookGuard
    }
}
impl Drop for HookGuard {
    fn drop(&mut self) {
        HOOKS_OVERRIDE.with(|h| *h.borrow_mut() = None);
    }
}

#[test]
fn e1_rejects_unsupported_cnn_structures_before_store_creation() {
    let x = images(N_TRAIN, 0.0);
    let y = mse_target(N_TRAIN, 2, 0.3);
    let conv = |m: Sequential| {
        m.add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 31)
            .unwrap()
    };
    let table: Vec<(&str, &str, Sequential)> = vec![
        (
            "MaxPool2d",
            "先頭 MaxPool2d",
            Sequential::new()
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap()
                .add_flatten(1, 3)
                .add_linear(9, 2, 1)
                .unwrap(),
        ),
        (
            "Linear",
            "Flatten なしの Conv→Linear",
            conv(Sequential::new()).add_linear(4, 2, 1).unwrap(),
        ),
        (
            "Flatten",
            "Flatten (1,2)",
            conv(Sequential::new())
                .add_flatten(1, 2)
                .add_linear(4, 2, 1)
                .unwrap(),
        ),
        (
            "Flatten",
            "Flatten 2 回",
            conv(Sequential::new())
                .add_flatten(1, 3)
                .add_flatten(1, 3)
                .add_linear(32, 2, 1)
                .unwrap(),
        ),
        (
            "Flatten",
            "Flatten で終わる列",
            conv(Sequential::new()).add_flatten(1, 3),
        ),
        (
            "Conv2d",
            "Flatten 後の Conv2d",
            conv(Sequential::new())
                .add_flatten(1, 3)
                .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 32)
                .unwrap(),
        ),
        (
            "Sigmoid",
            "Conv2d 直後の Sigmoid",
            conv(Sequential::new()).add_sigmoid(),
        ),
        (
            "Tanh",
            "Conv2d 直後の Tanh",
            conv(Sequential::new()).add_tanh(),
        ),
        (
            "Gelu",
            "Conv2d 直後の GELU",
            conv(Sequential::new()).add_gelu(),
        ),
        (
            "Relu",
            "MaxPool2d 直後の ReLU",
            conv(Sequential::new())
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap()
                .add_relu(),
        ),
        (
            "Conv2d",
            "Linear→Conv2d",
            Sequential::new()
                .add_linear(4, 4, 1)
                .unwrap()
                .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 33)
                .unwrap(),
        ),
        (
            "Reparam",
            "再パラメータ化 Conv2d",
            conv(Sequential::new())
                .parametrize_weight_norm(0, Some(0))
                .unwrap(),
        ),
        (
            "Conv1d",
            "Conv1d との混在",
            conv(Sequential::new())
                .add_conv1d(1, 1, 1, 1, 0, 1, 1, 1)
                .unwrap(),
        ),
        (
            "AvgPool2d",
            "AvgPool2d との混在",
            conv(Sequential::new())
                .add_avg_pool2d([2, 2], None, [0, 0], true)
                .unwrap(),
        ),
    ];
    for (kind, what, m) in table {
        let _g = rng_lock();
        let counter = Rc::new(Cell::new(0usize));
        let _h = HookGuard::counting(&counter);
        let mut m = mse_model(m);
        let msg = unsupported_msg(&fit_on_err(&mut m, Device::Cpu, &x, &y));
        assert!(
            msg.contains(kind),
            "{what}: 層種名 {kind} が理由文に出ない: {msg}"
        );
        assert!(msg.contains("層 "), "{what}: 位置が出ない: {msg}");
        assert_eq!(
            counter.get(),
            0,
            "{what}: store（tape）を作る前に拒否されること"
        );
    }
}

/// #4490: Adam・AdamW の CNN は `fit_on(Device::Cpu)` で学習でき、パラメータと optimizer 状態が書き戻され、
/// 同じシードのホスト `fit` と REQ-2 統一複合判定で合う。幅 0 の拒否（E1）は従来どおり。
#[test]
fn adam_family_cnn_trains_and_zero_width_is_rejected() {
    let x = images(N_TRAIN, 0.0);
    let y = mse_target(N_TRAIN, 2, 0.3);
    let _g = rng_lock();
    for (name, mk) in [
        (
            "Adam",
            (|| Optimizer::Adam(AdamConfig::default())) as fn() -> Optimizer,
        ),
        ("AdamW", || {
            Optimizer::AdamW(crate::optim::AdamWConfig::default())
        }),
    ] {
        crate::manual_seed(SEED);
        let mut dev = compiled(cnn(2), mk(), Loss::Mse);
        let before = flat(
            &dev.trainable_parameters()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
        );
        let hd = dev
            .fit_on(Device::Cpu, &x, &y, FitConfig::new(2, BATCH))
            .expect(name);
        let after = flat(
            &dev.trainable_parameters()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
        );
        assert_ne!(before, after, "{name}: パラメータが書き戻されていない");
        crate::manual_seed(SEED);
        let mut host = compiled(cnn(2), mk(), Loss::Mse);
        let hh = host.fit(&x, &y, FitConfig::new(2, BATCH)).expect("host");
        assert!(
            close_all(&hd.loss, &hh.loss),
            "{name}: {:?} / {:?}",
            hd.loss,
            hh.loss
        );
        let ph = flat(
            &host
                .trainable_parameters()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>(),
        );
        assert!(
            close_all(&after, &ph),
            "{name}: パラメータが REQ-2 を満たさない"
        );
        assert!(
            !dev.optimizer_state_for_test().is_empty(),
            "{name}: optimizer 状態が書き戻されていない"
        );
    }
    let mut m = mse_model(cnn(0));
    let msg = unsupported_msg(&fit_on_err(
        &mut m,
        Device::Cpu,
        &x,
        &mse_target(N_TRAIN, 0, 0.0),
    ));
    assert!(msg.contains("幅"), "{msg}");
}

#[test]
fn device_layer_flags_open_cnn_for_cpu_cuda_and_metal() {
    use crate::compat::sequential::fit_on_precheck::device_fit_caps;
    assert!(device_fit_caps(Device::Cpu).cnn_layers);
    // CUDA は #4510 で解除（実機の結合テストは `mod cuda`）。
    assert!(device_fit_caps(Device::Cuda(0)).cnn_layers);
    // Metal は #4521 で開いた（表は Linux CI でも `metal_fit_caps` で固定する）。
    assert!(crate::compat::sequential::fit_on_precheck::metal_fit_caps().cnn_layers);
    #[cfg(target_os = "macos")]
    assert!(device_fit_caps(Device::Metal).cnn_layers);
    // 未登録のデバイスは fail-closed。
    assert!(!device_fit_caps(Device::Rocm(0)).cnn_layers);
    let m = cnn(2);
    let plan = m.fit_on_layer_plan("Sequential::fit_on").unwrap();
    assert!(plan.check_device_layers(Device::Cpu, "ctx").is_ok());
    assert!(
        plan.check_device_layers_with_caps(
            crate::compat::sequential::fit_on_precheck::metal_fit_caps(),
            "ctx"
        )
        .is_ok()
    );
    assert!(plan.check_device_layers(Device::Cuda(0), "ctx").is_ok());
    let msg = match plan.check_device_layers(Device::Rocm(0), "ctx") {
        Err(BackendError::Unsupported(m)) => m,
        other => panic!("Unsupported を期待: {other:?}"),
    };
    assert!(msg.contains("Conv2d"), "{msg}");
    // Dense の計画は層フラグの影響を受けない。
    let dense = Sequential::new().add_linear(2, 2, 1).unwrap();
    let dp = dense.fit_on_layer_plan("Sequential::fit_on").unwrap();
    assert!(dp.check_device_layers(Device::Cuda(0), "ctx").is_ok());
}

// ---------------------------------------------------------------- ホストと同じ形状エラー

fn norm(e: &AutodiffError) -> String {
    format!("{e:?}").replace("Sequential::fit_on:", "Sequential::fit:")
}

#[test]
fn shape_errors_after_e1_match_host_fit() {
    let _g = rng_lock();
    let y = mse_target(N_TRAIN, 2, 0.3);
    let bad_inputs: Vec<(&str, Tensor<f32>)> = vec![
        (
            "チャネル数違い",
            Tensor::new(vec![0.1f32; N_TRAIN * 2 * 36], &[N_TRAIN, 2, 6, 6]).unwrap(),
        ),
        (
            "rank 2 の入力",
            Tensor::new(vec![0.1f32; N_TRAIN * 36], &[N_TRAIN, 36]).unwrap(),
        ),
        (
            "空間が小さすぎる入力",
            Tensor::new(vec![0.1f32; N_TRAIN * 4], &[N_TRAIN, 1, 2, 2]).unwrap(),
        ),
    ];
    for (what, x) in &bad_inputs {
        let mut a = mse_model(cnn(2));
        let ea = a
            .fit_on(Device::Cpu, x, &y, FitConfig::new(1, BATCH))
            .expect_err(what);
        let mut b = mse_model(cnn(2));
        let eb = b.fit(x, &y, FitConfig::new(1, BATCH)).expect_err(what);
        assert_eq!(
            norm(&ea),
            norm(&eb),
            "{what}: ホストの fit と同じエラーになること"
        );
    }
    // MSE の y の形状違い。
    let x = images(N_TRAIN, 0.0);
    let ybad = mse_target(N_TRAIN, 3, 0.3);
    let mut a = mse_model(cnn(2));
    let ea = a
        .fit_on(Device::Cpu, &x, &ybad, FitConfig::new(1, BATCH))
        .expect_err("y 形状");
    let mut b = mse_model(cnn(2));
    let eb = b
        .fit(&x, &ybad, FitConfig::new(1, BATCH))
        .expect_err("y 形状");
    assert_eq!(
        std::mem::discriminant(&ea),
        std::mem::discriminant(&eb),
        "{ea:?} / {eb:?}"
    );
}

#[test]
fn ce_with_rank4_output_passes_e1_and_fails_with_a_typed_error() {
    // Conv だけのモデル + CE は E1 では拒否せず（`Unsupported` にしない）、store 生成後の目標検査が型付きエラーで
    // 失敗させる。ホストの fit は `Shape` エラー、fit_on は `InvalidArgument`（rank 2 でない出力）で、variant は
    // 異なる（決定記録 §17 の #4494 の節に記録。どちらも書き込み前に失敗し、重みは変わらない）。
    let _g = rng_lock();
    let x = images(N_TRAIN, 0.0);
    let y = labels(N_TRAIN, 3);
    let build = || {
        compiled(
            Sequential::new()
                .add_conv2d(1, 2, [3, 3], [1, 1], [0, 0], [1, 1], 1, 41)
                .unwrap(),
            sgd(0.05),
            Loss::CrossEntropy,
        )
    };
    let ea = build()
        .fit_on(Device::Cpu, &x, &y, FitConfig::new(1, BATCH))
        .expect_err("rank 4 出力に CE");
    let eb = build()
        .fit(&x, &y, FitConfig::new(1, BATCH))
        .expect_err("rank 4 出力に CE");
    assert!(
        !matches!(ea, AutodiffError::Backend(BackendError::Unsupported(_))),
        "E1 で Unsupported にしない: {ea:?}"
    );
    assert!(matches!(ea, AutodiffError::InvalidArgument(_)), "{ea:?}");
    assert!(!matches!(eb, AutodiffError::Backend(_)), "{eb:?}");
}

// ---------------------------------------------------------------- 静的規則と実チェーンの一致

#[test]
fn accepted_structures_actually_train_on_the_chain() {
    // E1 が通す構造は、実チェーンでも 1 epoch 学習できる（E1 の規則とチェーンの範囲の食い違いを検出する）。
    let _g = rng_lock();
    let x = images(N_TRAIN, 0.0);
    let cv = |cin: usize, cout: usize, seed: u64| {
        move |m: Sequential| {
            m.add_conv2d(cin, cout, [3, 3], [1, 1], [0, 0], [1, 1], 1, seed)
                .unwrap()
        }
    };
    // (名前, モデル, 出力 y)
    let cases: Vec<(&str, Sequential, Tensor<f32>)> = vec![
        (
            "Conv だけ（rank 4 出力・MSE）",
            cv(1, 2, 51)(Sequential::new()),
            Tensor::new(vec![0.2f32; N_TRAIN * 2 * 4 * 4], &[N_TRAIN, 2, 4, 4]).unwrap(),
        ),
        (
            "Conv+ReLU+Pool（rank 4 出力）",
            cv(1, 2, 52)(Sequential::new())
                .add_relu()
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap(),
            Tensor::new(vec![0.2f32; N_TRAIN * 2 * 2 * 2], &[N_TRAIN, 2, 2, 2]).unwrap(),
        ),
        (
            "活性化なしの中間 Linear",
            cv(1, 2, 53)(Sequential::new())
                .add_flatten(1, 3)
                .add_linear(32, 5, 1)
                .unwrap()
                .add_linear(5, 2, 2)
                .unwrap(),
            mse_target(N_TRAIN, 2, 0.1),
        ),
        (
            "末尾 ReLU の Linear",
            cv(1, 2, 54)(Sequential::new())
                .add_flatten(1, 3)
                .add_linear(32, 2, 1)
                .unwrap()
                .add_relu(),
            mse_target(N_TRAIN, 2, 0.1),
        ),
        (
            "Pool の連続",
            cv(1, 2, 55)(Sequential::new())
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap()
                .add_max_pool2d([2, 2], None, [0, 0], [1, 1])
                .unwrap()
                .add_flatten(1, 3)
                .add_linear(2, 2, 1)
                .unwrap(),
            mse_target(N_TRAIN, 2, 0.1),
        ),
        (
            "p = 0 の Dropout を含む",
            cv(1, 2, 56)(Sequential::new())
                .add_dropout(0.0)
                .unwrap()
                .add_flatten(1, 3)
                .add_linear(32, 2, 1)
                .unwrap(),
            mse_target(N_TRAIN, 2, 0.1),
        ),
        (
            "padding 付き MaxPool2d",
            cv(1, 2, 57)(Sequential::new())
                .add_max_pool2d([3, 3], Some([2, 2]), [1, 1], [1, 1])
                .unwrap()
                .add_flatten(1, 3)
                .add_linear(8, 2, 1)
                .unwrap(),
            mse_target(N_TRAIN, 2, 0.1),
        ),
    ];
    for (name, m, y) in cases {
        let mut m = mse_model(m);
        m.fit_on(Device::Cpu, &x, &y, FitConfig::new(1, BATCH))
            .unwrap_or_else(|e| panic!("{name}: E1 は通るが学習に失敗: {e:?}"));
    }
}

#[test]
fn p5_entries_still_reject_cnn() {
    let m = cnn(2);
    let tape = crate::tape_for(Device::Cpu).unwrap();
    assert!(matches!(
        m.init_device_param_store(&tape),
        Err(BackendError::Unsupported(_))
    ));
}

// ---------------------------------------------------------------- CUDA 実機（#4510）

/// CE の REQ-2 切り替えは登録 3 機材に限り、未登録機材は bit 一致のままであること（RULE §3・§6。CPU の CI で回る）。
#[test]
fn ce_req2_switch_is_limited_to_registered_device_keys() {
    assert_eq!(
        CE_REQ2_MEASURED_KEYS,
        [
            "cuda:NVIDIA GeForce RTX 3060:sm_86",
            "cuda:NVIDIA GB10:sm_121",
            "metal:Apple M4",
        ]
    );
    for k in CE_REQ2_MEASURED_KEYS {
        assert!(ce_req2_allowed_for_key(k), "{k}");
    }
    for k in [
        "cpu",
        "metal:Apple M4 Max",
        "metal:Apple M4 Pro",
        "metal:unknown",
        "cuda:unknown",
        "cuda:NVIDIA GeForce RTX 3070:sm_86",
        "cuda:NVIDIA GeForce RTX 3060:sm_87",
        "rocm",
        "other",
        "",
    ] {
        assert!(!ce_req2_allowed_for_key(k), "{k}");
    }
    assert!(!ce_req2_allowed(Device::Cpu));
}

/// CUDA 実機（#4510。親 #4487）。CPU の本体テストと同じ構成・同じ参照経路を `Device::Cuda(0)` で回す
/// （同一デバイスの独立した Tape 参照との比較は bit 一致を既定とし、CPU `fit` との比較は REQ-2 統一複合判定。
/// 外れた構成は黙って緩めず、実測を `docs/compat-gpu-fit-entry-decision.md` §17 へ記録する）。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(not(target_os = "macos"))]
mod cuda {
    use super::*;

    /// 設定したテスト状態（デバイス・比較モード）を抜けるときに既定へ戻す。`--test-threads=1` では全テストが
    /// 同一スレッドで動くため、戻さないと CE の BitOrComposite が後続の MSE ケースへ漏れ bit 一致判定が緩む。
    struct CudaTestState;

    impl Drop for CudaTestState {
        fn drop(&mut self) {
            TEST_DEVICE.with(|d| d.set(Device::Cpu));
            COMPOSITE.with(|c| c.set(false));
        }
    }

    fn on_cuda() -> CudaTestState {
        assert!(
            std::env::var_os("FANDHE_AI_CUDA_GRAPH_TRAIN").is_none(),
            "FANDHE_AI_CUDA_GRAPH_TRAIN が設定されている。既定の設定でのみ parity を測る"
        );
        assert_eq!(
            crate::cuda_gemm_precision(),
            crate::CudaGemmPrecision::Fp32Strict,
            "CUDA GEMM 精度が既定（Fp32Strict）ではない。既定の設定でのみ parity を測る"
        );
        TEST_DEVICE.with(|d| d.set(Device::Cuda(0)));
        // 前のテストの比較モードを引き継がない（既定は bit 一致）。
        COMPOSITE.with(|c| c.set(false));
        CudaTestState
    }

    /// CrossEntropy を含む構成は CUDA の `expf` とホストの差で bit 一致しない（#4364・#4509）ため、実測のうえで
    /// BitOrComposite（bit 一致、または REQ-2 統一複合判定）で判定する。定数・判定式は変えない。
    fn on_cuda_ce() -> CudaTestState {
        // 実測済みの機材だけ REQ-2 判定。未登録機材は bit 一致のまま。
        on_cuda_with_composite(ce_req2_allowed(Device::Cuda(0)))
    }

    /// `on_cuda` の後に比較モードを `composite` へ設定する。機材判定（`ce_req2_allowed`）と、状態を戻す仕組み
    /// （`CudaTestState` の Drop）を分けて検査できるようにするための内部関数。
    fn on_cuda_with_composite(composite: bool) -> CudaTestState {
        let state = on_cuda();
        COMPOSITE.with(|c| c.set(composite));
        state
    }

    /// CE の直後に MSE を同一スレッドで始めても比較モードが bit 一致（false）であることの回帰（Bugbot 指摘）。
    /// GPU の無い CI では機材判定が常に false になるため、比較モードを明示的に true にして漏れだけを検査する。
    #[test]
    fn composite_mode_does_not_leak_from_ce_to_mse() {
        {
            let _ce = on_cuda_with_composite(true);
            assert!(composite_mode());
        }
        assert!(!composite_mode());
        assert_eq!(test_device(), Device::Cpu);
        let _ce = on_cuda_with_composite(true);
        let _mse = on_cuda();
        assert!(!composite_mode());
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn cnn_mse_matches_same_device_tape_reference() {
        let _state = on_cuda();
        cnn_mse_matches_tape_reference_bit_exact();
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn cnn_ce_matches_same_device_tape_reference_with_step_lr() {
        let _state = on_cuda_ce();
        cnn_ce_matches_tape_reference_bit_exact_with_step_lr();
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn cnn_validation_and_accuracy_match_same_device_tape_reference() {
        // CE（accuracy 付き）は BitOrComposite、MSE は bit 一致のまま。
        let _state = on_cuda_ce();
        cnn_validation_ce_matches_tape_reference();
        COMPOSITE.with(|c| c.set(false));
        cnn_validation_mse_matches_tape_reference();
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn early_stopping_restore_and_checkpoint_match_same_device_reference() {
        let _state = on_cuda_ce();
        early_stopping_restore_and_checkpoint_match_reference_epochs();
    }

    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn cnn_fit_on_matches_cpu_fit_short_run_on_cuda() {
        let _state = on_cuda();
        cnn_fit_on_matches_cpu_fit_short_run();
    }

    /// 長い学習は合否に使わず観測だけ（承認記録 決定 4）。
    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn cnn_fit_on_long_run_is_observed_only_on_cuda() {
        let _state = on_cuda();
        cnn_fit_on_long_run_is_observed_only();
    }

    /// CUDA の CNN 経路の Adam・AdamW は E1 が store 生成前に拒否する（実機 Device で `resolve_ops` を通したうえで、
    /// SGD だけ対応と示す）。A2 の承認後に開く。
    #[test]
    #[ignore = "CUDA 実機依存（Device が必要）。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::cuda -- --ignored --nocapture --test-threads=1"]
    fn adam_family_cnn_is_rejected_on_cuda_before_any_update() {
        let _state = on_cuda();
        let x = images(N_TRAIN, 0.0);
        let y = mse_target(N_TRAIN, 2, 0.3);
        for opt in [
            Optimizer::Adam(AdamConfig::default()),
            Optimizer::AdamW(crate::optim::AdamWConfig::default()),
        ] {
            let mut m = compiled(cnn(2), opt, Loss::Mse);
            let before = bits_of(m.trainable_parameters()[0]);
            let e = m
                .fit_on(Device::Cuda(0), &x, &y, FitConfig::new(1, BATCH))
                .expect_err("CUDA の CNN の Adam は拒否");
            assert!(unsupported_msg(&e).contains("SGD"), "{e:?}");
            assert_eq!(bits_of(m.trainable_parameters()[0]), before);
        }
    }
}

// ---------------------------------------------------------------- Metal 実機（#4521）

/// Metal 実機の結合テスト（`#[ignore]`。CI では実行しない）。CPU 版と同じ本体（`fit_on_run`・`ref_run`）を
/// `test_device()` だけ Metal に差し替えて回す。参照経路は同一デバイス（Metal）の Tape で、チェーンの部品を
/// 共有しない。判定は既定で bit 一致（NaN はクラス一致）。bit 不一致が出ても判定は緩めない: 実測を
/// 記録してから所有者の決定で REQ-2 統一複合判定へ切り替える（承認記録の決定 2・3。測定済みリストは空）。
/// CPU 版 `fit` との比較は短い学習だけ合否に使い、長い学習は観測だけ（決定 4）。
/// 実行: `cargo test -p fandhe-ai --release --lib fit_on_cnn_tests_4494::metal -- --ignored --nocapture --test-threads=1`
#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use crate::compat::training::fit_on_parity_tests_4378::{
        DEVICE_LOCK, assert_default_gpu_settings, device_unavailable,
    };

    /// `test_device()` を Metal にして `f` を回し、終わったら CPU に戻す。機材が無いときだけ判定不能として
    /// 返す（それ以外のエラーはテスト失敗）。
    fn on_metal(f: impl FnOnce()) {
        let _l = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert_default_gpu_settings();
        if let Some(reason) = device_unavailable(Device::Metal) {
            println!("FIT_ON_PARITY_CNN device=metal verdict=undetermined reason={reason}");
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_DEVICE.with(|d| d.set(Device::Cpu));
            }
        }
        let _r = Reset;
        TEST_DEVICE.with(|d| d.set(Device::Metal));
        f();
    }

    /// CrossEntropy を含む構成の Metal 実機。同一デバイスの Tape 参照と bit 一致しなかったため（Apple M4 実測）、
    /// 所有者の決定 2（#4361 issuecomment-7088709078。「CE が Tape 参照と bit 一致しない場合は同一デバイスの
    /// Tape 参照と REQ-2 統一複合判定で比べる。判定は緩めず、外れたら止めて所有者へ戻す」）に従い、浮動小数点値は
    /// BitOrComposite（bit 一致、または REQ-2 統一複合判定）で比べる。tolerance 定数・判定式は不変。離散結果
    /// （バッチ列・停止 epoch・予測クラス）は従来どおり直接比べる。MSE 構成は `on_metal` のまま bit 一致。
    fn on_metal_ce(f: impl FnOnce()) {
        struct ResetComposite;
        impl Drop for ResetComposite {
            fn drop(&mut self) {
                COMPOSITE.with(|c| c.set(false));
            }
        }
        on_metal(|| {
            let _r = ResetComposite;
            // 実測済みの機材だけ REQ-2 判定。未登録機材（M4 Max 等）は bit 一致のまま。
            COMPOSITE.with(|c| c.set(ce_req2_allowed(Device::Metal)));
            f();
        });
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_cnn_mse_matches_tape_reference() {
        on_metal(cnn_mse_matches_tape_reference_bit_exact);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_cnn_ce_matches_tape_reference_with_step_lr() {
        on_metal_ce(cnn_ce_matches_tape_reference_bit_exact_with_step_lr);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_cnn_validation_and_accuracy_match_tape_reference() {
        // CE（accuracy 付き）は BitOrComposite、MSE は bit 一致のまま。
        on_metal_ce(cnn_validation_ce_matches_tape_reference);
        on_metal(cnn_validation_mse_matches_tape_reference);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_early_stopping_restore_and_checkpoint_match_reference_epochs() {
        on_metal_ce(early_stopping_restore_and_checkpoint_match_reference_epochs);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_cnn_fit_on_matches_cpu_fit_short_run() {
        on_metal(cnn_fit_on_matches_cpu_fit_short_run);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_cnn_fit_on_long_run_is_observed_only() {
        on_metal(cnn_fit_on_long_run_is_observed_only);
    }

    /// Metal × Adam・AdamW の CNN は E1 が store 生成前に拒否し、パラメータは bit 不変。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_adam_family_cnn_is_rejected_before_store() {
        on_metal(|| {
            let _g = rng_lock();
            let x = images(N_TRAIN, 0.0);
            let y = mse_target(N_TRAIN, 2, 0.3);
            for opt in [
                Optimizer::Adam(AdamConfig::default()),
                Optimizer::AdamW(crate::optim::AdamWConfig::default()),
            ] {
                crate::manual_seed(SEED);
                let mut m = compiled(cnn(2), opt, Loss::Mse);
                let before = bits_of_params(&m);
                let e = m
                    .fit_on(Device::Metal, &x, &y, FitConfig::new(1, BATCH))
                    .expect_err("Adam 系は拒否されるはず");
                let msg = format!("{e:?}");
                assert!(msg.contains("Unsupported") && msg.contains("SGD"), "{msg}");
                assert_eq!(before, bits_of_params(&m), "パラメータは不変");
            }
        });
    }

    fn bits_of_params(m: &Sequential) -> Vec<Vec<u32>> {
        m.trainable_parameters()
            .iter()
            .map(|p| bits_of(p))
            .collect()
    }
}
