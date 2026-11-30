//! イシュー #4622: GPU `fit_on` の学習 step ごとの loss 読み出しが学習時間に占める割合の記録テスト
//! （親 #4392・判断先 #4435・決定記録 `docs/compat-gpu-fit-entry-decision.md` §12・§17）。
//!
//! # 役割
//! `fit_on_loop.rs` の `FIT_ON_TIMING_LOG`（`cfg(test)` 限定の計時ログ）を有効にして `fit_on_with_callbacks`
//! を回し、epoch の学習ループの壁時計（分母）と、step ごとの `read_train_step_loss`（分子）を分けて出力する。
//! 既存の診断カウンタは回数・バイト数だけで時間を持たず、CUDA の `FIT_ON_TRANSFER` は facade の呼び出し列の
//! 再現のため、時間はこのテストで計る。**記録専用**で合否の閾値・baseline・RULE は持たない。合否は健全性
//! （記録できたこと・件数が合うこと・計時が挙動を変えないこと）だけ。
//!
//! # 読み方
//! read には GPU がその step の仕事を終えるまでの待ち（カーネル実行）が入り、純粋な D2H だけではない。
//! そこで step 全体との差 `issue = step - read`（upload と encode のホスト側時間）も出す。割合 ratio は
//! 「epoch 単位の読み出しにして減らせる時間の上限」として読む。
//!
//! # 構成
//! E1 が GPU で拒否する TransformerEncoderLayer は使えないため、小さい Transformer の代わりに MHA→MHA の
//! 系列モデルを使う（MLP・CNN・MHA の 3 構成。経路は Linear・CNN・ノードで別）。検証データ・callback なし。
//!
//! 実行: `cargo test -p fandhe-ai --release --lib fit_on_d2h_timing_tests_4622::<cuda|metal> -- --ignored --test-threads=1 --nocapture`

use super::fit_on_cnn_tests_4494::{cnn, images};
use super::fit_on_loop::{EpochTiming, FIT_ON_TIMING_LOG};
use super::fit_on_loop_tests_4376::{compiled, data, labels, params_bits, rng_lock};
use super::fit_on_parity_tests_4378::{
    DEVICE_LOCK, assert_default_gpu_settings, device_unavailable, log_device, undetermined,
};
use super::fit_on_seq_layers_tests_4495::fdata;
use super::*;
use crate::optim::SgdConfig;

const SEED: u64 = 20261130;
const EPOCHS: usize = 3;
const RUNS: usize = 5;

enum Target {
    F(Tensor<f32>),
    I(Tensor<i32>),
}

struct Case {
    label: &'static str,
    build: fn() -> Sequential,
    ce: bool,
    x: Tensor<f32>,
    y: Target,
}

fn mlp() -> Sequential {
    Sequential::new()
        .add_linear(4, 6, 11)
        .unwrap()
        .add_relu()
        .add_linear(6, 2, 12)
        .unwrap()
}

fn cnn3() -> Sequential {
    cnn(3)
}

fn mha_mha() -> Sequential {
    Sequential::new()
        .add_multihead_attention(4, 2, 131)
        .unwrap()
        .add_multihead_attention(4, 2, 132)
        .unwrap()
}

fn cases(rows: usize) -> Vec<Case> {
    vec![
        Case {
            label: "mlp_relu_mse",
            build: mlp,
            ce: false,
            x: data(rows, 4, 0.1),
            y: Target::F(data(rows, 2, 0.2)),
        },
        Case {
            label: "cnn_ce",
            build: cnn3,
            ce: true,
            x: images(rows, 0.0),
            y: Target::I(labels(rows, 3)),
        },
        Case {
            label: "seq_mha_mha_mse",
            build: mha_mha,
            ce: false,
            x: fdata(&[rows, 3, 4], 0.1),
            y: Target::F(fdata(&[rows, 3, 4], 0.2)),
        },
    ]
}

struct RunTiming {
    epochs: Vec<EpochTiming>,
    loss: Vec<f32>,
    params: Vec<Vec<u32>>,
}

/// panic でも計時ログを `None` へ戻す。
struct LogGuard;
impl Drop for LogGuard {
    fn drop(&mut self) {
        FIT_ON_TIMING_LOG.with(|l| *l.borrow_mut() = None);
    }
}

fn measure_once(
    device: Device,
    case: &Case,
    epochs: usize,
    batch: usize,
    timing: bool,
) -> RunTiming {
    crate::manual_seed(SEED);
    let loss = if case.ce {
        Loss::CrossEntropy
    } else {
        Loss::Mse
    };
    let mut m = compiled((case.build)(), Optimizer::Sgd(SgdConfig::new(0.05)), loss);
    let _g = LogGuard;
    FIT_ON_TIMING_LOG.with(|l| *l.borrow_mut() = timing.then(Vec::new));
    let cfg = FitConfig::new(epochs, batch);
    let h = match &case.y {
        Target::F(y) => m.fit_on_with_callbacks(device, &case.x, y, cfg, None, &mut [], &[]),
        Target::I(y) => m.fit_on_with_callbacks(device, &case.x, y, cfg, None, &mut [], &[]),
    }
    .expect("fit_on_with_callbacks");
    let epochs = FIT_ON_TIMING_LOG
        .with(|l| l.borrow_mut().take())
        .unwrap_or_default();
    RunTiming {
        epochs,
        loss: h.loss,
        params: params_bits(&m),
    }
}

fn us(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

fn mid_value(v: &mut [f64]) -> f64 {
    assert!(v.iter().all(|x| !x.is_nan()), "NaN は中央値にできない");
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Sums {
    train_loop: f64,
    epoch_total: f64,
    read: f64,
    step: f64,
    steps: usize,
}

fn sums(r: &RunTiming) -> Sums {
    let mut s = Sums {
        train_loop: 0.0,
        epoch_total: 0.0,
        read: 0.0,
        step: 0.0,
        steps: 0,
    };
    for e in &r.epochs {
        s.train_loop += us(e.train_loop);
        s.epoch_total += us(e.epoch_total);
        for st in &e.steps {
            s.read += us(st.read);
            s.step += us(st.step);
            s.steps += 1;
        }
    }
    s
}

/// 3 構成 × バッチを `device` で計る。warm-up 1 回 → 計測 5 回。合否は健全性だけ。
fn record(device: Device, rows: usize, batches: &[usize]) {
    let _r = rng_lock();
    let _l = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if device != Device::Cpu {
        assert_default_gpu_settings();
        if let Some(reason) = device_unavailable(device) {
            undetermined(device, &reason);
            return;
        }
    }
    let dev = log_device(device);
    for case in cases(rows) {
        for &batch in batches {
            let bt = rows.div_ceil(batch);
            let _warm = measure_once(device, &case, EPOCHS, batch, false);
            let (mut tl, mut rd, mut is, mut ra) = (vec![], vec![], vec![], vec![]);
            for run in 0..RUNS {
                let r = measure_once(device, &case, EPOCHS, batch, true);
                assert_eq!(r.epochs.len(), EPOCHS);
                assert!(r.loss.iter().all(|l| l.is_finite()));
                assert!(r.epochs.iter().all(|e| e.steps.len() == bt));
                let s = sums(&r);
                assert!(s.read > 0.0 && s.step > 0.0);
                let issue = s.step - s.read;
                let ratio = s.read / s.train_loop;
                println!(
                    "FIT_ON_D2H_TIMING case={} device={dev} run={run} rows={rows} batch={batch} E={EPOCHS} Bt={bt} \
                     train_loop_us={:.0} epoch_total_us={:.0} read_us={:.0} step_us={:.0} issue_us={:.0} \
                     read_per_step_us={:.1} ratio={ratio:.4} verdict=observed",
                    case.label,
                    s.train_loop,
                    s.epoch_total,
                    s.read,
                    s.step,
                    issue,
                    s.read / s.steps as f64,
                );
                tl.push(s.train_loop);
                rd.push(s.read);
                is.push(issue);
                ra.push(ratio);
            }
            let raw = format!("{ra:.4?}");
            println!(
                "FIT_ON_D2H_TIMING case={} device={dev} stat=median runs={RUNS} rows={rows} batch={batch} E={EPOCHS} Bt={bt} \
                 train_loop_us={:.0} read_us={:.0} issue_us={:.0} ratio={:.4} raw_ratio={raw} verdict=observed",
                case.label,
                mid_value(&mut tl),
                mid_value(&mut rd),
                mid_value(&mut is),
                mid_value(&mut ra),
            );
        }
    }
}

#[test]
fn cpu_timing_hook_records_consistent_counts() {
    let _r = rng_lock();
    let _l = DEVICE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (rows, batch, epochs) = (11usize, 4usize, 2usize);
    for case in cases(rows) {
        let on = measure_once(Device::Cpu, &case, epochs, batch, true);
        assert_eq!(on.epochs.len(), on.loss.len(), "{}", case.label);
        for e in &on.epochs {
            assert_eq!(e.steps.len(), rows.div_ceil(batch), "{}", case.label);
            assert!(e.steps.iter().all(|s| s.read <= s.step));
            let sum: std::time::Duration = e.steps.iter().map(|s| s.step).sum();
            assert!(sum <= e.train_loop && e.train_loop <= e.epoch_total);
        }
        let off = measure_once(Device::Cpu, &case, epochs, batch, false);
        assert!(off.epochs.is_empty());
        FIT_ON_TIMING_LOG.with(|l| assert!(l.borrow().is_none()));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&on.loss), bits(&off.loss), "{}", case.label);
        assert_eq!(on.params, off.params, "{}", case.label);
    }
}

#[test]
fn mid_value_is_order_independent() {
    assert_eq!(mid_value(&mut [3.0, 1.0, 2.0]), 2.0);
    assert_eq!(mid_value(&mut [5.0, 1.0, 4.0, 2.0, 3.0]), 3.0);
}

#[cfg(not(target_os = "macos"))]
mod cuda {
    use super::*;

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_d2h_timing_tests_4622::cuda -- --ignored --test-threads=1 --nocapture"]
    fn cuda_record_d2h_timing() {
        record(Device::Cuda(0), 256, &[4, 32]);
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    #[test]
    #[ignore = "Metal 実機依存。CI では実行しない。実行: cargo test -p fandhe-ai --release --lib fit_on_d2h_timing_tests_4622::metal -- --ignored --test-threads=1 --nocapture"]
    fn metal_record_d2h_timing() {
        record(Device::Metal, 256, &[4, 32]);
    }
}
