//! イシュー #4393: `Sequential::fit_on` 系（GPU の fit）1 回ぶんの**ホスト⇔デバイス転送・待ちの回数**を、
//! 診断カウンタ（`gemm.rs` の `GemmLaunchDiagCounters`。`cfg(test)` で有効）で記録する実機診断テスト。
//! 決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の上限と並べて出力する（記録専用。新しい baseline に
//! しない。合否に使うのは健全性だけ）。親 #4392・実機計測 #4395（CUDA）が実行して記録する。
//!
//! # 再現であること
//! facade の `fit_on` からは診断カウンタへ届かない（`internal-diagnostics` を facade の dev-dependency に
//! すると `cargo test --workspace` の対象が増える。`train_step_chain_diag_tests_3252` と同じ判断）。そこで
//! `crates/facade/src/compat/training/fit_on_loop.rs::run_fit_on` のデバイス呼び出しの順序を、1 スレッド上で
//! 逐語に再現して数える（開始: store 構築 → 葉の取得、学習 1 step: x・y の upload → チェーン → loss の読み出し、
//! 検証 1 バッチ: x・y の upload → `evaluate_device_chain_loss`、epoch 末: スナップショット、終了: 一括同期）。
//! **facade から直接数えた値ではない**。facade 固有のホスト処理（層の検査・`build_device_chain_steps`・
//! `History` の集計・callback）はデバイス呼び出しを持たないため、カウンタの範囲外としてコード監査で補う。
//!
//! # 構成（#4378 と同じ小さい MLP）
//! 入力 4・隠れ 6・出力 2（MSE）／3（CE）、学習 11 行・バッチ 4（B_t=3）、検証 6 行（B_v=2）、E=3。
//! MSE × SGD（スナップショットなし）と、CE × AdamW・metrics あり・全 epoch で 1 回スナップショットを取る構成。
//!
//! # 判定
//! - 健全性だけ: 各呼び出しが `Ok`・loss が有限・初回 step で `mem_allocs > 0`・upload 区間で H2D が数えられる
//!   （カウンタが常に 0 を返す壊れ方でないことの対照）。
//! - §12 の上限との比較（`within`）は出力するだけで、合否に使わない。超過は事実として記録し、所有者へ戻す。
//! - H2D の所要時間は upload 呼び出しを `Instant` で囲んだ合計（§12 の H2D に伴う暗黙の待ちの記録。記録だけ）。
//!
//! 既定の設定（`FANDHE_AI_CUDA_GRAPH_TRAIN` 未設定・`CudaGemmPrecision::Fp32Strict`）でのみ回す。
//!
//! 実行（debug・`--release` のどちらでも回る）: `cargo test -p fandhe-ai-backend-cuda [--release] --lib fit_on_transfer_diag_tests_4393 -- --ignored --nocapture --test-threads=1`
//! RULE-mlp-4393 の C5 行として回すときは、RULE の共通引数（`--release`・`--exact`）に従う。

use std::time::{Duration, Instant};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::nn::optim::AdamWConfig;
use fandhe_ai_autodiff::optim::resident_input::ResidentInput;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainOptimizer, evaluate_device_chain_loss, snapshot_params_to_host,
    sync_params_and_optimizer_state_to_host, train_step_device_chain_with_optimizer,
    upload_class_targets,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf, SgdConfig};
use fandhe_ai_tensor_core::{Activation, Tensor};

use crate::gemm::{GemmLaunchDiagCounters, gemm_launch_diag_reset, gemm_launch_diag_snapshot};
use crate::ops::CudaBackendOps;

const IN: usize = 4;
const HID: usize = 6;
const EPOCHS: usize = 3;
const TRAIN_ROWS: usize = 11;
const VAL_ROWS: usize = 6;
const BATCH: usize = 4;

pub(super) fn pattern(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + salt * 17) % 23) as f32 - 11.0) * 0.011)
        .collect()
}

pub(super) fn tensor(salt: usize, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(pattern(n, salt), shape).expect("tensor")
}

fn labels(n: usize, classes: usize) -> Tensor<i32> {
    Tensor::new((0..n).map(|i| (i % classes) as i32).collect(), &[n]).expect("labels")
}

/// 既定設定の fail-closed 前提検査（facade の `assert_default_gpu_settings` と同じ契約）。
pub(super) fn assert_default_settings() {
    assert!(
        std::env::var_os("FANDHE_AI_CUDA_GRAPH_TRAIN").is_none(),
        "FANDHE_AI_CUDA_GRAPH_TRAIN が設定されている。既定の設定でのみ記録する"
    );
    assert_eq!(
        crate::precision::gemm_precision(),
        crate::precision::CudaGemmPrecision::Fp32Strict,
        "CUDA GEMM 精度が既定ではない。既定の設定でのみ記録する"
    );
}

/// 区間ごとの差分を取り、出力用に保持する。`h2d` は `mem_uploads + h2d_calls`（upload の 2 経路）。
#[derive(Clone, Copy, Default)]
pub(super) struct Sec {
    pub(super) h2d: u64,
    pub(super) d2h: u64,
    pub(super) waits: u64,
    pub(super) allocs: u64,
}

impl Sec {
    pub(super) fn of(d: GemmLaunchDiagCounters) -> Self {
        Sec {
            h2d: d.mem_uploads + d.h2d_calls,
            d2h: d.d2h_calls,
            waits: d.stream_syncs,
            allocs: d.mem_allocs,
        }
    }
    pub(super) fn add(&mut self, o: Sec) {
        self.h2d += o.h2d;
        self.d2h += o.d2h;
        self.waits += o.waits;
        self.allocs += o.allocs;
    }
}

/// 区間 `f` を数える（スレッドローカルのカウンタを区間の前後で差し引く）。
pub(super) fn measure<R>(f: impl FnOnce() -> R) -> (R, Sec) {
    let before = gemm_launch_diag_snapshot();
    let r = f();
    (r, Sec::of(gemm_launch_diag_snapshot().since(before)))
}

struct Case {
    label: &'static str,
    ce: bool,
    adamw: bool,
    metrics: bool,
    /// epoch ごとのスナップショット回数（callback の取得回数 c_e）。
    snapshots_per_epoch: usize,
}

fn run_case(case: &Case) {
    let out = if case.ce { 3 } else { 2 };
    let tape = Tape::new_with_ops(Box::new(CudaBackendOps::new(0)));
    let params = [
        tensor(5, &[IN, HID]),
        tensor(6, &[HID]),
        tensor(7, &[HID, out]),
        tensor(8, &[out]),
    ];
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let p = refs.len();
    let s_state = if case.adamw { 2 * p } else { 0 };
    let opt = if case.adamw {
        ResidentChainOptimizer::AdamW(AdamWConfig::default())
    } else {
        ResidentChainOptimizer::Sgd(SgdConfig::new(0.05))
    };
    let loss_kind = if case.ce {
        ResidentChainLoss::CrossEntropyMean
    } else {
        ResidentChainLoss::Mse
    };

    gemm_launch_diag_reset();
    let total_before = gemm_launch_diag_snapshot();
    let mut h2d_time = Duration::ZERO;
    let mut h2d_uploads = 0u64;

    // 開始時: store 構築と葉の取得（fit_on_loop の `init_device_param_store`・`snapshot_resident_params`）。
    // store 構築の初期 upload も H2D 全体（`h2d_wall_us`・`h2d_upload_calls`）に含めるため時間を測り 1 回と数える。
    let t_store = Instant::now();
    let (mut store, sec_start) = measure(|| DeviceParamStore::new(&tape, &refs).expect("store"));
    h2d_time += t_store.elapsed();
    h2d_uploads += 1;
    let leaves: Vec<ResidentLeaf<'_>> = store.snapshot_resident_params(&tape).expect("leaves");
    let steps = [
        (&leaves[0], Some(&leaves[1]), Activation::Relu),
        (&leaves[2], Some(&leaves[3]), Activation::None),
    ];

    let mut sec_step = Sec::default();
    let mut sec_val = Sec::default();
    let mut sec_epoch_end = Sec::default();
    let mut max_step = Sec::default();
    let mut max_val = Sec::default();
    let (mut n_steps, mut n_vals) = (0u64, 0u64);
    let mut first_step_allocs = 0u64;
    let mut upload_h2d_seen = 0u64;

    let upload_x = |store: &DeviceParamStore, t: &Tensor<f32>, time: &mut Duration, n: &mut u64| {
        let t0 = Instant::now();
        let r = store.upload_resident_input(&tape, t).expect("upload x");
        *time += t0.elapsed();
        *n += 1;
        r
    };
    // CE の target 転送（`upload_class_targets` 直呼び）も同じ計測に入れる（RULE §5「全 upload 呼び出しの合計」）。
    let upload_y_ce = |store: &DeviceParamStore,
                       n: usize,
                       tag: &str,
                       time: &mut Duration,
                       cnt: &mut u64|
     -> ResidentInput {
        let t0 = Instant::now();
        let r = upload_class_targets(store, &tape, &labels(n, out), out, n).expect(tag);
        *time += t0.elapsed();
        *cnt += 1;
        r
    };

    for epoch in 0..EPOCHS {
        // 学習: バッチ 4・4・3（B_t=3）。
        let mut start = 0;
        while start < TRAIN_ROWS {
            let n = BATCH.min(TRAIN_ROWS - start);
            let xb = tensor(10 + start, &[n, IN]);
            let (loss_v, sec_one) = {
                let (r, sec) = measure(|| {
                    let x_res = upload_x(&store, &xb, &mut h2d_time, &mut h2d_uploads);
                    let y_res: ResidentInput = if case.ce {
                        upload_y_ce(&store, n, "upload y", &mut h2d_time, &mut h2d_uploads)
                    } else {
                        upload_x(
                            &store,
                            &tensor(20 + start, &[n, out]),
                            &mut h2d_time,
                            &mut h2d_uploads,
                        )
                    };
                    let handle = train_step_device_chain_with_optimizer(
                        &mut store, &tape, &x_res, &y_res, &steps, &opt, loss_kind,
                    )
                    .expect("train step");
                    store.read_train_step_loss(&tape, &handle).expect("loss")
                });
                (r, sec)
            };
            assert!(loss_v.is_finite(), "{}: loss が有限でない", case.label);
            if n_steps == 0 {
                first_step_allocs = sec_one.allocs;
            }
            upload_h2d_seen += sec_one.h2d;
            sec_step.add(sec_one);
            max_step.h2d = max_step.h2d.max(sec_one.h2d);
            max_step.d2h = max_step.d2h.max(sec_one.d2h);
            max_step.waits = max_step.waits.max(sec_one.waits);
            n_steps += 1;
            start += n;
        }
        // 検証: バッチ 4・2（B_v=2）。loss だけ（metrics ありは予測クラスも同じ待ちで読む）。
        let mut vstart = 0;
        while vstart < VAL_ROWS {
            let n = BATCH.min(VAL_ROWS - vstart);
            let xb = tensor(30 + vstart, &[n, IN]);
            let (res, sec_one) = measure(|| {
                let x_res = upload_x(&store, &xb, &mut h2d_time, &mut h2d_uploads);
                let y_res: ResidentInput = if case.ce {
                    upload_y_ce(&store, n, "val y", &mut h2d_time, &mut h2d_uploads)
                } else {
                    upload_x(
                        &store,
                        &tensor(40 + vstart, &[n, out]),
                        &mut h2d_time,
                        &mut h2d_uploads,
                    )
                };
                evaluate_device_chain_loss(
                    &store,
                    &tape,
                    &x_res,
                    &y_res,
                    &steps,
                    loss_kind,
                    case.metrics,
                )
                .expect("evaluate")
            });
            assert!(res.0.is_finite(), "{}: val loss が有限でない", case.label);
            sec_val.add(sec_one);
            max_val.h2d = max_val.h2d.max(sec_one.h2d);
            max_val.d2h = max_val.d2h.max(sec_one.d2h);
            max_val.waits = max_val.waits.max(sec_one.waits);
            n_vals += 1;
            vstart += n;
        }
        // epoch 末: スナップショットを要する callback の取得（同じ epoch では 1 回を共有）。
        if case.snapshots_per_epoch > 0 {
            let (snap, sec) = measure(|| snapshot_params_to_host(&store, &tape).expect("snapshot"));
            assert_eq!(
                snap.len(),
                p,
                "{}: epoch {epoch} のスナップショット個数",
                case.label
            );
            sec_epoch_end.add(sec);
        }
    }

    // 終了時: パラメータと optimizer 状態を 1 回の待ちで書き戻す。
    let (synced, sec_final) =
        measure(|| sync_params_and_optimizer_state_to_host(&store, &tape).expect("sync"));
    let _ = synced;
    let total = Sec::of(gemm_launch_diag_snapshot().since(total_before));

    // 健全性（カウンタが常に 0 を返す壊れ方でないことの対照）。
    assert!(
        first_step_allocs > 0,
        "{}: 初回 step で確保が数えられていない",
        case.label
    );
    assert!(
        upload_h2d_seen > 0,
        "{}: upload の H2D が数えられていない",
        case.label
    );
    assert!(
        total.waits > 0,
        "{}: 待ちが 1 回も数えられていない",
        case.label
    );

    // §12 の上限（k=0。c_e の合計は実際に取得した回数）。
    let (e, bt, bv) = (
        EPOCHS as u64,
        n_steps / EPOCHS as u64,
        n_vals / EPOCHS as u64,
    );
    let m = if case.metrics { 2 } else { 1 };
    let (pu, su) = (p as u64, s_state as u64);
    let ce_sum = (case.snapshots_per_epoch * EPOCHS) as u64;
    let bound_h2d = (pu + su) + e * 2 * (bt + bv);
    let bound_d2h = e * (bt + bv * m) + pu * ce_sum + pu + su;
    let bound_waits = e * (bt + bv * m) + ce_sum + 1;
    let within = total.h2d <= bound_h2d && total.d2h <= bound_d2h && total.waits <= bound_waits;
    let dev = "cuda-repro";
    for (section, s) in [
        ("start", sec_start),
        ("train_steps", sec_step),
        ("train_step_max", max_step),
        ("val_batches", sec_val),
        ("val_batch_max", max_val),
        ("epoch_end", sec_epoch_end),
        ("final_sync", sec_final),
    ] {
        println!(
            "FIT_ON_TRANSFER case={} device={dev} section={section} h2d={} d2h={} waits={} allocs={} verdict=observed",
            case.label, s.h2d, s.d2h, s.waits, s.allocs
        );
    }
    println!(
        "FIT_ON_TRANSFER case={} device={dev} section=total h2d={} d2h={} waits={} allocs={} \
         h2d_upload_calls={h2d_uploads} h2d_wall_us={} bound_h2d={bound_h2d} bound_d2h={bound_d2h} \
         bound_waits={bound_waits} E={e} Bt={bt} Bv={bv} P={p} S={s_state} m={m} ce={ce_sum} \
         within={within} verdict=observed",
        case.label,
        total.h2d,
        total.d2h,
        total.waits,
        total.allocs,
        h2d_time.as_micros()
    );
}

#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
fn fit_on_transfer_counts_are_recorded() {
    assert_default_settings();
    for case in [
        Case {
            label: "a_mse_sgd_relu_tail",
            ce: false,
            adamw: false,
            metrics: false,
            snapshots_per_epoch: 0,
        },
        Case {
            label: "c_ce_adamw_relu_metrics_snapshot",
            ce: true,
            adamw: true,
            metrics: true,
            snapshots_per_epoch: 1,
        },
    ] {
        run_case(&case);
    }
}
