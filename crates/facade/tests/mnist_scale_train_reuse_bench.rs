//! `docs/backend-metal-command-batching-design.md` §4 の Mac セッション記入用ベンチ。
//!
//! `scripts/bench/framework-compare/bench-fandhe/src/main.rs` の `run_train`（fresh）／`run_train_reuse`（reuse）と
//! **同一のモデル形状・乱数シード・step 数・warmup 数・計測プロトコル**（`TRAIN_STEPS=100`・先頭 20 step を
//! warmup として捨て、残り 80 step の median/Q1/Q3 を取る）を、`fandhe-ai =0.4.0`（crates.io ピン）ではなく
//! **本ワークツリーの HEAD（`facade` crate への path 依存）**で再現する。
//!
//! **境界差（設計文書 §4「比較の基準点」）**: `scripts/bench/framework-compare/results/summary.md` 環境 5 の
//! metal train reuse 中央値 20.381 ms は `fandhe-ai =0.4.0`（crates.io 公開版）の計測値で、本ファイルの計測値は
//! 「HEAD 時点の絶対値」であり、それ以降の性能改善を累積した差分になる（バッチ化単独の delta は
//! `crates/backend-metal/tests/command_batching_bench.rs` を参照）。
//!
//! **計測境界**: `bench-fandhe::run_train`／`run_train_reuse` はプロセス単位で「`TRAIN_STEPS` 回の step を 1 回だけ
//! 実行し、先頭 `TRAIN_WARMUP` 本を捨てた残り 80 本の median/Q1/Q3 を取る」プロトコルで、この外側に全量 warmup 実行を
//! 挟まない。本ファイルも同じく挟まず、`TRIALS`（5。`.claude/rules/coding-rust.md`「ベンチは 5 回計測の中央値」）回、
//! 「1 実行 = 100 step・先頭 20 step 破棄」を独立に繰り返し、各実行の median を `TRIALS` 個集めた中央値を採用する
//! （実行間で状態を共有しない）。
//!
//! **数値検証**: `bench-fandhe` と同じく、最終 step の loss が有限であることを検証し、reuse では終端 `sync_to_host` が
//! 返すパラメータの個数が `trainable_parameters().len()` と一致しかつ全要素が有限であることを検証する。
//! いずれかが破れた場合は計測結果を採用せず `assert!`／`panic!` で即座に失敗させる
//! （A08: 壊れた学習結果を性能値として残さない）。
//!
//! `#![cfg(target_os = "macos")]`（ファイル全体をゲート）は `crates/backend-metal/tests/command_batching_bench.rs` と
//! 同じ方針（非 macOS ビルドでの dead_code clippy 警告を避けるため）。理由付き `#[ignore]` は
//! `device_param_store_bench.rs` と同じ方針。
//!
//! **直列化**: [`mnist_scale_train_reuse_metal_batch_counters`] はプロセスワイド singleton `MetalContext` の診断カウンタ
//! （`__diagnostic_batch_counters_snapshot`）を読む。既定の並列実行では同一バイナリ内の他テスト
//! （`mnist_scale_train_fresh_vs_reuse_metal`）が同じ singleton 経由で `encode()` を呼び、カウンタの before/after 差分が
//! 汚染されうる。両テストの冒頭で `serialize_diagnostic_counter_tests()`（プロセス内 `static Mutex` ガード）を取得して
//! 直列化するため、`--test-threads=1` なしでも安全（付けてもロックにより無害）。
//!
//! ```sh
//! cargo test -p fandhe-ai --release --test mnist_scale_train_reuse_bench -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use std::time::Instant;

use bench_harness::median_q1_q3;
use bench_harness::rng::Xorshift64Star;
use fandhe_ai::compat::Sequential;
use fandhe_ai::{Device, SgdConfig as FacadeSgdConfig, Tensor};
use fandhe_ai_autodiff::nn::loss::{MseLoss, Reduction};

/// `bench-fandhe/src/main.rs` の `BATCH`/`D_IN`/`D_HIDDEN`/`D_OUT` と同値
/// （MNIST 規模の 2 層 MLP）。
const BATCH: usize = 64;
const D_IN: usize = 784;
const D_HIDDEN: usize = 256;
const D_OUT: usize = 10;

/// `bench-fandhe` の `SEED_X`/`SEED_Y`/`SEED_L1`/`SEED_L2` と同値
/// （`scripts/bench/framework-compare/bench-common/src/lib.rs`）。
const SEED_X: u64 = 0xDA7A_0001;
const SEED_Y: u64 = 0xDA7A_0002;
const SEED_L1: u64 = 0x1111_1111;
const SEED_L2: u64 = 0x2222_2222;

/// `bench-fandhe` の `TRAIN_STEPS`/`TRAIN_WARMUP`/`LR` と同値。
const TRAIN_STEPS: usize = 100;
const TRAIN_WARMUP: usize = 20;
const LR: f32 = 0.01;

/// 5 回計測中央値方針（`.claude/rules/coding-rust.md`）。比較元
/// `bench-fandhe` はプロセスあたり 1 回のみ実行するため、本ファイルは
/// 比較元と同一プロトコルの実行を `TRIALS` 回独立に繰り返し、各実行の
/// median をさらに中央値化する（冒頭コメント参照）。
const TRIALS: usize = 5;

/// 本ファイル内の 2 つの `#[test]`（[`mnist_scale_train_fresh_vs_reuse_metal`]・
/// [`mnist_scale_train_reuse_metal_batch_counters`]）を直列化するロック。
/// 両テストともプロセスワイド singleton
/// `MetalContext` 経由で `encode()` を呼ぶため、`cargo test` の既定
/// 並列実行下では互いの dispatch がカウンタへ混入し、
/// `mnist_scale_train_reuse_metal_batch_counters` の before/after 差分が
/// 意図と無関係な理由で fail/pass しうる（`--test-threads=1` 必須運用の代替。
/// `crates/backend-metal/tests/gemm_splitk_auto_wiring.rs::
/// RuntimeFlagGuard` と同型: `static` 内 `Mutex` を関数内に置くことで
/// 同一アドレスをプロセス内で共有し、lock poisoning は
/// `unwrap_or_else(|e| e.into_inner())` で握り潰して継続する）。
fn serialize_diagnostic_counter_tests() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn tensor(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("test fixture: shape とデータ長は事前に一致させている")
}

fn mlp_data() -> (Tensor<f32>, Tensor<f32>) {
    let x = Xorshift64Star::new(SEED_X).fill_vec(BATCH * D_IN);
    let y = Xorshift64Star::new(SEED_Y).fill_vec(BATCH * D_OUT);
    (tensor(x, &[BATCH, D_IN]), tensor(y, &[BATCH, D_OUT]))
}

fn build_model() -> Sequential {
    Sequential::new()
        .add_linear(D_IN, D_HIDDEN, SEED_L1)
        .unwrap()
        .add_relu()
        .add_linear(D_HIDDEN, D_OUT, SEED_L2)
        .unwrap()
}

/// `bench-fandhe::run_train`（fresh。ホスト経由 SGD）と同一手順の
/// per-step 所要秒（`TRAIN_WARMUP` を除いた `TRAIN_STEPS -
/// TRAIN_WARMUP` 本）を返す。`bench-fandhe` と同じく最終 step の loss の
/// 有限性を検証する。
fn run_fresh(device: Device) -> Vec<f64> {
    let mut model = build_model();
    let (x_data, y_data) = mlp_data();
    let mut durations = Vec::with_capacity(TRAIN_STEPS);
    let mut last_loss = 0.0f32;

    for _ in 0..TRAIN_STEPS {
        let start = Instant::now();
        let tape = fandhe_ai::tape_for(device).unwrap();
        let bound = model.bind(&tape);
        let x = tape.var(&x_data);
        let y = tape.var(&y_data);
        let pred = bound.forward(&tape, &x).unwrap();
        let loss = MseLoss::new(Reduction::Mean).forward(&pred, &y).unwrap();
        // host readout（bench-fandhe と同じくループ内の同期点）。
        last_loss = loss
            .to_tensor()
            .get(&[])
            .expect("loss は shape [] スカラー");
        let grads = tape.backward(&loss).unwrap();
        let grad_refs = bound.trainable_grads(&grads).unwrap();
        let param_refs = model.trainable_parameters();
        let updated: Vec<Tensor<f32>> = param_refs
            .iter()
            .zip(grad_refs.iter())
            .map(|(param, grad)| {
                let p = param.contiguous().as_slice().unwrap().to_vec();
                let g = grad.contiguous().as_slice().unwrap().to_vec();
                let upd: Vec<f32> = p.iter().zip(g.iter()).map(|(p, g)| p - LR * g).collect();
                Tensor::from_slice(&upd, param.shape()).unwrap()
            })
            .collect();
        model.apply_parameters(updated).unwrap();
        durations.push(start.elapsed().as_secs_f64());
    }

    assert!(
        last_loss.is_finite(),
        "MEASURE_ERROR: final loss not finite: {last_loss}"
    );

    durations[TRAIN_WARMUP..].to_vec()
}

/// `bench-fandhe::run_train_reuse`（reuse。デバイス常駐 SGD）と同一手順
/// の per-step 所要秒（`TRAIN_WARMUP` を除いた本数）を返す。`bench-fandhe`
/// と同じく最終 step の loss の有限性、終端同期後のパラメータ個数・
/// 全要素有限性を検証する。
fn run_reuse(device: Device) -> Vec<f64> {
    let model = build_model();
    let (x_data, y_data) = mlp_data();

    let init_tape = fandhe_ai::tape_for(device).unwrap();
    let mut store = model.init_device_param_store(&init_tape).unwrap();
    let _ = init_tape.sync_device_param_store_to_host(&store).unwrap();
    drop(init_tape);

    let config = FacadeSgdConfig::new(LR);
    let mut durations = Vec::with_capacity(TRAIN_STEPS);
    let mut last_loss = 0.0f32;

    for _ in 0..TRAIN_STEPS {
        let start = Instant::now();
        let tape = fandhe_ai::tape_for(device).unwrap();
        let x = tape.var(&x_data);
        let y = tape.var(&y_data);
        let pred = model.forward_resident(&tape, &x, &mut store).unwrap();
        let loss = MseLoss::new(Reduction::Mean).forward(&pred, &y).unwrap();
        last_loss = loss
            .to_tensor()
            .get(&[])
            .expect("loss は shape [] スカラー");
        let grads = tape.backward_device_param_store(&loss, &store).unwrap();
        tape.step_device_param_store(&mut store, &grads, &config)
            .unwrap();
        durations.push(start.elapsed().as_secs_f64());
    }

    assert!(
        last_loss.is_finite(),
        "MEASURE_ERROR: final loss not finite: {last_loss}"
    );

    // 終端同期（`bench-fandhe::run_train_reuse` の終端 `sync_to_host` と
    // 同じ位置づけ。計測窓の外）。個数・全要素有限性を検証する
    // （`bench-fandhe::run_train_reuse` の `MEASURE_ERROR` 相当）。
    let final_tape = fandhe_ai::tape_for(device).unwrap();
    let synced = final_tape.sync_device_param_store_to_host(&store).unwrap();
    let expected_len = model.trainable_parameters().len();
    assert_eq!(
        synced.len(),
        expected_len,
        "MEASURE_ERROR: sync_device_param_store_to_host returned {} tensors, expected {expected_len}",
        synced.len()
    );
    for t in &synced {
        let slice = t
            .contiguous()
            .as_slice()
            .expect("synced param as_slice() returned None")
            .to_vec();
        assert!(
            slice.iter().all(|v| v.is_finite()),
            "MEASURE_ERROR: synced parameter contains non-finite element"
        );
    }

    durations[TRAIN_WARMUP..].to_vec()
}

/// `device` について fresh/reuse の median/Q1/Q3（ミリ秒換算）を計測し
/// 標準出力へ記録する（record only。冒頭コメント「計測境界の一致」参照。
/// 比較元 `bench-fandhe` と同一境界の実行を `TRIALS` 回繰り返し、各実行の
/// median をさらに中央値化する）。
fn bench_fresh_vs_reuse(device: Device, label: &str) {
    let mut fresh_trial_medians = Vec::with_capacity(TRIALS);
    let mut reuse_trial_medians = Vec::with_capacity(TRIALS);

    for _ in 0..TRIALS {
        let fresh_secs = run_fresh(device);
        let fresh_trial_q =
            median_q1_q3(&fresh_secs).expect("TRAIN_STEPS - TRAIN_WARMUP 個のサンプル");
        fresh_trial_medians.push(fresh_trial_q.median);

        let reuse_secs = run_reuse(device);
        let reuse_trial_q =
            median_q1_q3(&reuse_secs).expect("TRAIN_STEPS - TRAIN_WARMUP 個のサンプル");
        reuse_trial_medians.push(reuse_trial_q.median);
    }

    let fresh_q = median_q1_q3(&fresh_trial_medians).expect("TRIALS 個の non-NaN サンプル");
    let reuse_q = median_q1_q3(&reuse_trial_medians).expect("TRIALS 個の non-NaN サンプル");

    println!(
        "[mnist_scale_train_reuse_bench:{label}] trials={TRIALS} \
         fresh_median_ms={:.3} (q1={:.3}, q3={:.3}) \
         reuse_median_ms={:.3} (q1={:.3}, q3={:.3}) \
         reuse_vs_fresh_x={:.3} — HEAD 絶対値。0.4.0 基準点との境界差は \
         本ファイル冒頭コメント参照。record only, non-gating",
        fresh_q.median * 1e3,
        fresh_q.q1 * 1e3,
        fresh_q.q3 * 1e3,
        reuse_q.median * 1e3,
        reuse_q.q1 * 1e3,
        reuse_q.q3 * 1e3,
        fresh_q.median / reuse_q.median.max(f64::EPSILON),
    );
}

/// Metal 実機（macOS）での fresh/reuse 計測。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn mnist_scale_train_fresh_vs_reuse_metal() {
    let _guard = serialize_diagnostic_counter_tests();
    bench_fresh_vs_reuse(Device::Metal, "metal");
}

/// train forward の encode-only 合流フラグを一時的に
/// 設定し、drop で元へ戻す RAII ガード。フラグはプロセスワイドのため
/// [`serialize_diagnostic_counter_tests`] の保持下でのみ使う。
struct EncodeOnlyFlagGuard {
    original: bool,
}

impl EncodeOnlyFlagGuard {
    fn set(enabled: bool) -> Self {
        let original = fandhe_ai_backend_metal::__train_forward_encode_only_enabled();
        fandhe_ai_backend_metal::__set_train_forward_encode_only_enabled(enabled);
        Self { original }
    }
}

impl Drop for EncodeOnlyFlagGuard {
    fn drop(&mut self) {
        fandhe_ai_backend_metal::__set_train_forward_encode_only_enabled(self.original);
    }
}

/// steady-state 1 step（forward + MSE + backward + SGD）の
/// `(encode, command_buffer, wait)` カウンタ差分を、train forward の
/// encode-only 合流フラグを `encode_only` に固定して計測する
/// （[`mnist_scale_train_reuse_metal_batch_counters`]・
/// [`mnist_scale_train_reuse_metal_batch_counters_forward_encode_only`] の
/// 共通本体。呼び出し元が直列化ロックを保持していること）。
fn measure_train_reuse_step_counters(encode_only: bool) -> (usize, usize, usize) {
    let _flag = EncodeOnlyFlagGuard::set(encode_only);
    let device = Device::Metal;
    let model = build_model();
    let (x_data, y_data) = mlp_data();

    let init_tape = fandhe_ai::tape_for(device).unwrap();
    let mut store = model.init_device_param_store(&init_tape).unwrap();
    let _ = init_tape.sync_device_param_store_to_host(&store).unwrap();
    drop(init_tape);

    let config = FacadeSgdConfig::new(LR);

    let run_step = |store: &mut fandhe_ai::DeviceParamStore| {
        let tape = fandhe_ai::tape_for(device).unwrap();
        let x = tape.var(&x_data);
        let y = tape.var(&y_data);
        let pred = model.forward_resident(&tape, &x, store).unwrap();
        let loss = MseLoss::new(Reduction::Mean).forward(&pred, &y).unwrap();
        let last_loss = loss
            .to_tensor()
            .get(&[])
            .expect("loss は shape [] スカラー");
        assert!(
            last_loss.is_finite(),
            "MEASURE_ERROR: step loss not finite: {last_loss}"
        );
        let grads = tape.backward_device_param_store(&loss, store).unwrap();
        tape.step_device_param_store(store, &grads, &config)
            .unwrap();
    };

    // steady-state 到達（`TRAIN_WARMUP`＝20 と同じ考え方。
    // プールのフリーリスト充足状態が前提のため、初回数 step は
    // フレッシュ確保が混じりカウンタが安定しない）。
    const WARMUP: usize = TRAIN_WARMUP;
    for _ in 0..WARMUP {
        run_step(&mut store);
    }

    let before = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
        .expect("singleton MetalContext は実機で必ず取得できるはず");
    run_step(&mut store);
    let after = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
        .expect("singleton MetalContext は実機で必ず取得できるはず");

    let encode_delta = after.encode_calls - before.encode_calls;
    let command_buffer_delta = after.command_buffers - before.command_buffers;
    let wait_delta = after.wait_until_completed - before.wait_until_completed;
    (encode_delta, command_buffer_delta, wait_delta)
}

/// steady-state の MLP reuse 学習 1 step が、既定（フラグ OFF）で
/// `docs/backend-metal-command-batching-design.md` §4.2 のカウンタ（encode / command_buffer / wait）
/// **11 / 7 / 7** になることを、プロセスワイド singleton `MetalContext`
/// （`ops::MetalBackendOps` の全演算メソッドが経由する唯一のコンテキスト）の診断カウンタ
/// （`fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot`。`#[doc(hidden)]` のテスト・診断専用 API）
/// 差分で確認する。内訳（設計文書 §7.4・§10.7〜§10.9）:
/// - encode 11: L1・L2 各層の `d_weight` GEMM（`Op::LinearResident` の VJP が
///   `BackendOps::gemm_fp32_strict_into` 経由の Metal GPU dispatch）を含む総 dispatch 数。
///   bias 縮約の折り込みと MSE forward の encode-only 化は `ctx.encode` の回数を増減させない。
/// - command_buffer・wait 7: `d_weight` は encode-only（`fill_resident_weight_grad`）で
///   grad staging バッファへ直接書き込み、同じ層の `d_input` の同期点より**前**に積んで層内で合流する
///   （両者は独立計算で出力は bit 同一）。backward 終了時点で open バッチが残らないため、
///   `upload_into` の防御的 `synchronize()` は `committed` が空で `waitUntilCompleted` を呼ばない no-op になる。
///   bias 勾配も weight と同一の encode-only ディスパッチへ折り込まれ、個別の `upload_into` を経由しない。
///   `d_input` の GEMM は `BackendOps::gemm`（内部 `ctx.synchronize()` → `download`）経由のままで
///   resident 化の対象外（同期境界は層ごとに残る）。MSE forward（`run_mse_loss_f32`）の 2 段リダクションは
///   待たずに積み、最後に 1 回だけ `ctx.synchronize()` する。
/// - **#1690 追記**: MSE forward（`MseLoss::forward` → `MetalBackendOps::mse_loss` → `run_mse_loss_f32`。
///   `mse_partial_f32`／`mse_finalize_f32` の 2 段リダクション）は 1 step の計測窓に含まれる。旧実装は 2 段それぞれが
///   `dispatch_sync`（encode + synchronize）で cb・wait を 2 個閉じたが、現行は同じ 2 回の `encode`
///   （`encode_delta` への寄与は不変）を 1 回の `synchronize()` でまとめるため 1 個へ減り（直前に未 flush の dispatch が
///   溜まっていても合流するだけで、削減量は常に厳密に 1）、カウンタは 11 / 8 / 8 から 11 / 7 / 7 になる。
///   2 段目の `alloc_uninit_pooled` は `zero_on_reuse=false` で同期を強制しない。backward 側の `run_mse_backward_f32` も
///   encode-only 化したが、呼び出し元 `crates/autodiff/src/grad.rs`（`Op::MseLoss` の VJP）が戻り値へ直後に
///   ホスト即時アクセスする契約のため関数内で自ら `ctx.synchronize()` し、wait は 1→1 のまま削減に寄与しない。
/// - **#1566 追記（是正版）**: bias 勾配の encode-only 折り込みで bias 用 `upload_into`（L1・L2 各 1 回、計 2 回）自体が
///   発生しなくなるが、d_weight を d_input の同期点より前へ移した時点（#1563）で既に完全な no-op
///   （`committed` が空・cb・wait の寄与ゼロ）だったため、11 / 8 / 8 は不変（encode 総数も新規の `ctx.encode` を
///   増やさないため不変）。L1・L2 とも `layout::classify_2d` の判定は対称（NT）で、「L1 だけ `upload_into` を要する」と
///   した初版の記述は根拠のない誤りだった。
///
/// これらは上記設計文書から導いた机上の値で、Mac 実機での実測確認は未実施。実測で不一致なら、
/// 本テストのアサーション値・本コメントを実測値に合わせて更新する（事前登録規則の事後緩和ではなく、
/// 机上導出の誤りの訂正）。
///
/// warmup（`WARMUP` step）で MSL パイプライン初回コンパイル・プールのフリーリスト充足を steady-state 化してから、
/// その次の 1 step だけを計測窓に取る（`run_fresh`／`run_reuse` と同じモデル形状・シードだが、
/// 本テストはカウンタ差分のみを見るため `durations` は測らない）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn mnist_scale_train_reuse_metal_batch_counters() {
    let _guard = serialize_diagnostic_counter_tests();
    // 既定（フラグ OFF）の値を固定する。ON は別テストで検証する。
    let (encode_delta, command_buffer_delta, wait_delta) = measure_train_reuse_step_counters(false);

    println!(
        "[mnist_scale_train_reuse_metal_batch_counters] steady-state 1 step: \
         encode_delta={encode_delta} command_buffer_delta={command_buffer_delta} \
         wait_delta={wait_delta} — before（#1099 適用前）は 9/9/9、#1099 適用直後は \
         9/8/8、#1223（VJP の Metal GPU dispatch 化）適用直後は 11/10/10、#1555 \
         （gemm_fp32_strict_into の Metal 実装）適用後は 11/9/9、#1563 \
         （d_weight encode を d_input の同期点より前へ移し層内で合流）適用後は \
         11/8/8、#1566（bias 勾配も同一 encode-only ディスパッチへ統合。 \
         机上導出では #1563 時点で bias 用 upload_into が既に no-op だった \
         ため 11/8/8 から不変と結論。本ファイル冒頭 doc comment「#1566 \
         追記（是正版）」参照）適用後も 11/8/8（見込み・Mac 実機未確認） \
         （`docs/backend-metal-command-batching-design.md` §4.2・§7「#1550」\
         「#1555」「#1563」節・§10.7〜§10.9「#1566」節）"
    );

    // d_weight（encode-only）を d_input の同期点より前へ置いて層内で合流し、bias 縮約も同一の encode-only
    // ディスパッチへ折り込むため、backward 終了時点で open バッチが残らず、`upload_into` の防御的
    // `synchronize()` は no-op になる。encode 総数 11 は不変で、command_buffer・wait だけが減る（冒頭 doc 参照）。
    assert_eq!(
        encode_delta, 11,
        "encode() 呼び出し総数（= dispatch 総数）は #1223（Op::LinearResident \
         の VJP が Metal GPU dispatch を追加）適用後から #1555・#1563・#1566・ \
         #1690 適用後も変わらず 11 のはず（d_weight 計算 2 回の GPU dispatch \
         自体は残り、#1566 の bias 縮約・#1690 の MSE forward encode-only \
         化はいずれも既存の `ctx.encode` 呼び出し回数を増減させないため）"
    );
    assert_eq!(
        command_buffer_delta, 7,
        "コマンドバッファ生成数は #1563（d_weight encode を d_input の同期点より \
         前へ移し層内で合流。upload_into の防御的同期が no-op 化）適用後は \
         9→8、#1690（MSE forward の 2 段リダクションを encode-only 化し \
         1 回の synchronize() へ統合。alloc_uninit_pooled が zero_on_reuse= \
         false のため 2 段目の確保自体は同期を強制しない）適用後は \
         8→7 のはず（机上導出。Mac 実機未確認。本ファイル冒頭 doc comment \
         「#1690 追記」参照）"
    );
    assert_eq!(
        wait_delta, 7,
        "waitUntilCompleted() 呼び出し数は #1563 適用後は 9→8、#1690 適用後は \
         8→7 のはず（command_buffer_delta と同じ理由。本ファイル冒頭 doc \
         comment「#1690 追記」参照。机上導出。Mac 実機未確認）"
    );
}

/// train forward の encode-only 合流（opt-in。既定 OFF）を
/// ON にした steady-state 1 step のカウンタを固定する。
///
/// 机上導出（**Mac 実機未確認**）: 現行 11/7/7 の
/// うち forward の L1 gemm と relu は、OFF では各 1 回ずつ同期する
/// （`gemm_resident_rhs` の `download` と `relu` の `dispatch_sync`）。ON では
/// 両者を同一バッチへ積み同期 1 回へ合流するため、encode 総数は不変・
/// command_buffer／wait が各 -1 の **11 / 6 / 6** になる。実測で不一致なら
/// 期待値を実測へ合わせず原因を切り分けること（事後緩和禁止。
/// `docs/perf/logs/metal-train-forward-encodeonly-2113/RULE.txt`）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn mnist_scale_train_reuse_metal_batch_counters_forward_encode_only() {
    let _guard = serialize_diagnostic_counter_tests();
    let (encode_delta, command_buffer_delta, wait_delta) = measure_train_reuse_step_counters(true);
    println!(
        "[mnist_scale_train_reuse_metal_batch_counters_forward_encode_only] steady-state 1 step: \
         encode_delta={encode_delta} command_buffer_delta={command_buffer_delta} \
         wait_delta={wait_delta}（机上導出 11/6/6・OFF は 11/7/7）"
    );
    assert_eq!(encode_delta, 11, "encode 総数は合流でも不変のはず");
    assert_eq!(
        command_buffer_delta, 6,
        "L1 gemm と relu の合流で cb は 7→6 のはず（机上導出。Mac 実機未確認）"
    );
    assert_eq!(
        wait_delta, 6,
        "L1 gemm と relu の合流で wait は 7→6 のはず（机上導出。Mac 実機未確認）"
    );
}

/// `backward_device_param_store` 区間**限定**でカウンタ差分・壁時間を計測する診断テスト
/// （`docs/backend-metal-command-batching-design.md` §7.3）。既存
/// [`mnist_scale_train_reuse_metal_batch_counters`] が見る 1 step 全体（forward + backward + SGD update）ではなく、
/// `d_input`（`Op::LinearResident` の VJP のうち resident 化されていない側）が backward フェーズ単独に占める
/// 同期境界・壁時間を切り分けるため、`tape.backward_device_param_store` の呼び出し前後**だけ**でカウンタ・
/// `Instant` 計測を取る。forward と `step_device_param_store`（SGD update）は計測窓の外。
///
/// # 事前登録仮説
///
/// backward の VJP 評価順（ノード生成の逆順: `MseLoss` → `L2 LinearResident` → `L1 LinearResident`）と
/// `context.rs::encode`／`synchronize` の契約（`slots.open.is_none()` の時のみ新規コマンドバッファを生成し
/// `diag_command_buffers` を加算。`waitUntilCompleted` ごとに `diag_wait_until_completed` を加算）から、
/// 次のイベント列を導出する（`before` snapshot 直前の `loss.to_tensor().get(&[])` が forward 側のバッチを
/// flush・wait 済みのため、開始時点で `slots.open == None`）:
///
/// 1. `MseLoss` VJP（`run_mse_backward_f32`）の `dispatch_sync`: encode #1（新規 cb #1）→ synchronize（wait #1）
/// 2. L2 `d_weight`（encode-only。`d_input` より先に呼ばれる）: encode #2（新規 cb #2。開いたまま残る）
/// 3. L2 `d_input`（`gemm_resident_lhs`）: encode #3（cb #2 へ追加）→ synchronize（wait #2。L2 の `d_weight` と合流）
/// 4. L1 `d_weight`（encode-only）: encode #4（新規 cb #3。開いたまま残る）
/// 5. L1 `d_input`: encode #5（cb #3 へ追加）→ synchronize（wait #3。L1 の `d_weight` と合流）
///
/// 仮説は `encode_delta = 5`・`command_buffer_delta = 3`・`wait_delta = 3`（窓終了時点で open バッチが残らない）。
/// `MseLoss` の backward は呼び出し元 `crates/autodiff/src/grad.rs` のホスト即時アクセス契約により
/// 関数内で自ら 1 回 `ctx.synchronize()` するため、forward の encode-only 化（本窓の外）の影響を受けない。
///
/// この仮説は「backward 中の `materialize_fallible`（`pred_val`／`x_val`／ReLU マスク用 `out_value`）が
/// いずれも forward 時点でキャッシュ済みの値を返し、新規デバイス同期を伴わない」という机上の前提に基づく
/// 未検証のもので、実機実測での確認は `docs/backend-metal-command-batching-design.md` §7.4 の実測記入欄で行う
/// （Mac 実機セッションは #1691 へ引き継ぐ）。本テストは記録専用・non-gating で、仮説との不一致でも
/// assert では止めず乖離をログへ残す。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn mnist_scale_train_reuse_metal_backward_dinput_phase() {
    let _guard = serialize_diagnostic_counter_tests();
    let device = Device::Metal;
    let model = build_model();
    let (x_data, y_data) = mlp_data();

    let init_tape = fandhe_ai::tape_for(device).unwrap();
    let mut store = model.init_device_param_store(&init_tape).unwrap();
    let _ = init_tape.sync_device_param_store_to_host(&store).unwrap();
    drop(init_tape);

    let config = FacadeSgdConfig::new(LR);

    // 1 step 分（forward → backward〈計測対象〉→ SGD update）を実行し、
    // backward 区間限定の壁時間（秒）・カウンタ差分（encode/cb/wait）を
    // 返す。forward・update 自体は計測窓の外（`Instant` 計測は
    // backward_device_param_store 呼び出しの前後のみ）。
    let run_step_measure_backward =
        |store: &mut fandhe_ai::DeviceParamStore| -> (f64, usize, usize, usize) {
            let tape = fandhe_ai::tape_for(device).unwrap();
            let x = tape.var(&x_data);
            let y = tape.var(&y_data);
            let pred = model.forward_resident(&tape, &x, store).unwrap();
            let loss = MseLoss::new(Reduction::Mean).forward(&pred, &y).unwrap();
            let last_loss = loss
                .to_tensor()
                .get(&[])
                .expect("loss は shape [] スカラー");
            assert!(
                last_loss.is_finite(),
                "MEASURE_ERROR: step loss not finite: {last_loss}"
            );

            let before = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
                .expect("singleton MetalContext は実機で必ず取得できるはず");
            let t0 = Instant::now();
            let grads = tape.backward_device_param_store(&loss, store).unwrap();
            let backward_secs = t0.elapsed().as_secs_f64();
            let after = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot()
                .expect("singleton MetalContext は実機で必ず取得できるはず");

            tape.step_device_param_store(store, &grads, &config)
                .unwrap();

            (
                backward_secs,
                after.encode_calls - before.encode_calls,
                after.command_buffers - before.command_buffers,
                after.wait_until_completed - before.wait_until_completed,
            )
        };

    // steady-state 到達（`mnist_scale_train_reuse_metal_batch_counters`
    // と同じ考え方。プールのフリーリスト充足前は確保パスが混じり
    // カウンタ・時間が安定しない）。
    const WARMUP: usize = TRAIN_WARMUP;
    for _ in 0..WARMUP {
        run_step_measure_backward(&mut store);
    }

    let mut backward_secs = Vec::with_capacity(TRIALS);
    let mut encode_deltas = Vec::with_capacity(TRIALS);
    let mut command_buffer_deltas = Vec::with_capacity(TRIALS);
    let mut wait_deltas = Vec::with_capacity(TRIALS);
    for _ in 0..TRIALS {
        let (secs, encode_delta, command_buffer_delta, wait_delta) =
            run_step_measure_backward(&mut store);
        backward_secs.push(secs);
        encode_deltas.push(encode_delta);
        command_buffer_deltas.push(command_buffer_delta);
        wait_deltas.push(wait_delta);
    }

    let q = median_q1_q3(&backward_secs).expect("backward_secs の分位点計算に失敗した");

    println!(
        "[mnist_scale_train_reuse_metal_backward_dinput_phase] backward-only \
         median={:.6}ms q1={:.6}ms q3={:.6}ms (n={TRIALS}) \
         encode_deltas={encode_deltas:?} command_buffer_deltas={command_buffer_deltas:?} \
         wait_deltas={wait_deltas:?} — 事前登録仮説（#1562 codex-review 是正後・\
         #1563 で更新）: encode_delta=5（MseLoss VJP の dispatch_sync 1 回 + \
         d_input 2 回 + d_weight 2 回。不変）・command_buffer_delta=3（cb 生成は \
         MseLoss 1 + [d_weight(L2)+d_input(L2)合流] 1 + [d_weight(L1)+d_input(L1)\
         合流] 1。#1562 時点の 4 から 1 減る）・wait_delta=3（MseLoss 1 + \
         [d_weight(L2)+d_input(L2)合流] 1 + [d_weight(L1)+d_input(L1)合流] 1。\
         窓終了時点で open バッチが残らないため全て本窓内で wait 済み）。\
         record only, non-gating（`docs/backend-metal-command-batching-design.md` \
         §7.4）",
        q.median * 1e3,
        q.q1 * 1e3,
        q.q3 * 1e3,
    );

    for (i, ((&encode_delta, &command_buffer_delta), &wait_delta)) in encode_deltas
        .iter()
        .zip(command_buffer_deltas.iter())
        .zip(wait_deltas.iter())
        .enumerate()
    {
        if encode_delta != 5 || command_buffer_delta != 3 || wait_delta != 3 {
            println!(
                "[mnist_scale_train_reuse_metal_backward_dinput_phase] trial {i}: \
                 事前登録仮説から乖離（encode_delta={encode_delta} \
                 command_buffer_delta={command_buffer_delta} wait_delta={wait_delta}）。\
                 §7.3 記入時に原因を確認すること（record only のため assert では \
                 止めない）"
            );
        }
    }
}
