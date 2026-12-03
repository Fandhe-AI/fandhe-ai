//! `CudaGemmAuto::run_f16` の `MatrixUnit` 分岐（mma 優先）の切替前後比較ベンチ。
//!
//! `docs/dispatch-rules-design.md` §5.6 の「切替前後を同一プロトコル・5 回計測中央値で
//! 比較し、後退時は結線しない」に対応する。H2D／カーネル起動／D2H を含む auto 経路を
//! 丸ごと計測する（GPU 実行のみの `gemm_mma_bench.rs::measure_mma_f16` とは別）。
//!
//! mma 優先は本番有効（`gemm_auto::MMA_PRIORITY_PRODUCTION_ENABLED = true`）。HEAD が
//! after、同定数を一時的に `false` にしたコピーが base（実測値は
//! `docs/perf/cuda-gemm-auto-f16-mma-switch.md`）。
//!
//! 「5 回計測中央値」は独立した 5 回のプロセス起動それぞれの値を指す。本バイナリは
//! 起動ごとに各形状 1 回だけ `measure_auto_f16_once`（warmup 20・計測 20）を実行し、
//! `size=<N> auto_f16_tflops=<value>` を 1 行ずつ出力して終了する。5 回起動と中央値の
//! 集約は `scripts/bench/run_gemm_auto_f16_mma_switch_bench.sh` が担う。
//!
//! `examples/` に置くのは通常の `cargo test`／CI では実行されずビルド検証のみが走るようにするため
//! （self-hosted runner をベンチ実行で占有しない。`.claude/rules/ci.md`）。
//!
//! ## 実行手順
//!
//! ```sh
//! # 単発（デバッグ用。5 回計測中央値の対象外）:
//! cargo run -p fandhe-ai-backend-cuda --example gemm_auto_f16_mma_switch_bench --release
//!
//! # 独立 5 回起動・run-median 集約（正式な計測プロトコル）:
//! bash scripts/bench/run_gemm_auto_f16_mma_switch_bench.sh
//! ```
//!
//! CUDA 非搭載環境・`CudaGemmAuto::new` 失敗環境では理由を表示して終了する。

use bench_harness::rng::Xorshift64Star;
use bench_harness::{MeasurementConfig, run as bench_run};
use fandhe_ai_backend_cuda::{CudaDevice, CudaError, CudaGemmAuto};
use half::f16;

/// 決定的シード（`gemm_mma_bench.rs`・`backend-metal/examples/gemm_bench.rs`
/// と同一値。過去 PoC・他バックエンドベンチと同じ入力分布に揃える）。
const SEED: u64 = 0xC0FFEE;

fn tflops(size: usize, median_secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / median_secs / 1e12
}

/// `CudaGemmAuto::run_f16` を転送込み（H2D + カーネル起動 + D2H）で 1 回分
/// 計測する（`bench_run` 1 呼び出し＝ウォームアップ 20 回・計測 20 回で
/// 求めた中央値 1 個）。base（結線前）／after（`MMA_PRIORITY_PRODUCTION_
/// ENABLED` を一時的に `true` にしたワークツリー）のどちらでビルドしても
/// 同じ計測境界になる（`run_f16` のシグネチャ・呼び出し規約は変わらない
/// ため）。独立 5 回計測は本関数をプロセスごとに 1 回だけ呼ぶ形（外側の
/// `run_gemm_auto_f16_mma_switch_bench.sh` によるプロセス分離）で担う。
fn measure_auto_f16_once(auto: &CudaGemmAuto, size: usize, config: &MeasurementConfig) -> f64 {
    let mut rng = Xorshift64Star::new(SEED);
    let a: Vec<f16> = rng.fill_vec_f16(size * size);
    let b: Vec<f16> = rng.fill_vec_f16(size * size);

    let measurement = bench_run(config, || {
        auto.run_f16(&a, &b, size as u32, size as u32, size as u32)
            .expect("CudaGemmAuto::run_f16 must succeed on CUDA-equipped runner");
    })
    .expect("MeasurementConfig::default satisfies the 20/20 lower bound");
    tflops(size, measurement.median_secs)
}

fn main() {
    let device = match CudaDevice::new(0) {
        Ok(dev) => dev,
        Err(CudaError::DriverUnavailable { detail }) => {
            println!(
                "backend-cuda gemm_auto_f16_mma_switch_bench: CUDA driver unavailable \
                 ({detail}); skipping."
            );
            return;
        }
        Err(other) => {
            println!(
                "backend-cuda gemm_auto_f16_mma_switch_bench: CudaDevice::new failed \
                 ({other}); skipping."
            );
            return;
        }
    };

    let auto = match CudaGemmAuto::new(&device) {
        Ok(a) => a,
        Err(e) => {
            println!(
                "backend-cuda gemm_auto_f16_mma_switch_bench: CudaGemmAuto::new failed \
                 ({e}); skipping."
            );
            return;
        }
    };

    println!(
        "NOTE: auto_f16_tflops は H2D/D2H・カーネル起動を含む転送込み計測 \
         （CudaGemmAuto::run_f16 の実利用経路そのもの）をこのプロセス内で \
         各形状 1 回だけ実行した値（独立 5 回起動・run-median の集約は \
         scripts/bench/run_gemm_auto_f16_mma_switch_bench.sh が担う）。 \
         after（HEAD。既定 true = mma 優先。#1191 で本番有効化済み）／ \
         base（同定数を一時的に false へ書き換えたノード側コピー = \
         wmma 優先）で個別にビルド・実行し、出力を docs/perf/ \
         cuda-gemm-auto-f16-mma-switch.md の表へ手動転記して比較した \
         記録が同ドキュメントに残っている。"
    );

    for size in [512usize, 1024, 2048, 4096] {
        let config = MeasurementConfig::default();
        let value = measure_auto_f16_once(&auto, size, &config);
        println!("size={size} auto_f16_tflops={value:.4}");
    }
}
