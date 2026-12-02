//! GEMM ピークメモリ計測を駆動する CLI。
//!
//! `bench_harness::peak_memory::run_peak_memory` を呼び、
//! [`bench_harness::peak_memory::PeakMemoryReport`] を JSON として標準出力
//! （または `--out` 指定先）へ書き出す。REQ-14 の代表ワークロード（M=N=K=4096, f32）は
//! 既定値のみで到達できる（`--backend` のみ必須）。
//! `Makefile` の `peak-memory-bench` ターゲットから同じコマンドで再現できる。
//!
//! 引数パース・出力経路はライブラリ側（`peak_memory.rs`）に実装し、本バイナリは `main()` のみの
//! 薄いラッパーとする。本バイナリは `TrackingAllocator` を常時 `#[global_allocator]` 宣言する
//! ため、`#[test]` を持たせると全テストが単一アロケータのカウンタを共有して干渉する
//! （`bench_harness::alloc_tracker` モジュール冒頭「スレッド安全性」参照）。
//! 引数パース・出力経路のテストは `cargo test --lib`、実測依存のテストは
//! `tests/alloc_tracker_serial.rs` に置く。

use bench_harness::alloc_tracker::TrackingAllocator;
use bench_harness::peak_memory::{
    PeakMemoryConfig, emit_peak_memory_report, parse_peak_memory_cli_args, run_peak_memory,
};
use std::process::ExitCode;

/// 本バイナリ限定で `TrackingAllocator` をプロセスの `#[global_allocator]` として有効化する
/// （`bench_harness::alloc_tracker` モジュール冒頭「適用範囲」参照）。`peak_memory::
/// run_cpu_trial` が呼ぶ `alloc_tracker::reset_peak`／`peak_since_reset_bytes` は、
/// この宣言があるバイナリでのみ `Some` を返す。ライブラリクレート側では宣言しないため、
/// 本クレートを `dev-dependencies` として参照する他クレートのテストバイナリには影響しない。
#[global_allocator]
static GLOBAL_ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_peak_memory_cli_args(&raw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("引数エラー: {e}");
            eprintln!(
                "使用法: peak_memory_bench --backend <cpu|cuda|metal> [--size N] [--trials N] \
                 [--out path.json]"
            );
            return ExitCode::from(2);
        }
    };

    let config = match PeakMemoryConfig::new(args.backend, args.size, args.trials) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("設定エラー: {e}");
            return ExitCode::FAILURE;
        }
    };

    let report = match run_peak_memory(&config) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("計測失敗: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = emit_peak_memory_report(&report, args.out.as_deref()) {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

// 本バイナリは意図的に `#[cfg(test)] mod tests` を持たない（モジュール冒頭
// doc comment 参照）。引数パース・出力経路のテストは
// `bench_harness::peak_memory::tests`、`TrackingAllocator` 実測依存のテストは
// `tests/alloc_tracker_serial.rs` を参照。
