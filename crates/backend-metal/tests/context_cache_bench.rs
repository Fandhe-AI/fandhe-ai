//! `crate::context_cache`（プロセス内コンテキスト／カーネルスイートキャッシュ）の実機ベンチ・回帰テスト。
//!
//! `MetalBackendOps` の各演算メソッドは `MetalContext`／`MetalGemm` 等を都度構築せず `context_cache` 経由の
//! プロセス内キャッシュから取得する（約 5 ms・N 非依存の固定オーバーヘッドの除去）。本ファイルは
//! 「2 回目以降の `MetalBackendOps::gemm` 呼び出しが初回（cold）より速い」ことを cold/warm 計測で記録する
//! （CUDA 側 `crates/facade/tests/tape_cuda_cache_bench.rs` と同じ「実機必須・5 回計測中央値・タイミング値は
//! record only（hard assert しない）」方針。`.claude/rules/coding-rust.md`）。
//!
//! - 置き場所: 検証対象が `backend-metal` 内部の `context_cache` で、`MetalBackendOps` を直接使えば facade を
//!   経由する必要がないため、facade 側ではなく本クレート直下に置く。
//! - cold は 1 回しか観測できない: `context_cache` は `static + OnceLock` のプロセスワイドシングルトンで、
//!   同一テストバイナリ内で cold を再現できない。cold は 1 回だけ計測し、warm はその後の `WARM_TRIALS` 回を
//!   計測する非対称な設計とする。
//! - `--test-threads=1` が必須: `gemm_second_call_avoids_reconstruction_cost` は「プロセス内で最初の
//!   `MetalBackendOps::gemm` 呼び出し」を cold とする前提で、`gemm_repeated_calls_are_deterministic_via_cache`
//!   と並列実行されるとどちらが先に Metal 経路へ触れるか不定になり cold の計測値が汚染される。直列化するか
//!   `-- --ignored gemm_second_call_avoids_reconstruction_cost` のように単独指定する。
//!
//! macOS 実機（Apple Silicon）でのみコンパイル・実行する（`backend_ops_real_device.rs` と同方針）。
//!
//! Linux CI での型検査:
//!
//! ```sh
//! cargo check -p fandhe-ai-backend-metal --tests --target aarch64-apple-darwin
//! ```
//!
//! 実行コマンド（Apple Silicon 実機。`--release` 推奨）:
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal --test context_cache_bench -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(target_os = "macos")]

use std::time::Instant;

use bench_harness::median_q1_q3;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

/// 5 回計測中央値方針（`.claude/rules/coding-rust.md`）。
const WARM_TRIALS: usize = 5;

fn sample_tensor() -> Tensor<f32> {
    // 小さめの正方行列。本ベンチの主目的は GEMM 自体のスループットでは
    // なく「演算メソッド呼び出し」の cold/warm 差であるため、形状は
    // カーネル起動が成立する最小限に留める（CUDA 側ベンチと同じ判断）。
    Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("sample tensor: shape 一致")
}

/// 1 回分の `MetalBackendOps::gemm` 呼び出しを計測する。
fn measure_gemm_call(ops: &MetalBackendOps) -> f64 {
    let a = sample_tensor();
    let b = sample_tensor();
    let t = Instant::now();
    let _out = ops
        .gemm(&a, &b)
        .expect("Metal 実機（本ベンチは #[ignore] 実機専用）では成功するはず");
    t.elapsed().as_secs_f64()
}

/// 受け入れ条件 1: 2 回目以降の `MetalBackendOps::gemm` 呼び出しが
/// `MetalContext`／`MetalGemm` の構築コスト（デバイス取得・MSL コンパイル）
/// を支払わないことを cold（プロセス最初の呼び出し）対 warm（5 回計測
/// 中央値）の方向性（`warm_median < cold`）で記録する。
///
/// 絶対閾値でのアサーションは行わない（本ファイル冒頭コメント「record
/// only」方針）。CI（Linux・ホステッドランナー）では実行されない
/// （`#[ignore]`）。
#[test]
#[ignore = "Metal 実機必須。イシュー #930 受け入れ条件 1（cold/warm 固定オーバーヘッド比較）"]
fn gemm_second_call_avoids_reconstruction_cost() {
    let ops = MetalBackendOps::new();

    // cold: プロセス内でこの呼び出しが最初の `MetalBackendOps::gemm`
    // 呼び出しであることが本テストの前提（本ファイル冒頭コメント「cold を
    // プロセス内で 1 回しか観測できないことについて」参照）。同一テスト
    // バイナリ内の他テストが先に Metal 経路を触っていると cold 側の値が
    // 汚染されるため、本テストは他の Metal 実機テストと同時実行しない
    // ことを前提とする（`cargo test -- --ignored --test-threads=1` 等）。
    let cold_secs = measure_gemm_call(&ops);

    let mut warm_samples = Vec::with_capacity(WARM_TRIALS);
    for _ in 0..WARM_TRIALS {
        warm_samples.push(measure_gemm_call(&ops));
    }
    let warm_q = median_q1_q3(&warm_samples)
        .expect("WARM_TRIALS 個の non-NaN warm サンプルは quartiles を持つはず");

    println!(
        "[context_cache_bench] cold_s={cold_secs:.6} \
         warm_median_s={:.6} (q1={:.6}, q3={:.6}) \
         speedup_x={:.2} warm_faster={} \
         — record only, non-gating（本ファイル冒頭コメント参照）",
        warm_q.median,
        warm_q.q1,
        warm_q.q3,
        cold_secs / warm_q.median.max(f64::EPSILON),
        warm_q.median < cold_secs,
    );
}

/// キャッシュヒット経路の数値同一性回帰: 連続 2 回の `MetalBackendOps::gemm`
/// が同一結果を返す（`context_cache` 経由でも既存カーネル・許容誤差・
/// 境界検査には一切触れていないことの直接検証。REQ-2 複合判定ではなく
/// 「同一プロセス内で厳密に同じ入力を 2 回投げたら厳密に同じ出力になる」
/// という決定的性質を確認する。CUDA 側 parity テストとは目的が異なる
/// ため許容誤差は使わず `assert_eq!` で厳密一致を要求する）。
#[test]
#[ignore = "Metal 実機依存。CI では実行しない"]
fn gemm_repeated_calls_are_deterministic_via_cache() {
    let ops = MetalBackendOps::new();
    let a = sample_tensor();
    let b = sample_tensor();

    let first = ops.gemm(&a, &b).expect("1 回目の gemm は成功するはず");
    let second = ops
        .gemm(&a, &b)
        .expect("2 回目の gemm（キャッシュヒット経路）も成功するはず");

    assert_eq!(
        first.as_slice(),
        second.as_slice(),
        "context_cache 経由でも同一入力に対する gemm 出力は厳密に一致するはず"
    );
}
