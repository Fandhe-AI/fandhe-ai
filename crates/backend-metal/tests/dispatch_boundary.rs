//! Metal `simdgroup_matrix` 経路の形状閾値（`fandhe_ai_tensor_core::dispatch::METAL_SIMDGROUP_MIN_DIM = 512`）の
//! 境界形状の実測再検証（TASK-11.2c）。
//!
//! 閾値（`crates/tensor-core/src/dispatch.rs`）は v1 PoC-8 の 256/512 の 2 点計測だけを根拠にした暫定値で、
//! `docs/dispatch-rules-design.md` §3.1・§3.2 が境界形状（384・640 等）の実測再検証を本ファイルへ委ねている。
//! `tests/gemm_auto_parity.rs` は閾値の上下 2 点＋境界 511/512 で「どちらの経路でも数値が正しい」ことを検証済みで、
//! 境界付近の TFLOPS 実測は本ファイルが担う。
//!
//! 1. [`boundary_shapes_tflops_record`]: `min(M,N,K)` が 256・384・448・512・576・640・768・1024 となる正方形状で
//!    `GemmVariant::Tiled` と `MetalGemm::dispatch_auto`（`simdgroup_matrix` 動的タイル選択経路）を `bench_harness::protocol::run`（warmup 20・計測 20）で計測し、
//!    `BenchReport::to_json` で出力する（`--nocapture` の結果を `docs/perf/dispatch-boundary-measurement.md`
//!    の記録テーブルへ転記する）。
//! 2. [`dispatch_backend_auto_matches_reference_at_boundary_shapes`]: 各境界形状で `dispatch_backend_auto` の出力が
//!    CPU 参照実装と複合判定（`fandhe_ai_backend_cpu::assert_parity`。REQ-2「相対誤差 1e-3 未満 または
//!    絶対誤差 1e-5 未満」）で一致することを記録する。判定式・閾値はここでローカル複製しない。
//!    `dispatch_backend_auto` は選んだカーネル種別を返さないため、`select_gemm_kernel` の期待経路との一致は
//!    検証できない（参考として `println!` するだけ）。分岐ロジック（純関数）は `tensor-core` 側が網羅する。
//!
//! - 実機前提: macOS 実機でのみコンパイル・実行する（`#![cfg(target_os = "macos")]`・`#[ignore]`）。構築失敗は
//!   `.expect` で顕在化させ、実機以外での silent green を許さない。
//! - 実測を記録するだけで閾値・許容誤差は変更しない（変更判断は `docs/perf/dispatch-boundary-measurement.md` の
//!   判定基準に従い別 PR。`.claude/rules/coding-rust.md`）。
//! - 転送時間は補正しない。`crates/backend-cuda/tests/dispatch_boundary.rs` は f32/f16 で転送バイト数が異なるため
//!   補正するが、本ファイルの `tiled`／`simdgroup_auto` 比較は両経路とも f32・同一バイト数で比の歪みは生じない。
//!   ただし合算計測（転送＋カーネル実行）のため、同じ加算項が分子・分母に乗って `auto/tiled` 比が 1.0 側へ寄る
//!   バイアスが残る（512 付近のクロスオーバーはこれを踏まえて解釈する）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use bench_harness::{BenchReport, MeasurementConfig};
use fandhe_ai_backend_cpu::parity::{assert_parity, matmul_reference_fma};
use fandhe_ai_backend_metal::{GemmVariant, MetalContext, MetalGemm};
use fandhe_ai_tensor_core::dispatch::{
    DType, GemmShape, METAL_SIMDGROUP_MIN_DIM, select_gemm_kernel,
};

/// `min(M,N,K)` の境界形状（正方形状。512 の前後に密に取り、クロス
/// オーバーの実測解像度を上げる。実装計画 §3「境界形状 256/384/448/512/
/// 576/640/768/1024」）。
const BOUNDARY_DIMS: [u32; 8] = [256, 384, 448, 512, 576, 640, 768, 1024];

/// `dim x dim x dim` の GEMM 1 回あたりの浮動小数点演算数（`2 * M * N * K`。
/// `tests/tensor_core_real_device.rs::tensor_core_tflops_record` と同じ
/// 換算式）。
fn flops(dim: u32) -> f64 {
    2.0 * (dim as f64).powi(3)
}

/// [`GemmVariant::Tiled`] と [`MetalGemm::dispatch_auto`]
/// （`simdgroup_matrix` 動的タイル選択）を同一形状・同一入力で計測し、
/// median TFLOPS・`BenchReport` の JSON を `println!` で出力する
/// （境界形状ごとに 1 行。`docs/perf/dispatch-boundary-measurement.md`
/// の実測テーブルへ転記する運用）。
///
/// `#[ignore]`: Metal 実機（Apple Silicon）依存。CI では実行しない。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。実測記録は docs/perf/dispatch-boundary-measurement.md"]
fn boundary_shapes_tflops_record() {
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");
    let config = MeasurementConfig::new(20, 20).expect("20/20 は TASK-8.1 の下限を満たす");

    for &dim in &BOUNDARY_DIMS {
        let (m, n, k) = (dim as usize, dim as usize, dim as usize);
        let mut rng = Xorshift64Star::new(0xDB00 + u64::from(dim));
        let a = rng.fill_vec(m * k);
        let b = rng.fill_vec(k * n);

        let tiled_measurement = bench_harness::run(&config, || {
            let _ = gemm
                .dispatch_variant(&ctx, GemmVariant::Tiled, &a, &b, m, n, k)
                .expect("GemmVariant::Tiled のディスパッチに失敗した");
        })
        .expect("tiled measurement must satisfy TASK-8.1 protocol");
        let tiled_tflops = (flops(dim) / tiled_measurement.median_secs) / 1e12;
        let tiled_report = BenchReport::from_measurement(
            format!("gemm_tiled_dim{dim}"),
            "metal",
            &tiled_measurement,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");
        println!(
            "dispatch_boundary_record dim={dim} path=tiled tflops={tiled_tflops:.3} report={}",
            tiled_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );

        let auto_measurement = bench_harness::run(&config, || {
            let _ = gemm
                .dispatch_auto(&ctx, &a, &b, m, n, k)
                .expect("dispatch_auto のディスパッチに失敗した");
        })
        .expect("dispatch_auto measurement must satisfy TASK-8.1 protocol");
        let auto_tflops = (flops(dim) / auto_measurement.median_secs) / 1e12;
        let auto_report = BenchReport::from_measurement(
            format!("gemm_dispatch_auto_dim{dim}"),
            "metal",
            &auto_measurement,
        )
        .expect("BenchReport::from_measurement must succeed for a protocol-conformant measurement");
        println!(
            "dispatch_boundary_record dim={dim} path=simdgroup_auto tflops={auto_tflops:.3} report={}",
            auto_report
                .to_json()
                .expect("BenchReport::to_json must succeed for a validated report")
        );

        // クロスオーバー比（実測後の閾値判定基準の素材。1.0 を超える
        // 地点が「simdgroup 経路が tiled を上回る境界」であり、これが
        // 現行閾値 METAL_SIMDGROUP_MIN_DIM=512 と一致するかを
        // docs/perf/dispatch-boundary-measurement.md 側で判定する）。
        println!(
            "dispatch_boundary_record dim={dim} simdgroup_auto_over_tiled={:.3}",
            auto_tflops / tiled_tflops
        );
    }
}

/// 境界形状ごとに `dispatch_backend_auto` の出力が CPU 参照実装と複合判定で一致することを検証・記録する。
///
/// 経路選択ロジック（純関数）は `tensor-core` 側の `#[cfg(test)]` が網羅済みのため、本テストは実機上の
/// 数値一致の統合確認に限定する（`tests/gemm_auto_parity.rs` と同方針）。`expected_kernel` は
/// `select_gemm_kernel` を独立に呼んだ参考記録で、実機が実際にその経路を選んだ証拠ではない
/// （`dispatch_backend_auto` はカーネル種別を返さない。本ファイル冒頭参照）。
///
/// `#[ignore]`: Metal 実機（Apple Silicon）依存。CI では実行しない。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。実測記録は docs/perf/dispatch-boundary-measurement.md"]
fn dispatch_backend_auto_matches_reference_at_boundary_shapes() {
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

    for &dim in &BOUNDARY_DIMS {
        let (m, n, k) = (dim as usize, dim as usize, dim as usize);
        let mut rng = Xorshift64Star::new(0xDB80 + u64::from(dim));
        let a = rng.fill_vec(m * k);
        let b = rng.fill_vec(k * n);

        // 決定表が返すはずの経路（実機の caps に依存。Apple7 未満の
        // デバイスでは常に Tiled へ倒れるため、期待値もそれに合わせて
        // 実機の caps から導出する。`METAL_SIMDGROUP_MIN_DIM` はここで
        // 変更しない）。`MetalGemm::dispatch_backend_auto` は選択した
        // カーネル種別を返さないため、この `expected_kernel` は参考記録
        // 用の独立計算値であり、実機が実際にこの経路を選んだことの検証
        // ではない（本ファイル冒頭コメント参照。PR レビュー
        // 指摘）。
        let shape = GemmShape::new(dim, dim, dim);
        let expected_kernel = select_gemm_kernel(&ctx.caps(), shape, DType::F32);

        let mut expected = vec![0.0f32; m * n];
        matmul_reference_fma(&a, &b, &mut expected, m, n, k)
            .expect("CPU 参照実装（matmul_reference_fma）の形状検証に失敗した");

        let actual = gemm
            .dispatch_backend_auto(&ctx, &a, &b, m, n, k)
            .expect("dispatch_backend_auto のディスパッチに失敗した");

        assert_parity(
            &format!("metal dispatch_backend_auto boundary dim={dim}"),
            &actual,
            &expected,
        );

        // `expected_kernel` は select_gemm_kernel を独立に呼んだ参考値
        // （route_verified=false）であり、実機上で実際に選ばれた経路との
        // 一致は本テストでは検証できない（上記コメント参照）。
        println!(
            "dispatch_boundary_route_record dim={dim} min_dim_threshold={METAL_SIMDGROUP_MIN_DIM} \
             expected_kernel={expected_kernel:?} route_verified=false result=parity_pass"
        );
    }
}
