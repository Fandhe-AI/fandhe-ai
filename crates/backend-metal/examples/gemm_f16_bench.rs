//! Metal f16 GEMM（`gemm_simdgroup_f16`）実測バイナリ。
//!
//! REQ-8 性能下限表「Metal f16 対 PyTorch MPS f16」（`docs/spec/archive/04-requirements.pre-behavior.md:183`）に対応する。
//! 計測コアは `bench-harness::protocol::run`（warmup 20 回以上・計測 20 回以上・中央値/Q1/Q3）で、
//! `crates/backend-metal/examples/gemm_bench.rs`（f32 4 段計測）と同じ計測コア・シードを再利用する。
//!
//! - 相対値の分母は `scripts/bench/gemm_bench_torch_mps_f16.py`（同一実機上で別プロセス計測する PyTorch MPS
//!   f16 ベースライン）。本バイナリは Rust 側の TFLOPS だけを出力する（REQ-8 v2「同一ハードウェア上の
//!   PyTorch とのみ比較」。実測記録は `docs/perf/metal-f16-vs-mps-f16.md` へ転記する）。
//! - 計測区間は PyTorch 側（`torch.matmul` + `torch.mps.synchronize()` のみ）と揃え、パディング・
//!   バッファ確保／アップロード・readback は計測ループの外で行う。入口は
//!   `MetalGemm::dispatch_f16_prepared_unverified`。`_unverified` suffix と精度未検証の理由は
//!   `crates/backend-metal/src/gemm.rs::MetalGemm::dispatch_f16_unverified` の doc を参照。
//! - `examples/` に置く理由・非 macOS stub の位置づけは `gemm_bench.rs` と同一（self-hosted runner を
//!   ベンチ実行で占有しない・Linux CI ではビルド検証のみ通す）。
//! - 出力行: 旧経路 `metal_f16_simdgroup_tflops=`（`gemm_simdgroup_f16`。回帰基線）と、新経路
//!   `gemm_simdgroup_tiled_f16` を `tile::select(m, n, k)` の `TileConfig` で計測する
//!   `metal_f16_tiled_tflops=`。`dispatch_f16_tiled_prepared_unverified` はデバイス上限超過等で
//!   サイレントにフォールバックしうるため、resolved `TileConfig` を `tile=` として併記する。
//!
//! 実行（macOS・Apple Silicon）。実行前に数値一致（`cpu_metal_f16_parity.rs`・
//! `cpu_metal_f16_tiled_parity.rs`・`gemm_f16_auto_parity.rs`）を確認することを推奨する。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-metal --example gemm_f16_bench --release
//! ```
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal --release -- --ignored --nocapture cpu_metal_f16_parity
//! cargo test -p fandhe-ai-backend-metal --release -- --ignored --nocapture cpu_metal_f16_tiled_parity
//! cargo test -p fandhe-ai-backend-metal --release -- --ignored --nocapture gemm_f16_auto_parity
//! ```

#[cfg(target_os = "macos")]
mod macos_impl {
    use bench_harness::rng::Xorshift64Star;
    use bench_harness::{MeasurementConfig, run as bench_run};
    use fandhe_ai_backend_metal::pad::{pad_matrix_f16, pad8};
    use fandhe_ai_backend_metal::tile::{self, TileConfig};
    use fandhe_ai_backend_metal::{MetalContext, MetalGemm, MetalHalfBuffer};
    use half::f16;

    /// 決定的シード（`gemm_bench.rs::SEED` と同一値。PoC-v2 系・既存 bench
    /// と同じ入力分布に揃える。実装計画 §3.3）。
    const SEED: u64 = 0xC0FFEE;

    fn tflops(m: usize, n: usize, k: usize, median_secs: f64) -> f64 {
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        flops / median_secs / 1e12
    }

    /// 中央値・Q1・Q3（秒）を TFLOPS へ変換した 3 つ組。`docs/performance-targets.md` §4 が Q1/Q3 の
    /// 記録を必須とする（REQ-8）ため `Measurement` の 3 フィールドすべてを保持する（`gemm_f32_prepared_bench.rs::
    /// TflopsQuartiles` と同型・独立定義）。時間が短いほど TFLOPS が高く大小関係が反転するため、
    /// `q1` は `q3_secs` から、`q3` は `q1_secs` から算出して TFLOPS 側も昇順（q1 <= median <= q3）を保つ。
    struct TflopsQuartiles {
        median: f64,
        q1: f64,
        q3: f64,
    }

    /// `m×n×k` の f16 GEMM（`MetalGemm::dispatch_f16_prepared_unverified`）を計測し、中央値・Q1・Q3 の
    /// TFLOPS を返す。計測対象はディスパッチ（エンコード＋完了待ち）だけで、パディング・バッファ確保／
    /// アップロード・readback は計測ループの外に置く（PyTorch 側と同じ同期境界）。
    fn measure(
        gemm: &MetalGemm,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
        config: &MeasurementConfig,
    ) -> TflopsQuartiles {
        let mut rng = Xorshift64Star::new(SEED);
        let a: Vec<f16> = rng.fill_vec_f16(m * k);
        let b: Vec<f16> = rng.fill_vec_f16(k * n);

        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        let a_padded = pad_matrix_f16(&a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix_f16(&b, k, n, k_eff, n_eff);

        let a_buf = MetalHalfBuffer::new_with_data(ctx, &a_padded)
            .expect("A バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");
        let b_buf = MetalHalfBuffer::new_with_data(ctx, &b_padded)
            .expect("B バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");
        let c_buf = MetalHalfBuffer::new_zeroed(ctx, m_eff * n_eff)
            .expect("C バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");

        let measurement = bench_run(config, || {
            gemm.dispatch_f16_prepared_unverified(ctx, &a_buf, &b_buf, &c_buf, m_eff, n_eff, k_eff)
                .expect("Metal f16 GEMM ディスパッチに失敗した（実機でのみ実行する前提）");
        })
        .expect("MeasurementConfig::default は下限（20/20）を満たすため失敗しない");

        // TFLOPS の Q1/Q3 は時間の Q3/Q1 から算出する（`TflopsQuartiles` の doc 参照）。
        TflopsQuartiles {
            median: tflops(m, n, k, measurement.median_secs),
            q1: tflops(m, n, k, measurement.q3_secs),
            q3: tflops(m, n, k, measurement.q1_secs),
        }
    }

    /// `m×n×k` の f16 GEMM をタイル化後経路
    /// （`MetalGemm::dispatch_f16_tiled_prepared_unverified`）で計測し、
    /// 中央値 TFLOPS と実際に採用された `TileConfig`（resolved。
    /// フォールバック透明性）を返す（イシュー #799）。`measure`（非タイル
    /// 経路）と同一の計測境界（パディング・バッファ確保／アップロードは
    /// 計測ループの外・計測対象はディスパッチのみ）・同一 `SEED`・同一
    /// 入力分布を用いる（新旧経路を同一条件で比較するため）。`cfg` は
    /// `tile::select(m, n, k)`（本番ディスパッチ `dispatch_auto` と同じ
    /// 選択関数。`tile.rs::select` ドキュメントコメント参照）が選ぶ。
    fn measure_tiled(
        gemm: &MetalGemm,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
        config: &MeasurementConfig,
    ) -> (TflopsQuartiles, TileConfig) {
        let mut rng = Xorshift64Star::new(SEED);
        let a: Vec<f16> = rng.fill_vec_f16(m * k);
        let b: Vec<f16> = rng.fill_vec_f16(k * n);

        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        let a_padded = pad_matrix_f16(&a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix_f16(&b, k, n, k_eff, n_eff);

        let a_buf = MetalHalfBuffer::new_with_data(ctx, &a_padded)
            .expect("A バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");
        let b_buf = MetalHalfBuffer::new_with_data(ctx, &b_padded)
            .expect("B バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");
        let c_buf = MetalHalfBuffer::new_zeroed(ctx, m_eff * n_eff)
            .expect("C バッファ確保（計測外の事前準備）に失敗した（実機でのみ実行する前提）");

        let cfg = tile::select_for_device(m, n, k, ctx.verified_m4_max_gpu_core_count());
        // ループの外で一度 `dispatch_f16_tiled_prepared_unverified` を呼び、resolved 構成の取得と
        // `MetalGemm::tiled_f16_cache`（`pipeline_for_tile_f16`）のウォームアップを行う。
        // 計測ループ内の同呼び出しにはキャッシュ照会 1 回分が残り、事前構築済みパイプラインを使う旧経路
        // `dispatch_f16_prepared_unverified` とは計測区間が非対称になる（フルディスパッチに比べ無視できる
        // 大きさと見込むが未検証）。対称にするには呼び出し前にパイプライン確定済みの入口が要る
        // （将来の改善候補・フォローアップ Issue で追跡）。
        let resolved = gemm
            .dispatch_f16_tiled_prepared_unverified(
                ctx, &a_buf, &b_buf, &c_buf, m_eff, n_eff, k_eff, cfg,
            )
            .expect(
                "Metal f16 タイル化 GEMM ディスパッチ（resolved 構成取得用の事前 1 回）に失敗した",
            );

        let measurement = bench_run(config, || {
            gemm.dispatch_f16_tiled_prepared_unverified(
                ctx, &a_buf, &b_buf, &c_buf, m_eff, n_eff, k_eff, cfg,
            )
            .expect("Metal f16 タイル化 GEMM ディスパッチに失敗した（実機でのみ実行する前提）");
        })
        .expect("MeasurementConfig::default は下限（20/20）を満たすため失敗しない");

        (
            TflopsQuartiles {
                median: tflops(m, n, k, measurement.median_secs),
                q1: tflops(m, n, k, measurement.q3_secs),
                q3: tflops(m, n, k, measurement.q1_secs),
            },
            resolved,
        )
    }

    pub fn main() {
        let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した（f16 含む）");

        // REQ-8 の主指標は 2048/4096（512 は起動オーバーヘッド支配のため
        // 参考値。PoC-v2-4 先例。実装計画 §3.3）。
        for size in [512usize, 1024, 2048, 4096] {
            let config = MeasurementConfig::default();
            let q = measure(&gemm, &ctx, size, size, size, &config);
            println!(
                "size={size} metal_f16_simdgroup_tflops={:.4} q1_tflops={:.4} q3_tflops={:.4}",
                q.median, q.q1, q.q3
            );

            // タイル化後経路（イシュー #799）。旧経路行と並記し、
            // 対 MPS f16 比・改善幅を同一プロセス内で突合できるようにする。
            let (q_tiled, resolved) = measure_tiled(&gemm, &ctx, size, size, size, &config);
            println!(
                "size={size} metal_f16_tiled_tflops={:.4} q1_tflops={:.4} q3_tflops={:.4} \
                 tile={}x{}x{}_wm{}_wn{}_staged{}",
                q_tiled.median,
                q_tiled.q1,
                q_tiled.q3,
                resolved.bm,
                resolved.bn,
                resolved.bk,
                resolved.wm,
                resolved.wn,
                resolved.staged,
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn main() {
    macos_impl::main();
}

/// 非 macOS 環境向け stub（`gemm_bench.rs` と同じ位置づけ。`objc2` 系は
/// `cfg(target_os = "macos")` 限定のため本クレートの GEMM 実装自体が
/// コンパイル対象外になる。Linux CI の `cargo build --workspace --all-targets`／
/// `cargo clippy --all-targets` をこの example も含めて通すための最小 main）。
#[cfg(not(target_os = "macos"))]
fn main() {
    println!(
        "backend-metal gemm_f16_bench example requires macOS (Apple Silicon). \
         run it on macOS hardware: cargo run -p fandhe-ai-backend-metal --example gemm_f16_bench --release"
    );
}
