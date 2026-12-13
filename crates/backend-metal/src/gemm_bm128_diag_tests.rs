//! E8 実測: `tile::CANDIDATES[10]`（128×64・`bk=16`・2×2 simdgroup）の純カーネル時間
//! （GPU タイムスタンプ）を比較し、`tile::select` への組み込み可否を判定する診断テスト
//! （E7 `gemm_bk32_diag_tests.rs` と同型）。N ごとに 5 プロセス・5 回中央値で比較する。
//!
//! - A 系列: `CANDIDATES[0]`（構造上の直接対応）と `[3]`（参考）。N=1024/2048/4096。
//! - B 系列: `tile::select_for_verified_device` の本番選択構成。N=512 も含む。
//! - 判断: A 系列の勝敗は `select` を触る根拠にならない。組み込み判断は B 系列だけで行う
//!   （`docs/perf/metal-gemm-n4096-kernel-gap.md` §16）。
//! - 実行: `measure_one_phase_trial` がプロセスワイドの完了バッチ数を検証するため
//!   `--test-threads=1` で流す。`#[cfg(test)] pub(crate)` 項目へ到達するため
//!   `lib.rs` の兄弟モジュールに置く。
//! - メモリ: A 系列 N=4096 で約 5.4 GiB。N ごとに `keep_alive` を drop してピークを 1 N 分に抑える。
//! - gating: `kernel_gpu` の大小への `assert!` はしない（flaky 化防止）。fail-closed に検証するのは
//!   `resolved_cfg == cfg`（フォールバック反復を混入させない）と、trial 0 の出力が
//!   [`fandhe_ai_backend_cpu::parity::compare`] の複合判定に pass すること。
//!   タイル形状が違うと加算順序が変わるため bit 完全一致は要求しない。
//! - プロダクションコードは変えない（診断テストの追加のみ）。

use crate::context::MetalContext;
use crate::gemm::MetalGemm;
use crate::gemm_bk32_diag_tests::run_ab_pair;
use crate::gemm_reuse_phase_diag_tests::gen_square_ab;
use crate::tile::{self, TileConfig};
// `MTLDevice::maxThreadgroupMemoryLength`（`CANDIDATES[10]` の共有メモリ
// 事前フィルタに渡すデバイス上限取得。E7 と同じ import）。
use objc2_metal::MTLDevice;

/// [`bm128_kernel_gpu_ab_vs_candidate0`] が対象とするサイズ（Issue の
/// 主対象は 2048/4096。1024 は参考値として追加する）。
const SIZES_A: [usize; 3] = [1024, 2048, 4096];

/// [`bm128_kernel_gpu_ab_vs_production_select`] が対象とするサイズ
/// （`tile::select_for_verified_device` の実測帯域全体。512/1024 は非後退情報
/// として追加する）。
const SIZES_B: [usize; 4] = [512, 1024, 2048, 4096];

/// `MTLComputePipelineState::maxTotalThreadsPerThreadgroup` は構築後に
/// しか取得できないため、`gemm::MetalGemm::pipeline_for_tile` と同じ
/// Apple GPU 一般上限（1024）を事前検証に使う（E7 と同じ判断）。
const MAX_THREADS_PER_TG_ESTIMATE: u32 = 1024;

/// A 系列（Issue 受け入れ基準＋参考ペア）: `CANDIDATES[10]`（head）を
/// `CANDIDATES[0]`（(a) base。構造上の直接対応）・`CANDIDATES[3]`
/// （(b) base。イシュー文言突合用の参考）の 2 通りと N=1024/2048/4096
/// で比較する（#1325「タイル再利用率向上仮説」への直接回答。ファイル
/// 冒頭「A 系列単独では組み込み可否を判断できない」参照）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn bm128_kernel_gpu_ab_vs_candidate0() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

    let head_cfg = tile::CANDIDATES[10];
    let base_cfg_a = tile::CANDIDATES[0];
    let base_cfg_b = tile::CANDIDATES[3];

    let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
    for &cfg in &[head_cfg, base_cfg_a, base_cfg_b] {
        cfg.validate(MAX_THREADS_PER_TG_ESTIMATE, max_shared_mem_bytes)
            .unwrap_or_else(|e| {
                panic!(
                    "cfg={cfg:?} が共有メモリ／スレッド数事前フィルタで対象外 \
                     （TileConfig::validate 失敗: {e:?}）。本テストの前提が \
                     崩れるため中断する"
                )
            });
    }

    for n in SIZES_A {
        let (a, b) = gen_square_ab(0x1332_a000 ^ (n as u64), n);
        run_ab_pair(
            &ctx,
            &gemm,
            &a,
            &b,
            n,
            base_cfg_a,
            head_cfg,
            "cand10_vs_cand0",
        );
        run_ab_pair(
            &ctx,
            &gemm,
            &a,
            &b,
            n,
            base_cfg_b,
            head_cfg,
            "cand10_vs_cand3",
        );
    }
}

/// B 系列（結線判断に必須）: `CANDIDATES[10]`（head）vs
/// `tile::select_for_verified_device` の本番選択構成（base）を N=512/1024/2048/
/// 4096 で比較する（ファイル冒頭「A 系列単独では組み込み可否を判断
/// できない」参照。`select` のテーブルを変更する唯一の根拠）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn bm128_kernel_gpu_ab_vs_production_select() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

    let head_cfg = tile::CANDIDATES[10];
    let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
    head_cfg
        .validate(MAX_THREADS_PER_TG_ESTIMATE, max_shared_mem_bytes)
        .unwrap_or_else(|e| {
            panic!(
                "head_cfg={head_cfg:?} が共有メモリ／スレッド数事前フィルタで \
                 対象外（TileConfig::validate 失敗: {e:?}）。本テストの前提が \
                 崩れるため中断する"
            )
        });

    for n in SIZES_B {
        // `dispatch_auto` と同一の構成解決（E7 と同じ呼び出し方）。
        // 解決結果を `println!` で残し、docs 側での突合を容易にする。
        let base_cfg: TileConfig =
            tile::select_for_verified_device(n, n, n, ctx.verified_tile_table_device());
        println!("N={n} pair=production_select production_select_resolved={base_cfg:?}");

        let (a, b) = gen_square_ab(0x1332_b000 ^ (n as u64), n);
        run_ab_pair(
            &ctx,
            &gemm,
            &a,
            &b,
            n,
            base_cfg,
            head_cfg,
            "production_select",
        );
    }
}
