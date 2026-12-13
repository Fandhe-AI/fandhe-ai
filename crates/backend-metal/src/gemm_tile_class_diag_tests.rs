//! E6 タイルクラス分割（`tile::TileClassMode`）の 2 クラス経路（`Split`）と現行経路（`Legacy`）の
//! N=1024/2048/4096 純カーネル時間（GPU タイムスタンプの `kernel_gpu` 変種）を、候補 0/4/5/8
//! （`tile::CANDIDATES`）で M4 Max 上 5 回計測し、本番結線可否を判定する診断テスト。
//!
//! # AC 形状での構造的縮退
//!
//! 候補 0/4/5/8 は `staged: true` で、N=1024/2048/4096 は `bm`/`bn`/`bk` の倍数のため
//! `tile::tile_class_plan` は interior＝grid 全体・端ストリップ空を返し、`Split` は
//! 「Interior クラス（direct-load 強制）を grid 全体へ適用した 1 dispatch＋領域ガード」へ縮退する
//! （`TILE_CLASS_EDGE_DISPATCH_COUNT`／`TILE_CLASS_INTERIOR_DISPATCH_COUNT` の増分で可観測）。
//!
//! 実測は候補 0/4/8 で Split が速く候補 5 のみ遅かったが、候補 0/4/8 の Legacy 自体が本番選択構成より
//! 約 7〜8 倍遅く、direct-load がその非効率を緩和しただけと考えられる（機構レベルの検証は未実施）。
//! Split・Legacy とも本番選択構成には及ばず、本番結線の根拠にならない
//! （`docs/perf/metal-gemm-n4096-kernel-gap.md` §12。採否の最終判断は §12.4）。
//! 「現行経路」は本番選択構成ではなく **同一候補の `TileClassMode::Legacy`（1 dispatch）** を指す。
//!
//! # 配置・実行・gating
//!
//! 非公開 API（`MetalGemm::new_with_tile_class`・`tile_class_mode`・`gemm_reuse_phase_diag_tests` の
//! ヘルパ・`tile::{CANDIDATES, TileClassMode, tile_class_plan}`）へ到達するため `lib.rs` の兄弟モジュール。
//! 実行は必ず `--test-threads=1`。N=4096・2 arm 同時保持のキープアライブは約 5.4 GiB で、
//! 候補ごとのループスコープで drop してピークを 1 候補分に抑える。
//! `kernel_gpu` の大小への `assert!` はせず、次だけ fail-closed に検証する: `resolved_cfg == cfg`
//! （フォールバック非経由）・`TILE_CLASS_SPLIT_FALLBACK_COUNT` の増分 0・head 側 trial 0 の出力が
//! base 側と bit 完全一致（同一入力 `gen_square_ab(seed ^ n)`）。本ファイルは `tile.rs`／
//! `shaders/gemm.metal` を変更しない。

use crate::context::MetalContext;
use crate::gemm::MetalGemm;
use crate::gemm_reuse_phase_diag_tests::{
    MEASURED_TRIALS, WARMUP_TRIALS, gen_square_ab, measure_one_phase_trial, median_of,
};
use crate::tile::{self, TileClassMode};
// `MTLDevice::maxThreadgroupMemoryLength`（候補ごとの共有メモリ事前
// フィルタに渡すデバイス上限取得。`gemm_coop_load_diag_tests.rs` と同じ
// import）。
use objc2_metal::MTLDevice;

/// [`tile_class_kernel_gpu_ab_production_sizes`] が対象とするサイズ
/// （`docs/perf/metal-gemm-reuse-phase-1277` の Phase 2 分母表と同一。
/// `gemm_coop_load_diag_tests::SIZES` と同一値）。
const SIZES: [usize; 3] = [1024, 2048, 4096];

/// 対象とする `tile::CANDIDATES` の添字（ファイル冒頭
/// 「AC 形状での構造的縮退」参照。候補ラベルは `cand<index>`）。
const CANDIDATE_INDICES: [usize; 4] = [0, 4, 5, 8];

/// `MTLComputePipelineState::maxTotalThreadsPerThreadgroup` は構築後にしか
/// 取得できないため、`gemm::MetalGemm::pipeline_for_tile` と同じ Apple GPU
/// 一般上限（1024）を事前検証に使う（`gemm.rs::pipeline_for_tile` ドキュ
/// メンテーションコメント参照）。
const MAX_THREADS_PER_TG_ESTIMATE: u32 = 1024;

/// AC-(a): N=1024/2048/4096 × 候補 0/4/5/8 で base（`TileClassMode::
/// Legacy`）/head（`TileClassMode::Split`）の `kernel_gpu`（GPU タイム
/// スタンプによる純カーネル専有時間）を trial ごとに交互（開始オフセット
/// 回転）で計測し、5 プロセス起動の 1 回分として中央値・
/// `split_over_legacy_kernel_gpu` 比を出力する（複数プロセス起動・集計は
/// `docs/perf/metal-gemm-n4096-kernel-gap.md` §12 の手順書側で行う）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tile_class_kernel_gpu_ab_production_sizes() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");

    let base_gemm = MetalGemm::new_with_tile_class(&ctx, TileClassMode::Legacy)
        .expect("base（Legacy）GEMM パイプラインの構築に失敗した");
    let head_gemm = MetalGemm::new_with_tile_class(&ctx, TileClassMode::Split)
        .expect("head（Split）GEMM パイプラインの構築に失敗した");
    assert_eq!(base_gemm.tile_class_mode(), TileClassMode::Legacy);
    assert_eq!(head_gemm.tile_class_mode(), TileClassMode::Split);

    let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;

    for n in SIZES {
        // 候補ごとの共有メモリ事前フィルタ（`pipeline_for_tile` が
        // フォールバックする候補を当該 N・当該デバイスでは対象外とする。
        // `gemm_coop_load_diag_tests.rs` と同じ設計）。
        let active_indices: Vec<usize> = CANDIDATE_INDICES
            .iter()
            .copied()
            .filter(|&i| {
                tile::CANDIDATES[i]
                    .validate(MAX_THREADS_PER_TG_ESTIMATE, max_shared_mem_bytes)
                    .is_ok()
            })
            .collect();
        for &i in &CANDIDATE_INDICES {
            if !active_indices.contains(&i) {
                println!(
                    "N={n}: cand{i} は共有メモリ／スレッド数事前フィルタで対象外\
                     （TileConfig::validate 失敗）"
                );
            }
        }
        if active_indices.is_empty() {
            println!("N={n}: 対象候補が全て事前フィルタで除外されたためスキップ");
            continue;
        }

        let (a, b) = gen_square_ab(0x1328_a000 ^ (n as u64), n);

        // 候補ごとの keep_alive（候補ごとのスコープで drop することで
        // ピークメモリを 1 候補分に抑える。ファイル冒頭「メモリ使用量」
        // 参照）。
        for &idx in &active_indices {
            let cfg = tile::CANDIDATES[idx];

            // AC 形状では Split が「Interior 1 回 dispatch」へ縮退する
            // ことをここで確認する（ファイル冒頭「AC 形状での構造的
            // 縮退」参照）。空振り検知のため、計測開始前に increment 前
            // カウンタを記録する。
            let interior_before = crate::gemm::TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
            let edge_before = crate::gemm::TILE_CLASS_EDGE_DISPATCH_COUNT.with(|c| c.get());
            let fallback_before = crate::gemm::TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());

            let mut keep_alive_base: Vec<Vec<f32>> =
                Vec::with_capacity(WARMUP_TRIALS + MEASURED_TRIALS);
            let mut keep_alive_head: Vec<Vec<f32>> =
                Vec::with_capacity(WARMUP_TRIALS + MEASURED_TRIALS);

            // warmup: 各 arm の初回 MSL パイプライン構築コストを吸収する。
            for _ in 0..WARMUP_TRIALS {
                let _ =
                    measure_one_phase_trial(&ctx, &base_gemm, &a, &b, n, cfg, &mut keep_alive_base);
                let _ =
                    measure_one_phase_trial(&ctx, &head_gemm, &a, &b, n, cfg, &mut keep_alive_head);
            }

            let mut kernel_gpu_base: Vec<f64> = Vec::with_capacity(MEASURED_TRIALS);
            let mut kernel_gpu_head: Vec<f64> = Vec::with_capacity(MEASURED_TRIALS);
            let mut first_output_base: Option<Vec<f32>> = None;
            let mut first_output_head: Option<Vec<f32>> = None;

            for trial in 0..MEASURED_TRIALS {
                // trial index による開始オフセット回転（order-bias 相殺。
                // `num_active` ではなく 2 arm 間の交互のみだが、`offset`
                // で base/head どちらを先に計測するかを反転させる）。
                let base_first = trial % 2 == 0;
                let (sample_base, sample_head) = if base_first {
                    let sb = measure_one_phase_trial(
                        &ctx,
                        &base_gemm,
                        &a,
                        &b,
                        n,
                        cfg,
                        &mut keep_alive_base,
                    );
                    let sh = measure_one_phase_trial(
                        &ctx,
                        &head_gemm,
                        &a,
                        &b,
                        n,
                        cfg,
                        &mut keep_alive_head,
                    );
                    (sb, sh)
                } else {
                    let sh = measure_one_phase_trial(
                        &ctx,
                        &head_gemm,
                        &a,
                        &b,
                        n,
                        cfg,
                        &mut keep_alive_head,
                    );
                    let sb = measure_one_phase_trial(
                        &ctx,
                        &base_gemm,
                        &a,
                        &b,
                        n,
                        cfg,
                        &mut keep_alive_base,
                    );
                    (sb, sh)
                };

                // フォールバック非経由の fail-closed 検証（ファイル冒頭
                // 「gating しない方針」参照。片側だけフォールバックした
                // 反復を性能比較として集計しない）。
                assert_eq!(
                    sample_base.resolved_cfg, cfg,
                    "N={n} trial={trial} cand{idx} base（Legacy）: pipeline_for_tile \
                     フォールバックが発生した(requested={cfg:?}, \
                     resolved={:?})。性能比較の前提が崩れるため中断する",
                    sample_base.resolved_cfg
                );
                assert_eq!(
                    sample_head.resolved_cfg, cfg,
                    "N={n} trial={trial} cand{idx} head（Split）: pipeline_for_tile \
                     フォールバックが発生した(requested={cfg:?}, \
                     resolved={:?})。性能比較の前提が崩れるため中断する",
                    sample_head.resolved_cfg
                );

                kernel_gpu_base.push(sample_base.kernel_gpu_secs);
                kernel_gpu_head.push(sample_head.kernel_gpu_secs);

                if trial == 0 {
                    // trial 0 の出力を退避し、末尾で base/head の bit 一致を
                    // 検証する（ファイル冒頭「gating しない方針」参照）。
                    // `keep_alive_{base,head}` は `measure_one_phase_trial`
                    // が `copied`（出力の複製）を push した直後なので、
                    // 直前に push された要素（trial 0 分の warmup 後、
                    // measured の先頭）を参照する。
                    first_output_base = keep_alive_base.last().cloned();
                    first_output_head = keep_alive_head.last().cloned();
                }
            }

            // head 側で Edge/Interior 解決構成が食い違う fail-closed
            // フォールバックが発生していないことを確認する（ファイル冒頭
            // 「gating しない方針」参照）。
            let fallback_after = crate::gemm::TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());
            assert_eq!(
                fallback_after, fallback_before,
                "N={n} cand{idx}: TILE_CLASS_SPLIT_FALLBACK_COUNT が増加した\
                 （head 側で Edge/Interior 解決構成が食い違い Legacy 単一 \
                 dispatch へフォールバックした）。性能比較の前提が崩れるため \
                 中断する"
            );

            // head 側が空振り（Legacy と同一の 1 dispatch のみ）に
            // なっていないかを確認する（`new_with_tile_class(Split)` が
            // 正しく尊重されているかの検査。`plan_tiled_by_class` が
            // `tile_class_mode` を見ずに常に Legacy 分岐へ落ちるリグレッ
            // ションを検出する）。
            let interior_after = crate::gemm::TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
            let edge_after = crate::gemm::TILE_CLASS_EDGE_DISPATCH_COUNT.with(|c| c.get());
            let interior_increment = interior_after - interior_before;
            let edge_increment = edge_after - edge_before;
            assert!(
                interior_increment > 0 || edge_increment > 0,
                "N={n} cand{idx}: head（Split）側で TILE_CLASS_INTERIOR_\
                 DISPATCH_COUNT／TILE_CLASS_EDGE_DISPATCH_COUNT のいずれも \
                 増加しなかった（Split 分岐が呼ばれていない疑いがある）"
            );
            // AC 形状での構造的縮退（ファイル冒頭コメント参照）: interior
            // は常に 0 増分・edge のみ増分するはず。値自体は assert せず
            // 記録する（gating しない方針）。
            println!(
                "N={n} cand{idx} tile_class_edge_dispatch_increment={edge_increment} \
                 tile_class_interior_dispatch_increment={interior_increment}"
            );

            // 正確性の安価な fail-closed 検査: trial 0 の base/head 出力
            // を bit 完全一致で比較する（ファイル冒頭「gating しない方針」
            // 参照）。
            let out_base = first_output_base
                .expect("MEASURED_TRIALS > 0 のため trial 0 の base 出力は必ず Some");
            let out_head = first_output_head
                .expect("MEASURED_TRIALS > 0 のため trial 0 の head 出力は必ず Some");
            assert_eq!(
                out_base.len(),
                out_head.len(),
                "N={n} cand{idx}: base/head の出力長が一致しない"
            );
            let mismatch = out_base
                .iter()
                .zip(out_head.iter())
                .enumerate()
                .find(|(_, (b, h))| b.to_bits() != h.to_bits());
            assert!(
                mismatch.is_none(),
                "N={n} cand{idx}: base（Legacy）/head（Split）の出力が bit 一致しない \
                 (最初の不一致 index={:?})",
                mismatch.map(|(i, _)| i)
            );

            let q_base = median_of(&kernel_gpu_base);
            let q_head = median_of(&kernel_gpu_head);
            println!(
                "N={n} cand{idx} mode=legacy resolved_tile={cfg:?} \
                 kernel_gpu_median_ms={:.4} q1={:.4} q3={:.4}",
                q_base.median * 1e3,
                q_base.q1 * 1e3,
                q_base.q3 * 1e3
            );
            println!(
                "N={n} cand{idx} mode=split resolved_tile={cfg:?} \
                 kernel_gpu_median_ms={:.4} q1={:.4} q3={:.4}",
                q_head.median * 1e3,
                q_head.q1 * 1e3,
                q_head.q3 * 1e3
            );
            let ratio = q_head.median / q_base.median;
            println!("N={n} cand{idx} split_over_legacy_kernel_gpu={ratio:.6}");
        }
    }
}

/// AC-(a) 追補: 候補 0/4/5/8 の実測は候補依存で符号が割れたため（ファイル冒頭参照）、
/// **本番 `dispatch_auto` が実際に選択する構成**（`tile::select_for_device`。M4 Max では
/// N=512→`CANDIDATES[5]`・1024→`[6]`・2048→`[1]`・4096→`[2]`）で base（Legacy）/head（Split）を
/// 直接比較し、`tile::TILE_CLASS_MODE` を切り替えた場合の効果を検証する。
///
/// `gemm_reuse_phase_diag_tests::run_size_with` が構成を解決し `kernel_gpu` を含む全フェーズを
/// `println!` する。**`tile_class_kernel_gpu_ab_production_sizes` と違い base/head を trial 単位で
/// 交互にしない**（N ごとに base を 40 反復 → head を 40 反復）。効果が小さい場合は
/// 呼び出し順バイアスに注意するが、N=2048/4096 の後退（2.3〜3.1 倍）は誤差では説明できない規模
/// （`docs/perf/metal-gemm-n4096-kernel-gap.md` §12.2）。大小関係への `assert!` は行わない。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tile_class_production_select_kernel_gpu_ab() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");

    let base_gemm = MetalGemm::new_with_tile_class(&ctx, TileClassMode::Legacy)
        .expect("base（Legacy）GEMM パイプラインの構築に失敗した");
    let head_gemm = MetalGemm::new_with_tile_class(&ctx, TileClassMode::Split)
        .expect("head（Split）GEMM パイプラインの構築に失敗した");

    // `dispatch_auto` の実測帯域（512/1024/2048/4096。`select_for_device`
    // ドキュメンテーションコメント参照）を網羅する。base/head は N ごとに
    // 逐次実行（上記 doc comment「trial 単位で交互にしない」注記参照）。
    //
    // `run_size_with` は要求構成と実際に
    // 解決されたタイル構成（`pipeline_for_tile` フォールバック）の一致
    // しか検証しない。`plan_tiled_by_class` が Edge/Interior 解決構成の
    // 食い違いにより `TileClassMode::Split` から `Legacy` 単一 dispatch
    // へフォールバックした場合（`crate::gemm::TILE_CLASS_SPLIT_FALLBACK_
    // COUNT` で可観測。`resolved_cfg` 自体は不変のため `run_size_with`
    // 単体では検出できない）、head（"split" ラベル）計測が実際には
    // Legacy 経路の実行時間を記録してしまい、集計結果を汚染しうる。この
    // ため head 呼び出し前後で `TILE_CLASS_SPLIT_FALLBACK_COUNT`（非増加
    // を要求）と `TILE_CLASS_INTERIOR_DISPATCH_COUNT`／`TILE_CLASS_EDGE_
    // DISPATCH_COUNT`（少なくとも一方の増加を要求。Split 経路が実際に
    // dispatch されたことの直接証拠）を検査し、経路不一致を検出した時点
    // で `panic!` して以降の集計を中断する（fail-closed。ファイル冒頭
    // 「大小関係への assert は行わない」方針とは独立の、計測自体の妥当性
    // に対する検証）。
    for n in [512usize, 1024, 2048, 4096] {
        crate::gemm_reuse_phase_diag_tests::run_size_with(&ctx, &base_gemm, n, "legacy");

        let fallback_before = crate::gemm::TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());
        let interior_before = crate::gemm::TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
        let edge_before = crate::gemm::TILE_CLASS_EDGE_DISPATCH_COUNT.with(|c| c.get());

        crate::gemm_reuse_phase_diag_tests::run_size_with(&ctx, &head_gemm, n, "split");

        let fallback_after = crate::gemm::TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());
        let interior_after = crate::gemm::TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
        let edge_after = crate::gemm::TILE_CLASS_EDGE_DISPATCH_COUNT.with(|c| c.get());

        assert_eq!(
            fallback_after, fallback_before,
            "N={n}: head（\"split\"）計測中に TILE_CLASS_SPLIT_FALLBACK_COUNT が \
             増加した（plan_tiled_by_class が Legacy へフォールバックした）。\
             直前の legacy 計測時間との比較が Split 経路の実行を保証できない \
             ため集計を中断する"
        );
        assert!(
            interior_after > interior_before || edge_after > edge_before,
            "N={n}: head（\"split\"）計測中に TILE_CLASS_INTERIOR_DISPATCH_COUNT \
             ／TILE_CLASS_EDGE_DISPATCH_COUNT のいずれも増加しなかった（Split \
             経路の dispatch が実際に発生した形跡がない）。resolved_cfg 一致の \
             みでは Split 経路の実行を保証できないため集計を中断する"
        );
    }
}
