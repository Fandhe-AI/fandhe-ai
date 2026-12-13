//! E7 実測（イシュー #1330）: `tile::CANDIDATES[9]`（64×64・`bk=32`・wm2wn2。K ループ 1 反復
//! あたりの `threadgroup_barrier` 往復を半減させる狙い）の純カーネル時間（GPU タイムスタンプの
//! `kernel_gpu` 変種）を、N=1024/2048/4096（B 系列は 512 も）× 5 プロセス起動・5 回中央値で
//! 次の 2 系列と比較し、`tile::select` への組み込み可否を判定する診断テスト。
//!
//! - A 系列: `tile::CANDIDATES[0]`（同じ 64×64・`bk=16`。`[9]` の直接比較対象）
//! - B 系列: `tile::select_for_verified_device` が選ぶ本番構成（M4 Max では N=512→`[5]`・
//!   1024→`[6]`・2048→`[1]`・4096→`[2]`）
//!
//! A 系列単独では組み込み可否を判断できない（本番は N=2048/4096 で `[0]` を選ばず、N=4096 で
//! `[0]` は本番構成 `[2]` より約 7.7 倍遅い。`docs/perf/metal-gemm-n4096-kernel-gap.md` §12）。A はバリア半減仮説への直接回答に限り、B を
//! 唯一の根拠とする（`docs/perf/metal-gemm-n4096-kernel-gap.md` §14）。
//!
//! - 両 arm は同一の `MetalGemm::new` インスタンスを共有する（`diag_encode_tiled_nn` が `cfg` を引数に取る）。
//! - `lib.rs` の兄弟モジュールに置くのは `pub(crate)` 項目へ到達するため。
//! - 実行は必ず `--test-threads=1`（`synchronize_with_gpu_timestamps()` がプロセスワイドの完了バッチ数を検証するため）。
//! - メモリ: A 系列 N=4096・2 arm 同時保持で約 5.4 GiB。N ごとのスコープで `keep_alive` を drop してピークを抑える。
//! - gating しない: 完了のみを検証し `kernel_gpu` の大小への `assert!` は行わない（flaky 防止）。ただし
//!   `resolved_cfg == cfg`（フォールバック混入の排除。`[9]` が `pipeline_for_tile` でフォールバックすればここで panic し、その事実自体が REJECT の根拠になる）と、trial 0 の出力が
//!   [`fandhe_ai_backend_cpu::parity::compare`] の複合判定に pass することは fail-closed に検証する
//!   （bit 一致は要求しない: K 分割粒度の違いで加算順序が変わるため）。
//! - プロダクションコード（`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は変更しない（診断テスト追加のみ）。`tile::select`／`select_with_occupancy_for_device` の候補表への `CANDIDATES[9]` 組み込みは、実測結果を受けて §14 側で判断する。

use crate::context::MetalContext;
use crate::gemm::MetalGemm;
use crate::gemm_reuse_phase_diag_tests::{
    DiagKernel, MEASURED_TRIALS, WARMUP_TRIALS, gen_square_ab, measure_one_phase_trial_with,
    median_of,
};
use crate::tile::{self, TileConfig};
// `MTLDevice::maxThreadgroupMemoryLength`（`CANDIDATES[9]` の共有メモリ
// 事前フィルタに渡すデバイス上限取得。`gemm_tile_class_diag_tests.rs`
// と同じ import）。
use objc2_metal::MTLDevice;

/// [`bk32_kernel_gpu_ab_vs_candidate0`] が対象とするサイズ（Issue の
/// 主対象は 2048/4096。1024 は参考値として追加する）。
const SIZES_A: [usize; 3] = [1024, 2048, 4096];

/// [`bk32_kernel_gpu_ab_vs_production_select`] が対象とするサイズ
/// （`tile::select_for_verified_device` の実測帯域全体。512/1024 は非後退情報
/// として追加する）。
const SIZES_B: [usize; 4] = [512, 1024, 2048, 4096];

/// `MTLComputePipelineState::maxTotalThreadsPerThreadgroup` は構築後に
/// しか取得できないため、`gemm::MetalGemm::pipeline_for_tile` と同じ
/// Apple GPU 一般上限（1024）を事前検証に使う（`gemm_tile_class_diag_
/// tests.rs` と同じ判断）。
const MAX_THREADS_PER_TG_ESTIMATE: u32 = 1024;

/// 1 回の base/head trial 交互ループを実行し、`kernel_gpu` 中央値・
/// 複合判定 pass・フォールバック非経由を検証したうえで
/// `(base_median_ms, head_median_ms)` を返す共通ヘルパ（A/B 両系列で
/// 交互測定ロジックを重複させない。`gemm_tile_class_diag_tests.rs` の
/// trial 交互ループを 2 系列で再利用できる形に切り出したもの）。
///
/// `pair_label` は出力の識別子（`aggregate.md` の抽出パターンに
/// 対応。例: `cand0` や `production_select`）。
///
/// `pub(crate)`: E8（`gemm_bm128_diag_tests.rs`。イシュー #1332）も
/// 同じ交互測定・fail-closed 検証ロジックを必要とするため、E7 専用の
/// private ヘルパから兄弟モジュール間で共有する `pub(crate)` ヘルパへ
/// 昇格した（ロジックの複製を避ける）。両 arm とも本番 f32 経路
/// （`DiagKernel::F32Tiled`）に固定した [`run_ab_pair_kernels`] の薄い
/// ラッパー（イシュー #1370。出力形式・挙動とも不変）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ab_pair(
    ctx: &MetalContext,
    gemm: &MetalGemm,
    a: &[f32],
    b: &[f32],
    n: usize,
    base_cfg: TileConfig,
    head_cfg: TileConfig,
    pair_label: &str,
) {
    run_ab_pair_kernels(
        ctx,
        gemm,
        a,
        b,
        n,
        base_cfg,
        head_cfg,
        pair_label,
        DiagKernel::F32Tiled,
        DiagKernel::F32Tiled,
    );
}

/// [`run_ab_pair`] の一般化版（イシュー #1370）: base/head 各 arm が
/// エンコードするカーネルを独立に指定できる（`base_kernel`／
/// `head_kernel`。[`DiagKernel`] 参照）。E7/E8 は両 arm とも `F32Tiled`
/// 固定のため `run_ab_pair` を素通りするだけだったが、hfrag 候補
/// （イシュー #1369）の純カーネル時間比較は base（f32）/head（hfrag）
/// で異なるカーネルをエンコードする必要があるため、交互測定・
/// fail-closed 検証・`println!` 出力形式は共有しつつカーネル種別のみ
/// 引数化した。
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ab_pair_kernels(
    ctx: &MetalContext,
    gemm: &MetalGemm,
    a: &[f32],
    b: &[f32],
    n: usize,
    base_cfg: TileConfig,
    head_cfg: TileConfig,
    pair_label: &str,
    base_kernel: DiagKernel,
    head_kernel: DiagKernel,
) {
    let mut keep_alive_base: Vec<Vec<f32>> = Vec::with_capacity(WARMUP_TRIALS + MEASURED_TRIALS);
    let mut keep_alive_head: Vec<Vec<f32>> = Vec::with_capacity(WARMUP_TRIALS + MEASURED_TRIALS);

    // warmup: 各 arm の初回 MSL パイプライン構築コストを吸収する。
    for _ in 0..WARMUP_TRIALS {
        let _ = measure_one_phase_trial_with(
            ctx,
            gemm,
            a,
            b,
            n,
            base_cfg,
            &mut keep_alive_base,
            base_kernel,
        );
        let _ = measure_one_phase_trial_with(
            ctx,
            gemm,
            a,
            b,
            n,
            head_cfg,
            &mut keep_alive_head,
            head_kernel,
        );
    }

    let mut kernel_gpu_base: Vec<f64> = Vec::with_capacity(MEASURED_TRIALS);
    let mut kernel_gpu_head: Vec<f64> = Vec::with_capacity(MEASURED_TRIALS);
    let mut first_output_base: Option<Vec<f32>> = None;
    let mut first_output_head: Option<Vec<f32>> = None;

    for trial in 0..MEASURED_TRIALS {
        // trial index による開始オフセット回転（order-bias 相殺。
        // `gemm_tile_class_diag_tests.rs` と同じ設計）。
        let base_first = trial % 2 == 0;
        let (sample_base, sample_head) = if base_first {
            let sb = measure_one_phase_trial_with(
                ctx,
                gemm,
                a,
                b,
                n,
                base_cfg,
                &mut keep_alive_base,
                base_kernel,
            );
            let sh = measure_one_phase_trial_with(
                ctx,
                gemm,
                a,
                b,
                n,
                head_cfg,
                &mut keep_alive_head,
                head_kernel,
            );
            (sb, sh)
        } else {
            let sh = measure_one_phase_trial_with(
                ctx,
                gemm,
                a,
                b,
                n,
                head_cfg,
                &mut keep_alive_head,
                head_kernel,
            );
            let sb = measure_one_phase_trial_with(
                ctx,
                gemm,
                a,
                b,
                n,
                base_cfg,
                &mut keep_alive_base,
                base_kernel,
            );
            (sb, sh)
        };

        // フォールバック非経由の fail-closed 検証（ファイル冒頭
        // 「gating しない方針」参照）。
        assert_eq!(
            sample_base.resolved_cfg, base_cfg,
            "N={n} trial={trial} pair={pair_label} base: pipeline_for_tile \
             フォールバックが発生した(requested={base_cfg:?}, \
             resolved={:?})。性能比較の前提が崩れるため中断する",
            sample_base.resolved_cfg
        );
        assert_eq!(
            sample_head.resolved_cfg, head_cfg,
            "N={n} trial={trial} pair={pair_label} head: pipeline_for_tile \
             フォールバックが発生した(requested={head_cfg:?}, \
             resolved={:?})。性能比較の前提が崩れるため中断する",
            sample_head.resolved_cfg
        );

        kernel_gpu_base.push(sample_base.kernel_gpu_secs);
        kernel_gpu_head.push(sample_head.kernel_gpu_secs);

        if trial == 0 {
            first_output_base = keep_alive_base.last().cloned();
            first_output_head = keep_alive_head.last().cloned();
        }
    }

    // 正確性の fail-closed 検査: trial 0 の base/head 出力を複合判定
    // （相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）で比較する
    // （ファイル冒頭「gating しない方針」参照。bit 完全一致は要求
    // しない — `bk` が異なりうるため K 分割の加算順序が変わりうる）。
    let out_base =
        first_output_base.expect("MEASURED_TRIALS > 0 のため trial 0 の base 出力は必ず Some");
    let out_head =
        first_output_head.expect("MEASURED_TRIALS > 0 のため trial 0 の head 出力は必ず Some");
    let report = fandhe_ai_backend_cpu::parity::compare(&out_base, &out_head)
        .expect("parity::compare は要素数一致・NaN 非混入の入力に対して常に Ok を返す");
    assert!(
        report.passes(),
        "N={n} pair={pair_label}: base/head の出力が複合判定（相対誤差 1e-3 \
         未満 または 絶対誤差 1e-5 未満）に pass しない（report={report:?}）"
    );

    let q_base = median_of(&kernel_gpu_base);
    let q_head = median_of(&kernel_gpu_head);
    println!(
        "N={n} pair={pair_label} mode=base resolved_tile={base_cfg:?} \
         kernel_gpu_median_ms={:.4} q1={:.4} q3={:.4}",
        q_base.median * 1e3,
        q_base.q1 * 1e3,
        q_base.q3 * 1e3
    );
    println!(
        "N={n} pair={pair_label} mode=head resolved_tile={head_cfg:?} \
         kernel_gpu_median_ms={:.4} q1={:.4} q3={:.4}",
        q_head.median * 1e3,
        q_head.q1 * 1e3,
        q_head.q3 * 1e3
    );
    let ratio = q_head.median / q_base.median;
    println!("N={n} pair={pair_label} head_over_base_kernel_gpu={ratio:.6}");
}

/// A 系列（Issue 受け入れ基準）: `CANDIDATES[9]`（bk=32・head）vs
/// `CANDIDATES[0]`（bk=16・base）を N=1024/2048/4096 で比較する
/// （#1324「バリア半減仮説」への直接回答。ファイル冒頭「A 系列単独では
/// 組み込み可否を判断できない」参照）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn bk32_kernel_gpu_ab_vs_candidate0() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

    let base_cfg = tile::CANDIDATES[0];
    let head_cfg = tile::CANDIDATES[9];

    let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
    for &cfg in &[base_cfg, head_cfg] {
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
        let (a, b) = gen_square_ab(0x1330_a000 ^ (n as u64), n);
        run_ab_pair(&ctx, &gemm, &a, &b, n, base_cfg, head_cfg, "cand9_vs_cand0");
    }
}

/// B 系列（結線判断に必須）: `CANDIDATES[9]`（head）vs
/// `tile::select_for_verified_device` の本番選択構成（base）を N=512/1024/2048/
/// 4096 で比較する（ファイル冒頭「A 系列単独では組み込み可否を判断
/// できない」参照。`select` のテーブルを変更する唯一の根拠）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn bk32_kernel_gpu_ab_vs_production_select() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = MetalContext::new().expect("Metal デバイス・コマンドキューの初期化に失敗した");
    let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

    let head_cfg = tile::CANDIDATES[9];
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
        // `dispatch_auto` と同一の構成解決（`gemm_reuse_phase_diag_
        // tests::run_size_with` と同じ呼び出し方）。解決結果を
        // `println!` で残し、docs 側での突合を容易にする。
        let base_cfg = tile::select_for_verified_device(n, n, n, ctx.verified_tile_table_device());
        println!("N={n} pair=production_select production_select_resolved={base_cfg:?}");

        let (a, b) = gen_square_ab(0x1330_b000 ^ (n as u64), n);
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
