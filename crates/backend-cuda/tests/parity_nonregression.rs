//! parity 非後退契約のテスト（イシュー #491・GEMM 性能改善ツリー B-0）。
//!
//! `wmma_tf32`・`wmma_tf32_opt`・`mma_f16` 系経路は REQ-2 統一複合判定で恒常 fail の既知状態にある
//! （#186・`docs/backend-cuda-real-device-testing.md` §5.3）。カーネル改修は「parity green」ではなく
//! 「非後退」（fail 比率・平均絶対誤差が記録済みベースラインを上回らない）で受け入れ判定し、本ファイルが
//! その機械検査を提供する。
//!
//! - 通常 CI（GPU 不要）: [`common::parity_baseline`] の tolerance 定数 pin・fixture 自己整合性・検査関数自体の
//!   falsification（常に pass する壊れ方の防止）。
//! - 実機必須（`#[ignore = "CUDA 実機必須"]`）: fixture の各行を記録時と同一の条件で GPU 実行し、
//!   [`common::parity_baseline::assert_no_parity_regression`] で非後退を検査する。全行を検査し（1 行の fail で
//!   打ち切らない）、後退した行を特定可能にする。
//! - `ParityPath::WmmaTf32`（基本版）・`WmmaTf32Opt` の検査場所: `tests/*.rs` は公開 API しか呼べず、private field
//!   へ到達するにはライブラリ単体テストが必要なため、`fandhe_ai_backend_cuda::gemm::tests::
//!   wmma_tf32_basic_kernel_parity_does_not_regress`・`wmma_tf32_opt_kernel_parity_does_not_regress`
//!   （`src/gemm.rs`。`cargo test -p fandhe-ai-backend-cuda --lib -- --ignored`）にある。強制実行用に
//!   `internal-testing` feature 経由で `pub` 化するのは、Cargo feature が依存グラフ全体で統合され downstream が明示指定で到達でき
//!   `[dev-dependencies]` の自己参照では防げず、REQ-11「明示切替 API を提供しない」方針に抵触するため行わない（feature・メソッドは削除済み）。
//! - 本ファイルが `WmmaTf32Opt` を測らない理由: `run_wmma_tf32` は staged カーネルが利用可能かつ `n%4==0 && k%4==0`
//!   なら staged 経路を最優先で選ぶ（`gemm.rs::run_wmma_tf32` の 3 段選択）ため、4 の倍数形状の opt 行を公開 API で
//!   測ると staged が実測される。代わりに `ParityPath::WmmaTf32Staged`（[`check_wmma_tf32_staged_baseline`]）を
//!   検査する（整列形状で実際に選ばれる経路のため公開 API 経由で強制実行できる）。

mod common;

use common::parity_baseline::{
    BASELINES, ParityBaseline, ParityPath, assert_no_parity_regression,
    assert_tolerance_constants_pinned,
};
use fandhe_ai_backend_cuda::{CudaDevice, CudaGemm, CudaMmaGemm};
use half::f16;

// --- 通常 CI テスト（GPU 不要） ---

/// 受け入れ基準 3: tolerance 定数（`RELATIVE_TOLERANCE`/
/// `ABSOLUTE_RESCUE_THRESHOLD`）の無断変更を機械検知する。
#[test]
fn tolerance_constants_are_pinned() {
    assert_tolerance_constants_pinned();
}

/// fixture 自体の妥当性検査: 各行の `baseline_fail_count <= total`・`total == m*n`、全経路
/// （`WmmaF16`・`MmaTf32`・`MmaTf32VsWmmaStaged`・`SpecializedMmaF16` を含む）に 1 行以上存在することを
/// 確認し、fixture 値の入力ミス（転記ミス等）を CI で機械的に検出する。
///
/// `baseline_max_abs_diff_ceiling`/`baseline_max_rel_err_ceiling`（`Option<f64>`）は `Some` の場合に限り
/// 有限・非負であることも検査する（`Some(f64::INFINITY)` 等の混入で外れ値ゲートが静かに無効化される回帰を防ぐ）。
#[test]
fn baseline_fixture_is_self_consistent() {
    assert!(!BASELINES.is_empty(), "BASELINES must not be empty");

    for b in BASELINES {
        let expected_total = (b.m as usize) * (b.n as usize);
        assert_eq!(
            b.total, expected_total,
            "{}: total は m*n と一致する必要があります（total={}, m*n={}）",
            b.context, b.total, expected_total
        );
        assert!(
            b.baseline_fail_count <= b.total,
            "{}: baseline_fail_count({}) が total({}) を超えています",
            b.context,
            b.baseline_fail_count,
            b.total
        );
        assert!(
            b.baseline_mean_abs_diff_ceiling >= 0.0 && b.baseline_mean_abs_diff_ceiling.is_finite(),
            "{}: baseline_mean_abs_diff_ceiling は有限の非負値である必要があります（値={}）",
            b.context,
            b.baseline_mean_abs_diff_ceiling
        );
        if let Some(max_abs) = b.baseline_max_abs_diff_ceiling {
            assert!(
                max_abs >= 0.0 && max_abs.is_finite(),
                "{}: baseline_max_abs_diff_ceiling は Some の場合 有限の非負値である必要があります（値={}）",
                b.context,
                max_abs
            );
        }
        if let Some(max_rel) = b.baseline_max_rel_err_ceiling {
            assert!(
                max_rel >= 0.0 && max_rel.is_finite(),
                "{}: baseline_max_rel_err_ceiling は Some の場合 有限の非負値である必要があります（値={}）",
                b.context,
                max_rel
            );
        }
    }

    for path in [
        ParityPath::WmmaTf32,
        ParityPath::WmmaTf32Opt,
        ParityPath::WmmaTf32Staged,
        ParityPath::MmaF16,
        ParityPath::WmmaF16,
        ParityPath::SpecializedMmaF16,
        ParityPath::MmaTf32,
        ParityPath::MmaTf32VsWmmaStaged,
        ParityPath::FacadeLowPrecisionMatmulF16,
    ] {
        assert!(
            BASELINES.iter().any(|b| b.path == path),
            "経路 {path} に対応する baseline 行が 1 件も存在しません"
        );
    }
}

/// `baseline_provenance_unconfirmed` フィールドの誤用防止: このフラグは「記録値の provenance が確定
/// していない」ケース専用であり、`WmmaTf32Opt`・`MmaF16` の記録元は opt 可用性確認済み／基本-opt 分岐が
/// 存在しないためこの不確実性が原理的に生じない（`common/parity_baseline.rs` 各行コメント参照）。
/// 全経路の行に `baseline_provenance_unconfirmed: true` が誤って付与されていないことを固定し、非後退
/// ゲートが意図せず広くスキップされる回帰を防ぐ（`WmmaTf32`・`WmmaTf32Opt`・`WmmaTf32Staged`・`MmaF16` は
/// GB10 実機実測で確定済み。いずれかの経路が再び unconfirmed へ戻る変更はゲートの弱体化として検出する）。
#[test]
fn baseline_provenance_unconfirmed_is_scoped_to_unmeasured_paths_only() {
    for b in BASELINES {
        assert!(
            !b.baseline_provenance_unconfirmed,
            "{}: 経路 {:?} で baseline_provenance_unconfirmed が true に \
             なっており、非後退ゲートが意図せずスキップされます \
             （全経路が確定済みである前提が崩れています）",
            b.context, b.path
        );
    }
}

/// 「非後退ゲートが実際に機能しているか」を経路ごとに可視化する。
///
/// 全経路の全行が enforced（`baseline_provenance_unconfirmed == false`）であることを固定する。
/// `WmmaTf32Opt`・`MmaF16` は provenance 不確実性が原理的に生じない経路（`common/parity_baseline.rs`
/// 各行コメント参照）、それ以外（`WmmaTf32Staged`・`WmmaTf32`・`WmmaF16`・`MmaTf32`・
/// `MmaTf32VsWmmaStaged`）は GB10 実機実測で確定済みの経路。0 件を green として固定するテストは置かない
/// （機能していないゲートを正常状態として固定するパターンになるため）。
#[test]
fn wmma_tf32_opt_and_mma_f16_rows_are_fully_enforced() {
    for path in [
        ParityPath::WmmaTf32,
        ParityPath::WmmaTf32Opt,
        ParityPath::WmmaTf32Staged,
        ParityPath::MmaF16,
        ParityPath::WmmaF16,
        ParityPath::SpecializedMmaF16,
        ParityPath::MmaTf32,
        ParityPath::MmaTf32VsWmmaStaged,
        ParityPath::FacadeLowPrecisionMatmulF16,
    ] {
        let total = BASELINES.iter().filter(|b| b.path == path).count();
        let enforced = BASELINES
            .iter()
            .filter(|b| b.path == path && !b.baseline_provenance_unconfirmed)
            .count();
        assert_eq!(
            enforced, total,
            "経路 {path}: baseline_provenance_unconfirmed=true の行が含まれています \
             （この経路は provenance 不確実性が生じないため全行 enforced である\
             べきです）"
        );
    }
}

/// fail-closed 契約の falsification テスト: `baseline_provenance_unconfirmed: true` の行を
/// `assert_no_parity_regression` に渡すと、実測値の良否に関わらず**必ず panic する**ことを固定する
/// （黙って skip して pass する壊れ方の防止。`assert_no_parity_regression_panics_on_*` 3 兄弟と同方針）。
///
/// 実測 report 側は baseline を上回らない（=通常なら pass する）合成値にあえて設定し、それでも
/// provenance 未確定の一点だけで fail-closed に panic することを検証する。
#[test]
#[should_panic(expected = "baseline_provenance_unconfirmed")]
fn assert_no_parity_regression_panics_on_unconfirmed_baseline() {
    let baseline = ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "synthetic unconfirmed",
        m: 2,
        n: 2,
        k: 2,
        seed: 1,
        total: 4,
        // fail_count・mean_abs_diff とも余裕を持って baseline 以下（通常なら
        // pass する実測値）にしても、unconfirmed の一点で panic すること
        // を確認する。
        baseline_fail_count: 4,
        baseline_mean_abs_diff_ceiling: 1.0,
        baseline_provenance_unconfirmed: true,
        baseline_max_abs_diff_ceiling: None,
        baseline_max_rel_err_ceiling: None,
    };
    let a = vec![0.0f32; baseline.total];
    let b = vec![0.0f32; baseline.total];
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic unconfirmed", &report, &baseline);
}

/// 検査関数自体の falsification テスト（`.claude/rules/coding-rust.md`
/// 「本番経路で unwrap/expect を使わない」とは別軸の品質観点: 検査
/// ユーティリティが「常に pass する」壊れ方をしていないことを固定する。
/// `backend-cpu/src/parity.rs` の既存テストと同方針）。
///
/// ベースラインを人為的に上回る合成 `CompareReport` を与えたとき、
/// `assert_no_parity_regression` が panic することを確認する。
#[test]
#[should_panic(expected = "非後退契約 FAIL")]
fn assert_no_parity_regression_panics_on_fail_count_regression() {
    let baseline = ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "synthetic",
        m: 4,
        n: 4,
        k: 4,
        seed: 1,
        total: 16,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 1e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: None,
        baseline_max_rel_err_ceiling: None,
    };
    // fail_count がベースライン(2)を上回る合成レポート。
    let a = vec![0.0f32; baseline.total];
    let mut b = vec![0.0f32; baseline.total];
    // 3 セルを大きく乖離させ、複合判定で fail させる
    // （相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満のいずれも満たさない値）。
    b[0] = 1.0;
    b[1] = 1.0;
    b[2] = 1.0;
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic", &report, &baseline);
}

/// mean_abs_diff 側の非後退違反を単独で検知することを確認する
/// （fail_count は据え置き、mean_abs_diff のみベースライン超過とする
/// 合成ケース）。
#[test]
#[should_panic(expected = "非後退契約 FAIL")]
fn assert_no_parity_regression_panics_on_mean_abs_diff_regression() {
    let baseline = ParityBaseline {
        path: ParityPath::MmaF16,
        context: "synthetic mean_abs_diff",
        m: 2,
        n: 2,
        k: 2,
        seed: 1,
        total: 4,
        // fail_count は緩く設定し、mean_abs_diff 側のみで fail させる。
        baseline_fail_count: 4,
        baseline_mean_abs_diff_ceiling: 1e-6,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: None,
        baseline_max_rel_err_ceiling: None,
    };
    let a = vec![0.0f32; baseline.total];
    // 絶対誤差救済閾値(1e-5)未満のため複合判定は pass するが、
    // mean_abs_diff(約 5e-6) は baseline_mean_abs_diff_ceiling(1e-6) を上回る。
    let b = vec![5e-6f32; baseline.total];
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic mean_abs_diff", &report, &baseline);
}

/// total 不一致（形状・比較対象のずれ）を fail-closed で検知することを
/// 確認する。
#[test]
#[should_panic(expected = "baseline")]
fn assert_no_parity_regression_panics_on_total_mismatch() {
    let baseline = ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "synthetic total mismatch",
        m: 4,
        n: 4,
        k: 4,
        seed: 1,
        total: 16,
        baseline_fail_count: 100,
        baseline_mean_abs_diff_ceiling: 1.0,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: None,
        baseline_max_rel_err_ceiling: None,
    };
    // total が baseline(16) と異なる合成レポート。
    let a = vec![0.0f32; 9];
    let b = vec![0.0f32; 9];
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic total mismatch", &report, &baseline);
}

/// max_abs_diff 側の非後退違反を単独で検知することを確認する（fail_count・mean_abs_diff は据え置き、
/// max_abs_diff のみベースライン超過とする合成ケース。fail_count 同数・平均相殺で個別要素の大幅悪化を
/// 見逃さないための補強検査の falsification テスト）。
#[test]
#[should_panic(expected = "max_abs_diff が後退しました")]
fn assert_no_parity_regression_panics_on_max_abs_diff_regression() {
    let baseline = ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "synthetic max_abs_diff",
        m: 2,
        n: 2,
        k: 2,
        seed: 1,
        total: 4,
        // fail_count・mean_abs_diff は緩く設定し、max_abs_diff 側のみで
        // fail させる。
        baseline_fail_count: 4,
        baseline_mean_abs_diff_ceiling: 1.0,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1e-7),
        baseline_max_rel_err_ceiling: None,
    };
    let a = vec![0.0f32; baseline.total];
    // abs_diff=5e-6 は絶対誤差救済閾値(1e-5)未満のため複合判定は pass
    // する（fail_count は増えない）が、max_abs_diff(約 5e-6) は
    // baseline_max_abs_diff_ceiling(1e-7) を上回る。
    let b = vec![5e-6f32; baseline.total];
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic max_abs_diff", &report, &baseline);
}

/// max_rel_err 側の非後退違反を単独で検知することを確認する
/// （fail_count・mean_abs_diff・max_abs_diff は据え置き、max_rel_err の
/// みベースライン超過とする合成ケース。上記
/// `assert_no_parity_regression_panics_on_max_abs_diff_regression` と
/// 同じ根拠）。
#[test]
#[should_panic(expected = "max_rel_err が後退しました")]
fn assert_no_parity_regression_panics_on_max_rel_err_regression() {
    let baseline = ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "synthetic max_rel_err",
        m: 2,
        n: 2,
        k: 2,
        seed: 1,
        total: 4,
        baseline_fail_count: 4,
        baseline_mean_abs_diff_ceiling: 1.0,
        baseline_provenance_unconfirmed: false,
        // abs_diff(1e-6) は緩い上限のため通過するが、rel_err(0.5) は
        // baseline_max_rel_err_ceiling(0.1) を上回る。
        baseline_max_abs_diff_ceiling: Some(1.0),
        baseline_max_rel_err_ceiling: Some(0.1),
    };
    let a = vec![1e-6f32; baseline.total];
    // abs_diff=1e-6 は絶対誤差救済閾値(1e-5)未満のため複合判定は pass
    // する（fail_count は増えない）が、rel_err = diff/max(|x|,|y|,1e-12)
    // = 1e-6/2e-6 = 0.5 は baseline_max_rel_err_ceiling(0.1) を上回る。
    let b = vec![2e-6f32; baseline.total];
    let report = fandhe_ai_backend_cpu::compare(&a, &b).expect("length must match");
    assert_no_parity_regression("synthetic max_rel_err", &report, &baseline);
}

// --- 実機必須テスト（`#[ignore]`。CUDA 実機・compute capability 8.0 以降必須） ---

/// fixture の各行を記録時と同一の入力（seed・形状・生成手順）で再現し、
/// GPU 実行結果を非後退判定する。1 行の fail で残りの行の検査を打ち切ら
/// ない（複数行が同時に後退した場合でもすべて検出できるよう、最後に
/// まとめて assert する）。
#[test]
#[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
fn parity_baselines_do_not_regress() {
    let device = CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
    let gemm = CudaGemm::new(&device).expect("WMMA(TF32) kernel compilation must succeed");
    let mma_gemm = CudaMmaGemm::new(&device).expect("mma kernel compilation must succeed");

    let mut failures: Vec<String> = Vec::new();

    for baseline in BASELINES {
        // 次の経路の行はここでは検査しない（移設先・記録元が同一 baseline 行を直接検査済みで重複しない）:
        // - `WmmaTf32`（基本版）・`WmmaTf32Opt`: private field（`self.wmma_tf32`／`self.wmma_tf32_opt`）
        //   へ直接アクセスしないと 3 段選択を経由せず強制実行できず、独立クレート扱いの本ファイルから
        //   公開 API を増やさず到達できないため、ライブラリ自身の単体テスト
        //   （`fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_basic_kernel_parity_does_not_regress`・
        //   `wmma_tf32_opt_kernel_parity_does_not_regress`。`src/gemm.rs`）へ移設済み（本ファイル冒頭参照）。
        // - `WmmaF16`（`ParityPath::WmmaF16` ドキュメンテーションコメント参照）: 記録元
        //   `tests/cpu_cuda_wmma_parity.rs::wmma_f16_k4096_stress_non_regression`・
        //   `tests/gemm_wmma_f16_opt.rs::wmma_f16_opt_k4096_stress_non_regression`。
        // - `MmaTf32`・`MmaTf32VsWmmaStaged`: 検査対象の `CudaMmaTf32Gemm` は本ファイルが構築する
        //   `CudaGemm`／`CudaMmaGemm` と別型。`tests/gemm_mma_tf32.rs`
        //   （`mma_tf32_matches_reference_across_shapes`／`mma_tf32_k4096_stress`）と
        //   `tests/mma_tf32_vs_wmma_tf32_staged.rs`（`mma_tf32_matches_wmma_tf32_staged_across_shapes`／
        //   `..._k4096_stress`）が直接検査する。
        // - `FacadeLowPrecisionMatmulF16`: facade の tape 経路（`matmul_low_precision`）で、本ファイルの
        //   `CudaGemm`／`CudaMmaGemm` から到達できない。`tests/low_precision_ops_backend_parity.rs::
        //   cuda_low_precision_matmul_f16_nonzero_fail_shapes_do_not_regress` が担う。
        // - `SpecializedMmaF16`: `run_specialized_mma_f16` は `internal-diagnostics` feature ゲート下で、
        //   `required-features` を持たない本ファイルから到達不能。`tests/specialized_mma_parity.rs::
        //   specialized_mma_f16_matches_default_and_reference_across_shapes` が担う。
        if baseline.path == ParityPath::WmmaTf32
            || baseline.path == ParityPath::WmmaTf32Opt
            || baseline.path == ParityPath::WmmaF16
            || baseline.path == ParityPath::SpecializedMmaF16
            || baseline.path == ParityPath::MmaTf32
            || baseline.path == ParityPath::MmaTf32VsWmmaStaged
            || baseline.path == ParityPath::FacadeLowPrecisionMatmulF16
        {
            continue;
        }
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match baseline.path {
                ParityPath::WmmaTf32Staged => {
                    check_wmma_tf32_staged_baseline(&gemm, baseline);
                }
                ParityPath::MmaF16 => {
                    check_mma_f16_baseline(&mma_gemm, baseline);
                }
                ParityPath::WmmaTf32
                | ParityPath::WmmaTf32Opt
                | ParityPath::WmmaF16
                | ParityPath::SpecializedMmaF16
                | ParityPath::MmaTf32
                | ParityPath::MmaTf32VsWmmaStaged
                | ParityPath::FacadeLowPrecisionMatmulF16 => {
                    unreachable!("continue で除外済み")
                }
            }));
        if let Err(err) = result {
            let msg = err
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic (詳細不明)".to_string());
            failures.push(format!("{}: {msg}", baseline.context));
        }
    }

    assert!(
        failures.is_empty(),
        "parity 非後退契約 FAIL（{} 件）:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `wmma_tf32_staged` 経路 1 行の非後退検査（`ParityPath::WmmaTf32Staged` 専用）。
///
/// `ParityPath::WmmaTf32Opt` はここでは検査しない（`gemm.rs` の内部テストへ移設済み。本ファイル冒頭
/// ドキュメンテーションコメント参照）。この行は
/// 逆に公開 API（`run_wmma_tf32`）経由で正しく staged カーネルを強制実行
/// できる: fixture のこの経路の形状は cp.async 16 バイト整列条件
/// （`n%4==0 && k%4==0`）を満たすよう選定済みであり、staged カーネルが
/// 利用可能な環境では `run_wmma_tf32` の 3 段選択が必ず staged 経路を
/// 選ぶ（`gemm.rs::run_wmma_tf32` ドキュメンテーションコメント参照）。
///
/// 参照値は `fandhe_ai_backend_cpu::matmul_reference_fma`（非量子化。
/// `docs/backend-cuda-real-device-testing.md` §5.3 が確認済みの意図的設計を
/// 踏襲する）。事前に `wmma_tf32_staged_available()` を assert し、staged
/// カーネルが実際に利用可能な環境で計測していることを保証してから実行する
/// （既存テスト `gemm_wmma_tf32_staged.rs` と同じ考え方）。
fn check_wmma_tf32_staged_baseline(gemm: &CudaGemm, baseline: &ParityBaseline) {
    assert!(
        gemm.wmma_tf32_staged_available(),
        "{}: staged kernel must be available on this ignored test runner (reason: {:?})",
        baseline.context,
        gemm.wmma_tf32_staged_unavailable_reason()
    );

    let mut rng = bench_harness::rng::Xorshift64Star::new(baseline.seed);
    let a = rng.fill_vec((baseline.m as usize) * (baseline.k as usize));
    let b = rng.fill_vec((baseline.k as usize) * (baseline.n as usize));

    let mut c_ref = vec![0.0f32; (baseline.m as usize) * (baseline.n as usize)];
    fandhe_ai_backend_cpu::matmul_reference_fma(
        &a,
        &b,
        &mut c_ref,
        baseline.m as usize,
        baseline.n as usize,
        baseline.k as usize,
    )
    .expect("matmul_reference_fma shape validation must pass for well-formed baseline input");

    let c_gpu = gemm
        .run_wmma_tf32(&a, &b, baseline.m, baseline.n, baseline.k)
        .expect("CudaGemm::run_wmma_tf32 must succeed on a compute capability >= 8.0 test runner");

    let report =
        fandhe_ai_backend_cpu::compare(&c_gpu, &c_ref).expect("shape must match baseline fixture");

    assert_no_parity_regression(baseline.context, &report, baseline);
}

/// f16 経路（`mma_f16`）1 行の非後退検査。
///
/// 参照値は「f16→f32→`matmul_reference_fma`→f16 丸め→f32」の量子化込み
/// 経路（`tests/cpu_cuda_mma_parity.rs::assert_mma_f16_parity` と同一手順。
/// GPU 側エピローグ store の丸めを参照側にも反映させる）。
fn check_mma_f16_baseline(gemm: &CudaMmaGemm, baseline: &ParityBaseline) {
    let mut rng = bench_harness::rng::Xorshift64Star::new(baseline.seed);
    let a_f16: Vec<f16> = rng.fill_vec_f16((baseline.m as usize) * (baseline.k as usize));
    let b_f16: Vec<f16> = rng.fill_vec_f16((baseline.k as usize) * (baseline.n as usize));

    let a_f32: Vec<f32> = a_f16.iter().map(|x| x.to_f32()).collect();
    let b_f32: Vec<f32> = b_f16.iter().map(|x| x.to_f32()).collect();
    let mut c_ref_f32 = vec![0.0f32; (baseline.m as usize) * (baseline.n as usize)];
    fandhe_ai_backend_cpu::matmul_reference_fma(
        &a_f32,
        &b_f32,
        &mut c_ref_f32,
        baseline.m as usize,
        baseline.n as usize,
        baseline.k as usize,
    )
    .expect("matmul_reference_fma shape validation must pass for well-formed baseline input");
    let c_ref_rounded: Vec<f32> = c_ref_f32
        .iter()
        .map(|&x| f16::from_f32(x).to_f32())
        .collect();

    let c_gpu_f16 = gemm
        .run_f16(&a_f16, &b_f16, baseline.m, baseline.n, baseline.k)
        .expect("CudaMmaGemm::run_f16 must succeed on CUDA-equipped test runner");
    let c_gpu_f32: Vec<f32> = c_gpu_f16.iter().map(|x| x.to_f32()).collect();

    let report = fandhe_ai_backend_cpu::compare(&c_gpu_f32, &c_ref_rounded)
        .expect("shape must match baseline fixture");
    assert_no_parity_regression(baseline.context, &report, baseline);
}
