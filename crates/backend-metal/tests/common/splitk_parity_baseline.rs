//! split-K 2 パス GEMM（イシュー #1474）の parity 非後退契約のベースライン fixture と検査ユーティリティ。
//!
//! # 位置づけ
//!
//! split-K 経路（`MetalGemm::dispatch_split_k_strided_prepared*`）は K を `partitions` 個の区間へ分割して
//! 独立に部分和（f32・FMA 連鎖）を求め、固定順序 Neumaier 補償和で結合する。単一の連続 K ループで累積する
//! classic 経路とは加算の結合順序が異なるため丸め誤差も異なる。実機実測（`docs/perf/metal-gemm-splitk-two-pass.md`
//! §5）では、classic 経路は全対象形状で CPU 参照（`matmul_reference_fma`）と bit 完全一致するが、split-K 経路は
//! 対象 11 形状（`docs/backend-metal-splitk-decision.md` §3 の 9 形状 + K 端数境界 2 形状）× NN/NT/TN/TT の大半で
//! REQ-2 統一複合判定の要素単位 fail が 1〜8 件／1024〜16384 要素発生する。`partitions=2` でも発生する分割そのものに
//! 起因する構造的特性で、縮約アルゴリズムの改善では解消できない（§5.2）。
//!
//! 本モジュールは、REQ-2 追記（`docs/spec/archive/04-requirements.pre-behavior.md`。厳密ゼロ fail が成立しない形状は実測 baseline
//! 非後退方式を受け入れ判定とする）と同型の非後退契約を提供する（`crates/backend-cuda/tests/common/parity_baseline.rs`
//! と同型）。閾値定数（`RELATIVE_TOLERANCE`/`ABSOLUTE_RESCUE_THRESHOLD`）は変更せず、
//! `fandhe_ai_backend_cpu::parity::compare` の集計（`fail_count`・`mean_abs_diff`・`max_abs_diff`・`max_rel_err`）が
//! 実測ベースラインを上回らないかだけを検査する。
//!
//! 承認状況（イシュー #1511。`docs/backend-metal-splitk-parity-judgment-decision.md` §7）: baseline 方式の適用拡張・
//! 対象 11 形状への一律適用・`BASELINES` の 11 行を承認済み ceiling とすることが承認済み。これより緩める上方更新は
//! 改めてユーザー承認が必要（`assert_no_split_k_parity_regression` の doc 参照）。本番経路（`MetalBackendOps::gemm`）は
//! 既定で split-K 経路を選択する（`crate::split_k_runtime` で無効化可。`docs/backend-metal-splitk-decision.md` §5）。

#![allow(dead_code)] // テストファイルごとに使う関数が異なるため。

use fandhe_ai_backend_cpu::parity::CompareReport;

/// 経路・形状ごとの記録済みベースライン 1 行。
///
/// `total`/`baseline_fail_count`/各 ceiling は、本イシュー（#1474）の
/// 実機実測（Apple M4 Max。`docs/perf/logs/metal-gemm-splitk-two-pass-1474/`）
/// からの転記であり推定値は含まない。4 種の転置パターン（NN/NT/TN/TT）は
/// 論理的に同一の行列積を異なる物理レイアウトで計算するだけであり、実測でも
/// 常に同一の集計値になることを確認済みのため、`(m, n, k)` 単位で 1 行のみ
/// 持つ（転置パターンでは分岐しない）。
#[derive(Debug, Clone, Copy)]
pub struct SplitKParityBaseline {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub total: usize,
    pub baseline_fail_count: usize,
    /// 表記丸め対応の天井値（実測値の表示桁の最終桁を切り上げた値。
    /// tolerance 定数の緩和ではなく表記丸め誤差の吸収のみ）。
    pub baseline_mean_abs_diff_ceiling: f64,
    pub baseline_max_abs_diff_ceiling: f64,
    pub baseline_max_rel_err_ceiling: f64,
}

/// 記録済みベースライン一覧（`docs/perf/metal-gemm-splitk-two-pass.md` §5
/// の表・11 行。`docs/backend-metal-splitk-decision.md` §3 の対象 9 形状 +
/// K 端数境界 2 形状）。
///
/// 出典: イシュー #1474 の Apple M4 Max 実機実測。承認記録: `docs/backend-metal-splitk-parity-judgment-decision.md`
/// §7 の表（実測値・ceiling とも本 11 行と一致）・`docs/perf/metal-gemm-splitk-two-pass.md` §5.3 の全数実測結果表。
/// 未計測形状の行追加は実機実測とセットでのみ行う（推定値の捏造をしない）。
pub static BASELINES: &[SplitKParityBaseline] = &[
    SplitKParityBaseline {
        m: 32,
        n: 32,
        k: 2048,
        total: 1024,
        baseline_fail_count: 0,
        baseline_mean_abs_diff_ceiling: 1.0e-5,
        baseline_max_abs_diff_ceiling: 9.0e-5,
        baseline_max_rel_err_ceiling: 3.0e-4,
    },
    SplitKParityBaseline {
        m: 32,
        n: 32,
        k: 4096,
        total: 1024,
        baseline_fail_count: 0,
        baseline_mean_abs_diff_ceiling: 2.0e-5,
        baseline_max_abs_diff_ceiling: 3.0e-4,
        baseline_max_rel_err_ceiling: 2.0e-4,
    },
    SplitKParityBaseline {
        m: 32,
        n: 32,
        k: 8192,
        total: 1024,
        baseline_fail_count: 1,
        baseline_mean_abs_diff_ceiling: 4.0e-5,
        baseline_max_abs_diff_ceiling: 4.0e-4,
        baseline_max_rel_err_ceiling: 1.2e-3,
    },
    SplitKParityBaseline {
        m: 64,
        n: 64,
        k: 2048,
        total: 4096,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 1.0e-5,
        baseline_max_abs_diff_ceiling: 1.0e-4,
        baseline_max_rel_err_ceiling: 4.0e-3,
    },
    SplitKParityBaseline {
        m: 64,
        n: 64,
        k: 4096,
        total: 4096,
        baseline_fail_count: 0,
        baseline_mean_abs_diff_ceiling: 2.0e-5,
        baseline_max_abs_diff_ceiling: 3.0e-4,
        baseline_max_rel_err_ceiling: 8.0e-4,
    },
    SplitKParityBaseline {
        m: 64,
        n: 64,
        k: 8192,
        total: 4096,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 4.0e-5,
        baseline_max_abs_diff_ceiling: 4.0e-4,
        baseline_max_rel_err_ceiling: 2.3e-3,
    },
    SplitKParityBaseline {
        m: 128,
        n: 128,
        k: 2048,
        total: 16384,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 1.0e-5,
        baseline_max_abs_diff_ceiling: 1.2e-4,
        baseline_max_rel_err_ceiling: 3.4e-3,
    },
    SplitKParityBaseline {
        m: 128,
        n: 128,
        k: 4096,
        total: 16384,
        baseline_fail_count: 8,
        baseline_mean_abs_diff_ceiling: 2.0e-5,
        baseline_max_abs_diff_ceiling: 1.7e-4,
        baseline_max_rel_err_ceiling: 8.6e-3,
    },
    SplitKParityBaseline {
        m: 128,
        n: 128,
        k: 8192,
        total: 16384,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 4.0e-5,
        baseline_max_abs_diff_ceiling: 4.0e-4,
        baseline_max_rel_err_ceiling: 1.7e-3,
    },
    SplitKParityBaseline {
        m: 64,
        n: 64,
        k: 2056,
        total: 4096,
        baseline_fail_count: 1,
        baseline_mean_abs_diff_ceiling: 1.0e-5,
        baseline_max_abs_diff_ceiling: 1.3e-4,
        baseline_max_rel_err_ceiling: 1.3e-3,
    },
    SplitKParityBaseline {
        m: 128,
        n: 128,
        k: 2064,
        total: 16384,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 1.0e-5,
        baseline_max_abs_diff_ceiling: 1.3e-4,
        // この形状は真値が 0 近傍の要素で桁落ちが起きやすく相対誤差の
        // 外れ値が大きい（実測 max_rel_err=0.1309）。abs diff 自体は他行
        // と同水準に小さく、桁落ちに起因する相対誤差の性質として想定
        // 範囲内（`docs/perf/metal-gemm-splitk-two-pass.md` §5.3）。
        baseline_max_rel_err_ceiling: 0.14,
    },
];

/// `(m, n, k)` に対応するベースライン行を探す。見つからなければ `None`
/// （未登録形状での呼び出しは呼び出し側で明示的に扱う。fail-open で
/// 素通りさせない）。
/// `gemm_bias_act` 融合カーネル（classic 経路）と `MetalBackendOps::gemm`→`add`→act の非融合合成
/// （`dispatch_auto` 経由。split-K 到達形状では split-K 2 パス経路）の Metal 内比較に対する記録済み
/// ベースライン（`tests/gemm_bias_act_parity.rs` 専用。CPU 参照との比較ではない）。
///
/// split-K 本番結線（既定有効）後は、split-K 到達形状で合成腕が split-K 経路を通るため融合腕と厳密ゼロ
/// fail を満たさない（K 分割に由来する既知特性。`docs/perf/metal-gemm-splitk-two-pass.md` §5.5）。#1511 承認の
/// baseline 非後退方式をこの比較にも適用する（`docs/backend-metal-splitk-decision.md` §5）。[`BASELINES`]
/// （CPU 参照・11 形状・別シード）とは入力が異なるため独立の表とし、`splitk_parity_baseline_contract.rs` の
/// 11 行契約には含めない。
///
/// 出典: Apple M4 Max 実機実測（`cargo test -p fandhe-ai-backend-metal --release --test gemm_bias_act_parity --
/// --ignored --nocapture`。シード a=510/b=511/bias=512・Relu）: `fail_count=2/4096, max_abs_diff=1.411e-4,
/// max_rel_err=1.497e-3, mean_abs_diff=8.515e-6`。ceiling は表示桁の最終桁を切り上げた値。
pub static FUSED_VS_COMPOSED_BASELINES: &[SplitKParityBaseline] = &[SplitKParityBaseline {
    m: 64,
    n: 64,
    k: 4096,
    total: 4096,
    baseline_fail_count: 2,
    baseline_mean_abs_diff_ceiling: 8.52e-6,
    baseline_max_abs_diff_ceiling: 1.42e-4,
    baseline_max_rel_err_ceiling: 1.50e-3,
}];

/// `gemm_bias_act` 融合 vs 非融合合成（Metal 内）比較のベースラインを
/// `(m, n, k)` で検索する。`None` なら従来どおり厳密ゼロ fail 判定
/// （`assert_parity`）を適用する。
pub fn find_fused_vs_composed_baseline(
    m: usize,
    n: usize,
    k: usize,
) -> Option<&'static SplitKParityBaseline> {
    FUSED_VS_COMPOSED_BASELINES
        .iter()
        .find(|b| b.m == m && b.n == n && b.k == k)
}

pub fn find_baseline(m: usize, n: usize, k: usize) -> Option<&'static SplitKParityBaseline> {
    BASELINES.iter().find(|b| b.m == m && b.n == n && b.k == k)
}

/// `report` が `baseline` を後退していないか検査する（`total` 一致・
/// `fail_count`／`mean_abs_diff`／`max_abs_diff`／`max_rel_err` の 4 点が
/// いずれもベースライン以下）。tolerance 定数（`RELATIVE_TOLERANCE`/
/// `ABSOLUTE_RESCUE_THRESHOLD`）自体には一切触れない
/// （`fandhe_ai_backend_cpu::parity::compare` の出力をそのまま比較する
/// だけ）。
pub fn assert_no_split_k_parity_regression(
    context: &str,
    report: &CompareReport,
    baseline: &SplitKParityBaseline,
) {
    assert_eq!(
        report.total, baseline.total,
        "{context}: total 要素数が記録済みベースライン（{}）と一致しません（実測={}）。\
         形状・シードが変わっていないか確認してください。",
        baseline.total, report.total
    );
    assert!(
        report.fail_count <= baseline.baseline_fail_count,
        "{context}: fail_count が記録済みベースライン（{}）を後退しています（実測={}）。",
        baseline.baseline_fail_count,
        report.fail_count
    );
    assert!(
        report.mean_abs_diff <= baseline.baseline_mean_abs_diff_ceiling,
        "{context}: mean_abs_diff が記録済みベースライン天井（{:.6e}）を後退しています\
         （実測={:.6e}）。",
        baseline.baseline_mean_abs_diff_ceiling,
        report.mean_abs_diff
    );
    assert!(
        report.max_abs_diff <= baseline.baseline_max_abs_diff_ceiling,
        "{context}: max_abs_diff が記録済みベースライン天井（{:.6e}）を後退しています\
         （実測={:.6e}）。",
        baseline.baseline_max_abs_diff_ceiling,
        report.max_abs_diff
    );
    assert!(
        report.max_rel_err <= baseline.baseline_max_rel_err_ceiling,
        "{context}: max_rel_err が記録済みベースライン天井（{:.6e}）を後退しています\
         （実測={:.6e}）。",
        baseline.baseline_max_rel_err_ceiling,
        report.max_rel_err
    );
}
