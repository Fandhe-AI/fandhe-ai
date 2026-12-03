//! parity 非後退契約（イシュー #491・GEMM 性能改善ツリー B-0・親 #490）のベースライン fixture と検査
//! ユーティリティ。
//!
//! # 位置づけ
//!
//! `wmma_tf32`・`wmma_tf32_opt`・`mma_f16` 系経路は REQ-2 統一複合判定
//! （`fandhe_ai_backend_cpu::RELATIVE_TOLERANCE`/`ABSOLUTE_RESCUE_THRESHOLD`）で恒常 fail の既知状態にある
//! （`docs/backend-cuda-real-device-testing.md` §5.3 に実測記録済み）。カーネル改修は「parity green」を
//! 受け入れ条件にできないため、「fail 比率・平均絶対誤差が記録済みベースラインを上回らない」ことを機械検査する
//! **非後退契約**を提供する。判定式・閾値定数は変更せず、`fandhe_ai_backend_cpu::parity` を呼ぶだけで複製しない。
//!
//! # tolerance 定数との区別
//!
//! `baseline_fail_count`/`baseline_mean_abs_diff_ceiling` は tolerance 定数とは**別の概念**である。
//! tolerance 定数は 1 要素あたりの合否判定式そのもの、baseline の 2 値は判定式を通した後の集計結果が既知の
//! 恒常 fail 状態から悪化していないかを見る非後退の上限である（`assert_no_parity_regression` は
//! `report.total`・`fail_count`・`mean_abs_diff` 等の比較のみを行い、tolerance 定数には触れない。
//! `tolerance_constants_are_pinned` が定数の無断変更を bit 等値で検知する）。この非後退基準は #491 の
//! 受け入れ基準に明記されたユーザー承認済みの仕様である。上方更新（緩和）はユーザー承認必須
//! （`docs/perf/cuda-parity-baseline.md` §6「ベースライン更新規約」）。
//!
//! 各テストファイルは `mod common;` で本モジュールを共有する。正本ドキュメントは
//! `docs/perf/cuda-parity-baseline.md`（更新規約・出典・実測環境）。

#![allow(dead_code)] // テストファイルごとに使う関数・定数が異なるため。

/// 非後退契約の対象経路（Issue #491 が対象とする経路。イシュー #500 で
/// `WmmaTf32Staged` を追加し 4 経路とした）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityPath {
    /// `CudaGemm::run_wmma_tf32`（基本 WMMA(TF32) カーネル）。
    WmmaTf32,
    /// opt カーネル（`__syncthreads()` ベース・共有メモリタイル最適化。TASK-11.1d・#63）**単独**の
    /// 非後退ゲート。
    ///
    /// `run_wmma_tf32`（公開 API）は TF32 opt-staged カーネル（cp.async 多段パイプライン）が利用可能かつ
    /// cp.async 16 バイト整列条件（`n%4==0 && k%4==0`）を満たす形状では staged 経路を最優先で選ぶ
    /// （`gemm.rs::run_wmma_tf32` 3 段選択）ため、公開 API 経由では opt カーネル単独を強制実行できない。
    /// そこでこの行の検査は公開 API を経由せず、
    /// `fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_opt_kernel_parity_does_not_regress`
    /// （`src/gemm.rs` 内のライブラリ単体テスト。private field `CudaGemm::wmma_tf32_opt`・private fn
    /// `run_wmma_tf32_opt_kernel` へ同一モジュール内から直接アクセスし、3 段選択を経由せず opt カーネルを
    /// 強制実行する）で行う（基本版カーネル専用ゲート `wmma_tf32_basic_kernel_parity_does_not_regress` と
    /// 同型。`tests/parity_nonregression.rs` はこの経路を検査しない）。
    ///
    /// 判定方式は形状別: 9 形状中 8 形状（1x1x1 を除く全て）を本ゲートで検査する。GB10 実機実測で 8 形状は
    /// TF32 丸めに由来する既知の非ゼロ fail_count を持ち（opt/basic bit-identical・sm_86/GB10 世代間差分なし。
    /// `docs/perf/cuda-tensor-core-tolerance-opt-remeasurement.md` §5〜§7）、厳密ゼロ fail 判定は成立しない
    /// （カーネルのバグではない）。ゼロ fail が成立するのは 1x1x1（sub-K-tile）のみで、これは
    /// `wmma_tf32_opt_kernel_matches_reference_across_shapes`・`wmma_tf32_opt_kernel_k4096_stress`
    /// （いずれも `src/gemm.rs`）が `fandhe_ai_backend_cpu::assert_parity` で検査する。
    /// tolerance 定数は変更しない（`docs/perf/cuda-parity-baseline.md` §9.11）。
    WmmaTf32Opt,
    /// opt-staged カーネル（cp.async 多段パイプライン・fragment 先読み。
    /// イシュー #500）単独の非後退ゲート。
    ///
    /// `run_wmma_tf32`（公開 API）は staged カーネルが利用可能かつ整列
    /// 条件を満たす形状では staged 経路を最優先で選ぶため、`WmmaTf32Opt`
    /// とは逆に、この経路は公開 API 経由（`tests/parity_nonregression.rs::
    /// check_wmma_tf32_staged_baseline`）で正しく強制実行できる（事前に
    /// `wmma_tf32_staged_available()` を assert し、整列条件を満たす形状を
    /// 選ぶ）。
    ///
    /// 現時点では実機未到達のため記録値は未確定
    /// （`ParityBaseline::baseline_provenance_unconfirmed == true`）で
    /// あり、fail-closed 契約（`assert_no_parity_regression`）により実機
    /// 実行のたびに fail し続ける。実機再測定でのフォローアップはイシュー
    /// #502（Phase B 完了時点の f32/f16 再計測）へ引き継ぐ。
    WmmaTf32Staged,
    /// `CudaMmaGemm::run_f16`（`mma.sync`/`ldmatrix`/`cp.async` 経路）。
    MmaF16,
    /// `CudaWmmaGemm::run_f16`（**実効経路**）。`wmma_f16_opt` が `CudaWmmaGemm::new` 時点でコンパイル・
    /// ロードに成功していれば自動的にそちらが選ばれ、`None` の場合のみ基本版〈`wmma_f16`〉へ
    /// フォールバックする。`gemm_wmma.rs::CudaWmmaGemm::run_f16` はこの選択を公開せず、basic／opt を
    /// 強制実行する経路もない〈`CudaGemm`〈TF32〉の `wmma_tf32`／`wmma_tf32_opt` private field 経由の
    /// 強制実行とは異なる〉ため、本パスは常に「その時点で実際に選ばれた経路」の値を記録する。
    ///
    /// 記録テストは `tests/cpu_cuda_wmma_parity.rs::wmma_f16_k4096_stress`（256×256×4096・seed=8888）と
    /// `tests/gemm_wmma_f16_opt.rs::wmma_f16_opt_k4096_stress`（同・seed=8889）。両テストとも同一の公開 API
    /// `run_f16` を呼ぶのみ（`run_f16_opt` という関数は存在しない）で、GB10 実機では opt カーネルが
    /// ロード済みのため、どちらも同一の opt 経路を別シードで測った値である。basic 単独を強制実行する経路が
    /// 本クレートにないため、basic／opt を別 `ParityPath` に分けない。将来 basic 強制実行 API
    /// （`CudaGemm` の TF32 経路と同型の private field 経由アクセス）を追加した場合は独立した
    /// `ParityPath` へ再分離すること（`docs/perf/cuda-parity-baseline.md` §10.8 参照）。
    ///
    /// 本体テストは `assert_parity`（REQ-2 受け入れ条件）を維持したまま、非後退監視を
    /// `wmma_f16_k4096_stress_non_regression`・`wmma_f16_opt_k4096_stress_non_regression` として別テストで併設する
    /// （元の受け入れ条件は置き換えない設計。`docs/perf/cuda-parity-baseline.md` §10.4 参照）。
    WmmaF16,
    /// `gemm_auto::run_specialized_mma_f16`（`internal-diagnostics` feature 限定の shape 特化 `mma_f16`
    /// カーネル。`CompiledDims::{DYNAMIC_ALL, STATIC_NK, STATIC_MNK}` の 3 プリセットで NVRTC コンパイル）と
    /// CPU 参照実装（f16→f32→`matmul_reference_fma`→f16 丸め→f32。
    /// `tests/specialized_mma_parity.rs::cpu_reference_f32`）との非後退ゲート（イシュー #1161）。
    ///
    /// - 判定方式: CPU 参照検査対象 8 形状 × 3 プリセットのうち、GB10 実機 sweep
    ///   （`docs/perf/logs/specialized-mma-f16-sweep-1159/`・2 回実行で全値完全一致）で `(256, 512, 1024)` の
    ///   3 プリセットのみが `fail_count=30/131072` の恒常非ゼロ fail を示した。他 7 形状は 3 プリセットとも
    ///   ゼロ fail のため厳密判定（`fandhe_ai_backend_cpu::assert_parity`）を維持し、本経路は
    ///   `(256,512,1024)` の 3 行のみを保持する。
    /// - 3 行の統計が同一の理由: shape 特化は `#define` の焼き込みのみで演算命令列・累算順序を変えない
    ///   bit 一致契約（`kernels_mma.rs` 冒頭コメント）を持ち、既定カーネルと bit 一致する。統計値は
    ///   完全同一だが、プリセットごとに独立した非後退監視を維持する意図した冗長なので統合しない。
    /// - 未確定の事実: #1155 の GB10 実機切り分け（f16 丸め由来か機能欠陥かの判定）は未実施。「機能欠陥では
    ///   ない」は、bit 一致検査の pass・fail 率約 0.02%（30/131072）・`p999_abs_diff=0` と、
    ///   `WmmaTf32Opt`・`MmaTf32` の同種事象との類推に基づく推定であり、確定した事実ではない。
    ///
    /// baseline 行の追加はユーザー承認必須（`security.md`「ガードレール閾値・テスト許容誤差の変更は人間の
    /// 承認を経る」）。承認値は #1161 のコメントに記録済み。tolerance 定数・カーネル実装は変更しない。
    SpecializedMmaF16,
    /// `CudaMmaTf32Gemm::run_tf32`（生 `mma.sync`(m16n8k8)/`ldmatrix`/`cp.async` 経路）と CPU f32 参照実装
    /// （`matmul_reference_fma`）との非後退ゲート。
    ///
    /// GB10 実機（2 回実行で全値完全一致）の切り分け: 入力を TF32 RNA へ事前丸めした CPU 参照との比較では
    /// 16×8×8・64×64×64 が 0 fail（機能欠陥なし）、512×512×512・K=4096 の残差は累算順序差レベルで、
    /// fail 座標にフラグメント境界への偏りはなかった。一方 `run_tf32` は起動前検証で `n%4==0 && k%4==0` の
    /// 整列制約を課すため（`run_tf32_rejects_misaligned_shape_without_launch` 参照）、最小形状 4×4×4
    /// （K=4 の単一累算のみ）でも 2/16 fail が生じる。したがって `mma_tf32` vs CPU 参照の組合せには、
    /// 厳密ゼロ fail 判定が成立する形状が存在しない（TF32 丸め由来であり機能欠陥ではない）。よって全形状を
    /// baseline 非後退方式で検査する（詳細は `docs/perf/cuda-parity-baseline.md` §11）。
    MmaTf32,
    /// `CudaMmaTf32Gemm::run_tf32` と `CudaGemm::run_wmma_tf32`（staged 経路）の GPU-GPU 相互一致の
    /// 非後退ゲート。
    ///
    /// mma.sync と staged WMMA は K 分割・命令列（累算順序）が異なるため bit-identical は期待しない契約とする
    /// （bit-identical が成立するのは同一 FMA 順序を持つ opt/basic カーネル間のみ。#995）。GB10 実機で
    /// 512×512×512・K=4096 は非ゼロ fail（TF32 丸め由来）、他 7 形状（64×64×64 等）はゼロ fail
    /// （4×4×4 は bit 一致）だったため、512×512×512・K=4096 の 2 行のみを本非後退ゲートで検査し、
    /// 残り 7 形状は引き続き `fandhe_ai_backend_cpu::assert_parity`（厳密ゼロ fail 判定）で検査する。
    MmaTf32VsWmmaStaged,
    /// facade `matmul_low_precision(.., F16)`（`fandhe_ai_autodiff::
    /// low_precision_ops`）を `tape_for(Device::Cuda(0))` で実行した結果と、
    /// 同じ Op を CPU tape で実行した結果との非後退ゲート（イシュー #3617）。
    ///
    /// **`MmaF16` と分ける理由**: 入力は f32 の `fill_vec`（lhs=seed・
    /// rhs=seed+1）で、参照は CPU tape の `matmul_low_precision(F16)` である。
    /// `check_mma_f16_baseline` は `fill_vec_f16` 入力＋`matmul_reference_fma`
    /// 参照の別経路であり、同じ行に混ぜると入力・参照の違いで誤 fail する。
    /// GB10 で `f16:Mma`（`mma.sync`）経路に乗る 512³・1024³・256×256×1024 が
    /// 統一複合判定で fail≠0（厳密ゼロ fail が成立しない）のため baseline 方式
    /// とする。厳密ゼロ fail が成立する 5 形状（64³・128³・256³・128×128×100・
    /// 65×63×33）は本経路に含めない。
    ///
    /// 検査を担うのは `crates/facade/tests/low_precision_ops_backend_parity.rs::
    /// cuda_low_precision_matmul_f16_nonzero_fail_shapes_do_not_regress`
    /// （本モジュールを `#[path]` で取り込む。`parity_nonregression.rs` の
    /// `CudaGemm`／`CudaMmaGemm` からは到達できないため同ファイルでは除外）。
    /// 形・値の出典・ceiling の型・baseline の値は所有者承認済み（イシュー #3617 のコメントに記録）。
    FacadeLowPrecisionMatmulF16,
}

impl std::fmt::Display for ParityPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            ParityPath::WmmaTf32 => "wmma_tf32",
            ParityPath::WmmaTf32Opt => "wmma_tf32_opt",
            ParityPath::WmmaTf32Staged => "wmma_tf32_staged",
            ParityPath::MmaF16 => "mma_f16",
            ParityPath::WmmaF16 => "wmma_f16",
            ParityPath::SpecializedMmaF16 => "specialized_mma_f16",
            ParityPath::MmaTf32 => "mma_tf32",
            ParityPath::MmaTf32VsWmmaStaged => "mma_tf32_vs_wmma_tf32_staged",
            ParityPath::FacadeLowPrecisionMatmulF16 => "facade_low_precision_matmul_f16",
        };
        f.write_str(s)
    }
}

/// 経路・形状ごとの記録済みベースライン 1 行。
///
/// `total`/`baseline_fail_count`/`baseline_mean_abs_diff_ceiling` は
/// `docs/backend-cuda-real-device-testing.md` §5.3（DGX Spark GB10・sm_121
/// 実機実測）からの転記であり、推定値は含まない。各行の出典・実測日は
/// `docs/perf/cuda-parity-baseline.md` の表に対応する。
#[derive(Debug, Clone, Copy)]
pub struct ParityBaseline {
    pub path: ParityPath,
    pub context: &'static str,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub seed: u64,
    pub total: usize,
    pub baseline_fail_count: usize,
    /// 表記丸め対応の天井値（`docs/perf/cuda-parity-baseline.md` §「表記丸め
    /// 対応」）。§5.3 記録値の最終桁を切り上げた値を格納する（許容誤差
    /// 〈tolerance 定数〉の緩和ではなく、表記丸め誤差の吸収のみ。判定式・
    /// 閾値定数は一切変更しない）。
    pub baseline_mean_abs_diff_ceiling: f64,
    /// この行の記録値が「意図したカーネル版で実測されたか」の provenance 保証が取れていない場合に `true`。
    /// `WmmaTf32Staged` 行のように実機未到達で数値未確定の行にも使う。
    ///
    /// **fail-closed 契約**: `true` の行は `assert_no_parity_regression` が判定を試みず**必ず panic する**
    /// （黙って skip しない。skip すると非後退ゲートが機能していないのに green に見える）。
    /// - `WmmaTf32`（基本版）行: 記録元テストが opt カーネル可用性を確認せず `run_wmma_tf32` を呼んだため、
    ///   記録値が opt カーネルの実測結果である可能性が高い。基本版専用の実測経路
    ///   （`fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_basic_kernel_parity_does_not_regress`。
    ///   `src/gemm.rs` 内のライブラリ単体テスト）とは fail_count・mean_abs_diff の分布が異なり、
    ///   false-fail と false-pass の両方が生じる。
    /// - `WmmaTf32Staged` 行: 実機未到達で記録値そのものが存在しない（推定値の捏造をしない。
    ///   `docs/perf/cuda-parity-baseline.md` §6「ベースライン更新規約」）。
    ///
    /// 実機再測定で不確実性を解消したら `false` へ更新し、各経路専用の実測値へ差し替える。それまでは
    /// 該当行を含む実機必須テストは実行のたびに fail し続ける（意図した挙動。
    /// `docs/backend-cuda-real-device-testing.md` §5.3・§7 参照）。
    pub baseline_provenance_unconfirmed: bool,
    /// `max_abs_diff` の非後退天井値。`baseline_mean_abs_diff_ceiling` は全要素の平均しか見ないため、
    /// fail_count・平均が変わらないまま特定の 1 要素だけ誤差が急増する回帰（外れ値の悪化）を検出できない。
    /// 本フィールドは `report.max_abs_diff` の非後退上限を追加で検査してこの盲点を塞ぐ。実測値のみから
    /// 確定する（`docs/perf/cuda-parity-baseline.md` §6「ベースライン更新規約」と同じ「推定値記入禁止」方針。
    /// 表記丸め対応は `baseline_mean_abs_diff_ceiling` と同じ「表示桁の最終桁 +1」方式）。
    /// `None` は「未実測」で、当該項目の検査を fail-open ではなく明示的にスキップする
    /// （`assert_no_parity_regression` は `Some` の場合のみ検査し、判定自体は他の項目で引き続き行う）。
    pub baseline_max_abs_diff_ceiling: Option<f64>,
    /// `max_rel_err` の非後退天井値。`baseline_max_abs_diff_ceiling` と
    /// 同じ根拠・同じ方式（実測値のみ・表記丸め対応・`None` は未実測）。
    /// 相対誤差の外れ値悪化（絶対誤差は小さいが真値も小さいセルでの相対
    /// 誤差急増）を検出する。
    pub baseline_max_rel_err_ceiling: Option<f64>,
}

/// 記録済みベースライン一覧（`docs/perf/cuda-parity-baseline.md` の表）。経路別の行は各 `ParityPath` を参照。
///
/// 出典: `docs/backend-cuda-real-device-testing.md` §5.3（DGX Spark GB10・
/// sm_121・2026 年 8 月時点実測）。§5.3 の記録は `assert_parity` が最初の
/// fail で panic する契約のため「各テストで最初に fail した (形状, シード)
/// の値」のみが実測されている。未計測形状の行追加は実機実測とセットでのみ
/// 行う（推定値の捏造をしない。`docs/perf/cuda-parity-baseline.md`
/// 「ベースライン更新規約」）。
pub static BASELINES: &[ParityBaseline] = &[
    // wmma_tf32: 形状網羅の最小ケース（32x32x32、seed=2000）。
    // `tests/gemm_wmma_tf32.rs::wmma_tf32_matches_reference_across_shapes` の
    // 先頭ケース（`assert_wmma_tf32_parity(&gemm, ctx, 2000 + 0, 32, 32, 32)`）。
    //
    // 既知の限界は解消済み（イシュー #1106・GB10 実機実測）: 記録元
    // （`run_wmma_tf32`。opt 可用なら opt 優先）が実際に opt カーネルを
    // 計測していた可能性を懸念していたが、基本版カーネル専用の単体テスト
    // （`fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_basic_kernel_parity_does_not_regress`。
    // `src/gemm.rs`。private field 経由で 3 段選択を経由せず基本版
    // カーネルを直接強制実行）を DGX Spark GB10（sm_121・CUDA 13.0）実機で
    // release 2 回実行し、いずれも fail_count=154/1024・
    // mean_abs_diff=3.697936e-4 の完全一致を確認した（実行間の値の安定性
    // 確認込み。#726 の前例と同じ手順）。この実測値は記録済みの値
    // （opt 実測の疑いがあったもの）と一致しており、基本版・opt カーネルが
    // 同一の parity 分布を持つという #995 の GB10 実測結果（basic/opt/staged
    // 数値完全一致）を裏付ける。よって既存の記録値をそのまま確定値として
    // 採用し `baseline_provenance_unconfirmed: false` へ更新する（推定値の
    // 記入ではなく実測による確認。詳細は
    // `docs/backend-cuda-real-device-testing.md` §5.3・
    // `docs/perf/cuda-parity-baseline.md` §3「既知の限界」参照）。
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 32x32x32 seed=2000",
        m: 32,
        n: 32,
        k: 32,
        seed: 2000,
        total: 32 * 32,
        baseline_fail_count: 154,
        baseline_mean_abs_diff_ceiling: 3.699e-4,
        // イシュー #1106・GB10 実機実測で基本版カーネル専用の確定測定を
        // 完了（上記コメント参照）。provenance 不確実性は解消済み。
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.541e-3),
        baseline_max_rel_err_ceiling: Some(3.240e-2),
    },
    // wmma_tf32: K=4096 ストレスケース先頭（256x256x4096、seed=8888）。
    // `tests/gemm_wmma_tf32.rs::wmma_tf32_k4096_stress_poc_v2_5` の先頭呼出し。
    //
    // 既知の限界は解消済み（イシュー #1106）: 上の 32x32x32 行と同じ手順で
    // GB10 実機 release 2 回実行し、いずれも fail_count=10647/65536・
    // mean_abs_diff=4.476030e-3 の完全一致を確認した。記録済みの値と一致。
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 256x256x4096 seed=8888 (PoC-v2-5 stress)",
        m: 256,
        n: 256,
        k: 4096,
        seed: 8888,
        total: 256 * 256,
        baseline_fail_count: 10647,
        baseline_mean_abs_diff_ceiling: 4.477e-3,
        // イシュー #1106・GB10 実機実測で確定（上記コメント参照）。
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.321e-2),
        baseline_max_rel_err_ceiling: Some(1.945e0),
    },
    // wmma_tf32: 形状網羅の残り 7 ケース。
    //
    // 背景: `tests/gemm_wmma_tf32.rs::wmma_tf32_matches_reference_across_shapes`・
    // `wmma_tf32_k4096_stress_poc_v2_5` は `assert_parity`（厳密ゼロ fail 判定）の対象外とした。
    // GB10 実機実測で 64x64x64・128x128x128・512x512x512・64x96x128・17x23x19・33x31x65・
    // 512x512x4096（seed=0xFACADE）の 7 形状すべてが非ゼロ fail_count を持つ（`wmma_tf32_opt`・
    // `wmma_tf32_staged` と同じ TF32 丸めの既知の恒常特性）。ゼロ fail が成立するのは 1x1x1
    // （sub-K-tile）のみのため、本 7 行は `tests/gemm_wmma_tf32.rs::wmma_tf32_routed_path_baselines_do_not_regress`
    // （公開 API `run_wmma_tf32` 経由の非後退監視）の対象にする。
    // ceiling は §4「表記丸め対応」と同じ規約（表示 4 桁の最終桁 +1）で算出した。
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 64x64x64 seed=2001 (#1106 diagnostic)",
        m: 64,
        n: 64,
        k: 64,
        seed: 2001,
        total: 64 * 64,
        baseline_fail_count: 687,
        baseline_mean_abs_diff_ceiling: 5.542e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.618e-3),
        baseline_max_rel_err_ceiling: Some(1.102e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 128x128x128 seed=2002 (#1106 diagnostic)",
        m: 128,
        n: 128,
        k: 128,
        seed: 2002,
        total: 128 * 128,
        baseline_fail_count: 2559,
        baseline_mean_abs_diff_ceiling: 7.858e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(4.940e-3),
        baseline_max_rel_err_ceiling: Some(8.872e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 512x512x512 seed=2003 (#1106 diagnostic)",
        m: 512,
        n: 512,
        k: 512,
        seed: 2003,
        total: 512 * 512,
        baseline_fail_count: 42550,
        baseline_mean_abs_diff_ceiling: 1.565e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(9.248e-3),
        baseline_max_rel_err_ceiling: Some(1.991e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 64x96x128 seed=2004 (#1106 diagnostic)",
        m: 64,
        n: 96,
        k: 128,
        seed: 2004,
        total: 64 * 96,
        baseline_fail_count: 1027,
        baseline_mean_abs_diff_ceiling: 7.895e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.955e-3),
        baseline_max_rel_err_ceiling: Some(1.779e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 17x23x19 seed=2006 (#1106 diagnostic)",
        m: 17,
        n: 23,
        k: 19,
        seed: 2006,
        total: 17 * 23,
        baseline_fail_count: 52,
        baseline_mean_abs_diff_ceiling: 3.059e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.145e-3),
        baseline_max_rel_err_ceiling: Some(1.815e-2),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 33x31x65 seed=2007 (#1106 diagnostic)",
        m: 33,
        n: 31,
        k: 65,
        seed: 2007,
        total: 33 * 31,
        baseline_fail_count: 171,
        baseline_mean_abs_diff_ceiling: 5.599e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.315e-3),
        baseline_max_rel_err_ceiling: Some(3.965e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32,
        context: "wmma_tf32 512x512x4096 seed=0xFACADE (#1106 diagnostic)",
        m: 512,
        n: 512,
        k: 4096,
        seed: 0xFACADE,
        total: 512 * 512,
        baseline_fail_count: 42688,
        baseline_mean_abs_diff_ceiling: 4.464e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.609e-2),
        baseline_max_rel_err_ceiling: Some(1.974e0),
    },
    // wmma_tf32_opt: 512x512x512。記録元 `tensor_core_real_device.rs::tensor_core_parity_record` の TF32
    // 部分は事前に `wmma_tf32_opt_available()` を assert してから `gemm.run_wmma_tf32(...)` を計測
    // している（seed=0x7A0）。記録時点（staged カーネル追加前）は opt 可用性さえ確認すれば
    // `run_wmma_tf32` が実際に opt 経路を通ったが、以降は整列形状で staged が最優先になったため、
    // この記録値の非後退検査は公開 API 経由では行わず、
    // `fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_opt_kernel_parity_does_not_regress`（`src/gemm.rs`）が
    // private field 経由で opt カーネルを直接強制実行して検査する
    // （`ParityPath::WmmaTf32Opt` ドキュメンテーションコメント参照）。
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 512x512x512 seed=0x7A0 (tensor_core_parity_record)",
        m: 512,
        n: 512,
        k: 512,
        seed: 0x7A0,
        total: 512 * 512,
        baseline_fail_count: 42493,
        baseline_mean_abs_diff_ceiling: 1.575e-3,
        // opt 可用性を計測前に assert 済み（記録元コメント参照）。
        // provenance 不確実性なし。
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: None,
        baseline_max_rel_err_ceiling: None,
    },
    // wmma_tf32_opt: 形状網羅の先頭ケース（64x64x64、seed=3000）。
    // `tests/gemm_wmma_tf32_opt.rs::wmma_tf32_opt_matches_reference_across_shapes`
    // の先頭ケース（`assert_wmma_tf32_opt_parity(&gemm, ctx, 3000 + 0, 64, 64, 64)`）。
    //
    // 記録時点（#500 の staged カーネル追加前）は `gemm_wmma_tf32_opt.rs` が
    // opt 経路専用だったため provenance 不確実性はないが、上記 512x512x512
    // 行と同じ理由で非後退検査自体は `gemm.rs` の内部テストへ移設済み
    // （このコメントは記録値の provenance についてのみ言及し、現在の検査
    // 経路は `ParityPath::WmmaTf32Opt` ドキュメンテーションコメント参照）。
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 64x64x64 seed=3000",
        m: 64,
        n: 64,
        k: 64,
        seed: 3000,
        total: 64 * 64,
        baseline_fail_count: 699,
        baseline_mean_abs_diff_ceiling: 5.677e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.562e-3),
        baseline_max_rel_err_ceiling: Some(7.773e-1),
    },
    // wmma_tf32_opt: K=4096 ストレスケース先頭（512x512x4096、seed=0xC0FFEE）。
    // `tests/gemm_wmma_tf32_opt.rs::wmma_tf32_opt_k4096_stress` の先頭呼出し。
    // 上の 64x64x64 行と同じ理由で provenance 不確実性なし・検査経路は
    // `gemm.rs` の内部テストへ移設済み。
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 512x512x4096 seed=0xC0FFEE",
        m: 512,
        n: 512,
        k: 4096,
        seed: 0xC0FFEE,
        total: 512 * 512,
        baseline_fail_count: 43019,
        baseline_mean_abs_diff_ceiling: 4.464e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.409e-2),
        baseline_max_rel_err_ceiling: Some(1.999e0),
    },
    // wmma_tf32_opt: 形状網羅の残り 6 ケース。
    //
    // 背景: `fandhe_ai_backend_cuda::gemm::tests::wmma_tf32_opt_kernel_matches_reference_across_shapes`／
    // `wmma_tf32_opt_kernel_k4096_stress` は `assert_parity`（厳密ゼロ fail 判定）の対象外とした。
    // GB10 実機実測で 128x128x128・512x512x512（別シード）・63x65x33・65x63x17・64x96x256・
    // 4096x4096x4096 の 6 形状すべてが非ゼロ fail_count を持つ（TF32 丸めによる既知の恒常特性。
    // opt/basic カーネルで bit-identical、sm_86/GB10 世代間でも差分なし。
    // `docs/perf/cuda-tensor-core-tolerance-opt-remeasurement.md` §5〜§7）。ゼロ fail が成立するのは
    // 1x1x1（sub-K-tile）のみのため、本 6 行は `wmma_tf32_opt_kernel_parity_does_not_regress`
    // （baseline 非後退方式）の対象にする。
    //
    // 実測: DGX Spark GB10（sm_121・CUDA 13.0）、GPU アイドル（`nvidia-smi --query-gpu=utilization.gpu` 0%）
    // を確認のうえ 2 回計測し、fail_count・max_abs_diff・max_rel_err・mean_abs_diff が完全一致
    // （`docs/perf/cuda-parity-baseline.md` §9.11）。ceiling は表示 4 桁の最終桁を +1 した天井値
    // （既存行と同じ表記丸め対応の規約。`ParityBaseline::baseline_mean_abs_diff_ceiling` 参照）。
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 128x128x128 seed=0xBB9 (#1106 diagnostic)",
        m: 128,
        n: 128,
        k: 128,
        seed: 0xBB9,
        total: 128 * 128,
        baseline_fail_count: 2638,
        baseline_mean_abs_diff_ceiling: 7.776e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(4.414e-3),
        baseline_max_rel_err_ceiling: Some(1.315e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 512x512x512 seed=0xBBA (#1106 diagnostic)",
        m: 512,
        n: 512,
        k: 512,
        seed: 0xBBA,
        total: 512 * 512,
        baseline_fail_count: 42799,
        baseline_mean_abs_diff_ceiling: 1.569e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(9.180e-3),
        baseline_max_rel_err_ceiling: Some(1.924e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 63x65x33 seed=0xBBB (#1106 diagnostic)",
        m: 63,
        n: 65,
        k: 33,
        seed: 0xBBB,
        total: 63 * 65,
        baseline_fail_count: 698,
        baseline_mean_abs_diff_ceiling: 3.944e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.918e-3),
        baseline_max_rel_err_ceiling: Some(7.412e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 65x63x17 seed=0xBBC (#1106 diagnostic)",
        m: 65,
        n: 63,
        k: 17,
        seed: 0xBBC,
        total: 65 * 63,
        baseline_fail_count: 635,
        baseline_mean_abs_diff_ceiling: 2.778e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.437e-3),
        baseline_max_rel_err_ceiling: Some(2.377e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 64x96x256 seed=0xBBD (#1106 diagnostic)",
        m: 64,
        n: 96,
        k: 256,
        seed: 0xBBD,
        total: 64 * 96,
        baseline_fail_count: 967,
        baseline_mean_abs_diff_ceiling: 1.118e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(5.185e-3),
        baseline_max_rel_err_ceiling: Some(1.170e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Opt,
        context: "wmma_tf32_opt 4096x4096x4096 seed=0xBEEF (#1106 diagnostic)",
        m: 4096,
        n: 4096,
        k: 4096,
        seed: 0xBEEF,
        total: 4096 * 4096,
        baseline_fail_count: 2725617,
        baseline_mean_abs_diff_ceiling: 4.454e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.117e-2),
        baseline_max_rel_err_ceiling: Some(1.998e0),
    },
    // wmma_tf32_staged: K=4096 ストレスケース（512x512x4096）。既存 wmma_tf32_opt ストレス行（直上、
    // seed=0xC0FFEE）と同形状に揃え、opt 対比の改善量を直接比較できるようにする。DGX Spark GB10
    // 実機で `parity_baselines_do_not_regress` の staged 検査（公開 API `run_wmma_tf32` 経由・
    // `wmma_tf32_staged_available()` assert 済み）を release/debug 各 2 回実行し、4 回とも同一の
    // fail_count=43019/262144・mean_abs_diff=4.463436e-3 を確認した。値は直上の wmma_tf32_opt 同形状行と
    // 一致する（staged は opt と同一の FMA 契約・積和順序を保つ cp.async 二重バッファ版で、数値結果が
    // 変わらないことの実測裏付け）。ceiling は 4 有効桁表記 4.463e-3 の最終桁切り上げ天井値
    // （`docs/perf/cuda-parity-baseline.md` §4）。
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 512x512x4096 seed=0xC0FFEE",
        m: 512,
        n: 512,
        k: 4096,
        seed: 0xC0FFEE,
        total: 512 * 512,
        baseline_fail_count: 43019,
        baseline_mean_abs_diff_ceiling: 4.464e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.409e-2),
        baseline_max_rel_err_ceiling: Some(1.999e0),
    },
    // wmma_tf32_staged: 形状網羅の残り 7 ケース。
    //
    // 背景: `tests/gemm_wmma_tf32_staged.rs::wmma_tf32_staged_matches_reference_across_shapes`・
    // `wmma_tf32_staged_k4096_stress` は `assert_parity`（厳密ゼロ fail 判定）の対象外とした。
    // GB10 実機実測で 64x64x64・128x128x128・512x512x512・60x68x36・68x60x20・64x96x256・
    // 4096x4096x4096（seed=0xBEEF）の 7 形状すべてが非ゼロ fail_count を持つ（`wmma_tf32_opt` と同じ
    // TF32 丸めの既知の恒常特性）。ゼロ fail が成立するのは 1x1x1（sub-K-tile）のみのため、本 7 行は
    // `tests/parity_nonregression.rs::parity_baselines_do_not_regress`（`check_wmma_tf32_staged_baseline`。
    // 公開 API `run_wmma_tf32` 経由）の対象にする。ceiling は §4 と同じ規約で算出した。
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 64x64x64 seed=0xFA0 (#1106 diagnostic)",
        m: 64,
        n: 64,
        k: 64,
        seed: 0xFA0,
        total: 64 * 64,
        baseline_fail_count: 633,
        baseline_mean_abs_diff_ceiling: 5.426e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.499e-3),
        baseline_max_rel_err_ceiling: Some(1.516e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 128x128x128 seed=0xFA1 (#1106 diagnostic)",
        m: 128,
        n: 128,
        k: 128,
        seed: 0xFA1,
        total: 128 * 128,
        baseline_fail_count: 2631,
        baseline_mean_abs_diff_ceiling: 7.834e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.744e-3),
        baseline_max_rel_err_ceiling: Some(8.881e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 512x512x512 seed=0xFA2 (#1106 diagnostic)",
        m: 512,
        n: 512,
        k: 512,
        seed: 0xFA2,
        total: 512 * 512,
        baseline_fail_count: 42782,
        baseline_mean_abs_diff_ceiling: 1.572e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(8.685e-3),
        baseline_max_rel_err_ceiling: Some(1.980e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 60x68x36 seed=0xFA3 (#1106 diagnostic)",
        m: 60,
        n: 68,
        k: 36,
        seed: 0xFA3,
        total: 60 * 68,
        baseline_fail_count: 691,
        baseline_mean_abs_diff_ceiling: 4.096e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.845e-3),
        baseline_max_rel_err_ceiling: Some(4.450e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 68x60x20 seed=0xFA4 (#1106 diagnostic)",
        m: 68,
        n: 60,
        k: 20,
        seed: 0xFA4,
        total: 68 * 60,
        baseline_fail_count: 620,
        baseline_mean_abs_diff_ceiling: 2.973e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.483e-3),
        baseline_max_rel_err_ceiling: Some(7.803e-1),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 64x96x256 seed=0xFA5 (#1106 diagnostic)",
        m: 64,
        n: 96,
        k: 256,
        seed: 0xFA5,
        total: 64 * 96,
        baseline_fail_count: 1008,
        baseline_mean_abs_diff_ceiling: 1.122e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(4.984e-3),
        baseline_max_rel_err_ceiling: Some(1.035e0),
    },
    ParityBaseline {
        path: ParityPath::WmmaTf32Staged,
        context: "wmma_tf32_staged 4096x4096x4096 seed=0xBEEF (#1106 diagnostic)",
        m: 4096,
        n: 4096,
        k: 4096,
        seed: 0xBEEF,
        total: 4096 * 4096,
        baseline_fail_count: 2725617,
        baseline_mean_abs_diff_ceiling: 4.454e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.117e-2),
        baseline_max_rel_err_ceiling: Some(1.998e0),
    },
    // mma_f16: K=4096 ストレスケース（256x256x4096、seed=9999）。
    // `tests/cpu_cuda_mma_parity.rs::mma_f16_k4096_stress` の先頭呼出し
    // （`assert_mma_f16_parity(&gemm, ctx, 9999, 256, 256, 4096)`）。
    // max_abs_diff／max_rel_err ceiling は、`MMA_PRIORITY_PRODUCTION_ENABLED` の本番結線時に route-aware
    // 非後退ゲート（`tests/gemm_auto.rs::run_f16_k4096_stress_non_regression_route_aware`）が本行を
    // 参照するための値。実測: DGX Spark GB10（sm_121・CUDA 13.0）、`--test-threads=1` 直列実行 5 回、
    // max_abs_diff=6.250e-2／max_rel_err=5.849e-1 で完全一致（`docs/perf/cuda-parity-baseline.md`
    // §12.3〜§12.4）。ceiling は表示桁の最終桁 +1（§4・`MmaTf32` 行と同じ規約）。値はユーザー承認済み。
    ParityBaseline {
        path: ParityPath::MmaF16,
        context: "mma_f16 256x256x4096 seed=9999",
        m: 256,
        n: 256,
        k: 4096,
        seed: 9999,
        total: 256 * 256,
        baseline_fail_count: 101,
        baseline_mean_abs_diff_ceiling: 7.647e-5,
        // `run_f16` は基本/opt の分岐を持たないため provenance 不確実性なし。
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(6.251e-2),
        baseline_max_rel_err_ceiling: Some(5.850e-1),
    },
    // wmma_f16: `run_f16` 実効経路の K=4096 ストレスケース（256x256x4096、seed=8888）。
    // `tests/cpu_cuda_wmma_parity.rs::wmma_f16_k4096_stress` の唯一の呼出し
    // （`assert_wmma_f16_parity(&gemm, ctx, 8888, 256, 256, 4096)`）。実測: DGX Spark GB10
    // （sm_121・CUDA 13.0）・GPU アイドル・直列実行（`--test-threads=1`）。GB10 実機では opt カーネルが
    // ロード済みのため、この値は opt 経由の実効出力である（basic 単独を強制実行する経路がない。
    // `ParityPath::WmmaF16` ドキュメンテーションコメント参照）。値は「run_f16 実効経路の出力」という
    // 主張どおりに実測されているので `baseline_provenance_unconfirmed: false` を維持する。
    ParityBaseline {
        path: ParityPath::WmmaF16,
        context: "wmma_f16 256x256x4096 seed=8888 (run_f16 effective route; GB10: opt)",
        m: 256,
        n: 256,
        k: 4096,
        seed: 8888,
        total: 256 * 256,
        baseline_fail_count: 99,
        baseline_mean_abs_diff_ceiling: 7.563e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(6.251e-2),
        baseline_max_rel_err_ceiling: Some(3.329e-2),
    },
    // wmma_f16: `run_f16` 実効経路の K=4096 ストレスケース（256x256x4096、
    // seed=8889）。`tests/gemm_wmma_f16_opt.rs::wmma_f16_opt_k4096_stress`
    // の唯一の呼出し（`assert_wmma_f16_opt_parity(&gemm, ctx, 8889, 256,
    // 256, 4096)`）。上記 seed=8888 行と同じ `run_f16` 実効経路を別シード
    // で計測した行（両テストとも同一の公開 API `run_f16` を呼ぶのみで、
    // `run_f16_opt` という専用関数は存在しない。旧 `ParityPath::WmmaF16Opt`
    // から統合。`ParityPath::WmmaF16` ドキュメンテーションコメント参照）。
    // 実測環境は上記行と同一。
    ParityBaseline {
        path: ParityPath::WmmaF16,
        context: "wmma_f16 256x256x4096 seed=8889 (run_f16 effective route; GB10: opt)",
        m: 256,
        n: 256,
        k: 4096,
        seed: 8889,
        total: 256 * 256,
        baseline_fail_count: 81,
        baseline_mean_abs_diff_ceiling: 7.628e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.126e-2),
        baseline_max_rel_err_ceiling: Some(2.303e-1),
    },
    // mma_tf32: イシュー #1122 の切り分けで再割り当てした形状網羅
    // 9 ケース（元テスト `tests/gemm_mma_tf32.rs::
    // mma_tf32_matches_reference_across_shapes`。厳密ゼロ fail 判定が
    // 成立する形状は存在しないため全形状を非後退方式へ切り替える。
    // `ParityPath::MmaTf32` ドキュメンテーションコメント参照）。
    // 実測: DGX Spark GB10（sm_121・CUDA 13.0）、2 回実行で fail_count・max_abs_diff・max_rel_err・
    // mean_abs_diff が完全一致。ceiling は表示桁の最終桁 +1（§4 と同じ規約）。
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 16x8x8 seed=5000 (#1122 triage)",
        m: 16,
        n: 8,
        k: 8,
        seed: 5000,
        total: 16 * 8,
        baseline_fail_count: 12,
        baseline_mean_abs_diff_ceiling: 1.886e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(8.535e-4),
        baseline_max_rel_err_ceiling: Some(5.295e-2),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 64x64x64 seed=5001 (#1122 triage)",
        m: 64,
        n: 64,
        k: 64,
        seed: 5001,
        total: 64 * 64,
        baseline_fail_count: 652,
        baseline_mean_abs_diff_ceiling: 5.527891e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.631546e-3),
        baseline_max_rel_err_ceiling: Some(4.712392e-1),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 128x128x128 seed=5002 (#1122 triage)",
        m: 128,
        n: 128,
        k: 128,
        seed: 5002,
        total: 128 * 128,
        baseline_fail_count: 2658,
        baseline_mean_abs_diff_ceiling: 7.813101e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.862382e-3),
        baseline_max_rel_err_ceiling: Some(8.963764e-1),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 512x512x512 seed=5003 (#1122 triage)",
        m: 512,
        n: 512,
        k: 512,
        seed: 5003,
        total: 512 * 512,
        baseline_fail_count: 42434,
        baseline_mean_abs_diff_ceiling: 1.572115e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(9.908677e-3),
        baseline_max_rel_err_ceiling: Some(1.982553e0),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 60x68x36 seed=5004 (#1122 triage)",
        m: 60,
        n: 68,
        k: 36,
        seed: 5004,
        total: 60 * 68,
        baseline_fail_count: 620,
        baseline_mean_abs_diff_ceiling: 4.153088e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.818420e-3),
        baseline_max_rel_err_ceiling: Some(3.456691e-1),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 68x60x20 seed=5005 (#1122 triage)",
        m: 68,
        n: 60,
        k: 20,
        seed: 5005,
        total: 68 * 60,
        baseline_fail_count: 659,
        baseline_mean_abs_diff_ceiling: 2.946972e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.352289e-3),
        baseline_max_rel_err_ceiling: Some(1.545301e0),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 96x68x72 seed=5006 (#1122 triage)",
        m: 96,
        n: 68,
        k: 72,
        seed: 5006,
        total: 96 * 68,
        baseline_fail_count: 1063,
        baseline_mean_abs_diff_ceiling: 5.776752e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.900363e-3),
        baseline_max_rel_err_ceiling: Some(5.599762e-1),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 64x96x256 seed=5007 (#1122 triage)",
        m: 64,
        n: 96,
        k: 256,
        seed: 5007,
        total: 64 * 96,
        baseline_fail_count: 956,
        baseline_mean_abs_diff_ceiling: 1.103098e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(5.916239e-3),
        baseline_max_rel_err_ceiling: Some(1.433802e0),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 4x4x4 seed=5008 (#1122 triage)",
        m: 4,
        n: 4,
        k: 4,
        seed: 5008,
        total: 4 * 4,
        baseline_fail_count: 2,
        baseline_mean_abs_diff_ceiling: 6.605977e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.046825e-4),
        baseline_max_rel_err_ceiling: Some(2.168238e-3),
    },
    // mma_tf32: K=4096 ストレスケース（元テスト
    // `tests/gemm_mma_tf32.rs::mma_tf32_k4096_stress`）。
    // mma_tf32: env-adaptive smoke テスト（元テスト
    // `tests/gemm_mma_tf32.rs::mma_tf32_parity_smoke_env_adaptive`）。
    // #1122 の切り分け結果（§11）と同根の TF32 丸め由来 FAIL のため baseline 非後退方式で検査する。
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 64x64x64 seed=1 (#1122 smoke_env_adaptive)",
        m: 64,
        n: 64,
        k: 64,
        seed: 1,
        total: 64 * 64,
        baseline_fail_count: 666,
        baseline_mean_abs_diff_ceiling: 5.566e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(2.544e-3),
        baseline_max_rel_err_ceiling: Some(2.533e-1),
    },
    ParityBaseline {
        path: ParityPath::MmaTf32,
        context: "mma_tf32 4096x4096x4096 seed=9001 (#1122 triage k4096_stress)",
        m: 4096,
        n: 4096,
        k: 4096,
        seed: 9001,
        total: 4096 * 4096,
        baseline_fail_count: 2723936,
        baseline_mean_abs_diff_ceiling: 4.445815e-3,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.209306e-2),
        baseline_max_rel_err_ceiling: Some(1.997902e0),
    },
    // mma_tf32_vs_wmma_tf32_staged: 512x512x512（元テスト
    // `tests/mma_tf32_vs_wmma_tf32_staged.rs::
    // mma_tf32_matches_wmma_tf32_staged_across_shapes` の idx=2）。
    // 他 7 形状は GB10 実機でゼロ fail（4x4x4 は bit 一致）を確認済み
    // のため厳密判定（`assert_parity`）を維持し、本行の対象外
    // （`ParityPath::MmaTf32VsWmmaStaged` ドキュメンテーションコメント
    // 参照）。
    ParityBaseline {
        path: ParityPath::MmaTf32VsWmmaStaged,
        context: "mma_tf32_vs_wmma_tf32_staged 512x512x512 seed=6002 (#1122 triage)",
        m: 512,
        n: 512,
        k: 512,
        seed: 6002,
        total: 512 * 512,
        baseline_fail_count: 7,
        baseline_mean_abs_diff_ceiling: 6.919439e-6,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(6.866456e-5),
        baseline_max_rel_err_ceiling: Some(1.004198e-1),
    },
    // mma_tf32_vs_wmma_tf32_staged: K=4096 ストレスケース（元テスト
    // `tests/mma_tf32_vs_wmma_tf32_staged.rs::
    // mma_tf32_matches_wmma_tf32_staged_k4096_stress`）。
    ParityBaseline {
        path: ParityPath::MmaTf32VsWmmaStaged,
        context: "mma_tf32_vs_wmma_tf32_staged 4096x4096x4096 seed=9002 (#1122 triage k4096_stress)",
        m: 4096,
        n: 4096,
        k: 4096,
        seed: 9002,
        total: 4096 * 4096,
        baseline_fail_count: 50074,
        baseline_mean_abs_diff_ceiling: 1.616796e-4,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.220704e-3),
        baseline_max_rel_err_ceiling: Some(1.977192e0),
    },
    // specialized_mma_f16: `(256, 512, 1024)` shape 特化 mma_f16 カーネル。3 プリセット（DYNAMIC_ALL/
    // STATIC_NK/STATIC_MNK）は既定カーネルと bit 一致のため統計値が完全同一
    // （`ParityPath::SpecializedMmaF16` ドキュメンテーションコメント参照）。実測環境: DGX Spark GB10
    // （sm_121・CUDA 13.0・driver 580.173.02・rustc 1.97.0）・GPU アイドル・`--test-threads=1`・
    // 2 回実行で全値完全一致。出典: `docs/perf/logs/specialized-mma-f16-sweep-1159/sweep_run1.log`／
    // `sweep_run2.log`（`TRIAGE_ROW … shape=256x512x1024 seed=4003` 行）。ceiling は「表示桁最終桁 +1」規約
    // （表記丸め対応のみ・tolerance 定数は不変）。
    ParityBaseline {
        path: ParityPath::SpecializedMmaF16,
        context: "specialized_mma_f16 256x512x1024 seed=4003 compiled=DYNAMIC_ALL (#1159 sweep)",
        m: 256,
        n: 512,
        k: 1024,
        seed: 4003,
        total: 256 * 512,
        baseline_fail_count: 30,
        baseline_mean_abs_diff_ceiling: 1.010962e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.562501e-2),
        baseline_max_rel_err_ceiling: Some(3.341150e-2),
    },
    ParityBaseline {
        path: ParityPath::SpecializedMmaF16,
        context: "specialized_mma_f16 256x512x1024 seed=4003 compiled=STATIC_NK (#1159 sweep)",
        m: 256,
        n: 512,
        k: 1024,
        seed: 4003,
        total: 256 * 512,
        baseline_fail_count: 30,
        baseline_mean_abs_diff_ceiling: 1.010962e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.562501e-2),
        baseline_max_rel_err_ceiling: Some(3.341150e-2),
    },
    ParityBaseline {
        path: ParityPath::SpecializedMmaF16,
        context: "specialized_mma_f16 256x512x1024 seed=4003 compiled=STATIC_MNK (#1159 sweep)",
        m: 256,
        n: 512,
        k: 1024,
        seed: 4003,
        total: 256 * 512,
        baseline_fail_count: 30,
        baseline_mean_abs_diff_ceiling: 1.010962e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.562501e-2),
        baseline_max_rel_err_ceiling: Some(3.341150e-2),
    },
    // --- FacadeLowPrecisionMatmulF16 ---
    // 出典: GB10（DGX Spark・sm_121）の診断 `cuda_low_precision_matmul_large_shape_report` の REPORT 行
    // （同一ビルド 2 回実行で全値完全一致）。ログは
    // `docs/perf/logs/low-precision-ops-2628/cuda/large_shape_report_3617_run{1,2}.log`。
    // ceiling は実測値（`{:e}` の round-trip 表記）の最終桁 +1（表記丸め対応のみ。tolerance 定数は不変）。
    // 入力 seed は lhs=seed・rhs=seed+1。
    ParityBaseline {
        path: ParityPath::FacadeLowPrecisionMatmulF16,
        context: "facade_low_precision_matmul_f16 512x512x512 seed=14 (lhs=seed, rhs=seed+1; #3617 GB10 HEAD remeasure)",
        m: 512,
        n: 512,
        k: 512,
        seed: 14,
        total: 512 * 512,
        baseline_fail_count: 5,
        baseline_mean_abs_diff_ceiling: 4.145593038629159e-6,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.5626e-2),
        baseline_max_rel_err_ceiling: Some(3.8848920863309356e-1),
    },
    ParityBaseline {
        path: ParityPath::FacadeLowPrecisionMatmulF16,
        context: "facade_low_precision_matmul_f16 1024x1024x1024 seed=15 (lhs=seed, rhs=seed+1; #3617 GB10 HEAD remeasure)",
        m: 1024,
        n: 1024,
        k: 1024,
        seed: 15,
        total: 1024 * 1024,
        baseline_fail_count: 192,
        baseline_mean_abs_diff_ceiling: 1.0508246703011538e-5,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(3.126e-2),
        baseline_max_rel_err_ceiling: Some(4.803921568627452e-1),
    },
    ParityBaseline {
        path: ParityPath::FacadeLowPrecisionMatmulF16,
        context: "facade_low_precision_matmul_f16 256x256x1024 seed=16 (lhs=seed, rhs=seed+1; #3617 GB10 HEAD remeasure)",
        m: 256,
        n: 256,
        k: 1024,
        seed: 16,
        total: 256 * 256,
        baseline_fail_count: 16,
        baseline_mean_abs_diff_ceiling: 8.295384759549053e-6,
        baseline_provenance_unconfirmed: false,
        baseline_max_abs_diff_ceiling: Some(1.5626e-2),
        baseline_max_rel_err_ceiling: Some(2.5336500395882818e-2),
    },
];

/// 非後退判定: `report` がベースラインを上回っていないことを assert する。
///
/// `fandhe_ai_backend_cpu::compare` が返す `CompareReport` をそのまま使い、判定式を複製・改変しない
/// （`.claude/rules/security.md` A08「判定の迂回経路を作らない」）。fail-closed で次を検査する。
/// 1. `report.total == baseline.total`（形状・比較対象のずれの検出）
/// 2. `report.fail_count <= baseline.baseline_fail_count`
/// 3. `report.mean_abs_diff <= baseline.baseline_mean_abs_diff_ceiling`
/// 4. `baseline_max_abs_diff_ceiling`／`baseline_max_rel_err_ceiling` が `Some` の場合のみ、
///    `max_abs_diff`／`max_rel_err` を各天井と比較する
///
/// 項目 4 は、平均では検出できない外れ値の悪化（fail_count・平均が不変のまま特定の 1 要素だけ誤差が
/// 急増）を塞ぐ。`None`（未実測）の行は項目 4 を明示的にスキップする（「未検査」と「合格」を混同しない）。
///
/// # Panics
///
/// いずれかの検査に失敗した場合、`fandhe_ai_backend_cpu::assert_parity` と同水準の診断情報
/// （fail_count・mean_abs_diff 等の分布統計）を付けて panic する。`baseline_provenance_unconfirmed == true`
/// の行は比較せず即座に panic する（fail-closed。呼び出し側で skip させず、この関数が迂回不能な
/// 唯一の判定経路になる）。
#[track_caller]
pub fn assert_no_parity_regression(
    context: &str,
    report: &fandhe_ai_backend_cpu::CompareReport,
    baseline: &ParityBaseline,
) {
    assert!(
        !baseline.baseline_provenance_unconfirmed,
        "{context}: parity 非後退契約 FAIL — この行は基本版カーネル専用の \
         確定ベースラインが未整備です（baseline_provenance_unconfirmed \
         == true）。provenance 不確実性により非後退判定に使えないため、\
         黙って skip せず fail-closed で失敗させています。CUDA 実機で \
         基本版カーネル単独を再測定し、確定値を記録したうえで \
         baseline_provenance_unconfirmed: false へ更新してください \
         （推定値の記入は禁止。docs/perf/cuda-parity-baseline.md \
         §「既知の限界」・§「ベースライン更新規約」参照。実測 fail_count=\
         {}/{}, mean_abs_diff={:.6e} は参考値であり合否判定には使っていません）",
        report.fail_count, report.total, report.mean_abs_diff,
    );
    assert_eq!(
        report.total, baseline.total,
        "{context}: 比較対象の要素数が baseline({}) と一致しません（形状・\
         比較対象がずれている可能性があります。baseline={:?}）",
        baseline.total, baseline
    );
    assert!(
        report.fail_count <= baseline.baseline_fail_count,
        "{context}: parity 非後退契約 FAIL — fail_count が後退しました \
         (actual={}/{}, baseline={}/{}, mean_abs_diff={:.6e}, \
         baseline_mean_abs_diff_ceiling={:.6e})",
        report.fail_count,
        report.total,
        baseline.baseline_fail_count,
        baseline.total,
        report.mean_abs_diff,
        baseline.baseline_mean_abs_diff_ceiling,
    );
    assert!(
        report.mean_abs_diff <= baseline.baseline_mean_abs_diff_ceiling,
        "{context}: parity 非後退契約 FAIL — mean_abs_diff が後退しました \
         (actual={:.6e}, baseline_ceiling={:.6e}, fail_count={}/{}, \
         baseline_fail_count={})",
        report.mean_abs_diff,
        baseline.baseline_mean_abs_diff_ceiling,
        report.fail_count,
        report.total,
        baseline.baseline_fail_count,
    );
    // fail_count・mean_abs_diff が変わらないまま特定の 1 要素だけ誤差が急増する回帰（外れ値の悪化）を
    // 検出する。`None`（未実測）の行は検査をスキップする（fail-open ではなく「未実測」の明示）。
    if let Some(ceiling) = baseline.baseline_max_abs_diff_ceiling {
        assert!(
            report.max_abs_diff <= ceiling,
            "{context}: parity 非後退契約 FAIL — max_abs_diff が後退しました \
             (actual={:.6e}, baseline_ceiling={:.6e}, fail_count={}/{}, \
             mean_abs_diff={:.6e})",
            report.max_abs_diff,
            ceiling,
            report.fail_count,
            report.total,
            report.mean_abs_diff,
        );
    }
    if let Some(ceiling) = baseline.baseline_max_rel_err_ceiling {
        assert!(
            report.max_rel_err <= ceiling,
            "{context}: parity 非後退契約 FAIL — max_rel_err が後退しました \
             (actual={:.6e}, baseline_ceiling={:.6e}, fail_count={}/{}, \
             mean_abs_diff={:.6e})",
            report.max_rel_err,
            ceiling,
            report.fail_count,
            report.total,
            report.mean_abs_diff,
        );
    }
}

/// tolerance 定数（`RELATIVE_TOLERANCE`/`ABSOLUTE_RESCUE_THRESHOLD`）の
/// 無断変更を機械検知する（受け入れ基準 3）。
///
/// bit 等値で assert する: 浮動小数点定数の意図しない再定義（丸め違い等）
/// も検出対象に含めるため、`==` による厳密比較を用いる。
#[track_caller]
pub fn assert_tolerance_constants_pinned() {
    assert_eq!(
        fandhe_ai_backend_cpu::RELATIVE_TOLERANCE,
        1e-3,
        "RELATIVE_TOLERANCE が無断変更されています（ガードレール閾値の変更は \
         ユーザー承認必須。.claude/rules/security.md A08）"
    );
    assert_eq!(
        fandhe_ai_backend_cpu::ABSOLUTE_RESCUE_THRESHOLD,
        1e-5,
        "ABSOLUTE_RESCUE_THRESHOLD が無断変更されています（ガードレール閾値の \
         変更はユーザー承認必須。.claude/rules/security.md A08）"
    );
}
