//! ベンチマーク計測基盤。
//!
//! `backend-cpu` / `backend-cuda` / `backend-metal` の性能計測・回帰検出を担う。
//! 実機（DGX Spark GB10・Metal 実機）依存のベンチは `#[ignore]` で分離する
//! （`.claude/rules/coding-rust.md`）。ベンチ本体（`criterion`。`dev-dependencies` 限定）は
//! 許容依存 8 区分の「ベンチ」区分に対応する（`.claude/rules/deps-policy.md`）。
//! カーネル側の手動境界検査省略の口実として性能計測結果を用いない（REQ-8）。
//!
//! - `protocol`（TASK-8.1a）: warmup 20 回以上・計測 20 回以上・中央値採用・Q1/Q3 記録
//!   （`docs/spec/05-tasks.md` TASK-8.1）。回数は正本の 20/20 に従う（[`protocol::MeasurementConfig`]
//!   の下限 `MIN_ITERATIONS = 20`）。`.claude/rules/coding-rust.md` の「5 回計測の中央値」記述とは
//!   不一致だが、rule 側の訂正にはユーザー承認が要る（`.claude/rules/out-of-scope-tracking.md`）。
//! - [`rng`]（TASK-8.1b）: 決定的シードの自作 PRNG（xorshift64*）。同一シード → 同一入力系列。
//! - [`sync`]（TASK-8.1b）: バックエンド間で統一する同期方式の契約と 3 バックエンド実装
//!   （REQ-8「ホスト転送を伴わない完了待ち」）。`protocol` の `workload` クロージャ内から呼ぶ。
//! - `report`（TASK-8.1c）: [`Measurement`] を JSON へ構造化出力する [`BenchReport`]。`guardrail`
//!   （`docs/guardrail-self-repair-cli.md` 2.1 節）・`self-repair`（TASK-3.2）から参照できる
//!   （依存方向は `guardrail` → `bench-harness`）。
//! - `threshold`（TASK-8.2a）: REQ-8 段階的下限表（バックエンド×dtype×段階）をデータ化し、
//!   [`BenchReport`] 同士（自作実装対 PyTorch 参照実装）の実測比率から合否を自動判定する
//!   （[`threshold::judge`]）。丸め規則適用済みの確定定数（[`threshold::floor_spec`]）を保持する。

//! ## TASK-8.2b: 丸め規則の共通ロジック
//!
//! [`floor_lower_bound`] が REQ-8 の性能下限丸め規則（実測比率 10% 以上は 5% 刻み、
//! 10% 未満は 1% 刻み、境界は 5% 刻み側、条件付き追加ステップなし）をバックエンド非依存の
//! 純粋関数として提供する（`docs/spec/archive/04-requirements.pre-behavior.md:171`）。
//! 下限値の保持と合否判定は
//! `threshold`（TASK-8.2a）が本関数を呼んで行い、本関数自体は下限値を保持しない。

//! ## TASK-13.1a: 起動コスト計測ハーネス
//!
//! [`startup`] モジュールが、プロセス起動〜初回カーネル完了までのコストをコールド／ウォーム
//! 双方で再現可能に計測するハーネス（[`startup::run_phase`]）を提供する。v2 自作カーネル
//! （CUDA は NVRTC 実行時コンパイル・autotune 探索なし）は前提が異なるため、コールド／ウォームの
//! 定義を v2 向けに再設計している（[`startup`] モジュールドキュメント参照）。
//!
//! 計測される側の probe バイナリは `src/bin/startup_probe.rs`、計測を駆動する CLI は
//! `src/bin/startup_bench.rs`（`make startup-bench` から起動。`Makefile` 参照）。

//! ## TASK-14.2a: GEMM 4096³ ピークメモリ計測ハーネス
//!
//! [`peak_memory`] モジュールが、内部計測 API（`fandhe_ai_tensor_core::memory_stats::MemoryStats`）
//! を用いて GEMM（M=N=K=4096, f32）のピークメモリを 3 バックエンドで再現可能に計測する
//! ハーネス（[`peak_memory::run_peak_memory`]）を提供する。実測記録の入力データ生成のみを行う。
//! CLI は `src/bin/peak_memory_bench.rs`（`make peak-memory-bench` から起動。`Makefile` 参照）。

//! - [`transformer_workload`]（Phase G-4）: ワークロード形状（`d_model`・`n_heads`・`d_ff`・
//!   `batch`・`seq_len`）と決定的シードを `TransformerWorkloadSpec`／`baseline_spec()` として
//!   単一真実源化する。REQ-8 の GEMM 単体 5 行（[`threshold::floor_spec`] の判定対象）とは別系列で、
//!   判定対象に含めない。評価方式は `docs/perf/transformer-workload-baseline.md` を参照。
//! - [`env_guard`]: load average・他 GPU プロセス検出・uptime 記録の実行前チェック
//!   （[`env_guard::EnvGuardConfig`]・[`env_guard::EnvSample::collect`]・[`env_guard::EnvGuardReport`]）、
//!   ガード不成立時のバックオフ再試行（[`env_guard::RetryConfig`]・[`env_guard::run_guard_with_retry`]／
//!   [`env_guard::run_guard_with_retry_with`]。上限到達時は `BenchError::EnvGuardExhausted` で
//!   fail-closed に中断）、`env_info.txt` 準拠のテキスト生成（[`env_guard::format_env_info_text`]。
//!   純粋関数）。`Undetermined` は再試行せず記録のみで続行し、閾値の既定値はユーザー承認事項の
//!   ためコードに埋め込まない（`docs/perf/metal-bench-noise-protocol.md`）。
//!   [`ab::STABILITY_SPREAD_GATE`]・[`ab::run_ab`]／[`ab::run_stability`] の判定ロジックは変更しない。
//! - 補助 spread 統計量: [`trimmed_relative_spread`]・[`iqr_over_median`]・[`mad2_over_median`]
//!   （`stats` モジュール）と [`ab::AuxiliarySpread`]（`StabilityResult::aux`・`AbResult::aux_a`／
//!   `aux_b`）は、判定に使わないレポート項目（同文書 §8 の案 A・C・D）。
//!   `spread`／`spread_a`／`spread_b`・既存の判定経路は変更しない（`ab` モジュール冒頭参照）。

pub mod ab;
pub mod alloc_tracker;
pub mod env_guard;
pub mod peak_memory;
mod protocol;
mod report;
pub mod rng;
mod rounding;
pub mod startup;
mod stats;
pub mod sync;
// `peak_memory`・`startup` の単体テストが使う一時ディレクトリ RAII ガード
// （一意名＋排他作成）。テスト専用。
#[cfg(test)]
mod test_temp_dir;
mod threshold;
pub mod transformer_workload;

pub use peak_memory::{
    DEFAULT_GEMM_SIZE, DEFAULT_PEAK_MEMORY_TRIALS, MAX_GEMM_SIZE, MAX_PEAK_MEMORY_TRIALS,
    PEAK_MEMORY_SCHEMA_VERSION, PeakMemoryBackend, PeakMemoryConfig, PeakMemoryError,
    PeakMemoryReport, PeakMemoryTrial, QuartileBytes, run_peak_memory,
};
pub use protocol::{Measurement, MeasurementConfig, run};
pub use report::{BenchReport, SCHEMA_VERSION};
pub use rounding::{RoundingError, floor_lower_bound};
pub use stats::{
    BenchError, Quartiles, iqr_over_median, mad2_over_median, median_q1_q3, relative_spread,
    trimmed_relative_spread,
};
pub use threshold::{
    BackendDtype, FloorJudgment, FloorSpec, Stage, THRESHOLD_SCHEMA_VERSION, Verdict, floor_spec,
    judge,
};
