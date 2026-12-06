//! 自己修復ループの種別非依存な共通骨格（REQ-3）。
//!
//! AI が生成した変更を試行し、`guardrail` クレートの 3 分岐判定を必ず経由させて
//! 取り込み可否を決める（判定の迂回経路を作らない。`.claude/rules/security.md`）。
//! 試行ログは改竄検知可能な形式で記録する。
//!
//! 「検出 → 可否判断 → 修正生成 → 検証 → 取り込み/却下」の 1 ループ
//! （`docs/spec/archive/04-requirements.pre-behavior.md` REQ-3。構造は PoC-2 の 3 題材に従う）を、
//! 種別共通の trait 群（[`stages`]）と状態遷移（[`runner::SelfRepairLoop`]）で実装する。
//!
//! # モジュール構成
//! - 骨格: [`kind`]・[`stages`]・[`runner`]・[`outcome`]（検証通過を型で保証する
//!   [`outcome::VerifiedEvidence`]）・[`report`]・[`error`]・[`exec`]（コマンド実行 seam）。
//! - 種別: [`bug_fix`]・[`perf_regression`]・[`feature_addition`]。共通の候補適用は
//!   [`candidate`]。判定は [`judge`]（`guardrail::decide` へ接続する薄いアダプタ。
//!   `decide` を経由しない [`outcome::AdoptionVerdict`] 生成経路を持たない。A08）。
//! - 検証: [`verify_gates`]・[`verify_bench`]・[`verify_composite`]・[`diff_signals`]・
//!   [`verify_bench_direct`]・[`verify_direct_composite`]（4 ゲート合成）。
//! - ログ・CLI: [`sha256`]・[`logging`]・[`cli`]・[`sandbox`]（`--repo` を汚さない
//!   隔離）・[`isolation`]（候補実行の縦深防御。`docs/self-repair-candidate-isolation.md`）。
//!
//! # 本クレートが担わない責務
//! - 実 AI 生成修正の動的取得（候補列は呼び出し側が注入する）。
//! - `--kind perf-regression` の CLI 結線（構築契約が他 2 種別と非対称なため
//!   `cli::parse_repair_kind` が usage エラーで拒否する。`docs/guardrail-self-repair-cli.md` 3.1 節）。

pub mod bug_fix;
pub mod candidate;
pub mod cli;
pub mod diff_signals;
pub mod error;
pub mod exec;
mod fd_walk;
pub mod feature_addition;
pub mod isolation;
pub mod judge;
pub mod kind;
pub mod logging;
pub mod outcome;
pub mod perf_regression;
pub mod report;
pub mod runner;
pub mod sandbox;
pub mod sha256;
pub mod stages;
pub mod verify_bench_direct;
pub mod verify_composite;
pub mod verify_direct_composite;
pub mod verify_gates;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
pub(crate) mod test_temp;

pub use bug_fix::{BugFixDetector, BugFixFixGenerator};
pub use candidate::{CandidateFix, CandidateFixGenerator};
pub use error::SelfRepairError;
pub use exec::{CommandOutput, CommandRunner, SystemCommandRunner};
pub use feature_addition::{FeatureAdditionDetector, FeatureAdditionFixGenerator};
pub use judge::GuardrailAdoptionJudge;
pub use kind::RepairKind;
pub use logging::{LogError, LogWriter, VerifyChainSummary, verify_chain};
pub use outcome::{AdoptionVerdict, LoopOutcome, VerifiedEvidence};
pub use perf_regression::{BenchMeasurer, PerfRegressionDetector, PerfRegressionFixGenerator};
pub use report::{LoopFailure, LoopReport};
pub use runner::SelfRepairLoop;
pub use sandbox::{RunSandbox, reflect_adopted_diff};
pub use stages::{AdoptionJudge, Detector, FixGenerator, VerificationGate};
pub use verify_composite::FeatureAdditionCompositeGate;
pub use verify_direct_composite::{RepairCompositeGate, RepairCompositeGateSpec};
pub use verify_gates::CargoVerificationGate;

/// 決定的シード設定ユーティリティ（TASK-4.4b・イシュー #113）。
///
/// 学習を伴う回帰テストがモデル初期化前に決定的シードを設定するための入口を、
/// `guardrail::determinism`（PRNG 本体の実体・`.claude/rules/deps-policy.md`
/// 準拠の path 依存経由）から再輸出する。`self-repair` が取り込む AI 生成
/// 変更の検証（取り込み判断に先立つテスト実行。#134 のスコープ）でも同一の
/// 決定性契約（同一シード → 同一系列）を使えるようにするため、
/// `bench-harness` へ直接依存を重ねず `guardrail` 経由に一本化する
/// （3 分岐判定を必ず経由させる依存方向と揃える）。
pub use guardrail::determinism;

/// ベンチゲート（TASK-3.2a・イシュー #137）。
///
/// 検証フェーズ 4 ゲートのうちベンチゲートの計測系を `guardrail::bench_gate`
/// （`bench-harness` 付け替え済み・TASK-4.1d）経由で実行する [`SelfRepairBenchGate`][sbg] を
/// 提供する。決定的シードと同じ理由で `bench-harness` への直接依存は持たず `guardrail`
/// 経由に一本化する（モジュール冒頭ドキュメント参照）。
///
/// [sbg]: verify_bench::SelfRepairBenchGate
pub mod verify_bench;
