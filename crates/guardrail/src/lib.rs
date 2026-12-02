//! 自己修復ループのガードレール。
//!
//! `self-repair` が取り込む AI 生成変更を 3 分岐（自動適用・エスカレーション・却下）で判定し、
//! 判定の迂回経路を作らない（REQ-4。OWASP A08。`.claude/rules/security.md`）。判定閾値・
//! ポリシー除外リストの変更は必ず人間承認を経る。本クレートはその契約を強制する側で、閾値を
//! 自己判断で緩和しない（`.claude/rules/delegation-impl.md`）。
//!
//! # モジュール構成
//! - 入力: [`cli`]・[`config`]（判定閾値 [`config::Thresholds`]）・[`signals`]・[`toml_lite`]。
//! - 判定: [`decision`]（3 分岐の純粋関数 [`decision::decide`]）・[`median_gate`]（5 回以上計測の
//!   劣化率系列から `BenchSignal::Measured` を作る唯一の公開経路。REQ-4「単発計測での閾値判定は
//!   行わない」）・[`bench_gate`]（ベンチ計測実行系。`decision` とは未結線）。
//! - ポリシー除外（REQ-5）: [`policy_exclusion`]（match 評価・TOML ロード・`decision` との統合）・
//!   [`exclusion_match`]（`test-tolerance-loosening` の match 述語。G5 ブラインドスポットを補う）。
//! - 出力: [`exit_code`]（`Verdict` → 終了コードの唯一の変換）・[`report`]・[`eval`]・[`error`]。
//! - [`check`]: `guardrail check` のオーケストレーション（[`check::run_injected`]／
//!   [`check::run_measured`]）。内部の計測実装は非公開で `check` からのみ使う。
//! - [`determinism`]: 学習系回帰テスト向けの決定的シード（`self-repair` が再輸出する）。
//!
//! `self-repair` は本クレートを **lib として直接呼び出す**（3.4 節）。`main.rs` は公開モジュールを
//! 組み合わせる薄い統合層で、判定ロジックはライブラリ側に置く（両者が同じロジックを共有するため）。

pub mod bench_gate;
pub mod check;
pub mod cli;
pub mod config;
pub mod decision;
pub mod determinism;
pub mod error;
pub mod eval;
pub mod exclusion_match;
pub mod exit_code;
pub mod median_gate;
pub mod policy_exclusion;
pub mod report;
pub mod signals;
pub mod toml_lite;

// measured 経路の計測・実行系。`check` からのみ利用する内部実装で、`main.rs`（別クレート）
// へは公開しない（`check::run_injected`/`check::run_measured` のみが CLI 層との境界）。
mod changeset;
mod checks;
mod exec;
mod gaming;
mod gates;

// テスト専用の共有ヘルパ（一時ディレクトリの排他作成ガード）。公開 API ではない。
#[cfg(test)]
mod test_support;

pub use config::{PresetName, Thresholds};
pub use decision::{
    AUTO_APPLY_FALLBACK_REASON, BenchSignal, Decision, DecisionInput, GateSignal, GateSignals,
    Reason, Verdict, decide,
};
pub use error::GuardrailError;
pub use exit_code::{EvalExitCode, GuardrailExitCode};
pub use policy_exclusion::{
    Action as ExclusionAction, Category as ExclusionCategory, EvaluationContext,
    ExclusionEvaluation, ExclusionRule, MatchRule as ExclusionMatchRule, PolicyExclusionConfig,
    builtin_defaults as policy_exclusion_builtin_defaults, load_from_str as load_policy_exclusion,
};
pub use report::VerdictSection;
pub use signals::Signals;
