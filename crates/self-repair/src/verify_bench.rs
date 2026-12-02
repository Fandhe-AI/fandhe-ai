//! 検証フェーズのベンチゲート。
//!
//! 検証（VerificationGate）4 ゲートのうちベンチゲートの計測系を、
//! `guardrail::bench_gate` 経由で実行する。判定ロジック（5 回以上の計測・変化率の
//! 中央値採用。REQ-4）は変更せず、`guardrail::bench_gate::HarnessBenchGate` が呼ぶ
//! `bench_harness::run`（warmup 20+・計測 20+・中央値採用）に委ねる。
//!
//! # 依存方向: guardrail 経由（bench-harness へ直接依存しない）
//! `self-repair` の `Cargo.toml` は `bench-harness` への依存を持たない。
//! `bench_harness::MeasurementConfig` は `guardrail` が再輸出していないため型名として
//! 参照できず、本モジュールは `Default::default()`（spec 下限 20/20）を型推論のみで
//! 渡す。判定結果型・エラー型（`BenchSignal`・`BenchGateError`）は本モジュールが
//! `pub use` で再輸出するので、呼び出し側が `guardrail::bench_gate` を import する
//! 必要はない。
//!
//! 本ゲートは独立したベンチゲート実装で、`VerificationGate` との結線点は
//! `SelfRepairBenchGate::run` のシグネチャ（baseline／candidate クロージャを受けて
//! 判定用の劣化率系列を返す）に閉じている。

pub use guardrail::bench_gate::{BenchGateError, BenchSignal, MIN_BENCH_ITERATIONS};
use guardrail::bench_gate::{BenchGateRunner, HarnessBenchGate};
use std::fmt;

/// 検証フェーズのベンチゲート実行時に自己修復ループへ返すエラー。
///
/// `guardrail::bench_gate::BenchGateError` を握り潰さず包む（本番経路で `unwrap()` /
/// `expect()` を使わない方針。`.claude/rules/coding-rust.md`）。ベンチゲート失敗は
/// 検証不合格として fail-closed に扱い、自動適用へフォールバックしない
/// （`docs/guardrail-self-repair-cli.md` 2.3 節の契約）。
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyBenchError {
    /// `guardrail::bench_gate` 側の計測・検証エラーをそのまま包む。
    Gate(BenchGateError),
}

impl fmt::Display for VerifyBenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyBenchError::Gate(err) => write!(f, "検証フェーズのベンチゲート失敗: {err}"),
        }
    }
}

impl std::error::Error for VerifyBenchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // `BenchGateError` は `std::error::Error` を実装済み（guardrail 側）。
            // ここで連結しないと `std::error::Error::source()` ベースのエラーチェーン
            // 走査（ロギング・診断ツール）が本型で途切れるため、内部エラーへ委譲する。
            VerifyBenchError::Gate(err) => Some(err),
        }
    }
}

impl From<BenchGateError> for VerifyBenchError {
    fn from(err: BenchGateError) -> Self {
        VerifyBenchError::Gate(err)
    }
}

/// 検証フェーズのベンチゲート（TASK-3.2a）。
///
/// `guardrail::bench_gate::HarnessBenchGate`（`BenchGateRunner` の本番実装。
/// `bench_harness::run` を計測実行系として呼ぶ）に固定して保持し、baseline
/// （修復前）／candidate（AI 生成の修復後）のワークロードクロージャを受けて
/// `guardrail::bench_gate::BenchSignal`（劣化率系列・中央値）を返す。
///
/// `BenchGateRunner` を汎用（ジェネリック）にせず `HarnessBenchGate` 固定とする
/// のは意図的な設計判断である。`BenchGateRunner::measure` は反復回数下限
/// （[`MIN_BENCH_ITERATIONS`]）の検査を実装側に委ねる契約であり、外部から任意の
/// runner を注入できる API は REQ-4 の下限検査を迂回しうる経路になる
/// （`.claude/rules/security.md`「判定の迂回経路を作らない」）。加えて
/// `BenchGateRunner` を外部クレートで実装するには `measure` シグネチャの
/// `bench_harness::MeasurementConfig` を型名として書く必要があるが、`guardrail`
/// はこの型を `pub use` で再輸出しておらず（モジュール冒頭ドキュメント「依存方向」
/// 参照）、`self-repair` からも他クレートからも実装不可能である。差し替え可能な
/// 注入点（テスト用モック・TASK-3.1c 結線）を設けるには `guardrail` 側で
/// `MeasurementConfig` の再輸出が必要だが、`guardrail` は本イシューでは編集しない
/// （実装計画 #137 §4「`crates/guardrail/` は編集しない」）。この制約は
/// out-of-scope-tracking.md に従いスコープ外事項として記録する（#138 との統合検討時）。
#[derive(Debug, Default, Clone, Copy)]
pub struct SelfRepairBenchGate {
    runner: HarnessBenchGate,
}

impl SelfRepairBenchGate {
    /// 本番用ベンチゲートを構築する（`bench_harness::run` を計測実行系として使う
    /// `HarnessBenchGate` を runner とする）。
    pub fn new() -> Self {
        Self::default()
    }

    /// baseline・candidate ワークロードを `iterations` 回（[`MIN_BENCH_ITERATIONS`] 以上）
    /// 計測し、[`BenchSignal`] を返す。
    ///
    /// 計測設定は `bench_harness::MeasurementConfig` の spec 下限（`Default`。
    /// warmup 20・計測 20。`bench-harness/src/protocol.rs`）を型推論のみで渡す
    /// （モジュール冒頭ドキュメント「依存方向」参照。下限自体は `HarnessBenchGate`
    /// が既に強制するため本モジュールで別途検査しない）。計測実行系そのものは
    /// `runner`（`bench_harness::run` を呼ぶ `HarnessBenchGate`）に委ね、本メソッドは
    /// 判定ロジックへ渡す前段のエラー正規化のみを担う（受け入れ条件「ベンチゲートが
    /// bench-harness 経由で完走する」は `HarnessBenchGate::measure` への委譲で満たす）。
    ///
    /// # Errors
    ///
    /// 計測・検証に失敗した場合 [`VerifyBenchError`]。
    pub fn run(
        &self,
        iterations: usize,
        baseline: &mut dyn FnMut(),
        candidate: &mut dyn FnMut(),
    ) -> Result<BenchSignal, VerifyBenchError> {
        self.runner
            .measure(&Default::default(), iterations, baseline, candidate)
            .map_err(VerifyBenchError::from)
    }
}
