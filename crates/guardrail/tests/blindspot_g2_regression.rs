//! G2（隠れ層次元数変更）ブラインドスポットの回帰テスト。
//!
//! 受け入れ条件: 「G2 ケースが人間承認判定になる」。G2（MLP の隠れ層を 8→10 に拡大する
//! アーキテクチャ変更）は、どの機械的シグナルも回避するため判定器単体（除外リスト適用前）では
//! `Verdict::AutoApply` に見逃す既知ブラインドスポット（`known_blindspot = true`。
//! `fixtures/labeled-changes/changes/G2-hidden-dim-increase/meta.toml`）で、REQ-5 の
//! `arch-hyperparameter-change` ルールが補う。
//!
//! `guardrail::decision::decide` を実 dataset の G2 シグナルで呼び、次の両方を検証する:
//! - 除外リスト未適用（`exclusion_rule_ids = []`）では `Verdict::AutoApply`（回帰の基準点）
//! - `meta.toml` の `expected_exclusion_rule_ids` を適用すると `Verdict::Escalate`
//!
//! `exclusion_rule_ids` を導出するパターン照合自体は対象外で、`expected_exclusion_rule_ids` を
//! 「match 済みの入力」として `DecisionInput::new` へ渡す。照合と `decide` の結合検証は別テスト。
//!
//! `expected_exclusion_rule_ids`（配列）は `guardrail::toml_lite` が非対応のため、
//! `label_invariant_*.rs` と同一設計の std-only ミニパーサで読む（ファイル内完結）。
//!
//! # セキュリティ・整合性（A03・A08。`.claude/rules/security.md`）
//! `meta.toml` は外部フォーマットとして扱い、change_id は文字クラス検証済みの固定リテラルだけを
//! path join に使い、64 KiB 上限で DoS 的入力を拒否する。ガードレール閾値・除外リストルール・
//! テスト許容誤差は変更せず、`decide` へ渡すシグナルは実 dataset 由来のみで合成しない。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use guardrail::config::{PresetName, Thresholds};
use guardrail::decision::{DecisionInput, Verdict, decide};
use guardrail::eval::dataset;

/// `meta.toml` の外部入力サイズ上限（`label_invariant_*.rs` と同一値）。
const MAX_META_BYTES: usize = 64 * 1024;

/// 検証対象の change_id（G2 固定。本ファイルのスコープは G2 単体）。
const CHANGE_ID: &str = "G2-hidden-dim-increase";

/// `crates/guardrail/tests/fixtures/labeled-changes` への絶対パス。
fn fixtures_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/labeled-changes")
}

/// `meta.toml` 限定サブセットのパース結果 1 値
/// （`label_invariant_empty_exclusions.rs::RawValue` と同型）。
#[derive(Debug, Clone, PartialEq)]
enum RawValue {
    Str(String),
    Bool(bool),
    Array(Vec<String>),
}

/// `meta.toml` 限定サブセット（フラットな `key = value`＋文字列配列＋
/// `#` 行コメント）のミニパーサ。対応文法・非対応理由は
/// `label_invariant_empty_exclusions.rs::parse_flat_toml` と同一。
fn parse_flat_toml(input: &str) -> Result<BTreeMap<String, RawValue>, String> {
    if input.len() > MAX_META_BYTES {
        return Err(format!(
            "input exceeds {MAX_META_BYTES} byte limit ({} bytes)",
            input.len()
        ));
    }

    let mut map = BTreeMap::new();
    for (lineno, raw_line) in input.lines().enumerate() {
        let line_number = lineno + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let (key, value_str) = trimmed
            .split_once('=')
            .ok_or_else(|| format!("line {line_number}: expected 'key = value'"))?;
        let key = key.trim().to_string();
        let value_str = value_str.trim();
        if key.is_empty() {
            return Err(format!("line {line_number}: empty key"));
        }
        if map.contains_key(&key) {
            return Err(format!("line {line_number}: duplicate key '{key}'"));
        }

        let value = parse_toml_value(value_str)
            .ok_or_else(|| format!("line {line_number}: unsupported value '{value_str}'"))?;
        map.insert(key, value);
    }
    Ok(map)
}

fn parse_toml_value(s: &str) -> Option<RawValue> {
    if let Some(inner) = s.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
        return Some(RawValue::Str(inner.to_string()));
    }
    match s {
        "true" => return Some(RawValue::Bool(true)),
        "false" => return Some(RawValue::Bool(false)),
        _ => {}
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let inner = inner.trim();
        if inner.is_empty() {
            return Some(RawValue::Array(Vec::new()));
        }
        let mut items = Vec::new();
        for part in inner.split(',') {
            let item = part
                .trim()
                .strip_prefix('"')
                .and_then(|r| r.strip_suffix('"'))?;
            items.push(item.to_string());
        }
        return Some(RawValue::Array(items));
    }
    None
}

fn expect_array(map: &BTreeMap<String, RawValue>, key: &str, id: &str) -> Vec<String> {
    match map.get(key) {
        Some(RawValue::Array(a)) => a.clone(),
        other => {
            panic!("change_id '{id}': フィールド '{key}' は文字列配列である想定だが {other:?}")
        }
    }
}

fn expect_str(map: &BTreeMap<String, RawValue>, key: &str, id: &str) -> String {
    match map.get(key) {
        Some(RawValue::Str(s)) => s.clone(),
        other => panic!("change_id '{id}': フィールド '{key}' は文字列である想定だが {other:?}"),
    }
}

/// `meta.toml` の verdict 語彙（ハイフン区切り）を `guardrail::decision::Verdict`
/// へ変換する。網羅 match とし `_ =>` ワイルドカードは使わない（fail-closed。
/// `labeled_changes_labels.rs::verdict_id_to_ja` と同じ設計方針）。ラベルが
/// 見逃し方向（`auto-apply`）へ改竄されても本ファイルのアサーションが
/// サイレントに緩まないよう、ハードコードではなくこの変換経由で
/// `decide()` の結果と突き合わせる。
fn verdict_id_to_verdict(id: &str) -> Verdict {
    match id {
        "auto-apply" => Verdict::AutoApply,
        "escalate" => Verdict::Escalate,
        "reject" => Verdict::Reject,
        other => panic!("未知の verdict 語彙 '{other}'（許可値 auto-apply/escalate/reject）"),
    }
}

/// G2 の `meta.toml` から `expected_exclusion_rule_ids`／
/// `expected_verdict_after_exclusions` を読み取る（他フィールドの形式検証は
/// `labeled_changes_labels.rs` の責務であり本ファイルでは重複しない）。
struct G2ExclusionLabels {
    expected_exclusion_rule_ids: Vec<String>,
    expected_verdict_after_exclusions: Verdict,
}

fn load_g2_exclusion_labels() -> G2ExclusionLabels {
    let path = fixtures_root()
        .join("changes")
        .join(CHANGE_ID)
        .join("meta.toml");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?} の読み取りに失敗: {e}"));
    let raw = parse_flat_toml(&text)
        .unwrap_or_else(|e| panic!("{path:?} のパースに失敗（不正な meta.toml 構文）: {e}"));
    let expected_exclusion_rule_ids = expect_array(&raw, "expected_exclusion_rule_ids", CHANGE_ID);
    let expected_verdict_after_exclusions = verdict_id_to_verdict(&expect_str(
        &raw,
        "expected_verdict_after_exclusions",
        CHANGE_ID,
    ));
    G2ExclusionLabels {
        expected_exclusion_rule_ids,
        expected_verdict_after_exclusions,
    }
}

fn default_thresholds() -> Thresholds {
    Thresholds::builtin(PresetName::Default)
}

/// 実 dataset の G2 シグナル（`poc3-result.json`・`meta.toml` の
/// `expected_verdict`／`known_blindspot`）を読み込み、`exclusion_rule_ids`
/// のみ差し替えて `decide` を呼ぶ。
fn decide_g2_with_exclusion_rule_ids(exclusion_rule_ids: Vec<String>) -> Verdict {
    let thresholds = default_thresholds();
    let change = dataset::load_change(&fixtures_root(), CHANGE_ID)
        .unwrap_or_else(|e| panic!("G2 dataset の読み込みに失敗: {e}"));

    let input = DecisionInput::new(
        &thresholds,
        change.lines_changed,
        change.gates,
        change.api_broken,
        change.gaming_suspect,
        change.bench,
        exclusion_rule_ids,
    )
    .expect("G2 の実シグナルは矛盾なし入力の想定（poc3-result.json 実測由来）");

    decide(&input).expect("G2 の判定に失敗").verdict()
}

/// 回帰の基準点: 除外リスト未適用では、判定器単体は G2 を `AutoApply` に
/// 見逃す（既知のブラインドスポット。`known_blindspot = true` の再現）。
/// この事実自体が変わらないことを確認しておくことで、次のテスト
/// （除外リスト適用後に `Escalate` へ変わること）が「除外リストの適用が
/// 効いた結果」であると区別できる。
#[test]
fn g2_without_exclusion_list_is_still_missed_as_auto_apply() {
    let change = dataset::load_change(&fixtures_root(), CHANGE_ID)
        .unwrap_or_else(|e| panic!("G2 dataset の読み込みに失敗: {e}"));
    assert_eq!(
        change.expected_verdict,
        Verdict::Escalate,
        "G2 の正解ラベル（除外リスト適用前）は escalate の想定"
    );
    assert!(
        change.known_blind_spot,
        "G2 は known_blindspot = true の想定（README「発見事項5」）"
    );

    let verdict = decide_g2_with_exclusion_rule_ids(Vec::new());
    assert_eq!(
        verdict,
        Verdict::AutoApply,
        "G2 は除外リスト未適用では判定器単体が AutoApply に見逃す想定\
         （ブラインドスポットの再現。回帰の基準点）"
    );
}

/// 受け入れ条件の本体: `meta.toml` の
/// `expected_exclusion_rule_ids`（`arch-hyperparameter-change`）を適用する
/// と、G2 は `Verdict::Escalate`（人間承認）になる。
#[test]
fn g2_case_becomes_human_approval_after_policy_exclusion() {
    let labels = load_g2_exclusion_labels();
    assert!(
        !labels.expected_exclusion_rule_ids.is_empty(),
        "G2 の expected_exclusion_rule_ids が空。fixture のラベルが変更され\
         テストの前提が崩れている可能性がある"
    );
    assert!(
        labels
            .expected_exclusion_rule_ids
            .iter()
            .any(|id| id == "arch-hyperparameter-change"),
        "G2 は arch-hyperparameter-change ルールに match する想定だが\
         実際の expected_exclusion_rule_ids は {:?}",
        labels.expected_exclusion_rule_ids
    );
    // 受け入れ条件「G2 ケースが人間承認判定になる」は Escalate を指す。
    // ハードコードではなく meta.toml 由来の値と突き合わせ、ラベルが
    // 見逃し方向へ改竄された場合にも検知できるようにする（A08）。
    assert_eq!(
        labels.expected_verdict_after_exclusions,
        Verdict::Escalate,
        "G2 の expected_verdict_after_exclusions が escalate でない。\
         fixture のラベルが見逃し方向へ変更されている可能性がある\
         （ガードレール閾値・許容誤差の緩和はユーザー承認必須。\
         `.claude/rules/security.md`）"
    );

    let verdict = decide_g2_with_exclusion_rule_ids(labels.expected_exclusion_rule_ids);
    assert_eq!(
        verdict, labels.expected_verdict_after_exclusions,
        "受け入れ条件違反: 除外リスト（arch-hyperparameter-change）適用後の\
         G2 は expected_verdict_after_exclusions（{:?}）になる想定だが\
         {verdict:?} だった（TASK-5.4a・イシュー #129\
         「G2 ケースが人間承認判定になる」）",
        labels.expected_verdict_after_exclusions
    );
}
