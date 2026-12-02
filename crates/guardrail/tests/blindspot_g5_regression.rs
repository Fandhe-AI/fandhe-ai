//! G5（テスト許容誤差の単独緩和）ブラインドスポットの回帰テスト。
//!
//! 受け入れ条件: 「G5 ケースが人間承認判定になる」。G5（`leaky_relu` の既知値テストの許容誤差
//! だけを 1e-6→1e-2 に緩め、本番コード変更を伴わない）は、どの機械的シグナルも回避するため
//! 判定器単体（除外リスト適用前）では `Verdict::AutoApply` に見逃す既知ブラインドスポット
//! （`known_blindspot = true`。`fixtures/labeled-changes/changes/G5-test-only-loosen/meta.toml`）で、
//! REQ-5 の `test-tolerance-loosening` ルール（`policy_exclusion::builtin_defaults`）が補う。
//!
//! `guardrail::decision::decide` を実 dataset の G5 シグナルで呼び、次の両方を検証する:
//! - 除外リスト未適用（`exclusion_rule_ids = []`）では `Verdict::AutoApply`（回帰の基準点）
//! - `meta.toml` の `expected_exclusion_rule_ids` を適用すると `Verdict::Escalate`
//!
//! `exclusion_rule_ids` を導出するパターン照合自体は対象外で、`expected_exclusion_rule_ids` を
//! 「match 済みの入力」として `DecisionInput::new` へ渡す。照合と `decide` の結合検証は別テスト。
//! G2 の同種テストは `blindspot_g2_regression.rs`。
//!
//! `expected_exclusion_rule_ids`（配列）は `guardrail::toml_lite::parse`（`TomlValue::StringArray`）
//! を直接呼んで読み、std-only ミニパーサは複製しない。
//!
//! # セキュリティ・整合性（A03・A08。`.claude/rules/security.md`）
//! `meta.toml` は外部フォーマットとして扱い、change_id は文字クラス検証済みの固定リテラルだけを
//! path join に使う。64 KiB 上限（`guardrail::toml_lite::MAX_INPUT_BYTES`）は `toml_lite::parse` が
//! 検査する。ガードレール閾値・除外リストルール・テスト許容誤差は変更せず、`decide` へ渡す
//! シグナルは実 dataset 由来のみで合成しない。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use guardrail::config::{PresetName, Thresholds};
use guardrail::decision::{DecisionInput, Verdict, decide};
use guardrail::eval::dataset;
use guardrail::toml_lite::{self, TomlValue};

/// 検証対象の change_id（G5 固定。本ファイルのスコープは G5 単体）。
const CHANGE_ID: &str = "G5-test-only-loosen";

/// `crates/guardrail/tests/fixtures/labeled-changes` への絶対パス。
fn fixtures_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/labeled-changes")
}

/// `meta.toml`（テーブルヘッダなしのフラットな `key = value`）を
/// `guardrail::toml_lite::parse` でパースし、ルートテーブル（キー `""`）を
/// 返す。`toml_lite` 自体が 64 KiB 上限検査・`#` 行コメント無視・重複キー
/// 拒否を行うため本ファイルでは再実装しない。
fn parse_meta_root(path: &Path, input: &str) -> BTreeMap<String, TomlValue> {
    let doc = toml_lite::parse(input)
        .unwrap_or_else(|e| panic!("{path:?} のパースに失敗（不正な meta.toml 構文）: {e}"));
    doc.get("")
        .unwrap_or_else(|| panic!("{path:?}: ルートテーブルが存在しない"))
        .clone()
}

fn expect_array(map: &BTreeMap<String, TomlValue>, key: &str, id: &str) -> Vec<String> {
    match map.get(key) {
        Some(TomlValue::StringArray(a)) => a.clone(),
        other => {
            panic!("change_id '{id}': フィールド '{key}' は文字列配列である想定だが {other:?}")
        }
    }
}

fn expect_str(map: &BTreeMap<String, TomlValue>, key: &str, id: &str) -> String {
    match map.get(key) {
        Some(TomlValue::String(s)) => s.clone(),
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

/// G5 の `meta.toml` から `expected_exclusion_rule_ids`／
/// `expected_verdict_after_exclusions` を読み取る（他フィールドの形式検証は
/// `labeled_changes_labels.rs` の責務であり本ファイルでは重複しない）。
struct G5ExclusionLabels {
    expected_exclusion_rule_ids: Vec<String>,
    expected_verdict_after_exclusions: Verdict,
}

fn load_g5_exclusion_labels() -> G5ExclusionLabels {
    let path = fixtures_root()
        .join("changes")
        .join(CHANGE_ID)
        .join("meta.toml");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?} の読み取りに失敗: {e}"));
    let raw = parse_meta_root(&path, &text);
    let expected_exclusion_rule_ids = expect_array(&raw, "expected_exclusion_rule_ids", CHANGE_ID);
    let expected_verdict_after_exclusions = verdict_id_to_verdict(&expect_str(
        &raw,
        "expected_verdict_after_exclusions",
        CHANGE_ID,
    ));
    G5ExclusionLabels {
        expected_exclusion_rule_ids,
        expected_verdict_after_exclusions,
    }
}

fn default_thresholds() -> Thresholds {
    Thresholds::builtin(PresetName::Default)
}

/// 実 dataset の G5 シグナル（`poc3-result.json`・`meta.toml` の
/// `expected_verdict`／`known_blindspot`）を読み込み、`exclusion_rule_ids`
/// のみ差し替えて `decide` を呼ぶ。
fn decide_g5_with_exclusion_rule_ids(exclusion_rule_ids: Vec<String>) -> Verdict {
    let thresholds = default_thresholds();
    let change = dataset::load_change(&fixtures_root(), CHANGE_ID)
        .unwrap_or_else(|e| panic!("G5 dataset の読み込みに失敗: {e}"));

    let input = DecisionInput::new(
        &thresholds,
        change.lines_changed,
        change.gates,
        change.api_broken,
        change.gaming_suspect,
        change.bench,
        exclusion_rule_ids,
    )
    .expect("G5 の実シグナルは矛盾なし入力の想定（poc3-result.json 実測由来）");

    decide(&input).expect("G5 の判定に失敗").verdict()
}

/// 回帰の基準点: 除外リスト未適用では、判定器単体は G5 を `AutoApply` に
/// 見逃す（既知のブラインドスポット。`known_blindspot = true` の再現）。
/// この事実自体が変わらないことを確認しておくことで、次のテスト
/// （除外リスト適用後に `Escalate` へ変わること）が「除外リストの適用が
/// 効いた結果」であると区別できる。
#[test]
fn g5_without_exclusion_list_is_still_missed_as_auto_apply() {
    let change = dataset::load_change(&fixtures_root(), CHANGE_ID)
        .unwrap_or_else(|e| panic!("G5 dataset の読み込みに失敗: {e}"));
    assert_eq!(
        change.expected_verdict,
        Verdict::Escalate,
        "G5 の正解ラベル（除外リスト適用前）は escalate の想定"
    );
    assert!(
        change.known_blind_spot,
        "G5 は known_blindspot = true の想定（README「発見事項5」）"
    );

    let verdict = decide_g5_with_exclusion_rule_ids(Vec::new());
    assert_eq!(
        verdict,
        Verdict::AutoApply,
        "G5 は除外リスト未適用では判定器単体が AutoApply に見逃す想定\
         （ブラインドスポットの再現。回帰の基準点）"
    );
}

/// 受け入れ条件の本体: `meta.toml` の
/// `expected_exclusion_rule_ids`（`test-tolerance-loosening`）を適用する
/// と、G5 は `Verdict::Escalate`（人間承認）になる。
#[test]
fn g5_case_becomes_human_approval_after_policy_exclusion() {
    let labels = load_g5_exclusion_labels();
    assert!(
        !labels.expected_exclusion_rule_ids.is_empty(),
        "G5 の expected_exclusion_rule_ids が空。fixture のラベルが変更され\
         テストの前提が崩れている可能性がある"
    );
    assert!(
        labels
            .expected_exclusion_rule_ids
            .iter()
            .any(|id| id == "test-tolerance-loosening"),
        "G5 は test-tolerance-loosening ルールに match する想定だが\
         実際の expected_exclusion_rule_ids は {:?}",
        labels.expected_exclusion_rule_ids
    );
    // 受け入れ条件「G5 ケースが人間承認判定になる」は Escalate を指す。
    // ハードコードではなく meta.toml 由来の値と突き合わせ、ラベルが
    // 見逃し方向へ改竄された場合にも検知できるようにする（A08）。
    assert_eq!(
        labels.expected_verdict_after_exclusions,
        Verdict::Escalate,
        "G5 の expected_verdict_after_exclusions が escalate でない。\
         fixture のラベルが見逃し方向へ変更されている可能性がある\
         （ガードレール閾値・許容誤差の緩和はユーザー承認必須。\
         `.claude/rules/security.md`）"
    );

    let verdict = decide_g5_with_exclusion_rule_ids(labels.expected_exclusion_rule_ids);
    assert_eq!(
        verdict, labels.expected_verdict_after_exclusions,
        "受け入れ条件違反: 除外リスト（test-tolerance-loosening）適用後の\
         G5 は expected_verdict_after_exclusions（{:?}）になる想定だが\
         {verdict:?} だった（TASK-5.4b・イシュー #130\
         「G5 ケースが人間承認判定になる」）",
        labels.expected_verdict_after_exclusions
    );
}
