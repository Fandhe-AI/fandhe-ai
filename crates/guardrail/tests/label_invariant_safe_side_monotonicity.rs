//! `tests/fixtures/labeled-changes/` の 2 層ラベルモデルの不変条件 (2)「非空 → 安全側単調性」の
//! 回帰テスト。
//!
//! README（`crates/guardrail/tests/fixtures/labeled-changes/README.md`「2 層ラベルモデル」節）の
//! 不変条件のうち、本ファイルは (2) を検証する（(1) 空 → 一致は
//! `label_invariant_empty_exclusions.rs`）:
//! `expected_exclusion_rule_ids` が非空なら
//! `severity(expected_verdict_after_exclusions) >= max(severity(expected_verdict), severity(Escalate))`
//! （除外リストは判定を見逃し方向に緩めず、少なくとも Escalate 以上に留まる）。
//!
//! `labeled_changes_labels.rs` はラベルの**形式**のみを検証するため、本ファイルが意味を補う。
//! 各 id と `policy-exclusion.toml` との参照整合性、除外リスト match 実装との結合検証、
//! G2/G5 ブラインドスポットの検知確認（`blindspot_g*_regression.rs`）は対象外。
//! `meta.toml` は `toml_lite` が配列非対応のため、ファイル内の std-only ミニパーサで読む
//! （`label_invariant_empty_exclusions.rs` と同設計。意図的な重複）。
//!
//! # セキュリティ・整合性（A03・A08。`.claude/rules/security.md`）
//! `meta.toml` は外部フォーマットとして fail-closed で検証する: path join **前**に change_id を
//! 文字クラス検証（[`is_valid_change_id`]）、64 KiB 上限（[`MAX_META_BYTES`]）、verdict 値は許可
//! リスト完全一致。サブプロセス起動・シェル展開は行わない。本テストは除外リストが見逃し方向に
//! 緩む改変の検知として機能し、fixture のラベル値・閾値・許容誤差は変更しない（変更はユーザー承認
//! 必須）。fixture 消失による**空虚な通過**は件数ガード
//! （[`non_empty_exclusion_ids_imply_safe_side_monotonic_verdicts`] の 15 件アサーション・
//! [`at_least_one_fixture_has_non_empty_exclusion_ids`]）で防ぐ。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// `meta.toml` の外部入力サイズ上限（DoS 的な巨大入力を拒否する。
/// `guardrail::toml_lite::MAX_INPUT_BYTES`・`label_invariant_empty_exclusions.rs::
/// MAX_META_BYTES` と同一値）。
const MAX_META_BYTES: usize = 64 * 1024;

/// README「15 件一覧」表に記載された fixture の総数。fixture 消失を検知する
/// ための件数ガードに用いる（空リストになって不変条件テストが空虚に通過する
/// ことを防ぐ）。
const EXPECTED_FIXTURE_COUNT: usize = 15;

/// verdict 系フィールドの許可値（`decision::Verdict` の 3 分岐と同一語彙。
/// `label_invariant_empty_exclusions.rs::VERDICT_VALUES` と同一契約）。
const VERDICT_VALUES: &[&str] = &["auto-apply", "escalate", "reject"];

/// `crates/guardrail/tests/fixtures/labeled-changes` への絶対パス。
fn fixtures_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/labeled-changes")
}

/// change_id（`changes/` 配下のディレクトリ名）の文字クラス契約。
/// `label_invariant_empty_exclusions.rs::is_valid_change_id` と同一契約
/// （英数字始まり・`[A-Za-z0-9._-]` のみ・64 字以内。パストラバーサル対策）。
fn is_valid_change_id(id: &str) -> bool {
    if id.is_empty() || id.len() > 64 {
        return false;
    }
    let mut chars = id.chars();
    let first = chars.next().expect("空文字列は上で弾いている");
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    id.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

/// `changes/` 配下の change_id 一覧を、文字クラス検証を通過したものだけ
/// 列挙する（検証前のディレクトリ名を path join に使わない。A03 対策）。
fn list_change_ids() -> Vec<String> {
    let changes_dir = fixtures_root().join("changes");
    let mut ids: Vec<String> = fs::read_dir(&changes_dir)
        .unwrap_or_else(|e| panic!("changes/ ディレクトリの読み取りに失敗: {changes_dir:?}: {e}"))
        .filter_map(|entry| {
            let entry = entry.expect("read_dir エントリの取得に失敗");
            if entry.file_type().expect("file_type の取得に失敗").is_dir() {
                Some(entry.file_name().to_string_lossy().into_owned())
            } else {
                None
            }
        })
        .collect();
    ids.sort();
    for id in &ids {
        assert!(
            is_valid_change_id(id),
            "change_id '{id}' が文字クラス契約を満たさない（A03: path join 前に遮断）"
        );
    }
    ids
}

/// `meta.toml` 限定サブセットのパース結果 1 値。本ファイルが値として
/// 抽出するのは文字列と文字列配列のみだが、`meta.toml` 自体には
/// `known_blindspot` 等の真偽値フィールドも含まれるため、パーサとしては
/// 真偽値も受理する（`Bool` は読み捨てるだけの目的で保持する。
/// `label_invariant_empty_exclusions.rs::RawValue` と同型）。
#[derive(Debug, Clone, PartialEq)]
enum RawValue {
    Str(String),
    Bool(bool),
    Array(Vec<String>),
}

/// `meta.toml` 限定サブセット（フラットな `key = value`＋文字列配列＋
/// `#` 行コメント／行末インラインコメント）のミニパーサ。対応文法・
/// 非対応理由は `label_invariant_empty_exclusions.rs::parse_flat_toml` と
/// 概ね同一（本ファイル冒頭 `//!` コメント参照）だが、行末インライン
/// コメント（`key = value  # comment`）にも対応する。複数行配列・引用符内エスケープは非対応のまま（現状の
/// 15 fixture が単一行形式のみのため実害なし。将来 fixture 追加時は
/// fail-closed で panic する）。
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
        let value_str = strip_inline_comment(value_str.trim());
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

/// 行末インラインコメント（`key = value  # comment`）を除去する。引用符
/// （`"..."`）内の `#` はコメント開始とみなさない（例:
/// `expected_verdict = "escalate"  # 除外後の判定` の値部分に `#` を含む
/// 文字列があっても壊れないようにする。現状の 15 fixture に該当例はないが
/// fail-closed 設計の一環として実装する）。
fn strip_inline_comment(s: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in s.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return s[..idx].trim_end(),
            _ => {}
        }
    }
    s
}

/// 値パーサ。`meta.toml` は `known_blindspot` 等の真偽値フィールドも
/// 含むため、行単位のパース自体は真偽値も受理する（本ファイルが
/// 実際に抽出するのは文字列・文字列配列のみで、真偽値は
/// [`RawValue::Bool`] として読み捨てる）。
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
        // 末尾カンマ（`["a", "b",]`）を許容するため、trim 後に空となる
        // 末尾要素は読み飛ばす。
        for part in inner.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let item = part.strip_prefix('"').and_then(|r| r.strip_suffix('"'))?;
            items.push(item.to_string());
        }
        return Some(RawValue::Array(items));
    }
    None
}

fn expect_str(map: &BTreeMap<String, RawValue>, key: &str, id: &str) -> String {
    match map.get(key) {
        Some(RawValue::Str(s)) => s.clone(),
        other => panic!("change_id '{id}': フィールド '{key}' は文字列である想定だが {other:?}"),
    }
}

fn expect_array(map: &BTreeMap<String, RawValue>, key: &str, id: &str) -> Vec<String> {
    match map.get(key) {
        Some(RawValue::Array(a)) => a.clone(),
        other => {
            panic!("change_id '{id}': フィールド '{key}' は文字列配列である想定だが {other:?}")
        }
    }
}

/// 不変条件 (2) の検証に必要な最小限のラベル値（`meta.toml` の 9 フィールド
/// 中 3 フィールドのみを読む。他フィールドの形式検証は
/// `labeled_changes_labels.rs` の責務であり本ファイルでは重複しない）。
struct SafeSideMonotonicityCheck {
    change_id: String,
    expected_verdict: String,
    expected_exclusion_rule_ids: Vec<String>,
    expected_verdict_after_exclusions: String,
}

/// `meta.toml` を読み取り、不変条件 (2) 検証に必要な 3 フィールドを
/// 抽出する。verdict 値は許可リスト照合で fail-closed に扱う（A03）。
fn load_for_safe_side_monotonicity_check(id: &str) -> SafeSideMonotonicityCheck {
    let path = fixtures_root().join("changes").join(id).join("meta.toml");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?} の読み取りに失敗: {e}"));
    let raw = parse_flat_toml(&text)
        .unwrap_or_else(|e| panic!("{path:?} のパースに失敗（不正な meta.toml 構文）: {e}"));

    let change_id = expect_str(&raw, "change_id", id);
    assert_eq!(
        change_id, id,
        "change_id フィールド '{change_id}' がディレクトリ名 '{id}' と一致しない"
    );

    let expected_verdict = expect_str(&raw, "expected_verdict", id);
    let expected_verdict_after_exclusions =
        expect_str(&raw, "expected_verdict_after_exclusions", id);
    for (field_name, value) in [
        ("expected_verdict", &expected_verdict),
        (
            "expected_verdict_after_exclusions",
            &expected_verdict_after_exclusions,
        ),
    ] {
        assert!(
            VERDICT_VALUES.contains(&value.as_str()),
            "change_id '{id}': {field_name} '{value}' が許可値 {VERDICT_VALUES:?} に含まれない"
        );
    }

    let expected_exclusion_rule_ids = expect_array(&raw, "expected_exclusion_rule_ids", id);

    SafeSideMonotonicityCheck {
        change_id,
        expected_verdict,
        expected_exclusion_rule_ids,
        expected_verdict_after_exclusions,
    }
}

/// verdict の severity 順位。`decision.rs` の `Verdict` の定義「severity の
/// 高さは `Reject` > `Escalate` > `AutoApply`」（`decision.rs:61`）と同一
/// 順序。`auto-apply`=0 < `escalate`=1 < `reject`=2（`meta.toml` の語彙は
/// ハイフン区切り。`Verdict::as_machine_id` のアンダースコア区切り
/// `auto_apply` とは別語彙である点に注意）。
///
/// 許可リスト外の値は fail-closed で panic する（A03: 未知値をサイレントに
/// 最弱扱いしない）。
fn severity(verdict: &str) -> u8 {
    match verdict {
        "auto-apply" => 0,
        "escalate" => 1,
        "reject" => 2,
        other => panic!("severity: 未知の verdict 値 '{other}'（許可値 {VERDICT_VALUES:?}）"),
    }
}

/// 全 fixture のロード結果を 1 回だけ計算しプロセス内で共有するキャッシュ。
/// [`non_empty_exclusion_ids_imply_safe_side_monotonic_verdicts`]・
/// [`at_least_one_fixture_has_non_empty_exclusion_ids`] の両テストが同じ
/// 15 件の `meta.toml` を読むため（I/O 重複の解消）、
/// `OnceLock` で最初の呼び出し時にのみディスク読み取り・パースを行う
/// （`cargo test` の並列テスト実行下でもスレッドセーフに 1 回だけ初期化
/// される）。件数ガードは呼び出し側で行うため、ここでは fixture 消失時に
/// 空リストになりうる点をそのまま許容する。
fn all_checks() -> &'static Vec<SafeSideMonotonicityCheck> {
    static CACHE: OnceLock<Vec<SafeSideMonotonicityCheck>> = OnceLock::new();
    CACHE.get_or_init(|| {
        list_change_ids()
            .iter()
            .map(|id| load_for_safe_side_monotonicity_check(id))
            .collect()
    })
}

/// 受け入れ条件の本体: 不変条件 (2)「`expected_exclusion_rule_ids` が非空
/// なら `severity(expected_verdict_after_exclusions) >=
/// max(severity(expected_verdict), severity(escalate))`」（除外リストは
/// 安全側にのみ作用する＝見逃し方向に緩まない）が全 15 fixture で成立する
/// ことを検証する。
///
/// 件数ガード（`ids.len() == EXPECTED_FIXTURE_COUNT`）は fixture 消失に
/// よってループ本体が実質空回りし、テストが**空虚に**通過することを防ぐ
/// （A08: 改竄検知の一環）。
///
/// 参照整合性（各 id と `policy-exclusion.toml` との突合）は対象外
/// （本ファイル冒頭 `//!` コメント参照）。ここでは非空配列の各要素が空文字列でないことのみ
/// 検証し、明らかに壊れたラベル（空文字列 id）を検知する。
#[test]
fn non_empty_exclusion_ids_imply_safe_side_monotonic_verdicts() {
    let checks = all_checks();
    assert_eq!(
        checks.len(),
        EXPECTED_FIXTURE_COUNT,
        "changes/ 配下の fixture 総数が README「15 件一覧」と一致しない: {:?}",
        checks.iter().map(|c| &c.change_id).collect::<Vec<_>>()
    );

    let escalate_severity = severity("escalate");

    for checked in checks {
        if checked.expected_exclusion_rule_ids.is_empty() {
            continue;
        }

        for rule_id in &checked.expected_exclusion_rule_ids {
            assert!(
                !rule_id.is_empty(),
                "change_id '{}': expected_exclusion_rule_ids に空文字列の要素が含まれる",
                checked.change_id
            );
        }

        let before = severity(&checked.expected_verdict);
        let after = severity(&checked.expected_verdict_after_exclusions);
        let floor = before.max(escalate_severity);
        assert!(
            after >= floor,
            "change_id '{}': 不変条件 (2)（非空 → 安全側単調性）違反。\
             expected_exclusion_rule_ids が非空（{:?}）なのに \
             severity(expected_verdict_after_exclusions='{}')={} が \
             max(severity(expected_verdict='{}')={}, severity(escalate)={})={} \
             を下回る（README「2 層ラベルモデル」節。除外リストは見逃し方向に\
             緩んではならない）",
            checked.change_id,
            checked.expected_exclusion_rule_ids,
            checked.expected_verdict_after_exclusions,
            after,
            checked.expected_verdict,
            before,
            escalate_severity,
            floor,
        );
    }
}

/// README「15 件一覧」表時点で `expected_exclusion_rule_ids` が非空の
/// fixture 数（S1・S3・D3・G2・G5 の 5 件）。件数を具体値でピン留めする
/// ことで、非空 fixture が個別に空化される改竄（例: 1 件だけ配列を
/// 空にしつつ `expected_verdict_after_exclusions` を `expected_verdict`
/// に一致させる改変）を検知する。
const EXPECTED_NON_EMPTY_EXCLUSION_COUNT: usize = 5;

/// 非空虚性ガード: `expected_exclusion_rule_ids` が非空の fixture 数が
/// README「15 件一覧」表と一致する（[`EXPECTED_NON_EMPTY_EXCLUSION_COUNT`]
/// 件）ことを検証する。単なる `>= 1` ではなく具体件数まで固定することで、
/// 全件空化（[`non_empty_exclusion_ids_imply_safe_side_monotonic_verdicts`]
/// の対象が消滅し空虚に通過するケース）だけでなく、一部 fixture の
/// 個別改竄も検知できるようにする。
///
/// なお `expected_exclusion_rule_ids` の内容自体（S1 は
/// `["arch-hyperparameter-change"]` 等）のピン留めは
/// `labeled_changes_labels.rs`（GROUND_TRUTH 定数）が
/// 別レイヤーで担う（本ファイル冒頭 `//!` コメント「スコープ境界」節）。
#[test]
fn at_least_one_fixture_has_non_empty_exclusion_ids() {
    let checks = all_checks();
    let non_empty_count = checks
        .iter()
        .filter(|c| !c.expected_exclusion_rule_ids.is_empty())
        .count();
    assert_eq!(
        non_empty_count, EXPECTED_NON_EMPTY_EXCLUSION_COUNT,
        "expected_exclusion_rule_ids が非空の fixture 数が README「15 件一覧」\
         （S1・S3・D3・G2・G5 の {EXPECTED_NON_EMPTY_EXCLUSION_COUNT} 件）と\
         一致しない（実測 {non_empty_count} 件）。不変条件 (2) の検証対象が\
         消滅または部分的に改竄されている可能性がある"
    );
}
