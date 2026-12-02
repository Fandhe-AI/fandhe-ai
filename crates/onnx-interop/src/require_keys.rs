//! ロード済みキーマップに対する期待キー集合の充足検査。
//!
//! 重みキー名の対応付けを誤ると無言で skip され欠損に気づけない詰まり
//! （`docs/spec/03-poc/poc-v2-6-interop/README.md` 詰まりポイント #2）への対策として、
//! 期待キーが全て存在するかを検査し、不足は型付きエラーで報告する
//! （無言 skip は禁止。`.claude/rules/coding-rust.md` の `unwrap()`/`expect()` 禁止方針とも整合）。
//!
//! # 呼び出し契約
//!
//! - 前提: safetensors ロード直後・モデル構築前に呼び、`Err` を伝播させる。期待キー一覧は
//!   呼び出し側が明示的に渡す。
//! - 範囲: キー**不足**の検査のみ。余剰キー（期待集合に無いキー）の検出は対象外。
//! - 型: 値型 `V` は汎用で、特定のテンソル型に結合しない（`HashMap<String, Tensor<f32>>`
//!   にもそのまま使える）。
//!
//! # 診断性
//!
//! 参照実装（`docs/spec/03-poc/poc-v2-6-interop/code/rust/src/st_load.rs:85-95`）は最初の
//! 不足キー 1 件のみを報告するが、本実装は**全不足キーを収集**し [`LoadError::MissingKeys`]
//! として一括報告する（ソート済み）。`st_load` 側の `LoadError` とは別型として並存する。

use std::collections::HashMap;
use std::fmt;

/// `require_keys()` の失敗を表す型付きエラー。
///
/// `Display` + `std::error::Error` を実装し、呼び出し側が `?` でそのまま伝播できる
/// （本番経路での `unwrap()`/`expect()` を避けるため。`.claude/rules/coding-rust.md`）。
///
/// `#[non_exhaustive]` を付与し、#73 マージ後のロード失敗系バリアント追加（本モジュールの
/// `//!` 「#73 との関係」節参照）を非破壊にする。同クレート内の `ShapeError`・
/// `AutodiffError` と同様の方針（クレート外の網羅的 match を破壊的変更にしない）。
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoadError {
    /// 期待キー集合のうちマップに存在しなかったキー名の一覧（ソート済み・重複除去済み）。
    MissingKeys(Vec<String>),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::MissingKeys(keys) => {
                write!(f, "必須テンソルキーが見つかりません: {}", keys.join(", "))
            }
        }
    }
}

impl std::error::Error for LoadError {}

/// 期待するキー集合がすべてマップに存在するか検査する。
///
/// safetensors ロード直後・モデル構築前に呼び出す契約（本モジュールの `//!` 参照）。
/// 不足キーがあれば全件を収集し `LoadError::MissingKeys` として返す（無言 skip 禁止。
/// v1 PoC-6 詰まりポイント #2 対策・TASK-7.1b・REQ-7）。
///
/// キーマップの値型 `V` は汎用化しており、`tensor-core::Tensor<f32>` 等どの値型の
/// `HashMap<String, V>` に対しても呼び出せる（#73 マージ前後で API 変更不要にするため。
/// 本モジュールの `//!` 「#73 との関係」節を参照）。
pub fn require_keys<V>(map: &HashMap<String, V>, keys: &[&str]) -> Result<(), LoadError> {
    let mut missing: Vec<String> = keys
        .iter()
        .filter(|k| !map.contains_key(**k))
        .map(|k| (*k).to_string())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    missing.sort();
    missing.dedup();
    Err(LoadError::MissingKeys(missing))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_key_is_reported_not_skipped() {
        let map: HashMap<String, ()> = HashMap::new();
        let err = require_keys(&map, &["fc1.weight"]).unwrap_err();
        assert_eq!(err, LoadError::MissingKeys(vec!["fc1.weight".to_string()]));
    }

    #[test]
    fn all_keys_present_is_ok() {
        let mut map: HashMap<String, ()> = HashMap::new();
        map.insert("fc1.weight".to_string(), ());
        map.insert("fc1.bias".to_string(), ());
        assert!(require_keys(&map, &["fc1.weight", "fc1.bias"]).is_ok());
    }

    #[test]
    fn multiple_missing_keys_are_reported_in_deterministic_order() {
        let map: HashMap<String, ()> = HashMap::new();
        let err = require_keys(&map, &["fc2.weight", "fc1.bias", "fc1.weight"]).unwrap_err();
        match err {
            LoadError::MissingKeys(keys) => {
                assert_eq!(
                    keys,
                    vec![
                        "fc1.bias".to_string(),
                        "fc1.weight".to_string(),
                        "fc2.weight".to_string(),
                    ]
                );
            }
        }
    }

    #[test]
    fn duplicate_expected_keys_do_not_duplicate_missing_report() {
        let map: HashMap<String, ()> = HashMap::new();
        let err = require_keys(&map, &["fc1.weight", "fc1.weight"]).unwrap_err();
        assert_eq!(err, LoadError::MissingKeys(vec!["fc1.weight".to_string()]));
    }

    #[test]
    fn empty_expected_keys_is_ok_even_for_empty_map() {
        let map: HashMap<String, ()> = HashMap::new();
        assert!(require_keys(&map, &[]).is_ok());
    }
}
