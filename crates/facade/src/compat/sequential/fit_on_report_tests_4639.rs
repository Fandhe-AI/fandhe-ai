//! イシュー #4639: [`FitOnFindings`] の収集・整形の単体テスト（副作用のない純関数）。
//! 層・optimizer・損失を含む複数箇所の報告は `training/fit_on_report_tests_4639.rs` が検査する。

use super::fit_on_report::*;
use fandhe_ai_tensor_core::BackendError;

const CTX: &str = "Sequential::fit_on";

fn unsupported(m: &str) -> BackendError {
    BackendError::Unsupported(format!("{CTX}: {m}"))
}

fn report(fs: FitOnFindings) -> String {
    match fs.finish(CTX) {
        Err(BackendError::Unsupported(m)) => m,
        other => panic!("Unsupported を期待: {other:?}"),
    }
}

#[test]
fn empty_findings_finish_ok() {
    assert!(FitOnFindings::new().finish(CTX).is_ok());
}

#[test]
fn single_and_multiple_findings_are_numbered_and_prefix_is_stripped_once() {
    let mut fs = FitOnFindings::new();
    fs.push(format!("{CTX}: 層 0（Transpose）は未対応"));
    fs.push(format!("{CTX}: 層 1（Conv1d）は未対応"));
    let m = report(fs);
    assert!(m.starts_with(&format!("{CTX}: GPU の学習ループでは未対応の構成が 2 件")));
    assert!(m.contains("\n  1. 層 0（Transpose）は未対応"), "{m}");
    assert!(m.contains("\n  2. 層 1（Conv1d）は未対応"), "{m}");
    // 接頭辞はヘッダの 1 回だけ。
    assert_eq!(m.matches(&format!("{CTX}: ")).count(), 1, "{m}");
}

#[test]
fn header_points_to_support_table_and_avoids_internal_words() {
    let mut fs = FitOnFindings::new();
    fs.push(format!("{CTX}: x"));
    let m = report(fs);
    assert!(m.contains(SUPPORT_TABLE_PATH), "{m}");
    assert!(m.contains(SUPPORT_TABLE_SECTION), "{m}");
    assert!(m.contains(SUPPORT_TABLE_URL), "{m}");
    // 既存テストが「層判定へ進んだ証拠」として MemoryOps の語の不在を見る。
    assert!(!m.contains("MemoryOps"), "{m}");
    assert!(!m.contains("決定記録"), "{m}");
}

#[test]
fn duplicates_are_dropped() {
    let mut fs = FitOnFindings::new();
    fs.push(format!("{CTX}: 同じ理由"));
    fs.push(format!("{CTX}: 同じ理由"));
    let m = report(fs);
    assert!(m.contains("未対応の構成が 1 件"), "{m}");
}

#[test]
fn listing_is_capped_with_remaining_count() {
    let mut fs = FitOnFindings::new();
    for i in 0..(MAX_LISTED + 5) {
        fs.push(format!("{CTX}: 層 {i} は未対応"));
    }
    let m = report(fs);
    assert!(m.contains(&format!("が {} 件", MAX_LISTED + 5)), "{m}");
    assert!(
        m.contains(&format!("{}. 層 {} は未対応", MAX_LISTED, MAX_LISTED - 1)),
        "{m}"
    );
    assert!(!m.contains(&format!("{}. 層", MAX_LISTED + 1)), "{m}");
    assert!(m.contains("ほか 5 件"), "{m}");
}

#[test]
fn structure_note_only_when_marked() {
    let mut fs = FitOnFindings::new();
    fs.push(format!("{CTX}: a"));
    assert!(!report(fs).contains("追加の未対応が出ることがある"));
    let mut fs = FitOnFindings::new();
    fs.push(format!("{CTX}: a"));
    fs.mark_structure_unchecked();
    assert!(report(fs).contains("追加の未対応が出ることがある"));
}

#[test]
fn absorb_collects_unsupported_and_propagates_other_errors_by_order() {
    // Unsupported は集める。
    let mut fs = FitOnFindings::new();
    assert!(fs.absorb(Err(unsupported("a"))).is_ok());
    assert!(fs.absorb(Ok(())).is_ok());
    assert!(!fs.is_empty());
    // 何も集まっていなければ別の型は即伝播（従来の優先順位）。
    let mut fs = FitOnFindings::new();
    let e = fs
        .absorb(Err(BackendError::DeviceUnavailable("d".into())))
        .unwrap_err();
    assert!(matches!(e, BackendError::DeviceUnavailable(_)));
    // 集まっていれば報告を優先して捨てる。
    let mut fs = FitOnFindings::new();
    fs.absorb(Err(unsupported("a"))).unwrap();
    assert!(
        fs.absorb(Err(BackendError::InvalidArgument("i".into())))
            .is_ok()
    );
    assert!(matches!(fs.finish(CTX), Err(BackendError::Unsupported(_))));
}

/// メッセージが指す対応表のファイルと節が実在する（ガイドを改名・改題したときに案内が宙に浮かない）。
#[test]
fn support_table_target_exists_in_the_guide() {
    let guide = include_str!("../../../../../site/guides/gpu-training.md");
    assert!(
        guide.contains(&format!("\n## {SUPPORT_TABLE_SECTION}\n")),
        "site/guides/gpu-training.md に「## {SUPPORT_TABLE_SECTION}」の見出しがない"
    );
    assert!(SUPPORT_TABLE_PATH.ends_with("gpu-training.md"));
    assert!(SUPPORT_TABLE_URL.ends_with("/guides/gpu-training/"));
}
