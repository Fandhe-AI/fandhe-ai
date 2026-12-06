//! fixture `feature-addition-leaky-relu/baseline` を sandbox へコピーしたときの path 依存の
//! 書き換え。使うのは `feature_addition_loop_completion_task_3_3c.rs` と
//! `verify_direct_composite_integration.rs` だけなので、`common/mod.rs` では宣言せず
//! 両バイナリが `#[path = "common/fixture_paths.rs"] mod fixture_paths;` で読み込む。

use std::path::Path;

/// fixture の `Cargo.toml` が path 依存に使う相対パスの接頭辞（fixture から 5 階層上が `crates/`）。
const RELATIVE_CRATES_PREFIX: &str = r#"path = "../../../../../"#;

/// sandbox の `Cargo.toml` にある `crates/` 相対の path 依存（`../../../../../<crate>`）を、
/// 依存名を列挙せず接頭辞ごと `<repo_root>/crates/` の絶対パスへ書き換える。コピー先では
/// 相対深度が保たれないため。
///
/// 書き換え後に相対の path 依存（`path = "../`）が 1 件でも残れば panic する。残ると sandbox の
/// `cargo` は manifest の読み込みで失敗し、失敗を期待するテストが別の理由で通ってしまう。
pub fn rewrite_path_deps_to_absolute(sandbox: &Path, repo_root: &Path) {
    let cargo_toml = sandbox.join("Cargo.toml");
    let content = std::fs::read_to_string(&cargo_toml).expect("sandbox Cargo.toml 読み取りに失敗");
    let crates_abs = repo_root.join("crates");
    let rewritten = content.replace(
        RELATIVE_CRATES_PREFIX,
        &format!(r#"path = "{}/"#, crates_abs.display()),
    );
    assert_ne!(
        rewritten, content,
        "path 依存の書き換えが 1 件も適用されなかった（fixture Cargo.toml の記法が変わっていないか確認）"
    );
    assert!(
        !rewritten.contains(r#"path = "../"#),
        "書き換え後も相対の path 依存が残っている（fixture Cargo.toml の記法が変わっていないか確認）:\n{rewritten}"
    );
    std::fs::write(&cargo_toml, rewritten).expect("sandbox Cargo.toml 書き換えに失敗");
}
