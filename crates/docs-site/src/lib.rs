//! `docs-site`: GitHub Pages 公開ツリー向けの開発者・CI 専用 SSG（静的サイトジェネレータ）。
//!
//! 本体ライブラリとは無関係で `publish = false`。`cargo run -p docs-site -- --root <repo_root> --out <dir>` で起動する。
//!
//! # クレート構成
//!
//! - [`nav`][]: `site/nav.toml` の fail-closed TOML サブセットパーサーと検証
//! - [`html`][]: 最小 HTML ノード層。HTML 文字列化はここへ集約し、エスケープを迂回させない
//! - [`markdown`][]: 自作 Markdown → `html::Node` 変換（外部クレート非依存）
//! - [`layout`][]: ページ骨格（ヘッダ・サイドバー・本文・テーマトグル・検索 UI）
//! - [`theme`][]: 埋め込みテーマ CSS 定数
//! - `search`・`script`: 全文検索インデックス生成と、テーマ切替・検索のクライアント側 JS 定数
//! - [`linkcheck`][]: リンク・アンカー・アセット参照の実在検査。壊れていれば `build` は何も書かない
//! - [`build`][]: 上記を結線するパイプライン。`linkcheck::check_links` は `pub(crate)` のためコードスパンで参照する
//!
//! # unsafe の使用範囲
//!
//! クレート全体で `unsafe` を `deny` し、`build` 内の非公開 `fd_walk`（unix 版）だけ `#[allow(unsafe_code)]` する。
//! `fd_walk` は `openat` 系（`O_NOFOLLOW`）で fd 相対にアクセスし、パス文字列検証では防げない
//! 中間ディレクトリの symlink 差し替え（TOCTOU）を閉じる。`std` に fd 相対 API が無いため libc を `extern "C"` で直接宣言する。
#![deny(unsafe_code)]

pub mod build;
pub mod html;
pub mod layout;
pub mod linkcheck;
pub mod markdown;
pub mod nav;
pub(crate) mod script;
pub(crate) mod search;
pub mod theme;
