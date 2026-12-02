//! `nav.toml` の読み込み・検証から HTML ページ・テーマ CSS の書き出しまでのビルドパイプライン本体。
//!
//! `main.rs`（CLI）から [`build_site`] が呼ばれる。`crate::nav`・`crate::markdown`・`crate::layout`・`crate::theme` を結線し、
//! `<root>/site/nav.toml` の読み込みから `<out>` 配下への実 HTML・CSS 書き出しまでを担う。

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::html;
use crate::layout;
use crate::linkcheck;
use crate::markdown;
use crate::nav::{self, Nav, NavError};
use crate::script;
use crate::search;

/// `nav.toml` の相対配置（`repo_root` からの相対パス）。
const NAV_TOML_RELATIVE_PATH: &str = "site/nav.toml";

/// 生成物 HTML の先頭に前置する doctype 宣言（`layout::docs_page` は `<html>` の
/// 中身のみを返すため、書き出し時にここで前置する。実装計画 §2.4 注記）。
const DOCTYPE: &str = "<!DOCTYPE html>\n";

/// `assets/site.css` の出力先（`out` からの相対パス）。
const SITE_CSS_RELATIVE_PATH: &str = "assets/site.css";

/// `page.source`（Markdown 原稿）の入力サイズ上限。[`nav::MAX_INPUT_BYTES`] と
/// 同値を採用する（DoS 抑止の読み込み前実効化。実装計画 §2.6 手順 2）。
const MAX_SOURCE_BYTES: u64 = nav::MAX_INPUT_BYTES as u64;

/// [`build_site`] の失敗理由。[`NavError`] と I/O エラーを包む型付き enum。
/// `Display` に機微情報（入力全文・絶対パス・環境変数）を載せない方針は
/// [`NavError`] 側の契約をそのまま引き継ぐ（`page.source` 等の相対パス文字列は
/// 診断に必要な最小限として含める）。
#[derive(Debug)]
pub enum BuildError {
    /// `<root>/site/nav.toml` の読み込みに失敗した（不在・権限不足等）。
    ReadNavToml(std::io::Error),
    /// [`nav::parse_nav`] / [`nav::validate_sources`] のいずれかが失敗した。
    Nav(NavError),
    /// 出力ディレクトリ（`--out`）の作成に失敗した。
    CreateOutDir(std::io::Error),
    /// `page.source` が `MAX_SOURCE_BYTES`（private 定数）を超過した（読み込み前にサイズ確認で検出）。
    SourceTooLarge(String),
    /// `page.source` の読み込みに失敗した（`validate_sources` 通過後の再読込エラー。
    /// TOCTOU・権限変更等の稀な経路）。
    ReadSource {
        source: String,
        error: std::io::Error,
    },
    /// ページ HTML の書き出し（親ディレクトリ作成含む）に失敗した。
    WritePage { path: String, error: std::io::Error },
    /// 静的アセット（`assets/site.css`・`assets/site.js`・
    /// `assets/search-index.json`）の書き出しに失敗した。`path` はどのアセット
    /// かを診断に残すため保持する（`WritePage` と同じ形で、複数アセットに使う）。
    WriteAsset { path: String, error: std::io::Error },
    /// 検索インデックス（`assets/search-index.json`）の直列化後サイズが
    /// `search::MAX_INDEX_BYTES` を超過した（fail-closed。DoS 抑止。
    /// `search.rs` モジュール doc 参照）。`search::IndexTooLarge` は
    /// `pub(crate)` のため、`pub` な本 enum のバリアントとしてそのまま
    /// 包まず、実バイト数・上限のみをコピーして持つ（private_interfaces
    /// lint 回避。`build.rs` は `docs-site` の唯一の公開ビルド API のため
    /// 内部型を漏らさない）。
    IndexTooLarge { bytes: usize, max: usize },
    /// 出力先パスが symlink 経由で `out` 配下の外を指す、または既存の symlink を上書きしようとした
    /// （TOCTOU・意図しない上書き対策）。
    UnsafeOutputPath(String),
    /// `linkcheck::check_links`（`pub(crate)` のためコードスパンで参照）がページ間リンク・`#fragment` アンカー・
    /// アセット参照の壊れを 1 件以上検出した。fail-closed 契約: このバリアントを返す時点で `out` へは
    /// 1 バイトも書き出されていない（`open_out_root_dir` より前に検証するため。`build_site` の doc 参照）。
    BrokenLinks(Vec<linkcheck::BrokenLink>),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::ReadNavToml(err) => {
                write!(f, "failed to read {NAV_TOML_RELATIVE_PATH}: {err}")
            }
            BuildError::Nav(err) => write!(f, "{err}"),
            BuildError::CreateOutDir(err) => {
                write!(f, "failed to create output directory: {err}")
            }
            BuildError::SourceTooLarge(source) => {
                write!(
                    f,
                    "page.source `{source}` exceeds the {MAX_SOURCE_BYTES} byte size limit"
                )
            }
            BuildError::ReadSource { source, error } => {
                write!(f, "failed to read page.source `{source}`: {error}")
            }
            BuildError::WritePage { path, error } => {
                write!(f, "failed to write page output `{path}`: {error}")
            }
            BuildError::WriteAsset { path, error } => {
                write!(f, "failed to write asset `{path}`: {error}")
            }
            BuildError::IndexTooLarge { bytes, max } => {
                write!(
                    f,
                    "search index ({bytes} bytes) exceeds the {max} byte size limit"
                )
            }
            BuildError::UnsafeOutputPath(path) => {
                write!(
                    f,
                    "output path `{path}` escapes the output directory or overwrites an existing symlink"
                )
            }
            BuildError::BrokenLinks(broken) => {
                writeln!(f, "linkcheck found {} broken link(s):", broken.len())?;
                for (index, link) in broken.iter().enumerate() {
                    if index > 0 {
                        writeln!(f)?;
                    }
                    write!(f, "  - {link}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for BuildError {}

impl From<NavError> for BuildError {
    fn from(err: NavError) -> Self {
        BuildError::Nav(err)
    }
}

/// [`build_site`] 成功時のレポート。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildReport {
    /// `nav.toml` 内で検証済みのページ総数（全セクション合算）。
    pub pages: usize,
    /// 出力先ディレクトリ（`--out` の値をそのまま保持する）。
    pub out_dir: PathBuf,
    /// 実際に書き出した生成物の一覧（`out_dir` からの相対パス。各ページの
    /// `index.html` + `assets/site.css`）。
    pub written: Vec<PathBuf>,
}

/// `page.path`（`/` 始まり・`/` 終わりが [`nav::parse_nav`] で保証済み）から
/// `<out>` 配下の出力ファイルパスを組み立てる。
///
/// `page.path` は常に `/` 始まりで、`Path::join` は絶対パス相当を渡すと受け側（`out`）を丸ごと破棄する
/// （`nav.rs` の `looks_like_windows_drive_path` と同種の罠）。よって結合前に先頭の `/` を取り除く。
fn page_output_path(out: &Path, page_path: &str) -> PathBuf {
    let relative = page_path.trim_start_matches('/');
    if relative.is_empty() {
        out.join("index.html")
    } else {
        out.join(relative).join("index.html")
    }
}

/// fd 相対（`openat`/`mkdirat`/`renameat`/`unlinkat`、いずれも `O_NOFOLLOW`）のファイルシステム走査。
/// `canonicalize` 後にパス文字列を再解決する経路を排除し、検証済み dirfd から名前解決をやり直さないことで、
/// 中間ディレクトリの symlink 差し替え TOCTOU を構造的に閉じる。
///
/// - `openat(dirfd, name, O_NOFOLLOW, ...)` は `name` が直下の symlink なら `ELOOP` で拒否する
///   （`fd_walk::is_symlink_rejection` が errno で判定する。`ErrorKind::FilesystemLoop` は未安定のため使えない）。
///   「symlink でないか確認 → 開く」を名前の再解決を挟まない 1 回のシステムコールにできる
/// - `renameat(dirfd, old, dirfd, new)` は同一の検証済み dirfd を使い、置換先の親を名前で再解決しない
/// - 対応 OS 以外（Windows 等）は fd 相対 API が無く検証不能のため fail-closed で拒否する
///   （CI の ubuntu-latest・開発者の Linux/macOS が前提。`.claude/rules/ci.md` 実機依存節）
///
/// 追加依存は無い: `libc`/`nix` を追加せず、`std` が既にリンクする system libc の
/// `openat`・`mkdirat`・`renameat`・`unlinkat` を直接 `extern "C"` 宣言する。
// SAFETY（モジュール全体）: `docs-site` 唯一の FFI 境界であり、`lib.rs` の `#![deny(unsafe_code)]` に対し
// ここだけ `#[allow(unsafe_code)]` する（`std` に fd 相対 API が無いため。`lib.rs` の「unsafe の使用範囲」参照）。
//
// `cfg(unix)` ではなく `cfg(any(target_os = "linux", target_os = "macos"))` に限定する理由: `ModeT`・`ELOOP`・
// `flags` が両 OS 個別の定数値をハードコードしており、FreeBSD 等では定義が無くコンパイルできない。
// それ以外の OS は下の `cfg(not(any(...)))` フォールバック（`Unsupported` エラーで fail-closed）に委ねる。
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[allow(unsafe_code)]
mod fd_walk {
    use std::ffi::{CString, OsStr};
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::raw::{c_char, c_int};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path};

    // `mkdirat` の `mode` は固定引数であり、`mode_t` の実体幅は OS ごとに
    // 異なる（Linux は `unsigned int`〈32 bit〉、macOS/Darwin は
    // `unsigned short`〈16 bit〉）ため、固定引数の呼び出し規約不一致を避ける
    // べく OS ごとに正しい幅で宣言する。本モジュールで渡す値（`0o755` 等）は
    // 16 bit に収まるため実害はない。
    //
    // 対して `open`/`openat` は POSIX 上 `mode` を**可変長引数**として取る
    // （`int open(const char *path, int oflag, ... /* mode_t mode */);`）。
    // 可変長引数は C の既定引数昇格により常に `int` 幅へ昇格されて渡される
    // （実際の `mode_t` 幅に関係なく）。Rust 側が `mode` を固定引数として
    // `mode_t`〈macOS では 16 bit〉幅で宣言すると、Apple の AArch64 ABI は
    // 固定引数をレジスタ渡し・可変長引数をスタック渡しで扱う点が標準 AAPCS64
    // と異なるため、実体は可変長引数として読み出す `openat` 側の実装と
    // 呼び出し規約が食い違い、渡した mode が破壊される（実測: Apple Silicon
    // 上で `0o644` を渡したはずが生成ファイルが `----r-----` になる実害を
    // 確認済み）。よって `openat` は Rust の可変長引数 extern 宣言
    // （`...`）で宣言し、呼び出し側は `mode` を `c_uint`〈常に int 幅〉で渡す
    // ことで C の既定引数昇格と一致させる。
    #[cfg(target_os = "linux")]
    type ModeT = u32;
    #[cfg(target_os = "macos")]
    type ModeT = u16;

    // edition 2024 は `extern "C"` ブロックに `unsafe` 修飾を要求する（宣言したシグネチャの正しさを保証しないため）。
    //
    // SAFETY: 以下は POSIX/glibc・macOS libSystem が安定 ABI として提供する
    // 標準 C 関数（`openat(2)`・`mkdirat(2)`・`renameat(2)`・`unlinkat(2)`）の宣言で、
    // `std` が既にリンクする system libc 以外に依存しない。
    // - シグネチャは POSIX 宣言と一致させる。`openat` だけ `mode` を可変長引数（`...`）とし、呼び出し側（`openat_raw`）は
    //   C の既定引数昇格と同じ `c_uint`（int 幅）で渡す。他は固定引数のみで通常の extern 宣言で ABI が一致する
    //   （取り違えると Apple AArch64 で `mode` が壊れる）
    // - `ModeT`（`mkdirat` の `mode` 型）は OS ごとの実体幅で宣言し、渡す値（`0o755`・`0o644`）はどちらにも収まる
    // - 呼び出し側（`openat_raw`・`mkdirat_if_missing`・`rename_beneath`・`remove_beneath`）は、呼び出し元が所有する
    //   有効な dirfd と、`component_cstring` で NUL 終端検証済みの単一コンポーネント（`/` を含まない）だけを渡す。
    //   宣言自体はこの契約を型で強制できないため、遵守は呼び出し側の責務（各呼び出し箇所の SAFETY 参照）
    unsafe extern "C" {
        fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn mkdirat(dirfd: c_int, pathname: *const c_char, mode: ModeT) -> c_int;
        fn renameat(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
        ) -> c_int;
        fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    }

    /// 対象 OS の `ELOOP`（symlink 解決を `O_NOFOLLOW` が拒否した際の errno）。
    /// `std::io::ErrorKind::FilesystemLoop` はこのツールチェーン（`rust-toolchain.toml`
    /// の stable）では `io_error_more`（issue #86442）が未安定のため使えず、
    /// `raw_os_error()` を直接比較する。
    #[cfg(target_os = "linux")]
    const ELOOP: i32 = 40;
    #[cfg(target_os = "macos")]
    const ELOOP: i32 = 62;

    /// `ENOTDIR`。`open_subdir`（`O_DIRECTORY | O_NOFOLLOW`）で対象が
    /// シンボリックリンクの場合、`O_DIRECTORY` は「最終コンポーネントは
    /// ディレクトリでなければならない」という制約を課すため、`O_NOFOLLOW` に
    /// よってシンボリックリンクとして解決されない実体を「ディレクトリでは
    /// ない」とみなし `ENOTDIR` を返す。これは Darwin だけでなく Linux でも同様
    /// （`build_site_rejects_output_path_escaping_via_symlinked_parent`・
    /// `read_verified_source_rejects_symlinked_intermediate_directory` が両 OS で `ENOTDIR` を観測する。
    /// `O_DIRECTORY` 併用時は `ELOOP` 一貫にならない）。
    /// Linux・Darwin ともに `ENOTDIR` の数値は `20` で一致するため単一定数で
    /// 扱う。よって全 unix プラットフォームで `ENOTDIR` も symlink 拒否として
    /// 扱う（実際に「ディレクトリを期待した位置に通常ファイルがある」設定
    /// ミスも同じ errno になり得るが、いずれの場合も fail-closed に拒否する
    /// 点は変わらないため安全側の近似として許容する）。
    const ENOTDIR_AS_SYMLINK_REJECTION: i32 = 20;

    /// `error` が「`O_NOFOLLOW` によるシンボリックリンク拒否」であるかを
    /// 判定する。呼び出し元（`build.rs` の `classify_*_io_error`・
    /// `probe_non_symlink_entry` 呼び出し側）がこれを見て `UnsafeSource`/
    /// `UnsafeOutputPath` へ詰め替える。
    pub fn is_symlink_rejection(error: &io::Error) -> bool {
        let raw = error.raw_os_error();
        raw == Some(ELOOP) || raw == Some(ENOTDIR_AS_SYMLINK_REJECTION)
    }

    #[cfg(target_os = "linux")]
    mod flags {
        use std::os::raw::c_int;
        pub const O_RDONLY: c_int = 0o0;
        pub const O_WRONLY: c_int = 0o1;
        pub const O_CREAT: c_int = 0o100;
        pub const O_EXCL: c_int = 0o200;
        pub const O_DIRECTORY: c_int = 0o200_000;
        pub const O_NOFOLLOW: c_int = 0o400_000;
        pub const O_CLOEXEC: c_int = 0o2_000_000;
        pub const O_NONBLOCK: c_int = 0o4_000;
    }

    #[cfg(target_os = "macos")]
    mod flags {
        use std::os::raw::c_int;
        pub const O_RDONLY: c_int = 0x0000;
        pub const O_WRONLY: c_int = 0x0001;
        pub const O_CREAT: c_int = 0x0200;
        pub const O_EXCL: c_int = 0x0800;
        pub const O_NOFOLLOW: c_int = 0x0100;
        pub const O_DIRECTORY: c_int = 0x10_0000;
        pub const O_CLOEXEC: c_int = 0x100_0000;
        pub const O_NONBLOCK: c_int = 0x0004;
    }

    use flags::*;

    /// コンポーネント（1 セグメント分の `OsStr`）を NUL 終端 C 文字列へ変換
    /// する。内部 NUL を含む異常な入力は `CString::new` が失敗するため
    /// fail-closed に拒否する。
    fn component_cstring(component: &OsStr) -> io::Result<CString> {
        CString::new(component.as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "path component contains an interior NUL byte",
            )
        })
    }

    /// `relative` を `Normal` コンポーネントのみからなる非空列として検証する。
    /// `ParentDir`（`..`）・`RootDir`（絶対パス）・`Prefix`（Windows ドライブ）・
    /// `CurDir`（`.`）はすべて拒否する。呼び出し元（`nav::parse_nav` の
    /// `validate_source_shape`／`validate_page_path`）側で `..`・絶対パスは既に
    /// 拒否済みだが、本ウォーク自体を自己完結した安全条件として多層防御で
    /// 再検査する。
    fn normalize_components(relative: &Path) -> io::Result<Vec<&OsStr>> {
        let mut out = Vec::new();
        for component in relative.components() {
            match component {
                Component::Normal(name) => out.push(name),
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "path contains a non-normal component (`..`, an absolute root, or `.`)",
                    ));
                }
            }
        }
        if out.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "relative path has no components",
            ));
        }
        Ok(out)
    }

    /// `openat` 1 回分の薄いラッパー。返る fd は呼び出し元が直ちに
    /// `File::from_raw_fd` で RAII 管理へ委ねる（fd リーク防止）。`mode` は
    /// 常に `c_uint`（= 昇格後の `int` 幅）で可変長引数として渡す（`openat`
    /// 宣言のドキュメント参照: 固定引数として渡すと Apple AArch64 ABI 上で
    /// 破壊される）。
    fn openat_raw(
        dirfd: c_int,
        name: &OsStr,
        extra_flags: c_int,
        mode: std::os::raw::c_uint,
    ) -> io::Result<File> {
        let cname = component_cstring(name)?;
        // SAFETY: `dirfd` は呼び出し元が所有する有効なディレクトリ fd、
        // `cname` は NUL 終端済みの単一パスコンポーネント（`/` を含まない）。
        // `mode` は C の可変長引数既定昇格と同じ `c_uint`（int 幅）で渡す。
        // FFI 境界（`.claude/rules/coding-rust.md` unsafe 方針）。返る fd の
        // 所有権は本関数が引き継ぎ、直後に `File::from_raw_fd` で RAII へ渡す。
        let fd = unsafe { openat(dirfd, cname.as_ptr(), extra_flags | O_CLOEXEC, mode) };
        if fd < 0 {
            Err(io::Error::last_os_error())
        } else {
            // SAFETY: 直前の `openat` が返した、他に所有者のいない新規 fd。
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    /// `dir` 直下の 1 コンポーネントをディレクトリとして `O_DIRECTORY |
    /// O_NOFOLLOW` で開く（symlink なら `ELOOP`、非ディレクトリなら
    /// `ENOTDIR` でカーネルが拒否する）。
    fn open_subdir(dir: &File, name: &OsStr) -> io::Result<File> {
        openat_raw(dir.as_raw_fd(), name, O_DIRECTORY | O_NOFOLLOW, 0)
    }

    /// `dir` 直下の 1 コンポーネントを `O_RDONLY | O_NOFOLLOW` で開く
    /// （symlink なら `ELOOP` で拒否）。
    fn open_leaf_readonly(dir: &File, name: &OsStr) -> io::Result<File> {
        openat_raw(dir.as_raw_fd(), name, O_RDONLY | O_NOFOLLOW, 0)
    }

    /// `dir` 直下に `name` というサブディレクトリを作る（既存なら成功扱い）。
    /// symlink への差し替えは呼び出し元が続けて行う `open_subdir` の
    /// `O_NOFOLLOW` オープンで検出する（ここでは作成のみ担う）。
    fn mkdirat_if_missing(dir: &File, name: &OsStr, mode: ModeT) -> io::Result<()> {
        let cname = component_cstring(name)?;
        // SAFETY: `dir` は呼び出し元が所有する有効なディレクトリ fd。
        let result = unsafe { mkdirat(dir.as_raw_fd(), cname.as_ptr(), mode) };
        if result == 0 {
            Ok(())
        } else {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::AlreadyExists {
                Ok(())
            } else {
                Err(error)
            }
        }
    }

    /// `base` を起点に、`relative` の各コンポーネントを 1 つずつ既存の
    /// ディレクトリとして `O_NOFOLLOW` で開き進める（作成はしない）。
    /// `page.source` の親ディレクトリ列（`nav::validate_sources` が実在済みで
    /// あることを事前検証している）を辿る用途。
    pub fn open_dir_beneath(base: &File, relative: &Path) -> io::Result<File> {
        let components = normalize_components(relative)?;
        let mut current = base.try_clone()?;
        for name in components {
            current = open_subdir(&current, name)?;
        }
        Ok(current)
    }

    /// `base` を起点に、`relative` の各コンポーネントを 1 つずつ「なければ
    /// 作成 → `O_NOFOLLOW` で開く」の順で辿り、最終ディレクトリの fd を返す。
    /// 出力先（`out` 配下）のディレクトリ列を、シンボリックリンク差し替えを
    /// 検出しながら作成する用途。
    pub fn open_or_create_dir_chain(base: &File, relative: &Path) -> io::Result<File> {
        let components = normalize_components(relative)?;
        let mut current = base.try_clone()?;
        for name in components {
            mkdirat_if_missing(&current, name, 0o755)?;
            current = open_subdir(&current, name)?;
        }
        Ok(current)
    }

    /// `dir` 直下の `name` を読み取り専用で開く（symlink なら `ELOOP`）。
    /// `page.source` の最終コンポーネント（ファイル本体）の読み込み用。
    pub fn open_file_beneath(dir: &File, name: &OsStr) -> io::Result<File> {
        open_leaf_readonly(dir, name)
    }

    /// `dir` 直下に `name` を新規作成する（`O_CREAT | O_EXCL | O_NOFOLLOW`）。
    /// 既存エントリ（通常ファイル・symlink 問わず）があれば `EEXIST` で失敗する
    /// （一時ファイル名の衝突検出・symlink 追従防止の両方を兼ねる）。
    pub fn create_new_file_beneath(dir: &File, name: &OsStr, mode: u32) -> io::Result<File> {
        openat_raw(
            dir.as_raw_fd(),
            name,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
            mode,
        )
    }

    /// `dir` 直下に既存の `name` があるかを `O_NOFOLLOW` で確認する。
    /// - `Ok(true)`: 既存の非 symlink エントリ（通常ファイル等）
    /// - `Ok(false)`: 存在しない
    /// - `Err` かつ `kind() == FilesystemLoop`: 既存の symlink（呼び出し元が
    ///   `UnsafeOutputPath` へ詰め替える）
    ///
    /// **`O_NONBLOCK` を併用する**（`open_leaf_readonly` を使い回さない理由）: `out` 配下は再ビルドで使い回されるため、
    /// 既存生成物の名前が FIFO に差し替えられている可能性がある。`O_NONBLOCK` なしの `open(O_RDONLY)` は FIFO で
    /// 書き込み側が現れるまで無期限にブロックしうるため、存在確認だけのこの用途では付けて即時に復帰させる。
    /// 読み取り専用オープンなので通常ファイル・ディレクトリへの挙動には影響しない。
    pub fn probe_non_symlink_entry(dir: &File, name: &OsStr) -> io::Result<bool> {
        match openat_raw(dir.as_raw_fd(), name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK, 0) {
            Ok(_file) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// `dir` 直下の `name` をベストエフォートで削除する（一時ファイルの
    /// 書き込み・rename 失敗時の後始末専用。失敗しても呼び出し元へは伝播しない
    /// 前提で使う）。
    pub fn remove_beneath(dir: &File, name: &OsStr) -> io::Result<()> {
        let cname = component_cstring(name)?;
        // SAFETY: `dir` は呼び出し元が所有する有効なディレクトリ fd。
        let result = unsafe { unlinkat(dir.as_raw_fd(), cname.as_ptr(), 0) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// 同一の検証済み `dir`（dirfd）内で `old_name` → `new_name` へ不可分に rename する。
    /// 親ディレクトリを名前で再解決しないため、検証後に親が差し替えられても影響を受けない。
    pub fn rename_beneath(dir: &File, old_name: &OsStr, new_name: &OsStr) -> io::Result<()> {
        let old_c = component_cstring(old_name)?;
        let new_c = component_cstring(new_name)?;
        let dirfd = dir.as_raw_fd();
        // SAFETY: `dir` は検証済みディレクトリの fd。old/new とも `/` を
        // 含まない単一コンポーネント名の NUL 終端 C 文字列。
        let result = unsafe { renameat(dirfd, old_c.as_ptr(), dirfd, new_c.as_ptr()) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

/// Linux・macOS 以外（他 unix 系・Windows 等）は `openat` 相当の fd 相対 API が無いか、
/// `ModeT`/`ELOOP`/フラグ定数が未定義で上の `fd_walk` を使えない。検証不能なプラットフォームでは許可せず
/// fail-closed に拒否する（`docs-site` は CI・開発者ローカルとも Linux/macOS が前提。`.claude/rules/ci.md` 実機依存節）。
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod fd_walk {
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io;
    use std::path::Path;

    fn unsupported() -> io::Error {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "fd-relative symlink-safe filesystem access is not implemented on this platform",
        )
    }

    pub fn open_dir_beneath(_base: &File, _relative: &Path) -> io::Result<File> {
        Err(unsupported())
    }
    pub fn open_or_create_dir_chain(_base: &File, _relative: &Path) -> io::Result<File> {
        Err(unsupported())
    }
    pub fn open_file_beneath(_dir: &File, _name: &OsStr) -> io::Result<File> {
        Err(unsupported())
    }
    pub fn create_new_file_beneath(_dir: &File, _name: &OsStr, _mode: u32) -> io::Result<File> {
        Err(unsupported())
    }
    pub fn probe_non_symlink_entry(_dir: &File, _name: &OsStr) -> io::Result<bool> {
        Err(unsupported())
    }
    pub fn rename_beneath(_dir: &File, _old_name: &OsStr, _new_name: &OsStr) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn remove_beneath(_dir: &File, _name: &OsStr) -> io::Result<()> {
        Err(unsupported())
    }
    pub fn is_symlink_rejection(_error: &io::Error) -> bool {
        false
    }
}

/// [`read_verified_source`] の I/O エラーを、fd ウォークが検出したシンボリック
/// リンク差し替え（[`fd_walk::is_symlink_rejection`]）とそれ以外に振り分ける。
fn classify_source_io_error(source: &str, error: std::io::Error) -> BuildError {
    if fd_walk::is_symlink_rejection(&error) {
        BuildError::Nav(NavError::UnsafeSource(source.to_string()))
    } else {
        BuildError::ReadSource {
            source: source.to_string(),
            error,
        }
    }
}

/// `page.source` を `repo_root_dir`（`repo_root` を検証済みで開いた fd）配下から fd 相対（[`fd_walk`]）で辿って読み込む。
/// 単一の `File` ハンドルからサイズ確認・内容読み込みの両方を行う。
///
/// [`nav::validate_sources`] は早期にわかりやすいエラーを返すための一括事前検証で、読み込み直前にも
/// [`fd_walk::open_dir_beneath`] / [`fd_walk::open_file_beneath`] で `repo_root_dir` 起点の fd 相対アクセスへ収斂させる。
/// パス文字列の再検証では、検証と `File::open` の間に中間ディレクトリが symlink へ差し替えられる race を検知できない。
/// fd ウォークは検証済み dirfd からしか名前解決しないため、この race が構造的に起きない。
///
/// 残る対策（[`fd_walk`] のドキュメント参照）:
/// - 各コンポーネントの `openat(..., O_NOFOLLOW)` がシンボリックリンクを
///   `ELOOP`（`ErrorKind::FilesystemLoop`）で拒否する
/// - `metadata().len()` でのサイズ確認後、同じハンドルから `Read::take` で
///   `MAX_SOURCE_BYTES + 1` バイトに上限した bounded read を行い、確認後の
///   追記による上限迂回を防ぐ
fn read_verified_source(repo_root_dir: &fs::File, source: &str) -> Result<String, BuildError> {
    let relative = Path::new(source);
    let (parent, file_name) = match (relative.parent(), relative.file_name()) {
        (Some(parent), Some(file_name)) => (parent, file_name),
        _ => return Err(BuildError::Nav(NavError::UnsafeSource(source.to_string()))),
    };

    let parent_dir = if parent.as_os_str().is_empty() {
        repo_root_dir
            .try_clone()
            .map_err(|error| classify_source_io_error(source, error))?
    } else {
        fd_walk::open_dir_beneath(repo_root_dir, parent)
            .map_err(|error| classify_source_io_error(source, error))?
    };

    let file = fd_walk::open_file_beneath(&parent_dir, file_name)
        .map_err(|error| classify_source_io_error(source, error))?;

    let size = file
        .metadata()
        .map_err(|error| BuildError::ReadSource {
            source: source.to_string(),
            error,
        })?
        .len();
    if size > MAX_SOURCE_BYTES {
        return Err(BuildError::SourceTooLarge(source.to_string()));
    }

    // bounded read: 確認済みサイズを超えてハンドルから読み進めないよう、同一
    // ハンドルからの読み取りそのものに上限 `MAX_SOURCE_BYTES + 1` を課す
    // （fstat 後の追記で無制限読み込みが上限を迂回する経路を塞ぐ）。
    let mut contents = String::new();
    file.take(MAX_SOURCE_BYTES + 1)
        .read_to_string(&mut contents)
        .map_err(|error| BuildError::ReadSource {
            source: source.to_string(),
            error,
        })?;
    if contents.len() as u64 > MAX_SOURCE_BYTES {
        return Err(BuildError::SourceTooLarge(source.to_string()));
    }
    Ok(contents)
}

/// [`fd_walk::open_or_create_dir_chain`] / [`fd_walk::open_dir_beneath`] の
/// I/O エラーを、fd ウォークが検出したシンボリックリンク差し替え
/// （[`fd_walk::is_symlink_rejection`]）とそれ以外に振り分ける。
fn classify_output_dir_io_error(path_display: &str, error: std::io::Error) -> BuildError {
    if fd_walk::is_symlink_rejection(&error) {
        BuildError::UnsafeOutputPath(path_display.to_string())
    } else {
        BuildError::WritePage {
            path: path_display.to_string(),
            error,
        }
    }
}

/// `out_root_dir`（`out` を検証済みで開いた fd）配下の `relative_path`（`out` からの相対パス）へ、
/// 親ディレクトリを [`fd_walk::open_or_create_dir_chain`] で作成しつつ辿り、一時ファイル＋`renameat` の atomic replace で書き出す。
///
/// `fs::create_dir_all` の一括呼び出し＋事後 `canonicalize` では不十分: 中間コンポーネントが `out` 外を指す symlink だと、
/// 検証前にリンク先へディレクトリが作られ、検証と `open`/`rename` の間の差し替え race も検知できない。
/// [`fd_walk`] は検証済み dirfd からしか名前解決しないため、この race が起きない。
///
/// - 一時ファイル名は `.{ファイル名}.tmp-{pid}-{カウンタ}-{nanos}`。`AlreadyExists` は限られた回数だけ retry し、超えれば fail-closed でエラーにする
/// - 一時ファイルは [`fd_walk::create_new_file_beneath`]（`O_CREAT | O_EXCL | O_NOFOLLOW`）で作る。先に symlink 等があれば `EEXIST` で失敗し追従しない
/// - `sync_all` 後に [`fd_walk::rename_beneath`]（同一 dirfd 内の `renameat`）で置換する。親を名前で再解決しないので検証後の差し替えの影響を受けない
/// - 置換先が symlink かを [`fd_walk::probe_non_symlink_entry`] で事前確認し、symlink なら `UnsafeOutputPath` で拒否する（既存の通常ファイルは置換してよい）
/// - 書き込み・`rename` が失敗したら一時ファイルをベストエフォートで削除し、エラーはそのまま返す
fn write_file_creating_parent(
    out: &Path,
    out_root_dir: &fs::File,
    relative_path: &Path,
    contents: &str,
) -> Result<(), BuildError> {
    let path_display = out.join(relative_path).display().to_string();

    let parent_relative = relative_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let dir = match parent_relative {
        Some(parent) => fd_walk::open_or_create_dir_chain(out_root_dir, parent)
            .map_err(|error| classify_output_dir_io_error(&path_display, error))?,
        None => out_root_dir
            .try_clone()
            .map_err(|error| classify_output_dir_io_error(&path_display, error))?,
    };

    let file_name = relative_path
        .file_name()
        .ok_or_else(|| BuildError::UnsafeOutputPath(path_display.clone()))?;

    match fd_walk::probe_non_symlink_entry(&dir, file_name) {
        Ok(_existing_or_missing) => {}
        Err(error) if fd_walk::is_symlink_rejection(&error) => {
            return Err(BuildError::UnsafeOutputPath(path_display));
        }
        Err(error) => {
            return Err(BuildError::WritePage {
                path: path_display,
                error,
            });
        }
    }

    let file_name_lossy = file_name.to_string_lossy().into_owned();
    static TMP_NAME_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    const MAX_TMP_NAME_ATTEMPTS: u32 = 8;

    let mut attempt = 0u32;
    let (tmp_name, mut tmp_file) = loop {
        let counter = TMP_NAME_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let tmp_name = format!(
            ".{file_name_lossy}.tmp-{}-{counter}-{nanos}",
            std::process::id()
        );
        match fd_walk::create_new_file_beneath(&dir, std::ffi::OsStr::new(&tmp_name), 0o644) {
            Ok(file) => break (tmp_name, file),
            Err(error)
                if error.kind() == std::io::ErrorKind::AlreadyExists
                    && attempt < MAX_TMP_NAME_ATTEMPTS =>
            {
                attempt += 1;
            }
            Err(error) => {
                return Err(BuildError::WritePage {
                    path: path_display,
                    error,
                });
            }
        }
    };

    let write_result = std::io::Write::write_all(&mut tmp_file, contents.as_bytes())
        .and_then(|()| tmp_file.sync_all());
    drop(tmp_file);
    if let Err(error) = write_result {
        let _ = fd_walk::remove_beneath(&dir, std::ffi::OsStr::new(&tmp_name));
        return Err(BuildError::WritePage {
            path: path_display,
            error,
        });
    }

    if let Err(error) = fd_walk::rename_beneath(&dir, std::ffi::OsStr::new(&tmp_name), file_name) {
        let _ = fd_walk::remove_beneath(&dir, std::ffi::OsStr::new(&tmp_name));
        return Err(BuildError::WritePage {
            path: path_display,
            error,
        });
    }

    Ok(())
}

/// `out` をレキシカルに「起点（絶対パスならファイルシステムルート `/`、
/// 相対パスならカレントディレクトリ、または cwd から `..` を遡った祖先）」と
/// 「起点から見た正規化済み相対パス（`Normal` コンポーネントのみ）」へ分解する。
///
/// `..`/`.` はここで**文字列操作のみ**で解決する（実ファイルシステムへ
/// 問い合わせない。symlink の解釈を一切伴わないため、この分解自体が
/// シンボリックリンク差し替えの標的にならない）。相対パス先頭の `..` は
/// ローカルに握り潰さず（`Normal` コンポーネントが 1 つも積まれていない
/// 状態でのポップは弱化ではなく「まだ cwd より上」を意味するため）、
/// 起点側（`base`）に `..` を積み増して cwd からの相対的な祖先を指す。
/// 絶対パスの `..`（filesystem root を超える分）は実際の `/` の挙動と同じく
/// 単純に無視する（root で clamp）。
///
/// 戻り値の `relative` が `None` の場合、`out` は起点そのもの（`--out .`・
/// `--out ..`・`--out /` 等）を指す。これらは「攻撃者が任意の名前へ
/// 差し替え可能な独立したディレクトリエントリ」を経由しないため
/// [`open_out_root_dir`] 側で symlink 検査対象外として扱う。
fn lexically_split_root(path: &Path) -> (PathBuf, Option<PathBuf>) {
    use std::path::Component;

    let is_absolute = path.is_absolute();
    let mut leading_parent_dirs: usize = 0;
    let mut stack: Vec<&std::ffi::OsStr> = Vec::new();

    for component in path.components() {
        match component {
            Component::Normal(name) => stack.push(name),
            Component::ParentDir => {
                if stack.pop().is_none() && !is_absolute {
                    // cwd（または既に積んだ `..`）より上へ遡る。絶対パス
                    // では filesystem root で clamp される実際の挙動と
                    // 同じく無視する。
                    leading_parent_dirs += 1;
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }

    let mut base = if is_absolute {
        PathBuf::from("/")
    } else {
        PathBuf::from(".")
    };
    for _ in 0..leading_parent_dirs {
        base.push("..");
    }

    if stack.is_empty() {
        (base, None)
    } else {
        let mut relative = PathBuf::new();
        for name in stack {
            relative.push(name);
        }
        (base, Some(relative))
    }
}

/// `out`（`--out` の値そのもの）を安全に作成・オープンする。
///
/// [`lexically_split_root`] で `out` を「起点（ルート `/` または cwd 由来）」と「起点から見た正規化済み相対パス」に分け、
/// **起点より下の全コンポーネント**（`out` の親ディレクトリ列を含む）を [`fd_walk::open_or_create_dir_chain`]
/// （`mkdirat` + `O_DIRECTORY | O_NOFOLLOW`）で単一の検証済み fd から fd 相対に辿る。
/// パス文字列を再解決する `fs::create_dir_all`/`fs::File::open` だと、親の既存 symlink を信頼済み起点にしたり、
/// 作成と open の間の差し替え TOCTOU で `out` ツリー外へ書けてしまう。
/// 途中のコンポーネントが symlink、または作成直後に差し替えられても `ELOOP`/`ENOTDIR` で拒否し
/// [`BuildError::UnsafeOutputPath`] に詰め替える。
///
/// 制約: 起点より下の正当な中間 symlink（例: macOS の `/tmp` → `/private/tmp`）も拒否する
/// （`--out /tmp/...` は `UnsafeOutputPath`。symlink を含まない実パスを指定する）。
/// `--out` はビルド実行者が完全に制御するため、`out` 外への書き込みを閉じることを優先する。
fn open_out_root_dir(out: &Path) -> Result<fs::File, BuildError> {
    let (base, relative) = lexically_split_root(out);
    let base_dir = fs::File::open(&base).map_err(BuildError::CreateOutDir)?;
    match relative {
        Some(relative) => {
            fd_walk::open_or_create_dir_chain(&base_dir, &relative).map_err(|error| {
                if fd_walk::is_symlink_rejection(&error) {
                    BuildError::UnsafeOutputPath(out.display().to_string())
                } else {
                    BuildError::CreateOutDir(error)
                }
            })
        }
        None => Ok(base_dir),
    }
}

/// `<root>/site/nav.toml` を読み込み・パース・検証し、各ページを Markdown→HTML
/// 変換したうえで `out` 配下へ実ファイルとして書き出すビルドパイプライン。
///
/// 手順:
/// 1. `<root>/site/nav.toml` を読む。[`nav::MAX_INPUT_BYTES`] 超過は読み込み前にサイズで拒否する（DoS 抑止）
/// 2. [`nav::parse_nav`] でスキーマ検証 → [`nav::validate_sources`] で `page.source` の実ファイル存在検証
/// 3. 各 `page.source` を（読み込み前サイズ検査つきで）読み、`markdown::markdown_to_nodes` → `layout::docs_page` →
///    `html::render` で HTML 文字列へ変換する。**全ページの変換をメモリ上で終えてから**書き出しを開始する（部分生成物を減らす）
/// 4. `linkcheck::check_links`（`pub(crate)` のためコードスパンで参照）で全ページのリンク・アンカー・アセット参照を突合する。
///    壊れたリンクが 1 件でもあれば `out` を作らず [`BuildError::BrokenLinks`] で早期 return する（fail-closed）
/// 5. `out` を作成し、各ページを `<out>{page.path}index.html`、テーマ CSS を `<out>/assets/site.css` へ書き出す
/// 6. 書き出し件数を含む [`BuildReport`] を返す
///
/// # Errors
///
/// `nav.toml` の読み込み失敗・スキーマ／source 検証失敗・`page.source` の
/// サイズ超過／読み込み失敗・リンク切れ検出・出力ディレクトリ作成失敗・
/// 書き出し失敗のいずれかで [`BuildError`] を返す。
pub fn build_site(root: &Path, out: &Path) -> Result<BuildReport, BuildError> {
    let nav_toml_path = root.join(NAV_TOML_RELATIVE_PATH);

    // DoS 抑止（`nav::MAX_INPUT_BYTES`）のため、全体を読み切る前にサイズを確認する。`parse_nav` 内の
    // `input.len()` 検査は読み込み後の検査で、`parse_nav` 単体テストを FS 非依存に保つため独立に維持する。
    // `fs::metadata(path)` と `fs::read_to_string(path)` を別々に開くとパス差し替え・確認後の増加という TOCTOU が残るため、
    // 単一の `File` ハンドルで `metadata()`（早期棄却）→ `Read::take` による `MAX_INPUT_BYTES + 1` 上限の bounded read を行う。
    let nav_toml_file = fs::File::open(&nav_toml_path).map_err(BuildError::ReadNavToml)?;
    let metadata = nav_toml_file.metadata().map_err(BuildError::ReadNavToml)?;
    if metadata.len() > nav::MAX_INPUT_BYTES as u64 {
        return Err(BuildError::Nav(NavError::TooLarge));
    }
    let mut input = String::new();
    nav_toml_file
        .take(nav::MAX_INPUT_BYTES as u64 + 1)
        .read_to_string(&mut input)
        .map_err(BuildError::ReadNavToml)?;
    if input.len() as u64 > nav::MAX_INPUT_BYTES as u64 {
        return Err(BuildError::Nav(NavError::TooLarge));
    }

    let parsed: Nav = nav::parse_nav(&input)?;
    nav::validate_sources(&parsed, root)?;

    // 手順 3 の読み込み直前の再検証（TOCTOU 対策。[`fd_walk`]・
    // [`read_verified_source`] のモジュールコメント参照）に使う `root` の
    // dirfd。以降の全ページ読み込みをこの単一の検証済み fd から fd 相対で
    // 辿るため、`validate_sources` 通過後に `root` 自体が別の実体へ差し替え
    // られない限り（`root` は呼び出し元が制御する起点であり、その先の途中
    // ディレクトリの差し替えのみを本ウォークで防ぐ）安全である。
    let root_dir = fs::File::open(root)
        .map_err(|_| BuildError::Nav(NavError::MissingSource(root.display().to_string())))?;

    // 手順 3: 全ページを先にメモリ上でレンダリングし切ってから書き出す。
    // `relative_out_path` は `out` からの相対パス（`page_output_path` に空の
    // ベースを渡して算出する）。書き出しは fd 相対（[`write_file_creating_parent`]）
    // で行うため絶対パスは不要で、`out` は表示用にのみ渡す。
    //
    // 検索索引エントリ（`search_pages`）は `markdown::markdown_to_nodes` の
    // 戻り値（`body`。レンダリング済み HTML ではなく `html::Node` 木）から
    // `layout::docs_page` へ渡す前に抽出する（イシュー #871。`search.rs`
    // モジュール doc 参照）。`href` は `layout::asset_href` 経由で
    // `base_path` を反映済みにし、ヘッダの nav・asset リンクと同じ扱いに
    // 揃える。
    let mut rendered_pages: Vec<(PathBuf, String)> = Vec::new();
    let mut search_pages: Vec<search::SearchPage> = Vec::new();
    // linkcheck（イシュー #872）が突合する最終形ページ木の列（`page.path` と
    // `layout::docs_page` の戻り値）。`html::render` は `&Node` を取るため
    // 文字列化後も `page_node` を捨てずに保持できる。
    let mut page_docs: Vec<(String, html::Node)> = Vec::new();
    for section in &parsed.sections {
        for page in &section.pages {
            let markdown_input = read_verified_source(&root_dir, &page.source)?;

            let body = markdown::markdown_to_nodes(&markdown_input);
            let text = search::truncate_at_char_boundary(
                &search::extract_plain_text(&body),
                search::MAX_PAGE_TEXT_BYTES,
            )
            .to_string();
            search_pages.push(search::SearchPage {
                href: layout::asset_href(&parsed.site.base_path, &page.path),
                title: page.title.clone(),
                text,
            });

            let page_node = layout::docs_page(&parsed, &page.title, &page.path, body);
            let html_out = format!("{DOCTYPE}{}", html::render(&page_node));

            let relative_out_path = page_output_path(Path::new(""), &page.path);
            rendered_pages.push((relative_out_path, html_out));
            page_docs.push((page.path.clone(), page_node));
        }
    }

    // linkcheck（イシュー #872）: `out` への書き出し開始（`open_out_root_dir`
    // 呼び出し）より前に、全ページの最終形 Node からページ間リンク・
    // `#fragment` アンカー・アセット参照の実在を突合する。壊れたリンクが
    // 1 件でもあれば `out` へ 1 バイトも書き出さず（ディレクトリの作成すら
    // 行わず）fail-closed に拒否する。既知ターゲット表のアセット 3 種は
    // `write_asset` が実際に書き出す相対パス（`SITE_CSS_RELATIVE_PATH`・
    // `script::SCRIPT_REL_PATH`・`search::INDEX_REL_PATH`）と揃える
    // （`linkcheck.rs` モジュール doc「検証対象・分類」参照）。
    let asset_hrefs = vec![
        layout::asset_href(&parsed.site.base_path, SITE_CSS_RELATIVE_PATH),
        layout::asset_href(&parsed.site.base_path, script::SCRIPT_REL_PATH),
        layout::asset_href(&parsed.site.base_path, search::INDEX_REL_PATH),
    ];
    let broken_links = linkcheck::check_links(&page_docs, &parsed.site.base_path, &asset_hrefs);
    if !broken_links.is_empty() {
        return Err(BuildError::BrokenLinks(broken_links));
    }

    // 検索索引の直列化・サイズ検証は書き出し開始前に行う（`out` へ 1 バイトも
    // 書く前に fail-closed で拒否する。既存の「全ページをメモリ上で変換し
    // 切ってから書き出す」安全側の順序を踏襲する）。
    let search_index = search::SearchIndex {
        base_path: parsed.site.base_path.clone(),
        pages: search_pages,
    };
    let search_index_json = search::serialize_index(&search_index);
    search::validate_index_size(&search_index_json, search::MAX_INDEX_BYTES).map_err(|err| {
        BuildError::IndexTooLarge {
            bytes: err.bytes,
            max: err.max,
        }
    })?;

    // 手順 4: 出力ディレクトリ作成 → ページ書き出し → テーマ CSS・JS・検索索引
    // 書き出し。`out` ルート自体の symlink 検査は [`open_out_root_dir`] が
    // 担う。
    let out_root_dir = open_out_root_dir(out)?;

    let mut written = Vec::with_capacity(
        rendered_pages.len() + 3, /* site.css・site.js・search-index.json */
    );
    for (relative_out_path, html_out) in &rendered_pages {
        write_file_creating_parent(out, &out_root_dir, relative_out_path, html_out)?;
        written.push(relative_out_path.clone());
    }

    // ページ書き出しと同じヘルパー（`write_file_creating_parent`）を静的アセット 3 種（CSS・JS・検索索引）にも使うため、
    // このクロージャで `WritePage` を `WriteAsset` へ詰め替える（詰め替えないとアセット I/O 失敗がページ書き込みエラーとして誤報告される）。
    fn write_asset(
        out: &Path,
        out_root_dir: &fs::File,
        relative_path: &Path,
        contents: &str,
    ) -> Result<(), BuildError> {
        write_file_creating_parent(out, out_root_dir, relative_path, contents).map_err(|error| {
            match error {
                BuildError::WritePage { path, error } => BuildError::WriteAsset { path, error },
                other => other,
            }
        })
    }

    let css_path = PathBuf::from(SITE_CSS_RELATIVE_PATH);
    write_asset(out, &out_root_dir, &css_path, crate::theme::SITE_CSS)?;
    written.push(css_path);

    let script_path = PathBuf::from(script::SCRIPT_REL_PATH);
    write_asset(out, &out_root_dir, &script_path, script::SITE_JS)?;
    written.push(script_path);

    let index_path = PathBuf::from(search::INDEX_REL_PATH);
    write_asset(out, &out_root_dir, &index_path, &search_index_json)?;
    written.push(index_path);

    let pages = parsed.sections.iter().map(|s| s.pages.len()).sum();
    Ok(BuildReport {
        pages,
        out_dir: out.to_path_buf(),
        written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// テスト専用の一時ディレクトリ。`Drop` でベストエフォート削除する。
    /// 外部クレート（`tempfile` 等）を追加せず std のみで実装する
    /// （REQ-1 v2: 外部依存ゼロを維持する）。名前は pid・ナノ秒・プロセス内
    /// カウンタ・タグで一意化し、`create_dir` で排他作成する（`AlreadyExists`
    /// のときだけ有限回再試行。作成前の削除はしない。イシュー #2386・親 #2363）。
    /// `Drop` が消すのは自分が作成したパスだけ。
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            // `std::env::temp_dir()` は macOS では `/var/folders/...`
            // （`/var` 自体が `/private/var` への symlink）を返す。
            // `open_out_root_dir` は `out` 配下の**全コンポーネント**を
            // fd 相対 `O_NOFOLLOW` で辿り、経路上のどの symlink も
            // fail-closed に拒否する（本ファイル冒頭の `open_out_root_dir`
            // ドキュメントコメント参照）ため、symlink を
            // 含む一時ディレクトリパスをそのまま `out` に渡すとテストが
            // 偽陽性で失敗する。実在する `temp_dir()` を**作成前に**
            // `canonicalize` し、その直下へ排他作成する（作成したパスと保持する
            // パスが一致し、`Drop` の削除対象がずれない。テストフィクスチャ
            // 自身の正規化であり、本番の symlink 拒否ロジックを弱めない）。
            let base = fs::canonicalize(std::env::temp_dir())
                .expect("canonicalize temp dir for build.rs test");
            let pid = std::process::id();
            for _ in 0..64u32 {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path = base.join(format!(
                    "rust-ai-library-docs-site-build-test-{tag}-{pid}-{nanos}-{seq}"
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create temp dir {}: {e}", path.display()),
                }
            }
            panic!("failed to create a unique temp dir within 64 attempts");
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// [`lexically_split_root`] 単体テスト: 絶対パス・相対パス・`..`/`.`
    /// 混在の各ケースで、実ファイルシステムへ問い合わせずに正しく
    /// 「起点」「起点から見た正規化済み相対パス」へ分解できることを確認する。
    #[test]
    fn lexically_split_root_handles_absolute_relative_and_parent_dir_components() {
        assert_eq!(
            lexically_split_root(Path::new("/a/b/c")),
            (PathBuf::from("/"), Some(PathBuf::from("a/b/c")))
        );
        assert_eq!(
            lexically_split_root(Path::new("a/b/c")),
            (PathBuf::from("."), Some(PathBuf::from("a/b/c")))
        );
        assert_eq!(
            lexically_split_root(Path::new("./a/./b")),
            (PathBuf::from("."), Some(PathBuf::from("a/b")))
        );
        // `..` は 1 つ前の `Normal` コンポーネントを打ち消す（レキシカル正規化）。
        assert_eq!(
            lexically_split_root(Path::new("a/../b")),
            (PathBuf::from("."), Some(PathBuf::from("b")))
        );
        // 相対パス先頭の `..`（積める `Normal` が無い）は握り潰さず起点側へ
        // 積み増す。
        assert_eq!(
            lexically_split_root(Path::new("../out")),
            (PathBuf::from("./.."), Some(PathBuf::from("out")))
        );
        assert_eq!(
            lexically_split_root(Path::new("../../out")),
            (PathBuf::from("./../.."), Some(PathBuf::from("out")))
        );
        // 絶対パスの `..`（filesystem root を超える分）は root で clamp。
        assert_eq!(
            lexically_split_root(Path::new("/../out")),
            (PathBuf::from("/"), Some(PathBuf::from("out")))
        );
        // 起点そのものを指す経路（相対パスに `Normal` コンポーネントが 1 つも
        // 残らない）は `relative` が `None`。
        assert_eq!(
            lexically_split_root(Path::new(".")),
            (PathBuf::from("."), None)
        );
        assert_eq!(
            lexically_split_root(Path::new("/")),
            (PathBuf::from("/"), None)
        );
        assert_eq!(
            lexically_split_root(Path::new("..")),
            (PathBuf::from("./.."), None)
        );
    }

    /// `read_verified_source` 自体が、読み込み直前の再検証で `repo_root` 外への symlink 脱出を拒否することを確認する。
    /// `build_site` 経由では [`nav::validate_sources`] が先に同じ脱出を検出し再検証ロジックへ到達しないため、
    /// 直接呼び出して確認する（unix 限定）。
    #[cfg(unix)]
    #[test]
    fn read_verified_source_rejects_symlink_escaping_repo_root() {
        let root = TempDir::new("read-verified-escape-root");
        let outside = TempDir::new("read-verified-escape-outside");
        let secret = outside.0.join("secret.md");
        fs::write(&secret, b"outside repo_root").expect("write fixture outside repo_root");
        std::os::unix::fs::symlink(&secret, root.0.join("linked.md"))
            .expect("create symlink escaping repo_root for test fixture");

        let root_dir = fs::File::open(&root.0).expect("open repo_root as dirfd");
        match read_verified_source(&root_dir, "linked.md") {
            Err(BuildError::Nav(NavError::UnsafeSource(source))) => {
                assert_eq!(source, "linked.md");
            }
            other => panic!("expected UnsafeSource for symlink escape, got {other:?}"),
        }
    }

    /// `page.source` の**中間ディレクトリ**（`repo_root` 直下ではなく内側）が symlink で `repo_root` の外を指す場合に
    /// `read_verified_source` が拒否することを確認する。パス文字列ベースの `canonicalize` 検証は
    /// symlink を解決してしまい、`repo_root` 内側の別ディレクトリへの中間 symlink のようなケースを拒否できない。
    #[cfg(unix)]
    #[test]
    fn read_verified_source_rejects_symlinked_intermediate_directory() {
        let root = TempDir::new("read-verified-intermediate-root");
        let real_dir = root.0.join("real");
        fs::create_dir_all(&real_dir).expect("create real intermediate directory");
        fs::write(real_dir.join("doc.md"), b"# Real").expect("write fixture under real dir");
        // `linked` は `repo_root` 内側の別ディレクトリ（`real`）を指す中間
        // シンボリックリンク。`linked/doc.md` という `page.source` はこの
        // シンボリックリンクを経由する。
        std::os::unix::fs::symlink(&real_dir, root.0.join("linked"))
            .expect("create symlinked intermediate directory");

        let root_dir = fs::File::open(&root.0).expect("open repo_root as dirfd");
        match read_verified_source(&root_dir, "linked/doc.md") {
            Err(BuildError::Nav(NavError::UnsafeSource(source))) => {
                assert_eq!(source, "linked/doc.md");
            }
            other => {
                panic!("expected UnsafeSource for symlinked intermediate directory, got {other:?}")
            }
        }
    }

    #[test]
    fn build_site_succeeds_for_valid_fixture_root() {
        let root = TempDir::new("build-valid");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        let out = TempDir::new("build-valid-out");
        let report = build_site(&root.0, &out.0).expect("build should succeed");
        assert_eq!(report.pages, 1);
        assert!(out.0.is_dir());
        assert!(out.0.join("intro/index.html").is_file());
        assert!(out.0.join("assets/site.css").is_file());
        assert!(out.0.join("assets/site.js").is_file());
        assert!(out.0.join("assets/search-index.json").is_file());
        let html = fs::read_to_string(out.0.join("intro/index.html")).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>\n"));
        assert!(html.contains("<h1>Intro</h1>"));
        assert!(html.contains("assets/site.css"));
    }

    /// イシュー #872 受け入れ基準: リンク切れ（実在しないページへのルート
    /// 相対リンク）を含む原稿では `build_site` が [`BuildError::BrokenLinks`]
    /// を返し、`out` ディレクトリを一切作成しない（`open_out_root_dir` 呼び
    /// 出しより前に linkcheck が早期 return するため。fail-closed 契約の
    /// 中核。`linkcheck.rs`・`build_site` ドキュメンテーションコメント参照）。
    #[test]
    fn build_site_rejects_broken_links_without_creating_out_directory() {
        let root = TempDir::new("build-broken-links-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(
            root.0.join("site/intro.md"),
            b"# Intro\n\n[missing](/does-not-exist/)\n",
        )
        .unwrap();

        // `out` 自体は事前作成せず（`TempDir::new` は即座にディレクトリを
        // 作ってしまうため、既存の親ディレクトリ配下に未作成のサブパスとして
        // 払い出す）、linkcheck 失敗時に本当に「ディレクトリの作成すら
        // 行わない」ことを検証できるようにする。
        let out_parent = TempDir::new("build-broken-links-out-parent");
        let out = out_parent.0.join("dist");

        match build_site(&root.0, &out) {
            Err(BuildError::BrokenLinks(broken)) => {
                assert_eq!(broken.len(), 1);
                assert!(broken[0].href.contains("does-not-exist"));
            }
            other => panic!("expected BrokenLinks error, got {other:?}"),
        }
        assert!(
            !out.exists(),
            "out directory must not be created when linkcheck fails"
        );
    }

    /// イシュー #872 回帰テスト: `nav::Section::index_path` はフォーマットの
    /// みを検証し、そのパスが実際にどこかの `page.path` と一致するかは検証
    /// しない（`nav.rs` の `index_path` ドキュメンテーションコメントが
    /// 「ページ実在との突合は #872 linkcheck の責務」と明記している）。
    /// `layout::header` はヘッダのセクションメニューへ `index_path` を
    /// そのまま `<a href>` として埋め込むため、実在しない `index_path` は
    /// 生成 HTML 全ページに壊れたリンクとして現れる。linkcheck がこの経路を
    /// 実際に検出することを確認する（`linkcheck.rs` モジュール doc の
    /// 主張の regression lock）。
    #[test]
    fn build_site_rejects_broken_index_path_that_matches_no_declared_page() {
        let root = TempDir::new("build-broken-index-path-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"
index_path = "/nope/"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        let out = TempDir::new("build-broken-index-path-out");
        match build_site(&root.0, &out.0) {
            Err(BuildError::BrokenLinks(broken)) => {
                assert!(
                    broken.iter().any(|link| link.href == "/nope/"),
                    "expected a broken link for the undeclared index_path, got {broken:?}"
                );
            }
            other => panic!("expected BrokenLinks error, got {other:?}"),
        }
    }

    /// イシュー #871 受け入れ基準 1: `search-index.json` が nav.toml 宣言の
    /// 全ページを含むこと。fixture 全ページ（複数セクション）の `href`・
    /// `title`・本文断片が索引 JSON に含まれることを確認する。
    #[test]
    fn build_site_search_index_contains_all_pages_with_href_title_and_text() {
        let root = TempDir::new("build-search-index");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = "/docs-site"

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"

[[section.page]]
title = "Advanced"
source = "site/advanced.md"
path = "/advanced/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro\n\nHello world").unwrap();
        fs::write(root.0.join("site/advanced.md"), b"# Advanced\n\nDeep dive").unwrap();

        let out = TempDir::new("build-search-index-out");
        let report = build_site(&root.0, &out.0).expect("build should succeed");
        assert_eq!(report.pages, 2);

        let index_json = fs::read_to_string(out.0.join("assets/search-index.json")).unwrap();
        assert!(index_json.contains(r#""href":"/docs-site/intro/""#));
        assert!(index_json.contains(r#""title":"Intro""#));
        assert!(index_json.contains("Hello world"));
        assert!(index_json.contains(r#""href":"/docs-site/advanced/""#));
        assert!(index_json.contains(r#""title":"Advanced""#));
        assert!(index_json.contains("Deep dive"));
    }

    /// イシュー #871 受け入れ基準 3 の一部（決定性）: 同一入力を 2 回ビルドした
    /// `search-index.json` がバイト同一であること。
    #[test]
    fn build_site_search_index_is_byte_identical_across_rebuilds() {
        let root = TempDir::new("build-search-index-determinism");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro\n\nHello").unwrap();

        let out = TempDir::new("build-search-index-determinism-out");
        build_site(&root.0, &out.0).expect("first build should succeed");
        let first = fs::read(out.0.join("assets/search-index.json")).unwrap();
        build_site(&root.0, &out.0).expect("second build should succeed");
        let second = fs::read(out.0.join("assets/search-index.json")).unwrap();
        assert_eq!(
            first, second,
            "search-index.json must be byte-identical across rebuilds"
        );
    }

    /// イシュー #871 受け入れ基準 3（fail-closed）: [`search::validate_index_size`]
    /// が拒否する経路を直接確認する（実サイトでは到達しない上限超過を、小さい
    /// 上限を注入したテストで検証する。`search.rs` モジュール doc 参照）。
    #[test]
    fn validate_index_size_rejects_a_small_injected_limit_directly() {
        let index = search::SearchIndex {
            base_path: String::new(),
            pages: vec![search::SearchPage {
                href: "/intro/".to_string(),
                title: "Intro".to_string(),
                text: "hello world".to_string(),
            }],
        };
        let json = search::serialize_index(&index);
        let err = search::validate_index_size(&json, 4)
            .expect_err("small injected limit should reject the serialized index");
        assert_eq!(err.max, 4);
        assert!(err.bytes > 4);
    }

    /// `write_file_creating_parent` は既存生成物を `remove_file` で消してから書く代わりに、一時ファイル＋`rename` の
    /// atomic replace で置換する。同一 `out` への再ビルドが内容を正しく更新し、
    /// 一時ファイルの残骸（`.{name}.tmp-*`）を残さないことを確認する。
    #[test]
    fn build_site_rebuild_replaces_existing_output_without_tmp_residue() {
        let root = TempDir::new("build-rebuild-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        let nav_toml = r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#;
        fs::write(root.0.join("site/nav.toml"), nav_toml).unwrap();
        fs::write(root.0.join("site/intro.md"), b"# First").unwrap();

        let out = TempDir::new("build-rebuild-out");
        build_site(&root.0, &out.0).expect("first build should succeed");
        let first_html = fs::read_to_string(out.0.join("intro/index.html")).unwrap();
        assert!(first_html.contains("<h1>First</h1>"));

        // 同じ `out` へ内容を変えて再ビルドする。
        fs::write(root.0.join("site/intro.md"), b"# Second").unwrap();
        build_site(&root.0, &out.0).expect("second build should succeed");
        let second_html = fs::read_to_string(out.0.join("intro/index.html")).unwrap();
        assert!(
            second_html.contains("<h1>Second</h1>"),
            "rebuild must replace the previous generated content"
        );

        // `out` 配下（`assets/` 含む）のどこにも一時ファイルの残骸が残っていない
        // ことを確認する。
        fn assert_no_tmp_residue(dir: &Path) {
            for entry in fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                assert!(
                    !name.contains(".tmp-"),
                    "leftover temp file found: {}",
                    path.display()
                );
                if entry.file_type().unwrap().is_dir() {
                    assert_no_tmp_residue(&path);
                }
            }
        }
        assert_no_tmp_residue(&out.0);
    }

    #[test]
    fn build_site_writes_root_page_path_directly_under_out_without_escaping() {
        // `page.path` は必ず `/` 始まりのため、`Path::join` の絶対パス仕様に任せると `out` を破棄して
        // ファイルシステムルートへ書いてしまう（`page_output_path` が先頭 `/` を除去してから結合することの検証）。
        let root = TempDir::new("build-root-path");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Top"
source = "site/index.md"
path = "/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/index.md"), b"# Top").unwrap();

        let out = TempDir::new("build-root-path-out");
        let report = build_site(&root.0, &out.0).expect("build should succeed");
        let written_path = out.0.join("index.html");
        assert!(written_path.is_file());
        assert!(written_path.starts_with(&out.0));
        assert!(report.written.contains(&PathBuf::from("index.html")));
    }

    #[test]
    fn build_site_reports_all_written_page_files_and_theme_css() {
        let root = TempDir::new("build-report-written");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/guide/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        let out = TempDir::new("build-report-written-out");
        let report = build_site(&root.0, &out.0).expect("build should succeed");
        assert!(
            report
                .written
                .contains(&PathBuf::from("guide/intro/index.html"))
        );
        assert!(report.written.contains(&PathBuf::from("assets/site.css")));
    }

    #[test]
    fn build_site_rejects_oversized_page_source_without_reading_it_fully() {
        let root = TempDir::new("build-oversized-source");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        let oversized = "a".repeat((MAX_SOURCE_BYTES + 1) as usize);
        fs::write(root.0.join("site/intro.md"), oversized).unwrap();

        let out = TempDir::new("build-oversized-source-out");
        match build_site(&root.0, &out.0) {
            Err(BuildError::SourceTooLarge(source)) => assert_eq!(source, "site/intro.md"),
            other => panic!("expected SourceTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn build_site_fails_when_nav_toml_missing() {
        let root = TempDir::new("build-missing-nav");
        let out = TempDir::new("build-missing-nav-out");
        assert!(matches!(
            build_site(&root.0, &out.0),
            Err(BuildError::ReadNavToml(_))
        ));
    }

    #[test]
    fn build_site_fails_when_source_missing() {
        let root = TempDir::new("build-missing-source");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/does-not-exist.md"
path = "/intro/"
"#,
        )
        .unwrap();

        let out = TempDir::new("build-missing-source-out");
        assert!(matches!(
            build_site(&root.0, &out.0),
            Err(BuildError::Nav(NavError::MissingSource(_)))
        ));
    }

    #[test]
    fn build_site_fails_on_invalid_nav_schema() {
        let root = TempDir::new("build-invalid-schema");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(root.0.join("site/nav.toml"), "not valid toml subset\n").unwrap();

        let out = TempDir::new("build-invalid-schema-out");
        assert!(matches!(
            build_site(&root.0, &out.0),
            Err(BuildError::Nav(NavError::Parse { .. }))
        ));
    }

    #[test]
    fn build_site_rejects_oversized_nav_toml_without_reading_it_fully() {
        // サイズ確認が全体の読み込みより前に効いていること（DoS 抑止）の確認。
        let root = TempDir::new("build-oversized-nav");
        fs::create_dir_all(root.0.join("site")).unwrap();
        let mut oversized = String::from("[site]\ntitle = \"");
        oversized.push_str(&"a".repeat(nav::MAX_INPUT_BYTES + 1));
        oversized.push_str("\"\nbase_path = \"\"\n");
        fs::write(root.0.join("site/nav.toml"), oversized).unwrap();

        let out = TempDir::new("build-oversized-nav-out");
        assert!(matches!(
            build_site(&root.0, &out.0),
            Err(BuildError::Nav(NavError::TooLarge))
        ));
    }

    /// 出力先の親ディレクトリコンポーネントが symlink で `out` 外を指す場合、`write_file_creating_parent` が
    /// `UnsafeOutputPath` で fail-closed に拒否し、リンク先へ書き込まないことを確認する（unix 限定）。
    #[cfg(unix)]
    #[test]
    fn build_site_rejects_output_path_escaping_via_symlinked_parent() {
        let root = TempDir::new("build-out-escape-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/guide/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        let out = TempDir::new("build-out-escape-out");
        let outside = TempDir::new("build-out-escape-outside");
        // `out/guide` を `out` の外（`outside`）を指すシンボリックリンクへ差し
        // 替える。`page_output_path` 自体は安全な `page.path` からしか組み立てら
        // れないが、`out` が使い回されるビルド環境で事前に配置されたリンクを
        // 想定した攻撃シナリオを再現する。
        fs::create_dir_all(&out.0).unwrap();
        std::os::unix::fs::symlink(&outside.0, out.0.join("guide"))
            .expect("create symlinked parent directory escaping out");

        match build_site(&root.0, &out.0) {
            Err(BuildError::UnsafeOutputPath(_)) => {}
            other => panic!("expected UnsafeOutputPath for symlinked parent, got {other:?}"),
        }
        assert!(
            !outside.0.join("intro/index.html").exists(),
            "must not write through the symlinked parent into the outside directory"
        );
        // 検証前に副作用が起きないこと: `intro/` サブディレクトリもリンク先に作られてはならない。
        assert!(
            !outside.0.join("intro").exists(),
            "must not create directories through the symlinked parent into the outside directory"
        );
    }

    /// 出力先ファイル自体が既存の symlink の場合、`write_file_creating_parent` が `UnsafeOutputPath` で拒否し、
    /// リンク先を上書きしないことを確認する（unix 限定）。
    #[cfg(unix)]
    #[test]
    fn build_site_rejects_overwriting_existing_symlink_at_output_path() {
        let root = TempDir::new("build-out-symlink-file-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        let out = TempDir::new("build-out-symlink-file-out");
        let victim_dir = TempDir::new("build-out-symlink-file-victim");
        let victim = victim_dir.0.join("victim.html");
        fs::write(&victim, b"do not overwrite me").unwrap();

        fs::create_dir_all(out.0.join("intro")).unwrap();
        std::os::unix::fs::symlink(&victim, out.0.join("intro/index.html"))
            .expect("create symlink at the exact output file path");

        match build_site(&root.0, &out.0) {
            Err(BuildError::UnsafeOutputPath(_)) => {}
            other => panic!("expected UnsafeOutputPath for existing symlink, got {other:?}"),
        }
        assert_eq!(
            fs::read_to_string(&victim).unwrap(),
            "do not overwrite me",
            "the symlink target must not be overwritten"
        );
    }

    /// `--out` で渡されたパス**自体**が既存の symlink の場合、`open_out_root_dir` がリンクを追従せず
    /// `UnsafeOutputPath` で fail-closed に拒否することを確認する。
    /// `build_site_rejects_output_path_escaping_via_symlinked_parent` は `out` 配下の中間コンポーネントが対象で、
    /// 本テストは `out` ルート自体が対象（unix 限定）。
    #[cfg(unix)]
    #[test]
    fn build_site_rejects_output_root_that_is_itself_a_symlink() {
        let root = TempDir::new("build-out-root-symlink-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        // `out` 自体を、実在しないパスとして用意したうえで `outside` を指す
        // シンボリックリンクへ差し替える（`--out` の値そのものが symlink の
        // ケースを再現する）。
        let outside = TempDir::new("build-out-root-symlink-outside");
        let out_link_parent = TempDir::new("build-out-root-symlink-parent");
        let out_path = out_link_parent.0.join("out");
        std::os::unix::fs::symlink(&outside.0, &out_path)
            .expect("create symlink standing in for the --out root itself");

        match build_site(&root.0, &out_path) {
            Err(BuildError::UnsafeOutputPath(_)) => {}
            other => panic!("expected UnsafeOutputPath for a symlinked --out root, got {other:?}"),
        }
        assert!(
            !outside.0.join("intro/index.html").exists(),
            "must not write through the symlinked --out root into the outside directory"
        );
        assert!(
            !outside.0.join("assets/site.css").exists(),
            "must not write assets through the symlinked --out root into the outside directory"
        );
        assert!(
            !outside.0.join("intro").exists(),
            "must not create directories through the symlinked --out root into the outside directory"
        );
    }

    /// `--out` 自体は未作成の通常コンポーネントだが、その**親ディレクトリ**が既存の symlink で外部を指すケース。
    /// `open_out_root_dir` が `out` の祖先コンポーネント全てを fd 相対 `O_NOFOLLOW` で辿り、
    /// 途中の symlink を fail-closed に拒否することを確認する（unix 限定）。
    #[cfg(unix)]
    #[test]
    fn build_site_rejects_output_path_whose_parent_directory_is_a_symlink() {
        let root = TempDir::new("build-out-parent-symlink-root");
        fs::create_dir_all(root.0.join("site")).unwrap();
        fs::write(
            root.0.join("site/nav.toml"),
            r#"
[site]
title = "Docs"
base_path = ""

[[section]]
title = "Guide"

[[section.page]]
title = "Intro"
source = "site/intro.md"
path = "/intro/"
"#,
        )
        .unwrap();
        fs::write(root.0.join("site/intro.md"), b"# Intro").unwrap();

        // `out` の親ディレクトリ（`out_parent_link`）を、`outside` を指す
        // シンボリックリンクへ差し替える。`out` 自体（`out_path` の最終
        // コンポーネント）はこの時点でまだ存在しない。
        let outside = TempDir::new("build-out-parent-symlink-outside");
        let holder = TempDir::new("build-out-parent-symlink-holder");
        let out_parent_link = holder.0.join("out-parent-link");
        std::os::unix::fs::symlink(&outside.0, &out_parent_link)
            .expect("create symlink standing in for --out's parent directory");
        let out_path = out_parent_link.join("out");

        match build_site(&root.0, &out_path) {
            Err(BuildError::UnsafeOutputPath(_)) => {}
            other => panic!(
                "expected UnsafeOutputPath for a --out path whose parent is a symlink, got {other:?}"
            ),
        }
        assert!(
            !outside.0.join("out").exists(),
            "must not create the out directory through the symlinked parent into the outside directory"
        );
        assert!(
            !outside.0.join("out/intro/index.html").exists(),
            "must not write through the symlinked parent into the outside directory"
        );
    }
}
