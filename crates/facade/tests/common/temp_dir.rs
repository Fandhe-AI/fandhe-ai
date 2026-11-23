//! テスト用一時ディレクトリ RAII ガード（イシュー #2378・親 #2363）。
//!
//! `tests/model_registry.rs`・`model_registry_save.rs`（#3120）・`api_surface.rs`・`interop_safetensors_roundtrip.rs`・
//! `interop_safetensors_optimizer_state.rs`・`compat_sequential_checkpoint_file.rs`・
//! `interop_onnx_export.rs`・`interop_onnx_internal_parity.rs`・
//! `interop_safetensors_path_entry.rs`（#4351）・`handson_usability_flow.rs`（#4356）から使われる（#2379）。
//! pid・ナノ秒時刻・プロセス内カウンタ・ラベルによる一意名を `create_dir` で排他作成し、
//! 既存パス（第三者が置いたディレクトリ・symlink）を再利用せず、作成前の削除もしない。
//! `Drop` は作成に成功したパスだけを `remove_dir_all` する（std の `remove_dir_all` は
//! symlink を辿らないため、リンク先は消えない）。参照実装: コミット 6130760f の
//! `compat_sequential_model_io_manual.rs::TempDirGuard::new`。
//!
//! 公開 API は `new`・`new_in`（`new` の下請け）・`path`・`Drop` のみ。メソッドを足すと、使わない binary で
//! `dead_code` になる（`#[allow]` で黙らせない。coding-rust.md）。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// 排他作成した一時ディレクトリの所有者。drop 時に削除する。
/// 名前付き変数へ束縛して保持すること（`let _ = ...` は即 drop される）。
pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    /// `label` を含む一意名のディレクトリを `create_dir` で排他作成する。
    pub fn new(label: &str) -> Self {
        Self::new_in(&std::env::temp_dir(), label)
    }

    /// 親ディレクトリ `parent`（既存であること）を指定して排他作成する。`new` はこれを
    /// `std::env::temp_dir()` で呼ぶだけで、既存の利用者の挙動は変わらない。TMPDIR が
    /// 非 UTF-8 のときのフォールバック先作成（`interop_safetensors_path_entry.rs`）が使う。
    /// `new` 経由で全 test binary から使われるため `dead_code` にならない。
    pub fn new_in(parent: &Path, label: &str) -> Self {
        let pid = std::process::id();
        for _ in 0..64 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate =
                parent.join(format!("fandhe-ai-facade-test-{pid}-{nanos}-{seq}-{label}"));
            match std::fs::create_dir(&candidate) {
                Ok(()) => return Self { path: candidate },
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("一時ディレクトリを作成できない: {e}"),
            }
        }
        panic!("一意な一時ディレクトリ名を 64 回試行しても確保できない");
    }

    /// 一時ディレクトリのパス。
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
