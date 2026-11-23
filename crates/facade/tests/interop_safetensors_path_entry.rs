//! パス引数の入口（`*_from_path`／`*_to_path`）が既存の `&Path` 版と等価であることの受入テスト
//! （イシュー #4351・`docs/facade-handson-usability-decision.md` §3・§7.4）。
//!
//! import は `fandhe_ai` と `std` のみ。期待値は独自に決めず「既存関数と同じ」を基準にする。
//! ホスト上のファイル I/O のみで device 経路を通らないため実機依存はない。

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use common::temp_dir::TempDirGuard;
use fandhe_ai::Tensor;
use fandhe_ai::interop::safetensors::{
    LoadError, SafetensorsTensor, SaveError, load_safetensors_f32, load_safetensors_f32_from_path,
    load_safetensors_typed, load_safetensors_typed_from_path, save_safetensors_f32,
    save_safetensors_f32_to_path, save_safetensors_typed, save_safetensors_typed_to_bytes,
    save_safetensors_typed_to_path,
};

type F32Map = HashMap<String, Tensor<f32>>;
type TypedMap = HashMap<String, SafetensorsTensor>;

/// UTF-8 で表せるディレクトリ。`base` が UTF-8 ならそれを使い、非 UTF-8（TMPDIR 由来）なら
/// `CARGO_TARGET_TMPDIR` 配下に pid 付きで作成した別ディレクトリへ切り替える。
struct Utf8Dir {
    root: PathBuf,
    owned: bool,
}

impl Utf8Dir {
    fn new(base: &TempDirGuard) -> Self {
        if base.path().to_str().is_some() {
            return Self {
                root: base.path().to_path_buf(),
                owned: false,
            };
        }
        // 既存パスを再利用・削除しない。`create_dir` で排他作成し、衝突したら別候補名を試す。
        // 作成に成功したディレクトリだけを `owned` として Drop で削除する。
        let parent = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        std::fs::create_dir_all(&parent).expect("フォールバックの親ディレクトリを作成できない");
        let pid = std::process::id();
        let mut created = None;
        for seq in 0..64u32 {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let candidate = parent.join(format!("st-path-utf8-{pid}-{nanos}-{seq}"));
            match std::fs::create_dir(&candidate) {
                Ok(()) => {
                    created = Some(candidate);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("UTF-8 フォールバックディレクトリを作成できない: {e}"),
            }
        }
        let root = created.expect("一意なフォールバックディレクトリ名を確保できない");
        assert!(root.to_str().is_some(), "フォールバックも UTF-8 で表せない");
        Self { root, owned: true }
    }

    fn file(&self, name: &str) -> String {
        self.root.join(name).to_str().expect("UTF-8").to_string()
    }
}

impl Drop for Utf8Dir {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
}

fn f32_map() -> F32Map {
    let mut m = HashMap::new();
    m.insert(
        "w".to_string(),
        Tensor::new(vec![1.0f32, -2.5, 0.125, 3.0], &[2, 2]).expect("shape"),
    );
    m.insert(
        "b".to_string(),
        Tensor::new(vec![0.5f32, f32::MIN_POSITIVE], &[2]).expect("shape"),
    );
    m
}

fn typed_map() -> TypedMap {
    let mut m = HashMap::new();
    m.insert(
        "f".to_string(),
        SafetensorsTensor::F32(Tensor::new(vec![1.5f32, -2.0], &[2]).expect("shape")),
    );
    m.insert(
        "i".to_string(),
        SafetensorsTensor::I64(Tensor::new(vec![i64::MAX, -1], &[2]).expect("shape")),
    );
    m.insert(
        "m".to_string(),
        SafetensorsTensor::Bool(Tensor::new(vec![true, false, true], &[3]).expect("shape")),
    );
    m
}

fn assert_f32_eq(a: &F32Map, b: &F32Map) {
    assert_eq!(a.len(), b.len());
    for (k, v) in a {
        let o = &b[k];
        assert_eq!(v.shape(), o.shape(), "shape: {k}");
        let x: Vec<u32> = v.host_slice().iter().map(|f| f.to_bits()).collect();
        let y: Vec<u32> = o.host_slice().iter().map(|f| f.to_bits()).collect();
        assert_eq!(x, y, "bit 不一致: {k}");
    }
}

/// typed マップの同値判定（`SafetensorsTensor` は `PartialEq` を持たないため、決定的出力の
/// バイト列で比べる）。
fn typed_bytes(m: &TypedMap) -> Vec<u8> {
    save_safetensors_typed_to_bytes(m, None).expect("typed to_bytes")
}

#[test]
fn f32_save_matches_existing_and_roundtrips() {
    let dir = TempDirGuard::new("st-f32-save");
    let base = dir.path().join("base.safetensors");
    let new = dir.path().join("new.safetensors");
    assert!(!base.exists() && !new.exists());
    let input = f32_map();

    save_safetensors_f32(&base, &input).expect("既存 save");
    assert_f32_eq(&load_safetensors_f32(&base).expect("既存 load"), &input);

    save_safetensors_f32_to_path(&new, &input).expect("新 save");
    assert!(new.exists(), "新 API がファイルを書いていない");
    assert_f32_eq(&load_safetensors_f32(&new).expect("読み戻し"), &input);
    assert_eq!(
        std::fs::read(&base).expect("read"),
        std::fs::read(&new).expect("read")
    );
}

#[test]
fn typed_save_matches_existing_and_roundtrips() {
    let dir = TempDirGuard::new("st-typed-save");
    let base = dir.path().join("base.safetensors");
    let new = dir.path().join("new.safetensors");
    assert!(!base.exists() && !new.exists());
    let input = typed_map();

    save_safetensors_typed(&base, &input).expect("既存 save");
    let base_loaded = load_safetensors_typed(&base).expect("既存 load");
    assert_eq!(typed_bytes(&base_loaded), typed_bytes(&input));

    save_safetensors_typed_to_path(&new, &input).expect("新 save");
    assert!(new.exists(), "新 API がファイルを書いていない");
    let new_loaded = load_safetensors_typed(&new).expect("読み戻し");
    assert_eq!(typed_bytes(&new_loaded), typed_bytes(&base_loaded));
    assert_eq!(
        std::fs::read(&base).expect("read"),
        std::fs::read(&new).expect("read")
    );
}

#[test]
fn all_path_types_work_for_save_and_load() {
    let dir = TempDirGuard::new("st-path-types");
    let f32s = f32_map();
    let typed = typed_map();
    let expected_typed = typed_bytes(&typed);

    // &str／String は UTF-8 で表せるパスが要る。TMPDIR 由来のディレクトリが非 UTF-8 なら
    // UTF-8 のフォールバックへ切り替え、検証を省略せず必ず実行する。
    let utf8 = Utf8Dir::new(&dir);
    let s: String = utf8.file("s.safetensors");
    save_safetensors_f32_to_path(s.as_str(), &f32s).expect("&str save");
    assert_f32_eq(
        &load_safetensors_f32_from_path(s.as_str()).expect("&str load"),
        &f32s,
    );

    let owned: String = utf8.file("string.safetensors");
    save_safetensors_f32_to_path(owned.clone(), &f32s).expect("String save");
    assert_f32_eq(
        &load_safetensors_f32_from_path(owned).expect("String load"),
        &f32s,
    );

    let p_buf: PathBuf = dir.path().join("buf.safetensors");
    save_safetensors_f32_to_path(p_buf.clone(), &f32s).expect("PathBuf save");
    assert_f32_eq(
        &load_safetensors_f32_from_path(p_buf).expect("PathBuf load"),
        &f32s,
    );

    let p_ref_owned = dir.path().join("ref.safetensors");
    let p_ref: &Path = &p_ref_owned;
    save_safetensors_f32_to_path(p_ref, &f32s).expect("&Path save");
    assert_f32_eq(
        &load_safetensors_f32_from_path(p_ref).expect("&Path load"),
        &f32s,
    );

    // typed 版も 4 種を通す。
    let ts: String = utf8.file("ts.safetensors");
    save_safetensors_typed_to_path(ts.as_str(), &typed).expect("&str typed save");
    assert_eq!(
        typed_bytes(&load_safetensors_typed_from_path(ts.as_str()).expect("load")),
        expected_typed
    );

    let towned: String = utf8.file("tstring.safetensors");
    save_safetensors_typed_to_path(towned.clone(), &typed).expect("String typed save");
    assert_eq!(
        typed_bytes(&load_safetensors_typed_from_path(towned).expect("load")),
        expected_typed
    );

    let t_buf = dir.path().join("tbuf.safetensors");
    save_safetensors_typed_to_path(t_buf.clone(), &typed).expect("PathBuf typed save");
    assert_eq!(
        typed_bytes(&load_safetensors_typed_from_path(t_buf).expect("load")),
        expected_typed
    );

    let t_ref_owned = dir.path().join("tref.safetensors");
    let t_ref: &Path = &t_ref_owned;
    save_safetensors_typed_to_path(t_ref, &typed).expect("&Path typed save");
    assert_eq!(
        typed_bytes(&load_safetensors_typed_from_path(t_ref).expect("load")),
        expected_typed
    );
}

#[test]
fn load_of_existing_file_matches_existing_api() {
    let dir = TempDirGuard::new("st-load-eq");
    let f = dir.path().join("f.safetensors");
    let t = dir.path().join("t.safetensors");
    let f32s = f32_map();
    let typed = typed_map();
    save_safetensors_f32(&f, &f32s).expect("save");
    save_safetensors_typed(&t, &typed).expect("save");

    let a = load_safetensors_f32(&f).expect("既存");
    let b = load_safetensors_f32_from_path(&f).expect("新");
    assert_f32_eq(&a, &b);
    assert_f32_eq(&b, &f32s);

    let a = load_safetensors_typed(&t).expect("既存");
    let b = load_safetensors_typed_from_path(&t).expect("新");
    assert_eq!(typed_bytes(&a), typed_bytes(&b));
    assert_eq!(typed_bytes(&b), typed_bytes(&typed));
}

#[test]
fn load_missing_file_errors_like_existing() {
    let dir = TempDirGuard::new("st-load-missing");
    let missing = dir.path().join("none.safetensors");

    let old = load_safetensors_f32(&missing).expect_err("既存は Err");
    let new = load_safetensors_f32_from_path(&missing).expect_err("新も Err");
    match (&old, &new) {
        (LoadError::Io(a), LoadError::Io(b)) => assert_eq!(a.kind(), b.kind()),
        _ => panic!("variant 不一致: {old:?} / {new:?}"),
    }

    let old = load_safetensors_typed(&missing).expect_err("既存は Err");
    let new = load_safetensors_typed_from_path(&missing).expect_err("新も Err");
    match (&old, &new) {
        (LoadError::Io(a), LoadError::Io(b)) => assert_eq!(a.kind(), b.kind()),
        _ => panic!("variant 不一致: {old:?} / {new:?}"),
    }
}

#[test]
fn save_into_missing_parent_errors_like_existing() {
    let dir = TempDirGuard::new("st-save-noparent");
    let old_path = dir.path().join("no_dir_a").join("x.safetensors");
    let new_path = dir.path().join("no_dir_b").join("x.safetensors");

    let old = save_safetensors_f32(&old_path, &f32_map()).expect_err("既存は Err");
    let new = save_safetensors_f32_to_path(&new_path, &f32_map()).expect_err("新も Err");
    match (&old, &new) {
        (SaveError::Io(a), SaveError::Io(b)) => assert_eq!(a.kind(), b.kind()),
        _ => panic!("variant 不一致: {old:?} / {new:?}"),
    }
    assert!(!new_path.exists() && !new_path.parent().expect("親").exists());

    let old = save_safetensors_typed(&old_path, &typed_map()).expect_err("既存は Err");
    let new = save_safetensors_typed_to_path(&new_path, &typed_map()).expect_err("新も Err");
    match (&old, &new) {
        (SaveError::Io(a), SaveError::Io(b)) => assert_eq!(a.kind(), b.kind()),
        _ => panic!("variant 不一致: {old:?} / {new:?}"),
    }
    assert!(!new_path.exists());
}

/// 非 UTF-8 のファイル名でも往復できる（入口が `to_string_lossy` 等でパスを文字列化すると、
/// 別名のファイルへ書いて読み戻せなくなる回帰を検出する。Unix 限定）。
#[cfg(unix)]
#[test]
fn non_utf8_file_name_roundtrips() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let dir = TempDirGuard::new("st-non-utf8");
    // 0xFF・0xFE は UTF-8 として不正なバイト。
    let name = OsStr::from_bytes(b"bad-\xff\xfe.safetensors");
    assert!(name.to_str().is_none(), "非 UTF-8 名であること");
    let path = dir.path().join(name);

    let f32s = f32_map();
    save_safetensors_f32_to_path(&path, &f32s).expect("非 UTF-8 save");
    assert!(
        path.exists(),
        "指定したバイト列名のファイルが作られていない"
    );
    assert_f32_eq(
        &load_safetensors_f32_from_path(&path).expect("非 UTF-8 load"),
        &f32s,
    );

    let typed = typed_map();
    let tpath = dir
        .path()
        .join(OsStr::from_bytes(b"typed-\xff.safetensors"));
    save_safetensors_typed_to_path(&tpath, &typed).expect("非 UTF-8 typed save");
    assert!(tpath.exists());
    assert_eq!(
        typed_bytes(&load_safetensors_typed_from_path(&tpath).expect("typed load")),
        typed_bytes(&typed)
    );
}
