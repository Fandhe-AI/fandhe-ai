//! `tensor-core::Tensor<f32>` から safetensors ワイヤフォーマットへの書き出し
//! （TASK-7.1c・#197・REQ-7）。[`st_load`](crate::st_load) と対になる保存経路。
//!
//! 親イシュー #196（学習最小構成：重み保存・チェックポイント）の受け入れ条件
//! 「save→load ラウンドトリップで bit 一致」の基盤となる。ラウンドトリップ・
//! チェックポイントのテストスイート整備本体は兄弟イシュー #198 の担当であり、
//! `tests/st_roundtrip.rs`（特殊浮動小数点値・save→load→save 安定性・
//! 各 rank の bit 一致拡充）・`tests/st_checkpoint.rs`（学習途中状態の
//! チェックポイント save→load・再開等価性検証）に実装済みである。本モジュール
//! は書き出し実装とその単体・統合テスト（`tests/st_save.rs`）までを扱う
//! （`.claude/rules/out-of-scope-tracking.md`）。
//!
//! ## REQ-7 が明示する契約（`st_load` と対称）
//!
//! 1. **暗黙アダプタを設けない**: キー・形状・値を渡されたまま書き出す。転置・
//!    キーリネームは一切行わない。PyTorch 慣習キー（`<module>.weight` は
//!    `[out_features, in_features]` 等）に合わせるかどうかは呼び出し側の責務
//!    （[`st_load`](crate::st_load) モジュール冒頭ドキュメント参照）。
//! 2. **`*_f32` の dtype は F32 のみ**: `save_safetensors_f32*` は `Tensor<f32>`
//!    にのみ型付けされるため型レベルで保証される。f32 以外（F16／BF16／F64／I32／
//!    I64／BOOL）を書き出すときは [`save_safetensors_typed`]／
//!    [`save_safetensors_typed_to_bytes`]（イシュー #3846・設計記録 §13）を使う。
//!    typed 版も決定的出力・一時ファイル＋`rename` の契約は `*_f32` と同じ。
//!
//! ## 決定的出力
//!
//! `HashMap` の反復順は非決定的なため、キーを**昇順ソート**してから
//! `safetensors::tensor::serialize` へ渡す。同一の入力マップは常に同一の
//! バイト列を生成する（#198 の bit 一致検証・sha256 改竄検知の前提となる。
//! `.claude/rules/security.md` A08）。
//!
//! ## エンディアン
//!
//! safetensors 仕様上データは常にリトルエンディアンである。`unsafe` は
//! 使わず `f32::to_le_bytes` で変換する（`st_load` の `from_le_bytes` と対称）。
//!
//! ## ファイル書き込みの整合性（OWASP A08）
//!
//! [`save_safetensors_f32`] は同一ディレクトリの一時ファイルへ書き込んでから
//! `rename` する。書き込み処理そのものが失敗・パニックした場合でも、
//! 正規パス（呼び出し元が期待するファイル名）には元のファイルか存在しない
//! かのいずれかのみが観測され、部分書き込みの壊れたバイト列が露出しない
//! （チェックポイント用途での整合性確保。`.claude/rules/security.md`）。
//! なお本実装は一時ファイルに対する `fsync`（`File::sync_all`）を行わない
//! ため、`rename` 成功後の電源断・OS クラッシュに対する耐性は保証しない
//! （プロセスクラッシュ・パニックからの保護のみが対象）。
//!
//! ## PyTorch 側での手動検証手順
//!
//! CI（self-hosted・Python/PyTorch 非搭載）では実行できないため、生成物の
//! 実機検証は手動で行う。
//!
//! ```text
//! from safetensors.torch import load_file
//! tensors = load_file("output.safetensors")
//! print({k: v.shape for k, v in tensors.items()})
//! ```

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use fandhe_ai_tensor_core::Tensor;
use safetensors::Dtype;

use crate::st_load::SafetensorsTensor;
use safetensors::tensor::{TensorView, serialize};

/// safetensors 書き出し経路の型付きエラー。
///
/// `#[non_exhaustive]` を付す理由: 公開 API 非破壊はガードレール条件
/// （`.claude/rules/security.md`）であり、後続タスクで variant が増えても
/// 呼び出し側の網羅的 match を破壊しないため（`st_load::LoadError`
/// (crate::st_load::LoadError) と同じ方針）。
#[non_exhaustive]
#[derive(Debug)]
pub enum SaveError {
    /// ファイル書き込み（一時ファイル書き出し・`rename` を含む）の I/O エラー。
    Io(std::io::Error),
    /// `safetensors::tensor::serialize` が返すエラー（キー・レイアウト不整合等）。
    SafetensorsFormat(String),
    /// `contiguous()` 化後もデータスライスを取得できない内部不整合。
    ///
    /// 通常到達しない防御的 variant であり、本番経路で `unwrap()` / `expect()`
    /// を使わない規約（`.claude/rules/coding-rust.md`）のための受け皿として
    /// 保持する。
    DataUnavailable { key: String },
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::Io(e) => write!(f, "IO エラー: {e}"),
            SaveError::SafetensorsFormat(e) => write!(f, "safetensors 形式エラー: {e}"),
            SaveError::DataUnavailable { key } => {
                write!(f, "テンソルデータを取得できません（key={key}）")
            }
        }
    }
}

impl std::error::Error for SaveError {}

/// `name -> Tensor<f32>` のマップを safetensors バイト列へ変換する。
///
/// [`save_safetensors_f32`] から呼ばれる本体実装。バイト列を直接返す形に
/// してあるのは、テスト（`tests/st_save.rs`）がファイル I/O なしにヘッダ
/// 構造・決定性を検証できるようにするため（`st_load::load_safetensors_f32_from_bytes`
/// (crate::st_load::load_safetensors_f32_from_bytes) と対称の設計）。
///
/// `metadata` は safetensors の `__metadata__`（例: `{"format": "pt"}`）への
/// pass-through。PyTorch 側のロードに必須ではないため [`save_safetensors_f32`]
/// は `None` 固定の便宜関数として提供する。
///
/// 転置・キーリネームは一切行わない（モジュール冒頭ドキュメント参照）。
/// 非 contiguous（view）テンソルは [`Tensor::contiguous`] で論理 row-major に
/// 詰め直してから書き出す。
pub fn save_safetensors_f32_to_bytes(
    tensors: &HashMap<String, Tensor<f32>>,
    metadata: Option<HashMap<String, String>>,
) -> Result<Vec<u8>, SaveError> {
    // HashMap の反復順は非決定的なため、キーを昇順ソートしてから
    // TensorView を構築する。同一入力マップは常に同一バイト列を生成する
    // （決定的出力。モジュール冒頭ドキュメント参照）。
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();

    // TensorView は借用データを保持するため、バイト列の所有権を先に
    // 全キー分確保してから views を構築する（借用チェッカ制約への対応）。
    let mut byte_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(keys.len());
    for key in keys {
        let tensor = &tensors[key];
        let shape = tensor.shape().to_vec();

        // as_slice() は contiguous な場合のみ Some を返す（転置 view 等では
        // None）。非 contiguous の場合は contiguous() で論理 row-major に
        // 詰め直してからバイト列化する（st_load の逆変換に相当）。
        let owned;
        let data: &[f32] = match tensor.as_slice() {
            Some(s) => s,
            None => {
                owned = tensor.contiguous();
                owned.as_slice().ok_or_else(|| SaveError::DataUnavailable {
                    key: key.to_string(),
                })?
            }
        };

        // safetensors のテンソルデータは仕様上常にリトルエンディアン。
        // `unsafe` は使わず `to_le_bytes` で変換する（st_load の
        // `from_le_bytes` と対称）。
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        byte_buffers.push((key.to_string(), shape, bytes));
    }

    let views: Vec<(String, TensorView<'_>)> = byte_buffers
        .iter()
        .map(|(key, shape, bytes)| {
            let view = TensorView::new(Dtype::F32, shape.clone(), bytes)
                .map_err(|e| SaveError::SafetensorsFormat(format!("{key}: {e:?}")))?;
            Ok((key.clone(), view))
        })
        .collect::<Result<Vec<_>, SaveError>>()?;

    serialize(views, metadata).map_err(|e| SaveError::SafetensorsFormat(format!("{e:?}")))
}

/// `path` へ safetensors ファイルとして書き出す
/// （[`save_safetensors_f32_to_bytes`] + 一時ファイル書き込み + `rename` の薄い合成）。
///
/// `metadata` は常に `None`（チェックポイントのメタ情報が必要になった場合は
/// [`save_safetensors_f32_to_bytes`] を直接使う）。
///
/// 一時ファイルは `path` と同一ディレクトリに書き込んでから `rename` する
/// （モジュール冒頭ドキュメント「ファイル書き込みの整合性」参照。同一
/// ファイルシステム内の `rename` は POSIX 上 atomic なため、途中クラッシュ
/// でも正規パスには完全なファイルか元のファイルのいずれかのみが存在する）。
///
/// # スレッド安全性の契約
///
/// 一時ファイル名はプロセス ID とスレッド ID から構成する。同一プロセス内の
/// 複数スレッドが**同一 `path`** へ同時に本関数を呼んだ場合でもスレッド ID
/// により一時ファイル名が衝突しない。ただし本関数はチェックポイント書き込み
/// （通常シングルライタ想定）を意図しており、同一 `path` への並行書き込み
/// 自体（`rename` の到達順序・最終的にどちらの内容が残るか）はサポート対象
/// 外である。異なる `path` 宛ての並行書き込みは `file_name` がパスに含まれる
/// ため元より衝突しない。
///
/// `&str`・`String` を渡したい場合は [`save_safetensors_f32_to_path`] を使う
/// （本関数は `&Path` 固定のまま凍結。`docs/facade-handson-usability-decision.md` §3）。
pub fn save_safetensors_f32(
    path: &Path,
    tensors: &HashMap<String, Tensor<f32>>,
) -> Result<(), SaveError> {
    let bytes = save_safetensors_f32_to_bytes(tensors, None)?;
    write_via_temp_and_rename(path, &bytes)
}

/// 同一ディレクトリの一時ファイルへ書いてから `rename` する（OWASP A08）。
/// `save_safetensors_f32` と `save_safetensors_typed` が共有する唯一の実装
/// （整合性に関わる処理を複製して片方だけ直す事故を避ける。イシュー #3846）。
fn write_via_temp_and_rename(path: &Path, bytes: &[u8]) -> Result<(), SaveError> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    // プロセス ID + スレッド ID を混ぜて一時ファイル名衝突を避ける
    // （同一プロセス内の複数スレッドが同一 path へ同時に呼んだ場合の衝突を
    // 防ぐ。関数冒頭ドキュメント「スレッド安全性の契約」参照）。
    let tmp_path = dir.join(format!(
        ".{file_name}.tmp.{}.{:?}",
        std::process::id(),
        std::thread::current().id()
    ));

    std::fs::write(&tmp_path, bytes).map_err(SaveError::Io)?;
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        // rename 失敗時は書き込み済みの一時ファイルを残さない（best-effort）。
        // 削除自体が失敗しても rename の元エラーを優先して返す
        // （チェックポイント用途で残骸ファイルが蓄積するのを防ぐための
        // 後始末であり、削除失敗を新たなエラーとして呼び出し元に伝える
        // 必要はない）。
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SaveError::Io(e));
    }
    Ok(())
}

/// 要素列を 1 要素 `N` バイトのリトルエンディアン列へ詰める（`unsafe` なし）。
fn le_bytes<T: Copy, const N: usize>(src: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * N);
    for v in src {
        out.extend_from_slice(&f(*v));
    }
    out
}

/// dtype 混在の `name -> SafetensorsTensor` を safetensors バイト列へ変換する
/// （`load_safetensors_typed_from_bytes` と対になる書出側。イシュー #3846）。
///
/// 値は bit 単位で保たれ、暗黙の型変換は行わない。キー昇順の決定的出力。
/// 非 contiguous は論理 row-major で 1 回だけ実体化する。確保量の事前検査は
/// [`save_safetensors_f32_to_bytes`] と同じく設けない（入力は呼び出し側所有）。
pub fn save_safetensors_typed_to_bytes(
    tensors: &HashMap<String, SafetensorsTensor>,
    metadata: Option<HashMap<String, String>>,
) -> Result<Vec<u8>, SaveError> {
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort();

    let mut buffers: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::with_capacity(keys.len());
    for key in keys {
        let t = &tensors[key];
        let bytes = match t {
            SafetensorsTensor::F32(x) => le_bytes(&x.host_slice(), f32::to_le_bytes),
            SafetensorsTensor::F64(x) => le_bytes(&x.host_slice(), f64::to_le_bytes),
            SafetensorsTensor::I32(x) => le_bytes(&x.host_slice(), i32::to_le_bytes),
            SafetensorsTensor::I64(x) => le_bytes(&x.host_slice(), i64::to_le_bytes),
            SafetensorsTensor::F16(x) => le_bytes(&x.host_slice(), |v| v.to_bits().to_le_bytes()),
            SafetensorsTensor::BF16(x) => le_bytes(&x.host_slice(), |v| v.to_bits().to_le_bytes()),
            SafetensorsTensor::Bool(x) => le_bytes(&x.host_slice(), |v| [u8::from(v)]),
        };
        buffers.push((
            key.to_string(),
            t.dtype().to_wire(),
            t.shape().to_vec(),
            bytes,
        ));
    }

    let views: Vec<(String, TensorView<'_>)> = buffers
        .iter()
        .map(|(key, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes)
                .map_err(|e| SaveError::SafetensorsFormat(format!("{key}: {e:?}")))?;
            Ok((key.clone(), view))
        })
        .collect::<Result<Vec<_>, SaveError>>()?;

    serialize(views, metadata).map_err(|e| SaveError::SafetensorsFormat(format!("{e:?}")))
}

/// `path` へ dtype 混在のまま safetensors ファイルとして書き出す
/// （[`save_safetensors_typed_to_bytes`] + 一時ファイル＋`rename`。metadata は `None` 固定）。
///
/// `load_safetensors_typed` と対になる。ファイル書き込みの整合性・スレッド安全性の
/// 契約は [`save_safetensors_f32`] と同じ（実装を共有）。
///
/// `&str`・`String` を渡したい場合は [`save_safetensors_typed_to_path`] を使う。
pub fn save_safetensors_typed(
    path: &Path,
    tensors: &HashMap<String, SafetensorsTensor>,
) -> Result<(), SaveError> {
    let bytes = save_safetensors_typed_to_bytes(tensors, None)?;
    write_via_temp_and_rename(path, &bytes)
}

/// [`save_safetensors_f32`] の `impl AsRef<Path>` 版の入口（イシュー #4351）。
///
/// `&str`・`String`・`PathBuf`・`&Path` を受け、`path.as_ref()` で
/// [`save_safetensors_f32`] へ委譲するだけの 1 段の薄いラッパー（一時ファイル＋`rename` の
/// 契約・エラーは同一）。facade の `fandhe_ai::interop::safetensors` から公開される。
/// 既存関数は公開済みのため変えず別名で足した（`docs/facade-handson-usability-decision.md` §3）。
///
/// # 例
///
/// 利用者は facade の公開パス `fandhe_ai::interop::safetensors` から呼ぶ
/// （本クレートは内部クレートで facade に依存できないため、例は実行しない。
/// 実行される doctest は facade のモジュール冒頭ドキュメントにある）。
///
/// ```ignore
/// use std::collections::HashMap;
/// use fandhe_ai::Tensor;
/// use fandhe_ai::interop::safetensors::{load_safetensors_f32_from_path, save_safetensors_f32_to_path};
///
/// // 既存ファイルを上書きしないよう、排他的に作った一時ディレクトリ内へ保存する。
/// let dir = std::env::temp_dir().join(format!("st-doc-{}", std::process::id()));
/// std::fs::create_dir(&dir).unwrap();
/// let path = dir.join("w.safetensors"); // &str・String・PathBuf・&Path のいずれも渡せる
///
/// let mut m: HashMap<String, Tensor<f32>> = HashMap::new();
/// m.insert("w".into(), Tensor::new(vec![1.0f32, 2.0], &[2]).unwrap());
/// save_safetensors_f32_to_path(&path, &m).unwrap();
/// let back = load_safetensors_f32_from_path(&path).unwrap();
/// std::fs::remove_dir_all(&dir).unwrap();
/// ```
pub fn save_safetensors_f32_to_path(
    path: impl AsRef<Path>,
    tensors: &HashMap<String, Tensor<f32>>,
) -> Result<(), SaveError> {
    save_safetensors_f32(path.as_ref(), tensors)
}

/// [`save_safetensors_typed`] の `impl AsRef<Path>` 版の入口（イシュー #4351）。
///
/// 役割・契約は [`save_safetensors_f32_to_path`] と同じで、委譲先が
/// [`save_safetensors_typed`] になる。
///
/// # 例（dtype を保ったまま保存・読み込み）
///
/// 利用者は facade の公開パス `fandhe_ai::interop::safetensors` から呼ぶ
/// （本クレートは内部クレートで facade に依存できないため、例は実行しない）。
/// f32 へ変換せず、保存時の dtype のまま往復する。
///
/// ```ignore
/// use std::collections::HashMap;
/// use fandhe_ai::Tensor;
/// use fandhe_ai::interop::safetensors::{
///     load_safetensors_typed_from_path, save_safetensors_typed_to_path, SafetensorsTensor,
/// };
///
/// // 既存ファイルを上書きしないよう、排他的に作った一時ディレクトリ内へ保存する。
/// let dir = std::env::temp_dir().join(format!("st-doc-typed-{}", std::process::id()));
/// std::fs::create_dir(&dir).unwrap();
/// let path = dir.join("m.safetensors");
///
/// let mut m: HashMap<String, SafetensorsTensor> = HashMap::new();
/// m.insert("ids".into(), SafetensorsTensor::I64(Tensor::new(vec![1i64, 2], &[2]).unwrap()));
/// save_safetensors_typed_to_path(&path, &m).unwrap();
/// let back = load_safetensors_typed_from_path(&path).unwrap();
/// assert!(matches!(back["ids"], SafetensorsTensor::I64(_))); // I64 のまま
/// std::fs::remove_dir_all(&dir).unwrap();
/// ```
pub fn save_safetensors_typed_to_path(
    path: impl AsRef<Path>,
    tensors: &HashMap<String, SafetensorsTensor>,
) -> Result<(), SaveError> {
    save_safetensors_typed(path.as_ref(), tensors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_map_round_trips() {
        let tensors: HashMap<String, Tensor<f32>> = HashMap::new();
        let bytes = save_safetensors_f32_to_bytes(&tensors, None).unwrap();
        let loaded = crate::st_load::load_safetensors_f32_from_bytes(&bytes).unwrap();
        assert!(loaded.is_empty());
    }

    #[test]
    fn single_tensor_round_trips_with_bit_exact_values() {
        let mut tensors: HashMap<String, Tensor<f32>> = HashMap::new();
        tensors.insert(
            "w".to_string(),
            Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(),
        );
        let bytes = save_safetensors_f32_to_bytes(&tensors, None).unwrap();
        let loaded = crate::st_load::load_safetensors_f32_from_bytes(&bytes).unwrap();
        let out = &loaded["w"];
        assert_eq!(out.shape(), &[2, 2]);
        let expected = [1.0f32, 2.0, 3.0, 4.0];
        for (a, b) in out.as_slice().unwrap().iter().zip(expected.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // `save_with_bare_relative_filename_writes_into_current_dir` はプロセス
    // 全体の CWD を変更するため、同一テストバイナリ内の他テストと並行実行
    // されるとレース（他テストの相対パス解決を巻き込む）を起こしうる。
    // 本ファイル内の他テストは絶対パス（`env!("CARGO_MANIFEST_DIR")` 経由や
    // `std::env::temp_dir()` 起点の絶対パス）のみを扱うため実害はないが、
    // 将来の追加テストに備え本 Mutex で CWD 変更区間を直列化する。
    static CWD_MUTATION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn save_with_bare_relative_filename_writes_into_current_dir() {
        // `path.parent()` は単一コンポーネントの相対パス（例:
        // `Path::new("model.safetensors")`）に対して `None` ではなく
        // `Some("")` を返す（`unwrap_or_else` のフォールバックには乗らない）。
        // `Path::new("").join(tmp_name)` は tmp_name 自身の相対パスになり
        // カレントディレクトリへ書き込まれるため、`save_safetensors_f32` の
        // ディレクトリ解決ロジック（本ファイル冒頭の一時ファイル配置）が
        // このケースでも正しくカレントディレクトリを指すことを確認する。
        let _guard = CWD_MUTATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let original_cwd = std::env::current_dir().unwrap();
        // `_guard` より後に宣言し、drop 順を「ディレクトリ削除 → Mutex 解放」にする。
        let work_dir = crate::test_temp_dir::UnitTestDir::new("st-save-bare-relpath");
        std::env::set_current_dir(work_dir.path()).unwrap();

        let mut tensors: HashMap<String, Tensor<f32>> = HashMap::new();
        tensors.insert("w".to_string(), Tensor::new(vec![1.0, 2.0], &[2]).unwrap());
        let bare_relative = Path::new("bare_relative_output.safetensors");
        let result = save_safetensors_f32(bare_relative, &tensors);

        // CWD 復元はアサーション（パニックしうる）より前に行い、パニック時
        // でも他テストへ CWD 変更の副作用を残さないようにする。
        std::env::set_current_dir(&original_cwd).unwrap();

        result.expect("バレファイル名（ディレクトリ成分なし）での書き出しに失敗した");
        let written_path = work_dir.path().join("bare_relative_output.safetensors");
        assert!(
            written_path.exists(),
            "カレントディレクトリに書き出されていない: {written_path:?}"
        );
        let loaded = crate::st_load::load_safetensors_f32(&written_path).unwrap();
        assert_eq!(loaded["w"].shape(), &[2]);
    }

    #[test]
    fn output_is_deterministic_across_calls() {
        let mut tensors: HashMap<String, Tensor<f32>> = HashMap::new();
        tensors.insert("b".to_string(), Tensor::new(vec![1.0], &[1]).unwrap());
        tensors.insert("a".to_string(), Tensor::new(vec![2.0], &[1]).unwrap());
        tensors.insert("c".to_string(), Tensor::new(vec![3.0], &[1]).unwrap());

        let bytes1 = save_safetensors_f32_to_bytes(&tensors, None).unwrap();
        let bytes2 = save_safetensors_f32_to_bytes(&tensors, None).unwrap();
        assert_eq!(bytes1, bytes2);
    }
}
