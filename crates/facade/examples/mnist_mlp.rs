//! MNIST 形式データで `compile` → `fit` → `evaluate` → `predict` を通し、学習済みモデルを
//! `save_model` → `load_model` で往復させて出力の bit 一致を確かめる example
//! （イシュー #4339・#4340・#4341・親 #4338）。
//!
//! 実行:
//! - 合成データ（既定）: `cargo run -p fandhe-ai --example mnist_mlp --release`
//!   （debug でも動くが遅い）
//! - 実 MNIST: `cargo run -p fandhe-ai --example mnist_mlp --release -- '/path/to/mnist-idx'`  （パスは実際のディレクトリに置換する）
//! - 保存先の指定: `-- --save-dir '/path/to/new-model-dir'`（IDX ディレクトリと併用できる）
//!
//! 終了コード 0 になるのは `load_model` の対応環境（Linux x86_64／aarch64 と macOS）で、
//! 学習・保存・読み込み・出力一致の確認がすべて成功した場合に限る。それ以外の環境では
//! 起動直後（データ読み込み・学習・保存先の作成の前）に非 0 終了する。
//!
//! 実データの用意（利用者側の責務。example 自身はネットワークに出ず、sha256 値も同梱しない）:
//! 1. 信頼できる配布元から MNIST の 4 ファイル（`.gz`）を取得する。
//! 2. `sha256sum` 等で、配布元が示す値と照合してデータの真正性を確かめる。
//! 3. `gunzip` で展開し、次の固定ファイル名で 1 つのディレクトリに置く
//!    （std だけでは gzip を展開できないため、展開済みであることを前提にする）。
//!    - `train-images-idx3-ubyte`（`16 + N*784` バイト。標準の N は 60000）
//!    - `train-labels-idx1-ubyte`（`8 + N` バイト）
//!    - `t10k-images-idx3-ubyte`（`16 + N*784` バイト。標準の N は 10000）
//!    - `t10k-labels-idx1-ubyte`（`8 + N` バイト）
//!
//! - IDX ディレクトリを渡さないときは入力 784 次元・10 クラスの MNIST と同じ形の**合成データ**を使う
//!   （実 MNIST ではなく、ネットワーク取得もしない）。
//! - IDX 入力のディレクトリは利用者が管理する信頼できるローカルのものを前提にする。
//!   通常ファイル以外は拒否するが、読み込み中の別プロセスによる差し替えは防がない。
//! - IDX は magic・次元・件数・長さを先に検証し、不正な入力は型付きエラー（`IdxError`）で
//!   非 0 終了にする。ファイル長にも上限を置き、巨大なヘッダによるメモリ枯渇を防ぐ。
//! - 学習後、モデルを保存先ディレクトリへ `save_model` し、`load_model` で復元したモデルの
//!   `predict` 出力が保存前と bit 一致することを確認する（#4341）。最大差を表示し、
//!   一致しなければ非 0 終了する。
//! - 保存先は `--save-dir <DIR>` で指定し、省略時はカレントディレクトリ直下の
//!   `mnist_mlp_model`（[`DEFAULT_SAVE_DIR`]）を使う。値の書き忘れ（`--save-dir --save-dir out` 等）で
//!   後続の引数を保存先にしないよう、`--` で始まる値は拒否する（その名前にするときは `./` を付ける）。保存先とその祖先は、IDX ディレクトリと
//!   同じく利用者が管理する信頼できるローカルのものを前提にする（他ユーザーが書き込める
//!   共有ディレクトリ〈`/tmp` 等〉やその配下は指定しない。既定値を使う場合は、そうした
//!   ディレクトリをカレントにして実行しない）。保存中の別プロセスによる差し替えは防がない。
//! - 保存先は**まだ存在しないパス**に限る。example は最終成分だけを `create_dir` で新規作成し
//!   （親ディレクトリは作らないので既存であること）、既に何かがある場合（空のディレクトリ・
//!   ファイル・シンボリックリンクを含む）はエラーで非 0 終了する。既存のファイルへは書かず、
//!   何も削除しない。学習前にも保存先の不在と親の存在を確かめて早く失敗させる。
//! - 保存したモデルは example 終了後も残す（後始末は利用者が行う）。同じ保存先での 2 回目の
//!   実行は保存先が既にあるため非 0 終了する。削除するか別の `--save-dir` を指定する。
//!   保存・読み込みが途中で失敗した場合も、作成した保存先が空または書きかけのまま残る。
//! - 使うのは `fandhe_ai`（facade）の公開面と std だけ。`bench_harness` は非公開クレートで
//!   facade の dev-dependency のため、公開パッケージに同梱される example からは使えない。
//!   乱数は facade 公開の `Generator::new(固定シード)` の `multinomial`／`normal` で作る
//!   （グローバル RNG を消費せず、学習用・評価用・クラスごとにシードを固定して決定的）。
//! - `FitConfig::shuffle(true)` はグローバル RNG（`fandhe_ai::manual_seed`）を消費するため、
//!   `main` の先頭で固定シードを設定し、再現性を保つ。

use fandhe_ai::compat::{
    FitConfig, Loss, Metrics, MetricsResult, Optimizer, Sequential, load_model, save_model,
};
use fandhe_ai::optim::AdamConfig;
use fandhe_ai::{AutodiffError, Generator, Tensor};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

type DynError = Box<dyn std::error::Error>;

const IMAGE_LEN: usize = 28 * 28;
const NUM_CLASSES: usize = 10;
const HIDDEN: usize = 128;
const EPOCHS: usize = 3;
const BATCH_SIZE: usize = 64;
const N_TRAIN: usize = 4096;
const N_TEST: usize = 1024;
const LR: f32 = 1e-3;
const NOISE_STD: f32 = 0.15;
const MIN_ACCURACY: f32 = 0.5;
const SEED_GLOBAL: u64 = 42;
const SEED_TRAIN: u64 = 0x4339_0001;
const SEED_TEST: u64 = 0x4339_0002;
/// `--save-dir` 省略時の保存先（カレントディレクトリ相対）。信頼できるディレクトリで実行する前提。
const DEFAULT_SAVE_DIR: &str = "mnist_mlp_model";

/// 画像 `[N, 784]` とクラスラベル `[N]` の組。
struct Dataset {
    x: Tensor<f32>,
    y: Tensor<i32>,
}

/// クラスごとに決定的な点灯画素パターン（プロトタイプ）を作る。
/// 点灯画素は `Generator::multinomial`（一様重み・復元抽出）で選ぶ。
fn class_prototype(class: usize) -> Result<Vec<f32>, DynError> {
    let mut proto = vec![0.2f32; IMAGE_LEN];
    let mut rng = Generator::new(0x9000 + class as u64);
    let weights = Tensor::new(vec![1.0f32; IMAGE_LEN], &[IMAGE_LEN])?;
    let lit = rng.multinomial(&weights, IMAGE_LEN / 6, true)?;
    for &idx in lit.host_slice().iter() {
        proto[idx as usize] = 0.6;
    }
    Ok(proto)
}

/// 合成 MNIST 形式データ `n` 件を生成する。ラベルは `i % 10` の巡回。
/// ノイズは `seed` 固定の `Generator::normal`（グローバル RNG は消費しない）。
fn synthetic_mnist(n: usize, seed: u64) -> Result<Dataset, DynError> {
    let protos = (0..NUM_CLASSES)
        .map(class_prototype)
        .collect::<Result<Vec<_>, _>>()?;
    let mut rng = Generator::new(seed);
    let noise = rng.normal(0.0, NOISE_STD, &[n * IMAGE_LEN])?;
    let noise = noise.host_slice();
    let mut data = Vec::with_capacity(n * IMAGE_LEN);
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let class = i % NUM_CLASSES;
        let row = &noise[i * IMAGE_LEN..(i + 1) * IMAGE_LEN];
        data.extend(
            protos[class]
                .iter()
                .zip(row)
                .map(|(&p, &e)| (p + e).clamp(0.0, 1.0)),
        );
        labels.push(class as i32);
    }
    Ok(Dataset {
        x: Tensor::new(data, &[n, IMAGE_LEN])?,
        y: Tensor::new(labels, &[n])?,
    })
}

// ---- IDX（MNIST 配布形式）読み込み（イシュー #4340） ----
// 外部ファイルを読むため、ヘッダ検証（magic → ndim → 次元 → 長さの厳密一致）を終えてから
// 確保・変換する。長さ計算は checked 演算で、不正入力でパニックしない。

const TRAIN_IMAGES: &str = "train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "train-labels-idx1-ubyte";
const TEST_IMAGES: &str = "t10k-images-idx3-ubyte";
const TEST_LABELS: &str = "t10k-labels-idx1-ubyte";
/// 画像件数の上限（標準 MNIST は最大 60000）。
const MAX_ITEMS: u64 = 100_000;
/// 画像ファイル（3 次元）のヘッダ長（magic 4 + 件数 4 + 行数 4 + 列数 4）。ヘッダ長の定義はここと
/// [`LABELS_HEADER_LEN`] だけで、期待長の計算・ヘッダ読み取り・上限の導出は [`idx_header_len`] 経由で使う。
const IMAGES_HEADER_LEN: u64 = 16;
/// ラベルファイル（1 次元）のヘッダ長（magic 4 + 件数 4）。
const LABELS_HEADER_LEN: u64 = 8;
/// ファイル長の上限。最大件数の画像ファイル長（ヘッダ + 件数 × 画素数）から導出する。
const MAX_FILE_BYTES: u64 = MAX_ITEMS * (IMAGE_LEN as u64) + IMAGES_HEADER_LEN;
const IDX_UBYTE: u8 = 0x08;
const IMAGE_SIDE: u32 = 28;

/// IDX 読み込みの型付きエラー。`run` で `DynError` へ載せ、`main` が `Display` を表示して非 0 終了にする。
/// パスを持たない検証エラーは、ファイルを読む境界（`load_idx_split`）で `InFile` に包んで対象を示す。
#[derive(Debug)]
enum IdxError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    NotRegularFile {
        path: PathBuf,
    },
    /// 固定名のエントリが symlink、または確認から open までに差し替わった。
    Symlink {
        path: PathBuf,
    },
    Gzipped,
    TooLarge {
        len: u64,
    },
    BadMagic {
        expected_ndim: u8,
        found: [u8; 4],
    },
    BadDims {
        rows: u32,
        cols: u32,
    },
    BadCount {
        count: u64,
    },
    LengthMismatch {
        expected: Option<u64>,
        actual: u64,
    },
    CountMismatch {
        images_path: PathBuf,
        labels_path: PathBuf,
        images: usize,
        labels: usize,
    },
    LabelOutOfRange {
        index: usize,
        value: u8,
    },
    /// パスを持たない検証エラーに、対象ファイルを付与したもの。
    InFile {
        path: PathBuf,
        source: Box<IdxError>,
    },
}

impl IdxError {
    /// パスを持たない検証エラーだけを `InFile` で包む。`Io`・`NotRegularFile`・`Symlink`・
    /// `CountMismatch` は既にパスを持つため二重にしない。
    fn in_file(self, path: &Path) -> Self {
        match self {
            Self::Io { .. }
            | Self::NotRegularFile { .. }
            | Self::Symlink { .. }
            | Self::CountMismatch { .. }
            | Self::InFile { .. } => self,
            other => Self::InFile {
                path: path.to_path_buf(),
                source: Box::new(other),
            },
        }
    }
}

impl fmt::Display for IdxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRegularFile { path } => write!(
                f,
                "IDX ファイル {} が通常ファイルでない（FIFO・デバイス等は受け付けない）",
                path.display()
            ),
            Self::Symlink { path } => write!(
                f,
                "IDX ファイル {} が symlink（または検査後に差し替えられた）ため拒否する",
                path.display()
            ),
            Self::Io { path, source } if source.kind() == std::io::ErrorKind::NotFound => write!(
                f,
                "IDX ファイル {} が見つからない（展開済みの 4 ファイルを置く）",
                path.display()
            ),
            Self::Io { path, source } => {
                write!(f, "IDX ファイル {} を読めない: {source}", path.display())
            }
            Self::Gzipped => write!(f, "gzip 圧縮のままである（gunzip で展開してから渡す）"),
            Self::TooLarge { len } => {
                write!(f, "ファイルが上限 {MAX_FILE_BYTES} バイトを超える（{len}）")
            }
            Self::BadMagic {
                expected_ndim,
                found,
            } => write!(
                f,
                "IDX の magic が不正（期待: 0 0 8 {expected_ndim}、実際: {found:?}）"
            ),
            Self::BadDims { rows, cols } => {
                write!(
                    f,
                    "画像サイズが {IMAGE_SIDE}x{IMAGE_SIDE} でない（{rows}x{cols}）"
                )
            }
            Self::BadCount { count } => {
                write!(f, "件数が不正（1..={MAX_ITEMS} の範囲外: {count}）")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "ファイル長がヘッダと一致しない（期待: {expected:?}、実際: {actual}）"
                )
            }
            Self::CountMismatch {
                images_path,
                labels_path,
                images,
                labels,
            } => write!(
                f,
                "画像件数 {images}（{}）とラベル件数 {labels}（{}）が一致しない",
                images_path.display(),
                labels_path.display()
            ),
            Self::InFile { path, source } => write!(f, "{}: {source}", path.display()),
            Self::LabelOutOfRange { index, value } => {
                write!(
                    f,
                    "ラベル {index} 件目の値 {value} が 0..={} の範囲外",
                    NUM_CLASSES - 1
                )
            }
        }
    }
}

impl std::error::Error for IdxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InFile { source, .. } => Some(source.as_ref()),
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

fn be_u32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// magic（先頭 4 バイト）を検証して件数を返す。gzip 先頭は専用エラーにする。
fn check_magic(bytes: &[u8], ndim: u8) -> Result<u64, IdxError> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return Err(IdxError::Gzipped);
    }
    let mut found = [0u8; 4];
    for (d, s) in found.iter_mut().zip(bytes) {
        *d = *s;
    }
    if bytes.len() < 4
        || found[0] != 0
        || found[1] != 0
        || found[2] != IDX_UBYTE
        || found[3] != ndim
    {
        return Err(IdxError::BadMagic {
            expected_ndim: ndim,
            found,
        });
    }
    let count = u64::from(be_u32(bytes, 4).ok_or(IdxError::LengthMismatch {
        expected: None,
        actual: bytes.len() as u64,
    })?);
    if count == 0 || count > MAX_ITEMS {
        return Err(IdxError::BadCount { count });
    }
    Ok(count)
}

/// IDX ヘッダの固定長（画像 [`IMAGES_HEADER_LEN`]・ラベル [`LABELS_HEADER_LEN`]）。ヘッダ長を引く唯一の関数。
fn idx_header_len(ndim: u8) -> u64 {
    if ndim == 3 {
        IMAGES_HEADER_LEN
    } else {
        LABELS_HEADER_LEN
    }
}

/// 検証済みの IDX ヘッダ。件数・本体長・期待ファイル長をここで一度だけ確定し、読み込み前の長さ照合・
/// 読み込み後の長さ照合・画像とラベルの件数照合が同じ値を使う（判定の分岐を防ぐ）。
struct IdxHeader {
    count: u64,
    /// ヘッダを除いた本体の長さ（`count * 1 件の長さ`）。
    body_len: u64,
    /// ヘッダ + 本体（= 期待ファイル長）。
    expected_len: u64,
}

/// ヘッダ（長さは [`idx_header_len`]）を検証して件数・本体長・期待ファイル長を返す。
/// magic・件数・次元の検証と、期待長の checked 演算による算出はここだけで行う。
/// `open_idx` が本体を読む前に 1 回だけ呼び、結果を `OpenedIdx` 経由で `IdxFile` に格納する。
/// `parse_idx_images`／`parse_idx_labels` はヘッダを再解析せず、その検証済みデータを変換する。
fn parse_idx_header(bytes: &[u8], ndim: u8) -> Result<IdxHeader, IdxError> {
    let count = check_magic(bytes, ndim)?;
    let short = || IdxError::LengthMismatch {
        expected: None,
        actual: bytes.len() as u64,
    };
    let item_len = if ndim == 3 {
        let rows = be_u32(bytes, 8).ok_or_else(short)?;
        let cols = be_u32(bytes, 12).ok_or_else(short)?;
        if rows != IMAGE_SIDE || cols != IMAGE_SIDE {
            return Err(IdxError::BadDims { rows, cols });
        }
        IMAGE_LEN as u64
    } else {
        1
    };
    let overflow = || IdxError::LengthMismatch {
        expected: None,
        actual: bytes.len() as u64,
    };
    let body_len = count.checked_mul(item_len).ok_or_else(overflow)?;
    let expected_len = body_len
        .checked_add(idx_header_len(ndim))
        .ok_or_else(overflow)?;
    Ok(IdxHeader {
        count,
        body_len,
        expected_len,
    })
}

/// 検証済みヘッダの本体長に一致した本体のバイト列（**ヘッダを含まない**）。変換関数はオフセットを
/// 持たず先頭から読むため、ヘッダ長の二重定義によるずれが起きない。件数は同じヘッダ由来の
/// `OpenedIdx::header` を使う。`OpenedIdx::read_body` だけが作る。
struct IdxFile {
    body: Vec<u8>,
}

/// 画像ファイル（3 次元）の画素を [0,1] へ正規化して変換する。長さは `open_idx`／`OpenedIdx::read_body` が検証済み。
fn parse_idx_images(file: &IdxFile) -> Vec<f32> {
    file.body.iter().map(|&p| f32::from(p) / 255.0).collect()
}

/// ラベルファイル（1 次元）を変換する。値は 0..=9 に限る。長さは `open_idx`／`OpenedIdx::read_body` が検証済み。
fn parse_idx_labels(file: &IdxFile) -> Result<Vec<i32>, IdxError> {
    file.body
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if usize::from(value) < NUM_CLASSES {
                Ok(i32::from(value))
            } else {
                Err(IdxError::LabelOutOfRange { index, value })
            }
        })
        .collect()
}

/// 固定名の IDX エントリを、symlink でない通常ファイルに限って開く（`libc` は使わず std だけで行う）。
///
/// - `symlink_metadata`（リンクをたどらない）で事前に種別を確かめ、symlink は `Symlink` で拒否する。
///   固定名のエントリがディレクトリ外のファイルを指す脱出を防ぐ。FIFO などで `open` が
///   書き手待ちになるのも、`open` の前の種別確認で避ける。
/// - unix では開いたハンドルの (dev, ino) を事前の `symlink_metadata` と突き合わせ、`open` が
///   返したハンドルが事前確認と別のファイルなら拒否する。`open` 自体がブロックする差し替え
///   （確認後に FIFO へ置き換える等）は防がない（`O_NONBLOCK` 等は `libc` が要り依存承認の対象外）。
///   ディレクトリは README が示す信頼済みの場所である前提で、この検査は多層防御に留まる。
///   非 unix では事前確認のみ（std に同等の識別子がないため）。
/// - 利用者が引数で渡したディレクトリ自体が symlink であることは拒否しない（利用者が明示した場所）。
///   拒否するのはその直下の固定名エントリだけである。
fn open_regular(path: &Path) -> Result<std::fs::File, IdxError> {
    let io = |source| IdxError::Io {
        path: path.to_path_buf(),
        source,
    };
    let pre = std::fs::symlink_metadata(path).map_err(io)?;
    if pre.file_type().is_symlink() {
        return Err(IdxError::Symlink {
            path: path.to_path_buf(),
        });
    }
    if !pre.is_file() {
        return Err(IdxError::NotRegularFile {
            path: path.to_path_buf(),
        });
    }
    let file = std::fs::File::open(path).map_err(io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let post = file.metadata().map_err(io)?;
        if post.dev() != pre.dev() || post.ino() != pre.ino() {
            return Err(IdxError::Symlink {
                path: path.to_path_buf(),
            });
        }
    }
    Ok(file)
}

/// ヘッダとファイル長の検証を終え、本体（ペイロード）をまだ読んでいない IDX ファイル。
/// 同じ open 済みハンドルで本体を読むため、検証後の差し替えを受けない。
struct OpenedIdx {
    file: std::fs::File,
    header: IdxHeader,
    path: PathBuf,
}

/// IDX ファイルを開き、固定長ヘッダを `parse_idx_header` で検証して実ファイル長との一致まで確かめる。
/// 本体は読まない。呼び出し側（`load_idx_split`）は件数照合など安く判定できる拒否を済ませてから
/// `OpenedIdx::read_body` で本体を読む（不正な巨大ファイルを先読みしない）。
/// 通常ファイルだけを受け付け、固定名の symlink は拒否する（`open_regular`）。
/// 検証エラーにパスは付けない（`load_idx_split` が `InFile` で付与する）。
fn open_idx(path: &Path, ndim: u8) -> Result<OpenedIdx, IdxError> {
    let io = |source| IdxError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = open_regular(path)?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(IdxError::NotRegularFile {
            path: path.to_path_buf(),
        });
    }
    let len = meta.len();
    if len > MAX_FILE_BYTES {
        return Err(IdxError::TooLarge { len });
    }
    let mut file = file;
    let mut head = Vec::new();
    (&mut file)
        .take(idx_header_len(ndim))
        .read_to_end(&mut head)
        .map_err(io)?;
    let header = parse_idx_header(&head, ndim)?;
    if header.expected_len != len {
        return Err(IdxError::LengthMismatch {
            expected: Some(header.expected_len),
            actual: len,
        });
    }
    Ok(OpenedIdx {
        file,
        header,
        path: path.to_path_buf(),
    })
}

impl OpenedIdx {
    /// 本体を読んで `IdxFile`（ヘッダを含まない本体だけ）にする。
    fn read_body(self) -> Result<IdxFile, IdxError> {
        let Self { file, header, path } = self;
        let io = |source| IdxError::Io {
            path: path.clone(),
            source,
        };
        let body_len = header.body_len;
        // ヘッダは検証済みで、ハンドルの位置はその直後にある。読み取り中に伸びても本体長 + 1 で
        // 止め、超過を余分な末尾データとして拒否する。
        let mut body = Vec::new();
        file.take(body_len + 1).read_to_end(&mut body).map_err(io)?;
        if body.len() as u64 != body_len {
            // 表示は従来どおりファイル全体長（ヘッダ長は期待長との差で求める）。
            let header_len = header.expected_len - body_len;
            return Err(IdxError::LengthMismatch {
                expected: Some(header.expected_len),
                actual: header_len + body.len() as u64,
            });
        }
        Ok(IdxFile { body })
    }
}

/// `open_idx` と `read_body` を続けて行う（本体を読む前に追加の拒否が要らない小さなファイル用）。
fn read_idx_file(path: &Path, ndim: u8) -> Result<IdxFile, IdxError> {
    open_idx(path, ndim)?.read_body()
}

/// 画像・ラベルの 1 組を読み、件数一致を検査して `Dataset` にする。ファイルを読む境界として、
/// 検証エラーへ対象パスを付与する。ラベル（小さい）を先に読み、画像は本体を読む前のヘッダ段階で
/// 件数を照合してから本体を読む（不一致なら最大約 75 MiB の読み込みと f32 展開へ進まない）。
fn load_idx_split(dir: &Path, images: &str, labels: &str) -> Result<Dataset, DynError> {
    let labels_path = dir.join(labels);
    let images_path = dir.join(images);
    let y = parse_idx_labels(&read_idx_file(&labels_path, 1).map_err(|e| e.in_file(&labels_path))?)
        .map_err(|e| e.in_file(&labels_path))?;
    let opened = open_idx(&images_path, 3).map_err(|e| e.in_file(&images_path))?;
    let n = opened.header.count as usize;
    if y.len() != n {
        return Err(IdxError::CountMismatch {
            images_path,
            labels_path,
            images: n,
            labels: y.len(),
        }
        .into());
    }
    let image_file = opened.read_body().map_err(|e| e.in_file(&images_path))?;
    let data = parse_idx_images(&image_file);
    Ok(Dataset {
        x: Tensor::new(data, &[n, IMAGE_LEN])?,
        y: Tensor::new(y, &[n])?,
    })
}

/// `dir` 直下の固定名 4 ファイルから `(train, test)` を読む。
fn load_idx_mnist(dir: &Path) -> Result<(Dataset, Dataset), DynError> {
    Ok((
        load_idx_split(dir, TRAIN_IMAGES, TRAIN_LABELS)?,
        load_idx_split(dir, TEST_IMAGES, TEST_LABELS)?,
    ))
}

/// データの取得元。
#[derive(Debug, PartialEq)]
enum DataSource {
    Synthetic,
    Idx(PathBuf),
}

/// コマンドライン引数の解析結果。
#[derive(Debug, PartialEq)]
struct Args {
    source: DataSource,
    /// 保存先。まだ存在しないパスであること（[`create_save_dir`] が新規作成する）。
    save_dir: PathBuf,
}

/// 保存先を指定するオプション名。値は次の引数で受け取る（`--save-dir=DIR` 形式は受け付けない）。
const SAVE_DIR_FLAG: &str = "--save-dir";

/// `--save-dir <DIR>` を取り除いた残り（位置引数）が 0 個なら合成データ、1 個なら IDX ディレクトリ、
/// 2 個以上はエラー。`--save-dir` は 1 回まで・値は空文字列不可で、省略時は [`DEFAULT_SAVE_DIR`]。
/// 値が `--` で始まる場合（`--save-dir --save-dir out` のような値の書き忘れ）も拒否し、後続の
/// オプションを保存先として消費しない。`--` で始まる名前を保存先にするときは `./` を付ける。
fn parse_args(args: impl Iterator<Item = std::ffi::OsString>) -> Result<Args, DynError> {
    // UTF-8 でない引数でもパニックしないよう OsString のまま扱う。
    let mut args = args;
    let mut positional: Vec<std::ffi::OsString> = Vec::new();
    let mut save_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        if arg == SAVE_DIR_FLAG {
            let Some(value) = args.next() else {
                return Err(format!("{SAVE_DIR_FLAG} の後に保存先ディレクトリを指定する").into());
            };
            if save_dir.is_some() {
                return Err(format!("{SAVE_DIR_FLAG} は 1 回まで").into());
            }
            // 値の位置にオプション（`--save-dir`・`--save-dir=...` 等）が来たら値の書き忘れとみなす。
            // 受理すると後続の引数が位置引数へずれ、意図しない名前で保存しうるため拒否する。
            if starts_with_double_dash(&value) {
                return Err(format!(
                    "{SAVE_DIR_FLAG} の値 {value:?} が `--` で始まる（値の書き忘れとみなす。その名前を保存先にするときは `./` を付けて指定する）"
                )
                .into());
            }
            // 空のパスは保存先として意味をなさない（カレント配下は `./名前` で指定する）。
            if value.is_empty() {
                return Err(format!(
                    "{SAVE_DIR_FLAG} の値が空文字列（カレント配下は `./名前` で指定する）"
                )
                .into());
            }
            save_dir = Some(PathBuf::from(value));
        } else if arg
            .as_encoded_bytes()
            .starts_with(format!("{SAVE_DIR_FLAG}=").as_bytes())
        {
            // 黙って IDX ディレクトリ扱いにしないよう明示的に拒否する。
            return Err(format!(
                "{SAVE_DIR_FLAG}=DIR 形式は受け付けない（`{SAVE_DIR_FLAG} DIR` と分けて書く）"
            )
            .into());
        } else {
            positional.push(arg);
        }
    }
    let source = match positional.len() {
        0 => DataSource::Synthetic,
        1 => {
            let dir = positional.remove(0);
            // 空のパスは `dir.join(固定名)` が相対パスになり、意図しないカレントのデータを読み得る。
            if dir.is_empty() {
                return Err(
                    "IDX ディレクトリが空文字列（カレントディレクトリは `.` で指定する）".into(),
                );
            }
            DataSource::Idx(PathBuf::from(dir))
        }
        _ => {
            return Err(format!("引数は IDX ディレクトリ 1 個まで（指定: {positional:?}）").into());
        }
    };
    Ok(Args {
        source,
        save_dir: save_dir.unwrap_or_else(|| PathBuf::from(DEFAULT_SAVE_DIR)),
    })
}

/// 引数が `--` で始まるか（UTF-8 でない引数もバイト列のまま判定する）。
fn starts_with_double_dash(arg: &std::ffi::OsStr) -> bool {
    arg.as_encoded_bytes().starts_with(b"--")
}

/// 保存先が既にある（空のディレクトリ・ファイル・シンボリックリンク〈リンク切れを含む〉）ときのエラー。
fn save_dir_exists_error(dir: &Path) -> DynError {
    format!(
        "保存先 {} が既に存在する（既存のファイルへは書かず削除もしない。別の {SAVE_DIR_FLAG} を指定するか、自分で削除してから再実行する）",
        dir.display()
    )
    .into()
}

/// 学習前に保存先がまだ存在しないこと・親ディレクトリがあることを確かめ、時間のかかる学習の後で
/// 失敗するのを避ける。
///
/// 使い勝手のための事前確認で、正の判定は [`create_save_dir`] の排他作成が行う。
/// `Path::exists` はリンク切れのシンボリックリンクを「ない」と見なすため、`symlink_metadata` を使う。
fn check_save_dir_absent(dir: &Path) -> Result<(), DynError> {
    match std::fs::symlink_metadata(dir) {
        Ok(_) => Err(save_dir_exists_error(dir)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // 親は作らないため、親がディレクトリとして既にあることも学習前に確かめる。
            let parent = save_dir_parent(dir);
            if parent.is_dir() {
                Ok(())
            } else {
                Err(format!(
                    "保存先 {} の親ディレクトリ {} がない（親は作らないので既存であること）",
                    dir.display(),
                    parent.display()
                )
                .into())
            }
        }
        Err(e) => Err(format!("保存先 {} を確認できない: {e}", dir.display()).into()),
    }
}

/// 保存先の親ディレクトリ（`create_dir` が成功するために既存であるべき場所）を返す純関数。
///
/// `Path::parent` は相対の 1 成分（`model`）では空パスを返すため、カレントディレクトリ（`.`）として扱う。
/// ルート（`None`）は存在確認の時点で既存として拒否されるため、ここでは同じく `.` を返すだけにする。
/// ファイルシステムには触れない。
fn save_dir_parent(dir: &Path) -> &Path {
    match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// 保存先の最終成分だけを `create_dir` で新規作成する（親は作らない）。
///
/// `create_dir` は既存のエントリ（シンボリックリンクを含む）があれば `AlreadyExists` で失敗するため、
/// 既存の中身へ書き込む経路を持たない。作ったディレクトリは example 終了後も残す。
fn create_save_dir(dir: &Path) -> Result<(), DynError> {
    match std::fs::create_dir(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(save_dir_exists_error(dir)),
        Err(e) => Err(format!(
            "保存先 {} を作成できない（親ディレクトリは既存であること）: {e}",
            dir.display()
        )
        .into()),
    }
}

/// 保存前後の `predict` 出力の比較結果。
struct RoundTripDiff {
    max_abs_diff: f32,
    bit_mismatches: usize,
    len: usize,
}

/// 2 つの出力を比較する。shape・要素数が違えば Err。最大差は NaN を飲み込まず NaN として残す。
fn compare_outputs(before: &Tensor<f32>, after: &Tensor<f32>) -> Result<RoundTripDiff, DynError> {
    if before.shape() != after.shape() {
        return Err(format!(
            "出力の shape が一致しない（保存前 {:?}, 復元後 {:?}）",
            before.shape(),
            after.shape()
        )
        .into());
    }
    let (b, a) = (before.host_slice(), after.host_slice());
    if b.len() != a.len() {
        return Err(format!("出力の要素数が一致しない（{} vs {}）", b.len(), a.len()).into());
    }
    let mut max_abs_diff = 0.0f32;
    let mut bit_mismatches = 0usize;
    for (&x, &y) in b.iter().zip(a.iter()) {
        if x.to_bits() != y.to_bits() {
            bit_mismatches += 1;
        }
        let d = (x - y).abs();
        if d.is_nan() || max_abs_diff.is_nan() {
            max_abs_diff = f32::NAN;
        } else if d > max_abs_diff {
            max_abs_diff = d;
        }
    }
    Ok(RoundTripDiff {
        max_abs_diff,
        bit_mismatches,
        len: b.len(),
    })
}

/// 往復の合否判定（fail-closed）。bit 不一致 0 かつ最大差が有限の 0 のときだけ合格。
/// `+0.0` と `-0.0` のように差が 0 でも bit が違えば不合格、NaN も不合格にする。
fn check_round_trip(d: &RoundTripDiff) -> Result<(), DynError> {
    if d.bit_mismatches == 0 && d.max_abs_diff.is_finite() && d.max_abs_diff == 0.0 {
        Ok(())
    } else {
        Err(format!(
            "save_model → load_model で predict 出力が一致しない（最大差 {:e}, bit 不一致 {}/{} 要素）",
            d.max_abs_diff, d.bit_mismatches, d.len
        )
        .into())
    }
}

/// `dir` を新規作成して `save_model` → `load_model` し、復元後のモデルの `predict(x)` を
/// 保存前の出力 `before` と比較する。
///
/// `run` と単体テストから呼ばれる。`before` は保存する `model` で同じ入力 `x` を `predict` した
/// 結果を渡す（`run` は `train_and_report` が正解率の計算で得た予測〈[`Report::test_logits`]〉を
/// 再利用し、推論を重ねない）。追加の推論は復元後の 1 回だけ。
/// `dir` が既にあれば何も書かずに Err を返す。
/// 保存したファイルは削除しない（失敗時も、作成した `dir` は空または書きかけのまま残る）。
fn save_and_verify(
    model: &Sequential,
    x: &Tensor<f32>,
    before: &Tensor<f32>,
    dir: &Path,
) -> Result<RoundTripDiff, DynError> {
    create_save_dir(dir)?;
    save_model(model, dir)?;
    let loaded = load_model(dir)?;
    let after = loaded.predict(x)?;
    compare_outputs(before, &after)
}

/// 784→128→10 の MLP を組んで Adam + CrossEntropy で compile する。
fn build_model() -> Result<Sequential, AutodiffError> {
    let mut model = Sequential::new()
        .add_linear(IMAGE_LEN, HIDDEN, 1)?
        .add_relu()
        .add_linear(HIDDEN, NUM_CLASSES, 2)?;
    model.compile(
        Optimizer::Adam(AdamConfig {
            lr: LR,
            ..AdamConfig::default()
        }),
        Loss::CrossEntropy,
    )?;
    Ok(model)
}

/// 学習結果（epoch ごとの学習 loss と test 指標）。
struct Report {
    epoch_loss: Vec<f32>,
    test_loss: f32,
    test_acc: f32,
    /// 学習後のモデルで評価用入力を `predict` した出力。正解率の計算に使い、
    /// 保存・復元の比較（[`save_and_verify`]）でも保存前の基準として再利用する。
    test_logits: Tensor<f32>,
}

/// `fit` → `evaluate` → `predict` を実行し、結果を標準出力へ表示する。
fn train_and_report(
    model: &mut Sequential,
    train: &Dataset,
    test: &Dataset,
) -> Result<Report, DynError> {
    let history = model.fit(
        &train.x,
        &train.y,
        FitConfig::new(EPOCHS, BATCH_SIZE).shuffle(true),
    )?;
    for (i, loss) in history.loss.iter().enumerate() {
        println!("epoch {}/{}: loss = {loss:.4}", i + 1, EPOCHS);
    }
    let test_loss = model.evaluate(&test.x, &test.y, BATCH_SIZE)?;
    let logits = model.predict(&test.x)?;
    let metrics = MetricsResult::compute(&[Metrics::Accuracy], &logits, &test.y)?;
    let test_acc = metrics.accuracy.ok_or("accuracy が計算されなかった")?;
    println!("test loss = {test_loss:.4}, test accuracy = {test_acc:.4}");
    Ok(Report {
        epoch_loss: history.loss,
        test_loss,
        test_acc,
        test_logits: logits,
    })
}

/// 健全性検査。失敗すると非 0 終了にする。
fn check_result(r: &Report) -> Result<(), DynError> {
    let (Some(&first), Some(&last)) = (r.epoch_loss.first(), r.epoch_loss.last()) else {
        return Err("学習履歴（history）が空である".into());
    };
    if !r.epoch_loss.iter().all(|l| l.is_finite()) || !r.test_loss.is_finite() {
        return Err("loss が有限でない".into());
    }
    if !r.test_acc.is_finite() {
        return Err("accuracy が有限でない".into());
    }
    if last.partial_cmp(&first) != Some(std::cmp::Ordering::Less) {
        return Err(format!("loss が減少していない（初回 {first}, 最終 {last}）").into());
    }
    if r.test_acc.partial_cmp(&MIN_ACCURACY) != Some(std::cmp::Ordering::Greater) {
        return Err(format!("test accuracy {} が下限 {MIN_ACCURACY} 以下", r.test_acc).into());
    }
    Ok(())
}

/// 失敗は `Display`（`IdxError` の gunzip 案内等）を標準エラーへ出し、終了コード 1 にする。
/// `Result` を返す `main` は `Debug` 形式で出すため、利用者向けメッセージが届かない。
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("エラー: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// `save_model` → `load_model` の往復に対応する環境か。`load_model` の対応条件
/// （`fs_guard::open_leaf_no_follow` の cfg。Linux x86_64／aarch64・macOS）と同じ条件を `cfg!` で写す。
/// 実際の `load_model` の挙動との一致は回帰テスト（`probe_load_model_supported`）が検証する。
/// `cfg!` なので非対応ターゲットでも両分岐がコンパイルされる。facade に対応可否を返す公開関数が
/// ないため example 側で持つ。`run` が [`check_round_trip_supported`] へ渡す。
const ROUND_TRIP_SUPPORTED: bool = cfg!(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
));

/// 往復に対応しない環境では Err を返す。`run_with` の最初に呼び、データ読み込み・学習・
/// 保存先の作成より前に終了させる（学習の後に失敗して空ディレクトリや片側だけのファイルを残さない）。
fn check_round_trip_supported(supported: bool) -> Result<(), DynError> {
    if supported {
        Ok(())
    } else {
        Err("この環境は save_model／load_model の往復に対応していない（対応: Linux x86_64／aarch64 と macOS）。\
             データの読み込み・学習・保存先の作成をせずに終了する"
            .into())
    }
}

/// データ取得元から `(train, test, 表示名)` を作る。`run_with` からだけ呼ばれる。
fn load_datasets(source: &DataSource) -> Result<(Dataset, Dataset, &'static str), DynError> {
    match source {
        DataSource::Synthetic => Ok((
            synthetic_mnist(N_TRAIN, SEED_TRAIN)?,
            synthetic_mnist(N_TEST, SEED_TEST)?,
            "合成 MNIST 形式データ",
        )),
        DataSource::Idx(dir) => {
            let (train, test) = load_idx_mnist(dir)?;
            Ok((train, test, "MNIST（IDX）"))
        }
    }
}

/// `run_with` の成功結果。`run` は完了表示に使い、テストは実データ経路を通ったことの判別に使う。
struct RunOutcome {
    kind: &'static str,
    n_train: usize,
    n_test: usize,
    report: Report,
    diff: RoundTripDiff,
}

/// 引数列の解析から `run_with` までを 1 つにつなぐ入口。`run` と回帰テストの両方がここを通るので、
/// `run` が位置引数を落とす・解析後にデータ選択が変わるといった配線の回帰をテストが検出できる。
fn run_from_args(
    args: impl Iterator<Item = std::ffi::OsString>,
    round_trip_supported: bool,
) -> Result<RunOutcome, DynError> {
    let args = parse_args(args)?;
    run_with(&args, round_trip_supported)
}

fn run() -> Result<(), DynError> {
    let o = run_from_args(std::env::args_os().skip(1), ROUND_TRIP_SUPPORTED)?;
    println!(
        "完了: {}（train={}, test={}）test accuracy = {:.4}, 往復の bit 不一致 {}",
        o.kind, o.n_train, o.n_test, o.report.test_acc, o.diff.bit_mismatches
    );
    Ok(())
}

/// 引数解析後の本体。[`run_from_args`] から呼ばれる。`round_trip_supported` はテストで非対応環境を
/// 再現するために注入する（本番は [`ROUND_TRIP_SUPPORTED`]）。
fn run_with(args: &Args, round_trip_supported: bool) -> Result<RunOutcome, DynError> {
    check_round_trip_supported(round_trip_supported)?;
    check_save_dir_absent(&args.save_dir)?;
    println!("保存先: {}", args.save_dir.display());
    fandhe_ai::manual_seed(SEED_GLOBAL);
    let (train, test, kind) = load_datasets(&args.source)?;
    let (n_train, n_test) = (train.x.shape()[0], test.x.shape()[0]);
    println!("== MLP 784→{HIDDEN}→10 / {kind}（train={n_train}, test={n_test}） ==");
    let mut model = build_model()?;
    let report = train_and_report(&mut model, &train, &test)?;
    check_result(&report)?;
    let diff = save_and_verify(&model, &test.x, &report.test_logits, &args.save_dir)?;
    println!(
        "save_model → load_model: predict 出力の最大差 = {:e}（bit 不一致 {}/{} 要素。保存先 {} は残す）",
        diff.max_abs_diff,
        diff.bit_mismatches,
        diff.len,
        args.save_dir.display()
    );
    check_round_trip(&diff)?;
    Ok(RunOutcome {
        kind,
        n_train,
        n_test,
        report,
        diff,
    })
}

#[cfg(test)]
#[path = "../tests/common/temp_dir.rs"]
mod temp_dir;

#[cfg(test)]
mod tests {
    use super::temp_dir::TempDirGuard;
    use super::*;

    /// `fandhe_ai::manual_seed` はプロセス全体で 1 つのグローバル RNG を使い、`fit` の shuffle が
    /// 消費する。学習するテストを並列に走らせると消費順が混ざって結果が非決定的になるため直列化する。
    static TRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn synthetic_is_deterministic_and_shaped() {
        let a = synthetic_mnist(20, 1).unwrap();
        let b = synthetic_mnist(20, 1).unwrap();
        assert_eq!(a.x.shape(), [20, IMAGE_LEN]);
        assert_eq!(a.y.shape(), [20]);
        let xa = a.x.as_slice().expect("画素スライスを取得できること");
        let xb = b.x.as_slice().expect("画素スライスを取得できること");
        assert_eq!(xa, xb);
        // 値域だけでなく 10 クラスの巡回（i % NUM_CLASSES）そのものを検証する。
        // 単一クラスへ退化したデータでも精度 1.0 になる回帰を防ぐ。
        let expected: Vec<i32> = (0..20).map(|i| (i % NUM_CLASSES) as i32).collect();
        assert_eq!(a.y.as_slice().unwrap(), expected.as_slice());
    }

    /// 固定シードの合成データで compile→fit→evaluate→predict を通し、`check_result` で検証する。
    #[test]
    fn train_and_report_passes_check_result() {
        let _guard = TRAIN_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        fandhe_ai::manual_seed(SEED_GLOBAL);
        let train = synthetic_mnist(N_TRAIN, SEED_TRAIN).unwrap();
        let test = synthetic_mnist(N_TEST, SEED_TEST).unwrap();
        // 評価入力が学習入力の先頭 N_TEST 件と一致しない（別シードで生成された）ことを、
        // 実際に生成したデータで確認する。クラス原型とラベル順は共通のため入力でのみ区別できる。
        let train_x = train.x.as_slice().expect("画素スライスを取得できること");
        let test_x = test.x.as_slice().expect("画素スライスを取得できること");
        assert_ne!(&train_x[..test_x.len()], test_x);
        let mut model = build_model().unwrap();
        let report = train_and_report(&mut model, &train, &test).unwrap();
        assert_eq!(report.epoch_loss.len(), EPOCHS);
        check_result(&report).unwrap();
        // fit 後のモデルで保存・復元の往復を検証する（学習の重複を避ける）。保存先はテストが
        // 作った一時ディレクトリ配下の未作成の子パスで、ガードの drop で片付く。
        #[cfg(any(
            all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ),
            target_os = "macos"
        ))]
        {
            let tmp = TempDirGuard::new("mnist-save-roundtrip");
            let dir = tmp.path().join("model");
            let diff = save_and_verify(&model, &test.x, &report.test_logits, &dir).unwrap();
            assert_eq!(diff.bit_mismatches, 0);
            assert_eq!(diff.max_abs_diff, 0.0);
            assert_eq!(diff.len, N_TEST * NUM_CLASSES);
            check_round_trip(&diff).unwrap();
            assert!(dir.join("manifest.json").is_file());
            // 同じ保存先への 2 回目は既存として拒否し、保存済みの manifest を変えない。
            let before = std::fs::read(dir.join("manifest.json")).unwrap();
            assert!(save_and_verify(&model, &test.x, &report.test_logits, &dir).is_err());
            assert_eq!(std::fs::read(dir.join("manifest.json")).unwrap(), before);
        }
    }

    #[test]
    fn parse_args_variants() {
        use std::ffi::OsString;
        let source = |v: Vec<OsString>| parse_args(v.into_iter()).map(|a| a.source);
        assert_eq!(source(vec![]).unwrap(), DataSource::Synthetic);
        assert_eq!(
            source(vec![OsString::from("d")]).unwrap(),
            DataSource::Idx(PathBuf::from("d"))
        );
        assert!(source(vec![OsString::from("a"), OsString::from("b")]).is_err());
        // 空文字列は拒否し、`.` は受け付ける。
        let e = source(vec![OsString::new()]).unwrap_err();
        assert!(e.to_string().contains('.'));
        assert_eq!(
            source(vec![OsString::from(".")]).unwrap(),
            DataSource::Idx(PathBuf::from("."))
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad = OsString::from_vec(vec![0xff, 0xfe]);
            assert!(matches!(source(vec![bad]).unwrap(), DataSource::Idx(_)));
        }
    }

    #[test]
    fn parse_args_save_dir() {
        use std::ffi::OsString;
        let parse = |v: &[&str]| parse_args(v.iter().map(OsString::from));
        // 省略時は既定の保存先。
        assert_eq!(
            parse(&[]).unwrap(),
            Args {
                source: DataSource::Synthetic,
                save_dir: PathBuf::from(DEFAULT_SAVE_DIR),
            }
        );
        // 位置引数の前後どちらに置いても同じ。
        let want = Args {
            source: DataSource::Idx(PathBuf::from("idx")),
            save_dir: PathBuf::from("out"),
        };
        assert_eq!(parse(&["--save-dir", "out", "idx"]).unwrap(), want);
        assert_eq!(parse(&["idx", "--save-dir", "out"]).unwrap(), want);
        assert_eq!(
            parse(&["--save-dir", "out"]).unwrap().source,
            DataSource::Synthetic
        );
        // 値なし・空文字列・重複・`=` 形式は拒否する。
        assert!(parse(&["--save-dir"]).is_err());
        let e = parse(&["--save-dir", ""]).unwrap_err();
        assert!(e.to_string().contains("./"));
        assert!(parse(&["--save-dir", "a", "--save-dir", "b"]).is_err());
        assert!(parse(&["--save-dir=out"]).is_err());
        // 値の位置にオプションが来たら値の書き忘れとして拒否し、後続を位置引数へずらさない。
        let e = parse(&["--save-dir", "--save-dir", "out"]).unwrap_err();
        assert!(e.to_string().contains("./"));
        assert!(parse(&["--save-dir", "--save-dir=out"]).is_err());
        assert!(parse(&["--save-dir", "--other", "idx"]).is_err());
        assert!(parse(&["idx", "--save-dir", "--save-dir"]).is_err());
        // `./` を付ければ `--` で始まる名前も保存先にできる。
        assert_eq!(
            parse(&["--save-dir", "./--save-dir"]).unwrap().save_dir,
            PathBuf::from("./--save-dir")
        );
        // `-` 1 個で始まる名前は受け付ける。
        assert_eq!(
            parse(&["--save-dir", "-out"]).unwrap().save_dir,
            PathBuf::from("-out")
        );
        // `--save-dir` を除いた位置引数が 2 個以上なら従来どおり拒否する。
        assert!(parse(&["a", "b", "--save-dir", "out"]).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad = OsString::from_vec(vec![0xff, 0xfe]);
            let a = parse_args([OsString::from("--save-dir"), bad.clone()].into_iter()).unwrap();
            assert_eq!(a.save_dir, PathBuf::from(bad));
            // UTF-8 でない値・引数でも `--` 始まりと `--save-dir=` 形式を拒否する。
            let dash_bad = OsString::from_vec(b"--\xff".to_vec());
            assert!(parse_args([OsString::from("--save-dir"), dash_bad].into_iter()).is_err());
            let eq_bad = OsString::from_vec(b"--save-dir=\xff".to_vec());
            assert!(parse_args([eq_bad].into_iter()).is_err());
        }
    }

    /// 既存の空ディレクトリは拒否し、作成も書き込みもしない（環境に依らず実行できる）。
    #[test]
    fn save_dir_rejects_existing_empty_dir() {
        let tmp = TempDirGuard::new("mnist-save-existing-empty");
        let dir = tmp.path().join("model");
        std::fs::create_dir(&dir).unwrap();
        assert!(check_save_dir_absent(&dir).is_err());
        let model = build_model().unwrap();
        let x = synthetic_mnist(4, 1).unwrap().x;
        let before = model.predict(&x).unwrap();
        let e = save_and_verify(&model, &x, &before, &dir).err().unwrap();
        assert!(e.to_string().contains("既に存在する"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    }

    /// 中身のある既存ディレクトリは拒否し、既存ファイルの項目数・バイト列を変えない。
    #[test]
    fn save_dir_rejects_existing_nonempty_dir() {
        let tmp = TempDirGuard::new("mnist-save-existing-nonempty");
        let dir = tmp.path().join("model");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("manifest.json"), b"keep").unwrap();
        let model = build_model().unwrap();
        let x = synthetic_mnist(4, 1).unwrap().x;
        let before = model.predict(&x).unwrap();
        assert!(check_save_dir_absent(&dir).is_err());
        assert!(save_and_verify(&model, &x, &before, &dir).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(std::fs::read(dir.join("manifest.json")).unwrap(), b"keep");
        // 既存の通常ファイルを保存先にした場合も拒否し、中身を変えない。
        let file = tmp.path().join("file");
        std::fs::write(&file, b"data").unwrap();
        assert!(check_save_dir_absent(&file).is_err());
        assert!(save_and_verify(&model, &x, &before, &file).is_err());
        assert_eq!(std::fs::read(&file).unwrap(), b"data");
    }

    /// 既存ディレクトリへのシンボリックリンク・リンク切れのリンクも拒否し、リンク先に何も作らない。
    #[cfg(unix)]
    #[test]
    fn save_dir_rejects_symlink() {
        let tmp = TempDirGuard::new("mnist-save-symlink");
        let target = tmp.path().join("target");
        std::fs::create_dir(&target).unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let model = build_model().unwrap();
        let x = synthetic_mnist(4, 1).unwrap().x;
        let before = model.predict(&x).unwrap();
        assert!(check_save_dir_absent(&link).is_err());
        assert!(save_and_verify(&model, &x, &before, &link).is_err());
        assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
        let dangling = tmp.path().join("dangling");
        let missing = tmp.path().join("missing");
        std::os::unix::fs::symlink(&missing, &dangling).unwrap();
        assert!(check_save_dir_absent(&dangling).is_err());
        assert!(save_and_verify(&model, &x, &before, &dangling).is_err());
        assert!(std::fs::symlink_metadata(&missing).is_err());
    }

    /// 親ディレクトリは作らない（親がなければエラーで、何も作られない）。
    #[test]
    fn save_dir_does_not_create_parents() {
        let tmp = TempDirGuard::new("mnist-save-no-parent");
        let dir = tmp.path().join("missing-parent").join("model");
        assert!(check_save_dir_absent(&dir).is_err());
        assert!(create_save_dir(&dir).is_err());
        assert!(!tmp.path().join("missing-parent").exists());
        // 親がある未作成のパスは事前確認を通る（テストが作った一時ディレクトリ配下の絶対パス）。
        assert!(check_save_dir_absent(&tmp.path().join("model")).is_ok());
    }

    /// 親の解決はファイルシステムにもカレントディレクトリにも依存しない純関数で確かめる。
    #[test]
    fn save_dir_parent_resolves_relative_and_absolute() {
        assert_eq!(save_dir_parent(Path::new("model")), Path::new("."));
        assert_eq!(save_dir_parent(Path::new("./model")), Path::new("."));
        assert_eq!(save_dir_parent(Path::new("a/model")), Path::new("a"));
        assert_eq!(save_dir_parent(Path::new("/a/model")), Path::new("/a"));
        assert_eq!(save_dir_parent(Path::new("/")), Path::new("."));
    }

    #[test]
    fn compare_outputs_detects_mismatch() {
        let t = |v: Vec<f32>, s: &[usize]| Tensor::new(v, s).unwrap();
        let base = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let same = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        check_round_trip(&compare_outputs(&base, &same).unwrap()).unwrap();
        let one = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5], &[2, 3]);
        let d = compare_outputs(&base, &one).unwrap();
        assert!(d.max_abs_diff > 0.0);
        assert!(check_round_trip(&d).is_err());
        let nan = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, f32::NAN], &[2, 3]);
        assert!(check_round_trip(&compare_outputs(&base, &nan).unwrap()).is_err());
        let pz = t(vec![0.0], &[1]);
        let nz = t(vec![-0.0], &[1]);
        let d = compare_outputs(&pz, &nz).unwrap();
        assert_eq!(d.max_abs_diff, 0.0);
        assert_eq!(d.bit_mismatches, 1);
        assert!(check_round_trip(&d).is_err());
        let other = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        assert!(compare_outputs(&base, &other).is_err());
    }

    /// `InFile` の内側の検証エラーを取り出す（variant の検査意図を保つ）。
    fn inner(e: &DynError) -> Option<&IdxError> {
        match e.downcast_ref::<IdxError>()? {
            IdxError::InFile { source, .. } => Some(source.as_ref()),
            other => Some(other),
        }
    }

    /// `read_idx_file` と同じ手順（ヘッダ検証 → 実長照合）で `IdxFile` を作る。
    fn idx_file(bytes: &[u8], ndim: u8) -> Result<IdxFile, IdxError> {
        let header = parse_idx_header(bytes, ndim)?;
        let actual = bytes.len() as u64;
        if header.expected_len != actual {
            return Err(IdxError::LengthMismatch {
                expected: Some(header.expected_len),
                actual,
            });
        }
        Ok(IdxFile {
            body: bytes[idx_header_len(ndim) as usize..].to_vec(),
        })
    }

    fn images_of(bytes: &[u8]) -> Result<(usize, Vec<f32>), IdxError> {
        let f = idx_file(bytes, 3)?;
        Ok((
            parse_idx_header(bytes, 3)?.count as usize,
            parse_idx_images(&f),
        ))
    }

    fn labels_of(bytes: &[u8]) -> Result<Vec<i32>, IdxError> {
        parse_idx_labels(&idx_file(bytes, 1)?)
    }

    fn images_bytes(count: u32, rows: u32, cols: u32, body: usize) -> Vec<u8> {
        let mut v = vec![0, 0, 8, 3];
        for n in [count, rows, cols] {
            v.extend(n.to_be_bytes());
        }
        v.extend(std::iter::repeat_n(255u8, body));
        v
    }

    fn labels_bytes(vals: &[u8]) -> Vec<u8> {
        let mut v = vec![0, 0, 8, 1];
        v.extend((vals.len() as u32).to_be_bytes());
        v.extend(vals);
        v
    }

    #[test]
    fn idx_parses_valid() {
        let mut img = images_bytes(3, 28, 28, 3 * IMAGE_LEN);
        img[16] = 0;
        let (n, data) = images_of(&img).unwrap();
        assert_eq!(n, 3);
        assert_eq!(data.len(), 3 * IMAGE_LEN);
        assert_eq!(data[0], 0.0);
        assert_eq!(data[1], 1.0);
        assert_eq!(labels_of(&labels_bytes(&[0, 5, 9])).unwrap(), vec![0, 5, 9]);
    }

    #[test]
    fn idx_rejects_bad_images() {
        let ok = images_bytes(2, 28, 28, 2 * IMAGE_LEN);
        let mut m = ok.clone();
        m[0] = 1;
        assert!(matches!(images_of(&m), Err(IdxError::BadMagic { .. })));
        let mut m = ok.clone();
        m[2] = 9;
        assert!(matches!(images_of(&m), Err(IdxError::BadMagic { .. })));
        // ラベルファイル（ndim=1）を画像として渡す。
        assert!(matches!(
            images_of(&labels_bytes(&[1, 2])),
            Err(IdxError::BadMagic { .. })
        ));
        assert!(matches!(
            images_of(&images_bytes(2, 27, 28, 2 * IMAGE_LEN)),
            Err(IdxError::BadDims { .. })
        ));
        assert!(matches!(
            images_of(&images_bytes(0, 28, 28, 0)),
            Err(IdxError::BadCount { .. })
        ));
        assert!(matches!(
            images_of(&images_bytes(100_001, 28, 28, 0)),
            Err(IdxError::BadCount { .. })
        ));
        assert!(matches!(
            images_of(&ok[..ok.len() - 1]),
            Err(IdxError::LengthMismatch { .. })
        ));
        let mut long = ok.clone();
        long.push(0);
        assert!(matches!(
            images_of(&long),
            Err(IdxError::LengthMismatch { .. })
        ));
        assert!(matches!(
            images_of(&ok[..10]),
            Err(IdxError::LengthMismatch { .. })
        ));
        assert!(matches!(
            images_of(&[0, 0, 8]),
            Err(IdxError::BadMagic { .. })
        ));
        assert!(matches!(
            images_of(&[0x1f, 0x8b, 8, 0, 0, 0]),
            Err(IdxError::Gzipped)
        ));
        // 件数が大きくても長さ不一致で拒否され、確保しない。
        assert!(matches!(
            images_of(&images_bytes(100_000, 28, 28, 10)),
            Err(IdxError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn idx_rejects_bad_labels() {
        assert!(matches!(
            labels_of(&labels_bytes(&[0, 10])),
            Err(IdxError::LabelOutOfRange {
                index: 1,
                value: 10
            })
        ));
        let ok = labels_bytes(&[1, 2, 3]);
        assert!(matches!(
            labels_of(&ok[..ok.len() - 1]),
            Err(IdxError::LengthMismatch { .. })
        ));
        let mut long = ok.clone();
        long.push(0);
        assert!(matches!(
            labels_of(&long),
            Err(IdxError::LengthMismatch { .. })
        ));
        assert!(matches!(
            labels_of(&images_bytes(1, 28, 28, IMAGE_LEN)),
            Err(IdxError::BadMagic { .. })
        ));
        assert!(matches!(labels_of(&[0x1f, 0x8b]), Err(IdxError::Gzipped)));
    }

    #[test]
    fn load_idx_dir_roundtrip_and_missing() {
        let d = TempDirGuard::new("ok");
        let img = images_bytes(3, 28, 28, 3 * IMAGE_LEN);
        let lab = labels_bytes(&[0, 1, 2]);
        for (name, bytes) in [
            (TRAIN_IMAGES, &img),
            (TRAIN_LABELS, &lab),
            (TEST_IMAGES, &img),
            (TEST_LABELS, &lab),
        ] {
            std::fs::write(d.path().join(name), bytes).unwrap();
        }
        let (train, test) = load_idx_mnist(d.path()).unwrap();
        assert_eq!(train.x.shape(), [3, IMAGE_LEN]);
        assert_eq!(test.y.shape(), [3]);
        // 件数不一致
        std::fs::write(d.path().join(TEST_LABELS), labels_bytes(&[0, 1])).unwrap();
        let e = load_idx_mnist(d.path()).err().unwrap();
        assert!(matches!(
            inner(&e),
            Some(IdxError::CountMismatch {
                images: 3,
                labels: 2,
                ..
            })
        ));
        // 欠落
        std::fs::remove_file(d.path().join(TRAIN_IMAGES)).unwrap();
        let e = load_idx_mnist(d.path()).err().unwrap();
        assert!(matches!(
            inner(&e),
            Some(IdxError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound
        ));
    }

    #[cfg(unix)]
    #[test]
    fn read_idx_file_rejects_fifo_and_directory() {
        let d = TempDirGuard::new("special");
        let p = d.path().join("fifo");
        let st = std::process::Command::new("mkfifo")
            .arg(&p)
            .status()
            .unwrap();
        assert!(st.success());
        // 書き手のいない FIFO は `open` がブロックする。種別確認が `open` の後へ移る退行を
        // ハングではなくテスト失敗として検出するため、別スレッドで期限付きに待つ。
        let (tx, rx) = std::sync::mpsc::channel();
        let fifo = p.clone();
        std::thread::spawn(move || {
            let _ = tx.send(matches!(
                read_idx_file(&fifo, 1),
                Err(IdxError::NotRegularFile { .. })
            ));
        });
        assert!(
            rx.recv_timeout(std::time::Duration::from_secs(10))
                .expect("FIFO でハングせず結果を返すはず"),
            "FIFO は NotRegularFile で拒否される"
        );
        // ディレクトリも通常ファイルではない。
        assert!(matches!(
            read_idx_file(d.path(), 1),
            Err(IdxError::NotRegularFile { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn read_idx_file_rejects_symlink_and_reads_regular() {
        let outside = TempDirGuard::new("symlink-outside");
        let d = TempDirGuard::new("symlink-dir");
        let target = outside.path().join("real");
        std::fs::write(&target, labels_bytes(&[0, 1, 2])).unwrap();
        let link = d.path().join(TRAIN_LABELS);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            read_idx_file(&link, 1),
            Err(IdxError::Symlink { .. })
        ));
        // ディレクトリ内の固定名 symlink は load 経路でも拒否される。
        let e = load_idx_mnist(d.path()).err().unwrap();
        assert!(matches!(inner(&e), Some(IdxError::Symlink { .. })));
        // 通常ファイルなら読める。
        std::fs::remove_file(&link).unwrap();
        std::fs::write(&link, labels_bytes(&[0, 1, 2])).unwrap();
        assert_eq!(read_idx_file(&link, 1).unwrap().body.len(), 3);
        // 利用者が渡すディレクトリ自体が symlink でも、直下が通常ファイルなら読める。
        let dir_link = outside.path().join("dirlink");
        std::os::unix::fs::symlink(d.path(), &dir_link).unwrap();
        assert!(read_idx_file(&dir_link.join(TRAIN_LABELS), 1).is_ok());
    }

    #[test]
    fn load_errors_name_the_offending_file() {
        let d = TempDirGuard::new("path");
        let img = images_bytes(1, 28, 28, IMAGE_LEN);
        let lab = labels_bytes(&[0]);
        for (name, bytes) in [
            (TRAIN_IMAGES, &img),
            (TRAIN_LABELS, &lab),
            (TEST_IMAGES, &img),
            (TEST_LABELS, &lab),
        ] {
            std::fs::write(d.path().join(name), bytes).unwrap();
        }
        // 評価用画像だけが gzip のまま: メッセージから置き直すファイルが分かる。
        std::fs::write(d.path().join(TEST_IMAGES), [0x1f, 0x8b, 8, 0]).unwrap();
        let e = load_idx_mnist(d.path()).err().unwrap();
        assert!(matches!(inner(&e), Some(IdxError::Gzipped)));
        let msg = e.to_string();
        assert!(msg.contains(TEST_IMAGES) && msg.contains("gunzip"), "{msg}");
        assert!(std::error::Error::source(e.downcast_ref::<IdxError>().unwrap()).is_some());
    }

    #[test]
    fn open_idx_validates_without_reading_body() {
        let d = TempDirGuard::new("open");
        let p = d.path().join("img");
        std::fs::write(&p, images_bytes(2, 28, 28, 2 * IMAGE_LEN)).unwrap();
        let o = open_idx(&p, 3).unwrap();
        assert_eq!(o.header.count, 2);
        // ハンドルはヘッダ直後にある（本体は読んでいない）。
        let mut f = o.file;
        assert_eq!(std::io::Seek::stream_position(&mut f).unwrap(), 16);
    }

    #[test]
    fn read_body_rejects_file_resized_after_open() {
        let d = TempDirGuard::new("resize");
        let want = 16 + 2 * IMAGE_LEN as u64;
        for (name, new_len) in [("grow", want + 5), ("shrink", want - 5)] {
            let p = d.path().join(name);
            std::fs::write(&p, images_bytes(2, 28, 28, 2 * IMAGE_LEN)).unwrap();
            let o = open_idx(&p, 3).unwrap();
            let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.set_len(new_len).unwrap();
            assert!(
                matches!(o.read_body(), Err(IdxError::LengthMismatch { .. })),
                "{name}"
            );
        }
    }

    #[test]
    fn read_idx_file_checks_header_before_payload() {
        let d = TempDirGuard::new("hdr");
        // 最大件数ちょうど: 期待長の算出はヘッダ単体で確かめる（最大サイズの実体は確保しない）。
        let h = images_bytes(MAX_ITEMS as u32, 28, 28, 0);
        assert_eq!(
            parse_idx_header(&h[..16], 3).unwrap().expected_len,
            MAX_FILE_BYTES
        );
        let p = d.path().join("small");
        std::fs::write(&p, images_bytes(2, 28, 28, 2 * IMAGE_LEN)).unwrap();
        assert_eq!(read_idx_file(&p, 3).unwrap().body.len(), 2 * IMAGE_LEN);
        // 件数が上限超過: ペイロードを読む前に BadCount。
        let q = d.path().join("over");
        let mut h = images_bytes(MAX_ITEMS as u32 + 1, 28, 28, 0);
        h.truncate(16);
        std::fs::write(&q, &h).unwrap();
        assert!(matches!(
            read_idx_file(&q, 3),
            Err(IdxError::BadCount { .. })
        ));
        // 実長がヘッダの期待長と異なる: 末尾余り・切り詰めとも拒否。
        let r = d.path().join("extra");
        std::fs::write(&r, images_bytes(2, 28, 28, 2 * IMAGE_LEN + 1)).unwrap();
        assert!(matches!(
            read_idx_file(&r, 3),
            Err(IdxError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn check_result_rejects_bad() {
        let r = |l: Vec<f32>, tl, ta| Report {
            epoch_loss: l,
            test_loss: tl,
            test_acc: ta,
            test_logits: Tensor::new(vec![0.0; NUM_CLASSES], &[1, NUM_CLASSES]).unwrap(),
        };
        assert!(check_result(&r(vec![2.0, 1.0], 1.0, 0.9)).is_ok());
        assert!(check_result(&r(vec![], 1.0, 0.9)).is_err());
        assert!(check_result(&r(vec![f32::NAN, 1.0], 1.0, 0.9)).is_err());
        assert!(check_result(&r(vec![1.0, 2.0], 1.0, 0.9)).is_err());
        assert!(check_result(&r(vec![2.0, 1.0], 1.0, 0.1)).is_err());
    }

    // ---- 実データ経路の回帰テスト（イシュー #4424） ----

    /// 回帰テスト用 IDX の件数。合成データの `N_TRAIN`／`N_TEST` と異なる値にして、
    /// ディレクトリ引数を無視して合成データへ戻る回帰を件数で検出できるようにする。
    const IDX_N_TRAIN: usize = 1024;
    const IDX_N_TEST: usize = 256;

    /// `Dataset` を IDX 形式（画素は 0..=255 へ量子化）で `dir` へ書き出す。ヘッダは IDX 仕様の
    /// リテラルで組み、本体側のヘッダ長定数とは独立に検査する。
    fn write_idx_split(dir: &Path, images_name: &str, labels_name: &str, d: &Dataset) {
        let n = d.x.shape()[0];
        let mut img = vec![0, 0, 8, 3];
        for v in [n as u32, 28, 28] {
            img.extend(v.to_be_bytes());
        }
        img.extend(
            d.x.as_slice()
                .expect("画素スライスを取得できること")
                .iter()
                .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8),
        );
        std::fs::write(dir.join(images_name), img).unwrap();
        let labels: Vec<u8> =
            d.y.as_slice()
                .expect("ラベルスライスを取得できること")
                .iter()
                .map(|&v| v as u8)
                .collect();
        std::fs::write(dir.join(labels_name), labels_bytes(&labels)).unwrap();
    }

    /// 固定シードの合成データを IDX 4 ファイルとして書き出す。`shift_test_labels` は評価用ラベルを
    /// 1 つずらして、ディレクトリのラベルが結果判定まで届くことを負のケースで確かめるために使う。
    fn write_idx_dir(dir: &Path, shift_test_labels: bool) {
        let train = synthetic_mnist(IDX_N_TRAIN, SEED_TRAIN).unwrap();
        let mut test = synthetic_mnist(IDX_N_TEST, SEED_TEST).unwrap();
        if shift_test_labels {
            let y: Vec<i32> = test
                .y
                .as_slice()
                .unwrap()
                .iter()
                .map(|&v| (v + 1) % NUM_CLASSES as i32)
                .collect();
            test.y = Tensor::new(y, &[IDX_N_TEST]).unwrap();
        }
        write_idx_split(dir, TRAIN_IMAGES, TRAIN_LABELS, &train);
        write_idx_split(dir, TEST_IMAGES, TEST_LABELS, &test);
    }

    /// `run` と同じ入口 `run_from_args` へ渡す引数列（位置引数 + 保存先フラグ）。
    fn argv_for(idx_dir: &Path, save_dir: &Path) -> std::vec::IntoIter<std::ffi::OsString> {
        vec![
            idx_dir.as_os_str().to_owned(),
            std::ffi::OsString::from(SAVE_DIR_FLAG),
            save_dir.as_os_str().to_owned(),
        ]
        .into_iter()
    }

    /// `ROUND_TRIP_SUPPORTED` と比較するための、`save_model` → `load_model` の実際の対応状況を返す。
    /// 非対応は `ModelIoError::Io` の `ErrorKind::Unsupported`（save・load のどちら側でも）に限り
    /// `false` とし、それ以外のエラー（破損・権限等）は内容を表示してテストを失敗させる。
    fn probe_load_model_supported() -> bool {
        use fandhe_ai::compat::ModelIoError;
        let is_unsupported = |e: &ModelIoError| matches!(e, ModelIoError::Io(io) if io.kind() == std::io::ErrorKind::Unsupported);
        let tmp = TempDirGuard::new("mnist-probe");
        let dir = tmp.path().join("m");
        let model = build_model().unwrap();
        create_save_dir(&dir).unwrap();
        if let Err(e) = save_model(&model, &dir) {
            assert!(
                is_unsupported(&e),
                "save_model が Unsupported 以外で失敗: {e:?}"
            );
            return false;
        }
        match load_model(&dir) {
            Ok(_) => true,
            Err(e) => {
                assert!(
                    is_unsupported(&e),
                    "load_model が Unsupported 以外で失敗: {e:?}"
                );
                false
            }
        }
    }

    /// ディレクトリ引数 → 学習・評価データの選択 → 学習 → 結果判定 → 保存・復元までを `run` と
    /// 同じ `run_from_args` で通す。合成データへ戻る回帰は件数（`IDX_N_*` ≠ `N_*`）と表示名で検出する。
    /// 実行可否は実際の `load_model` の挙動（プローブ）で決め、`ROUND_TRIP_SUPPORTED` との一致を
    /// 全環境で検証する。
    #[test]
    fn idx_dir_argument_reaches_training_and_result_check() {
        let _guard = TRAIN_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let actually_supported = probe_load_model_supported();
        assert_eq!(
            ROUND_TRIP_SUPPORTED, actually_supported,
            "ROUND_TRIP_SUPPORTED が load_model の実際の対応状況と一致しない"
        );
        if !actually_supported {
            return;
        }
        assert_ne!(IDX_N_TRAIN, N_TRAIN);
        assert_ne!(IDX_N_TEST, N_TEST);

        // 正のケース。
        let tmp = TempDirGuard::new("mnist-idx-run");
        let idx = tmp.path().join("idx");
        std::fs::create_dir(&idx).unwrap();
        write_idx_dir(&idx, false);
        let save = tmp.path().join("model");
        let o = run_from_args(argv_for(&idx, &save), ROUND_TRIP_SUPPORTED).unwrap();
        assert_eq!(o.kind, "MNIST（IDX）");
        assert_eq!((o.n_train, o.n_test), (IDX_N_TRAIN, IDX_N_TEST));
        assert_eq!(o.report.test_logits.shape(), [IDX_N_TEST, NUM_CLASSES]);
        assert_eq!(o.diff.bit_mismatches, 0);
        assert!(save.join("manifest.json").is_file());

        // 負のケース: 評価用ラベルだけをずらすと、結果判定（正解率の下限）で落ち、保存先は作られない。
        let bad_idx = tmp.path().join("bad-idx");
        std::fs::create_dir(&bad_idx).unwrap();
        write_idx_dir(&bad_idx, true);
        let bad_save = tmp.path().join("bad-model");
        let e = run_from_args(argv_for(&bad_idx, &bad_save), ROUND_TRIP_SUPPORTED)
            .err()
            .expect("ずらしたラベルは結果判定で失敗すること");
        assert!(e.to_string().contains("下限"), "{e}");
        assert_eq!(
            std::fs::symlink_metadata(&bad_save).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    /// 非対応環境（注入）では、IDX の読み込みも保存先の作成もせずに終了する。環境に依らず走る。
    #[test]
    fn unsupported_environment_exits_before_loading_and_saving() {
        let tmp = TempDirGuard::new("mnist-unsupported");
        let missing_idx = tmp.path().join("no-such-idx");
        let save = tmp.path().join("model");
        let e = run_from_args(argv_for(&missing_idx, &save), false)
            .err()
            .expect("非対応環境は Err になること");
        // 読み込みへ進んでいれば IdxError（Io）になる。
        assert!(e.downcast_ref::<IdxError>().is_none(), "{e}");
        assert!(e.to_string().contains("対応"), "{e}");
        assert_eq!(
            std::fs::symlink_metadata(&save).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
        assert!(check_round_trip_supported(true).is_ok());
        assert!(check_round_trip_supported(false).is_err());
    }

    /// ヘッダ長が IDX 仕様の値であること（定数の取り違えを固定する）。
    #[test]
    fn idx_header_lengths_match_spec() {
        assert_eq!(idx_header_len(3), 16);
        assert_eq!(idx_header_len(1), 8);
        assert_eq!(MAX_FILE_BYTES, MAX_ITEMS * 784 + 16);
    }

    /// 変換が本体の先頭から始まること（ヘッダ長のずれで先頭が欠けたり混ざったりしない）。
    #[test]
    fn conversion_starts_at_body_start() {
        let d = TempDirGuard::new("offset");
        let mut img = images_bytes(2, 28, 28, 2 * IMAGE_LEN);
        img[16] = 51; // 本体の先頭画素
        let lab = labels_bytes(&[7, 3]);
        let pi = d.path().join("i");
        let pl = d.path().join("l");
        std::fs::write(&pi, &img).unwrap();
        std::fs::write(&pl, &lab).unwrap();
        let data = parse_idx_images(&read_idx_file(&pi, 3).unwrap());
        assert_eq!(data.len(), 2 * IMAGE_LEN);
        assert_eq!(data[0], 51.0 / 255.0);
        assert_eq!(data[1], 1.0);
        assert_eq!(
            parse_idx_labels(&read_idx_file(&pl, 1).unwrap()).unwrap(),
            vec![7, 3]
        );
    }
}
