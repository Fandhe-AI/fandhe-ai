# fit による MNIST 学習

`compat::Sequential` の `compile`／`fit`／`evaluate`／`predict` で MLP を学習し、
`save_model`／`load_model` で保存・復元した出力が bit 一致することまでを 1 本で通す
example です。学習ループを自分で書く版は [学習ループ](/examples/training-loop/)、
API の詳細は [compat API](/api/compat/) を参照してください。

## 実行

```
# 合成データ（既定。ネットワークに出ない）
cargo run -p fandhe-ai --example mnist_mlp --release

# 実 MNIST（展開済み IDX ディレクトリを位置引数で渡す。直前の合成データ実行で既定の保存先が残るため --save-dir で別の未作成パスを指定する）
cargo run -p fandhe-ai --example mnist_mlp --release -- '/path/to/mnist-idx' --save-dir '/path/to/another-new-model-dir'

# 保存先の指定（IDX ディレクトリと併用できる）
cargo run -p fandhe-ai --example mnist_mlp --release -- --save-dir '/path/to/new-model-dir'
```

- debug ビルドでも動きますが遅いため `--release` を推奨します。
- 保存先は**まだ存在しないパス**に限ります。既に何かがある場合は非 0 終了し、何も削除しません。
  ただし保存先の**親ディレクトリは既に存在している必要があります**。example が作成するのは最終ディレクトリだけで、
  親が無い場合も学習前にエラーで終了します（`check_save_dir_absent`）。
  省略時はカレント直下の `mnist_mlp_model` で、2 回目の実行は失敗します（保存物は残るので、
  削除するか別の `--save-dir` を指定してください）。
- 保存先とその祖先は利用者が管理する信頼できるローカルのものにしてください。
  他ユーザーが書き込める共有ディレクトリ（`/tmp` 等）は指定しないでください。

## 対応環境

終了コード 0 になるのは、公開判定 `compat::model_save_supported()` と
`compat::model_load_supported()` がともに `true` の環境で、
学習・保存・読み込み・出力一致の確認がすべて成功した場合に限ります。example は起動直後に
この判定を確かめ、`false` ならデータの読み込み・学習・保存先の作成の前に非 0 終了します。
対応範囲の正は公開関数の rustdoc です（現時点は Linux x86_64／aarch64 と macOS）。

## 実データ（MNIST）で試す

example 自身はネットワークに出ず、取得元の URL も sha256 値も同梱しません（取得と検証は利用者の責務です）。

1. 信頼できる配布元から MNIST の 4 ファイル（`.gz`）を取得する。
2. `sha256sum` 等で、配布元が示す値と照合してデータの真正性を確かめる。
3. `gunzip` で展開する。
4. 次の固定ファイル名で 1 つのディレクトリに置く。
   - `train-images-idx3-ubyte`
   - `train-labels-idx1-ubyte`
   - `t10k-images-idx3-ubyte`
   - `t10k-labels-idx1-ubyte`
5. そのディレクトリを位置引数で渡して実行する（上の「実行」を参照）。

IDX は magic・次元・件数・長さを先に検証し、不正な入力は型付きエラーで非 0 終了します。
IDX ディレクトリは利用者が管理する信頼できるローカルのものを前提にします。

## 読みどころ

モデルは 784→128→10 の MLP、Adam（lr=1e-3）、バッチ 64、3 epoch、`shuffle(true)` です
（再現性のため `run_with` が対応環境と保存先を確認した後、データ準備の前に `manual_seed(SEED_GLOBAL)` を呼んで固定します）。

- `build_model`: `Sequential` を組み、`compile` で最適化器と損失を結びます。
- `train_and_report`: `fit` で学習し、`evaluate` と `predict` で評価します。
- `save_and_verify`: `save_model` → `load_model` を往復させ、`predict` 出力の bit 一致を確かめます。
- `run_with`: データ用意から保存・確認までの全体の流れです。

## コード

```rust
use fandhe_ai::compat::{
    FitConfig, Loss, Metrics, MetricsResult, Optimizer, Sequential, load_model,
    model_load_supported, model_save_supported, save_model,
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

/// `save_model` → `load_model` の往復に対応する環境か。facade の公開判定
/// （`compat::model_save_supported`／`model_load_supported`）を組み合わせるだけで、cfg の写しを持たない。
/// 判定と実際の save／load の挙動の一致は `tests/compat_model_io_support.rs` が検査する。
/// `run` が [`check_round_trip_supported`] へ渡す。
fn round_trip_supported() -> bool {
    model_save_supported() && model_load_supported()
}

/// 往復に対応しない環境では Err を返す。`run_with` の最初に呼び、データ読み込み・学習・
/// 保存先の作成より前に終了させる（学習の後に失敗して空ディレクトリや片側だけのファイルを残さない）。
fn check_round_trip_supported(supported: bool) -> Result<(), DynError> {
    if supported {
        Ok(())
    } else {
        Err("この環境は save_model／load_model の往復に対応していない（compat::model_save_supported／model_load_supported が false）。\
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
    let o = run_from_args(std::env::args_os().skip(1), round_trip_supported())?;
    println!(
        "完了: {}（train={}, test={}）test accuracy = {:.4}, 往復の bit 不一致 {}",
        o.kind, o.n_train, o.n_test, o.report.test_acc, o.diff.bit_mismatches
    );
    Ok(())
}

/// 引数解析後の本体。[`run_from_args`] から呼ばれる。`round_trip_supported` はテストで非対応環境を
/// 再現するために注入する（本番は [`round_trip_supported`]）。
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
```

このコードブロックは `crates/facade/examples/mnist_mlp.rs` の `use` 以降、末尾の
`#[cfg(test)]` 項目（テスト用モジュール）の手前までとバイト一致します（比較範囲の末尾にある
区切りの空行 1 行は除きます）。

## 実行例

合成データでの実行結果です。

```
保存先: /path/to/model
== MLP 784→128→10 / 合成 MNIST 形式データ（train=4096, test=1024） ==
epoch 1/3: loss = 0.6468
epoch 2/3: loss = 0.0126
epoch 3/3: loss = 0.0054
test loss = 0.0041, test accuracy = 1.0000
save_model → load_model: predict 出力の最大差 = 0e0（bit 不一致 0/10240 要素。保存先 /path/to/model は残す）
完了: 合成 MNIST 形式データ（train=4096, test=1024）test accuracy = 1.0000, 往復の bit 不一致 0
```

（loss・accuracy の下位桁は CPU・コンパイラ・並列実行順序に依存しうるため、
確認済み環境での実測値として扱ってください。保存先のパスは実行ごとに異なります。）
