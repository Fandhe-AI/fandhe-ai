//! `ModelProto` を内部グラフ表現へ変換する（REQ-7・TASK-7.2a）。
//!
//! ONNX 仕様（`GraphProto` のドキュメント）は「`node` リストはトポロジカル順」を
//! 要求しているが、本実装は不正入力（外部フォーマットゆえに信頼できない前提。
//! OWASP A03・`security.md`）に備えて自前でトポロジカル順を検証する。検証に
//! 失敗した場合は `GraphError::NotTopologicallySorted` を返し、呼び出し元
//! （#78 のインタープリタ・将来の codegen）はこれを見て安全に停止できる。
//!
//! `decode_tensor` は要素データの復号より先に dims・要素数・データ長の整合を
//! 検査する（長さ・形状検証の先行。イシュー #77 の受け入れ要件・`security.md` A03）。
//!
//! `sparse_initializer`（onnx.proto3 tag 15）は非対応のため、`build_graph` が
//! 非空を存在検出のみで fail-closed に拒否する（中身は解釈しない。
//! `docs/tensor-core-sparse-complex-decision.md`・イシュー #2079）。**この
//! 検査は非信頼バイト列に対する主対策ではない**（主対策は
//! `proto::decode_model` が `ModelProto::decode` より前に行う bounded な
//! 事前走査。`proto.rs` モジュール冒頭コメント「メモリ増幅対策」節）。
//! ここでの検査は `ModelProto::decode` を直接呼ぶ経路（本クレート内
//! テスト・将来の呼び出し元）に対する構造体側の多層防御であり、
//! `SparseTensorProto.values` が `name` のみを宣言した軽量型
//! （`proto::SparseTensorValueName`）である前提と合わせて、`raw_data` 等の
//! 完全展開を避ける設計になっている。

use super::proto::{GraphProto, ModelProto, NodeProto, TensorProto, cap_sparse_tensor_diag_name};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// グラフ構築・テンソル復号で発生しうるエラー。本番経路で `unwrap()` /
/// `expect()` を使わない方針（`coding-rust.md`）に従い、不正入力は必ずこの型で
/// 呼び出し元へ伝播する。
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphError {
    /// `ModelProto` に `graph` フィールドが存在しない。
    NoGraph,
    /// ノードの入力が、それ以前に生成された initializer / グラフ入力 / 先行ノード
    /// 出力のいずれにも属さない（トポロジカル順違反）。
    NotTopologicallySorted {
        node_name: String,
        missing_input: String,
    },
    /// `TensorProto.data_type` が本クレートの対応範囲外（無言 skip はしない）。
    UnknownDataType { tensor_name: String, data_type: i32 },
    /// `dims` に負の値が含まれる（不正な形状）。
    NegativeDim { tensor_name: String, dim: i64 },
    /// `dims` の積（要素数）が `i64`/`usize` の範囲を超える（不正な巨大形状による
    /// 資源枯渇攻撃を拒否する。OWASP A03）。
    ElementCountOverflow { tensor_name: String },
    /// 実データ（`float_data` / `int64_data`）の要素数が `dims` から導出した
    /// 期待要素数と一致しない（typed data フィールド用。要素数同士の比較）。
    DataLenMismatch {
        tensor_name: String,
        expected_elements: usize,
        actual_elements: usize,
    },
    /// `raw_data`（バイト列）の長さが `dims` から導出した期待バイト長と一致しない。
    /// `DataLenMismatch` と分離する理由（Bugbot 指摘）: 要素サイズの倍数でない
    /// バイト長を要素数へ切り捨て除算すると `expected_elements` と同じ値に丸まり、
    /// 「期待要素数と実要素数が同じなのにエラー」という自己矛盾した診断になる。
    /// バイト長のまま報告することで丸めによる矛盾を避ける。
    RawDataByteLenMismatch {
        tensor_name: String,
        expected_bytes: usize,
        actual_bytes: usize,
    },
    /// `GraphProto.initializer` に同名の initializer が複数含まれる（不正な
    /// ONNX モデル）。`HashMap::insert` は同名キーを後勝ちで無言上書きするため、
    /// 本クレートが謳う no-silent-skip 契約に従い明示的に拒否する（Bugbot 指摘）。
    DuplicateInitializerName { tensor_name: String },
    /// ノードの出力名が、既に生成済み（先行ノード出力／initializer／グラフ入力）の
    /// 名前と衝突する（ONNX が要求するグラフ内 SSA 違反）。`DuplicateInitializerName`
    /// と同一の欠陥クラス（no-silent-skip 契約。レビュー指摘）。
    DuplicateOutputName {
        node_name: String,
        tensor_name: String,
    },
    /// `GraphProto.input` に同名の `ValueInfoProto` が複数含まれる。
    /// `DuplicateInitializerName`／`DuplicateOutputName` と同一の欠陥クラス
    /// （no-silent-skip 契約。レビュー指摘 #77）。initializer 名との重複は
    /// pre-IR-4 の合法パターンのため対象外で、`g.input` 内部の重複のみを拒否する。
    DuplicateInputName { tensor_name: String },
    /// `GraphProto.output` が、initializer／グラフ入力／いずれのノード出力にも
    /// 属さない名前を宣言している（後段が「グラフは既に妥当である」前提で
    /// 実装できるようにするための検証。レビュー指摘）。
    UnknownGraphOutput { tensor_name: String },
    /// `GraphProto.output` に同名の `ValueInfoProto` が複数含まれる。
    /// `DuplicateInputName` と対称の検査（Bugbot 指摘）: `g.input` 側のみ重複を
    /// 拒否し `g.output` 側を素通りさせると、不正な重複出力リストがそのまま
    /// `Graph.outputs` へ複写され、本モジュールが謳う no-silent-skip 契約
    /// （他の全名前衝突に適用している方針）と矛盾する。
    DuplicateGraphOutputName { tensor_name: String },
    /// `GraphProto.sparse_initializer`（onnx.proto3 tag 15）が非空。sparse テンソルは
    /// 非対応（`docs/tensor-core-sparse-complex-decision.md`）のため、無言スキップせず
    /// fail-closed に拒否する（no-silent-skip 契約・A03／A08。イシュー #2079）。
    /// `tensor_name` は先頭要素の `values.name`（非信頼入力のため空文字列もありうる）、
    /// `count` は sparse initializer の総数。
    SparseInitializerNotSupported { tensor_name: String, count: usize },
    /// external data（`TensorProto.data_location`/`external_data`。イシュー
    /// #2347）の検証・読み込みに失敗した。`external_data::
    /// resolve_external_data`／`external_data::build_graph_with_external_data`
    /// 経由でのみ発生する（バイト列入口の `build_graph` 自体は
    /// `data_location`/`external_data` を一切参照しないため、この variant を
    /// 返すことはない。A6）。
    ExternalData(super::external_data::ExternalDataError),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::NoGraph => write!(f, "ModelProto に graph がありません"),
            GraphError::NotTopologicallySorted {
                node_name,
                missing_input,
            } => write!(
                f,
                "トポロジ矛盾: ノード '{node_name}' が未生成の入力 '{missing_input}' を参照"
            ),
            GraphError::UnknownDataType {
                tensor_name,
                data_type,
            } => write!(
                f,
                "未対応の TensorProto.data_type（tensor={tensor_name}）: {data_type}"
            ),
            GraphError::NegativeDim { tensor_name, dim } => {
                write!(f, "dims に負の値（tensor={tensor_name}）: {dim}")
            }
            GraphError::ElementCountOverflow { tensor_name } => {
                write!(
                    f,
                    "dims の積（要素数）がオーバーフロー（tensor={tensor_name}）"
                )
            }
            GraphError::DataLenMismatch {
                tensor_name,
                expected_elements,
                actual_elements,
            } => {
                write!(
                    f,
                    "データ長不整合（tensor={tensor_name}）: dims から期待される要素数={expected_elements} 実データ要素数={actual_elements}"
                )
            }
            GraphError::RawDataByteLenMismatch {
                tensor_name,
                expected_bytes,
                actual_bytes,
            } => {
                write!(
                    f,
                    "raw_data バイト長不整合（tensor={tensor_name}）: dims から期待されるバイト長={expected_bytes} 実バイト長={actual_bytes}"
                )
            }
            GraphError::DuplicateInitializerName { tensor_name } => {
                write!(f, "initializer 名の重複（tensor={tensor_name}）")
            }
            GraphError::DuplicateOutputName {
                node_name,
                tensor_name,
            } => {
                write!(
                    f,
                    "出力名の重複（node='{node_name}' tensor={tensor_name}）: 既存の initializer / グラフ入力 / 先行ノード出力と衝突"
                )
            }
            GraphError::DuplicateInputName { tensor_name } => {
                write!(f, "グラフ入力名の重複（tensor={tensor_name}）")
            }
            GraphError::UnknownGraphOutput { tensor_name } => {
                write!(
                    f,
                    "GraphProto.output が未生成のテンソルを参照（tensor={tensor_name}）"
                )
            }
            GraphError::DuplicateGraphOutputName { tensor_name } => {
                write!(f, "グラフ出力名の重複（tensor={tensor_name}）")
            }
            GraphError::SparseInitializerNotSupported { tensor_name, count } => {
                write!(
                    f,
                    "sparse_initializer は非対応（tensor={tensor_name}・count={count}）: sparse テンソルは対象外のため fail-closed に拒否"
                )
            }
            GraphError::ExternalData(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for GraphError {}

/// 生の initializer / 定数テンソル（`tensor-core` の型へのマッピング前）。
/// `Bool`／`F16` はイシュー #274 で追加（`onnx::proto::data_type::BOOL`／`FLOAT16`）。
#[derive(Clone, Debug, PartialEq)]
pub enum RawTensor {
    F32 {
        data: Vec<f32>,
        shape: Vec<i64>,
    },
    I64 {
        data: Vec<i64>,
        shape: Vec<i64>,
    },
    Bool {
        data: Vec<bool>,
        shape: Vec<i64>,
    },
    F16 {
        data: Vec<half::f16>,
        shape: Vec<i64>,
    },
}

/// 実行順が確定したグラフ。`nodes` の順序がトポロジカル順であることは
/// `build_graph` が検証済み。
#[derive(Debug, PartialEq)]
pub struct Graph {
    pub nodes: Vec<NodeProto>,
    pub initializers: HashMap<String, RawTensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

impl Graph {
    /// 推論時に feed が**必須**の入力名を、`inputs` の宣言順で列挙する
    /// （重複・空名も `inputs` のまま。正規化しない）。
    ///
    /// initializer と同名のグラフ入力（feed で上書き可能な任意入力。モデルの
    /// `ir_version` には依らない）は含めない。判定はここ 1 か所に置き、`interp::run` 系の
    /// `MissingFeed` 検査・`autograd::BoundGraph::run`／`forward`（#4447）と
    /// facade の `OnnxModel::input_names` が利用する（片側だけの変更で「返された名前で feed を組んでも
    /// `MissingFeed`」となるドリフトを防ぐ。イシュー #4355・PR #4439）。
    pub fn required_inputs(&self) -> impl Iterator<Item = &str> + '_ {
        self.inputs
            .iter()
            .filter(|name| !self.initializers.contains_key(*name))
            .map(String::as_str)
    }
}

/// `dims` から要素数を安全に計算する。負の dim・オーバーフローはここで拒否し、
/// 要素データの復号（バイト列走査）より前に弾く（長さ・形状検証の先行）。
pub(super) fn element_count(tensor_name: &str, dims: &[i64]) -> Result<usize, GraphError> {
    let mut count: usize = 1;
    for &d in dims {
        if d < 0 {
            return Err(GraphError::NegativeDim {
                tensor_name: tensor_name.to_string(),
                dim: d,
            });
        }
        count = count
            .checked_mul(d as usize)
            .ok_or_else(|| GraphError::ElementCountOverflow {
                tensor_name: tensor_name.to_string(),
            })?;
    }
    Ok(count)
}

/// `TensorProto` を `RawTensor` へ復号する。
///
/// 検証順序（イシュー #77 受け入れ要件: 要素データ復号より先に行う）:
/// 1. `dims` の非負性・要素数の `checked_mul`（`element_count`）
/// 2. 実データ（`raw_data` はバイト長 / `float_data`・`int64_data` は要素数）と
///    期待要素数の一致
/// 3. 上記を満たして初めてバイト列 -> 数値列の変換を行う
///
/// `raw_data` と typed data フィールド（`float_data`／`int64_data`）が両方
/// 埋まっている場合は `raw_data` を優先する（ONNX リファレンス実装
/// （onnxruntime 等）と同じ解決順序。Bugbot 指摘）。typed data を先に見ると、
/// 細工・不正な形式のモデルが `raw_data` 側と異なる値へデコードされ、かつ
/// `raw_data` のバイト長検証を一切通らずにすり抜けてしまう（no-silent-skip
/// 契約違反）ため、両方を無条件で検査対象にする。
///
/// 未対応 `data_type` は `UnknownDataType` で拒否する（無言 skip 禁止）。
pub(crate) fn decode_tensor(t: &TensorProto) -> Result<RawTensor, GraphError> {
    let shape = t.dims.clone();
    let expected_elements = element_count(&t.name, &shape)?;

    match t.data_type {
        super::proto::data_type::FLOAT => {
            if !t.raw_data.is_empty() {
                // raw_data が typed data より優先される（raw_data 優先の解決順序）。
                // expected_elements の乗算自体もオーバーフローしうるため checked_mul
                // で拒否する（巨大 dims による資源枯渇攻撃を弾く。A03）。
                let expected_bytes = expected_elements.checked_mul(4).ok_or_else(|| {
                    GraphError::ElementCountOverflow {
                        tensor_name: t.name.clone(),
                    }
                })?;
                if t.raw_data.len() != expected_bytes {
                    return Err(GraphError::RawDataByteLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_bytes,
                        actual_bytes: t.raw_data.len(),
                    });
                }
                let data: Vec<f32> = t
                    .raw_data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                Ok(RawTensor::F32 { data, shape })
            } else if !t.float_data.is_empty() {
                if t.float_data.len() != expected_elements {
                    return Err(GraphError::DataLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_elements,
                        actual_elements: t.float_data.len(),
                    });
                }
                Ok(RawTensor::F32 {
                    data: t.float_data.clone(),
                    shape,
                })
            } else {
                // raw_data・float_data のいずれも空。「dims=[0] 等の空テンソル」と
                // 「data フィールドが一つも埋まっていない不正入力（例: external_data
                // 参照だが本クレートは TensorProto.data_location 等を意図的に未定義。
                // プロトコル上は未宣言フィールドとして無言でスキップされてしまう）」を
                // 区別できないため、必ず expected_bytes との一致検査を通す（0 要素
                // なら 0 バイト一致で素通りする）。
                let expected_bytes = expected_elements.checked_mul(4).ok_or_else(|| {
                    GraphError::ElementCountOverflow {
                        tensor_name: t.name.clone(),
                    }
                })?;
                if t.raw_data.len() != expected_bytes {
                    return Err(GraphError::RawDataByteLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_bytes,
                        actual_bytes: t.raw_data.len(),
                    });
                }
                Ok(RawTensor::F32 {
                    data: Vec::new(),
                    shape,
                })
            }
        }
        super::proto::data_type::INT64 => {
            if !t.raw_data.is_empty() {
                // raw_data が typed data より優先される（raw_data 優先の解決順序）。
                let expected_bytes = expected_elements.checked_mul(8).ok_or_else(|| {
                    GraphError::ElementCountOverflow {
                        tensor_name: t.name.clone(),
                    }
                })?;
                if t.raw_data.len() != expected_bytes {
                    return Err(GraphError::RawDataByteLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_bytes,
                        actual_bytes: t.raw_data.len(),
                    });
                }
                // as_chunks::<8>() は固定長配列 `&[u8; 8]` を直接与えるため、
                // 本番経路に unwrap / 中間バッファなしで変換できる（coding-rust.md。
                // 直前の長さ検証により余り要素は生じない）。
                let data: Vec<i64> = t
                    .raw_data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| i64::from_le_bytes(*b))
                    .collect();
                Ok(RawTensor::I64 { data, shape })
            } else if !t.int64_data.is_empty() {
                if t.int64_data.len() != expected_elements {
                    return Err(GraphError::DataLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_elements,
                        actual_elements: t.int64_data.len(),
                    });
                }
                Ok(RawTensor::I64 {
                    data: t.int64_data.clone(),
                    shape,
                })
            } else {
                // FLOAT 分岐と同じ理由（external_data 等で data が一つも埋まらない
                // 不正入力を「空テンソル」と誤認しないための一致検査。checked_mul で
                // 乗算オーバーフローも拒否する）。
                let expected_bytes = expected_elements.checked_mul(8).ok_or_else(|| {
                    GraphError::ElementCountOverflow {
                        tensor_name: t.name.clone(),
                    }
                })?;
                if t.raw_data.len() != expected_bytes {
                    return Err(GraphError::RawDataByteLenMismatch {
                        tensor_name: t.name.clone(),
                        expected_bytes,
                        actual_bytes: t.raw_data.len(),
                    });
                }
                Ok(RawTensor::I64 {
                    data: Vec::new(),
                    shape,
                })
            }
        }
        super::proto::data_type::BOOL => {
            // BOOL は `raw_data` 経由のみ対応する（本クレートの `TensorProto` は
            // 部分実装〈proto.rs 冒頭コメント〉であり、ONNX 仕様上の typed data
            // フィールド `int32_data`（BOOL は 1 要素 1 int32 として符号化）は
            // 意図的に未定義。`transformer.onnx` 等の PyTorch エクスポートは
            // initializer を一貫して `raw_data` で埋めるため実用上問題ない。
            // 1 バイト/要素・非ゼロ→true は ONNX/NumPy の bool テンソル慣習
            // （`onnx-interop::ops::cast::cast_to_bool` と同じ解釈）。
            let expected_bytes = expected_elements;
            if t.raw_data.len() != expected_bytes {
                return Err(GraphError::RawDataByteLenMismatch {
                    tensor_name: t.name.clone(),
                    expected_bytes,
                    actual_bytes: t.raw_data.len(),
                });
            }
            let data: Vec<bool> = t.raw_data.iter().map(|&b| b != 0).collect();
            Ok(RawTensor::Bool { data, shape })
        }
        super::proto::data_type::FLOAT16 => {
            // FLOAT16 も BOOL と同じ理由で `raw_data` のみ対応する（typed data
            // フィールド `int32_data` は未定義）。IEEE754 binary16 のリトルエンディアン
            // 2 バイト/要素（onnx.proto3 `TensorProto` 仕様）。
            let expected_bytes = expected_elements.checked_mul(2).ok_or_else(|| {
                GraphError::ElementCountOverflow {
                    tensor_name: t.name.clone(),
                }
            })?;
            if t.raw_data.len() != expected_bytes {
                return Err(GraphError::RawDataByteLenMismatch {
                    tensor_name: t.name.clone(),
                    expected_bytes,
                    actual_bytes: t.raw_data.len(),
                });
            }
            let data: Vec<half::f16> = t
                .raw_data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b))
                .collect();
            Ok(RawTensor::F16 { data, shape })
        }
        other => Err(GraphError::UnknownDataType {
            tensor_name: t.name.clone(),
            data_type: other,
        }),
    }
}

/// `ModelProto` から実行可能な内部グラフを構築する。
///
/// 呼び出し元は #78（インタープリタ基盤）・将来の codegen。initializer の復号
/// （`decode_tensor`）とノード列のトポロジカル順検証をここで完結させ、後段は
/// 「グラフは既に妥当である」前提で実装できるようにする。
///
/// 検証本体（sparse 拒否・initializer 名重複・トポロジ・グラフ出力）は
/// external data 入口専用の `build_graph_owned` と共有する
/// （`reject_sparse_initializers`・`insert_initializer`・
/// `validate_topology`。検証ロジックを二重実装しない）。本関数の挙動
/// （検査順序・エラー variant）は共有化の前後で変わらない。
pub fn build_graph(model: &ModelProto) -> Result<Graph, GraphError> {
    let g: &GraphProto = model.graph.as_ref().ok_or(GraphError::NoGraph)?;
    reject_sparse_initializers(g)?;

    let mut initializers = HashMap::new();
    for init in &g.initializer {
        let decoded = decode_tensor(init)?;
        insert_initializer(&mut initializers, &init.name, decoded)?;
    }
    validate_topology(g, &initializers)?;

    Ok(Graph {
        nodes: g.node.clone(),
        initializers,
        inputs: g.input.iter().map(|v| v.name.clone()).collect(),
        outputs: g.output.iter().map(|v| v.name.clone()).collect(),
    })
}

/// external data 入口（`external_data::build_graph_with_external_data`）
/// 専用の、`ModelProto` を所有権ごと受け取るグラフ構築（PR #2348 codex P0
/// 是正）。
///
/// [`build_graph`] と同じ検証を同じ順序で行う（sparse 拒否 → initializer を
/// 入力順に復号・名前重複検査 → トポロジ・グラフ出力検証）。違いは 2 点:
/// (1) initializer の復号を呼び出し元のクロージャ `decode_init(添字,
/// &mut TensorProto)` に委ねる（external 由来の initializer は失敗可能確保で
/// 復号し raw を即解放する。[`decode_tensor`] 自体は A6 により変更しない）。
/// 復号後は各 initializer の inline データを解放する（`model` は消費される
/// ため `Graph` から参照されない）。(2) ノード列を clone せず move する
/// （external data から inline 化した Constant 属性テンソルの `raw_data` を
/// 2 重に持たない）。
pub(super) fn build_graph_owned<F>(
    model: ModelProto,
    mut decode_init: F,
) -> Result<Graph, GraphError>
where
    F: FnMut(usize, &mut TensorProto) -> Result<RawTensor, GraphError>,
{
    let mut g: GraphProto = model.graph.ok_or(GraphError::NoGraph)?;
    reject_sparse_initializers(&g)?;

    let mut initializers = HashMap::new();
    for (idx, init) in g.initializer.iter_mut().enumerate() {
        let decoded = decode_init(idx, init)?;
        // 復号済みの inline データは以後参照しないため、ここで解放して
        // raw と復号後の要素 Vec が全 initializer 分同時に残らないようにする。
        init.raw_data = Vec::new();
        init.float_data = Vec::new();
        init.int64_data = Vec::new();
        insert_initializer(&mut initializers, &init.name, decoded)?;
    }
    validate_topology(&g, &initializers)?;

    let inputs = g.input.iter().map(|v| v.name.clone()).collect();
    let outputs = g.output.iter().map(|v| v.name.clone()).collect();
    Ok(Graph {
        nodes: g.node,
        initializers,
        inputs,
        outputs,
    })
}

/// `GraphProto.sparse_initializer` が非空なら fail-closed に拒否する
/// （[`build_graph`]・[`build_graph_owned`] 共通。initializer の decode より
/// 前に呼ぶ）。
fn reject_sparse_initializers(g: &GraphProto) -> Result<(), GraphError> {
    // sparse_initializer（tag=15）は非対応。dense initializer の decode より
    // 前に検査し、中身を一切解釈せず存在だけで fail-closed に拒否する（長さ・
    // 形状検証を先行させる原則と同じ。no-silent-skip 契約・A03／A08。#2079）。
    // `tensor_name` は `proto::cap_sparse_tensor_diag_name`（`decode_model`
    // 側の事前走査と共有する 256 バイト上限）で切り詰める。`values.name` は
    // 既に prost によって UTF-8 検証済みだが、事前走査（層 1）が報告する
    // `tensor_name` と本関数（層 2）が報告する `tensor_name` の payload を
    // 一致させるため同じ上限・同じ切り詰めロジックを適用する
    // （codex-review P2 是正。2026-09-22。「診断契約の統一」）。
    if !g.sparse_initializer.is_empty() {
        let tensor_name = g.sparse_initializer[0]
            .values
            .as_ref()
            .map(|t| cap_sparse_tensor_diag_name(t.name.as_bytes()))
            .unwrap_or_default();
        return Err(GraphError::SparseInitializerNotSupported {
            tensor_name,
            count: g.sparse_initializer.len(),
        });
    }
    Ok(())
}

/// 復号済み initializer を名前で登録する。`HashMap::insert` は同名キーを
/// 後勝ちで無言上書きするため、重複を検出して拒否する（不正な ONNX モデル。
/// Bugbot 指摘・no-silent-skip 契約）。
fn insert_initializer(
    initializers: &mut HashMap<String, RawTensor>,
    name: &str,
    decoded: RawTensor,
) -> Result<(), GraphError> {
    if initializers.insert(name.to_string(), decoded).is_some() {
        return Err(GraphError::DuplicateInitializerName {
            tensor_name: name.to_string(),
        });
    }
    Ok(())
}

/// トポロジカル順・名前衝突・グラフ出力の検証（[`build_graph`]・
/// [`build_graph_owned`] 共通。全 initializer の復号・登録後に呼ぶ）。
fn validate_topology(
    g: &GraphProto,
    initializers: &HashMap<String, RawTensor>,
) -> Result<(), GraphError> {
    // トポロジカル順の検証: 既に生成済み（initializer またはグラフ入力・前段
    // ノード出力）の名前集合を逐次拡張しながら、各ノードの入力がすべて既知か
    // 確認する。ONNX は省略可能入力を空文字列で表す規約のためスキップする。
    let mut known: HashSet<String> = initializers.keys().cloned().collect();
    // `g.input` 内部の重複のみを検出するための専用集合。`known` には
    // initializer 名が既に入っているため `known.insert` の戻り値だけでは
    // 「initializer 名との正当な重複（pre-IR-4）」と「`g.input` 内部の
    // 不正な重複」を区別できない。分離した集合で `g.input` 内部の重複のみを
    // 明示的に拒否する（no-silent-skip 契約。レビュー指摘 #77）。
    let mut seen_inputs: HashSet<&str> = HashSet::new();
    for inp in &g.input {
        if !seen_inputs.insert(inp.name.as_str()) {
            return Err(GraphError::DuplicateInputName {
                tensor_name: inp.name.clone(),
            });
        }
        known.insert(inp.name.clone());
    }
    for node in &g.node {
        for input in &node.input {
            if input.is_empty() {
                continue;
            }
            if !known.contains(input) {
                return Err(GraphError::NotTopologicallySorted {
                    node_name: node.name.clone(),
                    missing_input: input.clone(),
                });
            }
        }
        for output in &node.output {
            // ONNX は入力側と同様に省略可能出力も空文字列で表す規約
            // （Dropout の mask・MaxPool の Indices・LSTM/GRU の Y_h/Y_c 等）。
            // 複数ノードがそれぞれ末尾出力を省略した正当なモデルを
            // `DuplicateOutputName { tensor_name: "" }` として誤拒否しないよう、
            // 直前のノード入力側の空文字列スキップと対称に扱う。
            if output.is_empty() {
                continue;
            }
            // `HashSet::insert` は既存要素があっても `false` を返すのみで無言で
            // 何もしない。戻り値を捨てると「2 ノードが同じ出力名を生成」「ノード
            // 出力が既存 initializer / グラフ入力名を無言でシャドウ」を見逃す
            // （`DuplicateInitializerName` と同一の欠陥クラス。レビュー指摘）ため、
            // 挿入前に既知集合との衝突を明示的に拒否する。
            if !known.insert(output.clone()) {
                return Err(GraphError::DuplicateOutputName {
                    node_name: node.name.clone(),
                    tensor_name: output.clone(),
                });
            }
        }
    }

    // グラフ出力（`GraphProto.output`）が initializer／グラフ入力／いずれかの
    // ノード出力によって実際に生成されているかを検証する。ここを素通りすると、
    // モジュール冒頭のドキュメントコメントが謳う「後段は『グラフは既に妥当で
    // ある』前提で実装できる」という契約が破れ、存在しないテンソル名の要求が
    // #78 のインタープリタまで漏れてしまう（レビュー指摘）。
    // `g.output` 内部の重複のみを検出するための専用集合。`seen_inputs` と対称の
    // 理由（Bugbot 指摘）: `known` には initializer・グラフ入力・ノード出力の
    // 名前が既に入っており、`known.contains` だけでは重複検出ができないため
    // 分離した集合で `g.output` 内部の重複のみを明示的に拒否する。
    let mut seen_outputs: HashSet<&str> = HashSet::new();
    for output in &g.output {
        if !known.contains(&output.name) {
            return Err(GraphError::UnknownGraphOutput {
                tensor_name: output.name.clone(),
            });
        }
        if !seen_outputs.insert(output.name.as_str()) {
            return Err(GraphError::DuplicateGraphOutputName {
                tensor_name: output.name.clone(),
            });
        }
    }
    Ok(())
}
