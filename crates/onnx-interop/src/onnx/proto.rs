//! ONNX protobuf メッセージの手書き `prost::Message` 実装（部分実装）。
//!
//! `prost-build`（`protoc` へのビルド時依存）は使わず、必要なメッセージだけをフィールド番号を
//! 一致させた `#[derive(prost::Message)]` 構造体として手書きする（OWASP A06 のサプライチェーン
//! 縮小）。番号の出典は `onnx==1.22.0` 同梱の `onnx/onnx.proto`。
//!
//! `prost::Message::decode` は未宣言のフィールド番号を読み飛ばすため、`TypeProto`・
//! `AttributeProto` の `g`／`graphs`（サブグラフ属性）等、使わないメッセージは定義しない。
//! 例外として `GraphProto.sparse_initializer`（tag=15）は、無言スキップが no-silent-skip 契約に
//! 反するため存在検出のためだけに宣言する（`graph::build_graph` が非空を fail-closed に拒否）。
//! `TensorProto.external_data`（tag=13）・`data_location`（tag=14）は `onnx::external_data`
//! だけが解釈する（`docs/onnx-external-data-decision.md`）。
//!
//! **メモリ増幅対策**（security.md A03）: sparse payload を完全展開すると、非空検査より前に
//! メモリ枯渇（DoS）を招くため 2 層で防ぐ。
//! 1. 主対策: [`decode_model`] は `ModelProto::decode` の**前**に、`prost::encoding` の公開
//!    プリミティブだけの bounded なワイヤスキャン（`prescan_sparse_initializer`）で
//!    `sparse_initializer` の存在を検出し、検出時は [`DecodeModelError::
//!    SparseInitializerNotSupported`] で拒否する。検出**後**に不正な形式に遭遇しても「検出済み」を
//!    優先し `decode` へフォールバックしない（巨大な `values.name` の直後に不正フィールドを置く
//!    迂回で層 2 の縮小前に巨大確保を誘発できるため）。未検出のままなら `decode` へ委ねる。
//! 2. 多層防御（`ModelProto::decode` を直接呼ぶ経路）: `SparseTensorProto.values` は `name`
//!    （tag=8）のみの [`SparseTensorValueName`] として decode し、`raw_data` 等は読み飛ばす。

use std::fmt;

use prost::Message;
use prost::bytes::Buf;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};

/// ONNX モデル全体（`.onnx` ファイルのトップレベルメッセージ）。
///
/// `graph.rs::build_graph` の入力。
#[derive(Clone, PartialEq, Message)]
pub struct ModelProto {
    #[prost(int64, tag = "1")]
    pub ir_version: i64,
    #[prost(string, tag = "2")]
    pub producer_name: String,
    #[prost(message, optional, tag = "7")]
    pub graph: Option<GraphProto>,
    /// このモデルが要求する opset（ドメイン・バージョンの組。複数ドメインを持つモデルもありうる
    /// ため `repeated`）。decode 方向では参照されず（インタープリタは `op_type` 名で直接
    /// ディスパッチする）、export 方向（`onnx::export::build_model_proto`）が書き込む。
    #[prost(message, repeated, tag = "8")]
    pub opset_import: Vec<OperatorSetIdProto>,
}

/// モデルが要求する opset の 1 エントリ（ドメイン・バージョンの組）。
/// `ModelProto.opset_import`（tag=8）の要素型。
#[derive(Clone, PartialEq, Message)]
pub struct OperatorSetIdProto {
    /// opset のドメイン。既定 opset は空文字列（`onnx==1.22.0` の慣習。
    /// `ExportOptions::default()` も同じ既定値を使う）。
    #[prost(string, tag = "1")]
    pub domain: String,
    /// opset バージョン番号。
    #[prost(int64, tag = "2")]
    pub version: i64,
}

/// 計算グラフ本体。ONNX 仕様は `node` がトポロジカル順であることを要求するが、
/// 本クレートはこれを信頼せず `graph::build_graph` で自前検証する。
#[derive(Clone, PartialEq, Message)]
pub struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    pub node: Vec<NodeProto>,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(message, repeated, tag = "5")]
    pub initializer: Vec<TensorProto>,
    #[prost(message, repeated, tag = "11")]
    pub input: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    pub output: Vec<ValueInfoProto>,
    /// 中間テンソルの型・形状ヒント（ONNX 仕様上は任意）。`graph::build_graph` は読まず
    /// （`Graph` は保持しない）、export 方向（`onnx::export`）は常に空のまま書き出す。
    #[prost(message, repeated, tag = "13")]
    pub value_info: Vec<ValueInfoProto>,
    /// sparse 形式の initializer。本クレートは非対応（`docs/tensor-core-sparse-complex-decision.md`）
    /// で、中身は解釈しない。decode 方向では非空なら `graph::build_graph` が
    /// `GraphError::SparseInitializerNotSupported` で fail-closed に拒否する（無言スキップに
    /// 委ねると no-silent-skip 契約〈A03／A08〉に反するため、存在検出のためだけに宣言する）。
    /// export 方向（`onnx::export`）は常に空のまま書き出す。
    #[prost(message, repeated, tag = "15")]
    pub sparse_initializer: Vec<SparseTensorProto>,
}

/// sparse 形式テンソル（COO 形式: `values`・`indices`・`dims`）。
///
/// **検出専用**（`GraphProto.sparse_initializer` の非空検査のためだけに宣言する）。`values` の
/// `name` 以外・`indices`・`dims` は decode も解釈もしない（`docs/tensor-core-sparse-complex-decision.md`
/// REQ-9）。番号の出典は `onnx/onnx.proto`（`SparseTensorProto{ values: TensorProto tag=1,
/// indices: TensorProto tag=2, dims: repeated int64 tag=3 }`）。
///
/// `values` を `TensorProto` ではなく [`SparseTensorValueName`] にするのはメモリ増幅対策: 全体を
/// decode すると非信頼入力の `raw_data`/`float_data`/`int64_data` まで展開されるため、診断に使う
/// `name`（tag=8）のみを宣言した軽量型にする。`indices`・`dims` は未宣言で prost に読み飛ばさせる。
#[derive(Clone, PartialEq, Message)]
pub struct SparseTensorProto {
    /// 非ゼロ要素の値。`graph::build_graph` は `values.name` をエラー診断用のテンソル名として
    /// 使うのみ。
    #[prost(message, optional, tag = "1")]
    pub values: Option<SparseTensorValueName>,
}

/// `SparseTensorProto.values`（本来は `TensorProto`）から `name`（tag=8）のみを取り出す軽量
/// probe 型。`raw_data` 等を未宣言のまま prost の自動スキップに委ね、非信頼入力の巨大な
/// sparse payload を構造体へ展開しない（メモリ枯渇 DoS 対策。`SparseTensorProto` 参照）。
#[derive(Clone, PartialEq, Message)]
pub struct SparseTensorValueName {
    #[prost(string, tag = "8")]
    pub name: String,
}

/// 演算グラフの 1 ノード（1 オペレータ呼び出し）。
#[derive(Clone, PartialEq, Message)]
pub struct NodeProto {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op_type: String,
    #[prost(message, repeated, tag = "5")]
    pub attribute: Vec<AttributeProto>,
    #[prost(string, tag = "7")]
    pub domain: String,
}

/// ノード属性（オペレータのパラメータ）。本クレートが使うフィールドのみ部分定義。
#[derive(Clone, PartialEq, Message)]
pub struct AttributeProto {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(float, tag = "2")]
    pub f: f32,
    #[prost(int64, tag = "3")]
    pub i: i64,
    #[prost(bytes, tag = "4")]
    pub s: Vec<u8>,
    #[prost(message, optional, tag = "5")]
    pub t: Option<TensorProto>,
    #[prost(float, repeated, tag = "7")]
    pub floats: Vec<f32>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
    #[prost(int32, tag = "20")]
    pub r#type: i32,
}

/// テンソル（initializer／定数）の protobuf 表現。`graph::decode_tensor` が
/// `RawTensor` へ復号する前段。
///
/// `external_data`（tag=13）・`data_location`（tag=14）を宣言する。PyTorch の既定 exporter
/// は initializer を external data（`data_location = EXTERNAL` + `.onnx.data` への
/// `location`/`offset`/`length`）として出力するため、未宣言だと prost が無言でスキップし
/// `graph::decode_tensor` が「data が一つも埋まっていない」として拒否する。これらを解釈するのは
/// `graph::build_graph_with_external_data` 経由の入口だけで、バイト列入口
/// （`decode_model` → `build_graph`）は `raw_data`/`float_data`/`int64_data` のみを見る。
#[derive(Clone, PartialEq, Message)]
pub struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub data_type: i32,
    #[prost(float, repeated, tag = "4")]
    pub float_data: Vec<f32>,
    #[prost(int64, repeated, tag = "7")]
    pub int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes, tag = "9")]
    pub raw_data: Vec<u8>,
    /// external data の位置情報（`key`/`value` の組。許容キーは `location`
    /// （必須）・`offset`・`length`。`checksum` は本クレートでは非対応で
    /// fail-closed に拒否する。`data_location == EXTERNAL` のときのみ
    /// 意味を持つ（`external_data::resolve_external_data` 参照）。
    #[prost(message, repeated, tag = "13")]
    pub external_data: Vec<StringStringEntryProto>,
    /// `data_location::DEFAULT`（inline）または `data_location::EXTERNAL`
    /// （`external_data` 参照が必要）。それ以外の値は
    /// `ExternalDataError::InvalidDataLocation` で拒否する
    /// （`external_data::resolve_external_data` 経由の場合のみ）。
    #[prost(int32, tag = "14")]
    pub data_location: i32,
}

/// `TensorProto.external_data` の 1 エントリ（key/value 文字列の組）。出典は `onnx/onnx.proto`
/// （`StringStringEntryProto{ key: string tag=1, value: string tag=2 }`）。
#[derive(Clone, PartialEq, Message)]
pub struct StringStringEntryProto {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(string, tag = "2")]
    pub value: String,
}

/// グラフ入出力の名前（型情報 `TypeProto` は未使用のため意図的に定義しない）。
#[derive(Clone, PartialEq, Message)]
pub struct ValueInfoProto {
    #[prost(string, tag = "1")]
    pub name: String,
}

/// onnx.proto3 `TensorProto.DataType`（本クレートが扱う値のみ抜粋）。
/// 未対応の値は `graph::decode_tensor` が `GraphError::UnknownDataType` で拒否する
/// （無言 skip は A03〈インジェクション／不正入力〉の観点で禁止。security.md）。
pub mod data_type {
    pub const FLOAT: i32 = 1;
    pub const INT64: i32 = 7;
    pub const BOOL: i32 = 9;
    pub const FLOAT16: i32 = 10;
}

/// onnx.proto3 `TensorProto.DataLocation`。`external_data::resolve_external_data` のみが参照する。
pub mod data_location {
    /// `raw_data`／`float_data`／`int64_data` にインラインで値を持つ（既定）。
    pub const DEFAULT: i32 = 0;
    /// `external_data`（`location`/`offset`/`length`）が指す外部ファイルに
    /// 値を持つ。
    pub const EXTERNAL: i32 = 1;
}

/// onnx.proto3 `AttributeProto.AttributeType`（本クレートが書き出す値のみ抜粋。出典は
/// `onnx==1.22.0` 同梱の `onnx/onnx.proto`）。`onnx::export` が `AttributeProto.r#type` を
/// 設定する際に使う。
pub mod attribute_type {
    pub const FLOAT: i32 = 1;
    pub const INT: i32 = 2;
    pub const STRING: i32 = 3;
    pub const TENSOR: i32 = 4;
    pub const FLOATS: i32 = 6;
    pub const INTS: i32 = 7;
}

/// `decode_model` のエラー型。`prost::DecodeError`（壊れたバイト列）に加え、`ModelProto::decode`
/// の**前**の bounded 事前走査が `GraphProto.sparse_initializer` を検出した専用分岐を持つ。
/// この分岐は `graph::build_graph` の `GraphError::SparseInitializerNotSupported` と同一の診断情報
/// （`tensor_name`・`count`）を運び、facade は `OnnxError::SparseInitializerNotSupported` へ
/// そのまま写像する。
#[derive(Debug)]
pub enum DecodeModelError {
    /// `ModelProto::decode` 自体の失敗（壊れたバイト列・不正なワイヤ
    /// フォーマット等）。
    Wire(prost::DecodeError),
    /// bounded 事前走査で `sparse_initializer`（tag=15）の非空を検出し、
    /// `ModelProto::decode` を呼ぶ前に fail-closed で拒否した。
    SparseInitializerNotSupported { tensor_name: String, count: usize },
}

impl fmt::Display for DecodeModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeModelError::Wire(e) => write!(f, "{e}"),
            DecodeModelError::SparseInitializerNotSupported { tensor_name, count } => write!(
                f,
                "sparse_initializer は非対応（tensor={tensor_name}・count={count}）: sparse テンソルは対象外のため fail-closed に拒否"
            ),
        }
    }
}

impl std::error::Error for DecodeModelError {}

/// `ModelProto::decode` への薄い委譲入口。
///
/// facade は依存面を絞るため `prost` へ直接依存せず、この関数だけを経由して `.onnx` バイト列を
/// 復号する。検証（dims 非負・要素数整合・トポロジカル順等）は本関数の責務外で、後続の
/// `graph::build_graph` が担う。
///
/// **`sparse_initializer` の早期 fail-closed 拒否**: `ModelProto::decode` を呼ぶ前に
/// `prescan_sparse_initializer` で `GraphProto.sparse_initializer`（tag=15）の存在だけを
/// bounded に検出し、検出時は `ModelProto` を構築せず
/// [`DecodeModelError::SparseInitializerNotSupported`] を返す（冒頭コメント「メモリ増幅対策」参照）。
/// 検出は走査中の後続の不正な形式より優先される。
pub fn decode_model(bytes: &[u8]) -> Result<ModelProto, DecodeModelError> {
    if let PrescanOutcome::Found { tensor_name, count } = prescan_sparse_initializer(bytes) {
        return Err(DecodeModelError::SparseInitializerNotSupported { tensor_name, count });
    }
    ModelProto::decode(bytes).map_err(DecodeModelError::Wire)
}

/// [`prescan_sparse_initializer`] の三値判定結果（「検出後に走査が不正な形式へ遭遇した」場合も
/// 検出結果を保つため、`Option` ではなく 3 値にする）。
enum PrescanOutcome {
    /// 走査全体が正常に完了し、`sparse_initializer` は 1 件も出現しなかった。
    NotFound,
    /// `sparse_initializer`（tag=15）を 1 件以上検出した。以降に不正な形式に遭遇しても
    /// 検出は確定する（`count` は存在した件数の下界）。
    Found { tensor_name: String, count: usize },
    /// `sparse_initializer` を 1 件も検出しないまま、走査が不正な形式（バッファ終端超過・未対応
    /// wire type 等）で継続不能になった。「なし」と断定できないため `decode_model` は
    /// `ModelProto::decode` へフォールバックする。
    Indeterminate,
}

/// `ModelProto::decode` より前に `GraphProto.sparse_initializer`（tag=15）の存在だけを
/// bounded に検出する事前走査（主対策。冒頭コメント「メモリ増幅対策」参照）。
///
/// `prost::encoding` の公開プリミティブだけで、`ModelProto` -> 各 `graph`（tag=7）->
/// 直下の `sparse_initializer`（tag=15）の固定 3 階層を歩く（再帰しないためスタック消費は定数）。
/// 同一の非 repeated メッセージフィールドはマージされるため、`graph` の全出現を走査して
/// 出現数を合算する（分割した入力の見逃しを防ぐ）。length-delimited の長さは残りバッファ長と
/// 必ず照合する。
///
/// 検出は走査の成否に優先する: `count > 0` なら、検出後に不正な形式で打ち切られても
/// [`PrescanOutcome::Found`] を返し、`ModelProto::decode` へは絶対にフォールバックしない。
/// フォールバックすると、巨大な `values.name`（構造体側は長さ上限なしで decode）の直後に
/// 不正フィールドを置くだけで層 2 の縮小策を迂回でき、拒否の確定前に巨大確保が起きる。
/// `count == 0` のまま打ち切られた場合のみ [`PrescanOutcome::Indeterminate`] を返し、
/// `ModelProto::decode` が同じ入力を独立に検証して拒否することに委ねる。
///
/// `tensor_name` は「出現順で最初の要素」の `values.name`（tag=1 内の tag=8）だけを bounded に
/// 読んだもので、`graph::build_graph` の `g.sparse_initializer[0]` と同じ意味。無ければ空文字列
/// のまま確定し、2 番目以降は探さない。[`cap_sparse_tensor_diag_name`] で切り詰め、複数回出現は
/// 後勝ちマージに従い最後を採用する。
fn prescan_sparse_initializer(bytes: &[u8]) -> PrescanOutcome {
    let mut buf: &[u8] = bytes;
    let mut count = 0usize;
    let mut first_name: Option<String> = None;
    let mut first_recorded = false;
    // 走査ループを `Option<()>` のクロージャへ閉じ込め、`?` による早期離脱をこのクロージャに
    // 限定する。離脱後も `count`・`first_name`（`&mut` 経由で更新）が呼び出し元に残る。
    let scan_completed = (|| -> Option<()> {
        while buf.has_remaining() {
            let (tag, wire_type) = decode_key(&mut buf).ok()?;
            match wire_type {
                WireType::LengthDelimited => {
                    let field_bytes = take_length_delimited(&mut buf)?;
                    if tag == 7 {
                        scan_graph_bytes_for_sparse_initializer(
                            field_bytes,
                            &mut count,
                            &mut first_name,
                            &mut first_recorded,
                        )?;
                    }
                }
                _ => skip_field(wire_type, tag, &mut buf, DecodeContext::default()).ok()?,
            }
        }
        Some(())
    })()
    .is_some();

    if count > 0 {
        // 検出は走査の成否より優先する（関数 doc 参照）。
        PrescanOutcome::Found {
            tensor_name: first_name.unwrap_or_default(),
            count,
        }
    } else if scan_completed {
        PrescanOutcome::NotFound
    } else {
        PrescanOutcome::Indeterminate
    }
}

/// `prescan_sparse_initializer` から呼ばれる。`GraphProto` 直下（再帰しない）を走査し、
/// `sparse_initializer`（tag=15）の出現ごとに `count` を加算し、出現順で最初の 1 件からだけ
/// `values.name` を `first_name` へ格納する。`first_recorded` は「最初の要素を処理済みか」の
/// 追跡で、`first_name.is_none()` では代替できない（最初の要素が無名だと 2 番目以降まで探し、
/// `graph::build_graph` の `g.sparse_initializer[0]` 基準の `tensor_name` と食い違う）。
fn scan_graph_bytes_for_sparse_initializer(
    bytes: &[u8],
    count: &mut usize,
    first_name: &mut Option<String>,
    first_recorded: &mut bool,
) -> Option<()> {
    let mut buf: &[u8] = bytes;
    while buf.has_remaining() {
        let (tag, wire_type) = decode_key(&mut buf).ok()?;
        match wire_type {
            WireType::LengthDelimited => {
                let field_bytes = take_length_delimited(&mut buf)?;
                if tag == 15 {
                    *count += 1;
                    if !*first_recorded {
                        *first_recorded = true;
                        *first_name = scan_sparse_tensor_bytes_for_values_name(field_bytes);
                    }
                }
            }
            _ => skip_field(wire_type, tag, &mut buf, DecodeContext::default()).ok()?,
        }
    }
    Some(())
}

/// `SparseTensorProto` 直下を走査し `values`（tag=1）の中身を取り出して
/// `scan_tensor_bytes_for_name` へ渡す。`indices`・`dims` には踏み込まない。
///
/// `values` が複数回出現した場合は protobuf の後勝ちマージに従い最後の出現を採用する。
/// 最初の出現で `return` すると、`ModelProto::decode` を直接呼ぶ経路（層 2）の `tensor_name`
/// と事前走査（層 1）の `tensor_name` が、複数回出現する不正な入力で食い違いうる。
fn scan_sparse_tensor_bytes_for_values_name(bytes: &[u8]) -> Option<String> {
    let mut buf: &[u8] = bytes;
    let mut last: Option<String> = None;
    while buf.has_remaining() {
        let (tag, wire_type) = decode_key(&mut buf).ok()?;
        match wire_type {
            WireType::LengthDelimited => {
                let field_bytes = take_length_delimited(&mut buf)?;
                if tag == 1 {
                    // 後勝ちマージ: この出現に `name` が無ければ先の出現の `last` を保持する。
                    if let Some(name) = scan_tensor_bytes_for_name(field_bytes)? {
                        last = Some(name);
                    }
                }
            }
            _ => skip_field(wire_type, tag, &mut buf, DecodeContext::default()).ok()?,
        }
    }
    last
}

/// `sparse_initializer` の診断用テンソル名の共通の長さ上限（バイト単位。UTF-8 境界は考慮しない）。
/// 事前走査（層 1）と `graph::build_graph`（層 2）が [`cap_sparse_tensor_diag_name`] 経由で
/// 同じ上限を使い、両経路の `tensor_name` payload を一致させる。
pub(crate) const SPARSE_TENSOR_NAME_DIAG_CAP: usize = 256;

/// `sparse_initializer` の診断名（`values.name`）を [`SPARSE_TENSOR_NAME_DIAG_CAP`] バイトへ
/// 切り詰める。`String::from_utf8_lossy` を経由するため、UTF-8 境界を跨ぐ位置では置換文字
/// （U+FFFD）になる。事前走査（生バイト列）と `graph::build_graph`（検証済み `String`）の
/// どちらも同一バイト列なら同一出力になる。
pub(crate) fn cap_sparse_tensor_diag_name(bytes: &[u8]) -> String {
    let cap = bytes.len().min(SPARSE_TENSOR_NAME_DIAG_CAP);
    String::from_utf8_lossy(&bytes[..cap]).into_owned()
}

/// `TensorProto` 直下を走査し `name`（tag=8）だけを取り出す。`raw_data`・packed
/// `float_data`/`int64_data`・`dims`・`data_type` には踏み込まず `skip_field` で読み飛ばす
/// （メモリ増幅対策の核心）。
///
/// `name` が複数回出現した場合は protobuf の後勝ちマージに従い、全出現を走査して最後を採用する。
/// 走査が不正入力で失敗した場合は `None` を返すが、呼び出し元は `count` を加算済みのため
/// `PrescanOutcome::Found` 判定には影響せず、診断名が空文字列になるだけ。
fn scan_tensor_bytes_for_name(bytes: &[u8]) -> Option<Option<String>> {
    let mut buf: &[u8] = bytes;
    let mut last: Option<String> = None;
    while buf.has_remaining() {
        let (tag, wire_type) = decode_key(&mut buf).ok()?;
        match wire_type {
            WireType::LengthDelimited => {
                let field_bytes = take_length_delimited(&mut buf)?;
                if tag == 8 {
                    last = Some(cap_sparse_tensor_diag_name(field_bytes));
                }
            }
            _ => skip_field(wire_type, tag, &mut buf, DecodeContext::default()).ok()?,
        }
    }
    Some(last)
}

/// length-delimited フィールドの中身を、残りバッファ長と照合したうえで取り出す（`buf` は
/// その分だけ前進する）。長さがバッファ終端を超える場合は不正入力として `None`
/// （`prescan_sparse_initializer` は打ち切り時点までの `count` を優先する）。
fn take_length_delimited<'b>(buf: &mut &'b [u8]) -> Option<&'b [u8]> {
    let len = decode_varint(buf).ok()?;
    let len = usize::try_from(len).ok()?;
    if len > buf.remaining() {
        return None;
    }
    let field_bytes = &buf[..len];
    buf.advance(len);
    Some(field_bytes)
}

/// `ModelProto::encode_to_vec` への薄い委譲入口（`decode_model` と対称の書き出し方向）。
/// facade と本クレート内テストが `prost::Message` を都度 `use` せず済むよう公開する
/// （`docs/facade-onnx-export-exposure-decision.md`）。
pub fn encode_model(model: &ModelProto) -> Vec<u8> {
    model.encode_to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `encode_model` -> `decode_model` の往復が構造的に等価（`PartialEq` derive）であることを
    /// 最小構成の `ModelProto` で確認する。
    #[test]
    fn encode_then_decode_roundtrips() {
        let model = ModelProto {
            ir_version: 7,
            producer_name: "fandhe-ai-test".to_string(),
            graph: Some(GraphProto {
                node: Vec::new(),
                name: "g".to_string(),
                initializer: Vec::new(),
                input: Vec::new(),
                output: Vec::new(),
                value_info: Vec::new(),
                sparse_initializer: Vec::new(),
            }),
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 18,
            }],
        };

        let bytes = encode_model(&model);
        let decoded = decode_model(&bytes).expect("decode は成功するはず");

        assert_eq!(decoded, model);
    }

    /// 壊れたバイト列（有効な protobuf ワイヤフォーマットではない）を渡すと
    /// `Err` で fail-closed に拒否されることを確認する（no-silent-skip
    /// 契約。`onnx::graph`／`onnx::interp` と同じ方針）。
    #[test]
    fn decode_rejects_garbage_bytes() {
        // タグ 1（varint）を宣言しつつ後続 varint を打ち切る不完全なバイト列。
        let garbage = [0x08u8, 0xffu8];
        let result = decode_model(&garbage);
        assert!(
            result.is_err(),
            "壊れたバイト列を decode_model が受理してしまった"
        );
    }
}
