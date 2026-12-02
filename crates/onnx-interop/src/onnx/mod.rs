//! ONNX 自前取り込みの構成要素。
//!
//! - `proto`: protobuf デコード（`prost` 手書き derive、`protoc` 非依存）
//! - `graph`: `ModelProto` -> 内部グラフ表現（トポロジカル順検証・initializer 復号）
//! - `interp`: グラフ実行インタープリタ（`Graph` のノード列を `ops::*` へディスパッチ。import 対応 36 op）
//! - `export`: 内部 `Graph` -> `ModelProto` への降下（`graph` の逆方向）。`export_ops` の
//!   `check_exportable` を経由して組み立てる
//! - `export_ops`: export allowlist（`SUPPORTED_OP_TYPES`）の 26 op の逆マッピング
//!   （`ExportOp` -> `NodeProto`）。import（36 op）と export（26 op）の対応数は非対称で、
//!   allowlist 外の op を含むグラフの export は `OnnxError::UnsupportedOp` で拒否する
//!   （無言 skip しない。`docs/onnx-export-op-mapping.md` §8 参照）
//! - `export_nn`: `Module` の層列（`Linear`／`ReLU` 限定）から `export` が受け取れる `Graph` を組み立てる橋渡し
//! - `external_data`: external data（外部 `.onnx.data`）を fail-closed で読む import 入口
//!   （`build_graph_with_external_data`）
//!
//! `external_data`・`export_nn` は本クレート内部限定で facade へ再エクスポートせず、facade の
//! `OnnxModel::from_path`／`from_sequential` が薄く委譲する。

pub mod autograd;
pub mod export;
pub mod export_nn;
pub mod export_ops;
// external data（外部 `.data` ファイル）を fail-closed で読む import 入口。
// 本クレート内部限定で、facade の `OnnxModel::from_path` が薄く委譲する
// （`docs/compat-api-scope.md` §5 参照）。
pub mod external_data;
// テンソル本体（宣言長・dims の積で巨大化しうるバッファ）の失敗可能確保ヘルパ（非公開。
// security.md A04）。`external_data`・`interp`・`autograd`・`export` が共有し、確保失敗を
// 各モジュールの型付きエラーへ写像する（`docs/onnx-external-data-decision.md` 4.3 節）。
mod fallible_alloc;
pub mod graph;
pub mod interp;
// `interp::run_with_ops` が使う `BackendOps` 経由の device 実行ヘルパ（非公開）。
mod interp_device;
// `interp` のディスパッチ表が委譲する追加 8 op（`Clip`／`Tanh`／`Gelu`／
// `Where`／`Expand`／`ReduceMean`／`Pad`／`Resize`）。facade 公開面には出さない。
mod interp_ext;
pub mod proto;
