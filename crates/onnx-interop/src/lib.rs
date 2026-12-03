//! ONNX / safetensors 相互運用層。
//!
//! `safetensors` はワイヤフォーマットの読み書きのみに用い、`tensor-core` のテンソル型への
//! マッピングは自作する。ONNX の protobuf デコードは `prost` の手書き derive で行い、
//! `protoc` へのビルド時依存（`prost-build`）は使わない（`.claude/rules/deps-policy.md`）。
//! 外部フォーマットは長さ・形状の検証を先に行い不正入力を弾く（OWASP A03）。
//!
//! ## モジュール構成
//!
//! - [`st_load`]: safetensors → `Tensor<f32>`。キー不足は [`st_load::LoadError::MissingKeys`]。
//!   dtype 混在は [`st_load::load_safetensors_typed`]。
//! - [`st_save`]: [`st_load`] と対称の書き出し（暗黙アダプタなし）。
//! - `require_keys`（非公開）: ロード結果の期待キー集合の充足検査。不足は [`LoadError`] で報告。
//! - [`onnx`]: ONNX 取り込みの実体（decode・`build_graph`・[`onnx::interp::run`]）。
//!   [`onnx::export`] は逆方向、[`onnx::external_data`] は外部 `.onnx.data` を fail-closed で読む。
//! - [`ops`]: ONNX オペを `Tensor<f32>` 上の純粋関数として提供する（属性は proto 非依存の型）。
//!
//! `require_keys` を `pub mod` にすると同名のモジュールと関数が並存し `use` が両方を取り込むため、
//! 非公開にして型・関数だけ再エクスポートする。`require_keys::LoadError` と
//! [`st_load::LoadError`] は独立実装として並存する（統合整理の要否は #74 で追跡）。

pub mod onnx;
pub mod ops;
pub mod st_load;
pub mod st_save;

#[cfg(test)]
mod test_temp_dir;

mod require_keys;
pub use require_keys::{LoadError, require_keys};
