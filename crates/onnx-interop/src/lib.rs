//! ONNX / safetensors 相互運用層。
//!
//! `safetensors` はワイヤフォーマットの読み書きのみに用い、`tensor-core` のテンソル型への
//! マッピングは自作する。ONNX の protobuf デコードは `prost` を用いるが、`prost-build`
//! （`protoc` へのビルド時依存）は使わず手書き derive で取り込む（PoC-v2-6。
//! `.claude/rules/deps-policy.md`）。外部フォーマットのパースは長さ・形状の検証を先に行い
//! 不正入力を弾く（OWASP A03。`.claude/rules/security.md`）。
//!
//! ## モジュール構成
//!
//! - [`st_load`]: safetensors パース → `tensor-core::Tensor<f32>` へのマッピング
//!   （TASK-7.1a・#73・REQ-7）。PyTorch で保存した重みファイルのロード経路を提供する。
//!   キー不足時は [`st_load::LoadError::MissingKeys`] で報告する。
//!   dtype 混在の読込は [`st_load::load_safetensors_typed`]・
//!   [`st_load::load_safetensors_typed_from_bytes`]・[`st_load::require_keys_typed`]・
//!   [`st_load::SafetensorsTensor`]・[`st_load::SafetensorsDtype`]（イシュー #3845）。書出側は
//!   [`st_save::save_safetensors_typed`]・[`st_save::save_safetensors_typed_to_bytes`]（イシュー #3846）。
//!   `&str`・`String` を渡せる `impl AsRef<Path>` 版の入口は [`st_load::load_safetensors_f32_from_path`]・
//!   [`st_load::load_safetensors_typed_from_path`]・[`st_save::save_safetensors_f32_to_path`]・
//!   [`st_save::save_safetensors_typed_to_path`]（イシュー #4351。既存関数は不変）。
//!   [`st_load::LoadError`]・[`st_load::load_safetensors_f32`]・
//!   [`st_load::load_safetensors_f32_from_bytes`]・[`st_load::require_keys`]
//!   は `fandhe-ai::interop::safetensors` として facade から再エクスポート
//!   済み（イシュー #2019。`docs/facade-safetensors-exposure-decision.md`
//!   §11）。
//! - `require_keys`（非公開。TASK-7.1b・イシュー #74）は safetensors ロード結果の
//!   キーマップに対する期待キー集合の充足検査を提供する。キー不足を無言 skip せず
//!   型付きエラー（[`LoadError`]）で報告する（v1 PoC-6 詰まりポイント #2 対策。詳細は
//!   `require_keys` モジュールのドキュメンテーションコメント参照）。
//! - [`onnx`]: ONNX 取り込みの実体（protobuf デコード・内部グラフ構築・グラフ実行
//!   インタープリタ）。spec 根拠: `docs/spec/05-tasks.md` TASK-7.2a〜7.2b、REQ-7。
//!   [`onnx::interp::run`] は `onnx::graph::build_graph` が構築した `Graph` を
//!   `op_type` 名で [`ops`] へディスパッチして実行する（TASK-7.2b・#78）。
//!   ONNX import（decode→build_graph→run）は
//!   `fandhe-ai::interop::onnx`（`OnnxModel`／`OnnxValue`／`OnnxError`）として
//!   facade から公開済み（イシュー #2017。`docs/facade-onnx-import-exposure-
//!   decision.md`）。[`onnx::proto::decode_model`]／[`onnx::proto::encode_model`]
//!   は facade が本クレートの `prost` 依存を直接持たずに ONNX バイト列を
//!   復号・書き出しできるようにする薄い入口（同 issue）。
//!   [`onnx::external_data`] は ONNX external data（外部 `.onnx.data`
//!   ファイル）の initializer 読み込みに fail-closed で対応する
//!   `onnx-interop` 内部限定の入口（モジュール自体は facade へ再エクス
//!   ポートしないが、`fandhe-ai::interop::onnx::OnnxModel::from_path`
//!   〈2026-09-28 ユーザー承認・実施済み〉が薄く委譲して呼ぶ。イシュー
//!   #2347）。
//! - [`ops`]（TASK-7.2c・#79 / TASK-7.3a・#82 / TASK-7.3b・#83 / TASK-7.3c・#84 /
//!   TASK-7.3d・#85）: ONNX オペを `tensor-core::Tensor<f32>` 上の純粋関数として提供する。
//!   8 オペ（`Gemm`／`Relu`／`Sigmoid`／`Shape`／`Gather`／`Unsqueeze`／`Concat`／`Slice`）に
//!   加え MVP 算術オペ（`Add`／`Mul`／`Div`／`Mod`／`Sqrt`／`Constant`）・MVP 形状操作
//!   オペ（`Cast`／`Reshape`／`Squeeze`／`Transpose`）・Attention 系オペ（`MatMul`／
//!   `Softmax`／`Erf`。TASK-7.3c・#84）・`LayerNormalization`（TASK-7.3d・#85）を含む。
//!   `ops` は「入力テンソル＋属性 → 出力テンソル」の単体演算のみを扱う。属性は proto
//!   由来の型に依存しないプレーンな Rust 構造体・スライスとして受け取り、デコード層の
//!   実装順序に依存しない。TASK-7.2 の 8 オペは [`onnx::interp`] がグラフ実行から
//!   到達可能な状態まで結線済み（TASK-7.2b・#78）。TASK-7.3 系 14 オペのディスパッチ
//!   結線は #274 で追跡する。8 オペの単体テスト・PoC-v2-6 数値突合（ONNX 経路）は
//!   TASK-7.2d（#80）が `crates/onnx-interop/tests/onnx_poc_v2_6_match.rs`・
//!   `tests/onnx_slice_dynamic_bounds.rs` として整備し、decode→build_graph→run の
//!   全経路突合は `tests/onnx_interp.rs`（TASK-7.2b・#78）が担う（safetensors 経路の
//!   同種突合は `tests/st_poc_v2_6_match.rs`・#75）。[`onnx::export`] は逆方向
//!   （内部グラフ表現 `onnx::graph::Graph` -> `GraphProto`／`ModelProto`）の
//!   構造的な組み立てを担う（イシュー #1772）。`onnx-interop`（公開名
//!   `fandhe-ai-onnx-interop`）は crates.io 公開対象クレート（イシュー #1963
//!   で公開準備完了・ユーザー承認済み）で、`onnx::export` は #2018 で
//!   `fandhe_ai::interop::onnx::{OnnxModel::to_bytes, OnnxModel::to_path,
//!   OnnxExportOptions}`（import 済みモデルの roundtrip export ラッパー
//!   限定。`compat::Sequential`／`nn` -> `ExportNode` 橋渡しは対象外）
//!   として facade へ公開済み（`docs/facade-onnx-export-exposure-
//!   decision.md`）。
//! - [`st_save`]: `tensor-core::Tensor<f32>` → safetensors ワイヤフォーマットへの
//!   書き出し（TASK-7.1c・#197・REQ-7）。[`st_load`] と対称の契約（暗黙アダプタを
//!   設けない・dtype は F32 のみ）を持つ保存経路。親イシュー #196 の
//!   「save→load ラウンドトリップで bit 一致」の基盤となる。
//!   [`st_save::SaveError`]・[`st_save::save_safetensors_f32`]・
//!   [`st_save::save_safetensors_f32_to_bytes`] も [`st_load`] と同じく
//!   `fandhe-ai::interop::safetensors` として facade から再エクスポート
//!   済み（イシュー #2019）。
//!
//! `require_keys` モジュールは非公開（`mod`）とし、型・関数のみ `pub use` で
//! クレートルートへ再エクスポートする。モジュールを `pub mod` にすると
//! `fandhe_ai_onnx_interop::require_keys` がモジュール（型名前空間）と関数（値名前空間）の
//! 同名で並存し、`use fandhe_ai_onnx_interop::require_keys;` が両方を意図せずインポートして
//! 読み手（Claude を含む）を混乱させるため（イシュー #74 レビュー指摘）。
//!
//! `require_keys::LoadError`（クレートルートへ [`LoadError`] として再エクスポート）と
//! [`st_load::LoadError`] は #73／#74 それぞれの独立実装として並存する（別名前空間なので
//! 衝突はしない）。統合整理の要否はスコープ外事項としてイシュー #74 側で追跡する
//! （`.claude/rules/out-of-scope-tracking.md`）。

pub mod onnx;
pub mod ops;
pub mod st_load;
pub mod st_save;

#[cfg(test)]
mod test_temp_dir;

mod require_keys;
pub use require_keys::{LoadError, require_keys};
