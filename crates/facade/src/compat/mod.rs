//! numpy/Keras 慣習の互換 API 層（REQ-9）。
//!
//! `autodiff` の自作コア（`Tape`/`Var`/`nn`）の上に薄いラッパーを被せ、
//! Python 慣習寄りの入口を提供する。テンソル生成は [`array`]
//! （numpy `np.array` 慣習）、レイヤー積み上げは `Sequential`
//! （Keras `Sequential` 慣習）。数値ロジック・shape 検査は一切持ち込まず
//! `tensor-core::Tensor::new`／`fandhe_ai_autodiff::nn::Module` へ委譲する（REQ-9
//! 「互換 API 層は自作コアの上の薄いラッパーに徹する」・`.claude/rules/
//! coding-rust.md`）。
//!
//! # 学習の流れ（作る → compile → fit → evaluate → predict → 保存）
//!
//! Keras 慣習の一連の流れは次の API で通る。各段階の詳細は各リンク先の doc を参照する。
//!
//! 1. **作る**: [`Sequential::new`](crate::compat::Sequential::new) に
//!    [`add_linear`](crate::compat::Sequential::add_linear) などの `add_*` を連ねる。
//! 2. **compile**: [`Sequential::compile`](crate::compat::Sequential::compile) で
//!    optimizer と [`Loss`](crate::compat::Loss) を指定する。`&mut self` を取り
//!    `Result<(), AutodiffError>` を返すため、モデル構築の後に別の文として呼び、`?` 等で
//!    エラーを処理する（メソッドチェーンの途中には置けない）。
//! 3. **fit**: [`Sequential::fit`](crate::compat::Sequential::fit) に
//!    [`FitConfig`](crate::compat::FitConfig) を渡し、エポックごとの損失を持つ
//!    [`History`](crate::compat::History) を得る。validation・callbacks・metrics が要る場合は
//!    [`fit_with_callbacks`](crate::compat::Sequential::fit_with_callbacks)／
//!    [`fit_with_metrics`](crate::compat::Sequential::fit_with_metrics) を使う。空でない
//!    `metrics` を渡すときは、`validation` に `Some((x_val, y_val))` に加えて分類ターゲット
//!    （`Tensor<i32>`）が必要になる。`None` との組み合わせや `Loss::Mse` と `Tensor<f32>` の
//!    ターゲットとの組み合わせは `InvalidArgument` になる。
//! 4. **evaluate**: [`Sequential::evaluate`](crate::compat::Sequential::evaluate) で損失を測る。
//! 5. **predict**: [`Sequential::predict`](crate::compat::Sequential::predict) で推論する。
//!    Dropout などを含むモデルで決定的な推論をしたいときは、先に
//!    [`Sequential::eval`](crate::compat::Sequential::eval) を呼ぶ。
//! 6. **保存**: [`save_model`](crate::compat::save_model)・[`load_model`](crate::compat::load_model) は
//!    `Sequential` のメソッドではなく `compat` の自由関数である。保存は unix で、復元は
//!    Linux（x86_64／aarch64）と macOS でのみ動く。それ以外の環境では
//!    `ErrorKind::Unsupported` を返す（非対応の unix では保存に成功しても復元が失敗する）。契約の詳細は `save_model` の doc を参照する。
//!
//! ```
//! use fandhe_ai::Tensor;
//! use fandhe_ai::compat::{FitConfig, Loss, Optimizer, Sequential};
//! use fandhe_ai::optim::SgdConfig;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut model = Sequential::new()
//!     .add_linear(2, 4, 1)?
//!     .add_relu()
//!     .add_linear(4, 1, 2)?;
//! let x = Tensor::new(vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], &[4, 2])?;
//! let y = Tensor::new(vec![0.0f32, 1.0, 0.5, 0.2], &[4, 1])?;
//!
//! model.compile(Optimizer::Sgd(SgdConfig::new(0.1)), Loss::Mse)?;
//! let history = model.fit(&x, &y, FitConfig::new(3, 2))?;
//! assert_eq!(history.loss.len(), 3);
//! assert!(model.evaluate(&x, &y, 4)?.is_finite());
//!
//! model.eval();
//! let pred = model.predict(&x)?;
//! assert_eq!(pred.shape(), &[4, 1]);
//!
//! // 保存・復元は対応環境（`model_save_supported`／`model_load_supported`）に限る。
//! if fandhe_ai::compat::model_save_supported() && fandhe_ai::compat::model_load_supported() {
//!     use fandhe_ai::compat::{load_model, save_model};
//!     let nanos = std::time::SystemTime::now()
//!         .duration_since(std::time::UNIX_EPOCH)?
//!         .as_nanos();
//!     let parent = std::env::temp_dir()
//!         .join(format!("fandhe_ai_doc_4345_{}_{nanos}", std::process::id()));
//!     std::fs::create_dir(&parent)?;
//!     // 失敗しても一時ディレクトリを片付けてからエラーを返すため、結果を変数に保持する。
//!     let outcome = (|| -> Result<_, Box<dyn std::error::Error>> {
//!         save_model(&model, parent.join("model"))?;
//!         let restored = load_model(parent.join("model"))?;
//!         Ok(restored.predict(&x)?)
//!     })();
//!     std::fs::remove_dir_all(&parent)?;
//!     assert_eq!(outcome?.as_slice(), pred.as_slice());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! 7. **ONNX へ書き出して入出力名で実行する**:
//!    [`OnnxModel::from_sequential`](crate::interop::onnx::OnnxModel::from_sequential) →
//!    `to_bytes` → `from_bytes` で書き出して読み直し、
//!    [`input_names`](crate::interop::onnx::OnnxModel::input_names)／
//!    [`output_names`](crate::interop::onnx::OnnxModel::output_names) で取った名前を使って
//!    `run` の feed を組み、戻り値を引く。ファイル I/O は使わない。
//!
//! ```
//! use std::collections::HashMap;
//!
//! use fandhe_ai::Tensor;
//! use fandhe_ai::compat::Sequential;
//! use fandhe_ai::interop::onnx::{OnnxExportOptions, OnnxModel, OnnxValue};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let seq = Sequential::new().add_linear(2, 3, 1)?.add_relu();
//! let bytes = OnnxModel::from_sequential(&seq)?.to_bytes(&OnnxExportOptions::default())?;
//! let model = OnnxModel::from_bytes(&bytes)?;
//!
//! let x = Tensor::<f32>::new(vec![0.1, 0.2], &[1, 2])?;
//! let mut feeds = HashMap::new();
//! for name in model.input_names() {
//!     feeds.insert(name.to_string(), OnnxValue::F32(x.clone()));
//! }
//! let outputs = model.run(feeds)?;
//! for name in model.output_names() {
//!     assert!(outputs.contains_key(name));
//! }
//! # Ok(())
//! # }
//! ```
//!
//! **サポート境界**: `facade` が唯一のサポートされる公開 API 面であり、`tensor-core`／
//! `autodiff`／`backend-*` は内部クレート（直接利用は非サポート）である。詳細・根拠は
//! `docs/compat-api-scope.md` の「サポート境界」節を参照する。
//!
//! **`predict_with_ops`（任意 `BackendOps` 注入経路）は公開面にない**（REQ-12「任意
//! `BackendOps` 実装を注入できる公開 API を設けない」・`crates/facade/tests/api_surface.rs`
//! の機械検査）。`Sequential::predict` は本クレートの [`crate::tape`]（既定 CPU・
//! `CpuBackendOps`・融合有効）で `Tape` を構築して forward する。ops を明示的に選びたい
//! 内部用途は `Sequential::forward`（`&fandhe_ai_autodiff::Tape` を受け取るだけで
//! `BackendOps` は受け取らない）へ、呼び出し元が構築した `Tape` を渡す。
//!
//! 互換レイヤ固有のロジックは本モジュールに隔離し、composition root
//! （`crate::tape`/`crate::tape_for`）へ互換慣習を漏らさない（依存方向は `compat` →
//! `crate`（composition root）／`autodiff`／`tensor_core` の一方向）。
//!
//! **対象範囲**（`docs/compat-api-scope.md` §1〜2）: レイヤーは `Sequential::add_*`
//! （`sequential.rs` 冒頭・[`crate::compat::Sequential`] 参照）が対応する種類に限る
//! （現在の集合の正は `sequential.rs` 冒頭と各 `add_*` の rustdoc）。次を提供する。
//! - 学習: 勾配取得・パラメータ更新（`sequential.rs` 冒頭 doc・`SequentialVars` 参照）。
//!   Keras 風（最小版）[`compile`](crate::compat::Sequential::compile)／
//!   [`fit`](crate::compat::Sequential::fit)／
//!   [`evaluate`](crate::compat::Sequential::evaluate)。
//! - callbacks（[`crate::compat::EarlyStopping`]／[`crate::compat::ModelCheckpoint`]／
//!   LR スケジューラ連携）・`validation_data`:
//!   [`crate::compat::Sequential::fit_with_callbacks`]（`callbacks` モジュール）。
//! - 分類 metrics（accuracy・precision・recall・F1・confusion matrix）:
//!   [`crate::compat::Sequential::fit_with_metrics`]（`metrics` モジュール）。
//! - 層構成ごとのディレクトリ保存・復元（[`crate::compat::save_model`]・
//!   [`crate::compat::load_model`]・[`crate::compat::ModelIoError`]）: `add_*` の全層
//!   （`add_module` の利用者定義層を除く）と、`compile`／`compile_with_amp` 済みの状態
//!   （loss・optimizer 内部状態・AMP）に対応する（BatchNorm の running stats も保存・復元する
//!   〈`num_batches_tracked` は非復元〉。旧世代ファイルの手動掃除・並行 save／load の
//!   非サポート・fsync 非保証の契約は [`crate::compat::save_model`] の doc を参照）。
//!
//! `DataLoader` を直接受ける `fit` 入口は対象外のままである。

mod array;
mod callbacks;
// イシュー #2665 実装・#2679 公開: Functional API（#2667 で fit・evaluate〈`functional/train.rs`〉と
// 保存・復元〈`model_io/functional_io.rs`〉を追加）。型は下の `pub use` で公開する（詳細は `functional.rs` の
// モジュール doc と `docs/facade-functional-api-decision.md` §10・§16〜§18）。モジュール自体は非公開のまま。
mod functional;
mod logger_io;
mod metrics;
mod model_io;
mod progress;
mod sequential;
mod training;

pub use array::{ArrayData, array};
pub use callbacks::{
    Callback, CsvLogger, EarlyStopping, EmaCallback, JsonLogger, LambdaCallback, LrSchedule,
    ModelCheckpoint, Monitor, MonitorMode, SwaCallback,
};
/// `Sequential::add_multihead_attention_with_config` の引数型（イシュー #2530・ルート #2499 の
/// 承認形。再エクスポートはこの 1 行のみで `api_surface.rs` が完全一致で固定する）。
pub use fandhe_ai_autodiff::nn::MultiheadAttentionConfig;
pub use functional::{FunctionalBuilder, FunctionalModel, Node};
pub use metrics::{Metrics, MetricsResult};
pub use model_io::functional_io::{load_functional_model, save_functional_model};
pub use model_io::{
    ModelIoError, load_model, model_load_supported, model_save_supported, save_model,
};
pub use sequential::{Sequential, SequentialVars};
pub use training::{
    AmpConfig, AmpDType, FitConfig, FitTarget, FitWeights, History, Loss, Optimizer, TrainStepFn,
    TrainStepOptimizer, TrainStepOutput, Verbosity,
};

/// `TryReserveError`（`Vec::try_reserve_exact` 等の確保失敗）を非アロケーションな
/// エラーへ写す共有ヘルパー（`training`・`metrics` から `super::alloc_failed()` で参照する）。
///
/// 確保失敗の直後に `format!` で `String` を確保して報告すると、実メモリ枯渇時には報告経路
/// そのものが `handle_alloc_error` 経由で abort しうる（「確保失敗は panic／abort せず `Err`
/// で伝播する」契約を報告経路自身が破る）。`AutodiffError::Shape(ShapeError::ElementCountOverflow)`
/// は unit variant でヒープ確保を伴わないため、この経路の返り値に使う。
/// 意味論の出典は `fandhe_ai_autodiff::nn::init::alloc_failed`（`pub(crate)` で facade から
/// 参照できないため同じ意味論を複製している）。
///
/// **適用範囲**: `Vec::try_reserve`／`try_reserve_exact` の失敗（`TryReserveError`）経由のみ。
/// `checked_mul` のオーバーフロー検出や長さ・shape 不一致等の意味論エラーは診断メッセージを
/// 保持する価値が上回るため対象外で、`AutodiffError::InvalidArgument(String)` を使う。
fn alloc_failed() -> crate::AutodiffError {
    crate::AutodiffError::Shape(crate::ShapeError::ElementCountOverflow)
}

/// テスト直列化用ロック（`#[cfg(test)]` 限定・クレート内限定）。プロセス
/// グローバル RNG（`manual_seed` とその状態）を操作・観測するテストと、
/// グローバル RNG を暗黙に消費するテスト（`shuffle(true)` の `fit`・学習モード
/// の dropout 等）を、facade 単体テストバイナリ内の並列実行で排他する。
/// `tensor-core::rng::global_rng_test_lock` は `pub(crate)` のため別クレート
/// からは使えず、同型の静的ロックを facade 側に置く（公開 API は変えない）。
#[cfg(test)]
pub(crate) fn global_rng_test_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    &LOCK
}
