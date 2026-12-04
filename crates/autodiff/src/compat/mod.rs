//! numpy/Keras 慣習の互換 API 層の**非推奨シム**。
//!
//! 唯一のサポート対象実装は `fandhe_ai::compat` へ移設済み（`docs/compat-api-scope.md` §0・
//! `crates/facade/src/compat/`）。新規開発・ドキュメントは `fandhe_ai::compat::{array, Sequential}` を正とする。
//! 本モジュールは移設前の `fandhe_ai_autodiff::compat::{array, Sequential, SequentialVars}` を使う
//! 既存コードのソース互換だけを保つ移行期間中のシムで、公開 API パスを即時撤去しないために残す。
//!
//! - 実装は `fandhe_ai::compat` 側と意図的に重複する（`autodiff` は `facade` に依存できない〈依存方向が
//!   逆〉ため、委譲ではなくコードの複製でしかソース互換を保てない）。
//! - `Sequential::predict` は `default_ops::naive_ops()` による naive CPU 参照実装（具体バックエンド
//!   クレートに依存しない）。任意 `BackendOps` 注入経路の旧 `predict_with_ops` は
//!   `fandhe_ai::compat::Sequential` 側で撤去済み（REQ-12「任意 `BackendOps` 実装を注入できる公開 API を
//!   設けない」）のため、本シムでも復元しない（`docs/compat-api-scope.md` §2）。
//! - 撤去予定: `fandhe_ai::compat` への移行が完了し利用実績が確認でき次第、別イシューで本モジュールごと
//!   削除する（`.claude/rules/out-of-scope-tracking.md` 対象）。
//!
//! 配置: `Sequential` は `nn::Linear`／`nn::Module` に依存し、`tensor-core` は `autodiff` に依存できない
//! （循環する）ため `autodiff` 配下に置く（`docs/compat-api-scope.md` §4.1）。

mod array;
mod sequential;

#[allow(deprecated)] // 非推奨シム自身の再エクスポート（本モジュール doc 参照）。
pub use array::{ArrayData, array};
#[allow(deprecated)]
pub use sequential::{Sequential, SequentialVars};
