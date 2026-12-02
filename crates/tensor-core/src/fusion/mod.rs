//! elementwise カーネル融合機構（REQ-12）の中間表現・連鎖検出。
//!
//! Burn／CubeCL に依存しない自作の elementwise 融合機構（`docs/spec/05-tasks.md:370`）。
//! 設計正本は `docs/fusion-graph-design.md` §2（グラフ表現）・§3.2（実体化条件）。
//!
//! - `graph`: 融合グラフの中間表現（[`graph::FusionOp`]／[`graph::FusionNodeId`]／[`graph::NodeMeta`]／
//!   [`graph::FusionNode`]／[`graph::FusionGraph`]）。検証を先行させる構築 API（`FusionGraph::push`）を持つ
//!   （OWASP A03。`.claude/rules/security.md`）。
//! - `detect`: 連鎖検出（[`detect::detect_fusion`]・[`detect::FusionDecision`]・[`detect::FusionSegment`]）。
//!   副作用なしの純関数（設計書 §3.4）。reduction（`Sum`／`Max`）と `Broadcast` はセグメント軸（`dim`）が一致する
//!   限り組み込める（RMSNorm／softmax 型の 2 パス構造を単一セグメントで表現）。`Gemm`・`Input` のみが常に境界。
//!   `MAX_FUSED_CHAIN_LEN` は elementwise ノード数のみに適用し、総数は [`MAX_FUSED_SEGMENT_NODES`] が制限する。
//! - `plan`: 融合カーネル生成向け公開 DTO（[`plan::FusionPlan`]・[`plan::FusedOpKind`]・[`plan::FusedNodeIndex`]・
//!   [`plan::FusionPlanError`]・[`plan::RowFusionMeta`]）。1 パス／2 パス判定の閾値は各バックエンドの責務。
//!   `graph` の型は `pub(crate)` のままで（設計書 §2.5）、外部 backend が融合グラフを読む唯一の経路が `plan`（設計書 §3.4）。
//!
//! `autodiff`（`Tape::push_lazy` 等）は `graph`／`detect` を経由せず、遅延ノード連鎖を直接 [`plan::FusedOpKind`] 列へ
//! 変換して [`plan::FusionPlan::from_ops`] を呼ぶ（`tensor-core` → `autodiff` の逆依存を作れないため）。
//!
//! `#![allow(dead_code)]`（配下の `graph`／`detect` へも適用）: `FusionGraph::push`・`detect::detect_fusion`・
//! `plan::FusionPlan::from_segment` は本クレート内ではテスト以外で使われず、`-D warnings`
//! （`.claude/rules/coding-rust.md`）下で dead_code 警告になるため、将来の利用者が現れるまで理由付きで許可する。

#![allow(dead_code)]
// `FusionGraph`／`detect_fusion`／`FusionPlan::from_segment` は `autodiff` 統合が経由しない構成のため
// 未使用のまま残る（`dead_code` の許可と同じ理由）。
#![allow(unused_imports)]

mod detect;
mod graph;
mod plan;

pub(crate) use detect::{
    FallbackReason, FusionDecision, FusionSegment, MIN_FUSED_CHAIN_LEN, detect_fusion,
};
// `fandhe_ai_autodiff::tape` の push 時上限適用が参照する単一真実源として `pub`（`detect.rs` の doc 参照）。
// クレートルート（`lib.rs`）で再 re-export する。`MAX_FUSED_SEGMENT_NODES` は現状クレート内利用者を持たないが、
// `MAX_FUSED_CHAIN_LEN` と対の定数として同じ可視性で揃える。
pub use detect::{MAX_FUSED_CHAIN_LEN, MAX_FUSED_SEGMENT_NODES};
pub(crate) use graph::{
    FusionGraph, FusionGraphError, FusionNode, FusionNodeId, FusionOp, NodeMeta,
};
pub use plan::{FusedNodeIndex, FusedOpKind, FusionPlan, FusionPlanError, RowFusionMeta};
