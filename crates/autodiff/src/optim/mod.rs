//! optimizer 群（親イシュー #192「optimizer（SGD・AdamW）・gradient
//! clipping の実装」、REQ-9・TASK-9.1 系の後続）。
//!
//! `nn`（`crate::nn`）が `Tape`/`Var` に直接依存する層プリミティブを
//! 置くのに対し、本モジュールは「パラメータ `Tensor<f32>` の集合＋
//! 対応する勾配 `Tensor<f32>` の集合」から更新後パラメータを返す純粋な
//! 計算（`Tape`/`Var` に非依存）を置く。`Tape` はステップごとに生成・
//! 破棄される運用（`tape.rs`「学習ループでの運用」節）のため、
//! optimizer はテープのライフサイクルをまたいで存在できる状態
//! （momentum バッファ等）を自身で保持し、呼び出し元
//! （`nn::Linear::from_parameters` で更新後パラメータを差し替える側）は
//! 毎 step 同じ optimizer インスタンスへ `step()` を呼ぶ運用になる
//! （`nn_train_convergence.rs` のテストローカル `sgd_step`
//! （momentum 非対応の vanilla SGD、`poc_v2_2_parity.rs::sgd_step` 起源）
//! と同じ位置付けの更新則を optimizer 本体として実装したもの。
//! `nn_train_convergence.rs` 側のローカル関数自体は本 PR では未移行の
//! まま残存しており、テストを本 [`Sgd`] へ切り替える移行は別イシューの
//! スコープとする）。
//!
//! #193（本イシュー）で第 1 分割として [`Sgd`]/[`SgdConfig`]
//! （momentum・dampening・weight decay・nesterov 対応。PyTorch
//! `torch.optim.SGD` 準拠）を実装した。AdamW（#194）・gradient
//! clipping／LR スケジューラ（#195）は本モジュール配下への後続分割。
//! 共通 `Optimizer` trait の導入は AdamW 実装時に必要性を判断する
//! （過剰な抽象化を避ける。#193 計画 §8）。

mod device_store;
pub mod resident_input;
mod sgd;

pub use device_store::{DeviceParamStore, ResidentLeaf};

/// `DeviceParamStore` の param groups 付き構築の内部入口（イシュー #3837・設計
/// `docs/autodiff-param-groups-decision.md` §19）。`DeviceParamStore` の inherent
/// `pub fn` は facade が型ごと再エクスポートして公開面になるため、`resident_input` と
/// 同じくフリー関数をこの `pub mod` に置く（facade はフルパスで呼ぶだけで
/// 再エクスポートしない。facade の入口は #3838）。
pub mod resident_param_groups {
    pub use super::device_store::device_param_store_with_slot_groups;
}

/// 常駐学習チェーンの内部入口（facade は再エクスポートしない）。`DeviceParamStore` の inherent
/// `pub fn` は facade が型ごと再エクスポートして公開面になるため、`resident_param_groups` と同じく
/// フリー関数をこの `pub mod` に置く（宣言位置は `tests/api_surface.rs` が固定する）。
/// - 損失種別つき入口（イシュー #4363。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§17
///   項目 1）: CrossEntropy。既存の MSE 固定の入口（`train_step_device_chain`）の挙動・
///   シグネチャは変えない
/// - optimizer 選択（SGD／Adam／AdamW）と Adam 系の状態のホストへの書き出し・取り込み
///   （イシュー #4368。同 §9 段階 1）
/// - ノード列版（LayerNorm を含む列）の学習入口 `train_step_device_chain_nodes_with_loss` とノード型
///   `ResidentChainNode`（イシュー #4387。SGD 固定・CPU 部品のみ。決定記録 `docs/compat-gpu-fit-entry-decision.md`
///   §17 の #4387。`fit_on` の LayerNorm 拒否〈E1〉は CUDA で #4510 に解除済み）
/// - MultiheadAttention ノード `ResidentChainNode::MultiheadAttention`（イシュー #4390。MHA だけの列・MSE・
///   SGD・CPU 部品が基準。backward は `BackendOps::multihead_attention_backward_device_tracked`。CUDA の部品は #4579・
///   ノード列での実機 parity は #4580〈内部 API だけで届く。Residual は CUDA 未実装〉。`fit_on` の MHA 拒否〈E1〉は CUDA で
///   #4510 に解除済み〈Residual・Mean・Adam は閉じたまま。Metal・ROCm は拒否のまま〉）
/// - 先頭 Embedding ノードと検証済み ids のアップロード `upload_embedding_ids`（イシュー #4388。同 §17 の
///   #4388。SGD 固定。`fit_on` の Embedding 拒否〈E1〉は CUDA で #4510 に解除済み）
/// - ノード型 `ResidentChainNode::Conv2d`（イシュー #4381。Conv2d だけの列・MSE・SGD 固定・CPU 部品のみ。同 §17 の
///   #4381。`fit_on` の Conv2d 拒否〈E1〉は CPU について #4494 で解除済み・GPU は未解除。#4380 の検証入口 `ResidentChainLayer` は検証専用のまま）
/// - ノード型 `ResidentChainNode::Residual`（イシュー #4496。post-norm の skip 接続。直後は LayerNorm か列末尾・
///   MSE・SGD 固定・CPU 部品のみ。同 §17 の #4496。`fit_on` の E1・公開入口は変えていない）
/// - ノード型 `ResidentChainNode::MaxPool2d`（イシュー #4384。Conv2d の直後に置ける。先頭は Conv2d・MSE・SGD 固定・
///   CPU 部品のみ。同 §17 の #4384。`fit_on` の MaxPool2d 拒否〈E1〉は CPU について #4494 で解除済み・GPU は未解除）
/// - ノード列版の optimizer 選択入口 `train_step_device_chain_nodes_with_optimizer`（イシュー #4490。SGD／Adam／AdamW。
///   MultiheadAttention を含む列は SGD のみで、Adam 系は `InvalidArgument`。`fit_on` の CPU の CNN・ノード経路が呼ぶ）
/// - 静的検証の共有述語（`check_chain_static_layout`・`chain_sgd_uses_velocity`。イシュー #4375。
///   facade の `fit_on` の事前検査〈E1〉が `plan_train_chain` と同じ関数で判定するための読み取り専用の検査で、
///   データ・デバイスバッファに触れない）
/// - 検証（eval）チェーンの混在列（イシュー #4492。`ResidentChainLayer::LayerNorm`・`Embedding` と、MHA・Linear の
///   混在。`evaluate_device_chain_layers` が forward・損失・予測クラスを返す読み取り専用の入口。CPU 部品のみ。
///   CrossEntropy・予測クラスは最終出力が rank 2〈系列でない列〉に限る。同 §17 の #4492。`fit_on` の判定〈E1〉は
///   広げていない）
/// - 実機比較テスト用の勾配読み出し `read_train_chain_grads`（`#[doc(hidden)]`。イシュー #4367。
///   更新に使った勾配のホストへの読み出しだけで、利用者向けの入口ではない）
/// - 実機比較テスト用の検証 logits 読み出し `evaluate_device_chain_loss_observed`（`#[doc(hidden)]`。
///   イシュー #4378。実行時の fit は呼ばない観測専用の入口）
pub mod resident_train_chain {
    pub use super::device_store::{
        ResidentChainLayer, ResidentChainLoss, ResidentChainNode, ResidentChainOptimizer,
        ResidentEvalWant, chain_sgd_uses_velocity, check_chain_static_layout,
        evaluate_device_chain_layers, evaluate_device_chain_loss,
        evaluate_device_chain_loss_observed, export_adam_state, import_adam_state,
        read_train_chain_grads, snapshot_params_to_host, sync_params_and_optimizer_state_to_host,
        train_step_device_chain_nodes_with_loss, train_step_device_chain_nodes_with_optimizer,
        train_step_device_chain_with_loss, train_step_device_chain_with_optimizer,
        upload_class_targets, upload_embedding_ids, upload_embedding_ids_seq,
        validate_train_step_device_chain_with_loss,
        validate_train_step_device_chain_with_optimizer,
    };
}
pub use sgd::{Sgd, SgdConfig};
