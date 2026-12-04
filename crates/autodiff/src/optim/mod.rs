//! optimizer 群（REQ-9・TASK-9.1 系）。
//!
//! `nn`（`crate::nn`）が `Tape`/`Var` に直接依存する層プリミティブを
//! 置くのに対し、本モジュールは「パラメータ `Tensor<f32>` の集合＋
//! 対応する勾配 `Tensor<f32>` の集合」から更新後パラメータを返す純粋な
//! 計算（`Tape`/`Var` に非依存）を置く。`Tape` はステップごとに生成・
//! 破棄される運用（`tape.rs`「学習ループでの運用」節）のため、
//! optimizer はテープのライフサイクルをまたいで存在できる状態
//! （momentum バッファ等）を自身で保持し、呼び出し元
//! （`nn::Linear::from_parameters` で更新後パラメータを差し替える側）は
//! 毎 step 同じ optimizer インスタンスへ `step()` を呼ぶ運用になる。
//!
//! [`Sgd`]/[`SgdConfig`]（momentum・dampening・weight decay・nesterov 対応。
//! PyTorch `torch.optim.SGD` 準拠）が第 1 分割。AdamW（#194）・gradient clipping／
//! LR スケジューラ（#195）は本モジュール配下への後続分割。共通 `Optimizer` trait の
//! 導入は AdamW 実装時に必要性を判断する（過剰な抽象化を避ける）。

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
/// 決定記録は `docs/compat-gpu-fit-entry-decision.md` §9・§17。
/// - 損失種別つき入口（CrossEntropy。既存の MSE 固定の入口 `train_step_device_chain` の挙動・シグネチャは
///   変えない）と、optimizer 選択（SGD／Adam／AdamW）・Adam 系の状態のホストへの書き出し・取り込み
/// - ノード列版の学習入口 `train_step_device_chain_nodes_with_loss` とノード型 `ResidentChainNode`
///   （LayerNorm を含む列は SGD 固定・CPU 部品のみ。`fit_on` の LayerNorm 拒否〈E1〉は CUDA で解除済み）
/// - `ResidentChainNode::MultiheadAttention`: MHA だけの列・MSE・SGD・CPU 部品が基準。backward は
///   `BackendOps::multihead_attention_backward_device_tracked`。CUDA の部品は #4579、ノード列での実機
///   parity は #4580（内部 API だけで届く。Residual は CUDA 未実装）。`fit_on` の MHA 拒否〈E1〉は CUDA で
///   解除済み（Residual・Mean・Adam は閉じたまま。Metal・ROCm は拒否のまま）
/// - 先頭 Embedding ノードと検証済み ids のアップロード `upload_embedding_ids`（SGD 固定。
///   `fit_on` の Embedding 拒否〈E1〉は CUDA で解除済み）
/// - `ResidentChainNode::Conv2d`／`MaxPool2d`: Conv2d だけの列（MaxPool2d は Conv2d の直後に置け、先頭は Conv2d）・
///   MSE・SGD 固定・CPU 部品のみ。`fit_on` の拒否〈E1〉は CPU について解除済み・GPU は未解除。
///   検証入口 `ResidentChainLayer` は検証専用のまま
/// - `ResidentChainNode::Residual`: post-norm の skip 接続。直後は LayerNorm か列末尾・MSE・SGD 固定・
///   CPU 部品のみ。`fit_on` の E1・公開入口は変えていない
/// - ノード列版の optimizer 選択入口 `train_step_device_chain_nodes_with_optimizer`（SGD／Adam／AdamW。
///   MultiheadAttention を含む列は SGD のみで、Adam 系は `InvalidArgument`。`fit_on` の CPU の CNN・ノード経路が呼ぶ）
/// - 静的検証の共有述語（`check_chain_static_layout`・`chain_sgd_uses_velocity`）: facade の `fit_on` の事前検査
///   〈E1〉が `plan_train_chain` と同じ関数で判定するための読み取り専用の検査で、データ・デバイスバッファに触れない
/// - 検証（eval）チェーンの混在列（`ResidentChainLayer::LayerNorm`・`Embedding` と、MHA・Linear の混在。
///   `evaluate_device_chain_layers` が forward・損失・予測クラスを返す読み取り専用の入口。CPU 部品のみ。
///   CrossEntropy・予測クラスは最終出力が rank 2〈系列でない列〉に限る。`fit_on` の判定〈E1〉は広げていない）
/// - 実機比較テスト用の観測入口（いずれも `#[doc(hidden)]`・利用者向けではない）: 更新に使った勾配のホストへの
///   読み出し `read_train_chain_grads`、検証 logits の読み出し `evaluate_device_chain_loss_observed`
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
