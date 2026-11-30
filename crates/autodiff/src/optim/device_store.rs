//! デバイス上パラメータ更新の状態機械（イシュー #935・
//! `docs/device-resident-update-design.md`。以下「設計文書」）。
//!
//! [`Tape`] はステップごとに生成・破棄される運用（`tape.rs`「学習ループ
//! での運用」節）だが、[`DeviceParamStore`] は `Tape` とは独立した寿命で
//! パラメータ（`weight`／`bias` 等）と momentum の velocity バッファを
//! **デバイス上に常駐**させ続ける。これにより学習ループは「パラメータの
//! 再アップロード」を学習開始時 1 回に縮退できる（設計文書 §3・§7「#935
//! への引き渡し事項」）。
//!
//! # 簡略化（設計文書からの意図的な逸脱）
//!
//! 設計文書 §3.3a は `TrainableParam { weight, bias }`／
//! `ResidentLeafVars { trainable_idx, weight, bias }` という層構造を持つ
//! 型を想定していたが、本実装は
//! `fandhe_ai::compat::Sequential::trainable_parameters()`／
//! `SequentialVars::trainable_vars()`／`trainable_grads()`（`facade` クレート。
//! 既に「層順に weight → bias」のフラットな `Vec` として位置対応契約を
//! 確立済み）にそのまま乗せられるよう、`DeviceParamStore` はパラメータを
//! 層構造を持たない**フラットな列**として扱う。呼び出し元（`facade`）が
//! `Sequential::trainable_parameters()` の並びをそのまま渡せば、既存の
//! 位置対応契約（`Sgd::step`／`AdamW::step` と同じ）を再利用できるため、
//! 層構造の受け渡しを二重実装しない（REQ-9「薄いラッパーに徹する」）。
//!
//! # パラメータ横断の単一連結バッファ化（イシュー #1023）
//!
//! 当初実装は `params: Vec<DeviceBuffer<f32>>`／
//! `velocities: Vec<Option<DeviceBuffer<f32>>>` として**パラメータごとに
//! 個別の `DeviceBuffer`** を保持し、`step()` の更新フェーズは
//! パラメータ数だけ「grad の upload → `sgd_step_device_tracked` 起動」を
//! 繰り返していた。Metal 実機（M4 Max）実測（`docs/perf/
//! device-resident-update-bench.md` §3〜§5）で resident update が legacy
//! 比 132〜152 倍遅いという後退が判明し、原因は「ディスパッチ単位あたり
//! 固定オーバーヘッド（Metal の command buffer commit +
//! `waitUntilCompleted`、CUDA の `launch` + `stream.synchronize()`）×
//! パラメータ数」と診断された（同 doc §4）。
//!
//! 本イシューでは、全パラメータを**単一の連結（フラット）
//! `DeviceBuffer<f32>`**（shape `[total_numel]`）としてデバイス上に常駐
//! させる方式（`ParamLayout` が各パラメータの元 shape・オフセット・
//! 要素数を保持し、往復時にのみ分割・復元する）へ再構成した。これにより
//! `step()` の更新フェーズは grad の upload・カーネル起動とも
//! **パラメータ数に依らず 1 回**になる（`BackendOps::sgd_step_device`／
//! `sgd_step_device_tracked` は要素単位で shape 非依存に定義されている
//! ため、連結しても各要素の入出力は per-param 呼び出しと bit 同一。
//! `BackendOps`／`MemoryOps` trait 自体・3 バックエンドのカーネル実装は
//! 無変更）。副次効果として forward 用の D2H download
//! （`register_resident_params`／`snapshot_resident_params`／
//! `sync_to_host`）も N 回 → 1 回に縮退する。
//!
//! Metal 実機・DGX Spark GB10 実機での再計測は本変更を実装したセッション
//! では未実施（`docs/perf/device-resident-update-bench.md` §6 追補・PR
//! 本文参照）。
//!
//! # 状態機械
//!
//! ```text
//! new() ──▶ [register_resident_params] ──▶ pending ──▶ [step] ──▶ (pending 消費)
//!              ▲                              │
//!              └──────── [abandon_pending_forward] ────┘
//! ```
//!
//! - `pending`（`Option<PendingForward>`）: forward で登録した葉ノードが
//!   まだ `step()` で消費されていない状態。2 回連続で
//!   `register_resident_params` を呼ぶと
//!   [`BackendError::PendingForwardUnconsumed`] で拒否する（設計文書
//!   §3.3a）。
//! - `poisoned`: `sgd_step_device` の実行時エラー（GPU 起動失敗等）後に
//!   遷移する。以降 `step`／`sync_to_host`／`register_resident_params`／
//!   `snapshot_resident_params` の 4 経路すべてを
//!   [`BackendError::StorePoisoned`] で拒否する（`.claude/rules/
//!   security.md` A08。部分的に更新されたデバイス側パラメータをそのまま
//!   学習継続・推論に使わせない）。回復は新しい `DeviceParamStore` の
//!   再構築のみ。単一連結バッファ化（#1023）後は「一部だけ更新された
//!   状態」自体が構造的に発生しなくなった（更新は 1 バッファへの単一
//!   カーネル起動のため部分適用がない）が、起動自体の失敗（バッファ
//!   全体が不定になりうる）に備えて poison 遷移は維持する。
//!
//! # 遅延失敗トークン経由の poison（イシュー #1017）
//!
//! Metal のコマンドバッファ共有バッチ（`backend-metal::context::
//! MetalContext::encode`／`synchronize`。`docs/backend-metal-command-
//! batching-design.md`）では、`step()` 呼び出し中の `sgd_step_device`
//! 自体は encode（バッファ結線のみ）で即座に成功を返し、実行時エラー
//! （GPU fault 等）はホスト実体化（`download`／`zero_fill`／`Drop`）まで
//! 判明しない。このため `step()` 呼び出し時点では検出できない失敗が
//! ある。`failure_token`（[`fandhe_ai_tensor_core::DispatchFailureCell`]）
//! を `ops.sgd_step_device_tracked` へ同一ロック区間で渡しておき、
//! `check_not_poisoned` が 4 つの状態機械エントリいずれかへの
//! 入口で `failure_token.is_set()` を検査して `poisoned` へ自己遷移する
//! （`ops` 側からの能動的な通知を待たない。CPU は同期実行のため
//! `failure_token` を使わず、`step()` 内の即時エラーでこれまでどおり
//! `poisoned` へ遷移する。CUDA はイシュー #1013（`docs/backend-cuda-
//! async-execution-design.md` §5）でカーネル起動直後の都度
//! `synchronize()` を除去し非同期実行契約へ移行しており、`failure_token`
//! は使わない（Metal 専用の機構のまま）。代わりに
//! `backend-cuda::context_cache` の ordinal 単位 poison 状態機械
//! （`begin_driver_call`／`observe_driver_result`／`observe_cuda_result`）
//! を PR #1064（イシュー #1013 の codex-review P0 指摘への対応）で
//! `backend-cuda::ops`／`backend-cuda::memory` の演算入口へ結線した
//! （同設計文書 §12）。sticky エラー（illegal address 等）は、それを
//! 最初に観測した同一 ordinal 上の driver 呼び出し時点で ordinal を
//! poison 化し、以降の `sgd_step_device` 呼び出しは `begin_driver_call`
//! の拒否により `Err` を返す。この `Err` は `step()` の
//! `if let Err(e) = ops.sgd_step_device_tracked(..) { self.poisoned.store
//! (true, ..); .. }` を経て必ず `StorePoisoned` への自己遷移につながる
//! （本ファイル下部 `step` 実装参照）。ただし検出は「エラー発生後、
//! 同一 ordinal 上で次に driver 呼び出しが起きた時点」に限られる
//! （sticky エラーの発生自体を即座に検出する仕組みではない。単一
//! ストリームの FIFO 順序保証を前提に、当該演算自身の次の driver
//! 呼び出し、または起動直後に同期を要求しない限り、その呼び出し自体で
//! 検出されることが多い）。poison からの**回復**（`context_cache::
//! invalidate_with` の呼び出し）は #1062 へ引き継いだままである。

// AMP（自動混合精度）の常駐 step 結線（イシュー #2181）。`DeviceParamStore`
// の `impl` を追加する子モジュール（`mod` 宣言をここへ置くのは他の
// `pub`/`use` 宣言と同じ並びに揃えるため。子モジュールは親モジュール
// （本ファイル）で定義された private フィールド・private fn へアクセス
// できる——Rust の可視性は「定義モジュールとその子孫モジュール」単位の
// ため（`amp.rs` モジュール冒頭コメント参照）。
mod amp;
mod conv_eval;
mod dense_seq_eval;
mod distributed;
mod mha_eval;
mod param_groups;
mod train_chain;
mod train_chain_optim;

pub use conv_eval::{ResidentChainLayer, ResidentEvalWant, evaluate_device_chain_layers};
pub use param_groups::device_param_store_with_slot_groups;
pub use train_chain_optim::{
    ResidentChainOptimizer, evaluate_device_chain_loss, evaluate_device_chain_loss_observed,
    export_adam_state, import_adam_state, read_train_chain_grads, snapshot_params_to_host,
    sync_params_and_optimizer_state_to_host, train_step_device_chain_nodes_with_optimizer,
    train_step_device_chain_with_optimizer, validate_train_step_device_chain_with_optimizer,
};
// 常駐チェーンの CrossEntropy 内部入口（イシュー #4363）。`optim::resident_train_chain` が
// 再公開する（`DeviceParamStore` の inherent `pub fn` にはしない）。
pub use train_chain::{
    ResidentChainLoss, ResidentChainNode, chain_sgd_uses_velocity, check_chain_static_layout,
    train_step_device_chain_nodes_with_loss, train_step_device_chain_with_loss,
    upload_class_targets, upload_embedding_ids, upload_embedding_ids_seq,
    validate_train_step_device_chain_with_loss,
};

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{
    Activation, AdagradStepConfig, AdamStepConfig, AdamStepKind, BackendOps, DispatchFailureCell,
    LambStepConfig, RmsPropStepConfig, SgdStepConfig, Tensor,
};

/// 推論チェーンが別スレッドの capture 終了を待つ全体の上限（イシュー #3205）。
/// 100 ms では複数スレッドが続けて capture する並列実行（R1(b)）で不足し、1 s で
/// `predict_resident` の失敗が消えた（GB10 実測。`docs/perf/infer-chain-fixed-cost-
/// reduction-3205.md` §10）。上限を超えたら従来どおり `DeviceContextCaptureInProgress`
/// を返す（無限待ちしない）。
const PREDICT_CAPTURE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1000);

use crate::backward::Gradients;
use crate::error::AutodiffError;
use crate::eval::reduce_bias_grad_rows;
use crate::nn::optim::{AdagradConfig, AdamConfig, AdamWConfig, LambConfig, RmsPropConfig};
use crate::optim::resident_input::ResidentInput;
use crate::optim::sgd::SgdConfig;
use crate::tape::{
    NodeId, Op, ResidentBiasTarget, ResidentFillOutcome, ResidentResolver, Tape, TapeId,
};
use crate::var::Var;

/// [`DeviceParamStore::step_adam`]／[`DeviceParamStore::step_adamw`] が
/// 保持する Adam 系状態（イシュー #1959）。
///
/// `beta1_pow_t`／`beta2_pow_t` を `f64` の逐次積として保持する理由は
/// ホスト参照実装（`crate::nn::optim::{adam::Adam, adamw::AdamW}`）と
/// 同一（PyTorch の Python float 丸め挙動へ丸め手順を寄せるため）。
/// `kind`／`beta1`／`beta2`／`eps`／`weight_decay` は初回 `step_adam`／
/// `step_adamw` 呼び出しで確定し、以後の呼び出しで変更を拒否する
/// （§「状態種別ガード」。`lr` のみ呼び出しごとに可変）。
/// [`DeviceParamStore::step_adam`]／[`DeviceParamStore::step_adamw`] から
/// [`DeviceParamStore::step_adam_impl`] へハイパーパラメータをまとめて
/// 渡すための束（イシュー #1959・PR レビュー是正: `clippy::too_many_
/// arguments` を個々の引数展開ではなく構造体化で解消する。`.claude/
/// rules/coding-rust.md` の `#[allow(clippy::…)]` 非追加方針に従う）。
#[derive(Debug, Clone, Copy)]
struct AdamHyperparams {
    kind: AdamStepKind,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

#[derive(Debug, Clone, Copy)]
struct AdamStoreState {
    kind: AdamStepKind,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    beta1_pow_t: f64,
    beta2_pow_t: f64,
}

/// [`DeviceParamStore::step_rmsprop`] が確定する固定ハイパーパラメータ
/// （イシュー #2175。`AdamStoreState` と同じ「`lr` のみ可変」設計）。
/// `RmsPropStepConfig` と異なりステップ依存スカラーは持たない。
#[derive(Debug, Clone, Copy)]
struct RmsPropStoreState {
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
}

/// [`DeviceParamStore::step_adagrad`] が確定する固定ハイパーパラメータ・
/// 専用 step カウンタ（イシュー #2175）。`DeviceParamStore::step_count`
/// は SGD／Adam 系と共有されるため、`clr = lr / (1 + (step-1)*lr_decay)`
/// の `step` は独立にカウントする（`nn::optim::adagrad::Adagrad::
/// step_count` と同じ役割）。
#[derive(Debug, Clone, Copy)]
struct AdagradStoreState {
    lr_decay: f32,
    weight_decay: f32,
    initial_accumulator_value: f32,
    eps: f32,
    adagrad_step: u64,
}

/// [`DeviceParamStore::step_lamb`] が確定する固定ハイパーパラメータ・
/// `beta^t` 逐次積（イシュー #2175。`AdamStoreState` と同じ設計）。
#[derive(Debug, Clone, Copy)]
struct LambStoreState {
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    beta1_pow_t: f64,
    beta2_pow_t: f64,
}

/// forward で登録済みだが `step()` にまだ消費されていない葉ノード列
/// （モジュール冒頭「状態機械」参照）。
#[derive(Debug)]
struct PendingForward {
    tape_id: TapeId,
    /// `register_resident_params`／`register_resident_leaves`（非推奨版）
    /// を呼んだ時点の `Tape::epoch()`（#1048）。`PendingForward` は `Tape`
    /// を借用しない値のため `Tape::reset()` をまたいで生存しうる——
    /// `step()` は `tape_id` 一致に加えこの世代番号も検査し、reset で
    /// 破棄されたはずの登録済み葉ノード（`node_ids`）を新しい step で
    /// 誤って参照する経路を fail-closed に拒否する（`tape::Tape::epoch`
    /// doc・`step` 実装参照）。
    epoch: u64,
    node_ids: Vec<NodeId>,
    /// この `PendingForward` を発行した `register_resident_params`／
    /// `register_resident_leaves`（非推奨版）呼び出しの世代番号
    /// （codex-review 追加是正・イシュー #1212）。`DeviceParamStore::
    /// next_pending_generation` から払い出す単調増加値で、登録の
    /// たびに新しい値になる。`resident_backward_fingerprint` が
    /// backward 実行時点の `pending` からこの値を焼き込み、`step` が
    /// 「今まさに消費しようとしている `pending` と同じ世代の backward
    /// 結果か」を検査する鍵になる（`ResidentResolver::
    /// resident_backward_fingerprint` doc 参照）。
    generation: u64,
}

/// プロセス全体で共有する `store_id` 発行カウンタ（イシュー #1022）。
/// `tape::TapeId`（`tape.rs::NEXT_TAPE_ID`）と同じ理由（単調増加 ID は
/// プロセス生存中に衝突しない）で `DeviceParamStore::new` からのみ
/// インクリメントされる。`Op::ResidentLeaf { store_id, .. }` が
/// [`ResidentResolver::resident_buffer`] 経由で「どのストアの葉か」を
/// 一意に識別するための鍵になる。
static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(0);

/// 連結フラットバッファ内での 1 パラメータ分の位置情報（イシュー #1023
/// 「パラメータ横断の単一連結バッファ化」）。`DeviceParamStore` は
/// パラメータを個別の `DeviceBuffer` としては保持せず、全パラメータを
/// 1 本の `DeviceBuffer<f32>`（shape `[total_numel]`）へ連結して常駐
/// させる。`shape`（download 時の復元・grad の shape 検証・
/// [`DeviceBufferView`] 構築に使う）・`offset`（フラットバッファ内の
/// 先頭要素位置）・`numel`（要素数）を元パラメータの登録順に保持する。
#[derive(Debug, Clone)]
struct ParamLayout {
    shape: Vec<usize>,
    offset: usize,
    numel: usize,
}

/// `step()` が使う grad の永続連結バッファ（イシュー #1212・`docs/
/// device-resident-update-design.md` 追補）。`layout` と同一のオフセット
/// 規約（shape `[total_numel]`）を持ち、`ResidentResolver::
/// fill_resident_weight_grad` が resident 経路成功時に `layout[slot]`
/// のオフセットへ直接書き込む。`step()` はまだ充填されていない slot
/// （bias 等のホスト計算勾配）だけを `MemoryOps::upload_into` で埋める。
///
/// `params`（パラメータ本体）とは別バッファ（同じ形状だが役割が異なる。
/// SGD カーネルの `grad: &DeviceBuffer<f32>` 引数として渡す）。初回の
/// resident grad 充填成功時に遅延確保する（backend が resident 経路に
/// 一切対応しない場合は確保されず、`step()` は #1023 以来の「毎回
/// 新規確保して 1 回 upload」経路を無変更で使う。モジュール冒頭
/// 「パラメータ横断の単一連結バッファ化」参照）。
#[derive(Debug)]
struct GradStaging {
    buf: DeviceBuffer<f32>,
    /// `layout` と同じ添字（`slot`）。各要素は「直近このバッファへ
    /// resident 経路で書き込んだ由来」（`None` は未充填）。`step()` は
    /// [`ResidentFill::backward_serial`] が現在の `backward_serial` と
    /// 一致するかで「今回の backward で新鮮に充填されたか」（鮮度検査。
    /// 古い backward 由来の残留値をそのまま使わない。`.claude/rules/
    /// security.md` A08）を、[`ResidentFill::tape_id`]／[`ResidentFill::
    /// epoch`]／[`ResidentFill::node_id`] が現在の `pending` の対応する
    /// 葉と一致するかで「実際に微分した葉が今まさに `step()` が消費
    /// しようとしている登録と同一か」（同一性検査。codex-review 指摘・
    /// イシュー #1212 追加是正）を、それぞれ検証する。
    filled: Vec<Option<ResidentFill>>,
    /// `layout` と同じ添字（`slot`。実際には bias slot のみが使う）。
    /// この backward 走査（`backward_serial`）中に、当該 slot の勾配が
    /// **一度でも**通常の `Gradients` 経由（host route）へ回ったことを
    /// 記録する（codex-review 指摘 P1・イシュー #1566: `(w1,b1)→(w1,b2)
    /// →(w2,b2)` のように同一 bias を異なる weight 間で共有すると、
    /// 2 番目の呼び出し〈weight tie・bias 未充填〉は host route を選ぶが
    /// 3 番目の呼び出し〈別 weight の fresh・bias 未充填〉は同じ bias
    /// slot を「初回」と誤認して resident 側へ上書きし、2 番目の host
    /// 側寄与が `step()` から見えなくなる）。一度 `Some(backward_serial)`
    /// が記録された slot は、同じ `backward_serial` の間は
    /// `filled`〈resident 側〉が空でも二度と resident 書き込み対象に
    /// 含めない（`fill_resident_weight_grad` の tie・fresh 両分岐が
    /// 参照する）——host 側（`Gradients`）に一本化し、既存の
    /// 複数寄与累積ロジック（`backward::accumulate`）へ委ねる。
    bias_host_routed: Vec<Option<u64>>,
}

/// [`GradStaging::filled`] の 1 slot 分の記録（イシュー #1212 codex-
/// review P0 追加是正）。`backward_serial` のみでは「別テープ・別
/// snapshot 由来の葉で書き込まれた値を、たまたま同じストア・同じ
/// pending 世代の下で誤って信頼する」抜け穴（`optim::device_store`
/// モジュール冒頭・`ResidentResolver::fill_resident_weight_grad` doc
/// 参照）を塞げないため、実際に微分した葉の同一性（`tape_id`／
/// `epoch`／`node_id`）を併記する。
#[derive(Debug, Clone, Copy)]
struct ResidentFill {
    /// 書き込み時点の `DeviceParamStore::backward_serial`（鮮度検査）。
    backward_serial: u64,
    /// この slot を微分した `Tape` の識別子。`step()` が受け取る
    /// `pending.tape_id` と一致する場合のみ信頼する。
    tape_id: TapeId,
    /// 同上 `Tape` の `epoch()`（#1048。`tape.reset()` をまたいだ
    /// 誤った同一視を防ぐ）。
    epoch: u64,
    /// 実際に微分した `weight` の `Op::ResidentLeaf` ノードの
    /// `NodeId`。同じテープ・同じ世代でも `pending.node_ids[slot]` と
    /// 異なれば（別 `snapshot_resident_params` 呼び出しの葉等）拒否
    /// する。
    node_id: NodeId,
}

/// [`DeviceParamStore::register_resident_params`]／
/// [`DeviceParamStore::snapshot_resident_params`] が返す、テープ上の
/// `Op::ResidentLeaf` ノードへの不透明なハンドル（イシュー #1022・
/// #1023「R3: 要素オフセット付き常駐ビュー」）。
///
/// **`Var` ではなく専用の不透明型にする理由**: `Var::value()`／
/// `to_tensor()`（`var.rs`）は非 fallible な API であり、ホスト値を
/// 持たない `Op::ResidentLeaf` に対して呼ばれると「panic させる」か
/// 「黙示的にゼロを返す」のいずれかしか選べない。本型は `shape()` の
/// みを公開し、値アクセサ（`value()`／`to_tensor()` 相当）を持たない
/// ことで、呼び出し元がこの罠に到達する経路自体を型で塞ぐ
/// （`tape::Op::ResidentLeaf` doc 参照）。
///
/// `slot` は #1023 の連結バッファ化後も意味を変えず、`DeviceParamStore`
/// 内の登録順インデックス（`layout` の添字）を指す（連結バッファ内の
/// 生の要素オフセットではない。オフセットへの変換は
/// `DeviceParamStore::checked_resident_buffer` が `layout[slot]` から
/// 行う）。
///
/// ライフタイム `'t` は `Var<'t>` と同じく「元となった `Tape` の生存
/// 期間」を表す（このハンドル自体は `Tape` への参照を保持しないが、
/// `DeviceParamStore::linear_forward`／`backward` に渡す際に同じ `'t` の
/// `Tape`／`Var<'t>` としか組み合わせられないよう型で拘束する）。
#[derive(Debug, Clone)]
pub struct ResidentLeaf<'t> {
    node_id: NodeId,
    store_id: u64,
    slot: usize,
    shape: Vec<usize>,
    /// このリーフを発行した `Tape` の識別子（イシュー #1022 P1 是正・
    /// codex-review 指摘）。`'t` はライフタイムのみを拘束し `Tape` の
    /// 同一性までは保証しないため（同じ `'t` を持つ複数の `Tape` を
    /// 区別できない）、`linear_forward` はここを検査して `tape` 引数と
    /// 異なる `Tape` から発行された葉の混入を fail-closed に拒否する
    /// （`Var::tape_id()` と同じ設計。`.claude/rules/security.md` A08）。
    tape_id: TapeId,
    _marker: PhantomData<&'t Tape>,
}

impl<'t> ResidentLeaf<'t> {
    /// このパラメータのデバイス上 shape（実体化不要。`TapeNode.shape`
    /// と同じく構造的に確定済みの値をそのまま保持する）。
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// 推論チェーンの層ごとの出力バッファ（イシュー #3205）。
///
/// `DeviceParamStore::predict_device_chain` が呼び出しを跨いで保持し、2 回目以降の呼び出しで
/// `BackendOps::linear_forward_device_into_tracked` の出力先に再利用する（出力の確保・memset・
/// 解放の発行を省く）。`key`（バッチ行数 `m` と各層の出力列数 `n`）が変わったら破棄して
/// 確保し直す。バッファはチェーン全体が成功し download と poison の事後再検査を通った
/// ときだけ戻す（失敗した呼び出しのバッファは残さない）。最終層の出力は download 後も保持する
/// （download が同期点のため、次の呼び出しまでに GPU の書き込みは完了している）。
/// 常駐メモリは層出力 1 回分だけ増える。
#[derive(Debug)]
struct ChainScratch {
    key: (usize, Vec<usize>),
    bufs: Vec<DeviceBuffer<f32>>,
}

/// デバイス常駐パラメータ更新の状態機械本体（モジュール冒頭コメント
/// 参照）。単一デバイス固定（`new()` 時に `tape.ops().device()` から
/// 決定し、以後変更不可）。`Debug` は `unwrap_err()`（テストコード）が
/// `Result<DeviceParamStore, _>` を要求するため導出する（フィールドは
/// いずれも `Debug` 実装済み: `Device`／`DeviceBuffer<f32>`（`tensor-core`
/// 側で導出済み）／`ParamLayout`／`PendingForward`〈上記〉／
/// `AtomicBool`／`DispatchFailureCell`）。
///
/// `poisoned` は `AtomicBool`（`Cell<bool>` ではない）とする: `&self`
/// メソッド（`sync_to_host`／`snapshot_resident_params`）からも
/// `check_not_poisoned` が「遅延失敗トークンを検出して自己
/// poison する」ために書き込みが必要であり、`&self` からの内部可変性を
/// 要求するため（モジュール冒頭「遅延失敗トークン経由の poison」参照）。
///
/// # facade（`fandhe_ai`）からの呼び方（イシュー #4354）
///
/// `fandhe_ai::DeviceParamStore` はこの型の再エクスポートである。一方、本型の inherent メソッドが
/// `&Tape` として受け取るのは内部クレートの `fandhe_ai_autodiff::Tape` で、公開の `fandhe_ai::Tape`
/// （REQ-12 により内部 `Tape` を取り出せない newtype）とは**別の型**である。docs.rs では引数が同名の
/// `tape: &Tape` と表示されるが、facade の `Tape` を渡すとコンパイルエラー（E0308）になる。facade の
/// 利用者は次の入口を使う（`docs/facade-handson-usability-decision.md` §10.1）。
///
/// - 1 対 1 の委譲あり: `step`→`fandhe_ai::Tape::step_device_param_store`、`step_adam`／`step_adamw`／
///   `step_rmsprop`／`step_adagrad`／`step_lamb`→`Tape::step_device_param_store_*`、`step_amp`／
///   `step_adam_amp`／`step_adamw_amp`→`Tape::step_device_param_store_{amp,adam_amp,adamw_amp}`、
///   `backward`→`Tape::backward_device_param_store`、`sync_to_host`→`Tape::sync_device_param_store_to_host`、
///   `resident_grads_to_host`／`param_grads_to_host`→同名の `Tape::*`、`upload_resident_input`→
///   `Tape::upload_resident`、`wait_device`→`Tape::wait_device_param_store`、`read_train_step_loss`→
///   `fandhe_ai::ResidentLoss::read`
/// - 構築: `new`→`fandhe_ai::compat::Sequential::init_device_param_store`／
///   `init_device_param_store_with_param_groups`
/// - `Sequential` の公開メソッド経由の間接入口だけがある（ストア操作を単独で呼ぶ入口はない）:
///   forward は `Sequential::forward_resident`、推論は `Sequential::predict_resident`／
///   `predict_resident_input`、学習ステップは `Sequential::train_step_resident`
///   （`register_resident_params`・`snapshot_resident_params`・`linear_forward_with_activation`・
///   `predict_device_chain*`・`train_step_device_chain` 等はこれらが内部で消費する）
/// - facade では未サポート（入口なし）: `register_resident_leaves`・`snapshot_resident_leaves`・
///   `linear_forward`
/// - `&Tape` を取らない `device`・`len`・`is_empty`・`abandon_pending_forward` は facade から直接呼べる
///
/// 実行できる例は facade 側の `fandhe_ai::compat::Sequential::init_device_param_store` の rustdoc
/// にある（autodiff は facade に依存せず `fandhe_ai::Tape` を使えないため、本 doc は文章での案内と
/// 公開 rustdoc の URL 参照に留める。`docs/facade-handson-usability-decision.md` §10.3）。
/// 実行例: <https://docs.rs/fandhe-ai/latest/fandhe_ai/compat/struct.Sequential.html#method.init_device_param_store>
#[derive(Debug)]
pub struct DeviceParamStore {
    device: Device,
    /// このストアの一意識別子（イシュー #1022）。`Op::ResidentLeaf`／
    /// `ResidentLeaf` が保持し、`ResidentResolver::resident_buffer` が
    /// 「別ストアの葉が誤って混入していないか」を検査する鍵になる
    /// （`NEXT_STORE_ID` のドキュメンテーションコメント参照）。
    store_id: u64,
    /// 各パラメータの元 shape・フラットバッファ内オフセット・要素数
    /// （登録順。#1023）。パラメータ件数は `layout.len()` から得る
    /// （`len()`／`is_empty()` はこちらを参照する。`params`／`velocity`
    /// の要素数〈`total_numel`〉とは意味が異なる）。`ResidentLeaf::slot`
    /// はこの `Vec` の添字（イシュー #1022・#1023「R3」。
    /// `Self::checked_resident_buffer` が `layout[slot]` の
    /// `offset`／`shape` から [`DeviceBufferView`] を構築する）。
    layout: Vec<ParamLayout>,
    /// `layout` の `numel` 合計（`params`／`velocity` の shape）。
    total_numel: usize,
    /// 全パラメータを連結した単一バッファ（shape `[total_numel]`。
    /// #1023）。forward（`linear_forward`）は本バッファを download
    /// せず、`layout` のオフセットから作った [`DeviceBufferView`] 経由で
    /// 直接参照する（#1022 の D2H 排除と #1023 の単一連結バッファ化を
    /// 両立させる「R3」設計。`docs/device-resident-update-design.md`
    /// 追補参照）。
    params: DeviceBuffer<f32>,
    /// momentum の velocity（`params` と同形。momentum 有効時に初回
    /// `step()` で遅延確保する。#1023 で `Vec<Option<DeviceBuffer<f32>>>`
    /// から単一連結バッファへ変更）。
    velocity: Option<DeviceBuffer<f32>>,
    /// Adam／AdamW（イシュー #1959）の 1 次モーメント（`m`）。`params`
    /// と同形の連結バッファ。初回 `step_adam`／`step_adamw` で遅延確保
    /// する（`velocity` と同じタイミング契約）。
    adam_m: Option<DeviceBuffer<f32>>,
    /// Adam／AdamW の 2 次モーメント（`v`）。`adam_m` と対で確保する。
    adam_v: Option<DeviceBuffer<f32>>,
    /// `step_adam`／`step_adamw` が確定した固定ハイパーパラメータ・
    /// `beta^t` 逐次積（`AdamStoreState` doc 参照）。`SGD` と Adam 系を
    /// 同一ストア上で切り替えると `momentum_state_exists` 検査と同型の
    /// 意味論の破綻が起きるため、`step()`（SGD）と `step_adam`／
    /// `step_adamw` を混在させることは事前検証フェーズで拒否する
    /// （§「状態種別ガード」）。
    adam_state: Option<AdamStoreState>,
    /// RmsProp（イシュー #2175）の二乗移動平均。`params` と同形の連結
    /// バッファ。初回 `step_rmsprop` で遅延確保する。
    rmsprop_square_avg: Option<DeviceBuffer<f32>>,
    /// RmsProp の centered 用勾配移動平均（`config.centered` が `true`
    /// の場合のみ遅延確保する）。
    rmsprop_grad_avg: Option<DeviceBuffer<f32>>,
    /// RmsProp の momentum buffer（`config.momentum > 0.0` の場合のみ
    /// 遅延確保する）。
    rmsprop_momentum: Option<DeviceBuffer<f32>>,
    rmsprop_state: Option<RmsPropStoreState>,
    /// Adagrad（イシュー #2175）の累積二乗和。`params` と同形の連結
    /// バッファ。ホスト `Adagrad` と同じく `initial_accumulator_value`
    /// で初期化する（`alloc_zeroed` は使わない）。
    adagrad_state_sum: Option<DeviceBuffer<f32>>,
    adagrad_state: Option<AdagradStoreState>,
    /// LAMB（イシュー #2175）の 1 次モーメント（`m`）。`adam_m`／
    /// `adam_v` とは独立に持つ（Adam 系と LAMB の混在は状態種別ガードで
    /// 拒否するが、意味の分離を優先する）。
    lamb_m: Option<DeviceBuffer<f32>>,
    /// LAMB の 2 次モーメント（`v`）。`lamb_m` と対で確保する。
    lamb_v: Option<DeviceBuffer<f32>>,
    lamb_state: Option<LambStoreState>,
    /// param groups（イシュー #3837。`param_groups.rs` 参照）。`None` は groups なし
    /// （既定経路。構築後に変わらない）。
    slot_groups: Option<param_groups::SlotGroupTable>,
    step_count: u64,
    /// `step()`（SGD）が過去に少なくとも 1 回成功したかどうか
    /// （Cursor Bugbot 指摘対応・PR #2002 レビュー是正。イシュー
    /// #1959）。`step_count` は `step()`（SGD）と `step_adam`／
    /// `step_adamw` の両方で共有インクリメントされるため、`step_count >
    /// 0` だけでは「SGD が過去に実際に使われたか」を判定できない
    /// （Adam のみを使ったストアでも `step_count` は増える）。この
    /// フィールドは `step()` の更新フェーズ成功時にのみ `true` へ
    /// 設定し、`step()` のモメンタム構成一貫性検査（`momentum_state_
    /// exists != use_momentum`）と初回 step 判定（`is_first_step`）を
    /// 「Adam のみが先行使用されたストアへの最初の `step()` 呼び出し」
    /// と「SGD が既に一貫した momentum 構成で継続使用中のストアへの
    /// 呼び出し」とで正しく区別するために使う（`step_adam_impl` doc
    /// コメント「状態種別ガード」節が明記する「Adam 使用後に `step()`
    /// を呼ぶこと自体は独立の SGD として動作する」契約を実装する）。
    sgd_used: bool,
    poisoned: AtomicBool,
    pending: Option<PendingForward>,
    /// `ops.sgd_step_device_tracked` へ渡す共有失敗トークン
    /// （モジュール冒頭「遅延失敗トークン経由の poison」参照）。
    failure_token: DispatchFailureCell,
    /// 推論チェーン（`predict_device_chain`）の層ごと出力バッファの再利用スロット
    /// （イシュー #3205。[`ChainScratch`] doc 参照）。`Mutex` + `try_lock` で取得し、
    /// 取れなければ（他スレッドが使用中・poison）確保経路へ進む（待たない）。
    chain_scratch: std::sync::Mutex<Option<ChainScratch>>,
    /// `BackendOps::linear_forward_device_into_tracked` が `Unsupported`（CPU／Metal 等の既定）を
    /// 返したら立てる。以後 `chain_scratch` へバッファを保持しない（`Unsupported` を
    /// 返すバックエンドで出力バッファを無駄に常駐させない）。
    chain_scratch_unsupported: AtomicBool,
    /// `_into` 経路が実際に動作すると確認済みか（初回の対応可否プローブを 1 回で済ませる）。
    chain_scratch_probed: AtomicBool,
    /// grad の永続 staging バッファ（イシュー #1212。[`GradStaging`]
    /// doc 参照）。resident 経路が一度も成功しないバックエンド（CUDA／
    /// Metal。現時点でこれに該当）では `None` のまま——`RefCell` は
    /// `ResidentResolver::fill_resident_weight_grad` が `backward(&self,
    /// ..)` 経由の `&self` から書き込むための内部可変性（`poisoned` と
    /// 同じ理由）。
    grad_staging: RefCell<Option<GradStaging>>,
    /// `backward()` 呼び出し回数（1 起算。イシュー #1212）。
    /// `GradStaging::filled` の鮮度検査に使う。`Cell` は `&self` から
    /// 書き込むための内部可変性。
    backward_serial: Cell<u64>,
    /// `BackendOps::gemm_fp32_strict_into` が `Unsupported` を返したこと
    /// を記録する capability memo（イシュー #1212）。`None`＝未試行、
    /// `Some(false)`＝非対応（確定。以後 backward のたびに再試行
    /// しない）、`Some(true)`＝対応済み。`Cell` は `&self` からの
    /// 内部可変性。
    resident_grad_capability: Cell<Option<bool>>,
    /// 次に払い出す pending 世代番号（codex-review 追加是正・イシュー
    /// #1212）。`register_resident_params`／`register_resident_leaves`
    /// （非推奨版）が呼ばれるたびに現在値を `PendingForward::generation`
    /// へ払い出してからインクリメントする（`&mut self` で呼ばれる
    /// ため `Cell` は不要）。`resident_backward_fingerprint` が
    /// backward 実行時点の `pending.generation` を焼き込み、`step` が
    /// 現在の `pending` と世代が一致する場合のみ resident 経由の
    /// `GradStaging::filled` を信頼する（新しい登録を挟んだ古い
    /// `Gradients` の再利用を fail-closed に拒否する。`PendingForward::
    /// generation` doc 参照）。
    next_pending_generation: u64,
    /// 学習ステップのチェーン（`train_chain.rs`。イシュー #3251）専用の勾配連結バッファ
    /// （shape `[total_numel]`）。`grad_staging`（鮮度契約を持つ）とは別にして、
    /// そちらの `filled`／`bias_host_routed` を汚さない。初回のチェーンで確保する。
    train_chain_grad: Option<DeviceBuffer<f32>>,
    /// 直近のチェーン step の loss スカラー（デバイス常駐）。
    train_chain_loss: Option<DeviceBuffer<f32>>,
    /// 直近のチェーン step の世代（`TrainStepLoss` の鮮度検査の基準）。
    train_chain_generation: u64,
    /// `train_chain_grad` が「直近のチェーン step 試行が更新に使った勾配」かどうか。loss の世代とは独立。
    /// チェーンの step 試行の開始時（事前検証より前。全入口が通る `train_step_device_chain_once`）に
    /// `false` へ落とし、成功の確定時（通常経路と CUDA Graph capture 経路の `Ok(true)`）にだけ `true` へ
    /// する。`Err` を返した試行（事前検証の拒否・モーメント確保失敗・更新フックの `Unsupported`・
    /// 書き込み後の失敗）の後は `false` のままで、`read_train_chain_grads` は `Ok(None)`。
    /// チェーン以外の更新（`step()` 等）はこの状態を変えない（返すのは直近に成功したチェーン step が
    /// 使った勾配で、その後のパラメータ更新は反映しない）。
    train_chain_grad_fresh: bool,
    /// 直近の step が Tape 経路へのフォールバックで確定した loss（ホスト `f32`。イシュー #3254）。
    /// `Some` の間は [`Self::read_train_step_loss`] が D2H・同期なしでこの値を返す。チェーンが
    /// 成功した step の確定時に `None` へ戻す（`train_chain_loss` のデバイス値が最新になる）。
    train_chain_host_loss: Option<f32>,
    /// 直近のチェーン step が積んだ中間バッファ（層出力・勾配・d_input）。encode のみで
    /// 積んだ GPU 仕事が完了するまで解放しないために次の step まで保持する。
    train_chain_hold: Vec<DeviceBuffer<f32>>,
    /// 学習チェーンの層出力・dPred・d_input・mask 後勾配（イシュー #3252）。成功した step の
    /// ものだけを次 step の `_into_tracked` の出力先として再利用する。`predict_device_chain` の
    /// `chain_scratch` とは別フィールド（鮮度契約を混ぜない）。
    train_chain_bufs: Option<train_chain::TrainChainBufs>,
    /// 直前まで使っていた「別の鍵」の組を 1 つだけ保持する代替スロット（イシュー #4457）。
    /// 端数バッチの A→B→A→B を確保 0・解放 0 で回すためのもの。鍵の変更で外れた組は hold ではなく
    /// ここ（追い出されたら `train_chain_retired`）へ行く。鍵を恒久的に変えた後も追い出されるまで
    /// 1 組ぶん残る。
    train_chain_bufs_alt: Option<train_chain::TrainChainBufs>,
    /// 代替スロットから追い出された組の置き場。GPU 処理の完了がまだ観測できていない間だけ保持し、
    /// 同期の観測（`device_sync_epoch` の進行）後の次の `&mut self` 入口で解放する。上限は
    /// `train_chain::TRAIN_CHAIN_RETIRED_MAX_SETS` 組（有界）。
    train_chain_retired: VecDeque<train_chain::RetiredChainBufs>,
    /// store が「積んだ GPU 仕事の完了を観測した」回数（`read_train_step_loss`・`wait_device` の
    /// 成功時に加算）。`&self` から更新するため `AtomicU64`（`poisoned` と同じ理由）。
    device_sync_epoch: AtomicU64,
    /// 学習チェーンの部品ごとの `_into_tracked` 対応状況（能力ラッチ）。
    train_chain_caps: train_chain::TrainChainCaps,
}

/// `AutodiffError` を `BackendError` へ変換する（イシュー #1022）。
/// [`DeviceParamStore::linear_forward`] は `Result<_, BackendError>` を
/// 返す契約（`BackendOps::gemm_resident_rhs` 等と同じエラー型）だが、
/// `materialize_fallible`（`tape.rs`）は `AutodiffError` を返すため橋渡し
/// が要る。`AutodiffError::Backend`（既に `BackendError` を包んでいる
/// 場合）はそのまま unwrap し、それ以外（`Shape`／`TapeMismatch`／
/// `InvalidArgument`／`Backward`）は `Display` 実装（`error.rs`）の
/// 文字列を保持したまま `BackendError::Unsupported` へ包む（エラー種別
/// を誤って別カテゴリへすり替えない範囲での最善の橋渡し。厳密な 1:1
/// 対応が必要になった場合は将来 `BackendError` 側に variant を追加する）。
fn autodiff_err_to_backend(err: AutodiffError) -> BackendError {
    match err {
        AutodiffError::Backend(be) => be,
        other => BackendError::Unsupported(other.to_string()),
    }
}

/// [`SgdStepConfig`] を [`BackendOps::captured_segment_key`] の
/// `config_key`（`u64`）へ畳み込む（イシュー #1349・`docs/backend-cuda-
/// graph-step-capture-design.md` §4.5）。
///
/// CUDA Graph capture 経路が「ハイパーパラメータ変更を検出して再
/// capture する」ために使う識別子である。**この畳み込みの衝突は
/// `SegmentKey` の誤った再利用に直結する**（codex-review P1 指摘。
/// `generation`／`resources`（バッファアドレス）は同一パラメータ列を
/// 使い続ける限り不変のため、`config_key` だけが異なる設定を区別する
/// 唯一の軸になる。したがって「衝突しても実害は再利用が起きない方向に
/// のみ倒れる」という以前の想定は誤りで、衝突は「古い設定〈例: 変更前の
/// `lr`〉で capture 済みの graph を新しい設定のまま気づかず再生する」
/// という契約違反〈設定変更が無視される〉を引き起こしうる）。
///
/// そのため単語単位の XOR→乗算という弱い混合（旧実装。`nesterov`／
/// `is_first_step` の 1 ビット値が上位ビットへほとんど拡散せず、実際に
/// 異なる設定同士が衝突する具体例が確認された）ではなく、
/// `std::collections::hash_map::DefaultHasher`（SipHash 系。バイト単位で
/// 逐次混合するため単語単位の弱い混合より衝突耐性が大幅に高い）を使う。
/// SGD ハイパーパラメータは信頼境界の外側から来る値ではなく（OWASP A03
/// の対象外）、暗号学的な強度そのものは要さないが、実運用で起こりうる
/// 程度の入力に対して事実上衝突しない十分な強度が要る（`.claude/rules/
/// security.md` の A08 の趣旨——設定変更が意図せず無視される事態は
/// ソフトウェア・データ整合性の問題）。
fn fold_sgd_step_config_key(config: &SgdStepConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    config.lr.to_bits().hash(&mut hasher);
    config.momentum.to_bits().hash(&mut hasher);
    config.dampening.to_bits().hash(&mut hasher);
    config.weight_decay.to_bits().hash(&mut hasher);
    config.nesterov.hash(&mut hasher);
    config.is_first_step.hash(&mut hasher);
    hasher.finish()
}

/// `fill_resident_weight_grad` の weight tie／bias tie 双方から呼ばれる
/// 共有ロジック（イシュー #1566。既存の weight 専用累積コード
/// 〈`current_data[offset..end] += contribution_data`→再構築→
/// `upload_into`〉を slot 非依存に切り出したもの）。`GradStaging::filled`
/// は slot ごとに汎用のため、weight・bias のどちらの slot にも同一の
/// 「現在値を 1 回 download → ホスト側で加算 → 1 回 upload_into」意味論
/// が成立する（`docs/device-resident-update-design.md` 追補「同一
/// backward 内で同じ slot への 2 回目以降の寄与」参照）。
///
/// `contribution_data` は呼び出し元がホストで計算済みの寄与（weight
/// なら `ops.gemm_fp32_strict(x_t, g)` の結果、bias なら
/// `crate::eval::reduce_bias_grad_rows(g)`）。`shape`（`layout[slot].
/// shape` と一致するはず）の要素数と `contribution_data.len()` の不一致
/// は fail-closed に拒否する。
fn accumulate_into_resident_slot(
    mem: &dyn MemoryOps,
    staging: &mut GradStaging,
    offset: usize,
    shape: &[usize],
    contribution_data: &[f32],
) -> Result<(), AutodiffError> {
    let numel: usize = shape.iter().product();
    if contribution_data.len() != numel {
        return Err(AutodiffError::InvalidArgument(format!(
            "DeviceParamStore::accumulate_into_resident_slot: contribution has {} elements but \
             slot shape {:?} expects {numel}",
            contribution_data.len(),
            shape
        )));
    }
    let current = mem.download(&staging.buf).map_err(AutodiffError::Backend)?;
    let current = current.contiguous();
    let current_data = current.as_slice().ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "DeviceParamStore::accumulate_into_resident_slot: staging バッファの download() \
             結果が as_slice() で取得できない（契約違反）"
                .to_string(),
        )
    })?;
    let end = offset.checked_add(numel).ok_or_else(|| {
        AutodiffError::InvalidArgument(
            "DeviceParamStore::accumulate_into_resident_slot: offset + numel overflowed usize"
                .to_string(),
        )
    })?;
    if end > current_data.len() {
        return Err(AutodiffError::InvalidArgument(format!(
            "DeviceParamStore::accumulate_into_resident_slot: 累積対象範囲 [{offset}, {end}) が \
             staging バッファ長 {} を超える",
            current_data.len()
        )));
    }
    let mut accumulated = current_data[offset..end].to_vec();
    for (dst, src) in accumulated.iter_mut().zip(contribution_data.iter()) {
        *dst += *src;
    }
    let accumulated_tensor = Tensor::new(accumulated, shape)
        .map_err(|e| AutodiffError::Backend(BackendError::ShapeMismatch(e)))?;
    mem.upload_into(&accumulated_tensor, &mut staging.buf, offset)
        .map_err(AutodiffError::Backend)?;
    Ok(())
}

/// bias slot 1 つ分の resident 書き込み（イシュー #1566）。呼び出し元
/// （`fill_resident_weight_grad` の weight-tie 分岐）が weight 側の
/// tie 処理と対称に呼ぶ——weight tying が起きるモデル（同一 Linear を
/// 複数回 forward する RNN 等）では、weight と同じ bias `Var` も
/// 複数回参照されるのが通例であり、bias 側にも独立した tie 追跡が
/// 必要（`docs/device-resident-update-design.md` 追補「bias の同一
/// backward 内 2 回目以降の寄与」）。
///
/// bias の**自身の** slot（weight の slot とは別添字）に対して、
/// 同一 backward 走査内の「初回書き込み」か「2 回目以降（tie）」かを
/// `staging.filled[bias.slot]` から独立に判定する:
/// - 初回（`None`）: `reduce_bias_grad_rows(g)` の結果をそのまま
///   `upload_into`（上書き契約。weight の初回 `_into_tracked` と同じ
///   意味論）。**呼び出し元契約（下記）により実行時には到達しない
///   防御的分岐**（コード上は残すが `debug_assert!` で契約違反を検知
///   する）。
/// - 2 回目以降（`Some` かつ由来一致）: [`accumulate_into_resident_slot`]
///   で加算・再アップロード。
/// - 由来不一致（別の `Op::ResidentLeaf` からの寄与混入）: weight と
///   同じ理由で fail-closed に拒否する（`.claude/rules/security.md`
///   A08）。
///
/// 常に `staging.filled[bias.slot]` を今回の由来で更新して `Ok(true)`
/// を返す（呼び出し元はこれを `outcome.bias_filled` として使う）。
///
/// **呼び出し元契約（codex-review・Cursor Bugbot 指摘是正。PR #1566）**:
/// 呼び出し元（`fill_resident_weight_grad` の tie 分岐・fresh 分岐の
/// いずれも）は、`staging.filled[bias.slot]`（現在の `backward_serial`
/// でフィルタ済み）が既に `Some`（＝ bias が今回の backward で既に
/// resident 経由に統一されている）場合に限りこの関数を呼ぶ。bias が
/// まだ resident 未充填（backend が bias 縮約に非対応、または今回が
/// 真の初回）の場合は呼ばず `bias_filled: false` のまま返し、
/// `grad::vjp` の通常 `Gradients` 経由累積へ一本化する（さもないと
/// 既にホスト側 `Gradients` へ積まれた寄与を検査なしに resident
/// staging で上書きし、その寄与が `step()` から silently 失われる）。
#[allow(clippy::too_many_arguments)]
fn fill_bias_slot_via_host_reduce(
    mem: &dyn MemoryOps,
    staging: &mut GradStaging,
    bias: &ResidentBiasTarget,
    bias_offset: usize,
    tape_id: TapeId,
    epoch: u64,
    current_serial: u64,
    g: &Tensor<f32>,
) -> Result<bool, AutodiffError> {
    let prev = staging.filled[bias.slot].filter(|r| r.backward_serial == current_serial);
    // 呼び出し元契約（上記 doc）により `prev` は理論上常に `Some`。
    // `None` は呼び出し元の契約違反（bias 未充填のままこの関数へ来た）
    // であり、実害は本来ホスト `Gradients` 経由で累積されるはずだった
    // 寄与を検査なしに resident staging の「初回書き込み」として上書き
    // してしまうこと。`unwrap`/`expect` ではなく `debug_assert!` で
    // 契約違反を検知する（`.claude/rules/coding-rust.md`「本番経路で
    // unwrap()/expect() を使わない」。release では防御的分岐として
    // そのまま初回書き込み扱いで進む）。
    debug_assert!(
        prev.is_some(),
        "fill_bias_slot_via_host_reduce: 呼び出し元は bias slot が現在の backward_serial で \
         既に resident 充填済みの場合に限りこの関数を呼ぶはずだが、prev が None だった \
         （呼び出し元契約違反）"
    );
    if let Some(prev) = prev
        && (prev.tape_id != tape_id || prev.epoch != epoch || prev.node_id != bias.node_id)
    {
        return Err(AutodiffError::InvalidArgument(format!(
            "DeviceParamStore::fill_resident_weight_grad: bias slot {} は同一 backward 走査内で \
             既に別の葉（tape_id={:?}, epoch={}, node_id={:?}）から寄与を受けている（今回: \
             tape_id={:?}, epoch={}, node_id={:?}）。異なる `Op::ResidentLeaf` 由来の勾配を \
             同一 slot へ加算することはできない（fail-closed）",
            bias.slot, prev.tape_id, prev.epoch, prev.node_id, tape_id, epoch, bias.node_id
        )));
    }
    let contribution_data = reduce_bias_grad_rows(g);
    if prev.is_some() {
        accumulate_into_resident_slot(mem, staging, bias_offset, &bias.shape, &contribution_data)?;
    } else {
        let contribution_tensor = Tensor::new(contribution_data, &bias.shape)
            .map_err(|e| AutodiffError::Backend(BackendError::ShapeMismatch(e)))?;
        mem.upload_into(&contribution_tensor, &mut staging.buf, bias_offset)
            .map_err(AutodiffError::Backend)?;
    }
    staging.filled[bias.slot] = Some(ResidentFill {
        backward_serial: current_serial,
        tape_id,
        epoch,
        node_id: bias.node_id,
    });
    Ok(true)
}

impl ResidentResolver for DeviceParamStore {
    /// `grad::vjp`（`Op::LinearResident` の VJP）から
    /// `Tape::backward_with_resident` 経由で呼ばれる（イシュー #1022）。
    /// `DeviceParamStore::checked_resident_buffer` へ委譲する薄い実装
    /// （`linear_forward` と同じ検証を共有する）。
    fn resident_buffer(
        &self,
        store_id: u64,
        slot: usize,
    ) -> Result<DeviceBufferView<'_>, AutodiffError> {
        self.checked_resident_buffer(store_id, slot)
            .map_err(AutodiffError::Backend)
    }
    /// `grad::vjp`（`Op::LinearResident` の VJP）から呼ばれる（イシュー
    /// #1212・bias 対応はイシュー #1566）。`ops.
    /// gemm_fp32_strict_into_with_bias_reduce_tracked`（`tensor-core`。
    /// 既定は weight のみ `gemm_fp32_strict_into_tracked` へ委譲し
    /// `bias_filled: false`）で d_weight を [`GradStaging`] の
    /// `layout[slot]` オフセットへ、対応バックエンドでは bias 勾配
    /// （`g` の行方向和）も同時に `layout[bias.slot]` オフセットへ
    /// 直接書き込めるか試みる。
    ///
    /// 処理順（fail-closed。`.claude/rules/security.md` A08）:
    /// ① `store_id` 一致検査 → ② capability memo（既に非対応と判明済み
    /// なら即 `Ok(全 false)`） → ③ weight・bias（`Some` の場合）の
    /// `slot` 範囲・shape 検査（実際の書き込みより前にまとめて行う。
    /// 部分書き込み後のエラー打ち切りを避ける） → ④ staging バッファの
    /// 遅延確保（初回のみ） → ⑤ ディスパッチ実行。④・⑤ で
    /// `Unsupported` を検出した場合のみ capability memo を `Some(false)`
    /// へ倒し `Ok(全 false)` を返す（以後の backward で再試行しない）。
    /// それ以外のエラーは伝播する。
    ///
    /// `tape_id`／`epoch`／`weight_node_id` は `grad::vjp` が差分対象
    /// テープから直接渡す resident 書き込みの由来（`ResidentResolver::
    /// fill_resident_weight_grad` doc・[`ResidentFill`] doc 参照）。
    /// `staging.filled[slot]` へ [`ResidentFill`] として記録し、
    /// `step()` が現在の `pending` の対応する葉と突き合わせる。`bias`
    /// が `Some` の場合、bias 自身の slot にも独立に同じ記録を行う
    /// （weight と bias は tie 状態が異なりうる。
    /// [`fill_bias_slot_via_host_reduce`] doc 参照）。
    #[allow(clippy::too_many_arguments)]
    fn fill_resident_weight_grad(
        &self,
        ops: &dyn BackendOps,
        store_id: u64,
        slot: usize,
        tape_id: TapeId,
        epoch: u64,
        weight_node_id: NodeId,
        x_t: &Tensor<f32>,
        g: &Tensor<f32>,
        bias: Option<ResidentBiasTarget>,
    ) -> Result<ResidentFillOutcome, AutodiffError> {
        let none_outcome = ResidentFillOutcome {
            weight_filled: false,
            bias_filled: false,
        };
        if store_id != self.store_id {
            return Err(AutodiffError::InvalidArgument(
                "DeviceParamStore::fill_resident_weight_grad: resident leaf belongs to a \
                 different DeviceParamStore (store_id mismatch)"
                    .to_string(),
            ));
        }
        if self.resident_grad_capability.get() == Some(false) {
            return Ok(none_outcome);
        }
        let layout = self.layout.get(slot).ok_or_else(|| {
            AutodiffError::InvalidArgument(format!(
                "DeviceParamStore::fill_resident_weight_grad: slot {slot} is out of range \
                 (store has {} parameters)",
                self.layout.len()
            ))
        })?;
        if x_t.shape().len() != 2 || g.shape().len() != 2 {
            return Err(AutodiffError::InvalidArgument(
                "DeviceParamStore::fill_resident_weight_grad: x_t/g must be rank-2".to_string(),
            ));
        }
        let expected_shape = [x_t.shape()[0], g.shape()[1]];
        if layout.shape.as_slice() != expected_shape {
            return Err(AutodiffError::InvalidArgument(format!(
                "DeviceParamStore::fill_resident_weight_grad: computed d_weight shape {:?} does \
                 not match parameter {slot} shape {:?}",
                expected_shape, layout.shape
            )));
        }
        let offset = layout.offset;
        let total_numel = self.total_numel;
        let param_count = self.layout.len();

        // イシュー #1566: bias も渡された場合、weight と同じタイミングで
        // bias 側の slot・shape 妥当性を検証する（実際の書き込みより
        // 前に検証を済ませ、部分書き込み後のエラー打ち切りを避ける）。
        let expected_bias_shape = [g.shape()[1]];
        let bias_offset = match &bias {
            Some(b) => {
                let bl = self.layout.get(b.slot).ok_or_else(|| {
                    AutodiffError::InvalidArgument(format!(
                        "DeviceParamStore::fill_resident_weight_grad: bias slot {} is out of \
                         range (store has {} parameters)",
                        b.slot,
                        self.layout.len()
                    ))
                })?;
                if bl.shape.as_slice() != expected_bias_shape || bl.shape != b.shape {
                    return Err(AutodiffError::InvalidArgument(format!(
                        "DeviceParamStore::fill_resident_weight_grad: bias shape {:?} \
                         (registered {:?}) does not match g's column count {}",
                        b.shape, bl.shape, expected_bias_shape[0]
                    )));
                }
                Some(bl.offset)
            }
            None => None,
        };

        let Some(mem) = ops.memory_ops() else {
            self.resident_grad_capability.set(Some(false));
            return Ok(none_outcome);
        };

        // Bugbot 指摘（#1212）是正: `resident_grad_capability` が未確定
        // （`None`）の間は、`gemm_fp32_strict_into` の対応可否が判明する
        // 前に total_numel（全パラメータ分）サイズの永続 `grad_staging`
        // バッファをいきなり確保しない。記述時点（#1212）は CUDA／Metal が
        // `gemm_fp32_strict_into`（既定 `Unsupported`）に未対応で、確保だけ
        // 成功してから直後に非対応と判明する組み合わせが現実に起きた。
        // 現在は #1555・#1559 で両者とも実装済みだが、probe 方式は未対応の
        // バックエンド（ROCm・Mock）向けに維持している。素朴に総サイズを先に確保すると、二度と
        // 使われない全パラメータ分のデバイスバッファがストアの生存期間中
        // 残り続けてしまう（未使用バッファのリーク相当）。
        //
        // 対策として、`mn`（このパラメータ 1 個分）サイズの小さな probe
        // バッファへ `gemm_fp32_strict_into` を試し、成否が判明してから
        // （かつ成功した場合のみ）永続バッファを確保する。probe は
        // 関数末尾でスコープを抜けて解放されるため、非対応と判明した
        // 場合に残るデバイス側の痕跡はない。成功時は 1 回分の GEMM
        // 計算が余分に走る（probe への書き込み＋後段の永続バッファへの
        // 再計算）が、ストア生存期間中に 1 度だけ発生する初期化コストで
        // あり、対応可否が未確定の状態でストア全体分のメモリを無駄に
        // 握り続けるより安全側と判断する。probe は weight のみで
        // capability を確定する（bias 縮約の対応可否は weight とは独立
        // だが、`bias` を `Some` のまま渡しても `gemm_fp32_strict_into_
        // with_bias_reduce_tracked` の既定実装は `bias` を無視するだけで
        // 安全に動くため、probe 段階で bias を試す必要はない）。
        if self.resident_grad_capability.get().is_none() {
            let mn = expected_shape[0] * expected_shape[1];
            let mut probe = mem.alloc_zeroed(&[mn]).map_err(AutodiffError::Backend)?;
            // `_tracked` 版（`gemm_fp32_strict_into` ではなく）を使い
            // `self.failure_token` を渡す（codex-review 指摘・PR #1556）:
            // Metal の NT/TN encode-only 経路（`backend-metal::ops::
            // MetalBackendOps::gemm_fp32_strict_into` doc 参照）は
            // dispatch 登録直後に待たないため、`sgd_step_device_tracked`
            // と同様に encode と同一ロック区間で失敗トークンを登録して
            // おかないと、共有 `MetalContext` を使う別スレッドが先に
            // `synchronize()` してエラーを回収した場合に本ストアの後続
            // `download`／`upload_into` がそのエラーを observe できず、
            // 未完成な probe を「成功」として扱ってしまう。CPU 等の同期
            // 実装ではトークンはデフォルト実装により無視され挙動は
            // 変わらない。
            match ops.gemm_fp32_strict_into_tracked(x_t, g, &mut probe, 0, &self.failure_token) {
                Ok(()) => {
                    self.resident_grad_capability.set(Some(true));
                }
                Err(BackendError::Unsupported(_)) => {
                    self.resident_grad_capability.set(Some(false));
                    return Ok(none_outcome);
                }
                Err(e) => return Err(AutodiffError::Backend(e)),
            }
        }

        let mut staging_ref = self.grad_staging.borrow_mut();
        if staging_ref.is_none() {
            match mem.alloc_zeroed(&[total_numel]) {
                Ok(buf) => {
                    *staging_ref = Some(GradStaging {
                        buf,
                        filled: vec![None; param_count],
                        bias_host_routed: vec![None; param_count],
                    });
                }
                Err(BackendError::Unsupported(_)) => {
                    self.resident_grad_capability.set(Some(false));
                    return Ok(none_outcome);
                }
                Err(e) => return Err(AutodiffError::Backend(e)),
            }
        }
        // 上の分岐で `None` の場合は必ず `Some` を積んだため理論上到達
        // 可能なはずだが、`.expect()`（本番経路 panic）は
        // `.claude/rules/coding-rust.md`「本番経路で `unwrap()`/
        // `expect()` を使わない」に反するため、型付きエラーへ変換する
        // （codex-review 指摘 P1・#1212）。`RefCell` の外側から見て
        // 不変条件違反であり、呼び出し元が復旧不能な内部矛盾のため
        // `InvalidArgument` で fail-closed に拒否する。
        let staging = staging_ref.as_mut().ok_or_else(|| {
            AutodiffError::InvalidArgument(
                "DeviceParamStore::fill_resident_weight_grad: grad_staging はこの直前に \
                 Some へ初期化したはずだが None のままだった（契約違反）"
                    .to_string(),
            )
        })?;

        let current_serial = self.backward_serial.get();
        let same_serial_fill = staging.filled[slot].filter(|r| r.backward_serial == current_serial);
        if let Some(prev) = same_serial_fill {
            // codex-review 指摘 P0 追加是正（#1212）: 累積条件を
            // `backward_serial` の一致のみに頼ると、`snapshot_resident_
            // params` が同一 tape 上（あるいは別 tape 上）に発行した
            // 別の `Op::ResidentLeaf`（同じ store・slot を指すが
            // `NodeId` は異なる）の寄与を、weight tying による正当な
            // 再利用と区別できず誤って加算してしまう（モジュール冒頭・
            // [`ResidentFill`] doc 参照。同一 tape 上で
            // `snapshot_resident_params` の葉と `register_resident_
            // params` の葉の両方で forward→backward し loss を合算する
            // と、逆順走査で登録葉の書き込みの後に snapshot 葉の寄与が
            // 混入し、`step()` の `pending` 同一性検査をすり抜けて別の
            // 葉の勾配でパラメータを誤更新しうる）。
            //
            // 「同一 backward 内で同じ slot への 2 回目以降の寄与」を
            // 正当な weight tying 由来（accumulate してよい）と認める
            // のは、直前の書き込みが**同じ tape_id・同じ epoch・同じ
            // weight_node_id** から来ていた場合に限る。1 つでも異なれば
            // 別々の葉（由来不明の寄与の混入）とみなし、累積せず
            // 型付きエラーで fail-closed に拒否する
            // （`.claude/rules/security.md` A08）。呼び出し元
            // （`grad::vjp`）は本エラーを伝播するのみで、通常の
            // `contributions`（`grads.get(var)` 経由）へ迂回させない。
            if prev.tape_id != tape_id || prev.epoch != epoch || prev.node_id != weight_node_id {
                return Err(AutodiffError::InvalidArgument(format!(
                    "DeviceParamStore::fill_resident_weight_grad: slot {slot} は同一 \
                     backward 走査内で既に別の葉（tape_id={:?}, epoch={}, node_id={:?}）から \
                     寄与を受けている（今回: tape_id={:?}, epoch={}, node_id={:?}）。異なる \
                     `Op::ResidentLeaf` 由来の勾配を同一 slot へ加算することはできない \
                     （fail-closed）",
                    prev.tape_id, prev.epoch, prev.node_id, tape_id, epoch, weight_node_id
                )));
            }
            // 同一 backward 走査内で同じ slot（同一 `ResidentLeaf` weight）
            // へ 2 回目以降の寄与が来たケース（codex-review 指摘 P1・
            // #1212）: 同一 weight を複数の `linear_forward` で共有する
            // モデル（weight tying 等）では、各 `Op::LinearResident` の
            // VJP がこの関数を同じ slot に対して複数回呼ぶ。
            // `gemm_fp32_strict_into` 自体は「上書き契約」（`backend-cpu::
            // ops::CpuBackendOps::gemm_fp32_strict_into` doc・
            // `crates/backend-cpu/tests/gemm_into_parity.rs` が検証する
            // 既存契約であり、ここを累積契約へ変更すると当該テストの
            // 意図的な「NaN 事前充填領域は上書きされ、対象範囲は
            // `gemm_fp32_strict` と bit 完全一致する」検証と矛盾する）。
            // そのため、2 回目以降は `ops.gemm_fp32_strict`（ホスト
            // Tensor を返す既存経路）で寄与を計算し、共有ヘルパ
            // [`accumulate_into_resident_slot`] で現在の staging 値を
            // 読み戻してから加算し書き戻す（`backward::accumulate` が
            // ホスト勾配に対して行う「初回は代入・2 回目以降は加算」と
            // 同じ意味論を、resident 経路に対しても成立させる）。1
            // backward あたり「同一 weight が複数回使われる」場合にのみ
            // 発生する経路であり、単一使用の高速経路（初回 `_into`
            // 呼び出し）には影響しない。
            let contribution = ops
                .gemm_fp32_strict(x_t, g)
                .map_err(AutodiffError::Backend)?;
            let contribution = contribution.contiguous();
            let contribution_data = contribution.as_slice().ok_or_else(|| {
                AutodiffError::InvalidArgument(
                    "DeviceParamStore::fill_resident_weight_grad: contiguous() 後の寄与 \
                     テンソルが as_slice() で取得できない（契約違反）"
                        .to_string(),
                )
            })?;
            accumulate_into_resident_slot(
                mem,
                staging,
                offset,
                &expected_shape,
                contribution_data,
            )?;
            // `filled[slot]` は既に `Some(current_serial)`（このブロックへ
            // 入る条件そのもの）のため更新不要。

            // イシュー #1566: weight が tie（このブロック）の場合、
            // weight と同じ Linear を再利用するモデルでは bias の
            // `Var` も再利用されるのが通例——bias 自身の slot に
            // ついても独立に tie 判定・累積を行う（bias が weight の
            // 高速経路〈下記フレッシュ分岐〉で既に resident 充填済み
            // なら、ここで加算しなければその寄与が silently 失われる。
            // [`fill_bias_slot_via_host_reduce`] doc 参照）。
            let mut outcome = ResidentFillOutcome {
                weight_filled: true,
                bias_filled: false,
            };
            if let (Some(b), Some(b_offset)) = (&bias, bias_offset) {
                // codex-review・Cursor Bugbot 指摘是正（PR #1566）: bias
                // 縮約が resident 経由で書けるか（backend が
                // `gemm_fp32_strict_into_with_bias_reduce_tracked` の
                // 融合ディスパッチで実際に bias を書いたか）は weight の
                // resident 対応可否と独立（`weight_filled`／`bias_filled`
                // は独立契約。`ResidentResolver::fill_resident_weight_grad`
                // doc 参照）。weight のみ resident 対応・bias は非対応の
                // バックエンド（fresh 呼び出しで `bias_written == false`
                // のまま `staging.filled[bias.slot]` が未充填）では、
                // bias の最初の寄与は既に通常の `Gradients` 経由の累積
                // （`grad::vjp` の `!outcome.bias_filled` 分岐）へ回って
                // いる。ここで無条件に `fill_bias_slot_via_host_reduce`
                // を呼ぶと、その最初の寄与を検査せず resident staging
                // （今回の寄与のみ）で上書きしたことにしてしまい、
                // `step()` は resident 側しか見ないため最初の寄与が
                // silently 失われる。bias slot がこの backward 走査内で
                // 既に resident 充填済み（＝ bias も resident 経由に
                // 統一されている）場合に限り resident へ委譲し、そうで
                // なければ `bias_filled: false` のまま返して呼び出し元の
                // 通常累積（`Gradients` 経由）に一本化する。
                let bias_already_resident = staging.filled[b.slot]
                    .filter(|r| r.backward_serial == current_serial)
                    .is_some();
                if bias_already_resident {
                    outcome.bias_filled = fill_bias_slot_via_host_reduce(
                        mem,
                        staging,
                        b,
                        b_offset,
                        tape_id,
                        epoch,
                        current_serial,
                        g,
                    )?;
                } else {
                    // codex-review 指摘 P1 是正（イシュー #1566）:
                    // ここで bias 寄与はホスト `Gradients` 経由へ回る
                    // （`outcome.bias_filled` は初期値 `false` のまま）。
                    // 同じ backward 走査中に別の（fresh 経路の）呼び出しが
                    // 同じ bias slot をまだ未充填と見て resident 側へ
                    // 上書きし、この寄与を消してしまわないよう
                    // `bias_host_routed` へ記録する（`GradStaging::
                    // bias_host_routed` doc 参照）。
                    staging.bias_host_routed[b.slot] = Some(current_serial);
                }
            }
            return Ok(outcome);
        }

        // `_tracked` 版を使う理由は probe 呼び出しと同じ（上記コメント
        // 参照）。ここは永続 `grad_staging`（学習全体で使い回すバッファ）
        // への書き込みのため、トークン未登録による見落としの影響が
        // probe よりも大きい（`step()` の poison 検査まで気付けない）。
        // イシュー #1566: `bias`／`bias_offset` が揃っている場合のみ
        // bias 縮約も同一ディスパッチで試みる（`out` は同じ
        // `staging.buf`。weight・bias 独立の非破壊拡張契約——
        // `BackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked`
        // doc 参照）。
        //
        // codex-review 是正（PR #1566 レビュー指摘・weight フレッシュ／
        // bias 既充填の非対称ケース）: 融合ディスパッチ（GPU カーネル
        // `gemm_bias_grad_reduce_f32` の `out[gid] = acc;`・ホスト
        // フォールバックの `upload_into` いずれも「上書き契約」）へ
        // bias を渡すと、bias slot が既に**今回の backward 走査内**で
        // 別の寄与（同一 bias を共有する別の weight からの `fresh` 経路
        // 呼び出し等）で埋まっていた場合、その寄与を検査なしに上書き
        // してしまう（weight 自身の tie 判定・`fill_bias_slot_via_
        // host_reduce` のいずれもこの「weight は fresh だが bias slot
        // は既に別由来で埋まっている」非対称ケースを検査していなかった
        // ため見落とされていた）。bias slot がこの backward 走査内で
        // 未充填の場合に限り融合ディスパッチへ bias を含め、既に
        // 充填済みの場合は融合ディスパッチから bias を除外したうえで
        // weight 書き込み成功後に [`fill_bias_slot_via_host_reduce`]
        // （tie 判定・累積・由来不一致時の fail-closed 拒否を一本化した
        // 共有ロジック）へ委譲する。
        let bias_slot_prefilled = bias.as_ref().is_some_and(|b| {
            staging.filled[b.slot]
                .filter(|r| r.backward_serial == current_serial)
                .is_some()
        });
        // codex-review 指摘 P1 是正（イシュー #1566）: bias slot が
        // この backward 走査中に既に host route（`Gradients` 経由）へ
        // 回ったことがあるなら（`GradStaging::bias_host_routed` doc
        // 参照）、`filled` 側がまだ空でも「初回」と誤認して resident
        // 側へ上書きしない。`(w1,b1)→(w1,b2)→(w2,b2)` のような
        // weight 非 tie・bias tie のケースで、2 番目の呼び出し
        // （weight tie 分岐）が host route を選んだ後、3 番目の呼び出し
        // （別 weight の fresh 分岐）が bias を「未充填」と見て融合
        // ディスパッチへ含めてしまうと、2 番目の寄与が `step()` から
        // 見えなくなる（fail-closed。`.claude/rules/security.md` A08）。
        let bias_host_routed_now = bias
            .as_ref()
            .is_some_and(|b| staging.bias_host_routed[b.slot] == Some(current_serial));
        let bias_reduce_arg = match (&bias, bias_offset) {
            (Some(_), Some(off)) if !bias_slot_prefilled && !bias_host_routed_now => {
                Some((off, expected_bias_shape[0]))
            }
            _ => None,
        };
        match ops.gemm_fp32_strict_into_with_bias_reduce_tracked(
            x_t,
            g,
            &mut staging.buf,
            offset,
            bias_reduce_arg,
            &self.failure_token,
        ) {
            Ok(bias_written) => {
                staging.filled[slot] = Some(ResidentFill {
                    backward_serial: current_serial,
                    tape_id,
                    epoch,
                    node_id: weight_node_id,
                });
                self.resident_grad_capability.set(Some(true));
                let mut outcome = ResidentFillOutcome {
                    weight_filled: true,
                    bias_filled: false,
                };
                if bias_written && let Some(b) = &bias {
                    staging.filled[b.slot] = Some(ResidentFill {
                        backward_serial: current_serial,
                        tape_id,
                        epoch,
                        node_id: b.node_id,
                    });
                    outcome.bias_filled = true;
                } else if bias_slot_prefilled
                    && let (Some(b), Some(b_offset)) = (&bias, bias_offset)
                {
                    // bias slot は既に今回の走査内で充填済みのため融合
                    // ディスパッチから除外した（上記コメント）。tie 判定・
                    // 累積・由来不一致時の fail-closed 拒否は共有ロジック
                    // へ委譲する（由来一致なら加算、不一致なら拒否）。
                    outcome.bias_filled = fill_bias_slot_via_host_reduce(
                        mem,
                        staging,
                        b,
                        b_offset,
                        tape_id,
                        epoch,
                        current_serial,
                        g,
                    )?;
                } else if let Some(b) = &bias {
                    // bias 寄与はホスト `Gradients` 経由へ回る
                    // （`bias_written == false` かつ `bias_slot_prefilled
                    // == false`。バックエンドが bias 縮約に非対応、または
                    // 上記 `bias_host_routed_now` によりこの走査で今回
                    // 意図的にディスパッチから除外したケース）。
                    // `bias_host_routed` へ記録し、以後同じ backward
                    // 走査内の別呼び出しがこの bias slot を「未充填」と
                    // 誤認して resident 側へ上書きしないようにする
                    // （`GradStaging::bias_host_routed` doc・上記
                    // `bias_host_routed_now` コメント参照）。
                    staging.bias_host_routed[b.slot] = Some(current_serial);
                }
                Ok(outcome)
            }
            Err(BackendError::Unsupported(_)) => {
                staging.filled[slot] = None;
                self.resident_grad_capability.set(Some(false));
                Ok(none_outcome)
            }
            Err(e) => Err(AutodiffError::Backend(e)),
        }
    }
    fn resident_backward_fingerprint(&self) -> Option<(u64, u64, Option<u64>)> {
        Some((
            self.store_id,
            self.backward_serial.get(),
            self.pending.as_ref().map(|p| p.generation),
        ))
    }
}

/// `predict_device_chain_once` が受ける入力。ホスト入力は本体が upload して所有し、
/// 常駐入力（イシュー #3250）は利用者のバッファを借用するだけで解放しない。
enum ChainInput<'a> {
    Host(&'a Tensor<f32>),
    Resident(&'a DeviceBuffer<f32>),
}

/// `argmax_rows_device_tracked` が `f32` で書いたクラス添字 `[m]` を `i32` へ戻す。各要素が有限・整数・
/// 非負・`ARGMAX_ROWS_MAX_CLASSES` 以下であることを確かめ、満たさなければ型付きエラー（丸めた値を
/// 黙って受け入れない。イシュー #4376）。
fn classes_from_f32_indices(t: &Tensor<f32>) -> Result<Tensor<i32>, BackendError> {
    let host = t.contiguous();
    let src = host.as_slice().ok_or_else(|| {
        BackendError::InvalidArgument("argmax_rows: class buffer is not contiguous".to_string())
    })?;
    let max = fandhe_ai_tensor_core::ARGMAX_ROWS_MAX_CLASSES as f32;
    let mut out = Vec::with_capacity(src.len());
    for &v in src {
        if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || v > max {
            return Err(BackendError::InvalidArgument(format!(
                "argmax_rows: device returned an invalid class index {v}"
            )));
        }
        out.push(v as i32);
    }
    Tensor::new(out, t.shape()).map_err(BackendError::ShapeMismatch)
}

/// `Loss` 末尾の eval チェーンで「`Linear(None)` → 活性化部品」の 2 段に分ける活性化
/// （学習チェーン `train_chain.rs::act_part` が前活性値を持つ集合と同じ）。
fn is_split_activation(act: Activation) -> bool {
    matches!(
        act,
        Activation::Sigmoid | Activation::Tanh | Activation::Gelu
    )
}

/// `predict_device_chain_core` の末尾処理（イシュー #4376 の PR #4470 レビュー指摘）。
/// `Logits` は従来どおり最終出力を D2H する（`predict_device_chain*`）。`Loss` は最終出力（logits）から
/// デバイス上で損失スカラーを求め、loss（と `want_classes` のときだけ**デバイス上で求めた予測クラス
/// `[m]`**）を 1 回の `download_many`（待ち 1）で取り出す。logits `[m, C]` 全体はホストへ転送しない
/// （転送量は C に比例しない）。fit の検証（`fit_on` の val_loss・metrics）が使う読み取り専用の経路で、
/// 学習の損失〈`train_step_device_chain`〉と同じデバイス上の損失部品（mean）を共有する。
enum ChainTail<'a> {
    Logits,
    Loss {
        /// 目標の常駐入力（MSE は `[m, n]`・CE は `upload_class_targets` が置いた `[m]`）。
        y: &'a DeviceBuffer<f32>,
        kind: train_chain::ChainLoss,
        want_classes: bool,
        /// 最終出力（logits）も同じ `download_many` で読む（観測専用。#4378。通常の検証は `false`）。
        want_logits: bool,
    },
}

/// [`ChainTail`] に対応する戻り値。
enum ChainOutcome {
    Logits(Tensor<f32>),
    Loss {
        loss: f32,
        /// `want_classes` のときの予測クラス（`[m]`。`argmax_rows_device_tracked` の `f32` 添字を検証して
        /// `i32` へ戻したもの）。
        classes: Option<Tensor<i32>>,
        /// `want_logits` のときの最終出力（観測専用）。
        logits: Option<Tensor<f32>>,
    },
}

/// チェーンの入力バッファ（借用された常駐入力か、本体が所有する upload 済みバッファ）を返す。
fn chain_input_ref<'x>(
    borrowed: Option<&'x DeviceBuffer<f32>>,
    owned: &'x Option<DeviceBuffer<f32>>,
) -> Result<&'x DeviceBuffer<f32>, BackendError> {
    borrowed.or(owned.as_ref()).ok_or_else(|| {
        BackendError::InvalidArgument(
            "DeviceParamStore::predict_device_chain: chain input is missing".to_string(),
        )
    })
}

/// [`DeviceParamStore::predict_device_chain`] の 1 layer 分のステップ
/// （非 pub 型エイリアス。展開先はすべて既存の公開型のタプルのため、
/// 本エイリアス自体は新規 pub 型を公開面へ追加しない
/// 〈`docs/compat-api-scope.md` §5・設計文書決定 1(b)〉）。
type ChainStep<'a, 't> = (
    &'a ResidentLeaf<'t>,
    Option<&'a ResidentLeaf<'t>>,
    Activation,
);

impl DeviceParamStore {
    /// `params`（呼び出し元の位置対応契約に従うホスト常駐パラメータ列。
    /// 典型的には `fandhe_ai::compat::Sequential::trainable_parameters()`
    /// の戻り値）を 1 本の連結バッファへまとめ、`tape` のバックエンドへ
    /// **1 回だけ** アップロードして `DeviceParamStore` を構築する
    /// （#1023）。
    ///
    /// `tape.ops().memory_ops()` が `None`（`MemoryOps` 未実装バックエンド）
    /// の場合は [`BackendError::Unsupported`] を返す（`memory_ops()` を
    /// 呼ぶフォールバック合成は設けない。設計文書 §3.2 改訂）。momentum の
    /// velocity バッファはここでは確保しない（初回 `step()` で遅延確保。
    /// PyTorch `torch.optim.SGD` の `state['momentum_buffer']` 初期化
    /// タイミングと同じ。`fandhe_ai_autodiff::optim::sgd::Sgd` の
    /// `velocity` フィールド doc 参照）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::compat::Sequential::init_device_param_store`／`init_device_param_store_with_param_groups` を使う（store の構築入口）。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn new(tape: &Tape, params: &[&Tensor<f32>]) -> Result<DeviceParamStore, BackendError> {
        let device = tape.ops().device();
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::new: backend does not implement MemoryOps".to_string(),
            )
        })?;

        // 連結: 各パラメータの contiguous 要素列を登録順に 1 本の
        // `Vec<f32>` へ積み、`layout` に offset/numel を記録する
        // （要素の並び替えは行わないため、per-param upload と同じ
        // 要素順序を保つ）。
        let mut layout = Vec::with_capacity(params.len());
        let mut flat: Vec<f32> = Vec::new();
        let mut total_numel: usize = 0;
        for p in params {
            let contiguous = p.contiguous();
            let data = contiguous.as_slice().unwrap_or(&[]);
            let numel = data.len();
            let offset = total_numel;
            total_numel = total_numel.checked_add(numel).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::new: total parameter element count overflows usize"
                        .to_string(),
                )
            })?;
            layout.push(ParamLayout {
                shape: p.shape().to_vec(),
                offset,
                numel,
            });
            flat.extend_from_slice(data);
        }
        let flat_tensor = Tensor::new(flat, &[total_numel]).map_err(BackendError::ShapeMismatch)?;
        let params_buf = mem.upload(&flat_tensor)?;

        Ok(DeviceParamStore {
            device,
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            layout,
            total_numel,
            params: params_buf,
            velocity: None,
            adam_m: None,
            adam_v: None,
            adam_state: None,
            rmsprop_square_avg: None,
            rmsprop_grad_avg: None,
            rmsprop_momentum: None,
            rmsprop_state: None,
            adagrad_state_sum: None,
            adagrad_state: None,
            lamb_m: None,
            lamb_v: None,
            lamb_state: None,
            slot_groups: None,
            step_count: 0,
            sgd_used: false,
            poisoned: AtomicBool::new(false),
            pending: None,
            failure_token: DispatchFailureCell::new(),
            chain_scratch: std::sync::Mutex::new(None),
            chain_scratch_unsupported: AtomicBool::new(false),
            chain_scratch_probed: AtomicBool::new(false),
            grad_staging: RefCell::new(None),
            backward_serial: Cell::new(0),
            resident_grad_capability: Cell::new(None),
            next_pending_generation: 0,
            train_chain_grad: None,
            train_chain_loss: None,
            train_chain_generation: 0,
            train_chain_grad_fresh: false,
            train_chain_host_loss: None,
            train_chain_hold: Vec::new(),
            train_chain_bufs: None,
            train_chain_bufs_alt: None,
            train_chain_retired: VecDeque::new(),
            device_sync_epoch: AtomicU64::new(0),
            train_chain_caps: train_chain::TrainChainCaps::default(),
        })
    }

    /// このストアが常駐するデバイス。
    pub fn device(&self) -> Device {
        self.device
    }

    /// 新しい `PendingForward` へ払い出す世代番号を採番する（codex-review
    /// 追加是正・イシュー #1212）。`register_resident_params`／
    /// `register_resident_leaves`（非推奨版）が呼ばれるたびに 1 回だけ
    /// 呼ぶ（`next_pending_generation` doc 参照）。`wrapping_add` を使う
    /// 理由は `backward_serial`（同モジュール）と同じ: 現実的な呼び出し
    /// 回数で `u64` が一周することはなく、fail-closed 側に倒すより
    /// パニックしない安全側を優先する。
    fn alloc_pending_generation(&mut self) -> u64 {
        let generation = self.next_pending_generation;
        self.next_pending_generation = self.next_pending_generation.wrapping_add(1);
        generation
    }

    /// このストアが保持するパラメータ件数（連結バッファの要素数
    /// `total_numel` ではなく `layout` の登録件数。#1023）。
    pub fn len(&self) -> usize {
        self.layout.len()
    }

    /// パラメータ件数が 0 か判定する（`clippy::len_without_is_empty` 対応）。
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// 4 つの状態機械エントリ（`step`／`sync_to_host`／
    /// `register_resident_params`／`snapshot_resident_params`）が共通で
    /// 呼ぶ poison 検査。既に `poisoned` なら即座に拒否する。まだ
    /// `poisoned` でなくても `failure_token`（イシュー #1017）が
    /// 設定済み（Metal バッチの遅延実行時エラーが `synchronize` 時点で
    /// 判明した）なら、ここで `poisoned` へ自己遷移してから拒否する
    /// （モジュール冒頭「遅延失敗トークン経由の poison」参照。`ops` 側
    /// からの能動的な通知を待たず、次にストアへアクセスした経路が
    /// 検出する設計）。
    fn check_not_poisoned(&self) -> Result<(), BackendError> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Err(BackendError::StorePoisoned);
        }
        if self.failure_token.is_set() {
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(BackendError::StorePoisoned);
        }
        Ok(())
    }

    fn check_device(&self, tape: &Tape) -> Result<(), BackendError> {
        if tape.ops().device() != self.device {
            return Err(BackendError::DeviceMismatch);
        }
        Ok(())
    }

    /// 連結バッファを **1 回だけ** ダウンロードし、`layout` に従って
    /// 元の shape ごとの `Tensor<f32>` 列（登録順）へ分割する
    /// （`sync_to_host` が使う。#1023 で連結バッファ化した際に、
    /// パラメータごとに download を繰り返していた旧実装から切り出した。
    /// 「R3」設計〈モジュール冒頭「パラメータ横断の単一連結バッファ化」
    /// 参照〉により `register_resident_params`／
    /// `snapshot_resident_params` は forward 用の葉登録に本メソッドを
    /// 使わなくなった——それらは download を伴わない
    /// `Self::checked_resident_buffer` 経由の [`DeviceBufferView`] を
    /// 使う）。`mem` は呼び出し元が `check_device` 済みの
    /// `tape.ops().memory_ops()` を渡す契約。
    fn download_split(&self, mem: &dyn MemoryOps) -> Result<Vec<Tensor<f32>>, BackendError> {
        let flat = mem.download(&self.params)?;
        let contiguous = flat.contiguous();
        let data = contiguous.as_slice().unwrap_or(&[]);
        self.layout
            .iter()
            .map(|l| {
                let slice = data[l.offset..l.offset + l.numel].to_vec();
                Tensor::new(slice, &l.shape).map_err(BackendError::ShapeMismatch)
            })
            .collect()
    }

    /// `pending`（現在 `step()` が消費しようとしている登録、または
    /// ホスト読み出し公開 API が参照している登録）の各 slot について、
    /// 今回の backward で `ResidentResolver::fill_resident_weight_grad`
    /// がデバイス常駐のまま新鮮に直接書き込んだかどうかを判定する
    /// （鮮度検査＋同一性検査）。`step()`（更新フェーズの分岐）と
    /// `resident_grads_to_host`／`param_grads_to_host`（イシュー
    /// #1479・ホスト読み出し公開 API）が同一の判定ロジックを共有する
    /// ための抽出（`.claude/rules/security.md` A08「判定ロジックの
    /// 二重管理・ドリフト防止」）。
    ///
    /// 判定の根拠（codex-review 指摘 P0・イシュー #1212）:
    /// `staging.filled[i] == Some(current_serial)` だけでは「このストア
    /// 自身の状態」しか見ておらず、呼び出し元が渡した `grads` 引数が
    /// その状態を生んだ backward 呼び出しの戻り値であることを検証
    /// できない（全パラメータが resident 化されたモデルでは以降
    /// `grads.get()` が一度も呼ばれないため、別 `Tape`／別
    /// `DeviceParamStore`／古い backward 呼び出しに由来する `grads` を
    /// 渡しても検出できず更新が成功してしまう）。そこで
    /// `grads.resident_fingerprint()`（`Tape::backward_with_resident` が
    /// `ResidentResolver::resident_backward_fingerprint` から焼き込んだ
    /// 値）が `(self.store_id, current_serial, Some(pending.generation))`
    /// と一致する場合のみ `staging.filled` を信頼する。**3 つ目の要素
    /// （`pending.generation`）**は「backward → step 完了 →
    /// `register_resident_params` で新しい葉を再登録 → backward を
    /// 呼ばずに同じ古い `Gradients` を再び渡す」手順を検出するため
    /// （`register_resident_params` は `backward_serial` を変更しない
    /// ため世代番号がなければ検出できない。`PendingForward::generation`
    /// doc 参照）。
    ///
    /// さらに slot ごとに記録済みの由来（`tape_id`／`epoch`／
    /// `node_id`）を現在の `pending` の対応する葉と突き合わせる
    /// （codex-review 指摘 P0 追加是正・イシュー #1212）:
    /// `DeviceParamStore::snapshot_resident_params` は `pending` を
    /// 変更せずに新しい `Op::ResidentLeaf` を発行できるため、別
    /// テープ・別 snapshot 呼び出しの葉で backward しても
    /// `(store_id, backward_serial, generation)` が偶然一致してしまう
    /// 場合がある（`GradStaging::filled`／[`ResidentFill`] doc 参照）。
    ///
    /// 不一致・未充填の slot は呼び出し元が通常の `grads.get(var)`
    /// 経路へフォールバックする契約（resident 経由が実際に成功して
    /// いた slot は `grads` 側に対応する寄与が存在しないため、
    /// `grads.get(var)` は `Ok(None)` を返し `MissingGradient` で
    /// fail-closed に拒否される）。戻り値は `pending.node_ids` と同じ
    /// 長さ（`i` 番目が `true` ならその slot は新鮮な resident 充填）。
    fn resident_filled_slots(&self, pending: &PendingForward, grads: &Gradients) -> Vec<bool> {
        let current_serial = self.backward_serial.get();
        let grads_match_current_backward = grads.resident_fingerprint()
            == Some((self.store_id, current_serial, Some(pending.generation)));
        if !grads_match_current_backward {
            return vec![false; pending.node_ids.len()];
        }
        let staging_ref = self.grad_staging.borrow();
        match staging_ref.as_ref() {
            Some(staging) => (0..pending.node_ids.len())
                .map(|i| {
                    staging.filled.get(i).copied().flatten().is_some_and(|r| {
                        r.backward_serial == current_serial
                            && r.tape_id == pending.tape_id
                            && r.epoch == pending.epoch
                            && pending.node_ids.get(i) == Some(&r.node_id)
                    })
                })
                .collect(),
            None => vec![false; pending.node_ids.len()],
        }
    }

    /// [`GradStaging::buf`] を **1 回だけ** ダウンロードし、`filled[i]`
    /// が `true` の slot のみ `layout[i]` の `offset`／`numel` で切り出す
    /// （イシュー #1479・ホスト読み出し公開 API `resident_grads_to_host`／
    /// `param_grads_to_host` が使う。`Self::download_split` の
    /// `grad_staging` 版）。`filled[i] == false` の slot は `None`
    /// （呼び出し元がホスト計算勾配へフォールバックする対象）。
    ///
    /// `mem` は呼び出し元が `check_device` 済みの
    /// `tape.ops().memory_ops()` を渡す契約（`download_split` と同じ）。
    /// `filled` に `true` が含まれるにもかかわらず `grad_staging` が
    /// `None`（`resident_filled_slots` が resident 経由の充填ありと
    /// 判定したのに staging バッファ自体が存在しない）は状態機械の
    /// 契約違反であり、添字 panic を作らず [`BackendError::
    /// InvalidArgument`] で fail-closed に拒否する（`.claude/rules/
    /// security.md` A03「境界検査」）。
    fn download_staging_slots(
        &self,
        mem: &dyn MemoryOps,
        filled: &[bool],
    ) -> Result<Vec<Option<Tensor<f32>>>, BackendError> {
        if !filled.iter().any(|&f| f) {
            return Ok(vec![None; filled.len()]);
        }
        let staging_ref = self.grad_staging.borrow();
        let staging = staging_ref.as_ref().ok_or_else(|| {
            BackendError::InvalidArgument(
                "DeviceParamStore::download_staging_slots: filled slot present but \
                 grad_staging is None (state machine contract violation)"
                    .to_string(),
            )
        })?;
        let flat = mem.download(&staging.buf)?;
        let contiguous = flat.contiguous();
        let data = contiguous.as_slice().unwrap_or(&[]);
        filled
            .iter()
            .zip(self.layout.iter())
            .map(|(&is_filled, l)| {
                if !is_filled {
                    return Ok(None);
                }
                let end = l.offset.checked_add(l.numel).ok_or_else(|| {
                    BackendError::InvalidArgument(
                        "DeviceParamStore::download_staging_slots: offset + numel overflow"
                            .to_string(),
                    )
                })?;
                if end > data.len() {
                    return Err(BackendError::InvalidArgument(format!(
                        "DeviceParamStore::download_staging_slots: slot range {}..{end} out of \
                         bounds (staging buffer has {} elements)",
                        l.offset,
                        data.len()
                    )));
                }
                let slice = data[l.offset..end].to_vec();
                Tensor::new(slice, &l.shape)
                    .map(Some)
                    .map_err(BackendError::ShapeMismatch)
            })
            .collect()
    }

    /// forward 用: 現在デバイス上にある各パラメータを `tape` の
    /// `Op::ResidentLeaf` ノードとして**毎回新規登録**し（`tape.
    /// push_resident_leaf(...)`。ホストへの download を伴わない。本
    /// イシュー #1022 の中核）、`step()` が消費するまで
    /// [`BackendError::PendingForwardUnconsumed`] で以後の再登録を拒否する
    /// （モジュール冒頭「状態機械」参照）。
    ///
    /// **#1022 による変更**: 旧実装（`register_resident_params`。現在は
    /// `#[deprecated]`）は `mem.download(buf)` でホストへ落としてから
    /// `tape.var(&tensor)`（`Op::Leaf`）に登録していた（設計文書 §3.3b が
    /// 「本段階で残る転送」と明記していたもの）。本メソッドはこの
    /// download を排除し、代わりに `Op::ResidentLeaf`（ホスト値を持たない
    /// テープノード）を登録して不透明型 [`ResidentLeaf`] を返す（`Var` を
    /// 返さない理由は同型の doc 参照）。呼び出し元は返った `ResidentLeaf`
    /// を [`Self::linear_forward`] へ渡して forward する。
    ///
    /// **#1023「R3」による変更**: `DeviceParamStore` はパラメータを
    /// 個別の `DeviceBuffer` としてではなく単一の連結バッファ
    /// （`self.params`）として保持するため、各パラメータは `self.layout`
    /// の添字（`slot`）で識別する。`shape` は `layout[slot].shape` から
    /// 取得し、実際のバッファ範囲（オフセット）へのアクセスは
    /// forward 時（[`Self::linear_forward`]）に
    /// `Self::checked_resident_buffer` が解決する。
    ///
    /// **命名（codex-review PR #1059 P1 是正）**: `DeviceParamStore` は
    /// `facade` の公開 API（crates.io `fandhe-ai` 0.4.0 で公開済み。
    /// `crates/facade/src/lib.rs` の再エクスポート）であり、旧
    /// `register_resident_params`（`Result<Vec<Var<'t>>, _>` を返す）の
    /// 戻り型を本メソッドへ直接差し替えると SemVer 破壊的変更になる。
    /// そのため常駐 forward（D2H を伴わない）経路は新規メソッド名
    /// `register_resident_params` として追加し、旧名はホスト
    /// download を伴う旧挙動のまま `#[deprecated]` として維持する
    /// （下記 [`Self::register_resident_params`] 参照）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::forward_resident` が内部で消費する。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn register_resident_params<'t>(
        &mut self,
        tape: &'t Tape,
    ) -> Result<Vec<ResidentLeaf<'t>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if self.pending.is_some() {
            return Err(BackendError::PendingForwardUnconsumed);
        }
        let mut leaves = Vec::with_capacity(self.layout.len());
        let mut node_ids = Vec::with_capacity(self.layout.len());
        for (slot, layout) in self.layout.iter().enumerate() {
            let shape = layout.shape.clone();
            let node_id = tape.push_resident_leaf(shape.clone(), self.store_id, slot);
            node_ids.push(node_id);
            leaves.push(ResidentLeaf {
                node_id,
                store_id: self.store_id,
                slot,
                shape,
                tape_id: tape.id,
                _marker: PhantomData,
            });
        }
        let generation = self.alloc_pending_generation();
        self.pending = Some(PendingForward {
            tape_id: tape.id,
            epoch: tape.epoch(),
            node_ids,
            generation,
        });
        Ok(leaves)
    }

    /// 推論用の読み取り専用版（[`Self::register_resident_params`] と
    /// 異なり `pending` 状態を変化させない。`step()` で消費する必要が
    /// ないため）。D2H を伴わず [`ResidentLeaf`] を返す（`Self::
    /// register_resident_params` と同じ理由・命名判断。上記 doc 参照）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::predict_resident`・`predict_resident_input`・`train_step_resident` が内部で消費する。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn snapshot_resident_params<'t>(
        &self,
        tape: &'t Tape,
    ) -> Result<Vec<ResidentLeaf<'t>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        Ok(self
            .layout
            .iter()
            .enumerate()
            .map(|(slot, layout)| {
                let shape = layout.shape.clone();
                let node_id = tape.push_resident_leaf(shape.clone(), self.store_id, slot);
                ResidentLeaf {
                    node_id,
                    store_id: self.store_id,
                    slot,
                    shape,
                    tape_id: tape.id,
                    _marker: PhantomData,
                }
            })
            .collect())
    }

    /// forward 用（**非推奨・互換維持版**）: 現在デバイス上にある各
    /// パラメータをホストへ **`download` してから**（D2H を伴う）
    /// `tape.var(&tensor)`（`Op::Leaf`）へ登録し、`step()` が消費するまで
    /// [`BackendError::PendingForwardUnconsumed`] で以後の再登録を拒否する
    /// （モジュール冒頭「状態機械」参照。イシュー #1022 以前の挙動を
    /// そのまま維持する）。
    ///
    /// **非推奨の理由（codex-review PR #1059 P1 是正）**: `DeviceParamStore`
    /// は `facade` の公開 API（crates.io `fandhe-ai` 0.4.0 で公開済み）
    /// であり、本メソッドの戻り型 `Result<Vec<Var<'t>>, BackendError>` は
    /// SemVer 契約の一部である。イシュー #1022 の D2H 排除（forward の
    /// たびに weight/bias をホストへ download しない）を導入する際、
    /// 戻り型を非破壊に変更できなかったため（`Var<'t>` と
    /// `ResidentLeaf<'t>` は異なる型）、D2H を伴わない新経路は
    /// [`Self::register_resident_params`] という別名で追加し、本メソッド
    /// は旧シグネチャ・旧挙動（download を伴う）のまま維持して既存
    /// 呼び出し元の互換性を壊さない。新規コードは
    /// [`Self::register_resident_params`]（`ResidentLeaf` を
    /// [`Self::linear_forward`] へ渡す設計）を使うこと。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型である。facade では未サポート（入口なし。docs/facade-handson-usability-decision.md §10 論点 10）。対応表は [`DeviceParamStore`] の型 doc を参照。
    #[deprecated(
        since = "0.5.0",
        note = "毎 step の D2H（ホスト download）を伴う。D2H を排除した \
                register_resident_params を使うこと"
    )]
    pub fn register_resident_leaves<'t>(
        &mut self,
        tape: &'t Tape,
    ) -> Result<Vec<Var<'t>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if self.pending.is_some() {
            return Err(BackendError::PendingForwardUnconsumed);
        }
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::register_resident_leaves: backend does not implement \
                 MemoryOps"
                    .to_string(),
            )
        })?;
        let tensors = self.download_split(mem)?;
        // Cursor Bugbot 指摘（PR #1057）対応: `download` 呼び出し中に
        // 別スレッドが先に `synchronize` して GPU fault を検出し
        // `failure_token` をセットした場合、この関数冒頭の
        // `check_not_poisoned` はその発生前に通過済みのため見逃す
        // （`MetalContext::synchronize` は commit 済みバッチを一度だけ
        // drain するため、後続の `download` 内 `synchronize` 呼び出しは
        // 既に空の committed リストに対して成功扱いで返り、実際は無効な
        // バッファ内容を読んだ可能性がある）。`download` 完了直後にも
        // 再検査し、その間に poison 化していれば結果を破棄して拒否する。
        self.check_not_poisoned()?;
        let mut vars = Vec::with_capacity(tensors.len());
        let mut node_ids = Vec::with_capacity(tensors.len());
        for tensor in &tensors {
            let var = tape.var(tensor);
            node_ids.push(var.node_id());
            vars.push(var);
        }
        let generation = self.alloc_pending_generation();
        self.pending = Some(PendingForward {
            tape_id: tape.id,
            epoch: tape.epoch(),
            node_ids,
            generation,
        });
        Ok(vars)
    }

    /// 推論用の読み取り専用版（**非推奨・互換維持版**）。
    /// [`Self::register_resident_leaves`]（非推奨版）と異なり `pending`
    /// 状態を変化させない。非推奨の理由・移行先は同メソッドの doc を
    /// 参照（D2H を伴わない新経路は [`Self::snapshot_resident_params`]）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型である。facade では未サポート（入口なし。docs/facade-handson-usability-decision.md §10 論点 10）。対応表は [`DeviceParamStore`] の型 doc を参照。
    #[deprecated(
        since = "0.5.0",
        note = "毎回の D2H（ホスト download）を伴う。D2H を排除した \
                snapshot_resident_params を使うこと"
    )]
    pub fn snapshot_resident_leaves<'t>(
        &self,
        tape: &'t Tape,
    ) -> Result<Vec<Var<'t>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::snapshot_resident_leaves: backend does not implement \
                 MemoryOps"
                    .to_string(),
            )
        })?;
        let tensors = self.download_split(mem)?;
        // `register_resident_leaves`（非推奨版）と同じレース（Cursor
        // Bugbot 指摘・PR #1057）への対処: `download` の間に別スレッドが
        // GPU fault を検出し `failure_token` を設定した可能性があるため、
        // 返却直前に再検査する。
        self.check_not_poisoned()?;
        Ok(tensors.iter().map(|t| tape.var(t)).collect())
    }

    /// `store_id`／`slot` を検証したうえで、連結バッファ（`self.params`）
    /// 内の対応する要素範囲を指す [`DeviceBufferView`] を返す（イシュー
    /// #1022・#1023「R3: 要素オフセット付き常駐ビュー」）。
    /// [`Self::linear_forward`]・[`ResidentResolver::resident_buffer`] の
    /// 共通実装。別ストアの葉が混入した場合・`slot` が範囲外の場合は
    /// fail-closed に拒否する（`.claude/rules/security.md` A08）。範囲
    /// （`offset + numel <= self.params.numel()`）自体は
    /// [`DeviceBufferView::new`] が構築時に検証する（`layout` の不変条件
    /// より通常は必ず成功するが、本番経路で panic させない方針
    /// （`.claude/rules/coding-rust.md`）に従い `?` でそのまま伝播する）。
    fn checked_resident_buffer(
        &self,
        store_id: u64,
        slot: usize,
    ) -> Result<DeviceBufferView<'_>, BackendError> {
        if store_id != self.store_id {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore: resident leaf belongs to a different DeviceParamStore \
                 (store_id mismatch)"
                    .to_string(),
            ));
        }
        let layout = self.layout.get(slot).ok_or_else(|| {
            BackendError::InvalidArgument(format!(
                "DeviceParamStore: resident leaf slot {slot} is out of range (store has {} \
                 parameters)",
                self.layout.len()
            ))
        })?;
        DeviceBufferView::new(&self.params, layout.offset, &layout.shape)
    }

    /// forward 用: `weight`（・`bias`）をデバイス常駐のまま
    /// `BackendOps::gemm_resident_rhs`（`tensor-core`）へ渡し、
    /// `y = input.matmul(weight) (+ bias)` を計算してテープへ
    /// `Op::LinearResident` として記録する（イシュー #1022 の中核・
    /// #1023「R3」で連結バッファ内のオフセットビュー経由に変更）。
    ///
    /// `input`（活性化値）はホスト常駐のまま渡してよい（本イシューが
    /// 排除する D2H は weight／bias のものに限る。§1.2 の解釈）。
    /// `weight`／`bias` はいずれも `self`（同一 `DeviceParamStore`）が
    /// **同じ `tape` に対して** [`Self::register_resident_params`]／
    /// [`Self::snapshot_resident_params`] で返した [`ResidentLeaf`] で
    /// なければならない（`Self::checked_resident_buffer` が
    /// `store_id`／`slot` を検証し、本メソッドが `tape_id` を検証する。
    /// イシュー #1022 P1 是正: ライフタイム `'t` のみでは `Tape` の
    /// 同一性を保証しないため、`store_id`／`slot` の検証だけでは
    /// 「別の `Tape` 上で発行された同じストアの葉」を通してしまう
    /// 抜け穴があった。`grad::vjp` の `Op::LinearResident` 分岐が
    /// `nodes[weight.0]` を当該 `tape` の `nodes` に対して引くため、
    /// 別テープのノード ID が混入すると範囲外添字・無関係ノード誤読の
    /// 余地がある。ここで fail-closed に拒否することで、`grad.rs` 側の
    /// `nodes.get(...)` 検査と合わせた縦深防御とする）。
    ///
    /// `bias` は `Some` の場合 `[n]`（`weight` の列数）への厳密一致のみ
    /// 対応する（`BackendOps::gemm_resident_rhs` の融合カーネル契約と
    /// 同じ。ブロードキャスト全般は非対応のため、この形状検査はカーネル
    /// 本体へ触れる前にここで行う。REQ-8・OWASP A03）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade では未サポート（入口なし。同 §10 論点 10）。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn linear_forward<'t>(
        &self,
        tape: &'t Tape,
        input: &Var<'t>,
        weight: &ResidentLeaf<'t>,
        bias: Option<&ResidentLeaf<'t>>,
    ) -> Result<Var<'t>, BackendError> {
        self.linear_forward_with_activation(tape, input, weight, bias, Activation::None)
    }

    /// [`Self::linear_forward`] の activation 融合版（イシュー #1044・
    /// `docs/kernel-fusion.md` §2.2「学習経路への結線」）。次層が
    /// `ReLU` の場合、呼び出し元（`fandhe_ai_facade::compat::sequential::
    /// Sequential::forward_from_flat_leaves`）が `act: Activation::Relu`
    /// を渡し、`ReLU` 層自体のノード追加をスキップする。層あたりの
    /// カーネル起動数を「gemm+bias（`Op::LinearResident`）→ 別ノードの
    /// `relu`」の 2 起動から「gemm+bias+act」の 1 起動へ減らす。
    ///
    /// `act` 以外の契約（`ResidentLeaf` の tape 一致検査・bias shape
    /// 厳密一致・D2H 排除）は [`Self::linear_forward`] と同一。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。利用者の入口は `fandhe_ai::compat::Sequential::forward_resident`・`predict_resident`（フォールバック時）・`train_step_resident`（チェーンが `Unsupported` のときのフォールバック経由）。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn linear_forward_with_activation<'t>(
        &self,
        tape: &'t Tape,
        input: &Var<'t>,
        weight: &ResidentLeaf<'t>,
        bias: Option<&ResidentLeaf<'t>>,
        act: Activation,
    ) -> Result<Var<'t>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if input.tape_id() != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if weight.tape_id != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if let Some(b) = bias
            && b.tape_id != tape.id
        {
            return Err(BackendError::TapeMismatch);
        }

        let w_buf = self.checked_resident_buffer(weight.store_id, weight.slot)?;
        let b_buf = match bias {
            Some(b) => Some(self.checked_resident_buffer(b.store_id, b.slot)?),
            None => None,
        };
        if let (Some(b), Some(n)) = (&b_buf, w_buf.shape().get(1))
            && b.shape() != [*n]
        {
            return Err(BackendError::ShapeMismatch(
                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![*n],
                },
            ));
        }

        // `input` のホスト値は `materialize_fallible`（層 1。`Var::
        // matmul` 等と同じ経路）で取得する。`Var::to_tensor()`（層 2・
        // 非 fallible）ではなくこちらを使う理由: forward 演算の失敗
        // （`Unsupported` 以外の `run_fused` エラー等）を黙示的に吸収
        // させず、本メソッドの `Result` へそのまま伝播させるため
        // （`docs/fusion-graph-design.md` §3.5.2 の層 1 契約）。
        let x_val = {
            // `nodes`（`pub(crate) RefCell<Vec<TapeNode>>`）はクレート内
            // 限定公開のため同一クレート（`autodiff`）内の本ファイルから
            // 直接借用できる（`var.rs::Var::matmul` と同じ借用パターン）。
            let nodes = tape.nodes.borrow();
            crate::tape::materialize_fallible(&nodes, tape.ops(), input.node_id())
                .map_err(autodiff_err_to_backend)?
                .clone()
        };

        let y = tape
            .ops()
            .gemm_resident_rhs_act(&x_val, w_buf, b_buf, act)?;
        let node_id = tape.push_eager(
            Op::LinearResident {
                input: input.node_id(),
                weight: weight.node_id,
                bias: bias.map(|b| b.node_id),
                act,
            },
            y,
        );
        Ok(Var::from_raw(tape, node_id))
    }

    /// 推論 forward チェーン（`Linear`〈＋`ReLU` 融合〉の連なり）を、
    /// 入力側 `upload` 1 回・出力側 `download` 1 回のみに同期点を集約して
    /// 計算する（`docs/inference-chain-single-sync-design.md`。イシュー
    /// #1688・親 #1581／#1580）。層ごとに `BackendOps::
    /// linear_forward_device_tracked`（`a`／`w`／`bias`／戻り値すべて
    /// [`DeviceBuffer`] 常駐）を呼び、層境界ごとの D2H／H2D を発生させ
    /// ない（`linear_forward_with_activation` はホスト `Tensor` を
    /// 返すため層ごとに同期点が生じる。本メソッドはその固定費を
    /// 除去する経路）。
    ///
    /// `steps` の各要素は `(weight, bias, act)` で、`weight`／`bias` は
    /// `self` が同じ `tape` に対して発行した [`ResidentLeaf`] でなければ
    /// ならない（`checked_resident_buffer` が `store_id`／`slot` を、
    /// 本メソッドが `tape_id` を検証する。`linear_forward_with_activation`
    /// と同じ縦深防御）。
    ///
    /// バックエンドが `linear_forward_device_tracked` を実装しない場合
    /// （既定委譲経由で `linear_forward_device` の既定実装が返す）
    /// [`BackendError::Unsupported`] をそのまま伝播する。呼び出し元
    /// （`fandhe_ai_facade::compat::sequential::Sequential::
    /// predict_resident`）はこれを検出して現行の per-layer 経路へ全体
    /// フォールバックする契約とする（部分的にチェーンを進めた結果を
    /// 使わない。設計文書決定 7）。
    ///
    /// # poison（失敗トークン）契約
    ///
    /// Metal のコマンドバッファ共有下では、`download` 自体が `Ok` を
    /// 返した後でも、他スレッドが検出したバッチエラーが
    /// `self.failure_token` へ遅れて反映される可能性がある
    /// （`sgd_step_device_tracked` doc の 4 状態機械エントリと同型の
    /// レース）。本メソッドは `download` 完了後に `failure_token.
    /// is_set()` を再検査し、セット済みなら `self.poisoned` を立てて
    /// `BackendError::StorePoisoned` を返す（`register_resident_leaves`
    /// の「事後再検査」パターンと同じ）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::predict_resident` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn predict_device_chain<'t>(
        &self,
        tape: &'t Tape,
        input: &Tensor<f32>,
        steps: &[ChainStep<'_, 't>],
    ) -> Result<Tensor<f32>, BackendError> {
        // イシュー #3205: 別スレッドの Graph capture と衝突した場合
        // （`DeviceContextCaptureInProgress`）は、全体の待ち上限
        // （`PREDICT_CAPTURE_WAIT_TIMEOUT`）の範囲で capture 終了を待ってチェーン全体を
        // やり直す。複数スレッドが続けて capture を始める（R1(b) の並列テスト）と、
        // 1 回の再試行では次の capture に再び当たりうるため、上限内で繰り返す
        // （GB10 の R1(b) 再判定で 1 回だけの再試行は 3/5 件失敗した。
        // `docs/perf/infer-chain-fixed-cost-reduction-3205.md` §10）。本メソッドは store を
        // 書き換えないため、やり直しで部分結果は漏れない。待てなければ
        // （期限切れ・自スレッドが driver 呼び出し中）従来のエラーのまま返す。
        let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
        loop {
            match self.predict_device_chain_once(tape, ChainInput::Host(input), steps) {
                Err(BackendError::DeviceContextCaptureInProgress { ordinal }) => {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                    }
                    tape.ops().wait_device_capture_idle(remaining)?;
                }
                other => return other,
            }
        }
    }

    /// [`Self::predict_device_chain`] の常駐入力版（イシュー #3250 P3）。入力は
    /// [`ResidentInput`]（`upload_resident_input` が窓の外で 1 回 upload 済み）で、
    /// 本メソッドは入力の H2D を行わず、出力の D2H 1 回だけを同期点に持つ。
    /// チェーン本体（層ループ・scratch 再利用・失敗トークンの事後再検査・
    /// capture 衝突の待機再試行）はホスト入力版と同一の
    /// `predict_device_chain_once` を共有する（bit 一致を構造で保つ）。
    ///
    /// 追加検査（チェーンを積む前）: 別 store のハンドルは
    /// [`BackendError::InvalidArgument`]、別デバイスは [`BackendError::DeviceMismatch`]、
    /// rank が 2 でない場合は [`BackendError::InvalidArgument`]、第 1 層 weight の行数と
    /// 列数が合わない場合は [`BackendError::ShapeMismatch`]。世代切れ
    /// （CUDA の `invalidate` 後）はバックエンドの [`BackendError::StaleDeviceGeneration`]
    /// をそのまま伝える。Graph capture 経路（`linear_chain_forward_captured`）は
    /// ホスト入力の API のため通らない（常駐入力の capture 対応は #3258 の課題）。
    /// ホスト経路へは落とさず、`Unsupported` はそのまま返す。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade にストア単独の入口はない。`fandhe_ai::compat::Sequential::predict_resident_input` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn predict_device_chain_resident<'t>(
        &self,
        tape: &'t Tape,
        input: &ResidentInput,
        steps: &[ChainStep<'_, 't>],
    ) -> Result<Tensor<f32>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if input.store_id() != self.store_id {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::predict_device_chain_resident: input belongs to a \
                 different DeviceParamStore (store_id mismatch)"
                    .to_string(),
            ));
        }
        if input.device() != self.device {
            return Err(BackendError::DeviceMismatch);
        }
        let deadline = std::time::Instant::now() + PREDICT_CAPTURE_WAIT_TIMEOUT;
        loop {
            match self.predict_device_chain_once(tape, ChainInput::Resident(input.buffer()), steps)
            {
                Err(BackendError::DeviceContextCaptureInProgress { ordinal }) => {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
                    }
                    tape.ops().wait_device_capture_idle(remaining)?;
                }
                other => return other,
            }
        }
    }

    /// 入力 `x` を **1 回だけ** デバイスへ upload し、常駐入力ハンドルとして返す
    /// （イシュー #3250 P2。計測窓の外で呼ぶ想定）。ハンドルは `self`（store）と
    /// `tape` のデバイスに束縛され、別 store・別デバイスでの利用は型付きエラーになる。
    /// 非 contiguous の `x` は upload の契約どおり実体化される。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::upload_resident` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn upload_resident_input(
        &self,
        tape: &Tape,
        x: &Tensor<f32>,
    ) -> Result<ResidentInput, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::upload_resident_input: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;
        let buf = mem.upload(x)?;
        Ok(ResidentInput::new(buf, self.store_id, self.device))
    }

    /// [`Self::predict_device_chain`] の 1 回分（待機・再試行を含まない本体）。
    /// `input` がホスト入力ならここで upload して所有し（第 1 層の発行直後に解放）、
    /// 常駐入力なら借用するだけで upload も解放もしない。
    fn predict_device_chain_once<'t>(
        &self,
        tape: &'t Tape,
        input: ChainInput<'_>,
        steps: &[ChainStep<'_, 't>],
    ) -> Result<Tensor<f32>, BackendError> {
        match self.predict_device_chain_core(tape, input, steps, ChainTail::Logits)? {
            ChainOutcome::Logits(t) => Ok(t),
            ChainOutcome::Loss { .. } => Err(BackendError::InvalidArgument(
                "DeviceParamStore::predict_device_chain: internal tail mismatch".to_string(),
            )),
        }
    }

    /// [`Self::predict_device_chain_once`] の本体。層ループ・scratch 再利用・失敗トークンの事後再検査は
    /// 共有し、末尾だけ [`ChainTail`] で切り替える（`Logits` は従来と bit 同一）。
    fn predict_device_chain_core<'t>(
        &self,
        tape: &'t Tape,
        input: ChainInput<'_>,
        steps: &[ChainStep<'_, 't>],
        tail: ChainTail<'_>,
    ) -> Result<ChainOutcome, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;

        for (weight, bias, _act) in steps {
            if weight.tape_id != tape.id {
                return Err(BackendError::TapeMismatch);
            }
            if let Some(b) = bias
                && b.tape_id != tape.id
            {
                return Err(BackendError::TapeMismatch);
            }
        }

        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::predict_device_chain: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;

        // 全層の weight／bias ビューと活性化を先に解決する（既存の
        // per-layer 検査〈`checked_resident_buffer`・bias shape〉を
        // capture 経路〈下記〉と共有するため。エラーの型は従来と同じ）。
        let mut resolved = Vec::with_capacity(steps.len());
        for (weight, bias, act) in steps {
            let w_buf = self.checked_resident_buffer(weight.store_id, weight.slot)?;
            let b_buf = match bias {
                Some(b) => Some(self.checked_resident_buffer(b.store_id, b.slot)?),
                None => None,
            };
            if let (Some(b), Some(n)) = (&b_buf, w_buf.shape().get(1))
                && b.shape() != [*n]
            {
                return Err(BackendError::ShapeMismatch(
                    fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                        lhs: b.shape().to_vec(),
                        rhs: vec![*n],
                    },
                ));
            }
            resolved.push((w_buf, b_buf, *act));
        }

        // イシュー #2115: バックエンドが推論チェーンの一括再生機構（CUDA
        // Graph capture。opt-in・既定 OFF）を提供する場合はここで層ループ
        // ごと置き換える。`Ok(None)` は「不適用」で既存経路（下記）へ
        // 進む（`Unsupported` ではない。tape 経路への全体フォールバックと
        // 区別する契約は `BackendOps::linear_chain_forward_captured` doc）。
        // 同期点は機構側が入力 1・出力 1 を守る（決定 3）。`Err` は実際の
        // driver 失敗のみで、そのまま伝播する。
        // 常駐入力はホスト入力の API（capture 内で upload する）を通らない（#3250）。
        if matches!(tail, ChainTail::Logits)
            && let ChainInput::Host(host) = &input
            && let Some(result) = tape.ops().linear_chain_forward_captured(host, &resolved)?
        {
            if self.failure_token.is_set() {
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(BackendError::StorePoisoned);
            }
            return Ok(ChainOutcome::Logits(result));
        }

        // 常駐入力の形状検査（#3250）: rank 2、かつ列数が第 1 層 weight の行数と一致。
        if let ChainInput::Resident(buf) = &input {
            if buf.shape().len() != 2 {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::predict_device_chain_resident: input must be rank 2, \
                     got shape {:?}",
                    buf.shape()
                )));
            }
            if let Some((w, _, _)) = resolved.first()
                && w.shape().first() != buf.shape().get(1)
            {
                return Err(BackendError::ShapeMismatch(
                    fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                        lhs: buf.shape().to_vec(),
                        rhs: w.shape().to_vec(),
                    },
                ));
            }
        }

        // 決定 3（設計文書）: 入力側の同期点は upload 1 回のみ
        // （`upload_into` は使わない。Metal の `upload_into` は
        // synchronize を挟むため「チェーン全体で同期 1 回」の契約に
        // 反する）。常駐入力は upload 済みなので 0 回。
        let (mut input_buf, borrowed_input, batch_rows) = match input {
            ChainInput::Host(host) => (
                Some(mem.upload(host)?),
                None,
                host.shape().first().copied().unwrap_or(0),
            ),
            ChainInput::Resident(buf) => {
                (None, Some(buf), buf.shape().first().copied().unwrap_or(0))
            }
        };

        // イシュー #3205: 層ごとの出力バッファの再利用。`try_lock` が取れない（他スレッドが
        // チェーン実行中）場合は待たずに従来の確保経路を使う。
        // イシュー #4377: `Loss` 末尾（fit の検証専用の内部入口）だけは、Sigmoid・Tanh・Gelu の層を学習チェーンと
        // 同じ「`Linear(None)` → 活性化部品」の 2 段に分ける（`linear_forward_device*` は None／Relu 以外を
        // `Unsupported` にするため）。公開の `predict_device_chain*`（`Logits` 末尾）は従来どおり `act` をそのまま
        // 渡し、この拡張を受けない。前活性値と中間出力は encode 済みの GPU 作業が触れるため、最終の download と
        // 失敗トークンの再検査が終わるまでローカルで保持し（学習チェーンの `scratch.hold` と同じ考え方）、
        // scratch 再利用・消費済み出力の早期解放は使わない。
        let split_hook_acts = matches!(tail, ChainTail::Loss { .. })
            && resolved.iter().any(|(_, _, a)| is_split_activation(*a));
        let use_scratch =
            !split_hook_acts && !self.chain_scratch_unsupported.load(Ordering::Relaxed);
        let mut held_pre: Vec<DeviceBuffer<f32>> = Vec::new();
        let mut scratch_guard = if use_scratch {
            self.chain_scratch.try_lock().ok()
        } else {
            None
        };
        let key = (
            batch_rows,
            resolved
                .iter()
                .map(|(w, _, _)| w.shape().get(1).copied().unwrap_or(0))
                .collect::<Vec<_>>(),
        );
        let mut reusable = scratch_guard
            .as_mut()
            .and_then(|g| g.take())
            .filter(|sc| sc.key == key && sc.bufs.len() == resolved.len())
            .map(|sc| sc.bufs.into_iter())
            .unwrap_or_default();
        let mut outs: Vec<DeviceBuffer<f32>> = Vec::with_capacity(resolved.len());

        for (w_buf, b_buf, act) in resolved {
            // 決定 7（設計文書）: `Unsupported` はここで即座に伝播し、
            // 呼び出し元（`Sequential::predict_resident`）が全体
            // フォールバックする。本メソッドは `self` の可変状態を
            // 書き換えないため、途中終了しても部分結果が漏れることは
            // ない。
            let src = match outs.last() {
                Some(o) => o,
                None => chain_input_ref(borrowed_input, &input_buf)?,
            };
            if split_hook_acts && is_split_activation(act) {
                let pre = tape.ops().linear_forward_device_tracked(
                    src,
                    w_buf,
                    b_buf,
                    Activation::None,
                    &self.failure_token,
                )?;
                held_pre.push(pre);
                let pre_buf = held_pre.last().ok_or_else(|| {
                    BackendError::InvalidArgument(
                        "DeviceParamStore::eval_device_chain: pre-activation buffer is missing \
                         (internal error)"
                            .to_string(),
                    )
                })?;
                let pre_view = DeviceBufferView::new(pre_buf, 0, pre_buf.shape())?;
                let out = tape.ops().activation_forward_device_tracked(
                    act,
                    pre_view,
                    &self.failure_token,
                )?;
                outs.push(out);
                input_buf = None;
                continue;
            }
            let mut produced = None;
            // 空出力（m == 0 または n == 0）は into 経路に入れず従来の確保経路へ回す。
            // バックエンドの `Unsupported` と区別し、`chain_scratch_unsupported` を
            // ラッチしない（空層 1 つで以後の非空呼び出しの再利用が無効化されるのを防ぐ）。
            let next_reusable = reusable.next();
            if let Some(mut out) =
                next_reusable.filter(|o| o.shape().iter().product::<usize>() != 0)
            {
                match tape.ops().linear_forward_device_into_tracked(
                    src,
                    w_buf,
                    b_buf,
                    act,
                    &mut out,
                    &self.failure_token,
                ) {
                    Ok(()) => produced = Some(out),
                    Err(BackendError::Unsupported(_)) => {
                        // この層（バックエンド）は確保経路を使う。以後は保持もしない。
                        self.chain_scratch_unsupported
                            .store(true, Ordering::Relaxed);
                    }
                    // 世代切れ（`invalidate()` 後の古いバッファ等）は破棄して確保し直す。
                    // `a`／`w` 側が期限切れなら、確保経路が同じエラーを返す。
                    Err(BackendError::StaleDeviceGeneration { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            let mut out = match produced {
                Some(out) => out,
                None => tape.ops().linear_forward_device_tracked(
                    src,
                    w_buf,
                    b_buf,
                    act,
                    &self.failure_token,
                )?,
            };
            // 再利用能力の事前判定（Codex 指摘）: 初回は再利用バッファが無く `_into` を呼ばないため、
            // 非対応バックエンド（CPU・Metal）を検出できず全層の出力を蓄積してしまう。
            // 未確認の間だけ、確保済みの出力へ `_into` を 1 回試して能力を確定する
            // （同じ結果の上書き。以後は `chain_scratch_probed` で省略）。
            if scratch_guard.is_some()
                && !self.chain_scratch_unsupported.load(Ordering::Relaxed)
                && !self.chain_scratch_probed.load(Ordering::Relaxed)
                && out.shape().iter().product::<usize>() != 0
            {
                match tape.ops().linear_forward_device_into_tracked(
                    src,
                    w_buf,
                    b_buf,
                    act,
                    &mut out,
                    &self.failure_token,
                ) {
                    Ok(()) => self.chain_scratch_probed.store(true, Ordering::Relaxed),
                    Err(BackendError::Unsupported(_)) => {
                        self.chain_scratch_unsupported
                            .store(true, Ordering::Relaxed);
                    }
                    Err(BackendError::StaleDeviceGeneration { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            outs.push(out);
            // 再利用しない経路（`Unsupported` 確定後・scratch ロック取得失敗時）では従来どおり
            // 消費済みの中間出力を次層の発行後に解放し、ピークメモリを層数比例にしない。
            if !split_hook_acts
                && (scratch_guard.is_none()
                    || self.chain_scratch_unsupported.load(Ordering::Relaxed))
            {
                while outs.len() > 1 {
                    outs.remove(0);
                }
            }
            // 本番どおり第 1 層の発行直後に入力バッファを解放する。
            input_buf = None;
        }
        // 層が 0 件なら入力そのものを download する（従来どおり）。
        let current = match outs.last() {
            Some(o) => o,
            None => chain_input_ref(borrowed_input, &input_buf)?,
        };

        // 決定 3: 最終出力側の同期点は download 1 回のみ。`Loss` 末尾は損失スカラーを
        // デバイス上で求め、loss（と必要なら logits）を 1 回の `download_many` で取り出す。
        let result = match tail {
            ChainTail::Logits => ChainOutcome::Logits(mem.download(current)?),
            ChainTail::Loss {
                y,
                kind,
                want_classes,
                want_logits,
            } => {
                let ops = tape.ops();
                let loss_buf = match kind {
                    train_chain::ChainLoss::Mse => ops.mse_loss_device_tracked(
                        current,
                        y,
                        fandhe_ai_tensor_core::MseReduction::Mean,
                        &self.failure_token,
                    )?,
                    train_chain::ChainLoss::CrossEntropy => {
                        ops.cross_entropy_loss_device_tracked(current, y, &self.failure_token)?
                    }
                };
                // 予測クラスはデバイス上の行 argmax（タイは最初の添字・NaN は無視。`BackendOps::argmax` と
                // 同じ契約）で求め、`[m]` だけを loss と同じ `download_many`（待ち 1）で読む。
                let classes_buf = if want_classes {
                    Some(ops.argmax_rows_device_tracked(current, &self.failure_token)?)
                } else {
                    None
                };
                // バッファの組合せごとに固定長配列を渡す（検証バッチごとのホスト側ヒープ確保を増やさない。
                // 読み戻しは従来どおり `download_many` 1 回）。
                let mut downloaded = match (classes_buf.as_ref(), want_logits) {
                    (None, false) => mem.download_many(&[&loss_buf])?,
                    (Some(cb), false) => mem.download_many(&[&loss_buf, cb])?,
                    (None, true) => mem.download_many(&[&loss_buf, current])?,
                    (Some(cb), true) => mem.download_many(&[&loss_buf, cb, current])?,
                }
                .into_iter();
                // 取得個数・形状の検査（決定記録 §12。`run_evaluate_with_metrics` と同じスカラー shape `[]`、
                // クラスは `[m]`）。不一致の読み戻しは先頭要素だけ見て通さず型付きエラーにする。
                let want_len = 1 + usize::from(want_classes) + usize::from(want_logits);
                if downloaded.len() != want_len {
                    return Err(BackendError::InvalidArgument(format!(
                        "DeviceParamStore::eval_device_chain: download_many returned {} tensors \
                         (expected {want_len})",
                        downloaded.len()
                    )));
                }
                let loss_host = downloaded.next().map(|t| t.contiguous());
                if let Some(t) = loss_host.as_ref()
                    && !t.shape().is_empty()
                {
                    return Err(BackendError::InvalidArgument(format!(
                        "DeviceParamStore::eval_device_chain: loss shape must be [] (got {:?})",
                        t.shape()
                    )));
                }
                let loss = loss_host
                    .as_ref()
                    .and_then(|t| t.as_slice())
                    .and_then(|v| v.first())
                    .copied()
                    .ok_or_else(|| {
                        BackendError::InvalidArgument(
                            "DeviceParamStore::eval_device_chain: loss buffer is empty".to_string(),
                        )
                    })?;
                let classes = match want_classes.then(|| downloaded.next()).flatten() {
                    Some(t) => {
                        let m = current.shape().first().copied().unwrap_or(0);
                        if t.shape() != [m] {
                            return Err(BackendError::InvalidArgument(format!(
                                "DeviceParamStore::eval_device_chain: class shape must be [{m}] \
                                 (got {:?})",
                                t.shape()
                            )));
                        }
                        Some(classes_from_f32_indices(&t)?)
                    }
                    None => None,
                };
                let logits = if want_logits { downloaded.next() } else { None };
                ChainOutcome::Loss {
                    loss,
                    classes,
                    logits,
                }
            }
        };

        // poison 契約（doc 参照）: download 自体は Ok を返したが、その
        // 間に他スレッドがバッチエラーを検出し failure_token を set
        // した可能性がある事後再検査。
        if self.failure_token.is_set() {
            self.poisoned.store(true, Ordering::SeqCst);
            return Err(BackendError::StorePoisoned);
        }

        drop(held_pre);
        // 成功時のみ層出力を再利用スロットへ戻す（`Unsupported` を返すバックエンドでは保持しない）。
        if !split_hook_acts
            && !outs.is_empty()
            && !self.chain_scratch_unsupported.load(Ordering::Relaxed)
            && let Some(g) = scratch_guard.as_mut()
        {
            **g = Some(ChainScratch { key, bufs: outs });
        }

        Ok(result)
    }

    /// `loss` から逆伝播し、常駐 weight／bias（`Op::ResidentLeaf`・
    /// `Op::LinearResident`）を含むグラフの勾配を計算する（イシュー
    /// #1022）。`self` を `ResidentResolver` として `tape.
    /// backward_with_resident` へ渡す薄いラッパー。
    ///
    /// **素の `tape.backward(loss)` との違い**: `Op::LinearResident` の
    /// VJP は weight のデバイスバッファ範囲を解決する手段
    /// （`ResidentResolver`）を要求するため、素の `backward` は
    /// `AutodiffError::InvalidArgument` で拒否する（`tape::Op::
    /// LinearResident` doc 参照）。`Sequential::forward_resident` で
    /// forward したグラフは必ず本メソッドで backward すること。
    ///
    /// イシュー #3246: 入力が `requires_grad=false`（`Tape::var_no_grad`・
    /// `Var::detach` と、それらだけを祖先に持つ view・elementwise）の
    /// `Op::LinearResident` は d_input の GEMM を実行しない。その入力に対する
    /// `Gradients::get` は従来どおり `Err(GradientTrackingDisabled)`。
    /// `Tape::var` で登録した入力は従来どおり d_input を計算する
    /// （`docs/autodiff-nograd-leaf-dinput-skip-decision.md`）。
    ///
    /// イシュー #1212: 走査開始前に `backward_serial` をインクリメント
    /// する（`GradStaging::filled` の鮮度検査の基準値。`fill_resident_
    /// weight_grad` が今回の走査中に書き込む値と、後続 `step()` が
    /// 期待する値を一致させるため、逆伝播の副作用より前に確定させる）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::backward_device_param_store` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn backward(&self, tape: &Tape, loss: &Var<'_>) -> Result<Gradients, AutodiffError> {
        self.check_not_poisoned().map_err(AutodiffError::Backend)?;
        self.check_device(tape).map_err(AutodiffError::Backend)?;
        self.backward_serial
            .set(self.backward_serial.get().wrapping_add(1));
        tape.backward_with_resident(loss, self)
    }

    /// `pending`（未消費の forward 登録）を副作用なくクリアする冪等
    /// メソッド。呼び出し元が forward の結果を使わずに中断する場合
    /// （例: 例外的なバッチスキップ）に呼ぶ。`poisoned` は解除しない
    /// （モジュール冒頭「状態機械」参照）。戻り値はクリア前に `pending`
    /// が存在したか（冪等性の可視化。2 回目以降の呼び出しは `false`）。
    pub fn abandon_pending_forward(&mut self) -> bool {
        self.pending.take().is_some()
    }

    /// `grads`（`tape.backward(...)` の結果）を使って SGD の 1 ステップを
    /// **デバイス上で in-place に**適用する（本イシューの受け入れ条件の
    /// 本体）。
    ///
    /// 処理は「①`TapeId` 一致検査 → ②事前検証（勾配存在・shape）→
    /// ③更新（grad を連結して 1 回 upload → `sgd_step_device_tracked` を
    /// 1 回起動）」の順（設計文書 §3.3a・#1023 で③をパラメータ横断の
    /// 単一カーネル起動へバッチ化）。②で 1 件でも失敗すれば**どの
    /// パラメータも更新せずに** `Err` を返す（fail-closed。
    /// `.claude/rules/security.md` A03）。③の実行時エラー（GPU 起動失敗
    /// 等）は最初のエラーを返しつつ `poisoned` へ遷移する（モジュール
    /// 冒頭「状態機械」参照。連結バッファは単一カーネル起動で更新される
    /// ため「一部だけ更新された」状態は構造的に発生しないが、起動失敗時の
    /// バッファ内容は不定になりうるため隔離する）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &SgdConfig,
    ) -> Result<(), BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        // 復元済みストア（`import_adam_state`）は `u64::MAX` の step_count を持ちうる。更新後の
        // `+= 1` で折り返す前に、書き込み前に型付きエラーで拒否する。
        if self.step_count == u64::MAX {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step: step_count is u64::MAX; the step counter would overflow"
                    .to_string(),
            ));
        }
        // `Sgd::new` を経由しないため（本 `step` は毎呼び出しで `SgdConfig`
        // を直接適用する。モジュール冒頭「簡略化」節）、`Sgd::new` と
        // 同基準の検証（有限値・非負・nesterov 条件）をここで明示的に
        // 通す（Review 指摘: 検証なしに不正な `SgdConfig` がデバイス側
        // パラメータへ in-place 適用されてしまう抜け穴があった）。事前
        // 検証フェーズの一部として、どのパラメータも更新する前に検査する
        // （fail-closed。`.claude/rules/security.md` A03）。
        config
            .validate()
            .map_err(|e| BackendError::InvalidArgument(e.to_string()))?;

        // `pending` はこの事前検証フェーズ全体を通じて `take()` せず参照
        // だけで検査する（Review 指摘: 全事前検証より先に `take()` すると、
        // 勾配欠落・shape 不一致・momentum 構成不一致・`MemoryOps` 未提供・
        // velocity 確保失敗のいずれでもパラメータ未更新のまま pending
        // 登録が失われ、`register_resident_params` からやり直す必要が
        // 生じてしまう）。実際に `take()` するのは②更新フェーズへ入る
        // 直前（＝以降のエラーはどのみち `poisoned` へ遷移し `pending` の
        // 意味を失う地点）のみ。
        let Some(pending) = self.pending.as_ref() else {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step: no pending forward registration (call \
                 register_resident_params first)"
                    .to_string(),
            ));
        };
        if pending.tape_id != tape.id {
            // 呼び出し元の誤り（別 Tape を渡した）であり、ストア自体は
            // 壊れていない。`take()` していないため `pending` は復元不要
            // でそのまま残る。
            return Err(BackendError::TapeMismatch);
        }
        if pending.epoch != tape.epoch() {
            // `register_resident_params` 登録後に `tape.reset()`（#1048）
            // が呼ばれた場合（同一 `TapeId` のまま世代だけ進む）。reset は
            // 演算後に登録された葉（`Op::ResidentLeaf` を含む）を破棄する
            // ため、`pending.node_ids` は現在のノード列に対応しない可能性
            // がある——`tape_id` 一致検査と同じ理由で `take()` せずに
            // 拒否し、`pending` を復元不要のまま残す（呼び出し元は
            // `abandon_pending_forward` で明示的にクリアするか、正しい
            // 世代で再登録し直す）。
            return Err(BackendError::TapeMismatch);
        }

        // 状態種別ガード（イシュー #2175 codex-review 指摘対応）:
        // `step_rmsprop`／`step_adagrad`／`step_lamb` は成功時にそれぞれ
        // `rmsprop_state`／`adagrad_state`／`lamb_state` を確定するが、
        // 本 `step()`（SGD）はそれらの状態を検査せず、同じストアで次に
        // SGD を実行できてしまっていた（`docs/device-resident-update-
        // design.md` §「状態種別ガード」が定める「SGD・Adam 系・
        // RmsProp・Adagrad・LAMB は互いに排他的」契約に違反）。Adam 系の
        // みは既存契約（`sgd_used` doc コメント「Adam 使用後に `step()`
        // を呼ぶこと自体は独立の SGD として動作する」）により意図的に
        // 例外のため、ここでは含めない。RmsProp／Adagrad／LAMB の 3
        // 状態のみを一律拒否し、stale な `state_sum`／`m`／`v` の
        // 取り違えを構造的に防ぐ。
        if self.rmsprop_state.is_some() || self.adagrad_state.is_some() || self.lamb_state.is_some()
        {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step: this store already has RmsProp/Adagrad/LAMB step \
                 history; reconstruct the store to switch optimizers"
                    .to_string(),
            ));
        }

        // ① 事前検証フェーズ: 全パラメータの勾配が揃っているか・shape が
        // 一致するかを、いずれのバッファも更新する前に検査する
        // （fail-closed。`SequentialVars::trainable_grads` と同じ方針）。
        // 検証を通った要素のみを連結先バッファ `flat_grad` へ積む
        // （#1023: どの要素も upload される前に全件検証済みであることは
        // 変わらない。`flat_grad` への追記は upload そのものではない）。
        let vars: Vec<Var<'_>> = pending
            .node_ids
            .iter()
            .map(|&id| Var::from_raw(tape, id))
            .collect();

        // イシュー #1212: 今回の backward で `ResidentResolver::
        // fill_resident_weight_grad` がデバイス常駐のまま直接書き込んだ
        // slot を判定する（鮮度検査＋同一性検査。判定の詳細な根拠は
        // `Self::resident_filled_slots` doc コメントを参照——イシュー
        // #1479 でホスト読み出し公開 API（`resident_grads_to_host`／
        // `param_grads_to_host`）と判定ロジックを共有するヘルパへ抽出
        // した。`grad::vjp` の `Op::LinearResident` 分岐は resident 経由が
        // 成功した weight を `Gradients` の寄与に含めない（`grad.rs` の
        // 同分岐コメント参照）ため、そのような slot に対して
        // `grads.get(var)` を呼ぶと誤って `MissingGradient` になる。
        // ここで先に判定し、resident 経由の slot は後段の host gather を
        // スキップする。
        let resident_filled = self.resident_filled_slots(pending, grads);
        let any_resident = resident_filled.iter().any(|&f| f);

        // `any_resident` のとき `flat_grad` は読まれず、消費するのは後段の
        // `if !any_resident` 分岐だけ。使われない total_numel 分の確保を
        // 避ける（#3194・`docs/perf/cpu-reuse-device-update.md` §7-1）。
        let mut flat_grad: Vec<f32> = if any_resident {
            Vec::new()
        } else {
            Vec::with_capacity(self.total_numel)
        };
        // `any_resident` の場合のみ使用: resident 経由でない slot
        // （bias 等のホスト計算勾配）を `(slot 添字, 勾配)` で保持し、
        // 更新フェーズで `GradStaging` の対応オフセットへ
        // `MemoryOps::upload_into` で個別に書き込む。
        let mut host_grads_for_staging: Vec<(usize, Tensor<f32>)> = Vec::new();
        for (i, var) in vars.iter().enumerate() {
            if resident_filled[i] {
                // shape は `fill_resident_weight_grad` 実行時に
                // `layout[slot].shape` との一致を検証済み（`grad.rs`
                // `Op::LinearResident` 分岐が呼ぶ）。デバイス上に
                // 直接書き込まれているため、ここでは `grads.get()` を
                // 呼ばない。
                continue;
            }
            let grad = grads.get(var).map_err(|_| BackendError::TapeMismatch)?;
            let grad = grad.ok_or_else(|| {
                BackendError::MissingGradient(format!(
                    "DeviceParamStore::step: parameter {i} has no gradient (loss unreachable)"
                ))
            })?;
            if grad.shape() != self.layout[i].shape.as_slice() {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::step: gradient shape {:?} does not match parameter {i} \
                     shape {:?}",
                    grad.shape(),
                    self.layout[i].shape
                )));
            }
            if any_resident {
                host_grads_for_staging.push((i, grad.clone()));
            } else {
                let contiguous = grad.contiguous();
                flat_grad.extend_from_slice(contiguous.as_slice().unwrap_or(&[]));
            }
        }

        let use_momentum = config.momentum != 0.0;

        // momentum 構成の途中変更を拒否する（設計文書 §3.3 事前検証
        // フェーズ「件数・shape・device・momentum 構成」・
        // `BackendError::InvalidArgument` の doc コメント「件数・momentum
        // 構成不一致」）。`step_count > 0` かつ velocity バッファの有無
        // （`momentum_state_exists`）と今回の `use_momentum` が食い違う
        // 場合、`is_first_step` の意味が曖昧になる: momentum を途中から
        // 有効化すると velocity は未確保のままここへ来て遅延確保される
        // が、`is_first_step` は false のため PyTorch の
        // `b ← g`（初回ルール）ではなく `b ← μ・0 + (1-τ)・g` を通って
        // しまい、`dampening != 0` のとき数値が食い違う（ホスト参照実装
        // `Sgd::step` にはこの経路自体が存在しない）。途中で無効化する
        // 場合も既存 velocity を握ったまま無視することになり、後で
        // 再度有効化した際の意味が不定になるため同様に拒否する。
        // Cursor Bugbot 指摘対応（PR #2002 レビュー是正）: この一貫性
        // 検査は「SGD（`step()`）が過去に実際に使われたか」
        // （`self.sgd_used`）を条件とし、`self.step_count` を条件に
        // しない。`step_count` は `step_adam_impl` とも共有
        // インクリメントされるため、Adam のみを使ってきたストアへの
        // 最初の `step()` 呼び出しでは `step_count > 0` でも
        // `velocity` が未確保（`momentum_state_exists == false`）なのが
        // 正常であり、これは「mid-training でのモメンタム構成変更」
        // ではなく「SGD としての正真正銘の初回呼び出し」である
        // （`step_adam_impl` doc コメント「状態種別ガード」節参照）。
        let momentum_state_exists = self.velocity.is_some();
        if self.sgd_used && momentum_state_exists != use_momentum {
            return Err(BackendError::InvalidArgument(format!(
                "DeviceParamStore::step: momentum configuration changed mid-training \
                 (previously {momentum_state_exists}, now {use_momentum}); reconstruct the \
                 store to change momentum settings"
            )));
        }

        // 同上の理由により、モメンタムバッファの初回初期化判定
        // （`b ← g` の PyTorch 初回ルール）も `self.sgd_used` を基準に
        // する（`self.step_count == 0` では Adam 先行使用後の最初の
        // `step()` 呼び出しを誤って「初回ではない」と判定してしまう）。
        let is_first_step = !self.sgd_used;
        let ops = tape.ops();
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::step: backend does not implement MemoryOps".to_string(),
            )
        })?;

        // momentum が有効かつ未確保なら、連結バッファと同形（shape
        // `[total_numel]`）の velocity をここで遅延確保する（PyTorch の
        // 「初回は state 未生成、初回 step でゼロ初期化バッファを生成」
        // タイミングと同じ）。確保自体は「更新フェーズ」より前の準備
        // 段階であり、確保失敗はどのパラメータも更新しないまま `Err` を
        // 返す（fail-closed。poisoned へは遷移しない: 確保失敗は事前検証
        // と同種の「実行前に判明した失敗」であり、デバイス側パラメータは
        // 未変更のまま安全なため）。
        if use_momentum && self.velocity.is_none() {
            self.velocity = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }

        // ここまでの事前検証（勾配存在・shape・momentum 構成・
        // `MemoryOps` 提供・velocity 確保）を全て通過し、以降は実際に
        // デバイス側パラメータを更新するフェーズへ入る。ここで初めて
        // `pending` を消費する（以降のエラーは `poisoned` 遷移で `pending`
        // の意味自体が失われるため、これより手前で `take()` しない）。
        //
        // **一過性の capture 競合からの回復（codex-review P2 指摘対応・
        // PR #1390 是正）**: `take()` の戻り値を `pending_backup` として
        // 保持しておく。以降 `BackendError::DeviceContextCaptureInProgress`
        // （一過性の別スレッド capture 競合。`poisoned` へ遷移させない
        // 各分岐。下記コメント参照）を検出した早期 return では、
        // `self.pending = pending_backup` で登録を復元してから返す。
        // 復元しないと、まだどのデバイスバッファも変更していない段階の
        // 一過性エラーであっても `pending`（forward で登録済みの葉ノード
        // 集合）が失われ、呼び出し元が次回 `step()` を再試行しても
        // `PendingForwardUnconsumed` とは異なる形で登録情報が消えたまま
        // 拒否される（本来「再試行すれば通常は解消する」契約〈上記
        // `graph_capture_available` 分岐コメント参照〉が守られない）。
        // `poisoned` へ遷移する分岐（＝恒久的失敗）では `pending_backup`
        // を復元せず破棄する（`poisoned` 後は `pending` の意味自体が
        // 失われる契約は不変）。
        let pending_backup = self.pending.take();

        // ② 更新フェーズ（#1023・イシュー #1212 で分岐追加）:
        // `any_resident` はバックエンド種別では決まらず、今回の backward で
        // resident への書き込みが 1 件でも成功したかで決まる（CPU・CUDA・
        // Metal の 3 バックエンドとも `gemm_fp32_strict_into` は実装済み。
        // #1555・#1559。設計は `docs/train-step-resident-parts-design.md` §7）。
        // `false` になるのは `Op::LinearResident` を経由しないモデルや、
        // AMP・distributed の合成 `Gradients`（`resident_fingerprint = None`）
        // など resident 経由が一度も成功しない場合で、#1023 以来
        // 無変更の経路（連結済み grad を新規バッファへ **1 回だけ**
        // upload）を実行する。`any_resident == true` は
        // `GradStaging`（`fill_resident_weight_grad` が resident 経路の
        // d_weight を直接書き込み済み）へ、host 計算分（bias 等）だけを
        // `upload_into` で埋めてから `staging.buf` をそのまま SGD
        // カーネルへ渡す（新規 grad バッファの確保・upload を挟まない）。
        // いずれの経路も `sgd_step_device_tracked` は **1 回だけ**
        // 起動する（モジュール冒頭「パラメータ横断の単一連結バッファ
        // 化」参照）。実行時エラーは最初のエラーを返しつつ `poisoned`
        // へ遷移する（モジュール冒頭「状態機械」参照）。
        let step_config = SgdStepConfig {
            lr: config.lr,
            momentum: config.momentum,
            dampening: config.dampening,
            weight_decay: config.weight_decay,
            nesterov: config.nesterov,
            is_first_step,
        };
        // param groups ありのときだけ区間テーブルを作る（イシュー #3837。None は従来経路）。
        let grouped_segments = self.sgd_group_segments(config.lr, config.weight_decay);
        // `sgd_step_device_tracked`（イシュー #1017）: Metal は encode
        // と同一ロック区間で `self.failure_token` をバッチへ登録する
        // ため、`step()` 自身の即時エラーに加え `check_not_poisoned`
        // 経由の遅延検出（モジュール冒頭コメント）でも取りこぼさない。
        // デフォルト実装（CPU／CUDA）は `sgd_step_device` へそのまま
        // 委譲するため、この呼び出し自体の挙動は変わらない。
        if !any_resident {
            // イシュー #1349: update 区間を CUDA Graph で capture・再利用
            // できるかを安価に問い合わせる（`resources` は空スライスで
            // よい——`captured_segment_key` の `Some`/`None` は opt-in
            // フラグ・ストリーム種別のみで決まり、`resources` の中身には
            // 依存しない契約。`docs/backend-cuda-graph-step-capture-
            // design.md` §4.4。opt-in OFF・graph 機構を持たないバックエンド
            // は常に `Ok(None)` を返すため、既定では本 `if` に入らず
            // 直後の `else`〈本イシュー導入前と同じ直接実行〉へ進む）。
            let config_key = fold_sgd_step_config_key(&step_config);
            // `total_numel == 0` は `sgd_step_device` がカーネル起動なしで
            // 早期 return する（`ops.rs::sgd_step_device` の `numel == 0`
            // 分岐）ため、そのまま capture すると 1 個も launch されない
            // 空 graph になり `run_captured_sgd_step_segment` が fail-closed
            // エラーを返してしまう。この場合は capture 対象から常に除外
            // する（design doc §4.5 手順 1）。
            // param groups ありは CUDA Graph capture の対象外（区間テーブルは capture
            // しない。イシュー #3837・設計 §19）。
            let graph_capture_available = self.slot_groups.is_none()
                && self.total_numel > 0
                && match ops.captured_segment_key(&[], config_key) {
                    Ok(maybe_key) => maybe_key.is_some(),
                    // Cursor Bugbot 指摘対応（PR #1390 是正）: `DeviceContextCaptureInProgress`
                    // は同一 ordinal を別スレッドが CUDA Graph capture 中
                    // であることを示す**一過性の競合**（`tensor-core::
                    // device::BackendError::DeviceContextCaptureInProgress`
                    // doc コメント参照。`context_cache::begin_driver_call`
                    // の capture 排他制御が発行する）であり、下記の「呼び
                    // 出し元の設定順序の誤り」（legacy stream 等の恒久的
                    // 設定誤り）とは異なる。この問い合わせ自体はまだ
                    // どのデバイスバッファも変更していない安価な事前確認
                    // （`resources` は空スライス）であるため、恒久的失敗
                    // として `poisoned` へ遷移させず、単に本 step だけ
                    // graph capture を使わない直接実行経路（下記 `else`
                    // 相当）へフォールバックする（呼び出し元が次回 `step()`
                    // で再試行すれば通常は解消する）。
                    Err(BackendError::DeviceContextCaptureInProgress { .. }) => false,
                    Err(e) => {
                        // opt-in ON だが対象デバイスが capture 不可（legacy
                        // stream）等、呼び出し元の設定順序の誤りを示す
                        // fail-closed なエラー（design doc §4.7）。
                        self.poisoned.store(true, Ordering::SeqCst);
                        return Err(e);
                    }
                };

            if graph_capture_available {
                // グラフの再利用は「同じアドレスのバッファへ同じ引数で
                // launch する」ことが前提のため、grad は毎ステップ新規
                // 確保（`mem.upload`）ではなく永続 staging バッファへの
                // `upload_into`（capture 対象区間の外側で行う。§4.5）へ
                // 切り替える。`any_resident == false` になる step
                // （resident 経由が成功しないモデル等。バックエンド種別では
                // 決まらない）はここでしか `grad_staging` を使わないため
                // 新規確保は高々 1 回（2 回目以降は再利用）。
                let mut staging_ref = self.grad_staging.borrow_mut();
                if staging_ref.is_none() {
                    match mem.alloc_zeroed(&[self.total_numel]) {
                        Ok(buf) => {
                            *staging_ref = Some(GradStaging {
                                buf,
                                filled: vec![None; vars.len()],
                                bias_host_routed: vec![None; vars.len()],
                            });
                        }
                        // codex-review P1 指摘対応（PR #1390 是正）:
                        // `DeviceContextCaptureInProgress`（一過性の別
                        // スレッド capture 競合）は恒久的失敗ではない
                        // ため `poisoned` へ遷移させない（`captured_
                        // segment_key` の同型分岐と同じ理由。この確保は
                        // まだどのデバイスバッファも変更していない新規
                        // scratch 確保のため、失敗しても既存の
                        // `self.params`／`self.velocity` は無傷）。
                        // `pending` も復元し、呼び出し元が次回 `step()`
                        // を再試行できるようにする（`pending_backup`
                        // doc コメント参照）。
                        Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                            drop(staging_ref);
                            self.pending = pending_backup;
                            return Err(e);
                        }
                        Err(e) => {
                            self.poisoned.store(true, Ordering::SeqCst);
                            return Err(e);
                        }
                    }
                }
                let staging = match staging_ref.as_mut() {
                    Some(s) => s,
                    None => {
                        return Err(BackendError::InvalidArgument(
                            "DeviceParamStore::step: graph_capture_available == true だが \
                             grad_staging が None だった（契約違反）"
                                .to_string(),
                        ));
                    }
                };

                let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                    .map_err(BackendError::ShapeMismatch)
                {
                    Ok(t) => t,
                    Err(e) => {
                        self.poisoned.store(true, Ordering::SeqCst);
                        return Err(e);
                    }
                };
                if let Err(e) = mem.upload_into(&grad_tensor, &mut staging.buf, 0) {
                    // codex-review P1 指摘対応（PR #1390 是正）: 直前の
                    // `mem.alloc_zeroed` 分岐と同じ理由（`staging.buf`
                    // への upload はまだ `self.params`／`self.velocity` を
                    // 変更しないため、一過性の capture 競合は恒久的失敗
                    // として扱わない）。
                    if matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                        drop(staging_ref);
                        self.pending = pending_backup;
                        return Err(e);
                    }
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }

                // `key` の算出は `&self.params`／`&staging.buf`／
                // （momentum 有効時のみ）`self.velocity.as_ref()`（いずれも
                // 一時的な共有借用。`SegmentKey` はバッファのアドレス・
                // 要素数のみを写し取った所有値のため、借用はこの式の
                // 評価後に終わる）。`velocity` を含めるかどうかは
                // `use_momentum` で判定する——直接実行経路（本関数末尾の
                // `else` 節・`sgd_step_device_tracked` への直接呼び出し）
                // と同じ判定基準に揃えることで、`momentum == 0.0` かつ
                // `self.velocity` が `Some`（momentum を過去に有効化した
                // 名残等）のケースでも、capture が実際にカーネルへ渡す
                // リソース集合と `key.resources` が一致する（不一致は
                // 実害はないが、`run_captured_sgd_step_segment` 側の
                // アドレス再検証を無意味に厳しくするだけの不整合になる
                // ため揃える）。
                let key = {
                    let mut resources: Vec<&DeviceBuffer<f32>> = vec![&self.params, &staging.buf];
                    if use_momentum && let Some(v) = self.velocity.as_ref() {
                        resources.push(v);
                    }
                    match ops.captured_segment_key(&resources, config_key) {
                        Ok(Some(k)) => k,
                        Ok(None) => {
                            // 直前の安価な問い合わせ（空スライス）が
                            // `Some` を返した直後に `None` へ変わるのは、
                            // 別スレッドが opt-in をレース的に OFF へ
                            // 変更した稀な場合のみ（同一プロセス内の
                            // 他スレッドが `facade::set_cuda_graph_step_
                            // enabled` を呼ぶ運用は通常想定しないが、
                            // fail-closed に拒否する）。
                            //
                            // codex-review P2 指摘対応（PR #1390 再々
                            // 修正）: このガード自身の直前のコメント
                            // 「この区間はまだどのデバイスバッファも
                            // 変更していない」は本分岐にも同様に成立する
                            // （`key` 導出前の早期 return）。すぐ下の
                            // `DeviceContextCaptureInProgress` 分岐と同じ
                            // 理由で `pending`（`pending_backup`。関数
                            // 冒頭 `self.pending.take()` 参照）を復元し、
                            // 呼び出し元が次回 `step()` を再試行できる
                            // ようにする（旧稿は復元せず `pending` を
                            // 永久に失っていた）。
                            self.pending = pending_backup;
                            return Err(BackendError::Unsupported(
                                "DeviceParamStore::step: captured_segment_key の判定が \
                                 呼び出し間で Some から None へ変化した（別スレッドによる \
                                 opt-in 変更の競合の可能性）"
                                    .to_string(),
                            ));
                        }
                        // Cursor Bugbot 指摘対応（PR #1390 是正）: 直前の
                        // 安価な問い合わせ（上記）と同じ理由で、
                        // `DeviceContextCaptureInProgress`（一過性の別
                        // スレッド capture 競合）は恒久的失敗ではないため
                        // `poisoned` へ遷移させない。ここまでの区間は
                        // まだどのデバイスバッファも変更していない
                        // （`key` 導出のみ）ため、エラーをそのまま
                        // 呼び出し元へ返して今回の `step()` 呼び出しだけ
                        // 失敗させても、ストア自体は次回 `step()` で
                        // 引き続き使用できる。
                        Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                            // codex-review P2 指摘対応（PR #1390 是正）:
                            // `pending`（forward で登録済みの葉ノード
                            // 集合）も復元し、呼び出し元が次回 `step()`
                            // を再試行できるようにする（`pending_backup`
                            // doc コメント参照）。
                            self.pending = pending_backup;
                            return Err(e);
                        }
                        Err(e) => {
                            self.poisoned.store(true, Ordering::SeqCst);
                            return Err(e);
                        }
                    }
                };

                // `param`／`grad`／`velocity` は `key` を得た直前の
                // `captured_segment_key` 呼び出し（`&self.params`／
                // `&staging.buf`／（`use_momentum` 時のみ）
                // `self.velocity.as_ref()`）と**同一の対象・同一の
                // velocity 有無判定**で渡す（`BackendOps::
                // run_captured_sgd_step_segment` トレイト doc コメント・
                // codex-review P0 指摘対応）。旧稿はここで `resources` +
                // 任意クロージャ `body` を組み立てていたが、`body` が
                // `resources` に含まれない外部バッファへ触れる抜け道
                // （トレイト doc コメント参照）と、`split_first_mut` の
                // `.expect()` 2 箇所（本番経路 panic。codex-review P1
                // 指摘）を持っていた。本トレイトメソッドは `param`／
                // `grad`／`velocity` を直接引数として受け取り、クロージャ
                // を要求しないため、いずれの問題も型ごと解消される。
                let velocity_ref = if use_momentum {
                    self.velocity.as_mut()
                } else {
                    None
                };
                if let Err(e) = ops.run_captured_sgd_step_segment(
                    key,
                    &mut self.params,
                    &staging.buf,
                    velocity_ref,
                    &step_config,
                    &self.failure_token,
                ) {
                    // codex-review P1 指摘対応（PR #1390 是正）:
                    // `ops.rs::CudaBackendOps::run_captured_sgd_step_segment`
                    // は世代収集（host-only）→ `begin_driver_call`（poison／
                    // 世代検査）→ アドレス再検証、の順に固定されており
                    // （同メソッド doc コメント「driver 呼び出し境界」
                    // 節）、`DeviceContextCaptureInProgress` はこの
                    // `begin_driver_call` が driver に一切触れる前に
                    // 早期拒否した場合にのみ発生しうる（同関数 doc
                    // コメント「早期拒否」節）。つまりこのエラーが出た
                    // 時点で `self.params`／`self.velocity` はまだ変更
                    // されていないため、他の分岐と同じ理由で `poisoned`
                    // へ遷移させない。
                    if matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                        self.pending = pending_backup;
                        return Err(e);
                    }
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            } else {
                let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                    .map_err(BackendError::ShapeMismatch)
                {
                    Ok(t) => t,
                    Err(e) => {
                        self.poisoned.store(true, Ordering::SeqCst);
                        return Err(e);
                    }
                };
                let grad_buf = match mem.upload(&grad_tensor) {
                    Ok(buf) => buf,
                    // codex-review P1 指摘対応（PR #1390 是正）: `mem.upload`
                    // はまだ `self.params`／`self.velocity` を変更しない
                    // 新規バッファ確保・転送のため、graph capture 経路の
                    // 同型分岐と同じ理由で一過性の capture 競合を
                    // 恒久的失敗として扱わない。
                    Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                        self.pending = pending_backup;
                        return Err(e);
                    }
                    Err(e) => {
                        self.poisoned.store(true, Ordering::SeqCst);
                        return Err(e);
                    }
                };
                let velocity_ref = if use_momentum {
                    self.velocity.as_mut()
                } else {
                    None
                };
                let step_result = match grouped_segments.as_deref() {
                    None => ops.sgd_step_device_tracked(
                        &mut self.params,
                        &grad_buf,
                        velocity_ref,
                        &step_config,
                        &self.failure_token,
                    ),
                    Some(segs) => ops.sgd_step_device_grouped_tracked(
                        &mut self.params,
                        &grad_buf,
                        velocity_ref,
                        &step_config,
                        segs,
                        &self.failure_token,
                    ),
                };
                if let Err(e) = step_result {
                    // codex-review P1 指摘対応（PR #1390 是正）: デフォルト
                    // 実装（CPU／CUDA）は `sgd_step_device` へそのまま
                    // 委譲する（本関数コメント「デフォルト実装」参照）が、
                    // CUDA 実装は `run_captured_sgd_step_segment` と同じ
                    // `begin_driver_call` 早期拒否契約に従うため、
                    // `DeviceContextCaptureInProgress` はこの時点で
                    // `self.params`／`self.velocity` が未変更であることを
                    // 意味する。同じ理由で `poisoned` へ遷移させない。
                    if matches!(e, BackendError::DeviceContextCaptureInProgress { .. }) {
                        self.pending = pending_backup;
                        return Err(e);
                    }
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
        } else {
            // `RefCell::borrow_mut` は `&self.grad_staging`（field 単位の
            // 共有借用）のみを要求するため、同時に `self.layout`（別
            // field）を読む・後段で `&mut self.params`（別 field）を
            // 取ることと衝突しない（disjoint field borrow）。
            let mut staging_ref = self.grad_staging.borrow_mut();
            // `.expect()`（本番経路 panic）は `.claude/rules/coding-rust.md`
            // 「本番経路で `unwrap()`/`expect()` を使わない」に反するため、
            // 型付きエラーへ変換する（codex-review 指摘 P1・#1212）。
            // `any_resident == true` は `fill_resident_weight_grad` が
            // 少なくとも 1 回 `staging_ref` を `Some` へ初期化したことを
            // 含意する理論上の不変条件だが、`RefCell` の外側から見て
            // 破れていた場合は復旧不能な内部矛盾のため
            // `InvalidArgument` で fail-closed に拒否する（この時点では
            // まだどのデバイスバッファも変更していないため `poisoned`
            // へは遷移しない。他の事前検証フェーズのエラーと同じ扱い）。
            let staging = staging_ref.as_mut().ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::step: any_resident == true だが grad_staging が \
                     None だった（fill_resident_weight_grad が確保したはずの状態が \
                     失われている。契約違反）"
                        .to_string(),
                )
            })?;
            for (i, grad) in &host_grads_for_staging {
                let offset = self.layout[*i].offset;
                if let Err(e) = mem.upload_into(grad, &mut staging.buf, offset) {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
            let velocity_ref = if use_momentum {
                self.velocity.as_mut()
            } else {
                None
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.sgd_step_device_tracked(
                    &mut self.params,
                    &staging.buf,
                    velocity_ref,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.sgd_step_device_grouped_tracked(
                    &mut self.params,
                    &staging.buf,
                    velocity_ref,
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }

        self.step_count += 1;
        self.sgd_used = true;
        Ok(())
    }

    /// [`AdamConfig`]（coupled L2 weight decay。`crate::nn::optim::
    /// adam::Adam` と同一の演算列）を使い、デバイス常駐パラメータへ
    /// 1 step を適用する（イシュー #1959・`docs/device-resident-update-
    /// design.md`）。
    ///
    /// `step()`（SGD）とは独立の状態（`adam_m`／`adam_v`／
    /// `adam_state`）を使うため、同一ストア上で SGD と Adam 系を混在
    /// させることはできない（内部実装 `step_adam_impl` の「状態種別
    /// ガード」参照）。CUDA Graph capture の対象外
    /// （[`BackendOps::captured_segment_key`] を一切呼ばない。常に
    /// [`BackendOps::adam_step_device_tracked`] の直接実行。スコープ外
    /// として実装計画で明記済み）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store_adam` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step_adam(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &AdamConfig,
    ) -> Result<(), BackendError> {
        self.step_adam_impl(
            tape,
            grads,
            AdamHyperparams {
                kind: AdamStepKind::Coupled,
                lr: config.lr,
                beta1: config.beta1,
                beta2: config.beta2,
                eps: config.eps,
                weight_decay: config.weight_decay,
            },
        )
    }

    /// [`AdamWConfig`]（decoupled weight decay。`crate::nn::optim::
    /// adamw::AdamW` と同一の演算列）版の [`Self::step_adam`]。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store_adamw` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step_adamw(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &AdamWConfig,
    ) -> Result<(), BackendError> {
        self.step_adam_impl(
            tape,
            grads,
            AdamHyperparams {
                kind: AdamStepKind::Decoupled,
                lr: config.lr,
                beta1: config.beta1,
                beta2: config.beta2,
                eps: config.eps,
                weight_decay: config.weight_decay,
            },
        )
    }

    /// Adam／AdamW のハイパーパラメータ検証（`Adam::new`／`AdamW::new` と同一基準）。
    /// [`Self::step_adam_impl`] と常駐チェーン（`train_chain_optim`。イシュー #4368）が
    /// 共有する（検査式・順序を二重に書かない）。`who` はエラー文言の入口名。
    fn validate_adam_hyperparams(who: &str, hp: &AdamHyperparams) -> Result<(), BackendError> {
        let AdamHyperparams {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            ..
        } = *hp;
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: lr must be finite and >= 0.0, got {lr}"
            )));
        }
        if !(beta1.is_finite() && (0.0..1.0).contains(&beta1)) {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: beta1 must be in [0.0, 1.0), got {beta1}"
            )));
        }
        if !(beta2.is_finite() && (0.0..1.0).contains(&beta2)) {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: beta2 must be in [0.0, 1.0), got {beta2}"
            )));
        }
        if !(eps.is_finite() && eps > 0.0) {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: eps must be finite and > 0.0, got {eps}"
            )));
        }
        if !(weight_decay.is_finite() && weight_decay >= 0.0) {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: weight_decay must be finite and >= 0.0, got {weight_decay}"
            )));
        }
        Ok(())
    }

    /// Adam／AdamW の状態種別ガード（[`Self::step_adam_impl`]「状態種別ガード」節。
    /// 常駐チェーンと共有する。イシュー #4368）。一度でも `step()`（SGD）が成功した store
    /// （`sgd_used`）は `adam_state` の有無に関わらず拒否し、stale な `m`／`v`／`beta_pow_t` の
    /// 再適用を防ぐ（PR #2002 レビュー是正）。RmsProp／Adagrad／LAMB 履歴も同じ理由で拒否し、
    /// `kind`／beta／eps／weight_decay の途中変更も拒否する（`lr` のみ可変）。
    fn check_adam_state_guard(&self, who: &str, hp: &AdamHyperparams) -> Result<(), BackendError> {
        if self.sgd_used {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: this store already has SGD step() history; reconstruct the store to \
                 switch to Adam/AdamW"
            )));
        }
        if self.rmsprop_state.is_some() || self.adagrad_state.is_some() || self.lamb_state.is_some()
        {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: this store already has RmsProp/Adagrad/LAMB step history; reconstruct \
                 the store to switch optimizers"
            )));
        }
        if let Some(state) = self.adam_state
            && (state.kind != hp.kind
                || state.beta1 != hp.beta1
                || state.beta2 != hp.beta2
                || state.eps != hp.eps
                || state.weight_decay != hp.weight_decay)
        {
            return Err(BackendError::InvalidArgument(format!(
                "{who}: kind/beta1/beta2/eps/weight_decay changed mid-training; reconstruct the \
                 store to change these settings (lr may still be changed freely)"
            )));
        }
        Ok(())
    }

    /// 次の Adam／AdamW step の状態と `AdamStepConfig` を導出する（`self` は変更しない。
    /// [`Self::step_adam_impl`] と常駐チェーンが共有。ホスト `Adam`／`AdamW` と同じ丸め手順）。
    /// `beta^t` は `f64` 逐次積で更新してから `f32` スカラーへ導出する。戻り値の
    /// `AdamStoreState` は更新フェーズの成功が確定した後にだけ `adam_state` へ反映する。
    /// 3 つ目は `bias_correction1`（param groups の区間テーブル導出用）。
    fn next_adam_state(&self, hp: &AdamHyperparams) -> (AdamStoreState, AdamStepConfig, f64) {
        let mut state = self.adam_state.unwrap_or(AdamStoreState {
            kind: hp.kind,
            beta1: hp.beta1,
            beta2: hp.beta2,
            eps: hp.eps,
            weight_decay: hp.weight_decay,
            beta1_pow_t: 1.0,
            beta2_pow_t: 1.0,
        });
        state.beta1_pow_t *= hp.beta1 as f64;
        state.beta2_pow_t *= hp.beta2 as f64;
        let bias_correction1 = 1.0 - state.beta1_pow_t;
        let bias_correction2 = 1.0 - state.beta2_pow_t;
        let step_config = AdamStepConfig {
            beta1: hp.beta1,
            beta2: hp.beta2,
            eps: hp.eps,
            weight_decay: hp.weight_decay,
            decay_factor: 1.0 - hp.lr * hp.weight_decay,
            step_size: (hp.lr as f64 / bias_correction1) as f32,
            bias_correction2_sqrt: bias_correction2.sqrt() as f32,
            kind: hp.kind,
        };
        (state, step_config, bias_correction1)
    }

    /// [`Self::step_adam`]／[`Self::step_adamw`] の共有実装。構造は
    /// `step()`（SGD）の「①事前検証フェーズ→②更新フェーズ」を踏襲する
    /// が、CUDA Graph capture（`captured_segment_key`／
    /// `run_captured_sgd_step_segment` 相当）は持たない（本イシューの
    /// スコープ外。実装計画 §8）。
    ///
    /// # 状態種別ガード
    /// 初回呼び出しで `kind`／`beta1`／`beta2`／`eps`／`weight_decay`・
    /// `AdamStoreState` を確定し、以後の呼び出しでの変更を拒否する
    /// （`lr` のみ可変。`AdamW::set_lr` と同じ意味論）。また、このストア
    /// が一度でも `step()`（SGD。`self.sgd_used == true`）で使われた
    /// ことがある場合は、以後の Adam 系呼び出しを `self.adam_state` の
    /// 有無・内容に関わらず常に拒否する（codex-review・Cursor Bugbot
    /// 指摘対応〈PR #2002 レビュー是正〉。Adam→SGD→Adam の順で呼び出す
    /// と `adam_state` が既に確定済みのため素通りし、`step()` による
    /// 更新後のパラメータへ SGD 実行前の古い `m`／`v`／`beta_pow_t` を
    /// 再適用してしまう不整合を防ぐ）。逆方向——Adam 使用後に `step()`
    /// を呼ぶこと自体は `step()` 側を変更しない方針〈実装計画 §2.3〉の
    /// ため、本メソッド側では検査しない。`step()` は
    /// `self.velocity`／`self.sgd_used` のみを見て動作し、`adam_m`／
    /// `adam_v`／`adam_state` の存在を検査しないため、呼び出し自体は
    /// 成功するが `m`／`v` は更新されない（SGD として独立に動作する）。
    /// ただしこの `step()` 呼び出しにより `self.sgd_used` が `true` へ
    /// 遷移するため、それ以降の Adam 系呼び出しは上記ガードにより
    /// 一律で拒否される。
    fn step_adam_impl(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        hyperparams: AdamHyperparams,
    ) -> Result<(), BackendError> {
        let AdamHyperparams {
            kind,
            lr,
            weight_decay,
            ..
        } = hyperparams;
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        // 更新後の `step_count += 1` が折り返す（`import_adam_state` は `u64::MAX` まで復元しうる）
        // 前に、パラメータ・モーメントを触る前に拒否する。
        if self.step_count == u64::MAX {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adam_impl: step_count is u64::MAX; the step counter \
                 would overflow"
                    .to_string(),
            ));
        }

        // `Adam::new`／`AdamW::new` と同一基準の検証（`step()` が
        // `SgdConfig::validate()` を呼ぶのと同じ理由。常駐チェーンと共有する）。
        Self::validate_adam_hyperparams("DeviceParamStore::step_adam_impl", &hyperparams)?;

        // `pending` は `step()` と同じく、事前検証フェーズ全体を通じて
        // `take()` せず参照だけで検査する。
        let Some(pending) = self.pending.as_ref() else {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adam_impl: no pending forward registration (call \
                 register_resident_params first)"
                    .to_string(),
            ));
        };
        if pending.tape_id != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if pending.epoch != tape.epoch() {
            return Err(BackendError::TapeMismatch);
        }

        // 状態種別ガード（SGD 履歴・RmsProp／Adagrad／LAMB 履歴・`kind`／beta／eps／
        // weight_decay の途中変更の拒否。`lr` のみ可変）。常駐チェーンと共有する。
        self.check_adam_state_guard("DeviceParamStore::step_adam_impl", &hyperparams)?;

        // ①事前検証フェーズ（`step()` と同型）: 勾配の存在・shape を
        // 検証する。resident 経由で直接充填済みの slot（現時点では CPU
        // backend の weight のみ）は `grads.get()` を呼ばない。
        let vars: Vec<Var<'_>> = pending
            .node_ids
            .iter()
            .map(|&id| Var::from_raw(tape, id))
            .collect();
        let resident_filled = self.resident_filled_slots(pending, grads);
        let any_resident = resident_filled.iter().any(|&f| f);

        // `any_resident` のとき `flat_grad` は読まれず、消費するのは後段の
        // `if !any_resident` 分岐だけ。使われない total_numel 分の確保を
        // 避ける（#3194・`docs/perf/cpu-reuse-device-update.md` §7-1）。
        let mut flat_grad: Vec<f32> = if any_resident {
            Vec::new()
        } else {
            Vec::with_capacity(self.total_numel)
        };
        let mut host_grads_for_staging: Vec<(usize, Tensor<f32>)> = Vec::new();
        for (i, var) in vars.iter().enumerate() {
            if resident_filled[i] {
                continue;
            }
            let grad = grads.get(var).map_err(|_| BackendError::TapeMismatch)?;
            let grad = grad.ok_or_else(|| {
                BackendError::MissingGradient(format!(
                    "DeviceParamStore::step_adam_impl: parameter {i} has no gradient (loss \
                     unreachable)"
                ))
            })?;
            if grad.shape() != self.layout[i].shape.as_slice() {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::step_adam_impl: gradient shape {:?} does not match \
                     parameter {i} shape {:?}",
                    grad.shape(),
                    self.layout[i].shape
                )));
            }
            if any_resident {
                host_grads_for_staging.push((i, grad.clone()));
            } else {
                let contiguous = grad.contiguous();
                flat_grad.extend_from_slice(contiguous.as_slice().unwrap_or(&[]));
            }
        }

        let ops = tape.ops();
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::step_adam_impl: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;

        // `m`／`v` は momentum の velocity と同じタイミング（初回
        // step で遅延確保。ホスト `Adam`／`AdamW` の
        // `vec![0.0f32; numel]` 初期化と同じ意味論）で確保する。
        if self.adam_m.is_none() {
            self.adam_m = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        if self.adam_v.is_none() {
            self.adam_v = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }

        // `beta^t` の逐次積・導出スカラーはチェーン入口と共有する（`next_adam_state`。
        // bit 一致のため式を二重に書かない）。この時点ではまだどのデバイスバッファも
        // 変更していないため、以降のエラーで `poisoned` へ遷移しても状態の整合性は
        // 保たれる（`beta_pow_t` の更新は成功確定後。下記「状態確定」参照）。
        let (state, step_config, bias_correction1) = self.next_adam_state(&hyperparams);

        // param groups あり: 区間テーブル（導出値が非有限ならカーネル起動前に拒否。
        // poison せず pending も消費しない。イシュー #3837）。
        let grouped_segments =
            self.adam_group_segments(kind, lr, weight_decay, bias_correction1)?;

        // `pending` を消費するのはここから（以降のエラーは `poisoned`
        // 遷移で `pending` の意味自体が失われるため、これより手前で
        // `take()` しない。`step()` と同じ理由）。
        let pending_backup = self.pending.take();

        // ②更新フェーズ（`step()` の `any_resident` 分岐と同型。CUDA
        // Graph capture は持たないため常に直接実行）。
        if !any_resident {
            let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                .map_err(BackendError::ShapeMismatch)
            {
                Ok(t) => t,
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let grad_buf = match mem.upload(&grad_tensor) {
                Ok(buf) => buf,
                Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                    self.pending = pending_backup;
                    return Err(e);
                }
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            // `adam_m`／`adam_v` は本関数冒頭で無条件に遅延確保済み
            // （`.claude/rules/coding-rust.md` の「本番経路で `unwrap()`／
            // `expect()` を使わない」方針に従い、`.expect()` ではなく
            // 型付きエラーへ変換する fail-closed 分岐とする。到達時点で
            // `None` は契約違反——`grad_staging` の同型分岐と同じ扱い）。
            let (Some(m), Some(v)) = (self.adam_m.as_mut(), self.adam_v.as_mut()) else {
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_adam_impl: adam_m/adam_v was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.adam_step_device_tracked(
                    &mut self.params,
                    &grad_buf,
                    m,
                    v,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.adam_step_device_grouped_tracked(
                    &mut self.params,
                    &grad_buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                // Cursor Bugbot 指摘対応（PR #2002 レビュー是正）:
                // `DeviceContextCaptureInProgress`（一過性の別スレッド
                // capture 競合）に加え、`BackendError::Unsupported` も
                // 恒久的失敗として扱わない。`BackendOps::adam_step_
                // device` の doc コメント「デフォルト実装」節が明記する
                // とおり、CUDA／Metal の既定実装（未実装のまま維持）は
                // `param`／`m`／`v` を一切変更しない no-op 失敗として
                // `Unsupported` を返す契約であり、この時点でデバイス
                // バッファはまだ無傷（`poisoned` へ遷移させると
                // `sync_to_host` や以後の `step()` まで塞いでしまう）。
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        } else {
            let mut staging_ref = self.grad_staging.borrow_mut();
            let staging = staging_ref.as_mut().ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::step_adam_impl: any_resident == true だが grad_staging \
                     が None だった（契約違反）"
                        .to_string(),
                )
            })?;
            for (i, grad) in &host_grads_for_staging {
                let offset = self.layout[*i].offset;
                if let Err(e) = mem.upload_into(grad, &mut staging.buf, offset) {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
            // 上の `!any_resident` 分岐と同じ理由（`.expect()` を使わず
            // fail-closed に拒否する）。
            let (Some(m), Some(v)) = (self.adam_m.as_mut(), self.adam_v.as_mut()) else {
                drop(staging_ref);
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_adam_impl: adam_m/adam_v was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.adam_step_device_tracked(
                    &mut self.params,
                    &staging.buf,
                    m,
                    v,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.adam_step_device_grouped_tracked(
                    &mut self.params,
                    &staging.buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                // 直前の `!any_resident` 分岐と同じ理由（Cursor Bugbot
                // 指摘対応・PR #2002 レビュー是正）: `DeviceContext
                // CaptureInProgress`・`Unsupported` はいずれも
                // `self.params`／`m`／`v` を変更しない恒久的失敗では
                // ない no-op 失敗のため `poisoned` へ遷移させない。
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    drop(staging_ref);
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }

        // 状態確定: 更新フェーズが成功した後にのみ `beta_pow_t`
        // （更新済み `state`）・`step_count` を反映する。
        self.adam_state = Some(state);
        self.step_count += 1;
        Ok(())
    }

    /// デバイス常駐パラメータへ RmsProp の 1 step を適用する（イシュー
    /// #2175・`docs/device-resident-update-design.md`）。`step_adam`／
    /// `step_adamw` と同じ「①事前検証フェーズ→②更新フェーズ」構造を
    /// 踏襲する。
    ///
    /// # 状態種別ガード
    /// 初回呼び出しで `alpha`／`eps`／`weight_decay`／`momentum`／
    /// `centered` を確定し、以後の呼び出しでの変更を拒否する（`lr` の
    /// みが可変）。このストアが一度でも `step()`（SGD）・`step_adam`／
    /// `step_adamw`・`step_adagrad`／`step_lamb` で使われたことがある
    /// 場合は、以後の RmsProp 呼び出しを常に拒否する（`step_adam_impl`
    /// の同種ガードと対称。stale な `square_avg`／`grad_avg`／
    /// `momentum_buf` の再利用を防ぐ）。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store_rmsprop` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step_rmsprop(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &RmsPropConfig,
    ) -> Result<(), BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;

        // ホストの `RmsProp::new` と同一の検証をそのまま再利用する
        // （手写しによる検証条件のドリフトを避けるため。イシュー #2175
        // 実装計画 §2.3）。
        crate::nn::optim::RmsProp::new(*config).map_err(|e| {
            BackendError::InvalidArgument(format!(
                "DeviceParamStore::step_rmsprop: invalid config: {e}"
            ))
        })?;
        let RmsPropConfig {
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            centered,
        } = *config;

        let Some(pending) = self.pending.as_ref() else {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_rmsprop: no pending forward registration (call \
                 register_resident_params first)"
                    .to_string(),
            ));
        };
        if pending.tape_id != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if pending.epoch != tape.epoch() {
            return Err(BackendError::TapeMismatch);
        }

        if self.sgd_used {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_rmsprop: this store already has SGD step() history; \
                 reconstruct the store to switch to RmsProp"
                    .to_string(),
            ));
        }
        if self.adam_state.is_some() || self.adagrad_state.is_some() || self.lamb_state.is_some() {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_rmsprop: this store already has Adam/AdamW/Adagrad/LAMB \
                 step history; reconstruct the store to switch optimizers"
                    .to_string(),
            ));
        }
        if let Some(state) = self.rmsprop_state
            && (state.alpha != alpha
                || state.eps != eps
                || state.weight_decay != weight_decay
                || state.momentum != momentum
                || state.centered != centered)
        {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_rmsprop: alpha/eps/weight_decay/momentum/centered \
                 changed mid-training; reconstruct the store to change these settings (lr may \
                 still be changed freely)"
                    .to_string(),
            ));
        }

        let vars: Vec<Var<'_>> = pending
            .node_ids
            .iter()
            .map(|&id| Var::from_raw(tape, id))
            .collect();
        let resident_filled = self.resident_filled_slots(pending, grads);
        let any_resident = resident_filled.iter().any(|&f| f);

        // `any_resident` のとき `flat_grad` は読まれず、消費するのは後段の
        // `if !any_resident` 分岐だけ。使われない total_numel 分の確保を
        // 避ける（#3194・`docs/perf/cpu-reuse-device-update.md` §7-1）。
        let mut flat_grad: Vec<f32> = if any_resident {
            Vec::new()
        } else {
            Vec::with_capacity(self.total_numel)
        };
        let mut host_grads_for_staging: Vec<(usize, Tensor<f32>)> = Vec::new();
        for (i, var) in vars.iter().enumerate() {
            if resident_filled[i] {
                continue;
            }
            let grad = grads.get(var).map_err(|_| BackendError::TapeMismatch)?;
            let grad = grad.ok_or_else(|| {
                BackendError::MissingGradient(format!(
                    "DeviceParamStore::step_rmsprop: parameter {i} has no gradient (loss \
                     unreachable)"
                ))
            })?;
            if grad.shape() != self.layout[i].shape.as_slice() {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::step_rmsprop: gradient shape {:?} does not match \
                     parameter {i} shape {:?}",
                    grad.shape(),
                    self.layout[i].shape
                )));
            }
            if any_resident {
                host_grads_for_staging.push((i, grad.clone()));
            } else {
                let contiguous = grad.contiguous();
                flat_grad.extend_from_slice(contiguous.as_slice().unwrap_or(&[]));
            }
        }

        let ops = tape.ops();
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::step_rmsprop: backend does not implement MemoryOps".to_string(),
            )
        })?;

        if self.rmsprop_square_avg.is_none() {
            self.rmsprop_square_avg = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        if centered && self.rmsprop_grad_avg.is_none() {
            self.rmsprop_grad_avg = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        if momentum > 0.0 && self.rmsprop_momentum.is_none() {
            self.rmsprop_momentum = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }

        let state = self.rmsprop_state.unwrap_or(RmsPropStoreState {
            alpha,
            eps,
            weight_decay,
            momentum,
            centered,
        });
        let step_config = RmsPropStepConfig {
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            centered,
        };
        let grouped_segments = self.rmsprop_group_segments(lr, weight_decay);

        let pending_backup = self.pending.take();

        macro_rules! rmsprop_bufs {
            () => {{
                let square_avg = self.rmsprop_square_avg.as_mut().ok_or_else(|| {
                    BackendError::InvalidArgument(
                        "DeviceParamStore::step_rmsprop: rmsprop_square_avg was None despite \
                         being allocated earlier in this call（契約違反）"
                            .to_string(),
                    )
                })?;
                let grad_avg_opt = if centered {
                    Some(self.rmsprop_grad_avg.as_mut().ok_or_else(|| {
                        BackendError::InvalidArgument(
                            "DeviceParamStore::step_rmsprop: rmsprop_grad_avg was None despite \
                             being allocated earlier in this call（契約違反）"
                                .to_string(),
                        )
                    })?)
                } else {
                    None
                };
                let momentum_opt = if momentum > 0.0 {
                    Some(self.rmsprop_momentum.as_mut().ok_or_else(|| {
                        BackendError::InvalidArgument(
                            "DeviceParamStore::step_rmsprop: rmsprop_momentum was None despite \
                             being allocated earlier in this call（契約違反）"
                                .to_string(),
                        )
                    })?)
                } else {
                    None
                };
                (
                    square_avg,
                    fandhe_ai_tensor_core::RmsPropOptionalBuffers {
                        grad_avg: grad_avg_opt,
                        momentum_buf: momentum_opt,
                    },
                )
            }};
        }

        if !any_resident {
            let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                .map_err(BackendError::ShapeMismatch)
            {
                Ok(t) => t,
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let grad_buf = match mem.upload(&grad_tensor) {
                Ok(buf) => buf,
                Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                    self.pending = pending_backup;
                    return Err(e);
                }
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let (square_avg, optional) = rmsprop_bufs!();
            let step_result = match grouped_segments.as_deref() {
                None => ops.rmsprop_step_device_tracked(
                    &mut self.params,
                    &grad_buf,
                    square_avg,
                    optional,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.rmsprop_step_device_grouped(
                    &mut self.params,
                    &grad_buf,
                    square_avg,
                    optional,
                    &step_config,
                    segs,
                ),
            };
            if let Err(e) = step_result {
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        } else {
            let mut staging_ref = self.grad_staging.borrow_mut();
            let staging = staging_ref.as_mut().ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::step_rmsprop: any_resident == true だが grad_staging が \
                     None だった（契約違反）"
                        .to_string(),
                )
            })?;
            for (i, grad) in &host_grads_for_staging {
                let offset = self.layout[*i].offset;
                if let Err(e) = mem.upload_into(grad, &mut staging.buf, offset) {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
            let (square_avg, optional) = rmsprop_bufs!();
            let step_result = match grouped_segments.as_deref() {
                None => ops.rmsprop_step_device_tracked(
                    &mut self.params,
                    &staging.buf,
                    square_avg,
                    optional,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.rmsprop_step_device_grouped(
                    &mut self.params,
                    &staging.buf,
                    square_avg,
                    optional,
                    &step_config,
                    segs,
                ),
            };
            if let Err(e) = step_result {
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    drop(staging_ref);
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }

        self.rmsprop_state = Some(state);
        self.step_count += 1;
        Ok(())
    }

    /// デバイス常駐パラメータへ Adagrad の 1 step を適用する（イシュー
    /// #2175）。`step_rmsprop` と同じ構造を踏襲する。
    ///
    /// # 状態種別ガード
    /// 初回呼び出しで `lr_decay`／`weight_decay`／
    /// `initial_accumulator_value`／`eps` を確定し、以後の変更を拒否
    /// する（`lr` のみ可変）。SGD／Adam 系／RmsProp／LAMB のいずれかで
    /// 使用済みのストアに対する呼び出しは常に拒否する。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store_adagrad` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step_adagrad(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &AdagradConfig,
    ) -> Result<(), BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;

        crate::nn::optim::Adagrad::new(*config).map_err(|e| {
            BackendError::InvalidArgument(format!(
                "DeviceParamStore::step_adagrad: invalid config: {e}"
            ))
        })?;
        let AdagradConfig {
            lr,
            lr_decay,
            weight_decay,
            initial_accumulator_value,
            eps,
        } = *config;

        let Some(pending) = self.pending.as_ref() else {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adagrad: no pending forward registration (call \
                 register_resident_params first)"
                    .to_string(),
            ));
        };
        if pending.tape_id != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if pending.epoch != tape.epoch() {
            return Err(BackendError::TapeMismatch);
        }

        if self.sgd_used {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adagrad: this store already has SGD step() history; \
                 reconstruct the store to switch to Adagrad"
                    .to_string(),
            ));
        }
        if self.adam_state.is_some() || self.rmsprop_state.is_some() || self.lamb_state.is_some() {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adagrad: this store already has Adam/AdamW/RmsProp/LAMB \
                 step history; reconstruct the store to switch optimizers"
                    .to_string(),
            ));
        }
        if let Some(state) = self.adagrad_state
            && (state.lr_decay != lr_decay
                || state.weight_decay != weight_decay
                || state.initial_accumulator_value != initial_accumulator_value
                || state.eps != eps)
        {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_adagrad: lr_decay/weight_decay/\
                 initial_accumulator_value/eps changed mid-training; reconstruct the store to \
                 change these settings (lr may still be changed freely)"
                    .to_string(),
            ));
        }

        let vars: Vec<Var<'_>> = pending
            .node_ids
            .iter()
            .map(|&id| Var::from_raw(tape, id))
            .collect();
        let resident_filled = self.resident_filled_slots(pending, grads);
        let any_resident = resident_filled.iter().any(|&f| f);

        // `any_resident` のとき `flat_grad` は読まれず、消費するのは後段の
        // `if !any_resident` 分岐だけ。使われない total_numel 分の確保を
        // 避ける（#3194・`docs/perf/cpu-reuse-device-update.md` §7-1）。
        let mut flat_grad: Vec<f32> = if any_resident {
            Vec::new()
        } else {
            Vec::with_capacity(self.total_numel)
        };
        let mut host_grads_for_staging: Vec<(usize, Tensor<f32>)> = Vec::new();
        for (i, var) in vars.iter().enumerate() {
            if resident_filled[i] {
                continue;
            }
            let grad = grads.get(var).map_err(|_| BackendError::TapeMismatch)?;
            let grad = grad.ok_or_else(|| {
                BackendError::MissingGradient(format!(
                    "DeviceParamStore::step_adagrad: parameter {i} has no gradient (loss \
                     unreachable)"
                ))
            })?;
            if grad.shape() != self.layout[i].shape.as_slice() {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::step_adagrad: gradient shape {:?} does not match \
                     parameter {i} shape {:?}",
                    grad.shape(),
                    self.layout[i].shape
                )));
            }
            if any_resident {
                host_grads_for_staging.push((i, grad.clone()));
            } else {
                let contiguous = grad.contiguous();
                flat_grad.extend_from_slice(contiguous.as_slice().unwrap_or(&[]));
            }
        }

        let ops = tape.ops();
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::step_adagrad: backend does not implement MemoryOps".to_string(),
            )
        })?;

        if self.adagrad_state_sum.is_none() {
            let init = vec![initial_accumulator_value; self.total_numel];
            let init_tensor =
                Tensor::new(init, &[self.total_numel]).map_err(BackendError::ShapeMismatch)?;
            self.adagrad_state_sum = Some(mem.upload(&init_tensor)?);
        }

        let mut state = self.adagrad_state.unwrap_or(AdagradStoreState {
            lr_decay,
            weight_decay,
            initial_accumulator_value,
            eps,
            adagrad_step: 0,
        });
        state.adagrad_step += 1;
        let step = state.adagrad_step;
        let clr = (lr as f64 / (1.0 + (step - 1) as f64 * lr_decay as f64)) as f32;
        let step_config = AdagradStepConfig {
            clr,
            eps,
            weight_decay,
        };
        let grouped_segments = self.adagrad_group_segments(lr, weight_decay, step, lr_decay)?;

        let pending_backup = self.pending.take();

        if !any_resident {
            let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                .map_err(BackendError::ShapeMismatch)
            {
                Ok(t) => t,
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let grad_buf = match mem.upload(&grad_tensor) {
                Ok(buf) => buf,
                Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                    self.pending = pending_backup;
                    return Err(e);
                }
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let Some(state_sum) = self.adagrad_state_sum.as_mut() else {
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_adagrad: adagrad_state_sum was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.adagrad_step_device_tracked(
                    &mut self.params,
                    &grad_buf,
                    state_sum,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.adagrad_step_device_grouped_tracked(
                    &mut self.params,
                    &grad_buf,
                    state_sum,
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        } else {
            let mut staging_ref = self.grad_staging.borrow_mut();
            let staging = staging_ref.as_mut().ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::step_adagrad: any_resident == true だが grad_staging が \
                     None だった（契約違反）"
                        .to_string(),
                )
            })?;
            for (i, grad) in &host_grads_for_staging {
                let offset = self.layout[*i].offset;
                if let Err(e) = mem.upload_into(grad, &mut staging.buf, offset) {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
            let Some(state_sum) = self.adagrad_state_sum.as_mut() else {
                drop(staging_ref);
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_adagrad: adagrad_state_sum was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.adagrad_step_device_tracked(
                    &mut self.params,
                    &staging.buf,
                    state_sum,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.adagrad_step_device_grouped_tracked(
                    &mut self.params,
                    &staging.buf,
                    state_sum,
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                if matches!(
                    e,
                    BackendError::DeviceContextCaptureInProgress { .. }
                        | BackendError::Unsupported(_)
                ) {
                    drop(staging_ref);
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }

        self.adagrad_state = Some(state);
        self.step_count += 1;
        Ok(())
    }

    /// デバイス常駐パラメータへ LAMB の 1 step を適用する（イシュー
    /// #2175）。`step_adam_impl` と同じ構造を踏襲するが、layer-wise
    /// trust ratio のため `segment_numels`（`self.layout` から導出）を
    /// カーネルへ渡す点が異なる。
    ///
    /// # 非有限検出時の扱い
    /// `ops.lamb_step_device_tracked` が返す [`BackendError::
    /// InvalidArgument`]（非有限な `m`／`v`／norm／trust ratio の検出。
    /// `LambStepConfig` doc 参照）は `param`／`m`／`v` を一切変更しない
    /// no-op 失敗であり、`DeviceContextCaptureInProgress`／
    /// `Unsupported` と同列に扱う（`pending` を復元し `poisoned` へ
    /// 遷移させない。`beta_pow_t`／`step_count` もコミットしない。
    /// `nn::optim::lamb` モジュール doc「非有限 norm の扱い
    /// （fail-closed）」節と同じ理由: poison すると `sync_to_host` まで
    /// 塞いでしまい、再試行可能性を失う）。
    ///
    /// # 状態種別ガード
    /// 初回呼び出しで `beta1`／`beta2`／`eps`／`weight_decay` を確定し、
    /// 以後の変更を拒否する（`lr` のみ可変）。SGD／Adam 系／RmsProp／
    /// Adagrad のいずれかで使用済みのストアに対する呼び出しは常に
    /// 拒否する。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::step_device_param_store_lamb` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn step_lamb(
        &mut self,
        tape: &Tape,
        grads: &Gradients,
        config: &LambConfig,
    ) -> Result<(), BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;

        crate::nn::optim::Lamb::new(*config).map_err(|e| {
            BackendError::InvalidArgument(format!(
                "DeviceParamStore::step_lamb: invalid config: {e}"
            ))
        })?;
        let LambConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        } = *config;

        let Some(pending) = self.pending.as_ref() else {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_lamb: no pending forward registration (call \
                 register_resident_params first)"
                    .to_string(),
            ));
        };
        if pending.tape_id != tape.id {
            return Err(BackendError::TapeMismatch);
        }
        if pending.epoch != tape.epoch() {
            return Err(BackendError::TapeMismatch);
        }

        if self.sgd_used {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_lamb: this store already has SGD step() history; \
                 reconstruct the store to switch to LAMB"
                    .to_string(),
            ));
        }
        if self.adam_state.is_some() || self.rmsprop_state.is_some() || self.adagrad_state.is_some()
        {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_lamb: this store already has Adam/AdamW/RmsProp/Adagrad \
                 step history; reconstruct the store to switch optimizers"
                    .to_string(),
            ));
        }
        if let Some(state) = self.lamb_state
            && (state.beta1 != beta1
                || state.beta2 != beta2
                || state.eps != eps
                || state.weight_decay != weight_decay)
        {
            return Err(BackendError::InvalidArgument(
                "DeviceParamStore::step_lamb: beta1/beta2/eps/weight_decay changed \
                 mid-training; reconstruct the store to change these settings (lr may still be \
                 changed freely)"
                    .to_string(),
            ));
        }

        let vars: Vec<Var<'_>> = pending
            .node_ids
            .iter()
            .map(|&id| Var::from_raw(tape, id))
            .collect();
        let resident_filled = self.resident_filled_slots(pending, grads);
        let any_resident = resident_filled.iter().any(|&f| f);

        // `any_resident` のとき `flat_grad` は読まれず、消費するのは後段の
        // `if !any_resident` 分岐だけ。使われない total_numel 分の確保を
        // 避ける（#3194・`docs/perf/cpu-reuse-device-update.md` §7-1）。
        let mut flat_grad: Vec<f32> = if any_resident {
            Vec::new()
        } else {
            Vec::with_capacity(self.total_numel)
        };
        let mut host_grads_for_staging: Vec<(usize, Tensor<f32>)> = Vec::new();
        for (i, var) in vars.iter().enumerate() {
            if resident_filled[i] {
                continue;
            }
            let grad = grads.get(var).map_err(|_| BackendError::TapeMismatch)?;
            let grad = grad.ok_or_else(|| {
                BackendError::MissingGradient(format!(
                    "DeviceParamStore::step_lamb: parameter {i} has no gradient (loss \
                     unreachable)"
                ))
            })?;
            if grad.shape() != self.layout[i].shape.as_slice() {
                return Err(BackendError::InvalidArgument(format!(
                    "DeviceParamStore::step_lamb: gradient shape {:?} does not match parameter \
                     {i} shape {:?}",
                    grad.shape(),
                    self.layout[i].shape
                )));
            }
            if any_resident {
                host_grads_for_staging.push((i, grad.clone()));
            } else {
                let contiguous = grad.contiguous();
                flat_grad.extend_from_slice(contiguous.as_slice().unwrap_or(&[]));
            }
        }

        let ops = tape.ops();
        let mem = ops.memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::step_lamb: backend does not implement MemoryOps".to_string(),
            )
        })?;

        if self.lamb_m.is_none() {
            self.lamb_m = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }
        if self.lamb_v.is_none() {
            self.lamb_v = Some(mem.alloc_zeroed(&[self.total_numel])?);
        }

        let mut state = self.lamb_state.unwrap_or(LambStoreState {
            beta1,
            beta2,
            eps,
            weight_decay,
            beta1_pow_t: 1.0,
            beta2_pow_t: 1.0,
        });
        state.beta1_pow_t *= beta1 as f64;
        state.beta2_pow_t *= beta2 as f64;
        let bias_correction1 = 1.0 - state.beta1_pow_t;
        let bias_correction2 = 1.0 - state.beta2_pow_t;
        let step_config = LambStepConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_size: (lr as f64 / bias_correction1) as f32,
            bias_correction2_sqrt: bias_correction2.sqrt() as f32,
        };
        let segment_numels: Vec<usize> = self.layout.iter().map(|l| l.numel).collect();
        let grouped_segments = self.lamb_group_segments(lr, weight_decay, bias_correction1)?;

        let pending_backup = self.pending.take();

        // LAMB は `Unsupported`／`DeviceContextCaptureInProgress` に加え
        // `InvalidArgument`（非有限検出。上記 doc コメント参照）も
        // no-op 失敗として扱う。
        let is_nonfatal = |e: &BackendError| {
            matches!(e, BackendError::DeviceContextCaptureInProgress { .. })
                || matches!(e, BackendError::Unsupported(_))
                || matches!(e, BackendError::InvalidArgument(_))
        };

        if !any_resident {
            let grad_tensor = match Tensor::new(flat_grad, &[self.total_numel])
                .map_err(BackendError::ShapeMismatch)
            {
                Ok(t) => t,
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let grad_buf = match mem.upload(&grad_tensor) {
                Ok(buf) => buf,
                Err(e @ BackendError::DeviceContextCaptureInProgress { .. }) => {
                    self.pending = pending_backup;
                    return Err(e);
                }
                Err(e) => {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            };
            let (Some(m), Some(v)) = (self.lamb_m.as_mut(), self.lamb_v.as_mut()) else {
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_lamb: lamb_m/lamb_v was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.lamb_step_device_tracked(
                    &mut self.params,
                    &grad_buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &segment_numels,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.lamb_step_device_grouped_tracked(
                    &mut self.params,
                    &grad_buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                if is_nonfatal(&e) {
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        } else {
            let mut staging_ref = self.grad_staging.borrow_mut();
            let staging = staging_ref.as_mut().ok_or_else(|| {
                BackendError::InvalidArgument(
                    "DeviceParamStore::step_lamb: any_resident == true だが grad_staging が \
                     None だった（契約違反）"
                        .to_string(),
                )
            })?;
            for (i, grad) in &host_grads_for_staging {
                let offset = self.layout[*i].offset;
                if let Err(e) = mem.upload_into(grad, &mut staging.buf, offset) {
                    self.poisoned.store(true, Ordering::SeqCst);
                    return Err(e);
                }
            }
            let (Some(m), Some(v)) = (self.lamb_m.as_mut(), self.lamb_v.as_mut()) else {
                drop(staging_ref);
                self.pending = pending_backup;
                return Err(BackendError::InvalidArgument(
                    "DeviceParamStore::step_lamb: lamb_m/lamb_v was None despite being \
                     allocated earlier in this call（契約違反）"
                        .to_string(),
                ));
            };
            let step_result = match grouped_segments.as_deref() {
                None => ops.lamb_step_device_tracked(
                    &mut self.params,
                    &staging.buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &segment_numels,
                    &step_config,
                    &self.failure_token,
                ),
                Some(segs) => ops.lamb_step_device_grouped_tracked(
                    &mut self.params,
                    &staging.buf,
                    fandhe_ai_tensor_core::LambMoments { m, v },
                    &step_config,
                    segs,
                    &self.failure_token,
                ),
            };
            if let Err(e) = step_result {
                if is_nonfatal(&e) {
                    drop(staging_ref);
                    self.pending = pending_backup;
                    return Err(e);
                }
                self.poisoned.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }

        self.lamb_state = Some(state);
        self.step_count += 1;
        Ok(())
    }

    /// 現在のデバイス上パラメータをホストへダウンロードする（明示同期
    /// 点。`fandhe_ai::compat::Sequential::apply_parameters` へそのまま
    /// 渡せる並び順で返す）。#1023 により連結バッファの download も
    /// 1 回（`download_split`）へ縮退した。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::sync_device_param_store_to_host` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn sync_to_host(&self, tape: &Tape) -> Result<Vec<Tensor<f32>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::sync_to_host: backend does not implement MemoryOps".to_string(),
            )
        })?;
        let tensors = self.download_split(mem)?;
        // `register_resident_params`／`snapshot_resident_params` と同じ
        // レース（Cursor Bugbot 指摘・PR #1057）への対処。
        self.check_not_poisoned()?;
        Ok(tensors)
    }

    /// `step()` および下記 2 メソッドが共有する `pending` の取得・検証
    /// （イシュー #1479）。`step()` 自身はこのヘルパを経由せず従来どおり
    /// `self.pending.as_ref()` を直接参照する（`step()` は検証後に
    /// `take()` して消費する非 `&self` の書き込みフェーズを持つため、
    /// `&self` 限定の本ヘルパとは寿命の扱いが異なる。挙動は同一）。
    ///
    /// `tape_id`／`epoch` 不一致の意味は `step()` の同種検査と同じ
    /// （`pending.epoch` doc コメント参照）: いずれも呼び出し元の誤り
    /// またはテープ世代のずれであり、ストア自体は壊れていないため
    /// `pending` は変更せずそのまま返す。
    fn pending_for(&self, tape: &Tape) -> Result<&PendingForward, BackendError> {
        let pending = self.pending.as_ref().ok_or_else(|| {
            BackendError::InvalidArgument(
                "DeviceParamStore: no pending forward registration (call \
                 register_resident_params first, or step() has already consumed it)"
                    .to_string(),
            )
        })?;
        if pending.tape_id != tape.id || pending.epoch != tape.epoch() {
            return Err(BackendError::TapeMismatch);
        }
        Ok(pending)
    }

    /// resident 経路（`ResidentResolver::fill_resident_weight_grad`）で
    /// `GradStaging`（内部の grad 永続 staging バッファ）へ新鮮に充填
    /// 済みの重み勾配を、`step()` を呼ばずにホストへ読み出す公開 API
    /// （イシュー #1479・`docs/device-resident-
    /// update-design.md` 追補）。
    ///
    /// **由来**: `Op::LinearResident` の weight 勾配は CPU（#1212）・
    /// Metal（#1555）・CUDA（#1559。NT/TN 形状限定）の resident 経路
    /// では `Gradients` へ寄与を残さず、`GradStaging` へ直接書き込まれる
    /// （`docs/perf/train-resident-grad-device-update.md` §4）。した
    /// がって resident 経由の重み勾配は、#1479 以前はホストから一切
    /// 観測できなかった（PR #1390 codex-review P2「対象外」・
    /// `crates/facade/tests/cuda_graph_step_common/mod.rs` doc 参照）。
    /// **bias 勾配は Metal（#1566 以降）・CUDA（#3204 以降）が同様に
    /// resident 経由で `GradStaging` へ直接書き込む**（CPU は bias 縮約が
    /// `gemm_fp32_strict_into_with_bias_reduce_tracked` の trait 既定
    /// 実装〈bias を無視〉のまま残るため引き続き `Gradients` 経由。
    /// イシュー #1898 参照）。
    ///
    /// **呼び出し窓**: `tape.backward_device_param_store(...)`（backward
    /// 実行）の後、`step()`（`pending` を消費）の前に限る。`step()` 消費
    /// 後に呼ぶと [`BackendError::InvalidArgument`] を返す。
    ///
    /// **契約**: `&self`・読み出し専用（`pending`／`backward_serial`／
    /// `grad_staging` を一切変更しない）。判定ロジックは `step()` と
    /// `Self::resident_filled_slots` を共有するため由来検証（鮮度＋
    /// 同一性）に抜け穴はない（`.claude/rules/security.md` A08）。
    /// [`Gradients::get`] の意味論（`Ok(None)` は「loss へ未到達」）は
    /// 変更しない——本メソッドは `Gradients` を一切呼ばない別経路。
    ///
    /// **戻り値**: `pending` の登録順（`sync_to_host` と同じ並び）で
    /// slot ごとに `Some(Tensor<f32>)`（今回の backward で resident 経由
    /// により新鮮に充填された slot）または `None`（resident 未充填の
    /// slot。CPU の bias slot は常にこちら。Metal〈#1566 以降〉・CUDA
    /// 〈#3204 以降〉の bias slot は resident 経由のため `Some`。呼び出し元は
    /// `grads.get(...)` へフォールバックする。[`Self::
    /// param_grads_to_host`] がその統合版）。
    ///
    /// **バックエンド差異（AC-R2）**: `resident_grad_capability` が
    /// `Some(false)`（`gemm_fp32_strict_into` が `Unsupported` と確定
    /// 済み。CPU・CUDA〈#1559〉・Metal〈#1555〉いずれも通常は到達せず、
    /// `gemm_fp32_strict_into` 未実装のモック等が対象）の場合は panic
    /// せず [`BackendError::Unsupported`] を返す。この capability 判定
    /// は weight 側のみを見ており、bias 縮約が resident 経由か
    /// （Metal〈#1566 以降〉のみ）ホスト経由か（CPU・CUDA）は独立の
    /// 契約である（戻り値の bias slot は前者のみ `Some`）。
    /// `grad_staging.is_some()` を
    /// 判定に使わない理由: CUDA Graph capture 経路は `step()` 内で
    /// `any_resident == false` のまま `grad_staging` を確保することが
    /// ある（`step()` の graph capture 分岐参照）ため、staging の有無
    /// だけでは capability を誤判定しうる。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::resident_grads_to_host` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn resident_grads_to_host(
        &self,
        tape: &Tape,
        grads: &Gradients,
    ) -> Result<Vec<Option<Tensor<f32>>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        if self.resident_grad_capability.get() == Some(false) {
            return Err(BackendError::Unsupported(
                "DeviceParamStore::resident_grads_to_host: backend does not support resident \
                 grad staging (gemm_fp32_strict_into is unsupported)"
                    .to_string(),
            ));
        }
        let pending = self.pending_for(tape)?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::resident_grads_to_host: backend does not implement \
                 MemoryOps"
                    .to_string(),
            )
        })?;
        let filled = self.resident_filled_slots(pending, grads);
        let result = self.download_staging_slots(mem, &filled)?;
        // `sync_to_host` と同じレース対策（Cursor Bugbot 指摘・PR #1057）。
        self.check_not_poisoned()?;
        Ok(result)
    }

    /// [`Self::resident_grads_to_host`] の統合版（イシュー #1479・
    /// #1480 が利用する）。resident 経由で充填済みの slot は staging
    /// から、それ以外（bias 等のホスト計算勾配）は `grads.get(...)`
    /// （`step()` の非 resident フォールバックと同一経路）から取得し、
    /// `pending` の登録順（`sync_to_host` と同じ並び）で全パラメータ
    /// 勾配を返す。
    ///
    /// **strict 版と分ける理由**: bias 縮約は CPU では常に
    /// `Gradients` 側（通常の `ResidentLeaf` ではなく、backward が
    /// `Op::LinearResident` の VJP から生成した寄与）に載り、strict 版
    /// （`GradStaging` 限定）は bias slot を `None` のまま返す
    /// （Metal〈#1566 以降〉・CUDA〈#3204 以降〉は bias も resident 経由で `Some`）。
    /// また resident 対応可否がバックエンド構成によって非対応
    /// （`gemm_fp32_strict_into` 未実装）でありうるため、strict 版
    /// 単独では「各 step の全パラメータ勾配を読む」ことがバックエンド
    /// 横断で保証できない。本メソッドは内部経路（`resident_filled_
    /// slots`／`download_staging_slots`）を strict 版と共有しつつ、
    /// 未充填 slot を `grads` からのフォールバックで埋めることで
    /// 3 バックエンド共通の読み出し窓を提供する。
    ///
    /// **契約**: 呼び出し窓・非破壊性は strict 版と同じ。`grads.get`
    /// が `Err`（クロステープ）を返した slot は [`BackendError::
    /// TapeMismatch`]、`Ok(None)`（loss 未到達）は [`BackendError::
    /// MissingGradient`] で fail-closed に拒否する（`SequentialVars::
    /// trainable_grads` と同じ方針。一部 slot だけの部分成功を返さない）。
    /// shape 不一致は [`BackendError::InvalidArgument`]。
    ///
    /// **facade 利用者への注意（イシュー #4354）**: 引数の `Tape` は内部クレートの型（`fandhe_ai_autodiff::Tape`）で、公開の `fandhe_ai::Tape`（REQ-12 の newtype）とは別の型であり、facade の型を渡すとコンパイルエラー（E0308）になる。facade からは `fandhe_ai::Tape::param_grads_to_host` を使う。対応表は [`DeviceParamStore`] の型 doc を参照。
    pub fn param_grads_to_host(
        &self,
        tape: &Tape,
        grads: &Gradients,
    ) -> Result<Vec<Tensor<f32>>, BackendError> {
        self.check_not_poisoned()?;
        self.check_device(tape)?;
        let pending = self.pending_for(tape)?;
        let mem = tape.ops().memory_ops().ok_or_else(|| {
            BackendError::Unsupported(
                "DeviceParamStore::param_grads_to_host: backend does not implement MemoryOps"
                    .to_string(),
            )
        })?;
        let filled = if self.resident_grad_capability.get() == Some(false) {
            vec![false; pending.node_ids.len()]
        } else {
            self.resident_filled_slots(pending, grads)
        };
        let staged = self.download_staging_slots(mem, &filled)?;
        let mut result = Vec::with_capacity(staged.len());
        for (i, slot) in staged.into_iter().enumerate() {
            let tensor = match slot {
                Some(t) => t,
                None => {
                    let var = Var::from_raw(tape, pending.node_ids[i]);
                    let grad = grads.get(&var).map_err(|_| BackendError::TapeMismatch)?;
                    let grad = grad.ok_or_else(|| {
                        BackendError::MissingGradient(format!(
                            "DeviceParamStore::param_grads_to_host: parameter {i} has no \
                             gradient (loss unreachable)"
                        ))
                    })?;
                    if grad.shape() != self.layout[i].shape.as_slice() {
                        return Err(BackendError::InvalidArgument(format!(
                            "DeviceParamStore::param_grads_to_host: gradient shape {:?} does \
                             not match parameter {i} shape {:?}",
                            grad.shape(),
                            self.layout[i].shape
                        )));
                    }
                    grad.clone()
                }
            };
            result.push(tensor);
        }
        // `sync_to_host` と同じレース対策（Cursor Bugbot 指摘・PR #1057）。
        self.check_not_poisoned()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // イシュー #1349: `SegmentKey`／`SegmentResource`／`SegmentRun` は
    // 本番経路（`step` 内）では型名を直接書かず型推論に任せるため、
    // `#[cfg(test)]` 外の通常ビルドでは未使用 import になる
    // （`MockDeviceOps` の graph-capture モック実装・テストのみが型名を
    // 直接使う）。テストモック限定で import する。
    use fandhe_ai_tensor_core::{SegmentKey, SegmentResource, SegmentRun};
    use std::any::Any;
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use fandhe_ai_tensor_core::buffer::{BufferHandle, MemoryOps};
    use fandhe_ai_tensor_core::{Activation, BackendOps, Device, FusionPlan};

    /// `crate::test_support::TestOps` と同型（`eval.rs` へ委譲する naive
    /// 参照実装）だが、`MemoryOps`／`sgd_step_device` を追加実装した
    /// テスト専用モック。`autodiff` は `backend-cpu` 等の具体クレートに
    /// 依存できない（`tests/architecture_boundaries.rs`）ため、
    /// `DeviceParamStore` の状態機械（poisoned 遷移・`TapeId` 検査等）を
    /// 検証するにはこのモックが唯一の手段となる。
    ///
    /// `fail_after`（`Some(n)`）が設定されている場合、`sgd_step_device`
    /// の呼び出し累計が `n` 回目で `Err(BackendError::KernelLaunchFailed)`
    /// を返す（poisoned 遷移の検証用）。#1023 でパラメータ横断の単一
    /// 起動へバッチ化されたため、`step()` 1 回につき `sgd_step_device`
    /// 呼び出しはちょうど 1 回になる（`fail_after` はもはや「何個目の
    /// パラメータで失敗させるか」ではなく「何回目の `step()` 呼び出しで
    /// 失敗させるか」を意味する）。
    ///
    /// `call_count`／`upload_count`（#1023 追加）は `Arc<AtomicUsize>` と
    /// する: `MockDeviceOps` は `Box<dyn BackendOps + Send>` として
    /// `Tape` の内部（`tape.ops()` は `pub(crate)` かつ `&dyn BackendOps`
    /// を返すのみで `Any` へのダウンキャスト手段を持たない）へ move
    /// されるため、呼び出し回数をテスト側から観測するには構築前に
    /// `Arc` を clone して手元に残す必要がある
    /// （`step_launches_sgd_kernel_exactly_once_regardless_of_param_count`
    /// が「起動・grad upload ともパラメータ数に依らず 1 回／step」で
    /// あることを検査するために使う）。
    struct MockDeviceOps {
        fail_after: Option<usize>,
        call_count: Arc<AtomicUsize>,
        upload_count: Arc<AtomicUsize>,
        /// `MemoryOps::download` の累計呼び出し回数（イシュー #1022 の
        /// 受け入れ条件 1「reuse 学習 1 step 内の D2H が loss 実体化以外
        /// 0 回」を機械検証するためのカウンタ）。`gemm_resident_rhs`／
        /// `gemm_resident_lhs`（下記）は本カウンタを増やさない実装
        /// （`downcast_handle` で直接読む。`backend-cpu::ops::
        /// CpuBackendOps` の「ゼロコピー」実装と同じモデル）とすることで、
        /// forward／backward が実際に `download()` を呼んでいないことを
        /// 区別して検証できる。
        download_count: Arc<AtomicUsize>,
        /// `gemm_resident_lhs`（`Op::LinearResident` VJP の d_input GEMM）の累計
        /// 呼び出し回数（イシュー #3246。勾配不要な入力で省かれることの検証用）。
        resident_lhs_count: Arc<AtomicUsize>,
        /// `true` の場合のみ [`BackendOps::gemm_fp32_strict_into`] を
        /// `Unsupported` の既定実装からオーバーライドし、`d_weight` を
        /// `out` へ直接書き込む（イシュー #1212 review 指摘対応）。
        /// `DeviceParamStore::step` の `any_resident == true` 分岐
        /// （resident 経由 weight grad + host 経由 bias grad の混在
        /// 更新）は、`resident_grad_capability` が `Some(true)` に
        /// 倒れるバックエンドでしか到達しない。既存の `new`／
        /// `failing_after` はこのフラグを `false` のまま維持し（既存
        /// テストの挙動を変えない）、`resident_capable` コンストラクタ
        /// のみ `true` にする。
        resident_capable: bool,
        /// `true`（既定）の場合、`resident_capable == true` のとき
        /// `gemm_fp32_strict_into_with_bias_reduce_tracked` が bias 縮約
        /// も融合ディスパッチへ含める（weight・bias とも resident 対応。
        /// 既存 `resident_capable()` の挙動）。`false` の場合は
        /// `BackendOps` の既定実装と同じく bias を無視して常に
        /// `bias_filled: false` を返す（weight のみ resident 対応・bias
        /// は非対応のバックエンド〈CPU 等〉を模す。イシュー #1566
        /// codex-review・Cursor Bugbot 指摘の再現テスト
        /// `fill_resident_weight_grad_tie_does_not_drop_first_bias_
        /// contribution_when_bias_fusion_unsupported` 用）。
        bias_fusion_capable: bool,
        /// `true` の場合のみ [`BackendOps::captured_segment_key`]／
        /// [`BackendOps::run_captured_sgd_step_segment`] を既定（`Ok(None)`／
        /// `Unsupported`）からオーバーライドし、CUDA Graph capture opt-in
        /// ON を模す（イシュー #1349）。ホスト実装のため実際の GPU graph
        /// は持たず、`run_captured_sgd_step_segment` は capture・再生いずれも
        /// `body` を実行する（副作用の再現には毎回の実行が必要なため）が、
        /// `segment_runs`（下記）に `SegmentRun::Captured`／`Replayed` の
        /// 判定（同一 `SegmentKey` を 2 回目以降に見たかどうか）を記録し、
        /// `DeviceParamStore::step` が期待どおり `captured_segment_key`／
        /// `run_captured_sgd_step_segment` を呼び分けていることをテストが検証
        /// できるようにする。
        graph_capable: bool,
        /// `graph_capable` 時、`run_captured_sgd_step_segment` に渡された
        /// `SegmentKey` を見た順に記録する（既出なら `Replayed` 相当・
        /// 初出なら `Captured` 相当と判定して積む）。
        segment_runs: Arc<std::sync::Mutex<Vec<fandhe_ai_tensor_core::SegmentRun>>>,
        seen_segment_keys:
            Arc<std::sync::Mutex<std::collections::HashSet<fandhe_ai_tensor_core::SegmentKey>>>,
        /// `true` の場合のみ [`BackendOps::linear_forward_device`] を
        /// オーバーライドし（既定 `Unsupported`）、`DeviceParamStore::
        /// predict_device_chain` の chain 経路を `autodiff` クレート
        /// 自身の単体テストで実行可能にする（イシュー #1688）。
        chain_capable: bool,
        /// `chain_capable == true` のとき、`linear_forward_device_tracked`
        /// が計算自体は成功させたうえで `token.set(..)` する（決定 4
        /// ケース 3「download 後の事後再検査で poison する」レースの
        /// 再現用。`predict_device_chain` は `download` 完了後に
        /// `failure_token.is_set()` を再検査するため、本フラグは
        /// download 自体は成功する前提を保つ）。
        set_token_then_succeed: bool,
        /// `true` の場合 [`MemoryOps::download`] が常に `Err` を返す
        /// （決定 4 ケース 2「download 自体が Err」の再現用。
        /// `chain_capable` と併用し「チェーンの各ステップは成功する
        /// が最終 download が落ちる」を模す）。
        download_fails: bool,
        /// [`BackendOps::linear_chain_forward_captured`] の挙動（イシュー
        /// #2115）。`Off`（既定）はトレイト既定と同じ `Ok(None)`。
        chain_captured: ChainCapturedMode,
    }

    /// [`MockDeviceOps`] の `linear_chain_forward_captured` の挙動選択。
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ChainCapturedMode {
        /// `Ok(None)`（不適用。既存の層ループへ進む）。
        Off,
        /// ホストで計算して `Ok(Some(..))`（一括再生機構の成功を模す）。
        Success,
        /// `Err(KernelLaunchFailed)`（driver 失敗を模す）。
        Failure,
        /// 1 回目だけ `DeviceContextCaptureInProgress`、以降は `Success`
        /// （別スレッド capture の終了を待って再試行できる場合。#3205）。
        BusyOnce,
        /// 最初の 2 回だけ `DeviceContextCaptureInProgress`、以降は `Success`
        /// （続けて別 capture に当たる並列実行を模す。1 回の再試行では足りない。#3205）。
        BusyTwice,
        /// 常に `DeviceContextCaptureInProgress`（期限切れ相当。#3205）。
        BusyAlways,
    }

    thread_local! {
        /// `BusyOnce` が既に 1 回 busy を返したか（テストスレッドごと）。
        static BUSY_RETURNED: Cell<bool> = const { Cell::new(false) };
        /// `BusyTwice` が busy を返した回数（テストスレッドごと）。
        static BUSY_COUNT: Cell<usize> = const { Cell::new(0) };
        /// `wait_device_capture_idle` の呼び出し回数（テストスレッドごと）。
        static IDLE_WAITS: Cell<usize> = const { Cell::new(0) };
        /// `linear_forward_device_into_tracked` のモック挙動（イシュー #3205。テストスレッドごと）。
        /// 0 = 既定（`Unsupported`）、1 = 書き込み成功、2 = `StaleDeviceGeneration`。
        static INTO_MODE: Cell<u8> = const { Cell::new(0) };
        /// `_into` が成功した回数・確保経路（`linear_forward_device`）の呼び出し回数。
        static INTO_OK_CALLS: Cell<usize> = const { Cell::new(0) };
        static FRESH_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    impl MockDeviceOps {
        fn new() -> Self {
            Self {
                fail_after: None,
                call_count: Arc::new(AtomicUsize::new(0)),
                upload_count: Arc::new(AtomicUsize::new(0)),
                download_count: Arc::new(AtomicUsize::new(0)),
                resident_lhs_count: Arc::new(AtomicUsize::new(0)),
                resident_capable: false,
                bias_fusion_capable: false,
                graph_capable: false,
                segment_runs: Arc::new(std::sync::Mutex::new(Vec::new())),
                seen_segment_keys: Arc::new(
                    std::sync::Mutex::new(std::collections::HashSet::new()),
                ),
                chain_capable: false,
                set_token_then_succeed: false,
                download_fails: false,
                chain_captured: ChainCapturedMode::Off,
            }
        }

        fn failing_after(n: usize) -> Self {
            Self {
                fail_after: Some(n),
                call_count: Arc::new(AtomicUsize::new(0)),
                upload_count: Arc::new(AtomicUsize::new(0)),
                download_count: Arc::new(AtomicUsize::new(0)),
                resident_lhs_count: Arc::new(AtomicUsize::new(0)),
                resident_capable: false,
                bias_fusion_capable: false,
                graph_capable: false,
                segment_runs: Arc::new(std::sync::Mutex::new(Vec::new())),
                seen_segment_keys: Arc::new(
                    std::sync::Mutex::new(std::collections::HashSet::new()),
                ),
                chain_capable: false,
                set_token_then_succeed: false,
                download_fails: false,
                chain_captured: ChainCapturedMode::Off,
            }
        }

        /// CUDA Graph capture opt-in ON を模したモック（イシュー #1349）。
        /// `DeviceParamStore::step` の graph-capture 分岐（`any_resident
        /// == false` かつ `captured_segment_key` が `Some` を返す経路）を
        /// `autodiff` クレート自身の単体テストで実行可能にする。
        fn graph_capable() -> Self {
            Self {
                fail_after: None,
                call_count: Arc::new(AtomicUsize::new(0)),
                upload_count: Arc::new(AtomicUsize::new(0)),
                download_count: Arc::new(AtomicUsize::new(0)),
                resident_lhs_count: Arc::new(AtomicUsize::new(0)),
                resident_capable: false,
                bias_fusion_capable: false,
                graph_capable: true,
                segment_runs: Arc::new(std::sync::Mutex::new(Vec::new())),
                seen_segment_keys: Arc::new(
                    std::sync::Mutex::new(std::collections::HashSet::new()),
                ),
                chain_capable: false,
                set_token_then_succeed: false,
                download_fails: false,
                chain_captured: ChainCapturedMode::Off,
            }
        }

        /// 記録済みの [`SegmentRun`](fandhe_ai_tensor_core::SegmentRun) 列
        /// の共有ハンドルを複製する（`Tape::new_with_ops` へ `self` の
        /// 所有権を渡した後もテスト側から読み出せるようにする。
        /// `download_counter` と同型）。
        fn segment_runs_handle(
            &self,
        ) -> Arc<std::sync::Mutex<Vec<fandhe_ai_tensor_core::SegmentRun>>> {
            self.segment_runs.clone()
        }

        /// `gemm_fp32_strict_into` をオーバーライドし resident 経由の
        /// weight 勾配直接書き込みを有効化したモック（イシュー #1212
        /// review 指摘対応）。`DeviceParamStore::step` の
        /// `any_resident == true` 分岐（resident weight grad + host bias
        /// grad の混在マージ）を `autodiff` クレート自身の単体テストで
        /// 実行可能にする（既存の `mod tests` は本フラグ `false` の
        /// ままのため、この分岐を一度も通っていなかった）。
        fn resident_capable() -> Self {
            Self {
                fail_after: None,
                call_count: Arc::new(AtomicUsize::new(0)),
                upload_count: Arc::new(AtomicUsize::new(0)),
                download_count: Arc::new(AtomicUsize::new(0)),
                resident_lhs_count: Arc::new(AtomicUsize::new(0)),
                resident_capable: true,
                bias_fusion_capable: true,
                graph_capable: false,
                segment_runs: Arc::new(std::sync::Mutex::new(Vec::new())),
                seen_segment_keys: Arc::new(
                    std::sync::Mutex::new(std::collections::HashSet::new()),
                ),
                chain_capable: false,
                set_token_then_succeed: false,
                download_fails: false,
                chain_captured: ChainCapturedMode::Off,
            }
        }

        /// weight のみ resident 対応・bias 縮約の融合ディスパッチには
        /// 非対応（`BackendOps` 既定実装と同じ `bias_filled: false` を
        /// 常に返す）バックエンドを模す（イシュー #1566 codex-review・
        /// Cursor Bugbot 指摘の再現テスト用。CPU 等「weight は
        /// `gemm_fp32_strict_into` に対応するが bias 縮約カーネルは
        /// 持たない」構成に相当する）。
        fn resident_capable_bias_fusion_unsupported() -> Self {
            Self {
                bias_fusion_capable: false,
                ..Self::resident_capable()
            }
        }

        /// [`BackendOps::linear_forward_device`] をオーバーライドし、
        /// `DeviceParamStore::predict_device_chain` の chain 経路（イシュー
        /// #1688）を単体テストで実行可能にするモック。既存の `new()` 等は
        /// `chain_capable: false` のままのため（本コンストラクタのみ
        /// `true`）、既存テストの挙動は変わらない。
        fn chain_capable() -> Self {
            Self {
                chain_capable: true,
                ..Self::new()
            }
        }

        /// [`Self::chain_capable`] に加え、`linear_forward_device_tracked`
        /// が計算成功後に `failure_token` へ set する（決定 4 ケース 3
        /// の再現。`predict_device_chain_deferred_token_after_download_
        /// poisons_store` 用）。
        fn chain_capable_poisoning() -> Self {
            Self {
                chain_capable: true,
                set_token_then_succeed: true,
                ..Self::new()
            }
        }

        /// `linear_chain_forward_captured` を `mode` の挙動にしたモック
        /// （イシュー #2115）。`chain_capable` は `false` のままにして、
        /// 層ループ（`linear_forward_device`）へ落ちれば `Unsupported`
        /// で顕在化するようにする。
        fn chain_captured(mode: ChainCapturedMode) -> Self {
            Self {
                chain_captured: mode,
                ..Self::new()
            }
        }

        /// `download()` が常に `Err` を返すモック（決定 4 ケース 2 の
        /// 再現。`chain_capable` も `true` にして「チェーンの各ステップ
        /// 自体は成功するが最終 download が落ちる」を模す。
        /// `predict_device_chain_download_err_propagates_without_
        /// poisoning` 用）。
        fn download_failing() -> Self {
            Self {
                chain_capable: true,
                download_fails: true,
                chain_captured: ChainCapturedMode::Off,
                ..Self::new()
            }
        }

        /// [`DeviceBuffer`] 全体の中身をコピー取得する（`download()` を
        /// 経由しないため `download_count` を増やさない。`read_resident`
        /// の `DeviceBuffer` 全体版。`linear_forward_device` の入力
        /// `a`〈`DeviceBufferView` ではなく `&DeviceBuffer<f32>`〉を
        /// 読むために使う）。
        fn read_buffer(buf: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            let handle = buf
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let data = handle.data.borrow().clone();
            Tensor::new(data, buf.shape()).map_err(BackendError::ShapeMismatch)
        }

        /// カウンタの共有ハンドルを複製する（`Tape::new_with_ops` へ
        /// `self` の所有権を渡した後もテスト側から読み出せるようにする。
        /// `resident_forward_backward_has_zero_param_download` 参照）。
        fn download_counter(&self) -> std::sync::Arc<AtomicUsize> {
            self.download_count.clone()
        }

        /// [`DeviceBufferView`] が指す範囲の中身をコピー取得する
        /// （`download()` を経由しないため `download_count` を増やさない。
        /// `gemm_resident_rhs`／`gemm_resident_lhs` 専用のヘルパー。#1023
        /// 「R3」により連結バッファ内のオフセット範囲を読む形へ変更）。
        fn read_resident(view: DeviceBufferView<'_>) -> Result<Tensor<f32>, BackendError> {
            let handle = view
                .buffer()
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let data = handle.data.borrow();
            let slice = data[view.offset()..view.offset() + view.numel()].to_vec();
            Tensor::new(slice, view.shape()).map_err(BackendError::ShapeMismatch)
        }
    }

    struct MockHandle {
        data: std::cell::RefCell<Vec<f32>>,
    }

    impl std::fmt::Debug for MockHandle {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockHandle").finish_non_exhaustive()
        }
    }

    impl BufferHandle for MockHandle {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    impl MemoryOps for MockDeviceOps {
        fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
            let numel: usize = shape.iter().product();
            let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
                data: RefCell::new(vec![0.0; numel]),
            });
            Ok(DeviceBuffer::new(Device::Cpu, shape.to_vec(), handle))
        }

        fn upload(&self, tensor: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
            self.upload_count.fetch_add(1, Ordering::SeqCst);
            let data = tensor.contiguous().as_slice().unwrap_or(&[]).to_vec();
            let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
                data: RefCell::new(data),
            });
            Ok(DeviceBuffer::new(
                Device::Cpu,
                tensor.shape().to_vec(),
                handle,
            ))
        }

        fn download(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
            self.download_count.fetch_add(1, Ordering::SeqCst);
            // イシュー #1688: `predict_device_chain` の poison 契約
            // 「決定 4 ケース 2（download 自体が Err）」を再現するための
            // 分岐（`download_fails`。既定 `false` のため既存テストの
            // 挙動は変わらない）。
            if self.download_fails {
                return Err(BackendError::KernelLaunchFailed(
                    "MockDeviceOps: simulated download failure".into(),
                ));
            }
            let handle = buffer
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let data = handle.data.borrow().clone();
            Tensor::new(data, buffer.shape()).map_err(BackendError::ShapeMismatch)
        }

        /// `resident_capable == true`（イシュー #1212 review 指摘対応。
        /// `any_resident == true` 分岐の resident weight grad + host bias
        /// grad マージ）または `graph_capable == true`（イシュー #1349。
        /// CUDA Graph capture 対象区間の grad staging 書き込み。
        /// `DeviceParamStore::step` §4.5）のいずれかのときのみ
        /// オーバーライドする（本番結線の `backend-cuda::CudaMemory::
        /// upload_into` は resident 経由か graph 経路かを区別せず常に
        /// 実装済みだが、本モックは既存テストが「upload_into 非対応
        /// バックエンドでは resident マージ分岐を通らない」ことを
        /// 検証できるよう、意図的に既定 `Unsupported` のままにする）。
        fn upload_into(
            &self,
            tensor: &Tensor<f32>,
            dst: &mut DeviceBuffer<f32>,
            dst_offset: usize,
        ) -> Result<(), BackendError> {
            if !self.resident_capable && !self.graph_capable {
                return Err(BackendError::Unsupported(
                    "MockDeviceOps: resident_capable == false && graph_capable == false \
                     (default fail-safe)"
                        .into(),
                ));
            }
            let src = tensor.contiguous();
            let src_slice = src.as_slice().unwrap_or(&[]);
            let dst_handle = dst
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let mut data = dst_handle.data.borrow_mut();
            if dst_offset + src_slice.len() > data.len() {
                return Err(BackendError::InvalidArgument(
                    "MockDeviceOps::upload_into: dst_offset + numel exceeds buffer".into(),
                ));
            }
            data[dst_offset..dst_offset + src_slice.len()].copy_from_slice(src_slice);
            Ok(())
        }
    }

    impl BackendOps for MockDeviceOps {
        fn wait_device_capture_idle(
            &self,
            _timeout: std::time::Duration,
        ) -> Result<(), BackendError> {
            IDLE_WAITS.with(|c| c.set(c.get() + 1));
            match self.chain_captured {
                ChainCapturedMode::BusyAlways => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                _ => Ok(()),
            }
        }

        fn device(&self) -> Device {
            Device::Cpu
        }

        fn memory_ops(&self) -> Option<&dyn MemoryOps> {
            Some(self)
        }

        fn sgd_step_device(
            &self,
            param: &mut DeviceBuffer<f32>,
            grad: &DeviceBuffer<f32>,
            velocity: Option<&mut DeviceBuffer<f32>>,
            config: &SgdStepConfig,
        ) -> Result<(), BackendError> {
            let call_index = self.call_count.fetch_add(1, Ordering::SeqCst) + 1;
            if self.fail_after == Some(call_index) {
                return Err(BackendError::KernelLaunchFailed(
                    "MockDeviceOps: simulated sgd_step_device failure".into(),
                ));
            }
            let grad_handle = grad
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let grad_data = grad_handle.data.borrow();

            let use_momentum = config.momentum != 0.0;
            let velocity_handle = velocity
                .as_ref()
                .map(|v| {
                    v.downcast_handle::<MockHandle>()
                        .ok_or(BackendError::DeviceMismatch)
                })
                .transpose()?;

            let param_handle = param
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let mut param_data = param_handle.data.borrow_mut();
            let mut velocity_data = velocity_handle.map(|h| h.data.borrow_mut());

            for j in 0..param_data.len() {
                let p = param_data[j];
                let mut g = grad_data[j];
                if config.weight_decay != 0.0 {
                    g = config.weight_decay.mul_add(p, g);
                }
                if use_momentum {
                    let v = velocity_data.as_mut().expect("momentum enabled");
                    let prev = v[j];
                    let b = if config.is_first_step {
                        g
                    } else {
                        config.momentum.mul_add(prev, (1.0 - config.dampening) * g)
                    };
                    v[j] = b;
                    g = if config.nesterov {
                        config.momentum.mul_add(b, g)
                    } else {
                        b
                    };
                }
                param_data[j] = p - config.lr * g;
            }
            Ok(())
        }

        /// イシュー #1349: `graph_capable == false`（既定）では常に
        /// `Ok(None)`（既定実装と同じ）。`graph_capable == true` のときは
        /// バッファの参照アドレスを [`SegmentResource::addr`] として使う
        /// （ホストモックのため実デバイスポインタは持たないが、
        /// `DeviceParamStore` が同一フィールド〈`self.params`／
        /// `grad_staging.buf`〉を毎回渡す限りアドレスは安定しており、
        /// 「同じバッファなら同じキー」という契約の検証には十分）。
        fn captured_segment_key(
            &self,
            resources: &[&DeviceBuffer<f32>],
            config_key: u64,
        ) -> Result<Option<SegmentKey>, BackendError> {
            if !self.graph_capable {
                return Ok(None);
            }
            let segment_resources = resources
                .iter()
                .map(|buf| SegmentResource {
                    addr: (*buf as *const DeviceBuffer<f32>) as u64,
                    numel: buf.numel(),
                })
                .collect();
            Ok(Some(SegmentKey {
                generation: 0,
                config_key,
                resources: segment_resources,
            }))
        }

        /// イシュー #1349: 実際の GPU graph は持たないため常に区間本体
        /// （SGD 更新）を実行する（ホストモックでは capture を「省略」
        /// すると副作用〈パラメータ更新〉自体が起こらなくなってしまう
        /// ため）。`segment_runs`／`seen_segment_keys` へ「このキーを
        /// 初めて見たか」を記録することで、テスト側は
        /// `DeviceParamStore::step` が期待どおりのタイミングで新規
        /// capture・再利用を要求していることを検証できる。
        ///
        /// **replay 直前の再検証**（codex-review P0 指摘対応。
        /// `crate-cuda::ops::CudaBackendOps::run_captured_sgd_step_segment`
        /// と同じ契約をホストモックでも再現する。`param`／`grad`／
        /// `velocity` から現在のアドレス集合を再計算し `key.resources`
        /// と不一致なら区間本体を実行せず・`SegmentRun` も記録せず
        /// `InvalidArgument` を返す）。
        fn run_captured_sgd_step_segment(
            &self,
            key: SegmentKey,
            param: &mut DeviceBuffer<f32>,
            grad: &DeviceBuffer<f32>,
            velocity: Option<&mut DeviceBuffer<f32>>,
            config: &SgdStepConfig,
            token: &DispatchFailureCell,
        ) -> Result<SegmentRun, BackendError> {
            let mut shared_view: Vec<&DeviceBuffer<f32>> = vec![&*param, grad];
            if let Some(v) = velocity.as_deref() {
                shared_view.push(v);
            }
            let current_resources: Vec<SegmentResource> = shared_view
                .iter()
                .map(|buf| SegmentResource {
                    addr: (*buf as *const DeviceBuffer<f32>) as u64,
                    numel: buf.numel(),
                })
                .collect();
            drop(shared_view);
            if current_resources != key.resources {
                return Err(BackendError::InvalidArgument(
                    "MockDeviceOps::run_captured_sgd_step_segment: resources do not match \
                     key.resources"
                        .into(),
                ));
            }
            self.sgd_step_device_tracked(param, grad, velocity, config, token)?;
            let mut seen = self
                .seen_segment_keys
                .lock()
                .expect("seen_segment_keys mutex must not be poisoned");
            let run = if seen.contains(&key) {
                SegmentRun::Replayed
            } else {
                seen.insert(key);
                SegmentRun::Captured
            };
            self.segment_runs
                .lock()
                .expect("segment_runs mutex must not be poisoned")
                .push(run);
            Ok(run)
        }

        fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::matmul(a, b))
        }

        /// `chain_capable == true` のときのみ `DeviceParamStore::
        /// predict_device_chain`（イシュー #1688）の chain 経路を到達
        /// 可能にするオーバーライド。`BackendOps` 既定実装（`false`）は
        /// `Unsupported` を返し、`predict_device_chain_unsupported_
        /// backend_propagates_unsupported_without_poisoning` が検証する
        /// 「黙示のホストフォールバックへ落ちない」契約をそのまま踏襲
        /// する。
        fn linear_forward_device(
            &self,
            a: &DeviceBuffer<f32>,
            w: DeviceBufferView<'_>,
            bias: Option<DeviceBufferView<'_>>,
            act: Activation,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.chain_capable {
                return Err(BackendError::Unsupported(
                    "MockDeviceOps: chain_capable == false (default fail-safe)".into(),
                ));
            }
            FRESH_CALLS.with(|c| c.set(c.get() + 1));
            let a_tensor = Self::read_buffer(a)?;
            let w_tensor = Self::read_resident(w)?;
            let mut y = crate::eval::matmul(&a_tensor, &w_tensor);
            if let Some(b) = bias {
                y = crate::eval::add(&y, &Self::read_resident(b)?);
            }
            match act {
                Activation::None => {}
                Activation::Relu => y = crate::eval::relu(&y),
                _ => {
                    return Err(BackendError::Unsupported(
                        "MockDeviceOps::linear_forward_device: unsupported activation".into(),
                    ));
                }
            }
            let contiguous = y.contiguous();
            let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
                data: RefCell::new(contiguous.as_slice().unwrap_or(&[]).to_vec()),
            });
            Ok(DeviceBuffer::new(Device::Cpu, y.shape().to_vec(), handle))
        }

        /// イシュー #3250: `chain_capable` のモックだけがホスト行列積と同じ値を返す
        /// （upload／download を経由しないため、呼び出しをまたいだ H2D・D2H の計数で
        /// 「常駐入力の演算が H2D を起こさない」ことを確かめられる）。
        fn gemm_device(
            &self,
            a: &DeviceBuffer<f32>,
            b: &DeviceBuffer<f32>,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            if !self.chain_capable {
                return Err(BackendError::Unsupported("mock: gemm_device".into()));
            }
            let y = crate::eval::matmul(&Self::read_buffer(a)?, &Self::read_buffer(b)?);
            let contiguous = y.contiguous();
            let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
                data: RefCell::new(contiguous.as_slice().unwrap_or(&[]).to_vec()),
            });
            Ok(DeviceBuffer::new(Device::Cpu, y.shape().to_vec(), handle))
        }

        /// イシュー #3205: `INTO_MODE` に従う。1 は `linear_forward_device` と同じ計算結果を
        /// `out` の既存内容を**読まずに全置換**して書く。
        fn linear_forward_device_into_tracked(
            &self,
            a: &DeviceBuffer<f32>,
            w: DeviceBufferView<'_>,
            bias: Option<DeviceBufferView<'_>>,
            act: Activation,
            out: &mut DeviceBuffer<f32>,
            _token: &DispatchFailureCell,
        ) -> Result<(), BackendError> {
            match INTO_MODE.with(|m| m.get()) {
                1 => {
                    let a_tensor = Self::read_buffer(a)?;
                    let mut y = crate::eval::matmul(&a_tensor, &Self::read_resident(w)?);
                    if let Some(b) = bias {
                        y = crate::eval::add(&y, &Self::read_resident(b)?);
                    }
                    if act == Activation::Relu {
                        y = crate::eval::relu(&y);
                    }
                    let y = y.contiguous();
                    if out.shape() != y.shape() {
                        return Err(BackendError::InvalidArgument("mock: out shape".into()));
                    }
                    let h = out
                        .downcast_handle::<MockHandle>()
                        .ok_or(BackendError::DeviceMismatch)?;
                    *h.data.borrow_mut() = y.as_slice().unwrap_or(&[]).to_vec();
                    INTO_OK_CALLS.with(|c| c.set(c.get() + 1));
                    Ok(())
                }
                2 => Err(BackendError::StaleDeviceGeneration {
                    ordinal: 0,
                    resource_generation: 0,
                    current_generation: 1,
                }),
                _ => Err(BackendError::Unsupported("mock: into unsupported".into())),
            }
        }

        /// イシュー #2115: `chain_captured` の挙動に従う。`Success` は
        /// upload／download を一切経由せず（`upload_count`／`download_count`
        /// を増やさない）ホストで層を畳み込んだ結果を返す。
        fn linear_chain_forward_captured(
            &self,
            input: &Tensor<f32>,
            layers: &[(
                DeviceBufferView<'_>,
                Option<DeviceBufferView<'_>>,
                Activation,
            )],
        ) -> Result<Option<Tensor<f32>>, BackendError> {
            let mode = match self.chain_captured {
                ChainCapturedMode::BusyOnce if !BUSY_RETURNED.with(|b| b.replace(true)) => {
                    return Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 });
                }
                ChainCapturedMode::BusyOnce => ChainCapturedMode::Success,
                ChainCapturedMode::BusyTwice
                    if BUSY_COUNT.with(|c| {
                        let n = c.get();
                        c.set(n + 1);
                        n < 2
                    }) =>
                {
                    return Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 });
                }
                ChainCapturedMode::BusyTwice => ChainCapturedMode::Success,
                other => other,
            };
            match mode {
                ChainCapturedMode::BusyAlways => {
                    Err(BackendError::DeviceContextCaptureInProgress { ordinal: 0 })
                }
                ChainCapturedMode::BusyOnce => unreachable!("BusyOnce は上で解決済み"),
                ChainCapturedMode::BusyTwice => unreachable!("BusyTwice は上で解決済み"),
                ChainCapturedMode::Off => Ok(None),
                ChainCapturedMode::Failure => Err(BackendError::KernelLaunchFailed(
                    "MockDeviceOps: simulated chain capture failure".into(),
                )),
                ChainCapturedMode::Success => {
                    let mut y = input.clone();
                    for (w, b, act) in layers {
                        y = crate::eval::matmul(&y, &Self::read_resident(*w)?);
                        if let Some(b) = b {
                            y = crate::eval::add(&y, &Self::read_resident(*b)?);
                        }
                        if *act == Activation::Relu {
                            y = crate::eval::relu(&y);
                        }
                    }
                    Ok(Some(y.contiguous()))
                }
            }
        }

        /// `set_token_then_succeed == true` の場合、計算自体は成功させた
        /// うえで `token.set(..)` する（決定 4 ケース 3「download 後の
        /// 事後再検査で poison する」レースの再現。`predict_device_chain`
        /// はこの `token` を `download` 完了後に再検査する）。
        fn linear_forward_device_tracked(
            &self,
            a: &DeviceBuffer<f32>,
            w: DeviceBufferView<'_>,
            bias: Option<DeviceBufferView<'_>>,
            act: Activation,
            token: &DispatchFailureCell,
        ) -> Result<DeviceBuffer<f32>, BackendError> {
            let result = self.linear_forward_device(a, w, bias, act);
            if self.set_token_then_succeed && result.is_ok() {
                token.set(BackendError::KernelLaunchFailed(
                    "MockDeviceOps: simulated race — another batch's error reached this token \
                     after this call already succeeded"
                        .into(),
                ));
            }
            result
        }

        /// `resident_capable == true` のときのみ `x_t @ g` を `out` の
        /// `out_offset` へ直接書き込む（イシュー #1212 review 指摘対応。
        /// `ResidentResolver::fill_resident_weight_grad` から呼ばれ、
        /// `DeviceParamStore::step` の `any_resident == true` 分岐を
        /// 単体テストで到達可能にする）。`resident_capable == false`
        /// （既定）は `BackendOps` の既定実装と同じ `Unsupported` を
        /// 返し、既存テストの挙動（常に `any_resident == false`）を
        /// 変えない。
        fn gemm_fp32_strict_into(
            &self,
            a: &Tensor<f32>,
            b: &Tensor<f32>,
            out: &mut DeviceBuffer<f32>,
            out_offset: usize,
        ) -> Result<(), BackendError> {
            if !self.resident_capable {
                return Err(BackendError::Unsupported(
                    "MockDeviceOps: resident_capable == false (default fail-safe)".into(),
                ));
            }
            let result = crate::eval::matmul(a, b).contiguous();
            let src = result.as_slice().ok_or(BackendError::Unsupported(
                "MockDeviceOps::gemm_fp32_strict_into: non-contiguous result".into(),
            ))?;
            let out_handle = out
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let mut data = out_handle.data.borrow_mut();
            if out_offset + src.len() > data.len() {
                return Err(BackendError::InvalidArgument(
                    "MockDeviceOps::gemm_fp32_strict_into: out_offset + numel exceeds buffer"
                        .into(),
                ));
            }
            data[out_offset..out_offset + src.len()].copy_from_slice(src);
            Ok(())
        }

        /// [`Self::gemm_fp32_strict_into`] と同じ weight 書き込みに加え、
        /// `resident_capable == true` かつ `bias` が `Some` の場合は
        /// `crate::eval::reduce_bias_grad_rows`（`gemm_fp32_strict_into_
        /// with_bias_reduce_tracked` doc の縮約と同一アルゴリズム）で
        /// bias も同じ `out` へ書き込む（イシュー #1566 のテスト経路
        /// `resident_bias_shared_grad_accumulates_matches_host_only_
        /// grad_path` から到達可能にする）。
        fn gemm_fp32_strict_into_with_bias_reduce_tracked(
            &self,
            a: &Tensor<f32>,
            b: &Tensor<f32>,
            out: &mut DeviceBuffer<f32>,
            out_offset: usize,
            bias: Option<(usize, usize)>,
            _token: &DispatchFailureCell,
        ) -> Result<bool, BackendError> {
            self.gemm_fp32_strict_into(a, b, out, out_offset)?;
            if !self.bias_fusion_capable {
                // `BackendOps` の既定実装（`tensor-core::backend_ops`）と
                // 同じ契約: bias 縮約に非対応のバックエンドは weight を
                // 書いたうえで常に `Ok(false)` を返す（イシュー #1566
                // `resident_capable_bias_fusion_unsupported` 用）。
                return Ok(false);
            }
            let Some((bias_offset, n)) = bias else {
                return Ok(false);
            };
            let contribution = crate::eval::reduce_bias_grad_rows(b);
            debug_assert_eq!(contribution.len(), n);
            let out_handle = out
                .downcast_handle::<MockHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let mut data = out_handle.data.borrow_mut();
            if bias_offset + n > data.len() {
                return Err(BackendError::InvalidArgument(
                    "MockDeviceOps::gemm_fp32_strict_into_with_bias_reduce_tracked: \
                     bias_offset + n exceeds buffer"
                        .into(),
                ));
            }
            data[bias_offset..bias_offset + n].copy_from_slice(&contribution);
            Ok(true)
        }

        /// `w`（デバイス常駐）を [`MockDeviceOps::read_resident`] で直接
        /// 読み取り（`download()` を経由しないため `download_count` は
        /// 増えない。イシュー #1022 の受け入れ条件 1 を機械検証するテスト
        /// の前提）、`a @ w (+ bias)` をホスト側 `eval` で計算する。
        fn gemm_resident_rhs(
            &self,
            a: &Tensor<f32>,
            w: DeviceBufferView<'_>,
            bias: Option<DeviceBufferView<'_>>,
        ) -> Result<Tensor<f32>, BackendError> {
            let w_tensor = Self::read_resident(w)?;
            let mut y = crate::eval::matmul(a, &w_tensor);
            if let Some(bias) = bias {
                let b_tensor = Self::read_resident(bias)?;
                y = crate::eval::add(&y, &b_tensor);
            }
            Ok(y)
        }

        /// [`Self::gemm_resident_rhs`] と同じく `download()` を経由しない
        /// `w @ b` の計算（`Op::LinearResident` の VJP が `d_input` を
        /// 求めるために使う）。
        fn gemm_resident_lhs(
            &self,
            w: DeviceBufferView<'_>,
            b: &Tensor<f32>,
        ) -> Result<Tensor<f32>, BackendError> {
            self.resident_lhs_count.fetch_add(1, Ordering::SeqCst);
            let w_tensor = Self::read_resident(w)?;
            Ok(crate::eval::matmul(&w_tensor, b))
        }

        fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::add(a, b))
        }

        fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::mul(a, b))
        }

        fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::relu(a))
        }

        fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::exp(a))
        }

        fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            Ok(crate::eval::tanh(a))
        }

        fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let out_shape = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::sum(a, dim, &out_shape))
        }

        fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
            let out_shape = fandhe_ai_tensor_core::reduce_out_shape(a.shape(), dim)
                .map_err(BackendError::ShapeMismatch)?;
            Ok(crate::eval::max(a, dim, &out_shape))
        }
    }

    fn tensor(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
        Tensor::new(data, shape).unwrap()
    }

    fn simple_tape(fail_after: Option<usize>) -> Tape {
        let ops: Box<dyn BackendOps + Send> = match fail_after {
            Some(n) => Box::new(MockDeviceOps::failing_after(n)),
            None => Box::new(MockDeviceOps::new()),
        };
        Tape::new_with_ops(ops)
    }

    /// `simple_tape` と同じだが、`MockDeviceOps` の呼び出し回数カウンタ
    /// （#1023 追加）を `Tape` へ move する前に `Arc::clone` して手元に
    /// 残す。`tape.ops()` は `pub(crate)` かつ `&dyn BackendOps` を返す
    /// のみで `Any` ダウンキャスト手段を持たないため、これが呼び出し
    /// 回数をテスト側から観測する唯一の経路となる。
    fn tape_with_counters(fail_after: Option<usize>) -> (Tape, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let mock = match fail_after {
            Some(n) => MockDeviceOps::failing_after(n),
            None => MockDeviceOps::new(),
        };
        let call_count = Arc::clone(&mock.call_count);
        let upload_count = Arc::clone(&mock.upload_count);
        let ops: Box<dyn BackendOps + Send> = Box::new(mock);
        (Tape::new_with_ops(ops), call_count, upload_count)
    }

    #[test]
    fn new_uploads_params_and_sync_to_host_roundtrips() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 2.0], &[2]);
        let b = tensor(vec![0.5, -0.5], &[2]);
        let store = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.device(), Device::Cpu);

        let synced = store.sync_to_host(&tape).unwrap();
        assert_eq!(synced[0].get(&[0]).unwrap(), 1.0);
        assert_eq!(synced[1].get(&[1]).unwrap(), -0.5);
    }

    /// 互換維持版（`#[deprecated]`。イシュー #1022 P1 是正・codex-review
    /// PR #1059 指摘）: `register_resident_leaves`／`snapshot_resident_leaves`
    /// が旧シグネチャ（`Result<Vec<Var<'t>>, _>`）・旧挙動（D2H を伴う）の
    /// まま維持されており、返った `Var` へ既存の演算（`mse_loss` 等）を
    /// 直接呼べることを検証する（`ResidentLeaf` を返す新経路
    /// `register_resident_params`／`snapshot_resident_params` とは異なり、
    /// `linear_forward` を経由せず素の `Var` 演算がそのまま使えるのが
    /// 旧経路の契約）。`#[allow(deprecated)]` はテスト関数単位で付与し、
    /// 非推奨警告（`-D warnings`）を抑制する。
    #[test]
    #[allow(deprecated)]
    fn deprecated_register_and_snapshot_resident_leaves_return_usable_vars() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 2.0], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();

        let vars = store.register_resident_leaves(&tape).unwrap();
        assert_eq!(vars.len(), 1);
        // 旧経路は download 済みホスト値を持つ `Var` を返すため、
        // `ResidentLeaf` と異なりそのまま演算できる（`Op::Leaf` 経由）。
        let target = tape.var(&tensor(vec![0.0, 0.0], &[2]));
        let loss = vars[0].mse_loss(&target).unwrap();
        let grads = tape.backward(&loss).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();

        let snapshot = store.snapshot_resident_leaves(&tape).unwrap();
        assert_eq!(snapshot.len(), 1);
        assert_ne!(snapshot[0].to_tensor().get(&[0]).unwrap(), 1.0);
    }

    /// エンドツーエンド: register → forward（`linear_forward`） →
    /// backward（`DeviceParamStore::backward`） → step → sync が vanilla
    /// SGD の手計算と一致することを検証する（#1022 で `Op::LinearResident`
    /// 経路へ書き換え）。`w_init` は `[2, 2]` の 2 次元行列（`linear_forward`
    /// の `matmul` 契約に合わせる。旧テストの `[2]` 要素ごとの `mul` とは
    /// 異なる形状だが、「forward→backward→step でパラメータが変化する」
    /// という検証意図は変わらない）。
    /// `train_one_step`／`train_one_step_resident_capable_matches_host_only`
    /// 共通の本体（イシュー #1212 review 指摘対応で `tape` 引数を抽出）。
    /// `tape` の `ops`（`MockDeviceOps::resident_capable` か否か）だけが
    /// 両テスト間の差分であり、それ以外の入力（初期値・学習率・
    /// step 回数）は完全に同一にすることで「resident 経由 weight grad +
    /// host 経由 bias grad の混在マージ（`any_resident == true` 分岐）」
    /// と「全 grad host upload（`any_resident == false` 分岐。#1023 以来
    /// 無変更）」が同一の最終パラメータ値へ収束することを bit 単位で
    /// 比較できるようにする。
    fn train_one_step_on(tape: &Tape, momentum: f32) -> (Tensor<f32>, Tensor<f32>) {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let mut store = DeviceParamStore::new(tape, &[&w_init, &b_init]).unwrap();

        let leaves = store.register_resident_params(tape).unwrap();
        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));

        let pred = store
            .linear_forward(tape, &x, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(tape, &loss).unwrap();

        let mut config = SgdConfig::new(0.1);
        if momentum != 0.0 {
            config = config.with_momentum(momentum);
        }
        store.step(tape, &grads, &config).unwrap();

        let synced = store.sync_to_host(tape).unwrap();
        (synced[0].clone(), synced[1].clone())
    }

    fn train_one_step(momentum: f32) -> (Tensor<f32>, Tensor<f32>) {
        let tape = simple_tape(None);
        train_one_step_on(&tape, momentum)
    }

    #[test]
    fn full_pipeline_updates_parameters() {
        let (w, b) = train_one_step(0.0);
        // w/b は更新前から変化しているはず（勾配がゼロでない限り）。
        assert_ne!(w.get(&[0, 0]).unwrap(), 1.0);
        assert_ne!(b.get(&[0]).unwrap(), 0.5);
    }

    #[test]
    fn full_pipeline_with_momentum_updates_parameters() {
        let (w, _b) = train_one_step(0.9);
        assert_ne!(w.get(&[0, 0]).unwrap(), 1.0);
    }

    /// イシュー #1349: `DeviceParamStore::step` の CUDA Graph capture
    /// 配線を `MockDeviceOps::graph_capable()` で検証する。
    ///
    /// 3 step 実行し、`SegmentRun` の記録列が
    /// `[Captured, Captured, Replayed]` になることを確認する（1 step 目は
    /// `is_first_step == true`、2 step 目は `false` へ変わるため
    /// `config_key` が変化し新規 capture、3 step 目は 2 step 目と
    /// 同一設定のため再利用——`fold_sgd_step_config_key` が
    /// `is_first_step` を含めて畳み込む契約の裏付けでもある）。
    ///
    /// さらに、同一の入力・学習率・step 回数で `MockDeviceOps::new()`
    /// （graph 非対応・既定の毎回新規 grad アップロード経路）を通した
    /// 場合の最終パラメータ値と bit 単位で一致することを確認する
    /// （受け入れ条件 (a)「graph 経路と通常経路で損失・勾配・パラメータ
    /// が bit 同一」の GPU 非依存な配線検証。実機での GPU graph 込みの
    /// 検証は `crates/backend-cuda/tests/graph_capture_real_device.rs`・
    /// `crates/facade/tests/cuda_graph_step_bit_identity.rs` が担う）。
    #[test]
    fn graph_capture_wiring_replays_stable_key_and_matches_non_graph_path() {
        fn three_steps(tape: &Tape) -> Tensor<f32> {
            let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
            let b_init = tensor(vec![0.5, -0.5], &[2]);
            let mut store = DeviceParamStore::new(tape, &[&w_init, &b_init]).unwrap();
            let config = SgdConfig::new(0.1);
            for _ in 0..3 {
                let leaves = store.register_resident_params(tape).unwrap();
                let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
                let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
                let pred = store
                    .linear_forward(tape, &x, &leaves[0], Some(&leaves[1]))
                    .unwrap();
                let loss = pred.mse_loss(&target).unwrap();
                let grads = store.backward(tape, &loss).unwrap();
                store.step(tape, &grads, &config).unwrap();
            }
            store.sync_to_host(tape).unwrap()[0].clone()
        }

        let graph_mock = MockDeviceOps::graph_capable();
        let segment_runs = graph_mock.segment_runs_handle();
        let graph_tape = Tape::new_with_ops(Box::new(graph_mock) as Box<dyn BackendOps + Send>);
        let w_graph = three_steps(&graph_tape);

        let runs = segment_runs
            .lock()
            .expect("segment_runs mutex must not be poisoned")
            .clone();
        assert_eq!(
            runs,
            vec![
                SegmentRun::Captured,
                SegmentRun::Captured,
                SegmentRun::Replayed
            ],
            "1 step 目・is_first_step 変化直後の 2 step 目は新規 capture、\
             設定が安定した 3 step 目は再利用のはず: {runs:?}"
        );

        let plain_tape = simple_tape(None);
        let w_plain = three_steps(&plain_tape);

        assert_eq!(
            w_graph.get(&[0, 0]).unwrap().to_bits(),
            w_plain.get(&[0, 0]).unwrap().to_bits(),
            "graph capture 経路と直接実行経路は最終パラメータが bit 同一のはず"
        );
        assert_eq!(
            w_graph.get(&[1, 1]).unwrap().to_bits(),
            w_plain.get(&[1, 1]).unwrap().to_bits(),
        );
    }

    /// codex-review P1 指摘（イシュー #1349）の回帰テスト:
    /// `fold_sgd_step_config_key` は `lr`／`momentum`／`dampening` の
    /// いずれか 1 フィールドだけが異なる設定を区別できなければならない
    /// （区別できないと、古い設定で capture 済みの graph を新しい設定の
    /// まま気づかず再生してしまう。上のモジュール doc コメント参照）。
    /// 実運用で起こりうる値の格子（学習率の等比列・momentum／
    /// dampening の代表値・`nesterov`／`is_first_step` の全組合せ）に
    /// 対して `config_key` が全て相異なることを確認する（旧・単語単位
    /// XOR→乗算実装ではこの格子中に実際の衝突例が存在した）。
    #[test]
    fn fold_sgd_step_config_key_has_no_collisions_over_representative_grid() {
        let lrs = [0.001_f32, 0.01, 0.1, 0.5, 1.0];
        let momenta = [0.0_f32, 0.5, 0.9, 0.99];
        let dampenings = [0.0_f32, 0.1, 0.5];
        let weight_decays = [0.0_f32, 1e-4];

        let mut seen = std::collections::HashMap::new();
        let mut collisions = Vec::new();
        for &lr in &lrs {
            for &momentum in &momenta {
                for &dampening in &dampenings {
                    for &weight_decay in &weight_decays {
                        for &nesterov in &[false, true] {
                            for &is_first_step in &[false, true] {
                                let config = SgdStepConfig {
                                    lr,
                                    momentum,
                                    dampening,
                                    weight_decay,
                                    nesterov,
                                    is_first_step,
                                };
                                let key = fold_sgd_step_config_key(&config);
                                if let Some(prev) = seen.insert(key, config) {
                                    collisions.push((prev, config, key));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            collisions.is_empty(),
            "異なる SgdStepConfig 同士が config_key で衝突した（誤った graph              再生を招く契約違反）: {collisions:?}"
        );
    }

    /// イシュー #1212 review 指摘対応: 既存の `mod tests` は
    /// `MockDeviceOps` が `gemm_fp32_strict_into` をオーバーライドせず
    /// 既定 `Unsupported` に落ちるため `resident_grad_capability` が
    /// 常に `Some(false)` に固定され、`DeviceParamStore::step` の
    /// `any_resident == true` 分岐（resident 経由 weight grad の直接
    /// 書き込み＋host 経由 bias grad の `upload_into` 個別充填という
    /// 混在マージロジック）を一度も通っていなかった（レビュー指摘の
    /// 事実確認）。
    ///
    /// 本テストは `MockDeviceOps::resident_capable()` でこの分岐を
    /// 到達させ（1 weight + 1 bias の 2 パラメータ・2 step）、
    /// `resident_grad_capability` が実際に `Some(true)` へ倒れたこと
    /// （`any_resident == true` を経由したこと自体の証拠）を
    /// `fill_resident_weight_grad` 呼び出し経由の副作用として
    /// 間接検証したうえで、全く同一の入力・学習率・step 回数で
    /// `any_resident == false`（既定 `MockDeviceOps::new()`。#1023 以来
    /// 無変更の「毎回新規 grad バッファへ 1 回 upload」経路）を通した
    /// 場合の最終パラメータ値と **bit 単位で一致**することを検証する。
    /// 一致すれば、resident 経由 weight grad と host 経由 bias grad を
    /// 同一 `GradStaging` バッファへマージしてから SGD カーネルへ渡す
    /// という新規ロジック（`RefCell` 越しの状態共有・`backward_serial`
    /// 鮮度判定・slot インデックス整合性を含む）が、経路を分けない
    /// 素朴な実装と数値的に同じ結果を生むことの直接証拠になる。
    #[test]
    fn resident_weight_grad_merge_matches_host_only_grad_path() {
        fn two_steps(tape: &Tape) -> (Tensor<f32>, Tensor<f32>) {
            let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
            let b_init = tensor(vec![0.5, -0.5], &[2]);
            let mut store = DeviceParamStore::new(tape, &[&w_init, &b_init]).unwrap();
            let config = SgdConfig::new(0.1);

            for _ in 0..2 {
                let leaves = store.register_resident_params(tape).unwrap();
                let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
                let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
                let pred = store
                    .linear_forward(tape, &x, &leaves[0], Some(&leaves[1]))
                    .unwrap();
                let loss = pred.mse_loss(&target).unwrap();
                let grads = store.backward(tape, &loss).unwrap();
                store.step(tape, &grads, &config).unwrap();
            }

            let synced = store.sync_to_host(tape).unwrap();
            (synced[0].clone(), synced[1].clone())
        }

        // `any_resident == false` 経路（既定。比較対象の基準値）。
        let host_only_tape = simple_tape(None);
        let (host_w, host_b) = two_steps(&host_only_tape);

        // `any_resident == true` 経路（weight は resident 直接書き込み・
        // bias は host 経由で `GradStaging` へ個別充填）。
        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let (resident_w, resident_b) = two_steps(&resident_tape);

        // 退化した比較（両方とも初期値のまま）でないことをまず確認する。
        assert_ne!(resident_w.get(&[0, 0]).unwrap(), 1.0);
        assert_ne!(resident_b.get(&[0]).unwrap(), 0.5);

        assert_eq!(
            host_w.contiguous().as_slice().unwrap(),
            resident_w.contiguous().as_slice().unwrap(),
            "resident weight grad マージ経路と host-only 経路で weight の最終値が食い違う"
        );
        assert_eq!(
            host_b.contiguous().as_slice().unwrap(),
            resident_b.contiguous().as_slice().unwrap(),
            "resident weight grad マージ経路と host-only 経路で bias の最終値が食い違う"
        );
    }

    /// イシュー #3194: 全 slot が resident（bias なし）で `flat_grad` を
    /// 確保しない経路が、host-only 経路（`flat_grad` へ積む）と bit 一致する
    /// ことを検証する。混在は上のテスト、なしは比較基準側が担う。
    #[test]
    fn resident_only_weight_grad_matches_host_only_grad_path() {
        fn two_steps(tape: &Tape) -> Tensor<f32> {
            let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
            let mut store = DeviceParamStore::new(tape, &[&w_init]).unwrap();
            let config = SgdConfig::new(0.1);
            for _ in 0..2 {
                let leaves = store.register_resident_params(tape).unwrap();
                let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
                let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
                let pred = store.linear_forward(tape, &x, &leaves[0], None).unwrap();
                let loss = pred.mse_loss(&target).unwrap();
                let grads = store.backward(tape, &loss).unwrap();
                store.step(tape, &grads, &config).unwrap();
            }
            store.sync_to_host(tape).unwrap()[0].clone()
        }

        let host_w = two_steps(&simple_tape(None));
        let resident_tape = Tape::new_with_ops(
            Box::new(MockDeviceOps::resident_capable()) as Box<dyn BackendOps + Send>
        );
        let resident_w = two_steps(&resident_tape);

        assert_ne!(resident_w.get(&[0, 0]).unwrap(), 1.0, "値が動いていない");
        let bits = |t: &Tensor<f32>| -> Vec<u32> {
            t.contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        assert_eq!(bits(&host_w), bits(&resident_w));
    }

    /// イシュー #1479 の受入基準 AC-R3 相当（クレート内単体テスト版）:
    /// resident 経路（`MockDeviceOps::resident_capable`。実装は
    /// `crate::eval::matmul` 委譲のため配管検証であり、本物のカーネル
    /// parity の検証ではない）で weight を forward・backward した後、
    /// `resident_grads_to_host` の weight slot が `crate::eval::matmul`
    /// 参照実装と bit 完全一致することを検証する。
    ///
    /// **イシュー #1566 追補**: bias slot についても、
    /// `MockDeviceOps::gemm_fp32_strict_into_with_bias_reduce_tracked`
    /// （本イシューで追加した重み・bias 同時 resident 充填の mock 実装）
    /// により resident 経由で `Some` が返る（weight のみ・単回
    /// forward のため tie は発生しない「素直な fresh」ケース）ことを
    /// 検証するよう更新した（旧アサーション「bias は resident 経由で
    /// 充填されないため None のはず」は本イシュー以前の
    /// `BackendOps` 既定実装〈bias 縮約非対応〉を前提にしていたため、
    /// 実装の追加に伴い正しく更新する）。facade 経由の実 CPU カーネル版は
    /// `crates/facade/tests/device_param_store_grad_readout.rs` を参照。
    #[test]
    fn resident_grads_to_host_returns_weight_slot_and_none_for_host_slots() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape, &[&w_init, &b_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tensor(vec![2.0, 3.0], &[1, 2]);
        let x_var = tape.var(&x);
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let result = store.resident_grads_to_host(&tape, &grads).unwrap();
        assert_eq!(
            result.len(),
            2,
            "パラメータ 2 個（weight・bias）分の slot が揃うはず"
        );
        // イシュー #1566: `MockDeviceOps` が bias 縮約にも対応した
        // ため、bias slot（単回 forward・tie なしの素直な fresh
        // ケース）も resident 経由で `Some` になる。
        let bias_grad = result[1]
            .as_ref()
            .expect("bias も resident 経由で新鮮に充填されているはず（イシュー #1566）");

        let weight_grad = result[0]
            .as_ref()
            .expect("weight は resident 経由で新鮮に充填されているはず");
        let x_t = x.transpose(0, 1).unwrap().contiguous();
        // MSE loss `mean((pred - target)^2)` の d_pred は
        // `2 * (pred - target) / numel`（`grad.rs` の mse_loss VJP と
        // 同式）。weight 勾配は `x^T @ d_pred`。`pred = x @ w + bias` の
        // bias 項を含めないと weight_grad が食い違う（forward に
        // `Some(&leaves[1])`（bias）を渡しているため）。
        let pred_host_no_bias = crate::eval::matmul(&x, &w_init);
        let pred_host = {
            let raw = pred_host_no_bias.contiguous();
            let bias = b_init.contiguous();
            let bias_slice = bias.as_slice().unwrap();
            let summed: Vec<f32> = raw
                .as_slice()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, &v)| v + bias_slice[i % bias_slice.len()])
                .collect();
            Tensor::new(summed, raw.shape()).unwrap()
        };
        let numel = pred_host.shape().iter().product::<usize>() as f32;
        let d_pred: Vec<f32> = pred_host
            .contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .zip(target.value().contiguous().as_slice().unwrap().iter())
            .map(|(&p, &t)| 2.0 * (p - t) / numel)
            .collect();
        let d_pred_tensor = Tensor::new(d_pred, pred_host.shape()).unwrap();
        let expected = crate::eval::matmul(&x_t, &d_pred_tensor);
        assert_eq!(
            weight_grad.contiguous().as_slice().unwrap(),
            expected.contiguous().as_slice().unwrap(),
            "resident_grads_to_host が返す weight 勾配が eval::matmul 参照実装と食い違う"
        );
        // bias 勾配は `d_pred` の行方向和（イシュー #1566。`x` が単一行
        // `[1, 2]` のため `reduce_bias_grad_rows` は `d_pred` そのもの
        // と一致する）。
        assert_eq!(
            bias_grad.contiguous().as_slice().unwrap(),
            d_pred_tensor.contiguous().as_slice().unwrap(),
            "resident_grads_to_host が返す bias 勾配が d_pred の行和と食い違う"
        );

        // 読み出し後も `step()` が通常どおり成功すること（非破壊契約）。
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #1479: `param_grads_to_host`（統合版）が resident 経由の
    /// weight（staging から）と bias（`grads.get` フォールバック）の
    /// 両方を、host-only 経路（`model.bind` 相当の素の `Tape::backward`）
    /// と bit 完全一致で返すことを検証する（`resident_weight_grad_merge_
    /// matches_host_only_grad_path` と同型の 2 系列比較を `step()` を
    /// 経由せず `param_grads_to_host` 単体で行う）。
    #[test]
    fn param_grads_to_host_matches_host_only_path_bit_exact() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let x = tensor(vec![2.0, 3.0], &[1, 2]);
        let target = tensor(vec![10.0, 10.0], &[1, 2]);

        // resident 経路。
        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&resident_tape, &[&w_init, &b_init]).unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x_var = resident_tape.var(&x);
        let target_var = resident_tape.var(&target);
        let pred = store
            .linear_forward(&resident_tape, &x_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let loss = pred.mse_loss(&target_var).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        let unified = store.param_grads_to_host(&resident_tape, &grads).unwrap();

        // host-only 経路（素の `Tape::backward`。`grads.get` のみで
        // 全パラメータの勾配を得る参照実装）。
        let host_tape = simple_tape(None);
        let w = host_tape.var(&w_init);
        let b = host_tape.var(&b_init);
        let x_host = host_tape.var(&x);
        let target_host = host_tape.var(&target);
        let pred_host = x_host.matmul(&w).unwrap().add(&b).unwrap();
        let loss_host = pred_host.mse_loss(&target_host).unwrap();
        let host_grads = host_tape.backward(&loss_host).unwrap();
        let w_grad_host = host_grads.get(&w).unwrap().unwrap();
        let b_grad_host = host_grads.get(&b).unwrap().unwrap();

        assert_eq!(unified.len(), 2);
        assert_eq!(
            unified[0].contiguous().as_slice().unwrap(),
            w_grad_host.contiguous().as_slice().unwrap(),
            "param_grads_to_host の weight 勾配（resident 経由）が host-only 経路と食い違う"
        );
        assert_eq!(
            unified[1].contiguous().as_slice().unwrap(),
            b_grad_host.contiguous().as_slice().unwrap(),
            // イシュー #1566: `MockDeviceOps` が bias 縮約にも対応した
            // ため、本テストの bias は実際には resident 経由（staging）
            // で充填される（`grads` フォールバックではない）。本テストの
            // `x` は単一行（`[1, 2]`）のため `reduce_bias_grad_rows` は
            // 加算を経由せず直接コピーする特殊扱い（`m == 1`）が働き、
            // `reduce_to_shape`（こちらも `m == 1` は縮約をスキップし
            // コピーのみ）と値が一致する。2026-09-12 ユーザー承認 A
            // （PR #1659）により `reduce_bias_grad_rows` は `m >= 2` で
            // `f64` アキュムレータへ切り替わっており、一般には
            // `reduce_to_shape`（`f32` 逐次和）と bit 完全一致しない
            // （`crates/autodiff/src/grad.rs::reduce_bias_grad` doc・
            // `crates/facade/tests/device_param_store_grad_readout.rs::
            // param_grads_to_host_matches_host_only_path_two_layer` の
            // `m >= 2` 回帰参照）。
            "param_grads_to_host の bias 勾配（resident 経由）が host-only 経路と食い違う"
        );
    }

    /// イシュー #1479（AC-R2 の中核）: resident 未対応バックエンド
    /// （`MockDeviceOps::new()`。`gemm_fp32_strict_into` 未対応の
    /// バックエンド〈Mock・ROCm〉を模す。CUDA／Metal は #1555・#1559 で
    /// 実装済みのため該当しない）に対し、backward 後に
    /// `resident_grads_to_host` を呼ぶと panic せず
    /// `BackendError::Unsupported` を返し、`param_grads_to_host`（統合版）
    /// は `grads.get(...)` へのフォールバックのみで `Ok` を返すことを
    /// 検証する。
    #[test]
    fn resident_grads_to_host_is_unsupported_on_backend_without_gemm_into() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let tape = simple_tape(None);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x_var = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x_var, &leaves[0], None)
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let strict_err = store.resident_grads_to_host(&tape, &grads).unwrap_err();
        assert!(
            matches!(strict_err, BackendError::Unsupported(_)),
            "resident 未対応バックエンドでは Unsupported を返すはず（panic なし）: \
             {strict_err:?}"
        );

        let unified = store.param_grads_to_host(&tape, &grads).unwrap();
        assert_eq!(unified.len(), 1);
        let expected = grads
            .get(&Var::from_raw(&tape, leaves[0].node_id))
            .unwrap()
            .unwrap();
        assert_eq!(
            unified[0].contiguous().as_slice().unwrap(),
            expected.contiguous().as_slice().unwrap()
        );
    }

    /// イシュー #1943（AC-2）: resident グラフ（`DeviceParamStore`
    /// 経由。`Op::ResidentLeaf`／`Op::LinearResident` を含む）に対し
    /// `Tape::backward_create_graph` を呼ぶと、[`validate_ancestors`]
    /// （`create_graph.rs`）が `child` へ一切書き込む前に型付き
    /// `Err(AutodiffError::Backward)` で拒否することを検証する
    /// （`docs/autodiff-higher-order-grad-decision.md` §8「resident／
    /// fused 経路は非対応」契約）。`resident_grads_to_host_is_
    /// unsupported_on_backend_without_gemm_into` と同じ構成
    /// （`MockDeviceOps::new()`。resident 経路自体は
    /// `register_resident_params`／`linear_forward` で forward 済み）
    /// を使う——create_graph の拒否は resident **backward**（`Op::
    /// LinearResident` 経由の `gemm_fp32_strict_into`）の可否とは
    /// 独立に、forward グラフに `Op::ResidentLeaf`／`Op::
    /// LinearResident` が含まれる時点で発生する。
    ///
    /// 拒否後も `store.backward(&tape, &loss)`（通常の 1 階 backward）
    /// が引き続き成功する（create_graph の事前拒否が `store`／親
    /// テープの状態を破壊しない）ことも併せて確認する。
    #[test]
    fn create_graph_rejects_resident_path_with_typed_error() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let tape = simple_tape(None);
        let child =
            Tape::new_with_ops(Box::new(MockDeviceOps::new()) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x_var = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x_var, &leaves[0], None)
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();

        let err = tape.backward_create_graph(&loss, &child).unwrap_err();
        assert!(
            matches!(err, AutodiffError::Backward(_)),
            "resident グラフの create_graph は型付き Err(Backward) で拒否するはず: {err:?}"
        );
        assert!(
            child.is_empty(),
            "入口検査（validate_ancestors）は child へ一切書き込む前に拒否するはず"
        );

        // 拒否後も通常の 1 階 backward は通常どおり成功する（create_graph
        // の事前拒否が store／親テープの状態を破壊しない）。
        let grads = store.backward(&tape, &loss);
        assert!(
            grads.is_ok(),
            "create_graph 拒否後も store.backward は成功するはず: {grads:?}"
        );
    }

    /// イシュー #1479: `resident_grads_to_host`／`param_grads_to_host` は
    /// `&self`・読み出し専用であり、`pending`・`backward_serial` を
    /// 変更しない（呼び出し後も `step()` が通常どおり成功する）ことを
    /// 検証する。
    #[test]
    fn grad_readout_does_not_consume_pending_and_step_still_succeeds() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x_var = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x_var, &leaves[0], None)
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let _ = store.resident_grads_to_host(&tape, &grads).unwrap();
        let _ = store.param_grads_to_host(&tape, &grads).unwrap();
        let _ = store.resident_grads_to_host(&tape, &grads).unwrap();

        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #1479: 2 回目の backward より前の古い `Gradients` を
    /// 渡した場合、`resident_grads_to_host` は全 slot `None`（resident
    /// 経由を信頼しない fail-closed。`step_rejects_stale_gradients_from_
    /// an_earlier_backward_call_when_all_params_are_resident` と同種の
    /// 鮮度検査）を、`param_grads_to_host` は `MissingGradient` を
    /// 返すことを検証する。
    #[test]
    fn grad_readout_rejects_stale_gradients_from_an_earlier_backward() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();

        let leaves1 = store.register_resident_params(&tape).unwrap();
        let x1 = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target1 = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred1 = store.linear_forward(&tape, &x1, &leaves1[0], None).unwrap();
        let loss1 = pred1.mse_loss(&target1).unwrap();
        let stale_grads = store.backward(&tape, &loss1).unwrap();
        store
            .step(&tape, &stale_grads, &SgdConfig::new(0.1))
            .unwrap();

        let leaves2 = store.register_resident_params(&tape).unwrap();
        let x2 = tape.var(&tensor(vec![-1.0, 4.0], &[1, 2]));
        let target2 = tape.var(&tensor(vec![-4.0, 7.0], &[1, 2]));
        let pred2 = store.linear_forward(&tape, &x2, &leaves2[0], None).unwrap();
        let loss2 = pred2.mse_loss(&target2).unwrap();
        let _fresh_grads = store.backward(&tape, &loss2).unwrap();

        // `stale_grads` は 1 回目の backward・既に消費済みの pending 由来。
        let stale_result = store.resident_grads_to_host(&tape, &stale_grads).unwrap();
        assert!(
            stale_result.iter().all(Option::is_none),
            "古い backward 由来の Gradients は resident 経由を信頼してはいけない"
        );
        let stale_unified_err = store.param_grads_to_host(&tape, &stale_grads).unwrap_err();
        assert!(matches!(
            stale_unified_err,
            BackendError::MissingGradient(_)
        ));
    }

    /// イシュー #1479: `step()` が `pending` を消費した後に読み出し系
    /// API を呼ぶと `BackendError::InvalidArgument` を返すことを検証
    /// する（`step_without_pending_forward_is_rejected` と同種の契約）。
    #[test]
    fn grad_readout_after_step_is_invalid_argument() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x_var = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x_var, &leaves[0], None)
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();

        let strict_err = store.resident_grads_to_host(&tape, &grads).unwrap_err();
        assert!(matches!(strict_err, BackendError::InvalidArgument(_)));
        let unified_err = store.param_grads_to_host(&tape, &grads).unwrap_err();
        assert!(matches!(unified_err, BackendError::InvalidArgument(_)));
    }

    /// イシュー #1479: 別 `Tape`（`tape_id` 不一致）・`reset()` 後
    /// （`epoch` 不一致）はいずれも `TapeMismatch` を返すことを検証する
    /// （`step_with_mismatched_tape_is_rejected_and_pending_is_restored`
    /// ／`step_after_tape_reset_is_rejected_by_epoch_mismatch` と同種の
    /// 契約）。
    #[test]
    fn grad_readout_with_mismatched_tape_is_rejected() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let resident_ops = MockDeviceOps::resident_capable();
        let tape1 = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&tape1, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape1).unwrap();
        let x_var = tape1.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape1.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape1, &x_var, &leaves[0], None)
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape1, &loss).unwrap();

        let resident_ops2 = MockDeviceOps::resident_capable();
        let tape2 = Tape::new_with_ops(Box::new(resident_ops2) as Box<dyn BackendOps + Send>);
        let err = store.resident_grads_to_host(&tape2, &grads).unwrap_err();
        assert!(matches!(err, BackendError::TapeMismatch));
        let err2 = store.param_grads_to_host(&tape2, &grads).unwrap_err();
        assert!(matches!(err2, BackendError::TapeMismatch));
    }

    /// codex-review 指摘 P1（#1212）是正の検証: 同一 `ResidentLeaf`
    /// weight を 2 つの `linear_forward` 呼び出しで共有し、両方の出力を
    /// 1 つの loss へ合成した場合（weight tying に相当する最小
    /// 再現）、`fill_resident_weight_grad` が 2 回呼ばれても
    /// d_weight の寄与が **両方とも**加算されること（後勝ちで上書きされ
    /// ないこと）を、host-only 経路（`Var::matmul` を直接使い、同じ
    /// weight tensor を 2 回の matmul に使う素朴な参照実装。`backward::
    /// accumulate` が自然に両寄与を合算する）の最終パラメータ値との
    /// bit 完全一致で検証する。
    #[test]
    fn resident_shared_weight_grad_accumulates_matches_host_only_grad_path() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let x1 = tensor(vec![2.0, 3.0], &[1, 2]);
        let x2 = tensor(vec![-1.0, 4.0], &[1, 2]);
        let target1 = tensor(vec![10.0, 10.0], &[1, 2]);
        let target2 = tensor(vec![-4.0, 7.0], &[1, 2]);

        // resident 経路（`w_init` を 2 つの `linear_forward` 呼び出しで
        // 共有し、両方の loss を合算してから 1 回 backward／step する）。
        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&resident_tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x1_var = resident_tape.var(&x1);
        let x2_var = resident_tape.var(&x2);
        let pred1 = store
            .linear_forward(&resident_tape, &x1_var, &leaves[0], None)
            .unwrap();
        let pred2 = store
            .linear_forward(&resident_tape, &x2_var, &leaves[0], None)
            .unwrap();
        let target1_var = resident_tape.var(&target1);
        let target2_var = resident_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        store
            .step(&resident_tape, &grads, &SgdConfig::new(0.1))
            .unwrap();
        let resident_w = store.sync_to_host(&resident_tape).unwrap()[0].clone();

        // host-only 経路（`Var::matmul` を直接使い、同じ `w` Var を 2 つの
        // matmul で共有する。既存の `backward::accumulate` が両寄与を
        // 合算する参照実装）。
        let host_tape = simple_tape(None);
        let w = host_tape.var(&w_init);
        let x1_var = host_tape.var(&x1);
        let x2_var = host_tape.var(&x2);
        let pred1 = x1_var.matmul(&w).unwrap();
        let pred2 = x2_var.matmul(&w).unwrap();
        let target1_var = host_tape.var(&target1);
        let target2_var = host_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = host_tape.backward(&loss).unwrap();
        let w_grad = grads.get(&w).unwrap().unwrap().clone();
        let mut sgd = crate::optim::sgd::Sgd::new(SgdConfig::new(0.1)).unwrap();
        let host_w = sgd.step(&[&w_init], &[&w_grad]).unwrap()[0].clone();

        assert_ne!(
            host_w.get(&[0, 0]).unwrap(),
            1.0,
            "退化した比較（更新前のまま）になっていないことを確認する"
        );
        assert_eq!(
            host_w.contiguous().as_slice().unwrap(),
            resident_w.contiguous().as_slice().unwrap(),
            "同一 weight を 2 回共有した場合、resident 経由の累積と host-only の \
             `backward::accumulate` は一致するはず（後勝ち上書きバグがあれば食い違う）"
        );
    }

    /// イシュー #1566（advisor 指摘の是正確認）: **weight と bias の両方**
    /// を 2 つの `linear_forward` 呼び出しで共有した場合（`Linear` を
    /// 2 回 forward する weight tying。bias も同じ `Var` を再利用する
    /// のが通例）、resident 経由の高速経路（`gemm_fp32_strict_into_
    /// with_bias_reduce_tracked`）が weight と bias を同時に fresh 充填
    /// した後の 2 回目の呼び出し（tie）で bias 側の累積が正しく行われ、
    /// silently に 1 回目の寄与が失われないことを bit 完全一致で検証
    /// する（`fill_bias_slot_via_host_reduce` doc「なぜ bias 自身の tie
    /// 追跡が必要か」参照。この対称処理がなければ、`resident_filled_
    /// slots` が bias slot を「resident 経由で新鮮に充填済み」と
    /// 誤認したまま 2 回目の寄与（`Gradients` 側）を無視してしまう）。
    #[test]
    fn resident_bias_shared_grad_accumulates_matches_host_only_grad_path() {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let x1 = tensor(vec![2.0, 3.0], &[1, 2]);
        let x2 = tensor(vec![-1.0, 4.0], &[1, 2]);
        let target1 = tensor(vec![10.0, 10.0], &[1, 2]);
        let target2 = tensor(vec![-4.0, 7.0], &[1, 2]);

        // resident 経路: `w_init`／`b_init` の両方を 2 つの
        // `linear_forward` 呼び出しで共有する。
        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&resident_tape, &[&w_init, &b_init]).unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x1_var = resident_tape.var(&x1);
        let x2_var = resident_tape.var(&x2);
        let pred1 = store
            .linear_forward(&resident_tape, &x1_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let pred2 = store
            .linear_forward(&resident_tape, &x2_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let target1_var = resident_tape.var(&target1);
        let target2_var = resident_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        store
            .step(&resident_tape, &grads, &SgdConfig::new(0.1))
            .unwrap();
        let resident_params = store.sync_to_host(&resident_tape).unwrap();
        let resident_w = resident_params[0].clone();
        let resident_b = resident_params[1].clone();

        // host-only 経路（同じ `w`／`b` Var を 2 回共有する参照実装）。
        let host_tape = simple_tape(None);
        let w = host_tape.var(&w_init);
        let b = host_tape.var(&b_init);
        let x1_var = host_tape.var(&x1);
        let x2_var = host_tape.var(&x2);
        let pred1 = x1_var.matmul(&w).unwrap().add(&b).unwrap();
        let pred2 = x2_var.matmul(&w).unwrap().add(&b).unwrap();
        let target1_var = host_tape.var(&target1);
        let target2_var = host_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = host_tape.backward(&loss).unwrap();
        let w_grad = grads.get(&w).unwrap().unwrap().clone();
        let b_grad = grads.get(&b).unwrap().unwrap().clone();
        let mut sgd = crate::optim::sgd::Sgd::new(SgdConfig::new(0.1)).unwrap();
        let host_updated = sgd.step(&[&w_init, &b_init], &[&w_grad, &b_grad]).unwrap();
        let host_w = host_updated[0].clone();
        let host_b = host_updated[1].clone();

        assert_ne!(
            host_b.get(&[0]).unwrap(),
            0.5,
            "退化した比較（更新前のまま）になっていないことを確認する"
        );
        assert_eq!(
            host_w.contiguous().as_slice().unwrap(),
            resident_w.contiguous().as_slice().unwrap(),
            "weight の累積は既存の resident_shared_weight_grad_accumulates_... と同型で \
             一致するはず"
        );
        assert_eq!(
            host_b.contiguous().as_slice().unwrap(),
            resident_b.contiguous().as_slice().unwrap(),
            "同一 bias を 2 回共有した場合、resident 経由の累積（1 回目 fresh・2 回目 \
             tie 累積）と host-only の `backward::accumulate` は一致するはず。bias 自身の \
             tie 追跡がなければ 1 回目の寄与が silently に失われ、この比較は不一致になる"
        );
    }

    /// codex-review・Cursor Bugbot 指摘の直接再現・是正確認（PR #1659）:
    /// weight は resident 対応だが bias 縮約の融合ディスパッチには
    /// 非対応（`resident_capable_bias_fusion_unsupported`。CPU 等
    /// 「weight のみ resident 対応」バックエンドを模す）場合、同一
    /// weight／bias を 2 つの `linear_forward` 呼び出しで共有する
    /// weight tying でも、1 回目（fresh）の bias 寄与が 2 回目
    /// （tie）の `fill_resident_weight_grad` 呼び出しによって silently
    /// に上書き・消失しないことを bit 完全一致で検証する。
    ///
    /// 修正前は、weight の tie 分岐が無条件に
    /// `fill_bias_slot_via_host_reduce` を呼び bias slot を「resident
    /// 経由で充填済み」にしてしまうため、1 回目の寄与（このバックエンド
    /// では bias 融合非対応のため通常の `Gradients` 経由で積まれる）が
    /// `step()` から見えなくなっていた（`fill_bias_slot_via_host_reduce`
    /// doc「呼び出し元契約」参照）。
    #[test]
    fn fill_resident_weight_grad_tie_does_not_drop_first_bias_contribution_when_bias_fusion_unsupported()
     {
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let x1 = tensor(vec![2.0, 3.0], &[1, 2]);
        let x2 = tensor(vec![-1.0, 4.0], &[1, 2]);
        let target1 = tensor(vec![10.0, 10.0], &[1, 2]);
        let target2 = tensor(vec![-4.0, 7.0], &[1, 2]);

        // resident 経路: weight のみ resident 対応・bias 縮約は非対応の
        // バックエンドで、同一 weight／bias を 2 回共有する。
        let resident_ops = MockDeviceOps::resident_capable_bias_fusion_unsupported();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store = DeviceParamStore::new(&resident_tape, &[&w_init, &b_init]).unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x1_var = resident_tape.var(&x1);
        let x2_var = resident_tape.var(&x2);
        let pred1 = store
            .linear_forward(&resident_tape, &x1_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let pred2 = store
            .linear_forward(&resident_tape, &x2_var, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let target1_var = resident_tape.var(&target1);
        let target2_var = resident_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        store
            .step(&resident_tape, &grads, &SgdConfig::new(0.1))
            .unwrap();
        let resident_params = store.sync_to_host(&resident_tape).unwrap();
        let resident_w = resident_params[0].clone();
        let resident_b = resident_params[1].clone();

        // host-only 経路（同じ `w`／`b` Var を 2 回共有する参照実装。
        // 通常の `backward::accumulate` が 2 回分の寄与を合算する）。
        let host_tape = simple_tape(None);
        let w = host_tape.var(&w_init);
        let b = host_tape.var(&b_init);
        let x1_var = host_tape.var(&x1);
        let x2_var = host_tape.var(&x2);
        let pred1 = x1_var.matmul(&w).unwrap().add(&b).unwrap();
        let pred2 = x2_var.matmul(&w).unwrap().add(&b).unwrap();
        let target1_var = host_tape.var(&target1);
        let target2_var = host_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = host_tape.backward(&loss).unwrap();
        let w_grad = grads.get(&w).unwrap().unwrap().clone();
        let b_grad = grads.get(&b).unwrap().unwrap().clone();
        let mut sgd = crate::optim::sgd::Sgd::new(SgdConfig::new(0.1)).unwrap();
        let host_updated = sgd.step(&[&w_init, &b_init], &[&w_grad, &b_grad]).unwrap();
        let host_w = host_updated[0].clone();
        let host_b = host_updated[1].clone();

        assert_ne!(
            host_b.get(&[0]).unwrap(),
            0.5,
            "退化した比較（更新前のまま）になっていないことを確認する"
        );
        assert_eq!(
            host_w.contiguous().as_slice().unwrap(),
            resident_w.contiguous().as_slice().unwrap(),
            "weight は resident 経由の累積と host-only の `backward::accumulate` が \
             一致するはず"
        );
        assert_eq!(
            host_b.contiguous().as_slice().unwrap(),
            resident_b.contiguous().as_slice().unwrap(),
            "bias 縮約が非対応のバックエンドでは、1 回目（fresh）・2 回目（tie）とも \
             `bias_filled: false` のまま通常の `Gradients` 経由で累積されるはず。是正前は \
             tie 分岐が無条件に resident staging へ書き込み 1 回目の寄与を silently に \
             上書きしていたため、この比較は不一致になっていた"
        );
    }

    /// PR #1566 レビュー指摘（High）の直接再現・是正確認: **異なる 2 つの
    /// weight**（別々の slot）が**同一の bias `ResidentLeaf`**（同一
    /// `NodeId`）を共有する場合、両方の weight がいずれも自身の slot
    /// では初回（fresh）呼び出しとなり、`fill_resident_weight_grad` の
    /// 「weight フレッシュ」分岐（融合ディスパッチで weight・bias を
    /// 同時に書き込む経路）を通る。逆順走査で weight2（2 番目に
    /// `linear_forward` した方）が先に処理され bias slot を fresh 充填
    /// した後、weight1 の処理でも同じ bias slot が対象になる——bias
    /// slot 側の既充填検査がなければ 1 つ目（weight2 由来）の寄与が
    /// 検査なしに上書きされ、host-only 参照実装（`Gradients::
    /// accumulate` が `NodeId` キーで正しく加算する）と食い違う。
    /// 本テストは bit 完全一致でこれが起きないことを検証する。
    #[test]
    fn resident_bias_shared_by_two_different_weights_accumulates_matches_host_only_grad_path() {
        let w1_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let w2_init = tensor(vec![2.0, 0.0, 0.0, 3.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let x1 = tensor(vec![2.0, 3.0], &[1, 2]);
        let x2 = tensor(vec![-1.0, 4.0], &[1, 2]);
        let target1 = tensor(vec![10.0, 10.0], &[1, 2]);
        let target2 = tensor(vec![-4.0, 7.0], &[1, 2]);

        // resident 経路: w1・w2 は別々の slot、bias は同一 slot（同一
        // `ResidentLeaf`）を 2 つの `linear_forward` 呼び出しで共有する。
        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store =
            DeviceParamStore::new(&resident_tape, &[&w1_init, &w2_init, &b_init]).unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x1_var = resident_tape.var(&x1);
        let x2_var = resident_tape.var(&x2);
        let pred1 = store
            .linear_forward(&resident_tape, &x1_var, &leaves[0], Some(&leaves[2]))
            .unwrap();
        let pred2 = store
            .linear_forward(&resident_tape, &x2_var, &leaves[1], Some(&leaves[2]))
            .unwrap();
        let target1_var = resident_tape.var(&target1);
        let target2_var = resident_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        store
            .step(&resident_tape, &grads, &SgdConfig::new(0.1))
            .unwrap();
        let resident_params = store.sync_to_host(&resident_tape).unwrap();
        let resident_w1 = resident_params[0].clone();
        let resident_w2 = resident_params[1].clone();
        let resident_b = resident_params[2].clone();

        // host-only 経路（同じ `b` Var を 2 つの異なる weight（`w1`・
        // `w2`）の forward で共有する参照実装。`backward::accumulate`
        // が `NodeId` キーのハッシュマップで正しく合算する）。
        let host_tape = simple_tape(None);
        let w1 = host_tape.var(&w1_init);
        let w2 = host_tape.var(&w2_init);
        let b = host_tape.var(&b_init);
        let x1_var = host_tape.var(&x1);
        let x2_var = host_tape.var(&x2);
        let pred1 = x1_var.matmul(&w1).unwrap().add(&b).unwrap();
        let pred2 = x2_var.matmul(&w2).unwrap().add(&b).unwrap();
        let target1_var = host_tape.var(&target1);
        let target2_var = host_tape.var(&target2);
        let loss1 = pred1.mse_loss(&target1_var).unwrap();
        let loss2 = pred2.mse_loss(&target2_var).unwrap();
        let loss = loss1.add(&loss2).unwrap();
        let grads = host_tape.backward(&loss).unwrap();
        let w1_grad = grads.get(&w1).unwrap().unwrap().clone();
        let w2_grad = grads.get(&w2).unwrap().unwrap().clone();
        let b_grad = grads.get(&b).unwrap().unwrap().clone();
        let mut sgd = crate::optim::sgd::Sgd::new(SgdConfig::new(0.1)).unwrap();
        let host_updated = sgd
            .step(
                &[&w1_init, &w2_init, &b_init],
                &[&w1_grad, &w2_grad, &b_grad],
            )
            .unwrap();
        let host_w1 = host_updated[0].clone();
        let host_w2 = host_updated[1].clone();
        let host_b = host_updated[2].clone();

        assert_ne!(
            host_b.get(&[0]).unwrap(),
            0.5,
            "退化した比較（更新前のまま）になっていないことを確認する"
        );
        assert_eq!(
            host_w1.contiguous().as_slice().unwrap(),
            resident_w1.contiguous().as_slice().unwrap(),
            "weight1 は自身の slot でのみ寄与を受けるため常に一致するはず"
        );
        assert_eq!(
            host_w2.contiguous().as_slice().unwrap(),
            resident_w2.contiguous().as_slice().unwrap(),
            "weight2 は自身の slot でのみ寄与を受けるため常に一致するはず"
        );
        assert_eq!(
            host_b.contiguous().as_slice().unwrap(),
            resident_b.contiguous().as_slice().unwrap(),
            "異なる 2 つの weight が同一 bias を共有する場合、resident 経由の bias 累積は \
             host-only の `Gradients::accumulate` と一致するはず。bias slot の既充填検査が \
             なければ後から処理された weight 側の寄与だけが残り、この比較は不一致になる"
        );
    }

    /// codex-review 指摘 P1（PR #1659）の直接再現: `(w1,b1)→(w1,b2)→
    /// (w2,b2)` の順で `Op::LinearResident` を backward 処理すると
    /// （weight は非 tie・bias のみ tie というケース）、2 番目の呼び出し
    /// （weight1 の tie 分岐・bias2 未充填）は bias2 の寄与をホスト
    /// `Gradients` へ返すが、3 番目の呼び出し（weight2 の fresh 分岐・
    /// bias2 未充填）が同じ bias2 slot を「初回」と誤認して融合
    /// ディスパッチで resident 側へ上書きすると、2 番目の寄与が
    /// `step()` から見えなくなる（`GradStaging::bias_host_routed`
    /// doc 参照）。
    ///
    /// backward はテープの逆順（最後に forward したノードから）走査
    /// されるため、forward 順を C（w2,b2）→ B（w1,b2）→ A（w1,b1）に
    /// することで、backward 処理順を A（w1,b1）→ B（w1,b2）→
    /// C（w2,b2）にしている。
    #[test]
    fn resident_bias_tie_across_non_tied_weights_does_not_drop_middle_contribution() {
        let w1_init = tensor(vec![1.0, 0.5, -0.5, 1.0], &[2, 2]);
        let w2_init = tensor(vec![2.0, -1.0, 0.5, 3.0], &[2, 2]);
        let b1_init = tensor(vec![0.5, -0.5], &[2]);
        let b2_init = tensor(vec![-1.0, 2.0], &[2]);
        let x_a = tensor(vec![2.0, 3.0], &[1, 2]);
        let x_b = tensor(vec![1.0, -2.0], &[1, 2]);
        let x_c = tensor(vec![-1.0, 4.0], &[1, 2]);
        let target_a = tensor(vec![10.0, 10.0], &[1, 2]);
        let target_b = tensor(vec![-4.0, 7.0], &[1, 2]);
        let target_c = tensor(vec![3.0, -6.0], &[1, 2]);

        let resident_ops = MockDeviceOps::resident_capable();
        let resident_tape =
            Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let mut store =
            DeviceParamStore::new(&resident_tape, &[&w1_init, &w2_init, &b1_init, &b2_init])
                .unwrap();
        let leaves = store.register_resident_params(&resident_tape).unwrap();
        let x_c_var = resident_tape.var(&x_c);
        let x_b_var = resident_tape.var(&x_b);
        let x_a_var = resident_tape.var(&x_a);
        // forward 順: C → B → A（backward は逆順で A → B → C）。
        let pred_c = store
            .linear_forward(&resident_tape, &x_c_var, &leaves[1], Some(&leaves[3]))
            .unwrap();
        let pred_b = store
            .linear_forward(&resident_tape, &x_b_var, &leaves[0], Some(&leaves[3]))
            .unwrap();
        let pred_a = store
            .linear_forward(&resident_tape, &x_a_var, &leaves[0], Some(&leaves[2]))
            .unwrap();
        let target_c_var = resident_tape.var(&target_c);
        let target_b_var = resident_tape.var(&target_b);
        let target_a_var = resident_tape.var(&target_a);
        let loss_c = pred_c.mse_loss(&target_c_var).unwrap();
        let loss_b = pred_b.mse_loss(&target_b_var).unwrap();
        let loss_a = pred_a.mse_loss(&target_a_var).unwrap();
        let loss = loss_a.add(&loss_b).unwrap().add(&loss_c).unwrap();
        let grads = store.backward(&resident_tape, &loss).unwrap();
        store
            .step(&resident_tape, &grads, &SgdConfig::new(0.1))
            .unwrap();
        let resident_params = store.sync_to_host(&resident_tape).unwrap();
        let resident_w1 = resident_params[0].clone();
        let resident_w2 = resident_params[1].clone();
        let resident_b1 = resident_params[2].clone();
        let resident_b2 = resident_params[3].clone();

        let host_tape = simple_tape(None);
        let w1 = host_tape.var(&w1_init);
        let w2 = host_tape.var(&w2_init);
        let b1 = host_tape.var(&b1_init);
        let b2 = host_tape.var(&b2_init);
        let x_c_var = host_tape.var(&x_c);
        let x_b_var = host_tape.var(&x_b);
        let x_a_var = host_tape.var(&x_a);
        let pred_c = x_c_var.matmul(&w2).unwrap().add(&b2).unwrap();
        let pred_b = x_b_var.matmul(&w1).unwrap().add(&b2).unwrap();
        let pred_a = x_a_var.matmul(&w1).unwrap().add(&b1).unwrap();
        let target_c_var = host_tape.var(&target_c);
        let target_b_var = host_tape.var(&target_b);
        let target_a_var = host_tape.var(&target_a);
        let loss_c = pred_c.mse_loss(&target_c_var).unwrap();
        let loss_b = pred_b.mse_loss(&target_b_var).unwrap();
        let loss_a = pred_a.mse_loss(&target_a_var).unwrap();
        let loss = loss_a.add(&loss_b).unwrap().add(&loss_c).unwrap();
        let grads = host_tape.backward(&loss).unwrap();
        let w1_grad = grads.get(&w1).unwrap().unwrap().clone();
        let w2_grad = grads.get(&w2).unwrap().unwrap().clone();
        let b1_grad = grads.get(&b1).unwrap().unwrap().clone();
        let b2_grad = grads.get(&b2).unwrap().unwrap().clone();
        let mut sgd = crate::optim::sgd::Sgd::new(SgdConfig::new(0.1)).unwrap();
        let host_updated = sgd
            .step(
                &[&w1_init, &w2_init, &b1_init, &b2_init],
                &[&w1_grad, &w2_grad, &b1_grad, &b2_grad],
            )
            .unwrap();
        let host_w1 = host_updated[0].clone();
        let host_w2 = host_updated[1].clone();
        let host_b1 = host_updated[2].clone();
        let host_b2 = host_updated[3].clone();

        assert_ne!(
            host_b2.get(&[0]).unwrap(),
            b2_init.get(&[0]).unwrap(),
            "退化した比較（更新前のまま）になっていないことを確認する"
        );
        assert_eq!(
            host_w1.contiguous().as_slice().unwrap(),
            resident_w1.contiguous().as_slice().unwrap(),
            "w1 は自身が寄与する slot でのみ更新されるはず"
        );
        assert_eq!(
            host_w2.contiguous().as_slice().unwrap(),
            resident_w2.contiguous().as_slice().unwrap(),
            "w2 は自身が寄与する slot でのみ更新されるはず"
        );
        assert_eq!(
            host_b1.contiguous().as_slice().unwrap(),
            resident_b1.contiguous().as_slice().unwrap(),
            "b1 は A のみが使うため常に一致するはず"
        );
        assert_eq!(
            host_b2.contiguous().as_slice().unwrap(),
            resident_b2.contiguous().as_slice().unwrap(),
            "b2 は B（weight tie・bias 未充填でホスト route）と C（別 weight の fresh・bias \
             未充填で融合 dispatch）の両方から寄与を受ける。`bias_host_routed` による \
             追跡がなければ B の寄与が C の resident 上書きで失われ、この比較は不一致になる"
        );
    }

    /// codex-review 指摘 P0（#1212）是正の検証: 全パラメータが resident
    /// 化されたストア（bias なし）に対し、**古い backward 呼び出し**
    /// （`backward_serial` が現在の staging より 1 つ前）で得た
    /// `Gradients` を `step()` に渡すと、resident 経由の鮮度検査
    /// （フィンガープリント不一致）により resident 経由の slot を
    /// 信頼せず通常の `grads.get(var)` 経路へ倒れ、`MissingGradient` で
    /// fail-closed に拒否されることを検証する（全 slot が resident の
    /// ため `grads.get()` が一度も呼ばれず検査が完全にスキップされて
    /// いた旧実装の抜け穴の直接再現）。
    #[test]
    fn step_rejects_stale_gradients_from_an_earlier_backward_call_when_all_params_are_resident() {
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();

        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();

        let target1 = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss1 = pred.mse_loss(&target1).unwrap();
        // backward_serial = 1。resident staging へ書き込む。
        let grads1 = store.backward(&tape, &loss1).unwrap();

        let target2 = tape.var(&tensor(vec![-4.0, 7.0], &[1, 2]));
        let loss2 = pred.mse_loss(&target2).unwrap();
        // backward_serial = 2。resident staging を別の値で上書きする
        // （`grads1` はこの時点の staging の値とはもう対応しない）。
        let _grads2 = store.backward(&tape, &loss2).unwrap();

        let err = store
            .step(&tape, &grads1, &SgdConfig::new(0.1))
            .unwrap_err();
        assert!(
            matches!(err, BackendError::MissingGradient(_)),
            "古い backward 呼び出しの Gradients は MissingGradient で拒否されるべき: {err:?}"
        );
    }

    /// codex-review 追加指摘（PR #1224・イシュー #1212）是正の検証:
    /// `(store_id, backward_serial)` のみのフィンガープリントでは
    /// 検出できなかった手順を再現する——全パラメータが resident 化
    /// されたストア（bias なし）で「① backward → step を完了する →
    /// ② `register_resident_params` で新しい葉を再登録する（**backward
    /// は呼ばない**）→ ③ ①で得た古い `Gradients` を再び `step` に渡す」
    /// という順序では、`backward_serial` は①以降変化しないため
    /// `GradStaging::filled` の残留値と偶然一致し続け、`pending.
    /// generation` を検査に含めなければ古い勾配で②の新しい葉が誤って
    /// 更新されてしまう（`resident_backward_fingerprint` doc・`step`
    /// の `grads_match_current_backward` 算出コメント参照）。
    #[test]
    fn step_rejects_stale_gradients_reused_after_new_pending_registration_without_backward() {
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();

        // ① 1 回目の forward → backward → step を完了させる。
        let leaves1 = store.register_resident_params(&tape).unwrap();
        let x1 = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred1 = store.linear_forward(&tape, &x1, &leaves1[0], None).unwrap();
        let target1 = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss1 = pred1.mse_loss(&target1).unwrap();
        let stale_grads = store.backward(&tape, &loss1).unwrap();
        store
            .step(&tape, &stale_grads, &SgdConfig::new(0.1))
            .unwrap();

        // ② `pending` が消費済み（`None`）の状態から、backward を挟まず
        // 新しい葉を再登録する（`pending.generation` だけが進む。
        // `backward_serial` は不変のまま）。
        let leaves2 = store.register_resident_params(&tape).unwrap();
        let x2 = tape.var(&tensor(vec![-1.0, 4.0], &[1, 2]));
        let _pred2 = store.linear_forward(&tape, &x2, &leaves2[0], None).unwrap();

        // ③ backward を一切呼ばずに、①の古い `Gradients` を②の pending
        // に対して `step` する。`backward_serial` は①のときと同じ値の
        // ままだが、pending の世代が食い違うため fail-closed に拒否
        // されるべき（`MissingGradient`。resident 経由の slot を信頼
        // せず `grads.get(var)` へフォールバックし、②の葉に対応する
        // 寄与が①の `Gradients` に存在しないため）。
        let err = store
            .step(&tape, &stale_grads, &SgdConfig::new(0.1))
            .unwrap_err();
        assert!(
            matches!(err, BackendError::MissingGradient(_)),
            "新しい pending 登録を挟んだ後に古い Gradients を渡すと MissingGradient で \
             拒否されるべき（pending 世代フィンガープリント検査の直接検証）: {err:?}"
        );
    }

    /// codex-review 指摘 P0（PR #1224・イシュー #1212 追加是正）の検証:
    /// レビューが指摘した具体的な迂回手順を直接再現する——「① `Tape A`
    /// に `register_resident_params` する（`pending` は `Tape A` を
    /// 指す） → ② 別の `Tape B` に `snapshot_resident_params` する
    /// （`pending` は変化しない） → ③ `Tape B` の葉で forward→backward
    /// する（resident staging を書き込む。`(store_id, backward_serial,
    /// pending.generation)` は `pending`〈①のまま〉から導出されるため
    /// `Tape B` 由来であることを検出しない） → ④ `step(Tape A, Tape B
    /// 由来の grads)` を呼ぶ」。旧実装ではストア単位のフィンガープリント
    /// のみを検査しており、実際に微分した葉（`Tape B` のノード）が
    /// `pending.node_ids`（`Tape A` のノード）と異なることを検証して
    /// いなかったため、この手順で `step` が誤って成功していた
    /// （`GradStaging::filled`／[`ResidentFill`] doc・`ResidentResolver::
    /// fill_resident_weight_grad` doc 参照）。
    #[test]
    fn step_rejects_grads_from_a_different_tapes_snapshot_leaf() {
        let resident_ops = MockDeviceOps::resident_capable();
        let tape_a = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape_a, &[&w_init]).unwrap();

        // ① Tape A に register_resident_params（pending は Tape A を指す）。
        let _leaves_a = store.register_resident_params(&tape_a).unwrap();

        // ② 別の Tape B に snapshot_resident_params（pending は不変）。
        let resident_ops_b = MockDeviceOps::resident_capable();
        let tape_b = Tape::new_with_ops(Box::new(resident_ops_b) as Box<dyn BackendOps + Send>);
        let leaves_b = store.snapshot_resident_params(&tape_b).unwrap();

        // ③ Tape B の葉で forward → backward する。
        let x_b = tape_b.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred_b = store
            .linear_forward(&tape_b, &x_b, &leaves_b[0], None)
            .unwrap();
        let target_b = tape_b.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss_b = pred_b.mse_loss(&target_b).unwrap();
        let grads_from_tape_b = store.backward(&tape_b, &loss_b).unwrap();

        // ④ Tape A（＝現在の pending）に対して Tape B 由来の grads を
        // 渡す。resident 経由の slot は同一性検査（`tape_id` 不一致）で
        // 信頼されず通常の `grads.get(var)` 経路へ落ちるが、`var`
        // （Tape A のノード）と `grads`（Tape B の backward 結果）が
        // 別テープのため、`Gradients::get` 自身のクロステープ検査が
        // 先に `TapeMismatch` で fail-closed に拒否する（`grads.get`
        // 呼び出し箇所の `.map_err(|_| BackendError::TapeMismatch)`）。
        let err = store
            .step(&tape_a, &grads_from_tape_b, &SgdConfig::new(0.1))
            .unwrap_err();
        assert!(
            matches!(err, BackendError::TapeMismatch),
            "別テープの snapshot 由来の grads は TapeMismatch で拒否されるべき: {err:?}"
        );
    }

    /// codex-review 指摘 P0（PR #1224・イシュー #1212 追加是正）の検証:
    /// 上記と同じテープ内でも、`pending` の登録（`register_resident_
    /// params`）とは別の `snapshot_resident_params` 呼び出しの葉を使うと
    /// `NodeId` が異なる（`tape_id`／`epoch`／`(store_id, backward_serial,
    /// generation)` はすべて一致してしまう）ことを検証する。
    #[test]
    fn step_rejects_grads_from_a_different_snapshot_leaf_on_the_same_tape() {
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();

        // pending の登録（Tape・epoch・generation はこちらを指す）。
        let _leaves = store.register_resident_params(&tape).unwrap();

        // 同じテープ上の別 snapshot 呼び出し（別 NodeId の葉を発行する。
        // pending は変化しない）。
        let snapshot_leaves = store.snapshot_resident_params(&tape).unwrap();

        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x, &snapshot_leaves[0], None)
            .unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss = pred.mse_loss(&target).unwrap();
        let grads_from_snapshot = store.backward(&tape, &loss).unwrap();

        let err = store
            .step(&tape, &grads_from_snapshot, &SgdConfig::new(0.1))
            .unwrap_err();
        assert!(
            matches!(err, BackendError::MissingGradient(_)),
            "同一テープでも別 snapshot 由来の grads は MissingGradient で拒否されるべき: \
             {err:?}"
        );
    }

    /// codex-review 指摘 P0（PR #1224・イシュー #1212 追加是正・
    /// `fill_resident_weight_grad` の累積判定）の直接再現: レビューが
    /// 指摘した具体的な迂回手順——「同一 tape 上で
    /// `snapshot_resident_params` の葉による forward を先に、
    /// `register_resident_params` の葉による forward を後に記録し、
    /// 両方の loss を合算して 1 回 backward する」。
    ///
    /// backward はテープの逆順（LIFO）に走査するため、先に
    /// `register` 側 `Op::LinearResident` の VJP が実行され slot へ
    /// [`ResidentFill`] を書き込み、その後 `snapshot` 側の VJP が
    /// 同じ slot へ到達する。両者は `store_id`／slot が同じでも
    /// `NodeId` が異なる別々の `Op::ResidentLeaf` 由来であり、
    /// 「同一 backward 走査内で同じ slot への 2 回目の寄与」を
    /// 無条件に加算する旧実装では、由来の異なる寄与が誤って合算され
    /// （かつ `filled[slot]` は最初の書き込み時点の `ResidentFill` の
    /// ままのため）、`step()` の同一性検査もすり抜けてしまっていた。
    /// 修正後は `fill_resident_weight_grad` が由来（`tape_id`／
    /// `epoch`／`node_id`）の不一致を検出し、`backward` 自体が
    /// `Err` で fail-closed に拒否することを検証する。
    #[test]
    fn fill_resident_weight_grad_rejects_merge_across_different_leaves_in_the_same_backward() {
        let resident_ops = MockDeviceOps::resident_capable();
        let tape = Tape::new_with_ops(Box::new(resident_ops) as Box<dyn BackendOps + Send>);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();

        // ① 別 snapshot 呼び出しの葉（`register` とは別の NodeId）で
        // 先に forward を記録する。
        let snapshot_leaves = store.snapshot_resident_params(&tape).unwrap();
        let x_snapshot = tape.var(&tensor(vec![-1.0, 4.0], &[1, 2]));
        let pred_snapshot = store
            .linear_forward(&tape, &x_snapshot, &snapshot_leaves[0], None)
            .unwrap();
        let target_snapshot = tape.var(&tensor(vec![-4.0, 7.0], &[1, 2]));
        let loss_snapshot = pred_snapshot.mse_loss(&target_snapshot).unwrap();

        // ② pending を張る register 呼び出しの葉で後に forward を記録
        // する（同じ slot 0 を指すが NodeId は snapshot 側と異なる）。
        let leaves = store.register_resident_params(&tape).unwrap();
        let x_registered = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred_registered = store
            .linear_forward(&tape, &x_registered, &leaves[0], None)
            .unwrap();
        let target_registered = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss_registered = pred_registered.mse_loss(&target_registered).unwrap();

        // ③ 両方の loss を合算して 1 回だけ backward する（逆順走査で
        // register 側 VJP → snapshot 側 VJP の順に slot 0 へ到達する）。
        let loss = loss_snapshot.add(&loss_registered).unwrap();
        let err = store.backward(&tape, &loss).unwrap_err();
        assert!(
            matches!(err, AutodiffError::InvalidArgument(_)),
            "由来の異なる葉の寄与を同一 slot へ加算しようとした場合、backward は \
             fail-closed に InvalidArgument で拒否されるべき: {err:?}"
        );
    }

    /// Bugbot 指摘（#1212）是正の検証: `gemm_fp32_strict_into` が
    /// `Unsupported` なバックエンド（既定 `MockDeviceOps::new()`。CUDA／
    /// Metal と同じ状況）では、`fill_resident_weight_grad` が
    /// total_numel サイズの永続 `grad_staging` バッファを一切確保しない
    /// こと（`mn` サイズの probe バッファのみで対応可否を判定し、非対応
    /// と判明した場合は確保しない）を検証する。修正前は対応可否が
    /// 判明する前に永続バッファを先に確保していたため、二度と使われない
    /// 全パラメータ分のデバイスバッファがストアの生存期間中残り続けて
    /// いた。
    #[test]
    fn fill_resident_weight_grad_does_not_allocate_persistent_staging_when_gemm_into_unsupported() {
        let tape = simple_tape(None); // 既定 MockDeviceOps: gemm_fp32_strict_into は Unsupported
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();

        assert!(
            store.grad_staging.borrow().is_none(),
            "gemm_fp32_strict_into が Unsupported なバックエンドでは永続 grad_staging \
             バッファを確保してはならない（Bugbot 指摘・#1212 是正）"
        );
    }

    /// momentum を途中で有効化すると `InvalidArgument` で拒否される
    /// （`step()` の momentum 構成検査。レビュー指摘対応）。
    #[test]
    fn enabling_momentum_mid_training_is_rejected() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        // 1 ステップ目は momentum 無効で成功させる（step_count が 0 → 1）。
        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();

        // 2 ステップ目で momentum を有効化すると拒否される。
        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        let err = store
            .step(&tape, &grads, &SgdConfig::new(0.1).with_momentum(0.9))
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));

        // momentum 構成拒否は `poisoned` へは遷移せず（実行前に判明した
        // 失敗であり、デバイス側パラメータは未変更のまま安全なため）、
        // `pending` も失われない（codex-review PR #954 P2 是正: `step()` は
        // 事前検証フェーズ全体を `pending.take()` せず参照だけで通し、
        // ②更新フェーズへ入る直前にのみ消費する）。そのため
        // `register_resident_params` を呼び直さず、同じ `grads` で正しい
        // 設定の `step` を再試行するだけで成功する。
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// Cursor Bugbot 指摘対応（PR #2002 レビュー是正・イシュー #1959）:
    /// `step_adam` が `step_count` を進めた後でも、`velocity`
    /// （SGD momentum の状態）が未確保のままであるため、後続の
    /// `step()`（SGD。momentum 付き）は「mid-training でのモメンタム
    /// 構成変更」として誤って拒否されてはならない（`step_adam_impl`
    /// doc コメント「状態種別ガード」節が明記する「Adam 使用後に
    /// `step()` を呼ぶこと自体は独立の SGD として動作する」契約）。
    #[test]
    fn step_after_step_adam_succeeds_as_independent_sgd_with_momentum() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        // `step_adam` が成功した後の状態を直接シミュレートする
        // （`MockDeviceOps` は `adam_step_device` を実装しないため
        // `step_adam` 自体は常に `Unsupported` になり、実際の成功経路を
        // 通せない。本テストの対象は `step()`〈SGD〉側のガード条件
        // 〈`self.sgd_used`〉であり、`step_adam_impl` の「状態確定」
        // 節が成功時に行う遷移——`step_count` を進め `velocity` には
        // 一切触れない——を同一モジュール内のフィールドアクセスで
        // 直接再現する）。
        store.step_count = 1;
        store.adam_state = Some(AdamStoreState {
            kind: AdamStepKind::Coupled,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            beta1_pow_t: 0.9,
            beta2_pow_t: 0.999,
        });
        assert!(
            store.velocity.is_none(),
            "step_adam は SGD の velocity バッファへ触れてはならない"
        );

        // Adam 使用歴後の momentum 付き SGD `step()` は、独立の
        // 「正真正銘の初回 SGD step」として成功する（`self.sgd_used ==
        // false` のため momentum 構成一貫性検査に抵触しない）。
        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        store
            .step(&tape, &grads, &SgdConfig::new(0.1).with_momentum(0.9))
            .unwrap();
        assert!(
            store.velocity.is_some(),
            "momentum 付き SGD step() が成功していれば velocity は確保されているはず"
        );
        assert!(
            store.sgd_used,
            "SGD step() 成功後は sgd_used が true になるはず"
        );
    }

    /// codex-review（P2）・Cursor Bugbot 指摘対応（PR #2002 レビュー
    /// 是正・イシュー #1959）: Adam→SGD→Adam の順で呼び出した場合、
    /// 最後の Adam 呼び出しは `self.adam_state` が既に `Some` であって
    /// も `self.sgd_used == true` を理由に一律で拒否されなければ
    /// ならない（SGD 実行前の古い `m`／`v`／`beta1_pow_t`／
    /// `beta2_pow_t` を SGD 実行後のパラメータへ誤って再適用してしまう
    /// 数値的な不整合を防ぐ）。上記
    /// `step_after_step_adam_succeeds_as_independent_sgd_with_momentum`
    /// と同じ手法で「Adam 成功後に SGD が成功した」状態を直接
    /// シミュレートし、その後の `step_adam` 呼び出しが
    /// `BackendError::InvalidArgument` で拒否されることを確認する。
    #[test]
    fn step_adam_after_sgd_is_rejected_even_with_existing_adam_state() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        // 「Adam が先に成功し、その後 SGD が独立の SGD として成功した」
        // 状態を直接シミュレートする（`adam_state` は `Some` のまま・
        // `sgd_used` は SGD 成功時に `true` へ遷移する）。
        store.adam_state = Some(AdamStoreState {
            kind: AdamStepKind::Coupled,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            beta1_pow_t: 0.9,
            beta2_pow_t: 0.999,
        });

        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
        assert!(
            store.sgd_used,
            "SGD step() 成功後は sgd_used が true になるはず"
        );
        assert!(
            store.adam_state.is_some(),
            "SGD step() は adam_state に触れないため Some のまま残るはず"
        );

        // 以後の `step_adam`（Adam）呼び出しは `adam_state` が `Some`
        // であっても sgd_used を理由に一律で拒否されなければならない。
        let leaves2 = store.register_resident_params(&tape).unwrap();
        let pred2 = store.linear_forward(&tape, &x, &leaves2[0], None).unwrap();
        let loss2 = pred2.mse_loss(&target).unwrap();
        let grads2 = store.backward(&tape, &loss2).unwrap();
        let err = store
            .step_adam(
                &tape,
                &grads2,
                &AdamConfig {
                    lr: 0.1,
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, BackendError::InvalidArgument(_)),
            "SGD 使用歴後の step_adam は InvalidArgument で拒否されなければならない: {err:?}"
        );
    }

    /// イシュー #2175 PR #2303 codex-review 指摘（P1）対応: `step_rmsprop`
    /// ／`step_adagrad`／`step_lamb` はそれぞれ成功時に `rmsprop_state`／
    /// `adagrad_state`／`lamb_state` を確定するが、`step()`（SGD）側に
    /// それらを検査する対称ガードがないと同じストアで次に SGD を実行
    /// できてしまい、`docs/device-resident-update-design.md` §「状態
    /// 種別ガード」の「使用済みストアでは別 optimizer を一律拒否」契約
    /// に違反する。3 状態それぞれを直接シミュレートし、以後の `step()`
    /// 呼び出しが `BackendError::InvalidArgument` で拒否されることを
    /// 確認する（Adam→SGD は既存契約により意図的に許可されているため
    /// 本テストの対象外。`step_adam_after_sgd_is_rejected_even_with_
    /// existing_adam_state` と対で参照）。
    #[test]
    fn step_after_rmsprop_adagrad_lamb_state_is_rejected() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);

        // rmsprop_state 使用済みストアへの SGD は拒否される。
        {
            let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
            store.rmsprop_state = Some(RmsPropStoreState {
                alpha: 0.99,
                eps: 1e-8,
                weight_decay: 0.0,
                momentum: 0.0,
                centered: false,
            });
            let leaves = store.register_resident_params(&tape).unwrap();
            let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
            let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
            let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
            let loss = pred.mse_loss(&target).unwrap();
            let grads = store.backward(&tape, &loss).unwrap();
            let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
            assert!(
                matches!(err, BackendError::InvalidArgument(_)),
                "rmsprop_state 使用済みストアへの step()（SGD）は \
                 InvalidArgument で拒否されなければならない: {err:?}"
            );
        }

        // adagrad_state 使用済みストアへの SGD は拒否される。
        {
            let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
            store.adagrad_state = Some(AdagradStoreState {
                lr_decay: 0.0,
                weight_decay: 0.0,
                initial_accumulator_value: 0.0,
                eps: 1e-10,
                adagrad_step: 1,
            });
            let leaves = store.register_resident_params(&tape).unwrap();
            let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
            let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
            let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
            let loss = pred.mse_loss(&target).unwrap();
            let grads = store.backward(&tape, &loss).unwrap();
            let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
            assert!(
                matches!(err, BackendError::InvalidArgument(_)),
                "adagrad_state 使用済みストアへの step()（SGD）は \
                 InvalidArgument で拒否されなければならない: {err:?}"
            );
        }

        // lamb_state 使用済みストアへの SGD は拒否される。
        {
            let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
            store.lamb_state = Some(LambStoreState {
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-6,
                weight_decay: 0.0,
                beta1_pow_t: 0.9,
                beta2_pow_t: 0.999,
            });
            let leaves = store.register_resident_params(&tape).unwrap();
            let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
            let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
            let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
            let loss = pred.mse_loss(&target).unwrap();
            let grads = store.backward(&tape, &loss).unwrap();
            let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
            assert!(
                matches!(err, BackendError::InvalidArgument(_)),
                "lamb_state 使用済みストアへの step()（SGD）は \
                 InvalidArgument で拒否されなければならない: {err:?}"
            );
        }
    }

    /// Cursor Bugbot 指摘対応（PR #2002 レビュー是正・イシュー #1959）:
    /// `adam_step_device_tracked` が `BackendError::Unsupported`
    /// （`BackendOps::adam_step_device` の既定 fail-safe。`param`／
    /// `m`／`v` を一切変更しない no-op 失敗であることが doc コメントで
    /// 保証されている）を返した場合、`DeviceParamStore` を `poisoned`
    /// へ遷移させてはならない（poison すると `sync_to_host` や以後の
    /// `step()` まで塞がれてしまう）。
    #[test]
    fn step_adam_unsupported_backend_does_not_poison_store() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        // `MockDeviceOps` は `adam_step_device` をオーバーライドしない
        // ため、`BackendOps::adam_step_device` の既定 `Unsupported`
        // fail-safe をそのまま踏む。
        let err = store
            .step_adam(&tape, &grads, &AdamConfig::default())
            .unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "MockDeviceOps は adam_step_device を実装しないため Unsupported のはず: {err:?}"
        );

        // poison されていないこと（`sync_to_host` が成功する）。
        store.sync_to_host(&tape).unwrap();

        // `pending` も復元されており、同じ `grads` で SGD step() を
        // 実行できる（poison 由来の恒久拒否ではなく、その場限りの
        // no-op 失敗として扱われていることの確認）。
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #3837: capability（`supports_grouped_optimizer_step`）が `false` の
    /// バックエンドでは groups あり構築が `Unsupported` で拒否され、groups が空なら
    /// `DeviceParamStore::new` と同じ store（`slot_groups == None`）になる。検証エラーは
    /// `InvalidArgument`（capability より先に判定し、store を作らない）。
    #[test]
    fn param_groups_construction_respects_capability_and_validation() {
        use crate::nn::optim::ParamGroup;
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);

        let empty = device_param_store_with_slot_groups(&tape, &[&w], &[]).unwrap();
        assert!(empty.slot_groups.is_none());
        assert_eq!(empty.len(), 1);

        let err = device_param_store_with_slot_groups(
            &tape,
            &[&w],
            &[ParamGroup::new(vec![0], 0.1, 0.0)],
        )
        .unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)), "{err:?}");

        for bad in [
            ParamGroup::new(vec![], 0.1, 0.0),
            ParamGroup::new(vec![1], 0.1, 0.0),
            ParamGroup::new(vec![0, 0], 0.1, 0.0),
            ParamGroup::new(vec![0], f32::NAN, 0.0),
            ParamGroup::new(vec![0], 0.1, -1.0),
        ] {
            let err = device_param_store_with_slot_groups(&tape, &[&w], &[bad]).unwrap_err();
            assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        }
    }

    /// イシュー #2175: `rmsprop_step_device_tracked` が `BackendError::
    /// Unsupported`（`MockDeviceOps` が `rmsprop_step_device` を実装
    /// しないため既定 fail-safe を踏む）を返しても `poisoned` へ遷移
    /// しない（`step_adam_unsupported_backend_does_not_poison_store` と
    /// 同じ契約）。
    #[test]
    fn step_rmsprop_unsupported_backend_does_not_poison_store() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_rmsprop(&tape, &grads, &RmsPropConfig::default())
            .unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "MockDeviceOps は rmsprop_step_device を実装しないため Unsupported のはず: {err:?}"
        );
        store.sync_to_host(&tape).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #2175: `adagrad_step_device_tracked` の `Unsupported` も
    /// 同様に poison しない。
    #[test]
    fn step_adagrad_unsupported_backend_does_not_poison_store() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_adagrad(&tape, &grads, &AdagradConfig::default())
            .unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "MockDeviceOps は adagrad_step_device を実装しないため Unsupported のはず: {err:?}"
        );
        store.sync_to_host(&tape).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #2175: `lamb_step_device_tracked` の `Unsupported` も
    /// 同様に poison しない。
    #[test]
    fn step_lamb_unsupported_backend_does_not_poison_store() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));

        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_lamb(&tape, &grads, &LambConfig::default())
            .unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "MockDeviceOps は lamb_step_device を実装しないため Unsupported のはず: {err:?}"
        );
        store.sync_to_host(&tape).unwrap();
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
    }

    /// イシュー #2175: 状態種別ガード——`step_adam` 使用済みストアへの
    /// `step_rmsprop`／`step_adagrad`／`step_lamb` 呼び出しは
    /// `sgd_used` と同じ理由で一律拒否される（`step_adam_impl` 側にも
    /// 対称のガードを追加済み）。
    #[test]
    fn step_rmsprop_after_adam_state_is_rejected() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        store.adam_state = Some(AdamStoreState {
            kind: AdamStepKind::Coupled,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            beta1_pow_t: 0.9,
            beta2_pow_t: 0.999,
        });
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_rmsprop(&tape, &grads, &RmsPropConfig::default())
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));
    }

    /// イシュー #2175: 逆方向のガード——`step_rmsprop` 使用済みストア
    /// への `step_adam` 呼び出しも一律拒否される（本 PR で
    /// `step_adam_impl` に追加した対称ガード）。
    #[test]
    fn step_adam_after_rmsprop_state_is_rejected() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        store.rmsprop_state = Some(RmsPropStoreState {
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
        });
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
        let leaves = store.register_resident_params(&tape).unwrap();
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_adam(&tape, &grads, &AdamConfig::default())
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));
    }

    /// イシュー #2175: `alpha` を初回 step 確定後に変更すると拒否される
    /// （`lr` のみ可変という状態種別ガード契約）。
    #[test]
    fn step_rmsprop_rejects_alpha_change_mid_training() {
        let tape = simple_tape(None);
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init]).unwrap();
        let x = tape.var(&tensor(vec![1.0, 1.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));

        // `MockDeviceOps` は rmsprop_step_device を実装しないため最初の
        // 呼び出しは `Unsupported` を返すが、状態種別ガード自体は
        // hparams 確定前（`rmsprop_state` が `None`）のため機能しない。
        // ガードを検証するにはまず状態を直接シミュレートする。
        store.rmsprop_state = Some(RmsPropStoreState {
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
        });
        let leaves = store.register_resident_params(&tape).unwrap();
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();

        let err = store
            .step_rmsprop(
                &tape,
                &grads,
                &RmsPropConfig {
                    alpha: 0.5,
                    ..RmsPropConfig::default()
                },
            )
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));
    }

    #[test]
    fn step_without_pending_forward_is_rejected() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1]));
        let loss = x.mse_loss(&x).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));
    }

    #[test]
    fn registering_resident_leaves_twice_is_rejected() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        store.register_resident_params(&tape).unwrap();
        let err = store.register_resident_params(&tape).unwrap_err();
        assert!(matches!(err, BackendError::PendingForwardUnconsumed));
    }

    #[test]
    fn abandon_pending_forward_allows_reregistration() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        store.register_resident_params(&tape).unwrap();
        assert!(store.abandon_pending_forward());
        assert!(!store.abandon_pending_forward(), "2 回目は冪等に false");
        // 破棄後は再登録できる。
        store.register_resident_params(&tape).unwrap();
    }

    #[test]
    fn step_with_mismatched_tape_is_rejected_and_pending_is_restored() {
        let tape1 = simple_tape(None);
        let tape2 = simple_tape(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape1, &[&w]).unwrap();
        let leaves1 = store.register_resident_params(&tape1).unwrap();
        let x1 = tape1.var(&tensor(vec![1.0], &[1, 1]));

        let x2 = tape2.var(&tensor(vec![1.0], &[1]));
        let loss2 = x2.mse_loss(&x2).unwrap();
        let grads2 = tape2.backward(&loss2).unwrap();
        let err = store
            .step(&tape2, &grads2, &SgdConfig::new(0.1))
            .unwrap_err();
        assert!(matches!(err, BackendError::TapeMismatch));

        // pending は復元されているため、正しい tape・正しい grads を
        // 与えれば `step` は成功する（`register_resident_params` を
        // 呼び直す必要はない）。
        let pred1 = store
            .linear_forward(&tape1, &x1, &leaves1[0], None)
            .unwrap();
        let loss1 = pred1
            .mse_loss(&tape1.var(&tensor(vec![2.0], &[1, 1])))
            .unwrap();
        let grads1 = store.backward(&tape1, &loss1).unwrap();
        store.step(&tape1, &grads1, &SgdConfig::new(0.1)).unwrap();
    }

    /// `register_resident_params` 後に `tape.reset()`（#1048）が呼ばれた
    /// 場合、`pending`（reset 前の世代で登録した葉ノード）を古いまま
    /// 使わせず fail-closed に拒否することを検証する。`tape_id` 自体は
    /// 変わらない（`reset` は同一 `Tape` 上の世代のみを進める）ため、
    /// `pending.epoch` による検査がなければこの誤用は `tape_id` 一致検査
    /// をすり抜けてしまう（`PendingForward::epoch` doc 参照）。
    #[test]
    fn step_after_tape_reset_is_rejected_by_epoch_mismatch() {
        let mut tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        store.register_resident_params(&tape).unwrap();

        // epoch 検査は `grads` の中身を読む前（`vars`/`grad.get` より前）
        // に行われるため、`grads` 自体は reset 前の適当な演算列から
        // 得たもので構わない。
        let x = tape.var(&tensor(vec![1.0], &[1]));
        let loss = x.mse_loss(&x).unwrap();
        let grads = tape.backward(&loss).unwrap();

        tape.reset();
        let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
        assert!(matches!(err, BackendError::TapeMismatch));
        // `tape_id` 不一致時と同じく `take()` されないため pending は残る
        // （`abandon_pending_forward` が `true`＝クリア対象が存在したこと
        // で確認できる）。
        assert!(store.abandon_pending_forward());
    }

    #[test]
    fn step_with_missing_gradient_is_rejected() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let unused = tensor(vec![2.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w, &unused]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));
        // loss は leaves[0] のみに依存し、leaves[1] へは勾配が流れない。
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&pred).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
        assert!(matches!(err, BackendError::MissingGradient(_)));
    }

    #[test]
    fn poisoned_after_failing_step_blocks_all_four_entry_points() {
        // #1023 でパラメータ横断の単一起動へバッチ化されたため（R3 設計
        // でも `step()` の更新フェーズは連結バッファへの単一カーネル
        // 起動のまま維持する）、1 個目の `step()` 呼び出し（内部の
        // `sgd_step_device` 起動 1 回）自体を失敗させる（`fail_after` は
        // 「何個目のパラメータ」ではなく「何回目の `step()` 呼び出し」を
        // 指す。単一バッチ起動の失敗で poisoned へ遷移することを検証
        // する）。2 層の `linear_forward` を連鎖させ、両パラメータへ
        // 勾配が流れる形にする（#1022 で `Op::LinearResident` 経路へ
        // 書き換え。旧テストの `vars[0].mul(&vars[1])` は `ResidentLeaf`
        // 同士の直接演算ができなくなったため代替）。`linear_forward` は
        // `weight` が 2 次元 shape を要求するため `w`／`b` は `[1, 1]`。
        let tape = simple_tape(Some(1));
        let w = tensor(vec![1.0], &[1, 1]);
        let b = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));
        let y1 = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let y2 = store.linear_forward(&tape, &y1, &leaves[1], None).unwrap();
        let loss = y2.mse_loss(&y1).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
        assert!(matches!(err, BackendError::KernelLaunchFailed(_)));

        // 4 経路すべてが StorePoisoned で拒否される。
        assert!(matches!(
            store.step(&tape, &grads, &SgdConfig::new(0.1)),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.sync_to_host(&tape),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.register_resident_params(&tape),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.snapshot_resident_params(&tape),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// イシュー #1017: Metal のコマンドバッファ共有バッチでは
    /// `sgd_step_device_tracked` 自体は即座に成功を返し、実行時エラーは
    /// `synchronize`（ホスト実体化時）まで判明しない。本テストは
    /// `step()` が正常終了した**後**に外部（Metal 側の `synchronize`
    /// 相当）から `failure_token` へエラーを設定し、`step()` を含む
    /// 4 つの状態機械エントリすべてが次回アクセス時に
    /// `check_not_poisoned` 経由で `StorePoisoned` へ遷移することを
    /// 検証する（`poisoned_after_failing_step_blocks_all_four_entry_points`
    /// の「即時エラー」経路に対する「遅延エラー」経路の対）。
    #[test]
    fn deferred_failure_token_poisons_store_on_next_entry() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();

        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let target = tape.var(&tensor(vec![10.0], &[1, 1]));
        let loss = pred.mse_loss(&target).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        // 1 ステップ目は成功する（`sgd_step_device_tracked` のデフォルト
        // 委譲は `MockDeviceOps::sgd_step_device` へそのまま流れる）。
        store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();

        // Metal の `MetalContext::synchronize` が実行時エラーを検出し
        // `propagate_failure` でトークンへ書き込む経路を模擬する
        // （`failure_token` は `pub(crate)` ではなくプライベートフィールド
        // だが、`tests` は `device_store` の子モジュールのため直接
        // アクセスできる）。
        store.failure_token.set(BackendError::KernelLaunchFailed(
            "simulated deferred Metal command buffer failure".into(),
        ));

        // 4 経路すべてが StorePoisoned で拒否される
        // （即時エラー経路と同一の受け入れ条件）。
        assert!(matches!(
            store.step(&tape, &grads, &SgdConfig::new(0.1)),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.sync_to_host(&tape),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.register_resident_params(&tape),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.snapshot_resident_params(&tape),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// イシュー #1688: `DeviceParamStore::predict_device_chain` がバック
    /// エンド未対応（既定 `MockDeviceOps::new()`。`chain_capable ==
    /// false`）の場合に `Unsupported` を返し、かつ `failure_token`・
    /// `poisoned` のいずれも変化させないこと（黙示のホストフォール
    /// バックへ落ちず、呼び出し元〈`Sequential::predict_resident`〉が
    /// 現行経路へ全体フォールバックできる契約）を検証する。
    #[test]
    fn predict_device_chain_unsupported_backend_propagates_unsupported_without_poisoning() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);

        let steps = vec![(&leaves[0], None, Activation::None)];
        let result = store.predict_device_chain(&tape, &input, &steps);

        assert!(matches!(result, Err(BackendError::Unsupported(_))));
        assert!(!store.failure_token.is_set());
        assert!(!store.poisoned.load(Ordering::SeqCst));
    }

    /// 決定 4 ケース 2（設計文書）: `download` 自体が `Err` を返す場合、
    /// その `Err` がそのまま伝播し `poisoned` は立たないこと（`download`
    /// 自体のエラーは「その場で分かる」失敗であり、`failure_token` 経由
    /// の遅延失敗〈ケース 3〉と区別する）を検証する。
    #[test]
    fn predict_device_chain_download_err_propagates_without_poisoning() {
        let ops = MockDeviceOps::download_failing();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);

        let steps = vec![(&leaves[0], None, Activation::None)];
        let result = store.predict_device_chain(&tape, &input, &steps);

        assert!(matches!(result, Err(BackendError::KernelLaunchFailed(_))));
        assert!(!store.poisoned.load(Ordering::SeqCst));
    }

    /// 決定 4 ケース 3（設計文書）: `download` 自体は `Ok` を返した後、
    /// 事後再検査で `failure_token.is_set()` を検出した場合に
    /// `StorePoisoned` へ自己遷移することを検証する（Metal のコマンド
    /// バッファ共有下でのレース再現。`deferred_failure_token_poisons_
    /// store_on_next_entry` と同型の「遅延失敗」契約を chain 経路にも
    /// 適用したもの）。
    #[test]
    fn predict_device_chain_deferred_token_after_download_poisons_store() {
        let ops = MockDeviceOps::chain_capable_poisoning();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);

        let steps = vec![(&leaves[0], None, Activation::None)];
        let result = store.predict_device_chain(&tape, &input, &steps);

        assert!(matches!(result, Err(BackendError::StorePoisoned)));
        assert!(store.poisoned.load(Ordering::SeqCst));
    }

    fn reset_into_mocks(mode: u8) {
        INTO_MODE.with(|m| m.set(mode));
        INTO_OK_CALLS.with(|c| c.set(0));
        FRESH_CALLS.with(|c| c.set(0));
    }

    macro_rules! two_layer_fixture {
        ($tape:ident, $store:ident, $leaves:ident) => {
            let ops = MockDeviceOps::chain_capable();
            let $tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
            let w1 = tensor(vec![1.0, -1.0, 0.5, 2.0], &[2, 2]);
            let w2 = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
            let $store = DeviceParamStore::new(&$tape, &[&w1, &w2]).unwrap();
            let $leaves = $store.snapshot_resident_params(&$tape).unwrap();
        };
    }

    /// イシュー #3205: 2 回目以降は層出力バッファを再利用し（確保経路を呼ばない）、結果は
    /// 1 回目（確保経路）と一致する。
    #[test]
    fn predict_device_chain_reuses_layer_outputs_after_first_call() {
        reset_into_mocks(1);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let first = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 2, "1 回目は確保経路");
        assert_eq!(INTO_OK_CALLS.with(|c| c.get()), 1, "能力プローブ 1 回");
        // 2 回目: 別入力でも前回の内容が残らない。
        let input2 = tensor(vec![-4.0, 1.0], &[1, 2]);
        let second = store.predict_device_chain(&tape, &input2, &steps).unwrap();
        assert_eq!(
            FRESH_CALLS.with(|c| c.get()),
            2,
            "2 回目は確保経路を呼ばない"
        );
        assert_eq!(INTO_OK_CALLS.with(|c| c.get()), 3);
        // 参照: scratch なしの新しい store で同じ入力を 1 回目として計算した結果。
        reset_into_mocks(1);
        two_layer_fixture!(tape2, store2, leaves2);
        let steps2 = vec![
            (&leaves2[0], None, Activation::Relu),
            (&leaves2[1], None, Activation::None),
        ];
        let ref2 = store2
            .predict_device_chain(&tape2, &input2, &steps2)
            .unwrap();
        let bits = |t: &Tensor<f32>| {
            t.host_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&second), bits(&ref2));
        assert_ne!(bits(&first), bits(&second));
    }

    /// イシュー #3205: バッチ行数が変わったらスクラッチを破棄して確保し直す。
    #[test]
    fn predict_device_chain_rebuilds_scratch_when_batch_shape_changes() {
        reset_into_mocks(1);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let in1 = tensor(vec![2.0, 3.0], &[1, 2]);
        let in2 = tensor(vec![2.0, 3.0, 1.0, 1.0], &[2, 2]);
        store.predict_device_chain(&tape, &in1, &steps).unwrap();
        store.predict_device_chain(&tape, &in2, &steps).unwrap();
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 4, "形状が違うので再確保");
        assert_eq!(
            INTO_OK_CALLS.with(|c| c.get()),
            1,
            "プローブのみ（確認済み後は省略）"
        );
        store.predict_device_chain(&tape, &in2, &steps).unwrap();
        assert_eq!(INTO_OK_CALLS.with(|c| c.get()), 3);
    }

    /// イシュー #3205: `_into` が `Unsupported`（既定）なら層単位で確保経路を使い、以後保持しない。
    #[test]
    fn predict_device_chain_falls_back_per_layer_when_into_unsupported() {
        reset_into_mocks(0);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let a = store.predict_device_chain(&tape, &input, &steps).unwrap();
        // 初回の能力プローブで非対応を確定し、初回から中間出力を保持しない（Codex 指摘）。
        assert!(store.chain_scratch_unsupported.load(Ordering::Relaxed));
        assert!(store.chain_scratch.lock().unwrap().is_none());
        let b = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(&*a.host_slice(), &*b.host_slice());
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 4);
        assert!(store.chain_scratch_unsupported.load(Ordering::Relaxed));
        assert!(store.chain_scratch.lock().unwrap().is_none());
        // 3 回目以降は `_into` を試さず保持もしない。
        store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert!(store.chain_scratch.lock().unwrap().is_none());
    }

    /// イシュー #3205（Bugbot 指摘）: 空バッチ（出力が空）の呼び出しで `Unsupported` ラッチが
    /// 立たず、後続の非空呼び出しで再利用が維持される。
    #[test]
    fn predict_device_chain_empty_batch_does_not_latch_unsupported() {
        reset_into_mocks(1);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let empty = tensor(vec![], &[0, 2]);
        // 1 回目で空バッチのスクラッチを保持し、2 回目で空出力が into 経路を通る位置になる。
        store.predict_device_chain(&tape, &empty, &steps).unwrap();
        store.predict_device_chain(&tape, &empty, &steps).unwrap();
        assert!(!store.chain_scratch_unsupported.load(Ordering::Relaxed));
        assert_eq!(INTO_OK_CALLS.with(|c| c.get()), 0);
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        store.predict_device_chain(&tape, &input, &steps).unwrap();
        store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert!(!store.chain_scratch_unsupported.load(Ordering::Relaxed));
        assert_eq!(
            INTO_OK_CALLS.with(|c| c.get()),
            3,
            "非空では再利用が維持される（初回プローブ 1 + 再利用 2）"
        );
    }

    /// イシュー #3205（Codex 指摘）: 再利用しない経路では中間出力を保持し続けない。
    #[test]
    fn predict_device_chain_does_not_retain_intermediates_when_not_reusing() {
        reset_into_mocks(0);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let _held = store.chain_scratch.lock().unwrap();
        let r = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(r.host_slice().len(), 2);
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 2);
    }

    /// イシュー #3205: 世代切れ（`StaleDeviceGeneration`）のスクラッチは破棄して確保経路で成功する。
    #[test]
    fn predict_device_chain_discards_stale_scratch_and_succeeds() {
        reset_into_mocks(1);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![
            (&leaves[0], None, Activation::Relu),
            (&leaves[1], None, Activation::None),
        ];
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let first = store.predict_device_chain(&tape, &input, &steps).unwrap();
        INTO_MODE.with(|m| m.set(2));
        let second = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(&*first.host_slice(), &*second.host_slice());
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 4, "世代切れは確保経路へ");
        assert!(!store.chain_scratch_unsupported.load(Ordering::Relaxed));
    }

    /// イシュー #3205: スクラッチ使用中（`try_lock` が取れない）でも待たず確保経路で成功する。
    #[test]
    fn predict_device_chain_uses_allocating_path_when_scratch_is_locked() {
        reset_into_mocks(1);
        two_layer_fixture!(tape, store, leaves);
        let steps = vec![(&leaves[0], None, Activation::None)];
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let _held = store.chain_scratch.lock().unwrap();
        let r = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(r.host_slice().len(), 2);
        assert_eq!(FRESH_CALLS.with(|c| c.get()), 1);
    }

    /// イシュー #3205: download 後の poison 再検査で失敗したら、スクラッチを保持しない。
    #[test]
    fn predict_device_chain_does_not_keep_scratch_when_poisoned() {
        reset_into_mocks(1);
        let ops = MockDeviceOps::chain_capable_poisoning();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let steps = vec![(&leaves[0], None, Activation::None)];
        let r = store.predict_device_chain(&tape, &input, &steps);
        assert!(matches!(r, Err(BackendError::StorePoisoned)));
        assert!(store.chain_scratch.lock().unwrap().is_none());
    }

    fn chain_busy_fixture(mode: ChainCapturedMode) -> Result<Tensor<f32>, BackendError> {
        let ops = MockDeviceOps::chain_captured(mode);
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let steps = vec![(&leaves[0], None, Activation::None)];
        store.predict_device_chain(&tape, &input, &steps)
    }

    /// イシュー #3205: capture 競合は 1 回待って再試行し成功する。
    #[test]
    fn predict_device_chain_waits_and_retries_once_on_capture_in_progress() {
        BUSY_RETURNED.with(|b| b.set(false));
        IDLE_WAITS.with(|c| c.set(0));
        let r = chain_busy_fixture(ChainCapturedMode::BusyOnce).expect("retry succeeds");
        assert_eq!(&*r.host_slice(), &[2.0_f32, 3.0][..]);
        assert_eq!(IDLE_WAITS.with(|c| c.get()), 1);
    }

    /// イシュー #3205: 続けて 2 回 capture に当たっても、待ち上限内なら再試行して成功する
    /// （GB10 の R1(b) で 1 回だけの再試行は不足した）。
    #[test]
    fn predict_device_chain_retries_repeatedly_within_wait_budget() {
        BUSY_COUNT.with(|c| c.set(0));
        IDLE_WAITS.with(|c| c.set(0));
        let r = chain_busy_fixture(ChainCapturedMode::BusyTwice).expect("retries succeed");
        assert_eq!(&*r.host_slice(), &[2.0_f32, 3.0][..]);
        assert_eq!(IDLE_WAITS.with(|c| c.get()), 2);
    }

    /// イシュー #3205: 待っても解消しない場合は従来のエラーを返す（`wait` が期限切れを返したら終了）。
    #[test]
    fn predict_device_chain_returns_capture_in_progress_when_wait_expires() {
        IDLE_WAITS.with(|c| c.set(0));
        let r = chain_busy_fixture(ChainCapturedMode::BusyAlways);
        assert!(matches!(
            r,
            Err(BackendError::DeviceContextCaptureInProgress { .. })
        ));
        assert_eq!(IDLE_WAITS.with(|c| c.get()), 1);
    }

    /// イシュー #3205: 競合が無ければ一切待たない。
    #[test]
    fn predict_device_chain_never_waits_without_capture_conflict() {
        IDLE_WAITS.with(|c| c.set(0));
        chain_busy_fixture(ChainCapturedMode::Success).expect("ok");
        assert_eq!(IDLE_WAITS.with(|c| c.get()), 0);
    }

    /// イシュー #2115: `linear_chain_forward_captured` が `Some` を返す場合、
    /// 層ループ・`upload`・`download` を経由せずその結果をそのまま返す
    /// （`chain_capable == false` のモックで層ループへ落ちれば
    /// `Unsupported` になるため、成功自体が層ループ非経由の証拠）。
    #[test]
    fn predict_device_chain_uses_captured_result_without_layer_loop() {
        let ops = MockDeviceOps::chain_captured(ChainCapturedMode::Success);
        let upload = ops.upload_count.clone();
        let download = ops.download_counter();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w1 = tensor(vec![1.0, -2.0, 0.5, 1.0], &[2, 2]);
        let b1 = tensor(vec![0.1, -0.2], &[2]);
        let w2 = tensor(vec![2.0, 0.0, 0.0, 2.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w1, &b1, &w2]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![1.0, -3.0], &[1, 2]);
        let steps = vec![
            (&leaves[0], Some(&leaves[1]), Activation::Relu),
            (&leaves[2], None, Activation::None),
        ];
        // ストア構築・leaf 発行が行う upload／download は除外して差分で見る。
        let upload_before = upload.load(Ordering::SeqCst);
        let download_before = download.load(Ordering::SeqCst);

        let result = store.predict_device_chain(&tape, &input, &steps).unwrap();

        // w1 は行優先 [[1,-2],[0.5,1]]: [1*1+(-3)*0.5, 1*(-2)+(-3)*1] =
        // [-0.5, -5] + b1 = [-0.4, -5.2] → relu → [0, 0] → @ w2 = [0, 0]。
        assert_eq!(result.shape(), &[1, 2]);
        assert_eq!(result.as_slice().unwrap(), &[0.0, 0.0]);
        assert_eq!(upload.load(Ordering::SeqCst), upload_before);
        assert_eq!(download.load(Ordering::SeqCst), download_before);
        assert!(!store.poisoned.load(Ordering::SeqCst));
    }

    /// イシュー #2115: `linear_chain_forward_captured` の `Err`（実際の
    /// driver 失敗）は poison せずそのまま伝播し、`upload` も行わない。
    #[test]
    fn predict_device_chain_captured_err_propagates_without_poisoning() {
        let ops = MockDeviceOps::chain_captured(ChainCapturedMode::Failure);
        let upload = ops.upload_count.clone();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let steps = vec![(&leaves[0], None, Activation::None)];
        let upload_before = upload.load(Ordering::SeqCst);

        let result = store.predict_device_chain(&tape, &input, &steps);

        assert!(matches!(result, Err(BackendError::KernelLaunchFailed(_))));
        assert!(!store.poisoned.load(Ordering::SeqCst));
        assert_eq!(upload.load(Ordering::SeqCst), upload_before);
    }

    /// イシュー #2115: `Ok(None)`（不適用）では既存の upload → 層ループ →
    /// download 経路へ進み、`Unsupported` にならない（tape 経路への全体
    /// フォールバックと区別する契約）。
    #[test]
    fn predict_device_chain_captured_none_falls_through_to_existing_chain() {
        let mut ops = MockDeviceOps::chain_capable();
        ops.chain_captured = ChainCapturedMode::Off;
        let upload = ops.upload_count.clone();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);
        let steps = vec![(&leaves[0], None, Activation::None)];
        let upload_before = upload.load(Ordering::SeqCst);

        let result = store.predict_device_chain(&tape, &input, &steps).unwrap();

        assert_eq!(result.as_slice().unwrap(), &[2.0, 3.0]);
        assert_eq!(upload.load(Ordering::SeqCst), upload_before + 1);
    }

    /// 別の `Tape` で発行した [`ResidentLeaf`] を渡した場合に
    /// `TapeMismatch` で拒否すること（`linear_forward_with_activation`
    /// の tape_id 検査と同型の縦深防御）を検証する。
    #[test]
    fn predict_device_chain_rejects_leaf_from_different_tape() {
        let ops1 = MockDeviceOps::chain_capable();
        let tape1 = Tape::new_with_ops(Box::new(ops1) as Box<dyn BackendOps + Send>);
        let ops2 = MockDeviceOps::chain_capable();
        let tape2 = Tape::new_with_ops(Box::new(ops2) as Box<dyn BackendOps + Send>);

        let w = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let store1 = DeviceParamStore::new(&tape1, &[&w]).unwrap();
        let store2 = DeviceParamStore::new(&tape2, &[&w]).unwrap();
        // tape2 上で発行した leaf を store1／tape1 の呼び出しへ混入させる。
        let leaves2 = store2.snapshot_resident_params(&tape2).unwrap();
        let input = tensor(vec![2.0, 3.0], &[1, 2]);

        let steps = vec![(&leaves2[0], None, Activation::None)];
        let result = store1.predict_device_chain(&tape1, &input, &steps);

        assert!(matches!(result, Err(BackendError::TapeMismatch)));
    }

    /// chain 経路（`predict_device_chain`）が `linear_forward_with_
    /// activation` ベースの逐次計算と数値一致することを確認し、
    /// steps 構築・resident buffer 解決の配線自体が正しいことを補強する
    /// （2 層・1 層目 bias + `Activation::Relu` 融合・2 層目 bias なし）。
    #[test]
    fn predict_device_chain_matches_linear_forward_with_activation_when_chain_capable() {
        let build_ops = || MockDeviceOps::chain_capable();
        let w1 = tensor(vec![1.0, -2.0, 0.5, 1.0], &[2, 2]);
        let b1 = tensor(vec![0.1, -0.2], &[2]);
        let w2 = tensor(vec![2.0, 0.0, 0.0, 2.0], &[2, 2]);
        let input = tensor(vec![1.0, -3.0], &[1, 2]);

        // chain 経路。
        let chain_tape = Tape::new_with_ops(Box::new(build_ops()) as Box<dyn BackendOps + Send>);
        let chain_store = DeviceParamStore::new(&chain_tape, &[&w1, &b1, &w2]).unwrap();
        let chain_leaves = chain_store.snapshot_resident_params(&chain_tape).unwrap();
        let steps = vec![
            (&chain_leaves[0], Some(&chain_leaves[1]), Activation::Relu),
            (&chain_leaves[2], None, Activation::None),
        ];
        let chain_result = chain_store
            .predict_device_chain(&chain_tape, &input, &steps)
            .unwrap();

        // 逐次経路（`linear_forward_with_activation` を 2 回呼ぶ）。
        let seq_tape = Tape::new_with_ops(Box::new(build_ops()) as Box<dyn BackendOps + Send>);
        let seq_store = DeviceParamStore::new(&seq_tape, &[&w1, &b1, &w2]).unwrap();
        let seq_leaves = seq_store.snapshot_resident_params(&seq_tape).unwrap();
        let x = seq_tape.var(&input);
        let h = seq_store
            .linear_forward_with_activation(
                &seq_tape,
                &x,
                &seq_leaves[0],
                Some(&seq_leaves[1]),
                Activation::Relu,
            )
            .unwrap();
        let seq_result = seq_store
            .linear_forward_with_activation(&seq_tape, &h, &seq_leaves[2], None, Activation::None)
            .unwrap()
            .to_tensor();

        assert_eq!(
            chain_result.contiguous().as_slice().unwrap(),
            seq_result.contiguous().as_slice().unwrap(),
            "chain 経路と逐次経路の出力が食い違う"
        );
    }

    #[test]
    fn new_on_backend_without_memory_ops_returns_unsupported() {
        // `crate::test_support::TestOps` は `memory_ops()` をオーバーライド
        // しない（既定 `None`）ため、`DeviceParamStore::new` は
        // `Unsupported` を返す（`memory_ops()` を呼ぶフォールバック合成は
        // 設けない設計。設計文書 §3.2 改訂）。
        let tape = Tape::new_with_ops(Box::new(crate::test_support::TestOps));
        let w = tensor(vec![1.0], &[1]);
        let err = DeviceParamStore::new(&tape, &[&w]).unwrap_err();
        assert!(matches!(err, BackendError::Unsupported(_)));
    }

    #[test]
    fn empty_param_list_is_valid() {
        let tape = simple_tape(None);
        let store = DeviceParamStore::new(&tape, &[]).unwrap();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
    }

    /// イシュー #1022 受け入れ条件 1: reuse 学習 1 step 内（forward の
    /// `register_resident_params`／`linear_forward`・backward の
    /// `DeviceParamStore::backward`）で `MemoryOps::download`（D2H）が
    /// 0 回であることを機械検証する。`MockDeviceOps::gemm_resident_rhs`／
    /// `gemm_resident_lhs` は `downcast_handle` で直接読む実装
    /// （`download()` を経由しない）であり、`register_resident_params`／
    /// `snapshot_resident_params` 自体も本イシューで download を撤去
    /// 済みのため、`step()`／`sync_to_host()` を呼ばない本テストの範囲
    /// では `download_count()` が終始 0 のまま推移するはずである。
    #[test]
    fn resident_forward_backward_has_zero_param_download() {
        let ops = MockDeviceOps::new();
        let download_count = ops.download_counter();
        let tape = Tape::new_with_ops(Box::new(ops));
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init, &b_init]).unwrap();

        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        let target = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let loss = pred.mse_loss(&target).unwrap();
        let _grads = store.backward(&tape, &loss).unwrap();

        assert_eq!(
            download_count.load(Ordering::SeqCst),
            0,
            "register_resident_params/linear_forward/backward の 1 step 内で \
             MemoryOps::download が呼ばれてはならない（#1022 受け入れ条件 1）"
        );
    }

    /// 素の `Tape::backward`（`DeviceParamStore::backward` を経由しない）
    /// を `Op::LinearResident` を含むグラフへ適用すると、weight のデバイス
    /// バッファを解決する手段（`ResidentResolver`）がないため型付き
    /// エラーで拒否される（fail-closed。`tape::Op::LinearResident` doc
    /// 参照）。
    #[test]
    fn plain_backward_on_resident_graph_is_rejected() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&pred).unwrap();

        let err = tape.backward(&loss).unwrap_err();
        assert!(matches!(err, AutodiffError::InvalidArgument(_)));
    }

    /// 別ストアの `ResidentLeaf` を `linear_forward` に渡すと
    /// `store_id` 不一致で fail-closed に拒否される（`.claude/rules/
    /// security.md` A08）。
    #[test]
    fn linear_forward_rejects_leaf_from_a_different_store() {
        let tape = simple_tape(None);
        let w1 = tensor(vec![1.0], &[1, 1]);
        let w2 = tensor(vec![2.0], &[1, 1]);
        let store1 = DeviceParamStore::new(&tape, &[&w1]).unwrap();
        let mut store2 = DeviceParamStore::new(&tape, &[&w2]).unwrap();
        let leaves2 = store2.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));

        let err = store1
            .linear_forward(&tape, &x, &leaves2[0], None)
            .unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)));
        // store2 側の pending は消費されていないため、store2 の
        // register_resident_params を呼び直す必要はなく引き続き有効。
        store2.abandon_pending_forward();
        let _ = store1;
    }

    /// 別 `Tape` で発行された `ResidentLeaf`（同じ `DeviceParamStore`）を
    /// `linear_forward` に渡すと `tape_id` 不一致で fail-closed に拒否
    /// される（イシュー #1022 P1 是正・codex-review 指摘）。`store_id`／
    /// `slot` の一致検査（`linear_forward_rejects_leaf_from_a_different_
    /// store`）だけでは `Tape` の同一性まで保証しないため、
    /// `linear_forward` 自身が `ResidentLeaf::tape_id` を検証する必要が
    /// あることを確認する。
    #[test]
    fn linear_forward_rejects_leaf_from_a_different_tape() {
        let tape1 = simple_tape(None);
        let tape2 = simple_tape(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape1, &[&w]).unwrap();
        let leaves1 = store.register_resident_params(&tape1).unwrap();
        // `tape2` 上の `Var`（`input` 自体は `tape` 引数と一致させる）に
        // 対し、`tape1` で発行された `ResidentLeaf` を渡す。
        let x2 = tape2.var(&tensor(vec![1.0], &[1, 1]));

        let err = store
            .linear_forward(&tape2, &x2, &leaves1[0], None)
            .unwrap_err();
        assert!(matches!(err, BackendError::TapeMismatch));

        // `tape1` 側の pending は消費されていないため、正しい `tape1` で
        // forward すれば引き続き成功する。
        let pred = store
            .linear_forward(
                &tape1,
                &tape1.var(&tensor(vec![1.0], &[1, 1])),
                &leaves1[0],
                None,
            )
            .unwrap();
        let _ = pred;
    }

    /// R3（#1022・#1023 統合設計）の CI 上の機械検査: `step()` を複数回
    /// 呼んでも `sgd_step_device`（デフォルト委譲経由）の起動回数・
    /// `upload` の呼び出し回数がいずれもパラメータ件数に依らず
    /// 「1 回／step」になることを検証する（3 パラメータ〈2 層の
    /// `linear_forward` を連鎖させ全パラメータへ勾配を流す〉で 2 step
    /// 実行し、起動回数・grad upload 回数がともに 2 であることを確認）。
    /// forward／backward は `MockDeviceOps::gemm_resident_rhs`／
    /// `gemm_resident_lhs`（`downcast_handle` 直読み）経由のため
    /// `upload` を発生させない（`resident_forward_backward_has_zero_
    /// param_download` と同じ理由）。
    #[test]
    fn step_launches_sgd_kernel_exactly_once_regardless_of_param_count() {
        let (tape, call_count, upload_count) = tape_with_counters(None);
        let w1 = tensor(vec![1.0], &[1, 1]);
        let b1 = tensor(vec![1.0], &[1]);
        let w2 = tensor(vec![1.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w1, &b1, &w2]).unwrap();

        for _ in 0..2 {
            let leaves = store.register_resident_params(&tape).unwrap();
            let x = tape.var(&tensor(vec![1.0], &[1, 1]));
            let y1 = store
                .linear_forward(&tape, &x, &leaves[0], Some(&leaves[1]))
                .unwrap();
            let y2 = store.linear_forward(&tape, &y1, &leaves[2], None).unwrap();
            let target = tape.var(&tensor(vec![0.0], &[1, 1]));
            let loss = y2.mse_loss(&target).unwrap();
            let grads = store.backward(&tape, &loss).unwrap();
            store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap();
        }

        // upload 回数の内訳: `new()` で連結パラメータ upload 1 回 +
        // `step()` 毎の grad upload 1 回 x 2 = 3 のはず。
        assert_eq!(
            call_count.load(Ordering::SeqCst),
            2,
            "sgd_step_device の起動回数はパラメータ件数(3)に依らず step 回数(2)と一致するはず"
        );
        assert_eq!(
            upload_count.load(Ordering::SeqCst),
            3,
            "upload 回数は new() の 1 回 + step() 毎の grad upload 1 回 x 2 = 3 のはず"
        );
    }

    /// #1023: 異なる shape の複数パラメータを連結しても、`sync_to_host`
    /// （`download_split` 経由）で登録順どおりの shape・値へ正しく復元
    /// できることを検証する（連結・分割の往復整合性）。numel 0 の
    /// パラメータを混ぜても他パラメータのオフセット計算が壊れないことも
    /// あわせて確認する。
    #[test]
    fn flat_layout_roundtrips_shapes_and_values() {
        let tape = simple_tape(None);
        let a = tensor(vec![1.0, 2.0, 3.0], &[3]);
        let empty = Tensor::<f32>::new(vec![], &[0]).unwrap();
        let b = tensor(vec![10.0, 20.0], &[1, 2]);
        let store = DeviceParamStore::new(&tape, &[&a, &empty, &b]).unwrap();
        assert_eq!(store.len(), 3);

        let synced = store.sync_to_host(&tape).unwrap();
        assert_eq!(synced[0].shape(), &[3]);
        assert_eq!(synced[0].as_slice().unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(synced[1].shape(), &[0]);
        assert_eq!(synced[2].shape(), &[1, 2]);
        assert_eq!(synced[2].as_slice().unwrap(), &[10.0, 20.0]);
    }

    /// #1023: `step()` の①事前検証フェーズ（勾配欠落）で拒否される場合、
    /// 連結先バッファへの `upload` が一切発生しないことを検証する
    /// （fail-closed。`step_with_missing_gradient_is_rejected` と同じ
    /// シナリオに `upload_count` の不変を追加した版。#1022 統合により
    /// `linear_forward` 経由で `Op::LinearResident` を forward してから
    /// 検証する形へ調整）。
    #[test]
    fn missing_gradient_is_rejected_before_any_upload() {
        let (tape, _call_count, upload_count) = tape_with_counters(None);
        let w = tensor(vec![1.0], &[1, 1]);
        let unused = tensor(vec![2.0], &[1, 1]);
        let mut store = DeviceParamStore::new(&tape, &[&w, &unused]).unwrap();
        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![1.0], &[1, 1]));
        // loss は leaves[0] のみに依存し、leaves[1]（`unused`）へは勾配が
        // 流れない。
        let pred = store.linear_forward(&tape, &x, &leaves[0], None).unwrap();
        let loss = pred.mse_loss(&pred).unwrap();
        let grads = store.backward(&tape, &loss).unwrap();
        let upload_before = upload_count.load(Ordering::SeqCst);

        let err = store.step(&tape, &grads, &SgdConfig::new(0.1)).unwrap_err();
        assert!(matches!(err, BackendError::MissingGradient(_)));
        assert_eq!(
            upload_count.load(Ordering::SeqCst),
            upload_before,
            "勾配欠落は upload 前に拒否されるはず"
        );
    }

    /// イシュー #1044: `linear_forward_with_activation(..., Activation::
    /// Relu)`（デバイス常駐 epilogue 融合）の勾配が、`linear_forward`
    /// （bias のみ融合）+ `Var::relu()`（別ノード）という非融合合成の
    /// 勾配とビット一致することを検証する（`Op::LinearResident` の VJP
    /// が `act == Relu` の場合に適用する `out_value > 0` マスクが、
    /// 非融合 `Op::Relu` の VJP と同じ勾配を返すことの実測確認。
    /// `MockDeviceOps::gemm_resident_rhs_act` は `BackendOps` の既定
    /// メソッド〈`gemm_resident_rhs` → `act == Relu` なら `self.relu`〉
    /// をそのまま使うため、フォワード値自体も両経路で一致する）。
    #[test]
    fn linear_forward_with_activation_relu_grad_matches_manual_relu_composition() {
        let fused_tape = simple_tape(None);
        let w = tensor(vec![1.0, -2.0, 0.5, 3.0], &[2, 2]);
        let b = tensor(vec![0.1, -0.1], &[2]);
        let x_data = tensor(vec![1.0, 2.0, -1.0, 0.5], &[2, 2]);

        let mut fused_store = DeviceParamStore::new(&fused_tape, &[&w, &b]).unwrap();
        let fused_leaves = fused_store.register_resident_params(&fused_tape).unwrap();
        let fused_x = fused_tape.var(&x_data);
        let fused_out = fused_store
            .linear_forward_with_activation(
                &fused_tape,
                &fused_x,
                &fused_leaves[0],
                Some(&fused_leaves[1]),
                Activation::Relu,
            )
            .unwrap();
        let fused_loss = fused_out.sum(None).unwrap();
        let fused_grads = fused_store.backward(&fused_tape, &fused_loss).unwrap();

        let manual_tape = simple_tape(None);
        let mut manual_store = DeviceParamStore::new(&manual_tape, &[&w, &b]).unwrap();
        let manual_leaves = manual_store.register_resident_params(&manual_tape).unwrap();
        let manual_x = manual_tape.var(&x_data);
        let manual_pre = manual_store
            .linear_forward(
                &manual_tape,
                &manual_x,
                &manual_leaves[0],
                Some(&manual_leaves[1]),
            )
            .unwrap();
        let manual_out = manual_pre.relu();
        let manual_loss = manual_out.sum(None).unwrap();
        let manual_grads = manual_store.backward(&manual_tape, &manual_loss).unwrap();

        assert_eq!(
            crate::eval::dense_vec(&fused_out.to_tensor()),
            crate::eval::dense_vec(&manual_out.to_tensor()),
            "融合・非融合で forward 出力がビット一致しない"
        );

        // `ResidentLeaf` は値アクセサを持たない不透明型（doc 参照）の
        // ため、勾配取得には `node_id` から `Var::from_raw` で `Var` を
        // 組み立てて `Gradients::get` に渡す（`node_id` は private
        // フィールドだが本 `mod tests` は同一モジュールの子孫として
        // アクセス可能）。
        let fused_w_grad = fused_grads
            .get(&Var::from_raw(&fused_tape, fused_leaves[0].node_id))
            .unwrap()
            .unwrap();
        let manual_w_grad = manual_grads
            .get(&Var::from_raw(&manual_tape, manual_leaves[0].node_id))
            .unwrap()
            .unwrap();
        assert_eq!(
            crate::eval::dense_vec(fused_w_grad),
            crate::eval::dense_vec(manual_w_grad),
            "weight 勾配が融合・非融合でビット一致しない"
        );

        let fused_b_grad = fused_grads
            .get(&Var::from_raw(&fused_tape, fused_leaves[1].node_id))
            .unwrap()
            .unwrap();
        let manual_b_grad = manual_grads
            .get(&Var::from_raw(&manual_tape, manual_leaves[1].node_id))
            .unwrap()
            .unwrap();
        assert_eq!(
            crate::eval::dense_vec(fused_b_grad),
            crate::eval::dense_vec(manual_b_grad),
            "bias 勾配が融合・非融合でビット一致しない"
        );
    }

    /// `BackendOps` の default メソッド（`gemm_bias_act`／`run_fused`）が
    /// `MockDeviceOps` に影響しないことのコンパイル時確認（object safety・
    /// `Activation`／`FusionPlan` の import が未使用にならないための
    /// 明示的な参照）。
    #[allow(dead_code)]
    fn assert_default_methods_exist(ops: &dyn BackendOps) {
        let a = Tensor::<f32>::scalar(1.0);
        let _ = ops.gemm_bias_act(&a, &a, None, Activation::None);
        let plan = FusionPlan::from_ops(
            vec![
                fandhe_ai_tensor_core::FusedOpKind::Input { leaf_index: 0 },
                fandhe_ai_tensor_core::FusedOpKind::Relu { input: 0 },
            ],
            vec![],
            fandhe_ai_tensor_core::DType::F32,
            1,
        );
        if let Ok(plan) = plan {
            let _ = ops.run_fused(&plan, &[&a]);
        }
    }

    // --- AMP（イシュー #2181・`device_store/amp.rs`）単体テスト ---
    //
    // `step_amp`／`step_adam_amp`／`step_adamw_amp` は既存 `step`／
    // `step_adam`／`step_adamw` へ委譲するだけの薄いラッパーのため
    // （`device_store/amp.rs` モジュール doc「設計方針」参照）、ここでは
    // 「非 skip 時にホスト参照（unscale 済み plain step）と bit 完全
    // 一致する」「skip 時にパラメータ・optimizer 状態（Adam の bias
    // correction を含む）を一切進めず、pending だけを消費する」
    // 「skip 後の次回 backward・step が鮮度判定を誤らない」の 3 点を
    // 固定する。カーネル起動回数の非後退（CUDA Graph capture 等）は
    // 既存 `step_launches_sgd_kernel_exactly_once_regardless_of_param_count`
    // が非委譲の生 `step()` を通じて既に保証済みのため重複させない。
    use crate::nn::optim::amp::{GradScaler, GradScalerConfig};

    #[test]
    #[allow(deprecated)]
    fn step_amp_sgd_non_skip_matches_host_reference_bit_exact() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 2.0], &[2]);
        let mut amp_store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let amp_vars = amp_store.register_resident_leaves(&tape).unwrap();
        let target = tape.var(&tensor(vec![0.0, 0.0], &[2]));
        let loss = amp_vars[0].mse_loss(&target).unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig::default()).unwrap();
        let scaled_loss = scaler.scale_loss(&loss).unwrap();
        let grads = tape.backward(&scaled_loss).unwrap();
        let config = SgdConfig::new(0.1);
        let skipped = amp_store
            .step_amp(&tape, &grads, &config, &mut scaler)
            .unwrap();
        assert!(!skipped);
        // 非 skip では scale 自体は不変（`growth_interval` 既定 2000 に
        // 未到達）。`growth_tracker` のみ 1 進む。
        assert_eq!(scaler.scale(), GradScalerConfig::default().init_scale);
        assert_eq!(scaler.growth_tracker(), 1);
        let amp_result = amp_store.sync_to_host(&tape).unwrap();

        // ホスト参照: 無 scale の loss から同一初期値・同一 config で
        // plain `step()`（既存・無変更経路）を 1 回だけ適用する。
        let ref_tape = simple_tape(None);
        let ref_w = tensor(vec![1.0, 2.0], &[2]);
        let mut ref_store = DeviceParamStore::new(&ref_tape, &[&ref_w]).unwrap();
        let ref_vars = ref_store.register_resident_leaves(&ref_tape).unwrap();
        let ref_target = ref_tape.var(&tensor(vec![0.0, 0.0], &[2]));
        let ref_loss = ref_vars[0].mse_loss(&ref_target).unwrap();
        let ref_grads = ref_tape.backward(&ref_loss).unwrap();
        ref_store.step(&ref_tape, &ref_grads, &config).unwrap();
        let ref_result = ref_store.sync_to_host(&ref_tape).unwrap();

        assert_eq!(
            amp_result[0].host_slice(),
            ref_result[0].host_slice(),
            "AMP 非 skip 経路がホスト参照（unscale 済み plain step）と bit 一致しない"
        );
    }

    #[test]
    #[allow(deprecated)]
    fn step_amp_skip_on_non_finite_leaves_params_and_step_count_unchanged_and_backoffs_scale() {
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 2.0], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let vars = store.register_resident_leaves(&tape).unwrap();
        // 巨大な target で backward 勾配自体を非有限（scale 後 f32 の
        // 表現域を超える）にする。実運用の f16 forward overflow を模した
        // 「scale 後に非有限になる」経路の代替（本モジュールは f16
        // forward を扱わないため、host 計算のみで overflow を再現する）。
        let target = tape.var(&tensor(vec![1.0e35, 1.0e35], &[2]));
        let loss = vars[0].mse_loss(&target).unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig::default()).unwrap();
        let scaled_loss = scaler.scale_loss(&loss).unwrap();
        let grads = tape.backward(&scaled_loss).unwrap();

        let before = store.sync_to_host(&tape).unwrap();
        let skipped = store
            .step_amp(&tape, &grads, &SgdConfig::new(0.1), &mut scaler)
            .unwrap();
        assert!(skipped, "巨大な勾配は非有限として skip されるはず");
        let after = store.sync_to_host(&tape).unwrap();
        assert_eq!(
            before[0].host_slice(),
            after[0].host_slice(),
            "skip 時はどのパラメータも更新されてはならない"
        );
        assert_eq!(
            scaler.scale(),
            GradScalerConfig::default().init_scale * GradScalerConfig::default().backoff_factor,
            "skip 後は scale が backoff_factor 倍される"
        );
        assert_eq!(scaler.growth_tracker(), 0);

        // pending は skip 時に消費されるため、次回登録が
        // `PendingForwardUnconsumed` にならず成功することで確認する
        // （`abandon_pending_forward` と同じ契約。モジュール doc「skip
        // 時の状態遷移契約」参照）。
        let reregistered = store.register_resident_leaves(&tape);
        assert!(
            reregistered.is_ok(),
            "skip は pending を消費し次回登録を妨げてはならない"
        );
    }

    #[test]
    #[allow(deprecated)]
    fn step_adam_amp_skip_does_not_touch_params_or_advance_state() {
        // `MockDeviceOps`（既定）は `adam_step_device` を実装しない
        // （`step_adam_unsupported_backend_does_not_poison_store` 参照）
        // ため、本テストは「skip 経路がカーネルへ一切到達しないこと」を
        // 実測できる（非 skip なら `Unsupported` エラーで即座に判明する）。
        // Adam の bias correction（`t`）が skip 分だけ余計に進まない
        // ことの厳密な bit 一致確認（`.claude/rules/coding-rust.md`
        // 「テスト・ベンチ」）は、`adam_step_device` を実装する CPU
        // バックエンド実機側の facade 結合テスト
        // （`crates/facade/tests/device_param_store_amp_train.rs`）で行う。
        let tape = simple_tape(None);
        let w = tensor(vec![1.0, 2.0], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w]).unwrap();
        let vars = store.register_resident_leaves(&tape).unwrap();
        let target = tape.var(&tensor(vec![1.0e35, 1.0e35], &[2]));
        let loss = vars[0].mse_loss(&target).unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig::default()).unwrap();
        let scaled_loss = scaler.scale_loss(&loss).unwrap();
        let grads = tape.backward(&scaled_loss).unwrap();
        let config = AdamConfig {
            lr: 0.1,
            ..Default::default()
        };

        let before = store.sync_to_host(&tape).unwrap();
        let skipped = store
            .step_adam_amp(&tape, &grads, &config, &mut scaler)
            .unwrap();
        assert!(skipped, "巨大な勾配は非有限として skip されるはず");
        let after = store.sync_to_host(&tape).unwrap();
        assert_eq!(
            before[0].host_slice(),
            after[0].host_slice(),
            "skip 時はどのパラメータも更新されてはならない"
        );
        assert_eq!(
            scaler.scale(),
            GradScalerConfig::default().init_scale * GradScalerConfig::default().backoff_factor
        );

        // pending 消費の確認（`step_amp` の同種テストと同じ契約）。
        let reregistered = store.register_resident_leaves(&tape);
        assert!(reregistered.is_ok());
    }

    #[test]
    #[allow(deprecated)]
    fn amp_skip_then_next_backward_step_still_fresh() {
        // イシュー #2181 実装計画「4. 常駐 forward の後に `scale_loss` が
        // スカラー葉を tape へ登録することの影響」・モジュール doc
        // 「勾配の鮮度への影響（A08）」の固定テスト。resident 経由の
        // 重み勾配充填（`fill_resident_weight_grad`）と host 経由の bias
        // 勾配が混在する `linear_forward` 経路で、AMP skip の直後に
        // 通常の（非 AMP）`step()` を行っても、`resident_filled_slots`
        // が stale 判定にならず正しく更新できることを検証する。
        let tape = Tape::new_with_ops(
            Box::new(MockDeviceOps::resident_capable()) as Box<dyn BackendOps + Send>
        );
        let w_init = tensor(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let b_init = tensor(vec![0.5, -0.5], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w_init, &b_init]).unwrap();

        let leaves = store.register_resident_params(&tape).unwrap();
        let x = tape.var(&tensor(vec![2.0, 3.0], &[1, 2]));
        // 非有限を誘発する巨大 target で 1 step 目を skip させる。
        let huge_target = tape.var(&tensor(vec![1.0e35, 1.0e35], &[1, 2]));
        let pred = store
            .linear_forward(&tape, &x, &leaves[0], Some(&leaves[1]))
            .unwrap();
        let loss = pred.mse_loss(&huge_target).unwrap();
        let mut scaler = GradScaler::new(GradScalerConfig::default()).unwrap();
        let scaled_loss = scaler.scale_loss(&loss).unwrap();
        let grads = store.backward(&tape, &scaled_loss).unwrap();
        let config = SgdConfig::new(0.1);
        let skipped = store.step_amp(&tape, &grads, &config, &mut scaler).unwrap();
        assert!(skipped);

        // 2 step 目は通常 target・非 AMP の素の `step()`。skip の残留
        // 状態（stale な鮮度判定・pending 不整合）があれば
        // `resident_filled_slots` の誤判定または `TapeMismatch`／
        // `PendingForwardUnconsumed` で失敗するはず。
        let leaves2 = store.register_resident_params(&tape).unwrap();
        let target2 = tape.var(&tensor(vec![10.0, 10.0], &[1, 2]));
        let pred2 = store
            .linear_forward(&tape, &x, &leaves2[0], Some(&leaves2[1]))
            .unwrap();
        let loss2 = pred2.mse_loss(&target2).unwrap();
        let grads2 = store.backward(&tape, &loss2).unwrap();
        store.step(&tape, &grads2, &config).unwrap();
        let after = store.sync_to_host(&tape).unwrap();
        assert_ne!(after[0].host_slice(), w_init.host_slice());
    }

    // --- DDP 勾配平均の結線（イシュー #3146・`device_store/distributed.rs`・
    // `crate::distributed::step`）単体テスト ---
    //
    // `autodiff` は `backend-cpu` に依存できないため `MockDeviceOps`（naive な CPU モック）で
    // 検証する。`new()` は resident 非対応、`resident_capable()` は resident 混在の経路。
    // 実 CPU バックエンドでの複数プロセス検証は #3148、facade 公開は #3147。
    // `MockDeviceOps` は `adam_step_device` を持たないため、Adam／AdamW は all-reduce 後に
    // 既存 `step_adam*` が返す `Unsupported` が素通しされることだけを確認する（数値は #3148）。
    mod ddp {
        use super::*;
        use crate::distributed::step::{step_adam, step_adamw, step_sgd};
        use crate::distributed::test_util::establish_group;
        use crate::distributed::{
            CollectiveOptions, DistributedError, DistributedStepError, RingCommunicator,
        };
        use fandhe_ai_tensor_core::tolerance::composite_close_f32;
        use std::thread;
        use std::time::{Duration, Instant};

        fn opts() -> CollectiveOptions {
            CollectiveOptions::default()
                .io_timeout(Duration::from_secs(2))
                .op_timeout(Duration::from_secs(8))
        }

        fn comm(links: crate::distributed::RingLinks) -> RingCommunicator {
            RingCommunicator::new(links, opts()).unwrap()
        }

        fn mk_tape(resident: bool) -> Tape {
            let ops: Box<dyn BackendOps + Send> = if resident {
                Box::new(MockDeviceOps::resident_capable())
            } else {
                Box::new(MockDeviceOps::new())
            };
            Tape::new_with_ops(ops)
        }

        fn init_params() -> (Tensor<f32>, Tensor<f32>) {
            (
                tensor(vec![0.5, -0.25, 0.75, 1.0], &[2, 2]),
                tensor(vec![0.1, -0.2], &[2]),
            )
        }

        /// 1 回の forward + backward（`mse_loss` の平均縮約）。`x`／`t` は `[rows, 2]`。
        fn fwd_bwd(tape: &Tape, store: &mut DeviceParamStore, x: &[f32], t: &[f32]) -> Gradients {
            let rows = x.len() / 2;
            let leaves = store.register_resident_params(tape).unwrap();
            let xv = tape.var(&tensor(x.to_vec(), &[rows, 2]));
            let tv = tape.var(&tensor(t.to_vec(), &[rows, 2]));
            let pred = store
                .linear_forward(tape, &xv, &leaves[0], Some(&leaves[1]))
                .unwrap();
            let loss = pred.mse_loss(&tv).unwrap();
            store.backward(tape, &loss).unwrap()
        }

        fn flat(store: &DeviceParamStore, tape: &Tape) -> Vec<f32> {
            store
                .sync_to_host(tape)
                .unwrap()
                .iter()
                .flat_map(|t| t.host_slice().to_vec())
                .collect()
        }

        fn bits(v: &[f32]) -> Vec<u32> {
            v.iter().map(|x| x.to_bits()).collect()
        }

        const X: [f32; 8] = [1.0, 2.0, -1.0, 0.5, 0.25, -2.0, 1.5, 1.0];
        const T: [f32; 8] = [0.0, 1.0, 2.0, -1.0, 0.5, 0.5, -0.5, 1.0];

        fn sgd_cfg() -> SgdConfig {
            let mut c = SgdConfig::new(0.05);
            c.momentum = 0.9;
            c
        }

        #[test]
        fn distributed_world_size_one_is_bit_identical_to_step() {
            for resident in [false, true] {
                let (w, b) = init_params();
                let tape_a = mk_tape(resident);
                let mut a = DeviceParamStore::new(&tape_a, &[&w, &b]).unwrap();
                let tape_b = mk_tape(resident);
                let mut s = DeviceParamStore::new(&tape_b, &[&w, &b]).unwrap();
                let mut c = comm(establish_group(1).pop().unwrap());
                for _ in 0..3 {
                    let ga = fwd_bwd(&tape_a, &mut a, &X, &T);
                    a.step(&tape_a, &ga, &sgd_cfg()).unwrap();
                    let gb = fwd_bwd(&tape_b, &mut s, &X, &T);
                    step_sgd(&mut s, &tape_b, &gb, &sgd_cfg(), &mut c).unwrap();
                    assert_eq!(
                        bits(&flat(&a, &tape_a)),
                        bits(&flat(&s, &tape_b)),
                        "resident={resident}"
                    );
                }
            }
        }

        #[test]
        fn distributed_world_size_one_adam_passes_through_to_existing_step() {
            let (w, b) = init_params();
            let tape = mk_tape(false);
            let mut s = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
            let mut c = comm(establish_group(1).pop().unwrap());
            let g = fwd_bwd(&tape, &mut s, &X, &T);
            let e1 = step_adam(&mut s, &tape, &g, &AdamConfig::default(), &mut c).unwrap_err();
            assert!(matches!(
                e1,
                DistributedStepError::Backend(BackendError::Unsupported(_))
            ));
            let e2 = step_adamw(&mut s, &tape, &g, &AdamWConfig::default(), &mut c).unwrap_err();
            assert!(matches!(
                e2,
                DistributedStepError::Backend(BackendError::Unsupported(_))
            ));
        }

        /// イシュー #3837: groups ありの store は distributed ステップを通信前に拒否し
        /// （world_size 1 の素通しより前）、pending を消費しない。
        #[test]
        fn distributed_rejects_param_groups_before_passthrough() {
            let (w, b) = init_params();
            let tape = mk_tape(false);
            let mut s = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
            s.slot_groups = Some(param_groups::SlotGroupTable::uniform_for_test(2, 0.1, 0.0));
            let mut c = comm(establish_group(1).pop().unwrap());
            let g = fwd_bwd(&tape, &mut s, &X, &T);
            let e = step_sgd(&mut s, &tape, &g, &sgd_cfg(), &mut c).unwrap_err();
            assert!(matches!(
                e,
                DistributedStepError::Backend(BackendError::InvalidArgument(_))
            ));
            // pending は未消費・store は poison されていない（groups を外せば通常 step が通る）。
            s.slot_groups = None;
            s.step(&tape, &g, &sgd_cfg()).unwrap();
        }

        /// 2 ランク（半分ずつ）の k ステップ後のパラメータ。rank0／rank1 の順。
        fn run_two_ranks(resident: bool, steps: usize) -> Vec<Vec<f32>> {
            let links = establish_group(2);
            thread::scope(|sc| {
                let hs: Vec<_> = links
                    .into_iter()
                    .enumerate()
                    .map(|(r, l)| {
                        sc.spawn(move || {
                            let (w, b) = init_params();
                            let tape = mk_tape(resident);
                            let mut st = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
                            let mut c = comm(l);
                            let (x, t) = (&X[r * 4..r * 4 + 4], &T[r * 4..r * 4 + 4]);
                            for _ in 0..steps {
                                let g = fwd_bwd(&tape, &mut st, x, t);
                                step_sgd(&mut st, &tape, &g, &sgd_cfg(), &mut c).unwrap();
                            }
                            flat(&st, &tape)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            })
        }

        #[test]
        fn distributed_two_ranks_half_batch_matches_full_batch() {
            for resident in [false, true] {
                let (w, b) = init_params();
                let tape = mk_tape(resident);
                let mut full = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
                for _ in 0..3 {
                    let g = fwd_bwd(&tape, &mut full, &X, &T);
                    full.step(&tape, &g, &sgd_cfg()).unwrap();
                }
                let want = flat(&full, &tape);
                let got = run_two_ranks(resident, 3);
                assert_eq!(bits(&got[0]), bits(&got[1]), "ランク間で bit 一致しない");
                for (g, w) in got[0].iter().zip(&want) {
                    assert!(
                        composite_close_f32(*g, *w),
                        "resident={resident} got={g} want={w}"
                    );
                }
            }
        }

        #[test]
        fn distributed_two_ranks_adam_surfaces_unsupported_after_all_reduce() {
            let links = establish_group(2);
            let errs: Vec<_> = thread::scope(|sc| {
                let hs: Vec<_> = links
                    .into_iter()
                    .enumerate()
                    .map(|(r, l)| {
                        sc.spawn(move || {
                            let (w, b) = init_params();
                            let tape = mk_tape(false);
                            let mut st = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
                            let mut c = comm(l);
                            let g =
                                fwd_bwd(&tape, &mut st, &X[r * 4..r * 4 + 4], &T[r * 4..r * 4 + 4]);
                            step_adam(&mut st, &tape, &g, &AdamConfig::default(), &mut c)
                                .unwrap_err()
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for e in errs {
                assert!(matches!(
                    e,
                    DistributedStepError::Backend(BackendError::Unsupported(_))
                ));
            }
        }

        #[test]
        fn distributed_peer_failure_leaves_params_untouched() {
            let mut links = establish_group(2);
            drop(links.pop());
            let mut c = comm(links.pop().unwrap());
            let (w, b) = init_params();
            let tape = mk_tape(false);
            let mut st = DeviceParamStore::new(&tape, &[&w, &b]).unwrap();
            let before = flat(&st, &tape);
            let g = fwd_bwd(&tape, &mut st, &X, &T);
            let t0 = Instant::now();
            let err = step_sgd(&mut st, &tape, &g, &sgd_cfg(), &mut c).unwrap_err();
            assert!(
                t0.elapsed() < Duration::from_secs(20),
                "ハングしてはならない"
            );
            assert!(
                matches!(
                    err,
                    DistributedStepError::Collective(
                        DistributedError::PeerDisconnected
                            | DistributedError::Timeout { .. }
                            | DistributedError::Io(_)
                    )
                ),
                "{err:?}"
            );
            assert_eq!(bits(&before), bits(&flat(&st, &tape)));
            assert!(c.is_poisoned());
            assert!(st.abandon_pending_forward(), "pending は消費されない");

            // poisoned な communicator は次のステップも更新せずに拒否する。
            let g2 = fwd_bwd(&tape, &mut st, &X, &T);
            let err2 = step_sgd(&mut st, &tape, &g2, &sgd_cfg(), &mut c).unwrap_err();
            assert!(matches!(
                err2,
                DistributedStepError::Collective(DistributedError::Poisoned)
            ));
            assert_eq!(bits(&before), bits(&flat(&st, &tape)));
        }

        /// 長さの異なる 3 パラメータで 1 ステップ。`comm` が `None` なら通常 `step`。
        #[allow(deprecated)]
        fn three_param_step(comm: Option<RingCommunicator>) -> Vec<f32> {
            let p0 = tensor(vec![1.0, 2.0, 3.0], &[3]);
            let p1 = tensor(vec![0.5, -0.5, 0.25, 4.0], &[2, 2]);
            let p2 = tensor(vec![-1.0, 0.0, 1.0, 2.0, 3.0], &[5]);
            let tape = mk_tape(false);
            let mut st = DeviceParamStore::new(&tape, &[&p0, &p1, &p2]).unwrap();
            let v = st.register_resident_leaves(&tape).unwrap();
            let t0 = tape.var(&tensor(vec![0.0; 3], &[3]));
            let t1 = tape.var(&tensor(vec![1.0; 4], &[2, 2]));
            let t2 = tape.var(&tensor(vec![-2.0; 5], &[5]));
            let loss = v[0]
                .mse_loss(&t0)
                .unwrap()
                .add(&v[1].mse_loss(&t1).unwrap())
                .unwrap()
                .add(&v[2].mse_loss(&t2).unwrap())
                .unwrap();
            let g = tape.backward(&loss).unwrap();
            let cfg = SgdConfig::new(0.1);
            match comm {
                Some(mut c) => step_sgd(&mut st, &tape, &g, &cfg, &mut c).unwrap(),
                None => st.step(&tape, &g, &cfg).unwrap(),
            }
            flat(&st, &tape)
        }

        #[test]
        fn distributed_flatten_order_matches_layout() {
            // 全ランク同じ入力なら平均 `(x+x)/2` は厳密に元の勾配と一致するため、通常 `step` と
            // bit 一致するはず（平坦化・分割の順序と shape を固定する）。
            let want = three_param_step(None);
            let links = establish_group(2);
            let got: Vec<Vec<f32>> = thread::scope(|sc| {
                let hs: Vec<_> = links
                    .into_iter()
                    .map(|l| sc.spawn(move || three_param_step(Some(comm(l)))))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert_eq!(bits(&got[0]), bits(&want));
            assert_eq!(bits(&got[1]), bits(&want));
        }
    }

    /// イシュー #3250 P2・P3: 常駐入力のチェーンはホスト入力版と bit 一致し、呼び出しの間に
    /// H2D を起こさず D2H は 1 回だけ。対照としてホスト入力版は H2D が 1 回（カウンタが常に 0 を
    /// 返す壊れ方を除く）。
    #[test]
    fn resident_chain_matches_host_chain_without_h2d() {
        let ops = MockDeviceOps::chain_capable();
        let upload = ops.upload_count.clone();
        let download = ops.download_counter();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w1 = tensor(vec![1.0, -2.0, 0.5, 1.0], &[2, 2]);
        let b1 = tensor(vec![0.1, -0.2], &[2]);
        let w2 = tensor(vec![2.0, 0.0, 0.0, 2.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w1, &b1, &w2]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps = vec![
            (&leaves[0], Some(&leaves[1]), Activation::Relu),
            (&leaves[2], None, Activation::None),
        ];
        let input = tensor(vec![1.0, -3.0, 2.0, 0.5], &[2, 2]);

        // 対照: ホスト入力版は呼び出しごとに upload が 1 回。
        let (u0, d0) = (
            upload.load(Ordering::SeqCst),
            download.load(Ordering::SeqCst),
        );
        let host = store.predict_device_chain(&tape, &input, &steps).unwrap();
        assert_eq!(upload.load(Ordering::SeqCst) - u0, 1);
        assert_eq!(download.load(Ordering::SeqCst) - d0, 1);

        // 常駐入力: upload は窓の外の 1 回だけ。
        let handle = store.upload_resident_input(&tape, &input).unwrap();
        assert_eq!(handle.shape(), &[2, 2]);
        let (u1, d1) = (
            upload.load(Ordering::SeqCst),
            download.load(Ordering::SeqCst),
        );
        for _ in 0..2 {
            let got = store
                .predict_device_chain_resident(&tape, &handle, &steps)
                .unwrap();
            assert_eq!(got.shape(), host.shape());
            for (x, y) in got.as_slice().unwrap().iter().zip(host.as_slice().unwrap()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        assert_eq!(upload.load(Ordering::SeqCst) - u1, 0, "H2D must not happen");
        assert_eq!(download.load(Ordering::SeqCst) - d1, 2, "one D2H per call");
        assert!(!store.poisoned.load(Ordering::SeqCst));
    }

    /// イシュー #3250 P3: 別 store・rank 不正・列数不一致・poison 済みは型付きエラー。
    #[test]
    fn resident_chain_rejects_foreign_store_bad_shape_and_poisoned() {
        let tape = Tape::new_with_ops(
            Box::new(MockDeviceOps::chain_capable()) as Box<dyn BackendOps + Send>
        );
        let w1 = tensor(vec![1.0, -2.0, 0.5, 1.0], &[2, 2]);
        let store = DeviceParamStore::new(&tape, &[&w1]).unwrap();
        let other = DeviceParamStore::new(&tape, &[&w1]).unwrap();
        let leaves = store.snapshot_resident_params(&tape).unwrap();
        let steps = vec![(&leaves[0], None, Activation::None)];

        let foreign = other
            .upload_resident_input(&tape, &tensor(vec![1.0, 2.0], &[1, 2]))
            .unwrap();
        assert!(matches!(
            store.predict_device_chain_resident(&tape, &foreign, &steps),
            Err(BackendError::InvalidArgument(_))
        ));

        let rank1 = store
            .upload_resident_input(&tape, &tensor(vec![1.0, 2.0], &[2]))
            .unwrap();
        assert!(matches!(
            store.predict_device_chain_resident(&tape, &rank1, &steps),
            Err(BackendError::InvalidArgument(_))
        ));

        let wrong_k = store
            .upload_resident_input(&tape, &tensor(vec![1.0, 2.0, 3.0], &[1, 3]))
            .unwrap();
        assert!(matches!(
            store.predict_device_chain_resident(&tape, &wrong_k, &steps),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 拒否しても store は壊れない。
        let ok = store
            .upload_resident_input(&tape, &tensor(vec![1.0, 2.0], &[1, 2]))
            .unwrap();
        assert!(
            store
                .predict_device_chain_resident(&tape, &ok, &steps)
                .is_ok()
        );

        store.poisoned.store(true, Ordering::SeqCst);
        assert!(matches!(
            store.predict_device_chain_resident(&tape, &ok, &steps),
            Err(BackendError::StorePoisoned)
        ));
        assert!(matches!(
            store.upload_resident_input(&tape, &tensor(vec![1.0, 2.0], &[1, 2])),
            Err(BackendError::StorePoisoned)
        ));
    }

    /// イシュー #3250 P4: 常駐入力の行列積は呼び出しの間に H2D を起こさず D2H は 1 回。
    /// shape 不一致は型付きエラー（非対応バックエンドの `Unsupported` は `gemm_device` の既定実装が返す）。
    #[test]
    fn matmul_resident_has_no_h2d_and_rejects_bad_operands() {
        use crate::optim::resident_input::matmul_resident;
        let ops = MockDeviceOps::chain_capable();
        let upload = ops.upload_count.clone();
        let download = ops.download_counter();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let store = DeviceParamStore::new(&tape, &[&tensor(vec![1.0], &[1, 1])]).unwrap();
        let a = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = tensor(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
        let ah = store.upload_resident_input(&tape, &a).unwrap();
        let bh = store.upload_resident_input(&tape, &b).unwrap();
        let (u, d) = (
            upload.load(Ordering::SeqCst),
            download.load(Ordering::SeqCst),
        );
        let got = matmul_resident(&tape, &ah, &bh).unwrap();
        assert_eq!(upload.load(Ordering::SeqCst) - u, 0);
        assert_eq!(download.load(Ordering::SeqCst) - d, 1);
        assert_eq!(got.as_slice().unwrap(), &[4.0, 5.0, 10.0, 11.0]);

        assert!(matches!(
            matmul_resident(&tape, &ah, &ah),
            Err(BackendError::ShapeMismatch(_))
        ));
        let v = store
            .upload_resident_input(&tape, &tensor(vec![1.0], &[1]))
            .unwrap();
        assert!(matches!(
            matmul_resident(&tape, &v, &bh),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    /// イシュー #3246: `Op::LinearResident` の d_input GEMM が、入力が
    /// `requires_grad=false` のときだけ省かれることと、省いても weight・bias
    /// の勾配（更新後パラメータ）が bit 同一であることを検証する共通ヘルパー。
    /// `mode`: 0 = `var`、1 = `var_no_grad`、2 = `var_no_grad` + `reshape`。
    /// 戻り値は (更新後パラメータ全要素の bit 列, `gemm_resident_lhs` 回数,
    /// 入力に対する `Gradients::get` の結果が `GradientTrackingDisabled` か)。
    fn nograd_dinput_run(ops: MockDeviceOps, mode: u8) -> (Vec<u32>, usize, bool) {
        let counter = ops.resident_lhs_count.clone();
        let tape = Tape::new_with_ops(Box::new(ops) as Box<dyn BackendOps + Send>);
        let w1 = tensor(vec![0.5, -0.25, 0.75, 0.1, -0.6, 0.3], &[2, 3]);
        let b1 = tensor(vec![0.1, -0.2, 0.05], &[3]);
        let w2 = tensor(vec![0.4, -0.3, 0.2, 0.9, -0.1, 0.6], &[3, 2]);
        let b2 = tensor(vec![0.0, 0.3], &[2]);
        let mut store = DeviceParamStore::new(&tape, &[&w1, &b1, &w2, &b2]).unwrap();
        let config = SgdConfig::new(0.05);
        let mut disabled = false;
        for _ in 0..3 {
            let leaves = store.register_resident_params(&tape).unwrap();
            let xv = tensor(vec![1.0, -2.0, 0.5, 3.0], &[2, 2]);
            let x = if mode == 0 {
                tape.var(&xv)
            } else {
                tape.var_no_grad(&xv)
            };
            let xin = if mode == 2 {
                x.reshape(&[2, 2]).unwrap()
            } else {
                x
            };
            let target = tape.var(&tensor(vec![1.0, 0.0, -1.0, 2.0], &[2, 2]));
            let h = store
                .linear_forward(&tape, &xin, &leaves[0], Some(&leaves[1]))
                .unwrap();
            let out = store
                .linear_forward(&tape, &h.relu(), &leaves[2], Some(&leaves[3]))
                .unwrap();
            let loss = out.mse_loss(&target).unwrap();
            let grads = store.backward(&tape, &loss).unwrap();
            disabled = matches!(grads.get(&x), Err(AutodiffError::GradientTrackingDisabled));
            store.step(&tape, &grads, &config).unwrap();
        }
        let synced = store.sync_to_host(&tape).unwrap();
        let bits: Vec<u32> = synced
            .iter()
            .flat_map(|t| {
                t.contiguous()
                    .as_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            })
            .collect();
        (bits, counter.load(Ordering::SeqCst), disabled)
    }

    #[test]
    fn linear_resident_skips_dinput_gemm_for_no_grad_input() {
        let (_, with_grad, dis0) = nograd_dinput_run(MockDeviceOps::resident_capable(), 0);
        let (_, no_grad, dis1) = nograd_dinput_run(MockDeviceOps::resident_capable(), 1);
        // 3 step × (var: 2 層分 / var_no_grad: 第 2 層のみ)
        assert_eq!(with_grad, 6);
        assert_eq!(no_grad, 3);
        assert!(!dis0, "var 入力は勾配が返る");
        assert!(dis1, "var_no_grad 入力の get は GradientTrackingDisabled");
    }

    #[test]
    fn linear_resident_no_grad_input_grads_and_params_bit_identical() {
        for make in [MockDeviceOps::resident_capable, MockDeviceOps::new] {
            let (a, _, _) = nograd_dinput_run(make(), 0);
            let (b, _, _) = nograd_dinput_run(make(), 1);
            assert_eq!(a, b, "d_input 省略で weight/bias 更新が bit 一致しない");
            let init_bits = [0.5f32, -0.25, 0.75, 0.1, -0.6, 0.3].map(f32::to_bits);
            assert_ne!(&a[..6], &init_bits[..], "退化比較（更新なし）");
        }
    }

    #[test]
    fn linear_resident_no_grad_input_through_view_skips_dinput() {
        let (a, c0, _) = nograd_dinput_run(MockDeviceOps::resident_capable(), 0);
        let (b, c2, dis) = nograd_dinput_run(MockDeviceOps::resident_capable(), 2);
        assert_eq!(a, b);
        assert_eq!(c0, 6);
        assert_eq!(c2, 3);
        assert!(
            dis,
            "view 経由の var_no_grad 入力の get は GradientTrackingDisabled"
        );
    }
}
