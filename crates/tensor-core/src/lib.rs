//! テンソル型・演算グラフ／カーネル融合機構の完全自作コア。
//!
//! Burn 等の既存 ML フレームワークに依存せず、テンソルの形状・ストレージ表現と
//! 演算グラフ（カーネル融合機構）を本クレートで自作する（REQ-1 v2。
//! `.claude/rules/coding-rust.md`）。`autodiff` クレートはこのテンソル表現の上に
//! 動的テープを構築し、`backend-cpu` / `backend-cuda` / `backend-metal` は
//! ここで定義する演算グラフのノードを各バックエンドのカーネルへ変換して実行する。
//!
//! TASK-1.4a でテンソル型のデータ構造（`Tensor<T>` の stride レイアウト・
//! `Arc<Storage<T>>` 所有権モデル・生成系／zero-copy view API）を実装済み。
//! TASK-1.4b（#12）で NumPy 互換ブロードキャスト（`broadcast_shape`・
//! `Tensor::broadcast_to`／`broadcast_with`。stride 0 による zero-copy view）
//! を追加した。`ops_shape`（TASK-1.4c・#13）は matmul・elementwise・
//! reduction 等の演算実行時 shape 検査を、`autodiff`（`Var`）・backend
//! 入口（`DeviceBuffer`）の双方から再利用可能な純粋関数群として提供する。
//! PoC-v2-1 数値突合の総合テスト（TASK-1.4d・#14）は `tests/` に整備済み:
//! `tests/poc_v2_1_parity.rs` が PoC-v2-1 のテストベクタ移植・
//! `evidence/dump_case_512.bin` との数値突合（`docs/spec` submodule
//! checkout が必要なため `#[ignore]` でローカル実行に分離）を、
//! `tests/tensor_views.rs` が複数 API 組合せの統合テストを担う。
//! 演算グラフ本体（カーネル融合機構）は後続タスクで追加する（spec 根拠:
//! `docs/spec/05-tasks.md` TASK-1.4、`docs/public-api-design.md` §2）。
//!
//! `device`（TASK-1.9a・#44）は `backend-cpu`／`backend-cuda`／
//! `backend-metal` が実装するデバイス列挙・選択の共通 trait
//! （[`device::DeviceProvider`]）・共通型（[`device::Device`]・
//! [`device::DeviceInfo`]）・エラー型（[`device::BackendError`]）を提供する。
//! 3 バックエンドクレートはいずれも `tensor-core` に依存するため、trait
//! 定義をここに置き各バックエンド側で実装する依存逆転構成を取る
//! （`docs/public-api-design.md` §4）。
//!
//! `buffer`（TASK-1.9b・#45）はデバイス常駐バッファ（[`buffer::DeviceBuffer`]）
//! と、各バックエンドが実装する確保・アップロード・ダウンロードの共通
//! 入口（[`buffer::MemoryOps`]）を提供する。解放は各バックエンドの具体
//! ハンドル型（`Box<dyn buffer::BufferHandle>` の中身）の `Drop` に一本化
//! する（明示 `free()` API は設けない）。`backend_ops`（TASK-1.9c・#46）は
//! ホスト常駐 `Tensor<f32>` ベースのカーネルディスパッチ
//! （[`backend_ops::BackendOps`]・[`backend_ops::ops_for`]）を提供する。
//!
//! `dispatch`（TASK-11.2b・#68）は行列演算ユニット（CUDA Tensor Core・
//! Metal `simdgroup_matrix`）経路の決定的な自作ディスパッチ規則
//! （[`dispatch::select_gemm_kernel`]）を提供する。REQ-11 v2 が定める
//! 「利用者向け明示切替 API を提供しない」方針のとおり、本モジュールは
//! `backend-cuda`／`backend-metal` の GEMM 自動経路入口が内部で呼ぶ規則
//! エンジンであり、`tensor-core` の公開 API 利用者が直接切り替える経路
//! ではない（設計は `docs/dispatch-rules-design.md`〈#67〉、決定表は
//! `dispatch` モジュールのドキュメンテーションコメント参照）。
//!
//! `typed`（TASK-10.1b・#99）は基盤層（実行時 rank・shape）の上に積む
//! **後続レイヤー**として、コンパイル時に shape が既知の固定次元層
//! （全結合層の重み・bias 等）に限定した const generics 型レベル検証
//! （[`typed::FixedVec`]・[`typed::FixedMat`]・[`typed::BatchedFeatures`]）
//! を提供する（REQ-10。基盤層自体の rank は実行時のまま変更しない設計
//! 判断は §2.5 参照。`docs/public-api-design.md`）。
//!
//! `memory_stats`（TASK-14.1a・#174）はアロケータ計測フックの共通シグネチャ
//! （[`memory_stats::MemoryStats`]）と、`backend-cpu`／`backend-cuda`／
//! `backend-metal` が共通利用する計測実装（[`memory_stats::AllocationTracker`]・
//! [`memory_stats::TrackedAllocation`]）を提供する。`buffer::MemoryOps` とは
//! 独立したトレイトとして新設し、本イシューでは `backend-cpu` のみが実装する
//! （CUDA/Metal への組み込みは #175。REQ-14）。
//!
//! `pool`（TASK-#201・REQ-14 14-3）は既存 `MemoryOps` 実装を包む opt-in
//! デコレータ（[`pool::PooledMemory`]）として、サイズクラス別（バイトサイズ
//! 完全一致）バッファプールを提供する。総量上限・自動破棄（グローバル
//! LRU）を最初から組み込み、上限超過時の破棄が `memory_stats` の計測
//! （`allocated_bytes`／`peak_allocated_bytes`）へそのまま反映される設計
//! （v1 で GEMM 4096³ のピークメモリが理論値の約 17 倍に蓄積した教訓を
//! 踏まえ、既定を無制限成長にしない安全側判断。`pool` モジュールコメント
//! 参照）。
//!
//! `fusion`（TASK-12.1a・#161 の設計〈`docs/fusion-graph-design.md`〉を
//! TASK-12.1b・#162 で実装したもの）は演算グラフのカーネル融合機構
//! （REQ-12）の中間表現（elementwise 5 演算に閉じた `FusionGraph`）と、
//! 融合可能な elementwise 連鎖（4〜6 段程度）を検出する判定アルゴリズム
//! （`fusion::detect_fusion`）を提供する。`FusionGraph`／`detect_fusion`
//! は `pub(crate)`（設計書 §2.5「配置は `tensor-core` の 1 か所に閉じる」）
//! のまま変更しない。TASK-12.1c・#163 で融合カーネル生成向け公開 DTO
//! （[`FusionPlan`]・[`FusedOpKind`]・[`FusedNodeIndex`]・
//! [`FusionPlanError`]。下記 re-export）を追加した——`backend-cpu`／
//! `backend-cuda`／`backend-metal` が `pub(crate)` の内部融合 IR を経由
//! せず融合グラフの内容を読み取る唯一の経路である（設計書 §3.4）。
//! TASK-12.1d・#164 で `BackendOps::run_fused` trait メソッド追加・
//! `autodiff` 側の遅延評価統合（`crates/autodiff/src/tape.rs` の
//! `Tape::push_lazy`／`materialize_fallible`／`materialize_non_fallible`）
//! を実装した。`autodiff` は `tensor-core` 内部の `pub(crate)`
//! `FusionGraph`／`detect_fusion` を経由せず、自身が保持する遅延ノード
//! 連鎖を直接 `FusedOpKind` 列へ変換して [`FusionPlan::from_ops`] を
//! 呼ぶ構成のため（`tensor-core` → `autodiff` の逆依存を作れないため）、
//! `FusionGraph`／`detect_fusion` は本クレート内では `plan.rs` の
//! `#[cfg(test)]`（`from_segment` の単体テスト）からのみ使用される。
//!
//! `io`（イシュー #2189・親 #2131）は `Tensor<f32>` の NumPy 互換
//! `.npy`／`.npz` 形式読み書きをホスト側専用で提供する（[`io::npy`]・
//! [`io::npz`]・[`io::NpyError`]）。完全自作コア方針（REQ-1）に従い
//! ZIP コンテナ解析・CRC-32・DEFLATE 伸長を自作し（[`io::crc32`]・
//! [`io::inflate`] はいずれも `pub(crate)`）、依存は追加しない。GPU
//! カーネル・演算グラフ（`Op`／`BackendOps`）とは無関係な、ホスト常駐
//! テンソルに閉じた IO である。facade へは `fandhe_ai::interop::npy` の純
//! 再エクスポートとして公開済み（イシュー #2590。`Tensor` への inherent
//! メソッド追加は引き続きしない。`crates/facade/src/lib.rs::
//! NpyIoHoldDoctestGuard`・`docs/tensor-core-npy-npz-io-decision.md`）。
//!
//! `layout`（`backend-metal` 専用モジュール〈#1040〉の 2 次元 view 転置
//! 分類・先頭次元 collapse）は、イシュー #1046 で `autodiff::eval::matmul`
//! と共用するため一時的に本クレートへ移設したが、`pub mod layout` が
//! `fandhe-ai-tensor-core`（crates.io 公開クレート）の公開面へ内部
//! レイアウト型を露出させてしまう問題が codex-review で指摘された
//! （`#[doc(hidden)]` は rustdoc 表示を隠すのみで Rust の可視性・semver
//! 上の公開面は変えないため契約にできない。AGENTS.md「内部表現の公開
//! API への漏出は P1」。PR #1077）。そのため PR #1077 で `backend-metal`
//! （`crates/backend-metal/src/layout.rs`）・`autodiff`
//! （`crates/autodiff/src/layout.rs`）それぞれのクレート内非公開
//! モジュールへ分類ロジックを複製する形へ差し戻し、本クレートからは
//! `layout` モジュール自体を削除した。両モジュールは共通のシェーダ
//! 添字契約（`backend-metal::shaders::gemm.metal` の
//! `gemm_tiled_bias_act`）を正とする双子モジュールであり、変更する際は
//! 両方に反映する（設計判断の記録は `docs/matmul-vjp-zero-copy-decision.md`）。
//!
//! `rng`（イシュー #1724。親 #1602）は PyTorch `torch.manual_seed` 相当の
//! プロセスグローバルな決定的 RNG 契約（[`rng::manual_seed`]・
//! `rng::with_global_rng`）を提供する。`autodiff::nn::Linear::new(..,
//! seed)` 等の既存の個別シード API とは独立した別機構である。イシュー
//! #1725 で乱数テンソル生成本体（[`rng::randn`]／[`rng::rand`]／
//! [`rng::randint`]・[`rng::RngError`]）をホスト側だけで完結する形
//! （`BackendOps` 非経由。生成後は既存のアップロード経路がデバイスへ
//! 反映する）で実装済み（設計判断は `docs/rng-global-contract-design.md`）。
//! イシュー #2156 で確率分布サンプラー（[`rng::bernoulli`]／
//! [`rng::multinomial`]／[`rng::normal`]）と、グローバル状態と独立した
//! 乱数源 [`rng::Generator`] を実装済み（facade 公開はイシュー #2593 で承認形として実施済み。
//! `docs/rng-global-contract-design.md` §13）。
//!
//! `creation`（イシュー #1726。親 #1602）は `rng` の非乱数版カウンター
//! パートとして PyTorch `torch.arange`／`torch.linspace`／`torch.eye`／
//! `torch.zeros_like`／`torch.ones_like` 相当の決定的生成 API
//! （[`creation::arange`]／[`creation::linspace`]／[`creation::eye`]／
//! [`creation::zeros_like`]／[`creation::ones_like`]・
//! [`creation::CreationError`]）を提供する。同じくホスト側だけで完結し
//! `BackendOps`／`Op`／VJP を経由しない（設計判断は
//! `docs/rng-global-contract-design.md` §11）。
//!
//! `data`（イシュー #1615。親 #1602）は `rng`／`creation` と同じ
//! ホスト側完結レイヤーとして、PyTorch `torch.utils.data.Dataset`／
//! `DataLoader` 相当のバッチ供給ユーティリティ（[`data::Dataset`]・
//! [`data::TensorDataset`]・[`data::DataLoader`]・[`data::DataLoaderConfig`]・
//! [`data::Batches`]・[`data::DataError`]）を提供する。シャッフルは
//! `rng::with_global_rng`（`manual_seed` 契約）を消費する。`Op`／
//! `BackendOps`／VJP は追加しない（設計判断は
//! `docs/dataset-dataloader-design.md`）。
//!
//! `tensor_fmt`（非公開モジュール。イシュー #1754）は `Tensor<T>` の
//! `Debug`／`Display` 実装（打ち切り付きの値プレビュー）を提供する。
//! `Tape: Debug` の既存公開契約（`docs/public-api-design.md` §7）越しに
//! 巨大テンソルがダンプされても、総出力要素数がグローバル予算
//! （`FMT_MAX_ELEMS`）以下・rank が表示上限（`FMT_MAX_RENDER_RANK`）
//! 以下に強制されることで出力サイズ・走査コストの双方が shape に
//! 依らず有界であることを保証する（軸長のみに基づく打ち切りだけでは
//! 高階小軸長形状を打ち切れない穴があったため、コードレビュー
//! #1754 追加修正でグローバル予算・rank ガードを導入した。設計判断は
//! issue #1754 実装計画・PR 本文、詳細契約は `tensor_fmt` モジュール
//! doc 参照）。
// ホスト `Vec<f32>` の thread-local arena（#2104）。crate 間結線のための内部面で公開契約外。
pub mod adaptive_pool3d;
#[doc(hidden)]
pub mod alloc;
pub mod attention_grad_ref;
mod backend_ops;
pub mod binning;
mod broadcast;
pub mod buffer;
pub mod cast;
pub mod conv_transpose3d;
pub mod creation;
pub mod cumulative;
pub mod data;
pub mod device;
pub mod dispatch;
mod dispatch_failure;
mod element;
mod error;
pub mod fft;
pub mod fold;
pub mod fractional_max_pool;
mod fusion;
pub mod indexed_update;
pub mod interpolate;
pub mod io;
mod low_precision;
pub mod lrn;
pub mod max_unpool;
pub mod memory_stats;
mod ops_shape;
pub mod pad_modes;
pub mod paged_kv;
pub mod pool;
pub mod pool3d;
pub mod scalar_op;
pub mod stat_reduce;
pub mod tolerance;
// プールの共通コアロジック（サイズクラス・フリーリスト・統計）。`backend-cuda`／
// `backend-metal` が具体ハンドル型で実装を組み立てるためのクレート横断内部面で
// あり、サポート対象の公開 API ではない（PR #1063 codex-review P1 対応。公開契約
// は `PoolStats` の再エクスポートのみ。`docs/device-memory-pool-design.md` §3.1・
// §8。`#[doc(hidden)]` により docs.rs・rustdoc から隠し、semver 互換性の対象外で
// あることを明示する）。
pub mod grad_reduce_ref;
#[doc(hidden)]
pub mod pool_core;
pub mod rng;
pub mod row_norm_ref;
mod tensor;
mod tensor_fmt;
pub mod typed;
mod typed_ops;
pub mod weight_reparam;

pub use backend_ops::{
    ARGMAX_ROWS_MAX_CLASSES, Activation, AdagradStepConfig, AdagradStepSegment, AdamStepConfig,
    AdamStepKind, AdamStepSegment, BackendOps, BatchNormTrainOutput, BceKind, BinaryElementwiseOp,
    ChecksumReadout, Conv2dParams, Conv3dParams, DeviceChainScope, DeviceMatrixLayout, EighFactors,
    EmbeddingGradTarget, GemmChecksum, GruBackwardOutput, GruPointwiseOutput, HuberKind,
    InterpolateMode, KlDivTarget, LambMoments, LambStepConfig, LambStepSegment,
    LayerNormBackwardOutput, LstmPointwiseOutput, MatrixNormOrd, MhaBackwardGradOffsets,
    MhaForwardDeviceParams, MseReduction, Pool2dParams, QrFactors, RmsPropOptionalBuffers,
    RmsPropStepConfig, RmsPropStepSegment, ScatterReduce, SegmentKey, SegmentResource, SegmentRun,
    SgdStepConfig, SgdStepSegment, SlogdetFactors, SvdFactors, TrainChainCaptureLayer,
    TrainChainCapturePlan, UnaryElementwiseOp, UniqueExtOutput, VectorNormOrd, argmax_rows_plan,
    checked_gemm_batched_output_len, gemm_batched_via_per_batch_gemm,
    gemm_batched_via_per_batch_gemm_fp32_strict, normalize_batched_operand, ops_for,
};
pub use binning::BinningError;
pub use broadcast::broadcast_shape;
pub use buffer::{BufferHandle, DeviceBuffer, DeviceBufferView, MemoryOps};
pub use cast::{CastDType, CastElement, CastOps, cast_from_f32, cast_to_f32};
pub use creation::{CreationError, arange, eye, linspace, ones_like, zeros_like};
pub use device::{BackendError, Device, DeviceInfo, DeviceProvider, enumerate_all, select_from};
pub use dispatch::{DType, DeviceCaps, GemmShape, KernelKind, select_gemm_kernel};
pub use dispatch_failure::DispatchFailureCell;
pub use element::{Element, Scalar, ScalarDType};
pub use error::ShapeError;
pub use fft::{FftError, FftNorm, StftPadMode};
pub use indexed_update::ScatterReduceMode;
pub use pad_modes::{PadMode, PadModeError};
pub use paged_kv::{
    PAGED_ATTENTION_MAX_WORKSPACE_ELEMS, PAGED_KV_MAX_BLOCK_SIZE, PagedAttentionArgs,
    PagedAttentionPlan, PagedKvLayout, validate_paged_attention, validate_paged_kv_append,
};
pub use stat_reduce::{QuantileInterpolation, StatReduceError};
// `half::f16`／`half::bf16` の再エクスポート（イシュー #1960 codex-review
// 対応）。`Scalar`（`element.rs`）は sealed trait で実装対象を
// `f32`／`f64`／`half::f16`／`half::bf16` の 4 型に封印しており、本クレート
// は既に `half` を無条件の本番依存として使用している（`element.rs` の
// `impl Element for f16` 等）。`TypedOps<half::f16>` を実装する下流クレート
// （`crates/autodiff` のテスト用モック等）は `half::f16`/`half::bf16` の
// 具体型が必要になるが、`half` は承認済み依存区分（`.claude/rules/
// deps-policy.md` 数値型）の型であり本クレートの公開 API 面
// （`typed_ops_f16`／`typed_ops_bf16` の戻り値型）に既に露出しているため、
// ここでの再エクスポートは依存サーフェスの拡張ではなく既存公開面の型を
// 名指しできるようにする経路の追加に過ぎない。これにより下流クレートは
// `half` への新規直接 Cargo 依存を追加せずに `TypedOps<f16>`／
// `TypedOps<bf16>` を実装できる。
pub use half::{bf16, f16};
// `MAX_FUSED_CHAIN_LEN`（#404）: `fandhe_ai_autodiff::tape` の push 時上限適用が
// 参照する単一真実源（`fusion/detect.rs` の doc comment 参照）。
// `RowFusionMeta`（#588）: 行方向 reduction＋broadcast 融合プランの行
// メタデータ（`axis`／`row_len`。`fusion/plan.rs` の doc comment 参照）。
// 1 パス／2 パス判定の閾値定数（旧 `MAX_SINGLE_PASS_ROW_LEN`）は
// codex-review PR #687 P2 是正で backend 非依存層から削除済み
// （閾値判定は各バックエンドの責務。`RowFusionMeta` doc 参照）。
pub use fusion::{
    FusedNodeIndex, FusedOpKind, FusionPlan, FusionPlanError, MAX_FUSED_CHAIN_LEN,
    MAX_FUSED_SEGMENT_NODES, RowFusionMeta,
};
pub use interpolate::{
    BicubicTaps, BilinearCoord, ScaleFactorError, bicubic_blend, bicubic_src_taps, bilinear_blend,
    bilinear_scale, bilinear_src_coord, interpolate_size_from_scale_factor, linear_blend,
    nearest_exact_src_coord, trilinear_blend,
};
pub use low_precision::{
    add_low_precision, conv2d_forward_low_precision, exp_low_precision,
    linear_forward_low_precision, matmul_low_precision, mul_low_precision, relu_low_precision,
    tanh_low_precision,
};
pub use memory_stats::{AllocationTracker, MemoryStats, TrackedAllocation};
pub use ops_shape::{
    BatchedMatmulPlan, adaptive_pool2d_out_shape, adaptive_pool3d_out_shape, adaptive_window,
    batch_norm_layout, batched_matmul_plan, concat_out_shape, conv_out_len, conv_transpose_out_len,
    conv_transpose2d_out_shape, conv2d_out_shape, conv3d_out_shape, elementwise_out_shape,
    flatten_out_shape, gather_out_shape, gemm_out_shape, im2col_out_shape, im2col3d_out_shape,
    interpolate_out_shape, interpolate_out_shape_for_mode, matmul_out_shape, one_hot_out_shape,
    pad_out_shape, pool_out_len, pool2d_out_shape, reduce_out_shape, require_same_shape,
    row_norm_layout, row_softmax_layout, scatter_out_shape, sort_out_shape, topk_out_shape,
};
pub use pool::{PoolConfig, PoolZeroFill, PooledMemory};
// `pool_core::SizeClassPoolConfig` は `pool::PoolConfig`（crates.io 0.4.0
// 公開済み）と紛らわしい命名衝突を避けるため意図的に非公開のまま
// （`pool_core.rs` モジュールコメント「命名の差異」参照）。`PoolStats` の
// みを再公開する（`backend_ops::BackendOps::device_memory_pool_stats` の
// 戻り値型。CUDA〈#1020〉・Metal〈#1021〉共通の統計スナップショット型）。
pub use pool_core::PoolStats;
pub use rng::{
    Generator, RngError, bernoulli, manual_seed, multinomial, normal, rand, randint, randn,
};
pub use scalar_op::{ScalarBinaryOp, ScalarOpKind, ScalarUnaryOp};
pub use tensor::Tensor;
pub use typed::{BatchedFeatures, FixedMat, FixedVec};
pub use typed_ops::TypedOps;
