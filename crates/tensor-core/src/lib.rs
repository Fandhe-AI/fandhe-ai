//! テンソル型・演算グラフ／カーネル融合機構の完全自作コア。
//!
//! 既存 ML フレームワークに依存せず、テンソルの形状・ストレージ表現と演算グラフを自作する
//! （REQ-1 v2。`.claude/rules/coding-rust.md`）。`autodiff` はこの上に動的テープを構築し、
//! `backend-cpu` / `backend-cuda` / `backend-metal` は演算グラフのノードを各カーネルへ変換して実行する。
//!
//! - `tensor`・`broadcast`: `Tensor<T>`（stride レイアウト・`Arc<Storage<T>>` 所有）と NumPy 互換ブロードキャスト（stride 0 の zero-copy view）。
//! - `ops_shape`: 演算実行時の shape 検査。`autodiff`・backend 入口の双方が使う純粋関数群。
//! - [`device`]・[`buffer`]: デバイス列挙・選択の共通 trait（[`device::DeviceProvider`]）と、確保・転送の入口（[`buffer::MemoryOps`]）。trait は本クレートに置き各バックエンドが実装する（`docs/public-api-design.md` §4）。
//! - [`backend_ops::BackendOps`]: ホスト常駐 `Tensor<f32>` ベースのカーネルディスパッチ。
//! - [`dispatch`]: 行列演算ユニット経路の決定的な GEMM ディスパッチ規則。利用者向けの切替 API ではない（`docs/dispatch-rules-design.md`）。
//! - [`typed`]: shape がコンパイル時に既知の固定次元層向けの const generics 型検証。基盤層の rank は実行時のまま。
//! - [`memory_stats`]・[`pool`]: アロケータ計測フックと、`MemoryOps` を包む opt-in のサイズクラス別バッファプール（総量上限・LRU 破棄つき。既定を無制限成長にしない）。
//! - `fusion`: elementwise 連鎖の融合 IR と検出（`pub(crate)`）。公開面は [`FusionPlan`] 等の DTO のみで、`autodiff` は [`FusionPlan::from_ops`] で直接組み立てる（`docs/fusion-graph-design.md`）。
//! - [`io`]: `Tensor<f32>` の `.npy`／`.npz` 読み書き。ホスト側のみで、ZIP・CRC-32・DEFLATE は自作（`docs/tensor-core-npy-npz-io-decision.md`）。
//! - [`rng`]・[`creation`]・[`data`]: ホスト側で完結する乱数（`manual_seed` 契約・[`rng::Generator`]・分布サンプラー）・決定的生成・DataLoader。`BackendOps`／`Op`／VJP は経由しない（`docs/rng-global-contract-design.md`）。
//! - `tensor_fmt`（非公開）: `Tensor<T>` の `Debug`／`Display`。出力要素数（`FMT_MAX_ELEMS`）と rank（`FMT_MAX_RENDER_RANK`）を制限し、巨大 shape でも出力サイズと走査コストが有界になる。
//!
//! 内部レイアウト型を公開面へ出さない（`AGENTS.md`「内部表現の公開 API への漏出は P1」）。`layout` は
//! `backend-metal` と `autodiff` に双子モジュールとして置き、変更時は両方へ反映する。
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
pub mod conv_pool_ref;
pub mod conv_transpose3d;
pub mod creation;
pub mod cumulative;
pub mod data;
pub mod device;
#[doc(hidden)]
pub mod diag_timer;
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
// プールの共通コアロジック（サイズクラス・フリーリスト・統計）。`backend-cuda`／`backend-metal` が
// 具体ハンドル型で組み立てるクレート横断の内部面で、サポート対象の公開 API ではない。公開契約は
// `PoolStats` の再エクスポートのみ（`docs/device-memory-pool-design.md` §3.1・§8）。
// `#[doc(hidden)]` で rustdoc から隠し、semver 互換性の対象外とする。
pub mod grad_reduce_ref;
#[doc(hidden)]
pub mod pool_core;
pub mod replay_parts;
pub mod replay_ref;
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
pub use replay_parts::{
    ColumnBlock, ConvPoolBackwardDeviceArgs, ConvPoolBranchBackwardArgs, ConvPoolBranchDeviceArgs,
    ConvPoolDxHits, ConvPoolForwardDeviceArgs, ConvPoolMultiBackwardArgs,
    EmbedConvPoolMultiForwardArgs, EmbeddingCsr, GemmNnDims, MULTI_FORWARD_BITS_BLOCK,
    MULTI_FORWARD_MAX_BRANCHES, MultiBranchLayout, MultiForwardLayout, NONFINITE_RAN_BIT,
    NonFiniteRange, RowFill, multi_forward_layout,
};
pub use stat_reduce::{QuantileInterpolation, StatReduceError};
// `half::f16`／`half::bf16` の再エクスポート。`Scalar` は `f32`／`f64`／`f16`／`bf16` に
// 封印され、`half` は公開面（`typed_ops_f16` 等の戻り値型）に既に露出している。
// 下流が `TypedOps<f16>` を実装するのに `half` への直接依存を足さずに済む。
pub use half::{bf16, f16};
// `MAX_FUSED_CHAIN_LEN`: `autodiff::tape` の push 時上限適用が参照する単一真実源。
// `RowFusionMeta`: 行方向 reduction＋broadcast 融合プランの行メタデータ（`axis`／`row_len`）。
// 1 パス／2 パス判定の閾値は backend 非依存層に置かず、各バックエンドの責務とする。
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
// `pool_core::SizeClassPoolConfig` は `pool::PoolConfig` と紛らわしいため非公開のまま
// （`pool_core.rs` モジュールコメント「命名の差異」参照）。再公開するのは
// `BackendOps::device_memory_pool_stats` の戻り値型 `PoolStats` のみ。
pub use pool_core::PoolStats;
pub use rng::{
    Generator, RngError, bernoulli, manual_seed, multinomial, normal, rand, randint, randn,
};
pub use scalar_op::{ScalarBinaryOp, ScalarOpKind, ScalarUnaryOp};
pub use tensor::Tensor;
pub use typed::{BatchedFeatures, FixedMat, FixedVec};
pub use typed_ops::TypedOps;
