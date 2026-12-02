//! ROCm（AMD GPU）バックエンドクレート。条件付き・実験的で、実機での実行確認は未実施。
//!
//! 役割: HIP ランタイムの有無を probe し、HIPRTC でコンパイルしたカーネルを実行する。
//! HIP/HIPRTC は `libloading` で実行時にロードし、`#[link]` を使わないため ROCm 非搭載環境でも
//! ビルド・テストが通る（cudarc の dynamic-loading と同じ cfg ベース方針。REQ-2・coding-rust.md）。
//!
//! 実装済みの演算（HIPRTC カーネル）。`BackendOps` の必須 9 メソッドの骨格は [`RocmBackendOps`] で、
//! 「結線済み」の項目はそのメソッドから実行される:
//! - GEMM（結線済み）: f32 タイル GEMM（`backend-cuda` の `TILED_F32` の移植）と、bias／ReLU の epilogue を
//!   足した融合版（[`RocmGemmBiasAct`]。主ループは前者とバイト同一で、常駐オペランドを download せずに計算する）。
//! - 縮約・softmax・loss・正規化（結線済み）: sum/max/min（[`RocmReduce`]）・argmax/argmin（[`RocmArgReduce`]。
//!   wave 幅非依存）・softmax／log_softmax（[`RocmSoftmax`]）・`log_softmax_backward`
//!   （[`RocmLogSoftmaxBackward`]。2 パス経路のみ）・loss 5 種と backward（`RocmLoss`。1 ソース 11 カーネル）・
//!   rmsnorm／layer_norm／batch_norm 系（[`RocmNorm`]）。wave 幅（32／64）は `WarpGeometry` から注入する。
//! - 畳み込み・pooling（結線済み）: `pad`（[`RocmConstantPad`]）・`im2col`／`col2im`（[`RocmIm2col`]）・
//!   `max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d`（[`RocmPooling`]）。wave 幅非依存で、
//!   col2im・avg 系は `double` アキュムレータ。
//! - 更新・RNN・KV（結線済み）: SGD・Adam/AdamW のデバイス常駐 in-place 更新（非公開の `RocmOptim` が
//!   同期実行。FMA は CPU の `mul_add` 箇所だけ `__builtin_fmaf`）、LSTM／GRU セル（[`RocmRnnCell`]。縮約を持たず
//!   wave 幅に依存しない）、デバイス常駐 KV（[`RocmPagedKv`]。縮約は thread 0 の逐次 max／和で wave 幅に
//!   依存せず、FMA は score・加重和の 2 か所だけ `__builtin_fmaf`）。
//! - 線形代数 6 演算（未結線）: 内部 opt-in ゲート（[`linalg`]。既定 OFF）の背後にある `f64` カーネルを
//!   `RocmLinalgLu`・`RocmLinalgFactor` が実行する。
//! - 添字系（未結線）: cumsum/cumprod（[`RocmScan`]）・gather/scatter/one_hot（[`RocmGatherScatter`]）・
//!   interpolate の nearest/bilinear（[`RocmInterpolate`]）・sort/topk（[`RocmSort`]）・unique
//!   （[`RocmUnique`]）。いずれもホストのスライスを受けて `Vec` を返す実行型。
//!
//! elementwise は `add`・`mul`・`relu`・`exp`・`tanh`・`where_cond`・`masked_fill`（[`RocmElementwise`]）、
//! `scalar_unary`／`scalar_binary`（[`RocmScalarOp`]）、融合
//! （[`RocmFusedElementwise`]。静的インタプリタカーネルで A03 を守る）の HIPRTC カーネルで、
//! `RocmBackendOps` へ結線した。いずれも `#pragma clang fp contract(off)` で FMA への暗黙縮約を止める。
//!
//! 設計の正本は `docs/backend-rocm-hip-ffi-decision.md`（FFI）と
//! `docs/backend-rocm-hiprtc-gemm-decision.md`（HIPRTC・GEMM・FMA・wave64）。
//! unsafe の監査記録は `docs/backend-rocm-unsafe-audit.md`。
//! facade が通常依存に持ち、`RocmDeviceProvider`・`RocmBackendOps` を結線済みだが、本クレートの型は
//! 再エクスポートしない（`api_surface.rs` の否定ガードで固定）。

mod arg_reduce;
#[cfg(test)]
mod arg_reduce_model;
mod buffer_handle;
mod constant_pad;
#[cfg(test)]
mod conv_pool_model;
mod device;
mod elementwise;
#[cfg(test)]
mod elementwise_model;
mod error;
#[cfg(test)]
mod fused_elementwise_model;
mod gather_scatter;
#[cfg(test)]
mod gather_scatter_model;
mod gemm;
mod gemm_bias_act;
#[cfg(test)]
mod gemm_model;
mod hip;
mod hiprtc;
mod im2col;
mod interpolate;
#[cfg(test)]
mod interpolate_model;
mod kernel_source;
mod kernels_arg_reduce;
mod kernels_constant_pad;
mod kernels_elementwise;
mod kernels_fused_elementwise;
mod kernels_gather_scatter;
mod kernels_gemm;
mod kernels_gemm_bias_act;
mod kernels_im2col;
mod kernels_interpolate;
mod kernels_linalg;
mod kernels_linalg_factor;
mod kernels_log_softmax_backward;
mod kernels_loss;
mod kernels_norm;
mod kernels_optim;
mod kernels_paged_kv;
mod kernels_pooling;
mod kernels_reduce;
mod kernels_rnn_cell;
mod kernels_scalar_op;
mod kernels_scan;
mod kernels_softmax;
mod kernels_sort;
mod kernels_unique;
mod launch;
pub mod linalg;
#[cfg(test)]
mod linalg_model;
mod loss;
#[cfg(test)]
mod loss_model;
mod module;
mod norm;
#[cfg(test)]
mod norm_model;
mod ops;
mod optim;
#[cfg(test)]
mod optim_model;
mod paged_kv;
#[cfg(test)]
mod paged_kv_model;
mod pooling;
mod reduce;
#[cfg(test)]
mod reduce_model;
mod rnn_cell;
#[cfg(test)]
mod rnn_cell_model;
mod scan;
#[cfg(test)]
mod scan_model;
mod shape_util;
mod softmax;
#[cfg(test)]
mod softmax_model;
mod sort;
#[cfg(test)]
mod sort_model;
mod target;
mod typed_buffer;
mod unique;
#[cfg(test)]
mod unique_model;
mod warp_geometry;
#[cfg(test)]
mod warp_model;

pub use arg_reduce::RocmArgReduce;
pub use constant_pad::RocmConstantPad;
pub use device::RocmDeviceProvider;
pub use elementwise::{RocmElementwise, RocmFusedElementwise, RocmScalarOp};
pub use error::RocmError;
pub use gather_scatter::{RocmGatherScatter, ScatterMode};
pub use gemm::RocmGemmF32;
pub use gemm_bias_act::RocmGemmBiasAct;
pub use im2col::RocmIm2col;
pub use interpolate::RocmInterpolate;
pub use kernels_gemm::{GemmF32Tile, GemmSource, render_gemm_f32_source};
pub use linalg::{LuSolveOutcome, RocmLinalgFactor, RocmLinalgLu};
pub use loss::RocmLoss;
pub use norm::{BatchNormTrainHost, LayerNormBackwardHost, RmsNormBackwardHost, RocmNorm};
pub use ops::RocmBackendOps;
pub use paged_kv::RocmPagedKv;
pub use pooling::RocmPooling;
pub use reduce::RocmReduce;
pub use rnn_cell::RocmRnnCell;
pub use scan::RocmScan;
pub use softmax::{RocmLogSoftmaxBackward, RocmSoftmax};
pub use sort::RocmSort;
pub use target::{GfxTarget, parse_gcn_arch_name};
pub use unique::RocmUnique;
pub use warp_geometry::{WarpDefines, WarpGeometry};

/// HIP ランタイムをロードでき、デバイスが 1 つ以上あるとき true。
///
/// ROCm 非搭載・ロード失敗・デバイス 0・非対応 OS ではすべて false を返し、panic しない。
/// HIPRTC の有無は含めない（コンパイル経路が型付きエラーを返す）。
pub fn is_available() -> bool {
    hip::load()
        .and_then(|rt| rt.device_count())
        .map(|n| n >= 1)
        .unwrap_or(false)
}
