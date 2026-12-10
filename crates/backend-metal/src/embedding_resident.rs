//! 常駐学習チェーンの Embedding 部品（forward・backward）の起動 API（イシュー #4517・親 #4488）。
//!
//! `ops.rs::MetalBackendOps::embedding_{forward,backward}_device_tracked` が呼ぶ。
//! `cross_entropy.rs::MetalCrossEntropy` と同型の encode-only 部品で、`MetalBuffer` を受けて
//! **encode のみ（wait 0）** を行い、読み戻さない。カーネルは `shaders/embedding_resident.metal`
//! （新設の MSL。既存の `.metal` は変更しない）。
//!
//! # 同期（wait）の契約
//! 通常時の待機は 0 回。出力・scratch の確保が失敗（OOM 等）したときだけ `MetalAllocator::release_cached()`
//! 経由で先行バッチの完了待ちが発生する（`cross_entropy.rs` と同じ例外）。
//!
//! # 不正 id の失敗通知
//! カーネルは不正 id で `status` へ 1 を書き NaN を出力する。`status`（`MetalIndexBuffer` 1 要素・0 初期化）を
//! [`MetalContext::encode_with_status`] へ渡し、同期完了時に非 0 なら `token` へ `InvalidArgument` が登録される。
//!
//! # 入力の前提
//! 形状・offset・範囲・上限の検査は呼び出し側が [`crate::embedding_device_model`] の `plan_*` で済ませ、
//! 本モジュールは検査済みプランの不変条件とバッファ実長の再検証（fail-closed）を encode 前に行う
//! （REQ-8。カーネル側の手動境界チェックも維持する。各バッファの実長を終端引数として渡す）。引数の結線は既存の安全ヘルパ（`encoder_args`）
//! だけを使い、新規 `unsafe` を持たない。

use fandhe_ai_tensor_core::DispatchFailureCell;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::embedding_device_model::{EmbBackwardPlan, EmbForwardPlan};
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};

/// `shaders/embedding_resident.metal`（forward と旧 backward・共有ヘルパ）の後ろへ
/// `shaders/embedding_backward_rowscan.metal`（行走査版 backward）を連結した 1 ライブラリのソース。
const EMB_MSL_SRC: &str = concat!(
    include_str!("shaders/embedding_resident.metal"),
    "\n",
    include_str!("shaders/embedding_backward_rowscan.metal")
);

/// 行走査カーネルの simdgroup 幅（列ブロック幅・threadgroup 幅）。MSL の `tg_threads != 32u` と同値。
const EMB_ROWSCAN_WIDTH: usize = 32;

/// 1 threadgroup あたりのスレッド数の上限（パイプラインの `maxTotalThreadsPerThreadgroup` で clamp する）。
const EMB_THREADGROUP_WIDTH: usize = 256;

/// Embedding のカーネル（forward・backward。いずれも f32）のコンパイル済みパイプライン。
pub struct MetalEmbeddingResident {
    forward_f32: objc2::rc::Retained<MtlPipeline>,
    /// 本番の backward（行走査版 `embedding_bwd_rowscan_f32`）。
    backward_rowscan_f32: objc2::rc::Retained<MtlPipeline>,
    /// 旧 backward（1 スレッド 1 要素）。実機 A/B の oracle で、テストだけが使う。
    #[cfg(all(test, target_os = "macos"))]
    backward_reference_f32: objc2::rc::Retained<MtlPipeline>,
}

fn invalid(detail: String) -> MetalError {
    MetalError::InvalidElementwiseShape { detail }
}

/// バッファ実長（要素数）を MSL の終端引数（`uint`）へ。`u32` を超える長さは飽和させる
/// （カーネルの添字は `u32` の `offset + 要素` で、ホストが `u32::MAX` 以内を検証済みのため緩みにならない）。
fn end_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// forward の 1 回の起動で結線するバッファ（`ids`・`weight`・出力 `[m, D]`）。
#[derive(Clone, Copy)]
pub(crate) struct EmbForwardBuffers<'a> {
    pub(crate) ids: &'a MetalBuffer,
    pub(crate) weight: &'a MetalBuffer,
    pub(crate) out: &'a MetalBuffer,
}

/// backward の 1 回の起動で結線するバッファ（`ids`・`g`・`grad`）。
#[derive(Clone, Copy)]
pub(crate) struct EmbBackwardBuffers<'a> {
    pub(crate) ids: &'a MetalBuffer,
    pub(crate) g: &'a MetalBuffer,
    pub(crate) grad: &'a MetalBuffer,
}

/// 1 スレッド 1 要素の 1 次元ディスパッチ（`n` 要素・幅は `width`）。
fn dispatch_elements(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    n: usize,
) {
    let width = EMB_THREADGROUP_WIDTH
        .min(pipeline.maxTotalThreadsPerThreadgroup())
        .max(1);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: n.div_ceil(width),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width,
            height: 1,
            depth: 1,
        },
    );
}

/// 行走査版の dispatch。グリッドは `(v 行, ceil(d / 32) 列ブロック)` の threadgroup、幅は 32。
fn dispatch_rowscan(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, v: usize, d: usize) {
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: v,
            height: d.div_ceil(EMB_ROWSCAN_WIDTH),
            depth: 1,
        },
        MTLSize {
            width: EMB_ROWSCAN_WIDTH,
            height: 1,
            depth: 1,
        },
    );
}

impl MetalEmbeddingResident {
    /// `ctx` のデバイス上で 2 カーネルを実行時コンパイルしパイプラインを構築する
    /// （`cross_entropy.rs::MetalCrossEntropy::new` と同一手順。`pipeline::compile_options` = Safe / Precise）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(EMB_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        Ok(Self {
            forward_f32: pipeline::make_pipeline(ctx.device(), &library, "embedding_fwd_f32")?,
            backward_rowscan_f32: pipeline::make_pipeline(
                ctx.device(),
                &library,
                "embedding_bwd_rowscan_f32",
            )?,
            #[cfg(all(test, target_os = "macos"))]
            backward_reference_f32: pipeline::make_pipeline(
                ctx.device(),
                &library,
                "embedding_bwd_f32",
            )?,
        })
    }

    /// forward を encode する。**待たず・読み戻さない**。`plan.numel > 0` が前提（0 のときは呼び出し側が
    /// 起動しない）。不正 id があれば同期完了時に `token` へ `InvalidArgument` が登録される。
    pub(crate) fn encode_forward_tracked(
        &self,
        ctx: &MetalContext,
        plan: &EmbForwardPlan,
        bufs: EmbForwardBuffers<'_>,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let EmbForwardBuffers { ids, weight, out } = bufs;
        if plan.numel == 0
            || plan.d == 0
            || plan.numel != plan.m.saturating_mul(plan.d)
            || ids.len() < plan.ids_off.saturating_add(plan.m)
            || weight.len() < plan.w_off.saturating_add(plan.v.saturating_mul(plan.d))
            || out.len() < plan.numel
        {
            return Err(invalid(format!(
                "embedding_forward buffer/plan mismatch: m={}, d={}, v={}, ids_len={}, weight_len={}, \
                 out_len={}",
                plan.m,
                plan.d,
                plan.v,
                ids.len(),
                weight.len(),
                out.len()
            )));
        }
        let status = MetalIndexBuffer::new_with_u32(ctx, &[0u32])?; // 初期ゼロを確定
        ctx.encode_with_status(
            "embedding_fwd_f32",
            &[ids.raw(), weight.raw(), out.raw()],
            token,
            status,
            |encoder, status_raw| {
                encoder.setComputePipelineState(&self.forward_f32);
                set_buffer_arg(encoder, ids.raw(), 0);
                set_buffer_arg(encoder, weight.raw(), 1);
                set_buffer_arg(encoder, out.raw(), 2);
                set_buffer_arg(encoder, status_raw, 3);
                set_u32_args(
                    encoder,
                    &[
                        plan.m as u32,
                        plan.d as u32,
                        plan.v as u32,
                        plan.ids_off as u32,
                        plan.w_off as u32,
                        // 終端（要素単位のバッファ実長。MSL の `ids_end`・`w_end`・`out_end`）。
                        end_u32(ids.len()),
                        end_u32(weight.len()),
                        end_u32(out.len()),
                    ],
                    4,
                );
                dispatch_elements(encoder, &self.forward_f32, plan.numel);
            },
        )
    }

    /// backward（行走査版）を encode する。待たず・読み戻さない。`plan.total > 0` が前提。`m == 0` のときは
    /// 呼び出し側が ids・g に 1 要素のダミーを結線する（カーネルは読まない）。
    /// パイプラインの `threadExecutionWidth` が 32 でなければ起動せず `Err`（fail-closed）。
    pub(crate) fn encode_backward_tracked(
        &self,
        ctx: &MetalContext,
        plan: &EmbBackwardPlan,
        bufs: EmbBackwardBuffers<'_>,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        self.encode_backward_with(ctx, plan, bufs, token, &self.backward_rowscan_f32, true)
    }

    /// 旧カーネル（1 スレッド 1 要素）での backward。実機 A/B の oracle。
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn encode_backward_reference_tracked(
        &self,
        ctx: &MetalContext,
        plan: &EmbBackwardPlan,
        bufs: EmbBackwardBuffers<'_>,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        self.encode_backward_with(ctx, plan, bufs, token, &self.backward_reference_f32, false)
    }

    fn encode_backward_with(
        &self,
        ctx: &MetalContext,
        plan: &EmbBackwardPlan,
        bufs: EmbBackwardBuffers<'_>,
        token: &DispatchFailureCell,
        pipeline: &MtlPipeline,
        rowscan: bool,
    ) -> Result<(), MetalError> {
        let EmbBackwardBuffers { ids, g, grad } = bufs;
        let g_numel = plan.m.saturating_mul(plan.d);
        // `m == 0` では ids・g にダミー（長さ 1）を結線するため、長さ検査の前に offset を 0 へ正規化する
        // （元の offset のままだと有効な空ビューが誤って buffer/plan mismatch になる）。
        let (ids_off, g_off) = if plan.m == 0 {
            (0, 0)
        } else {
            (plan.ids_off, plan.g_off)
        };
        if plan.total == 0
            || plan.d == 0
            || plan.total != plan.v.saturating_mul(plan.d)
            || ids.len() < ids_off.saturating_add(plan.m).max(usize::from(plan.m == 0))
            || g.len() < g_off.saturating_add(g_numel).max(usize::from(g_numel == 0))
            || grad.len() < plan.grad_off.saturating_add(plan.total)
        {
            return Err(invalid(format!(
                "embedding_backward buffer/plan mismatch: m={}, d={}, v={}, ids_len={}, g_len={}, \
                 grad_len={}",
                plan.m,
                plan.d,
                plan.v,
                ids.len(),
                g.len(),
                grad.len()
            )));
        }
        if rowscan && pipeline.threadExecutionWidth() != EMB_ROWSCAN_WIDTH {
            return Err(invalid(format!(
                "embedding_backward rowscan requires threadExecutionWidth == {EMB_ROWSCAN_WIDTH}, got {}",
                pipeline.threadExecutionWidth()
            )));
        }
        let status = MetalIndexBuffer::new_with_u32(ctx, &[0u32])?;
        ctx.encode_with_status(
            if rowscan {
                "embedding_bwd_rowscan_f32"
            } else {
                "embedding_bwd_f32"
            },
            &[ids.raw(), g.raw(), grad.raw()],
            token,
            status,
            |encoder, status_raw| {
                encoder.setComputePipelineState(pipeline);
                set_buffer_arg(encoder, ids.raw(), 0);
                set_buffer_arg(encoder, g.raw(), 1);
                set_buffer_arg(encoder, grad.raw(), 2);
                set_buffer_arg(encoder, status_raw, 3);
                set_u32_args(
                    encoder,
                    &[
                        plan.m as u32,
                        plan.d as u32,
                        plan.v as u32,
                        ids_off as u32,
                        g_off as u32,
                        plan.grad_off as u32,
                        u32::from(plan.transposed),
                        u32::from(plan.padding.is_some()),
                        plan.padding.unwrap_or(0) as u32,
                        // 終端（要素単位のバッファ実長。MSL の `ids_end`・`g_end`・`grad_end`）。
                        end_u32(ids.len()),
                        end_u32(g.len()),
                        end_u32(grad.len()),
                    ],
                    4,
                );
                if rowscan {
                    dispatch_rowscan(encoder, plan.v, plan.d);
                } else {
                    dispatch_elements(encoder, pipeline, plan.total);
                }
            },
        )
    }
}
