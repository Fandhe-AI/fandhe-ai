//! CrossEntropy（mean）部品の起動 API（イシュー #4365。常駐学習チェーンの CE を Metal で動かす）。
//!
//! `ops.rs::MetalBackendOps::cross_entropy_loss_device_tracked`／
//! `cross_entropy_loss_backward_device_tracked` が呼ぶ。`mse.rs::MetalMse` の encode-only 部品
//! （`encode_mse_*_tracked`）と同型で、`MetalBuffer` を受けて **encode のみ（wait 0）** を行い、
//! 読み戻さない。CPU 部品（`backend-cpu::ops_train_chain_parts`）へ演算順を逐語で揃えた MSL
//! （`shaders/cross_entropy.metal`）を使う。
//!
//! # 同期（wait）の契約
//! 通常時の待機は 0 回（encode のみ）。ただし行損失用プールの確保と forward／backward の出力確保は、
//! 初回確保に失敗（OOM 等）すると `MetalAllocator::release_cached()` から `synchronize()` を呼んで
//! 再試行するため、**確保失敗時に限り**先行バッチの完了待ちが発生する（例外）。この例外は
//! `mse.rs` の部品と同じ設計であり、正常系の wait 0 を損なわない。
//!
//! # 不正 target の失敗通知
//! カーネルは不正 target の行で `status` へ 1 を書き NaN を出力する。本モジュールは `status`
//! （`MetalIndexBuffer` 1 要素・0 初期化）を [`MetalContext::encode_with_status`] へ渡し、同期完了時に
//! 非 0 なら `token` へ `InvalidArgument` が登録される（`context.rs`・`batch_state.rs`）。
//!
//! # 入力の前提
//! 形状・要素数の検査（rank・targets shape・空形状・`m*C <= i32::MAX`）は呼び出し側が
//! [`crate::cross_entropy_model::plan_cross_entropy`] で済ませ、本モジュールは検査済みプランの
//! 不変条件の再検証とバッファ実長の検査（fail-closed）を encode 前に行う。カーネル側の手動境界
//! チェックも維持する（REQ-8）。backward の `scale` は有限であることが前提で、非有限は
//! `ops.rs` が [`crate::cross_entropy_model::require_finite_scale`] で encode の前に拒否する。
//!
//! 引数の結線は既存の安全ヘルパ（`encoder_args`）だけを使い、新規 `unsafe` を持たない。

use fandhe_ai_tensor_core::DispatchFailureCell;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::cross_entropy_model::CrossEntropyPlan;
use crate::encoder_args::{set_buffer_arg, set_u32_arg, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};

/// `shaders/cross_entropy.metal` のソース（3 カーネル）。
const CE_MSL_SRC: &str = include_str!("shaders/cross_entropy.metal");

/// 1 threadgroup あたりのスレッド数の上限（カーネルは幅に依存しない。パイプラインの
/// `maxTotalThreadsPerThreadgroup` で clamp する）。
const CE_THREADGROUP_WIDTH: usize = 256;

/// CE 3 カーネル（forward 2 段・backward 1 段。いずれも f32）のコンパイル済みパイプライン。
pub struct MetalCrossEntropy {
    row_loss_f32: objc2::rc::Retained<MtlPipeline>,
    finalize_f32: objc2::rc::Retained<MtlPipeline>,
    backward_f32: objc2::rc::Retained<MtlPipeline>,
}

fn invalid(detail: String) -> MetalError {
    MetalError::InvalidElementwiseShape { detail }
}

/// 1 回の起動で一緒に検証・結線する 3 つのバッファ参照（`logits`・`targets`・出力）。
/// forward（出力 = loss 1 要素）と backward（出力 = `dLogits`）で共通。引数の取り違えを型で減らし、
/// `encode_backward_tracked` の引数個数（clippy の `too_many_arguments`）を抑える。
#[derive(Clone, Copy)]
pub(crate) struct CeBuffers<'a> {
    pub(crate) logits: &'a MetalBuffer,
    pub(crate) targets: &'a MetalBuffer,
    pub(crate) out: &'a MetalBuffer,
}

/// プランの不変条件とバッファ実長を検査する（`logits >= m*C`・`targets >= m`・出力は `out_min` 以上）。
fn validate_lens(
    plan: &CrossEntropyPlan,
    bufs: CeBuffers<'_>,
    out_min: usize,
) -> Result<(), MetalError> {
    let CeBuffers {
        logits,
        targets,
        out,
    } = bufs;
    plan.validate().map_err(|e| invalid(e.to_string()))?;
    if logits.len() < plan.numel() || targets.len() < plan.m() || out.len() < out_min {
        return Err(invalid(format!(
            "cross_entropy buffer too small: m={}, c={}, logits_len={}, targets_len={}, \
             out_len={} (need >= {out_min})",
            plan.m(),
            plan.c(),
            logits.len(),
            targets.len(),
            out.len()
        )));
    }
    Ok(())
}

/// 1 スレッド 1 行の 1 次元ディスパッチ（`m` 行・幅は `width`）。
fn dispatch_rows(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    m: usize,
) {
    let width = CE_THREADGROUP_WIDTH
        .min(pipeline.maxTotalThreadsPerThreadgroup())
        .max(1);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: m.div_ceil(width),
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

impl MetalCrossEntropy {
    /// `ctx` のデバイス上で CE 3 カーネルを実行時コンパイルしパイプラインを構築する
    /// （`mse.rs::MetalMse::new` と同一手順。`pipeline::compile_options` = Safe / Precise）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(CE_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        Ok(Self {
            row_loss_f32: pipeline::make_pipeline(ctx.device(), &library, "ce_row_loss_f32")?,
            finalize_f32: pipeline::make_pipeline(ctx.device(), &library, "ce_finalize_f32")?,
            backward_f32: pipeline::make_pipeline(ctx.device(), &library, "ce_backward_f32")?,
        })
    }

    /// forward（2 段）を encode する。**待たず・読み戻さない**。`out` は 1 要素以上（`out[0]` に
    /// mean loss が入る）。行損失の作業バッファ（長さ `m`）は pool から確保する（未初期化でよい:
    /// `ce_row_loss_f32` が不正 target の行を含め全 `s < m` を必ず書く）。
    /// 不正 target があれば同期完了時に `token` へ `InvalidArgument` が登録される。
    pub(crate) fn encode_loss_tracked(
        &self,
        ctx: &MetalContext,
        plan: &CrossEntropyPlan,
        bufs: CeBuffers<'_>,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        validate_lens(plan, bufs, 1)?;
        let CeBuffers {
            logits,
            targets,
            out,
        } = bufs;
        let (m, c) = (plan.m(), plan.c());
        let row_loss = MetalBuffer::alloc_uninit_pooled(ctx, m)?;
        let status = MetalIndexBuffer::new_with_u32(ctx, &[0u32])?; // 初期ゼロを確定（new_zeroed_i32 は保証なし）

        ctx.encode_with_status(
            "ce_row_loss_f32",
            &[logits.raw(), targets.raw(), row_loss.raw()],
            token,
            status,
            |encoder, status_raw| {
                encoder.setComputePipelineState(&self.row_loss_f32);
                set_buffer_arg(encoder, logits.raw(), 0);
                set_buffer_arg(encoder, targets.raw(), 1);
                set_buffer_arg(encoder, row_loss.raw(), 2);
                set_buffer_arg(encoder, status_raw, 3);
                set_u32_args(encoder, &[m as u32, c as u32], 4);
                dispatch_rows(encoder, &self.row_loss_f32, m);
            },
        )?;
        ctx.encode(
            "ce_finalize_f32",
            &[row_loss.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.finalize_f32);
                set_buffer_arg(encoder, row_loss.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                set_u32_arg(encoder, m as u32, 2);
                // 単一 threadgroup・単一スレッド（行順の決定的な逐次加算。`shaders/cross_entropy.metal`）。
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                );
            },
        )?;
        Ok(())
    }

    /// backward（1 段）を encode する。待たず・読み戻さない。
    /// `scale` は `scale.to_bits()` を `u32` 引数で渡し MSL 側で `as_type<float>` する（新規 `unsafe`
    /// を作らない）。**`scale` は有限であること**: 非有限は呼び出し側（`ops.rs`）が
    /// [`crate::cross_entropy_model::require_finite_scale`] で encode の前に拒否済みで、カーネルは
    /// 非有限 `scale` の CPU 丸めを再現しない（所有者承認 2026-11-24・#4365）。不正 target の行は NaN を書き、
    /// 同期完了時に `token` へ失敗が登録される。`bufs.out` は `dLogits`（`m*C` 要素以上）。
    pub(crate) fn encode_backward_tracked(
        &self,
        ctx: &MetalContext,
        plan: &CrossEntropyPlan,
        bufs: CeBuffers<'_>,
        scale: f32,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        validate_lens(plan, bufs, plan.numel())?;
        let CeBuffers {
            logits,
            targets,
            out: dlogits,
        } = bufs;
        let (m, c) = (plan.m(), plan.c());
        let status = MetalIndexBuffer::new_with_u32(ctx, &[0u32])?; // 初期ゼロを確定（new_zeroed_i32 は保証なし）
        ctx.encode_with_status(
            "ce_backward_f32",
            &[logits.raw(), targets.raw(), dlogits.raw()],
            token,
            status,
            |encoder, status_raw| {
                encoder.setComputePipelineState(&self.backward_f32);
                set_buffer_arg(encoder, logits.raw(), 0);
                set_buffer_arg(encoder, targets.raw(), 1);
                set_buffer_arg(encoder, dlogits.raw(), 2);
                set_buffer_arg(encoder, status_raw, 3);
                set_u32_args(encoder, &[m as u32, c as u32, scale.to_bits()], 4);
                dispatch_rows(encoder, &self.backward_f32, m);
            },
        )?;
        Ok(())
    }
}
