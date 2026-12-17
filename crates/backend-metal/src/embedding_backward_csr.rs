//! tape の Embedding 逆伝播（`BackendOps::embedding_backward`。#4838）の起動 API（macOS 限定）。
//!
//! `ops.rs::MetalBackendOps::embedding_backward` が、`embedding_backward_csr_model::plan_*` で検査・区間構築を
//! 済ませたうえで呼ぶ。カーネルは `shaders/embedding_backward_csr.metal`（新設）。
//! - 前提: プランは検査済みだが、本関数も長さ・区間の整合を独立に再検査する（多層防御・REQ-8）。
//! - 失敗通知: カーネルが範囲違反を検出すると `status` が非 0 になり、結果を返さずエラーにする。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::context::{MetalContext, StatusBinding};
use crate::embedding_backward_csr_model::CsrLaunch;
use crate::encoder_args::{CheckedBufferArg, set_buffer_arg, set_buffer_arg_at, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};

const MSL_SRC: &str = include_str!("shaders/embedding_backward_csr.metal");
const THREADGROUP_WIDTH: usize = 256;

/// `embedding_bwd_csr_f32` のコンパイル済みパイプライン。
pub struct MetalEmbeddingBackwardCsr {
    pipeline: objc2::rc::Retained<MtlPipeline>,
}

fn invalid(detail: String) -> MetalError {
    MetalError::InvalidElementwiseShape { detail }
}

fn end_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

impl MetalEmbeddingBackwardCsr {
    /// MSL を実行時コンパイルしてパイプラインを構築する（`pipeline::compile_options` = Safe / Precise）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        Ok(Self {
            pipeline: pipeline::make_pipeline(ctx.device(), &library, "embedding_bwd_csr_f32")?,
        })
    }

    /// 重み勾配 `[vocab, dim]`（行優先）を計算して返す。`g` は `[n, dim]` 行優先。
    pub fn run_f32(
        &self,
        ctx: &MetalContext,
        plan: &CsrLaunch,
        g: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        let total = plan.vocab.checked_mul(plan.dim);
        let g_len = plan.n.checked_mul(plan.dim);
        let consistent = plan.vocab > 0
            && plan.dim > 0
            && plan.n > 0
            && total.is_some_and(|t| u32::try_from(t).is_ok())
            && g_len == Some(g.len())
            && g_len.is_some_and(|l| u32::try_from(l).is_ok())
            && plan.perm.len() == plan.n
            && plan.offsets.len() == plan.vocab + 1
            && plan.offsets.windows(2).all(|w| w[0] <= w[1])
            && plan.offsets.first() == Some(&0)
            && plan.offsets.last().map(|&e| e as usize) == Some(plan.n)
            && plan.padding_idx.is_none_or(|p| p < plan.vocab);
        let Some(total) = total.filter(|_| consistent) else {
            return Err(invalid(format!(
                "embedding_backward_csr plan mismatch: vocab={}, dim={}, n={}, g_len={}",
                plan.vocab,
                plan.dim,
                plan.n,
                g.len()
            )));
        };

        let g_buf = MetalBuffer::new_with_data(ctx, g)?;
        let perm_buf = MetalIndexBuffer::new_with_u32(ctx, &plan.perm)?;
        let offsets_buf = MetalIndexBuffer::new_with_u32(ctx, &plan.offsets)?;
        let status = MetalIndexBuffer::new_with_u32(ctx, &[0u32])?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, total)?;

        ctx.dispatch_sync(|encoder| {
            encoder.setComputePipelineState(&self.pipeline);
            set_buffer_arg(encoder, g_buf.raw(), 0);
            set_buffer_arg(encoder, perm_buf.raw(), 1);
            set_buffer_arg(encoder, offsets_buf.raw(), 2);
            set_buffer_arg(encoder, out_buf.raw(), 3);
            set_buffer_arg(encoder, status.raw(), 4);
            set_u32_args(
                encoder,
                &[
                    plan.vocab as u32,
                    plan.dim as u32,
                    plan.n as u32,
                    u32::from(plan.padding_idx.is_some()),
                    plan.padding_idx.unwrap_or(0) as u32,
                    end_u32(g_buf.len()),
                    end_u32(plan.perm.len()),
                    end_u32(plan.offsets.len()),
                    end_u32(out_buf.len()),
                ],
                5,
            );
            dispatch_elements(encoder, &self.pipeline, total);
        })?;

        if status.read_to_vec_u32().first().copied().unwrap_or(1) != 0 {
            return Err(invalid(
                "embedding_backward_csr: kernel reported an out-of-range access".to_string(),
            ));
        }
        Ok(out_buf.read_to_vec())
    }
}

/// 待たない版の起動引数（`[V, D]` の出力区間に対する論理長）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct TrackedLaunch {
    pub vocab: usize,
    pub dim: usize,
    pub n: usize,
    pub padding_idx: Option<usize>,
}

impl MetalEmbeddingBackwardCsr {
    /// 検査済みの g（index 0）・出力区間（index 3）と、perm・offsets・status を結線して積む（#5179）。
    /// - 前提: 呼び出し元が `plan_csr_tracked` を通し、各値が u32 に収まる。status は index 4 で受けた口
    /// - 失敗: カーネルが範囲違反を検出すると `status` が立ち、`encode_with_status_at` の token だけが失敗する
    pub(crate) fn encode_tracked(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: &TrackedLaunch,
        checked: &[CheckedBufferArg<'_>],
        (perm, offsets, status): (&MtlBuffer, &MtlBuffer, &StatusBinding<'_>),
    ) {
        let u = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        let total = l.vocab.saturating_mul(l.dim);
        encoder.setComputePipelineState(&self.pipeline);
        for b in checked {
            set_buffer_arg_at(encoder, b);
        }
        set_buffer_arg(encoder, perm, 1);
        set_buffer_arg(encoder, offsets, 2);
        status.bind(encoder);
        set_u32_args(
            encoder,
            &[
                u(l.vocab),
                u(l.dim),
                u(l.n),
                u32::from(l.padding_idx.is_some()),
                u(l.padding_idx.unwrap_or(0)),
                u(l.n.saturating_mul(l.dim)),
                u(l.n),
                u(l.vocab + 1),
                u(total),
            ],
            5,
        );
        dispatch_elements(encoder, &self.pipeline, total);
    }
}

/// 1 スレッド 1 要素の 1 次元ディスパッチ。
fn dispatch_elements(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    n: usize,
) {
    let width = THREADGROUP_WIDTH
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
