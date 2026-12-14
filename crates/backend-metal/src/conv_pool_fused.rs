//! `conv1d → relu → マスク加算 → 時間軸 max` の順伝播を 1 dispatch で実行する（イシュー #5090）。
//!
//! カーネルは `shaders/conv_pool_fused.metal::conv1d_relu_add_max_f32`。適格判定と起動引数は
//! `crate::conv_pool_fused_model`。独立ライブラリとしてコンパイルし、失敗しても既存カーネルへ波及しない。
//! 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use std::borrow::Cow;

use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward;
use fandhe_ai_tensor_core::{BackendError, Tensor};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::conv_pool_fused_model::{FusedGate, FusedPlan, TG_THREADS, plan_fused_forward};
use crate::encoder_args::{CheckedBufferArg, set_buffer_arg, set_buffer_arg_at, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::ops::checked_bytes_for;
use crate::pipeline::{self, MtlPipeline};

const MSL_SRC: &str = include_str!("shaders/conv_pool_fused.metal");

fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

/// 融合カーネルのコンパイル済みパイプライン。
pub(crate) struct MetalConvPoolFused {
    fwd: objc2::rc::Retained<MtlPipeline>,
}

fn host(t: &Tensor<f32>) -> Cow<'_, [f32]> {
    match t.as_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(
            t.contiguous()
                .as_slice()
                .map(<[f32]>::to_vec)
                .unwrap_or_default(),
        ),
    }
}

impl MetalConvPoolFused {
    pub(crate) fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        Ok(Self {
            fwd: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_f32")?,
        })
    }

    /// 実行時の条件（装置・切り替え・パイプラインの性質）。順伝播と形の問い合わせが共有する。
    pub(crate) fn gate(&self, ctx: &MetalContext) -> FusedGate {
        FusedGate {
            apple7: ctx.caps().metal_apple7_supported,
            simdgroup_enabled: crate::conv_simdgroup_runtime::enabled(),
            resident_enabled: crate::conv_forward_resident_runtime::conv_forward_resident_enabled(),
            simd_width: self.fwd.threadExecutionWidth(),
            max_threads: self.fwd.maxTotalThreadsPerThreadgroup(),
        }
    }

    /// 形・padding・実行時の条件で順伝播が不適格（`Unsupported`／`ShapeMismatch`）にならないか。
    /// 判定は [`plan_fused_forward`] そのもの。
    pub(crate) fn supports(
        &self,
        ctx: &MetalContext,
        x_shape: &[usize],
        w_shape: &[usize],
        b_shape: Option<&[usize]>,
        mask_shape: &[usize],
        padding: usize,
    ) -> bool {
        plan_fused_forward(
            x_shape,
            w_shape,
            b_shape,
            mask_shape,
            padding,
            self.gate(ctx),
        )
        .is_ok()
    }

    /// 順伝播。
    /// - 前提: 呼び出し元が `conv_pool_ref::precheck` を通している
    /// - エラー: 形・装置・切り替えの不適格は `Unsupported`／`ShapeMismatch`（確保より前に判定）。
    ///   確保・起動の失敗は `KernelLaunchFailed`（eager へ隠さない）
    pub(crate) fn forward(
        &self,
        ctx: &MetalContext,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        b: Option<&Tensor<f32>>,
        mask: &Tensor<f32>,
        padding: usize,
    ) -> Result<ConvPoolForward, BackendError> {
        let plan = plan_fused_forward(
            x.shape(),
            w.shape(),
            b.map(Tensor::shape),
            mask.shape(),
            padding,
            self.gate(ctx),
        )?;
        checked_bytes_for::<f32>(x.shape()).map_err(BackendError::ShapeMismatch)?;
        checked_bytes_for::<f32>(mask.shape()).map_err(BackendError::ShapeMismatch)?;

        let (xh, wh, mh) = (host(x), host(w), host(mask));
        let bh = b.map(host);
        if xh.len() != plan.x_len
            || wh.len() != plan.w_len
            || mh.len() != plan.mask_len
            || bh.as_deref().is_some_and(|s| s.len() != plan.o)
        {
            return Err(BackendError::KernelLaunchFailed(
                "conv1d_relu_add_max: host length mismatch".into(),
            ));
        }
        let x_buf = MetalBuffer::new_with_data(ctx, &xh).map_err(launch_err)?;
        let w_buf = MetalBuffer::new_with_data(ctx, &wh).map_err(launch_err)?;
        let b_buf = match bh.as_deref() {
            Some(s) => MetalBuffer::new_with_data(ctx, s),
            None => MetalBuffer::new_with_data(ctx, &[0.0f32]),
        }
        .map_err(launch_err)?;
        let m_buf = MetalBuffer::new_with_data(ctx, &mh).map_err(launch_err)?;
        let out_len = plan.n * plan.o;
        let p_buf = MetalBuffer::alloc_uninit_pooled(ctx, out_len).map_err(launch_err)?;
        let a_buf = MetalIndexBuffer::new_zeroed_i32(ctx, out_len).map_err(launch_err)?;

        ctx.dispatch_sync(|encoder| {
            self.encode(
                encoder,
                &plan,
                [&x_buf, &w_buf, &b_buf, &m_buf, &p_buf],
                &a_buf,
            );
        })
        .map_err(launch_err)?;

        let pooled_v = p_buf.read_to_vec();
        let dense_bwd = pooled_v.iter().any(|v| !v.is_finite());
        let shape = [plan.n, plan.o];
        let pooled = Tensor::new(pooled_v, &shape).map_err(BackendError::ShapeMismatch)?;
        let arg =
            Tensor::new(a_buf.read_to_vec_i32(), &shape).map_err(BackendError::ShapeMismatch)?;
        Ok(ConvPoolForward {
            pooled,
            arg,
            dense_bwd,
        })
    }

    /// `bufs` は x・w・bias・mask・pooled の順。
    fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: &FusedPlan,
        bufs: [&MetalBuffer; 5],
        arg: &MetalIndexBuffer,
    ) {
        encoder.setComputePipelineState(&self.fwd);
        for (i, b) in bufs.iter().enumerate() {
            set_buffer_arg(encoder, b.raw(), i);
        }
        set_buffer_arg(encoder, arg.raw(), 5);
        self.finish(encoder, plan);
    }

    /// 検査済みの結線（x・w・bias・mask・pooled・arg の index 0〜5）で積む。待たない（#5179）。
    pub(crate) fn encode_tracked(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: &FusedPlan,
        bufs: &[CheckedBufferArg<'_>],
    ) {
        encoder.setComputePipelineState(&self.fwd);
        for b in bufs {
            set_buffer_arg_at(encoder, b);
        }
        self.finish(encoder, plan);
    }

    /// スカラー引数（index 6 から）と dispatch。
    fn finish(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, plan: &FusedPlan) {
        set_u32_args(encoder, &plan.u32_args(), 6);
        let (gx, gy) = plan.grid();
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: gx,
                height: gy,
                depth: 1,
            },
            MTLSize {
                width: TG_THREADS,
                height: 1,
                depth: 1,
            },
        );
    }
}
