//! 融合 Op の疎な逆伝播 dW・db を GPU で求める（イシュー #5091。macOS 限定）。
//!
//! カーネルは `shaders/conv_pool_fused_backward.metal`。soft-f64 の部品は `embedding_backward_csr.metal` を
//! 前置して共有する（複製しない）。順伝播とは別ライブラリで、コンパイル失敗が順伝播へ波及しない。
//! 起動計画と逐語モデルは `crate::conv_pool_fused_backward_model`。
//! 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
use fandhe_ai_tensor_core::{BackendError, Tensor};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::conv_pool_fused_backward_model::FusedBackwardPlan;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};

const MSL_SRC: &str = concat!(
    include_str!("shaders/embedding_backward_csr.metal"),
    "\n",
    include_str!("shaders/conv_pool_fused_backward.metal")
);
const THREADGROUP_WIDTH: usize = 256;

/// 実機の bit 一致が崩れたとき `false` にして参照核へ戻す切り替え。
pub(crate) const BACKWARD_ENABLED: bool = true;

fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

/// `(dW, db)`。要求されなかった側は `None`。
pub(crate) type FusedGrads = (Option<Tensor<f32>>, Option<Tensor<f32>>);

/// dW・db カーネルのコンパイル済みパイプライン。
pub(crate) struct MetalConvPoolFusedBackward {
    dw: objc2::rc::Retained<MtlPipeline>,
    db: objc2::rc::Retained<MtlPipeline>,
}

impl MetalConvPoolFusedBackward {
    pub(crate) fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let library = pipeline::compile_source(ctx.device(), MSL_SRC)?;
        Ok(Self {
            dw: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_dw_f32")?,
            db: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_db_f32")?,
        })
    }

    /// 要求された dW `[O, C, k]`・db `[O]` を 1 回の `dispatch_sync` で求める。
    /// - 前提: 呼び出し元が `sparse_backward_ref` の検査（形・`arg` の範囲・N >= 2）と
    ///   `plan_fused_backward` を通している
    /// - エラー: 長さの不一致は `KernelLaunchFailed`。確保・起動の失敗も `KernelLaunchFailed`
    ///   （参照核へ隠さない）
    pub(crate) fn run(
        &self,
        ctx: &MetalContext,
        x: &Tensor<f32>,
        arg: &Tensor<i32>,
        g: &Tensor<f32>,
        plan: &FusedBackwardPlan,
        need: ConvPoolNeed,
    ) -> Result<FusedGrads, BackendError> {
        let (want_dw, want_db) = (need.dw, need.db);
        let (xc, gc, ac) = (x.contiguous(), g.contiguous(), arg.contiguous());
        let (Some(xh), Some(gh), Some(ah)) = (xc.as_slice(), gc.as_slice(), ac.as_slice()) else {
            return Err(BackendError::KernelLaunchFailed(
                "conv1d_relu_add_max_backward: host contiguous slice unavailable".into(),
            ));
        };
        if xh.len() != plan.x_len || gh.len() != plan.arg_len || ah.len() != plan.arg_len {
            return Err(BackendError::KernelLaunchFailed(
                "conv1d_relu_add_max_backward: host length mismatch".into(),
            ));
        }
        let g_buf = MetalBuffer::new_with_data(ctx, gh).map_err(launch_err)?;
        let a_buf = MetalIndexBuffer::new_with_i32(ctx, ah).map_err(launch_err)?;
        let x_buf = if want_dw {
            Some(MetalBuffer::new_with_data(ctx, xh).map_err(launch_err)?)
        } else {
            None
        };
        let dw_buf = if want_dw {
            Some(MetalBuffer::alloc_uninit_pooled(ctx, plan.dw_len).map_err(launch_err)?)
        } else {
            None
        };
        let db_buf = if want_db {
            Some(MetalBuffer::alloc_uninit_pooled(ctx, plan.o).map_err(launch_err)?)
        } else {
            None
        };

        ctx.dispatch_sync(|encoder| {
            if let (Some(xb), Some(dwb)) = (&x_buf, &dw_buf) {
                encoder.setComputePipelineState(&self.dw);
                set_buffer_arg(encoder, xb.raw(), 0);
                set_buffer_arg(encoder, a_buf.raw(), 1);
                set_buffer_arg(encoder, g_buf.raw(), 2);
                set_buffer_arg(encoder, dwb.raw(), 3);
                set_u32_args(encoder, &plan.dw_args(), 4);
                dispatch_elements(encoder, &self.dw, plan.dw_len);
            }
            if let Some(dbb) = &db_buf {
                encoder.setComputePipelineState(&self.db);
                set_buffer_arg(encoder, a_buf.raw(), 0);
                set_buffer_arg(encoder, g_buf.raw(), 1);
                set_buffer_arg(encoder, dbb.raw(), 2);
                set_u32_args(encoder, &plan.db_args(), 3);
                dispatch_elements(encoder, &self.db, plan.o);
            }
        })
        .map_err(launch_err)?;

        let to_tensor = |b: Option<MetalBuffer>, shape: &[usize]| {
            b.map(|b| Tensor::new(b.read_to_vec(), shape).map_err(BackendError::ShapeMismatch))
                .transpose()
        };
        let dw = to_tensor(dw_buf, &[plan.o, plan.c, plan.k])?;
        let db = to_tensor(db_buf, &[plan.o])?;
        Ok((dw, db))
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
