//! 融合 Op の疎な逆伝播 dX・dW・db を GPU で求める（イシュー #5091・#5092。macOS 限定）。
//!
//! カーネルは `shaders/conv_pool_fused_backward.metal`。soft-f64 の部品は `embedding_backward_csr.metal` を
//! 前置して共有する（複製しない）。順伝播とは別ライブラリで、コンパイル失敗が順伝播へ波及しない。
//! 起動計画と逐語モデルは `crate::conv_pool_fused_backward_model`。
//! 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolGrads, ConvPoolNeed};
use fandhe_ai_tensor_core::{BackendError, Tensor};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::context::MetalContext;
use crate::conv_pool_fused_backward_model::{FusedBackwardPlan, build_dx_hits};
use crate::encoder_args::{CheckedBufferArg, set_buffer_arg, set_buffer_arg_at, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};
use crate::replay_fused_model::BackwardSelect;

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

/// `run` の入力テンソル（`x`: `[N, C, T]`、`w`: `[O, C, k]`、`arg`・`g`: `[N, O]`）。
pub(crate) struct FusedBackwardInputs<'a> {
    pub x: &'a Tensor<f32>,
    pub w: &'a Tensor<f32>,
    pub arg: &'a Tensor<i32>,
    pub g: &'a Tensor<f32>,
}

/// dX・dW・db カーネルのコンパイル済みパイプライン。
pub(crate) struct MetalConvPoolFusedBackward {
    dx: objc2::rc::Retained<MtlPipeline>,
    dw: objc2::rc::Retained<MtlPipeline>,
    db: objc2::rc::Retained<MtlPipeline>,
    dwdb_tg: objc2::rc::Retained<MtlPipeline>,
}

impl MetalConvPoolFusedBackward {
    pub(crate) fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let library = pipeline::compile_source(ctx.device(), MSL_SRC)?;
        Ok(Self {
            dx: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_dx_f32")?,
            dw: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_dw_f32")?,
            db: pipeline::make_pipeline(ctx.device(), &library, "conv1d_relu_add_max_db_f32")?,
            dwdb_tg: pipeline::make_pipeline(
                ctx.device(),
                &library,
                "conv1d_relu_add_max_dwdb_tg_f32",
            )?,
        })
    }

    /// 要求された dX `[N, C, T]`・dW `[O, C, k]`・db `[O]` を 1 回の `dispatch_sync` で求める。
    /// - 前提: 呼び出し元が `sparse_backward_ref` の検査（形・`arg` の範囲・N >= 2）と
    ///   `plan_fused_backward` を通している
    /// - エラー: 長さの不一致・当たり表の構築失敗は `KernelLaunchFailed`。確保・起動の失敗も
    ///   `KernelLaunchFailed`（参照核へ隠さない）
    pub(crate) fn run(
        &self,
        ctx: &MetalContext,
        inputs: &FusedBackwardInputs<'_>,
        plan: &FusedBackwardPlan,
        need: ConvPoolNeed,
    ) -> Result<ConvPoolGrads, BackendError> {
        let (xc, wc) = (inputs.x.contiguous(), inputs.w.contiguous());
        let (gc, ac) = (inputs.g.contiguous(), inputs.arg.contiguous());
        let (Some(xh), Some(wh), Some(gh), Some(ah)) =
            (xc.as_slice(), wc.as_slice(), gc.as_slice(), ac.as_slice())
        else {
            return Err(BackendError::KernelLaunchFailed(
                "conv1d_relu_add_max_backward: host contiguous slice unavailable".into(),
            ));
        };
        if xh.len() != plan.x_len
            || wh.len() != plan.dw_len
            || gh.len() != plan.arg_len
            || ah.len() != plan.arg_len
        {
            return Err(BackendError::KernelLaunchFailed(
                "conv1d_relu_add_max_backward: host length mismatch".into(),
            ));
        }
        let g_buf = MetalBuffer::new_with_data(ctx, gh).map_err(launch_err)?;
        let a_buf = if need.dw || need.db {
            Some(MetalIndexBuffer::new_with_i32(ctx, ah).map_err(launch_err)?)
        } else {
            None
        };
        let x_buf = if need.dw {
            Some(MetalBuffer::new_with_data(ctx, xh).map_err(launch_err)?)
        } else {
            None
        };
        let dw_buf = if need.dw {
            Some(MetalBuffer::alloc_uninit_pooled(ctx, plan.dw_len).map_err(launch_err)?)
        } else {
            None
        };
        let db_buf = if need.db {
            Some(MetalBuffer::alloc_uninit_pooled(ctx, plan.o).map_err(launch_err)?)
        } else {
            None
        };
        let dx_in = if need.dx {
            let hits = build_dx_hits(plan, ah)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
            let hit_len = hits.hit_o.len();
            // 長さ 0 の index buffer は作れないため、当たりなしは番兵 1 要素と `hit_len = 0` で渡す。
            let sentinel = [0u32];
            let hit_o: &[u32] = if hits.hit_o.is_empty() {
                &sentinel
            } else {
                &hits.hit_o
            };
            Some((
                MetalBuffer::new_with_data(ctx, wh).map_err(launch_err)?,
                MetalIndexBuffer::new_with_u32(ctx, &hits.ptr).map_err(launch_err)?,
                MetalIndexBuffer::new_with_u32(ctx, hit_o).map_err(launch_err)?,
                MetalBuffer::alloc_uninit_pooled(ctx, plan.x_len).map_err(launch_err)?,
                hit_len,
            ))
        } else {
            None
        };

        ctx.dispatch_sync(|encoder| {
            if let Some((wb, ptr_b, hit_b, dxb, hit_len)) = &dx_in {
                encoder.setComputePipelineState(&self.dx);
                set_buffer_arg(encoder, wb.raw(), 0);
                set_buffer_arg(encoder, g_buf.raw(), 1);
                set_buffer_arg(encoder, ptr_b.raw(), 2);
                set_buffer_arg(encoder, hit_b.raw(), 3);
                set_buffer_arg(encoder, dxb.raw(), 4);
                set_u32_args(encoder, &plan.dx_args(*hit_len), 5);
                dispatch_elements(encoder, &self.dx, plan.dx_threads());
            }
            // dW が要り N が threadgroup memory に収まる形は、dW と db を出力チャネルごとの threadgroup で求める。
            let tg = plan.dwdb_tg_fits();
            if let (true, Some(xb), Some(ab), Some(dwb)) = (tg, &x_buf, &a_buf, &dw_buf) {
                encoder.setComputePipelineState(&self.dwdb_tg);
                set_buffer_arg(encoder, xb.raw(), 0);
                set_buffer_arg(encoder, ab.raw(), 1);
                set_buffer_arg(encoder, g_buf.raw(), 2);
                set_buffer_arg(encoder, dwb.raw(), 3);
                // db を求めないときは db を書かないので、dW の buffer を形だけ渡す。
                set_buffer_arg(encoder, db_buf.as_ref().unwrap_or(dwb).raw(), 4);
                set_u32_args(encoder, &plan.dwdb_tg_args(db_buf.is_some()), 5);
                dispatch_per_channel(
                    encoder,
                    &self.dwdb_tg,
                    plan.o,
                    plan.c * plan.k + usize::from(db_buf.is_some()),
                );
            } else if let (Some(xb), Some(ab), Some(dwb)) = (&x_buf, &a_buf, &dw_buf) {
                encoder.setComputePipelineState(&self.dw);
                set_buffer_arg(encoder, xb.raw(), 0);
                set_buffer_arg(encoder, ab.raw(), 1);
                set_buffer_arg(encoder, g_buf.raw(), 2);
                set_buffer_arg(encoder, dwb.raw(), 3);
                set_u32_args(encoder, &plan.dw_args(), 4);
                dispatch_elements(encoder, &self.dw, plan.dw_len);
            }
            let db_done = tg && dw_buf.is_some();
            if let (false, Some(ab), Some(dbb)) = (db_done, &a_buf, &db_buf) {
                encoder.setComputePipelineState(&self.db);
                set_buffer_arg(encoder, ab.raw(), 0);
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
        let dx = to_tensor(dx_in.map(|d| d.3), &[plan.n, plan.c, plan.t])?;
        let dw = to_tensor(dw_buf, &[plan.o, plan.c, plan.k])?;
        let db = to_tensor(db_buf, &[plan.o])?;
        Ok(ConvPoolGrads { dx, dw, db })
    }
}

/// 待たない版の結線。各 `Vec` は [`crate::encoder_args::check_buffer_args`] を通した値（index はカーネルの宣言順）。
pub(crate) struct TrackedBindings<'a> {
    /// dX: w(0)・g(1)・dX(4)。`ptr`・`hit_o` は index 2・3。
    pub dx: Vec<CheckedBufferArg<'a>>,
    pub hits: Option<(&'a MtlBuffer, &'a MtlBuffer, usize)>,
    /// dwdb_tg か dw: x(0)・arg(1)・g(2)・dW(3)（tg は db(4) も）。
    pub main: Vec<CheckedBufferArg<'a>>,
    /// db 専用: arg(0)・g(1)・db(2)。
    pub db: Vec<CheckedBufferArg<'a>>,
    pub want_db: bool,
}

impl MetalConvPoolFusedBackward {
    /// `sel` に従い dX → dW（と db）→ db の順で積む。eager の `run` と同じ引数列・同じ dispatch 形で、待たない（#5179）。
    /// - 前提: `sel` は `BackwardSelect::new(need, plan.dwdb_tg_fits())`、`b` は選ばれたカーネルぶんだけ構築済み
    pub(crate) fn encode_tracked(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        sel: BackwardSelect,
        plan: &FusedBackwardPlan,
        b: &TrackedBindings<'_>,
    ) {
        if let (true, Some((ptr_b, hit_b, hit_len))) = (sel.dx, b.hits) {
            encoder.setComputePipelineState(&self.dx);
            for a in &b.dx {
                set_buffer_arg_at(encoder, a);
            }
            set_buffer_arg(encoder, ptr_b, 2);
            set_buffer_arg(encoder, hit_b, 3);
            set_u32_args(encoder, &plan.dx_args(hit_len), 5);
            dispatch_elements(encoder, &self.dx, plan.dx_threads());
        }
        if sel.dwdb_tg {
            encoder.setComputePipelineState(&self.dwdb_tg);
            for a in &b.main {
                set_buffer_arg_at(encoder, a);
            }
            set_u32_args(encoder, &plan.dwdb_tg_args(b.want_db), 5);
            dispatch_per_channel(
                encoder,
                &self.dwdb_tg,
                plan.o,
                plan.c * plan.k + usize::from(b.want_db),
            );
        } else if sel.dw {
            encoder.setComputePipelineState(&self.dw);
            for a in &b.main {
                set_buffer_arg_at(encoder, a);
            }
            set_u32_args(encoder, &plan.dw_args(), 4);
            dispatch_elements(encoder, &self.dw, plan.dw_len);
        }
        if sel.db {
            encoder.setComputePipelineState(&self.db);
            for a in &b.db {
                set_buffer_arg_at(encoder, a);
            }
            set_u32_args(encoder, &plan.db_args(), 3);
            dispatch_elements(encoder, &self.db, plan.o);
        }
    }
}

/// `groups` 個の threadgroup の 1 次元ディスパッチ。幅は `per_group` 要素を 32 の倍数へ切り上げ、パイプラインの上限で抑える。
fn dispatch_per_channel(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    groups: usize,
    per_group: usize,
) {
    let width = per_group
        .next_multiple_of(32)
        .min(pipeline.maxTotalThreadsPerThreadgroup())
        .max(1);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: groups,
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

/// `n` スレッドの 1 次元ディスパッチ。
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
