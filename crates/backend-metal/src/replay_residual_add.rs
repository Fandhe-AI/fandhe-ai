//! 残差加算 `residual_add_device_tracked`（`shaders/replay_residual_add.metal`）の起動 API（macOS 限定）。
//! `ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → `plan_residual_add`（形・区間・u32 上限）→ 確保 → encode 1 回。
//!   encode より前の失敗はすべて `Err` で、出力は返さない。待たず、完了と失敗は `token` で回収する。
//! - 数値: 合流用は eager の勾配合流（ホストの f32 加算）、forward 用は `BackendOps::add` と `to_bits` 一致する契約。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2_metal::MTLComputeCommandEncoder;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{DeviceMatrixLayout, DispatchFailureCell, MemoryOps};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::context_cache;
use crate::conv_forward_model::ViewSpec;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::memory::map_metal_error;
use crate::pipeline::{self, MtlPipeline};
use crate::replay_residual_add_model::plan_residual_add;
use crate::replay_small::{handle_len, launch_err, metal_handle, new_status, raw_of, view_handle};
use objc2_metal::{MTLComputePipelineState, MTLSize};

/// `embedding_backward_csr.metal` の soft-f64 部品を前置して共有する。
const MSL_SRC: &str = concat!(
    include_str!("shaders/embedding_backward_csr.metal"),
    "\n",
    include_str!("shaders/replay_residual_add.metal")
);
const THREADGROUP_WIDTH: usize = 256;

/// カーネルのコンパイル済みパイプライン。
pub struct MetalReplayResidualAdd {
    add: objc2::rc::Retained<MtlPipeline>,
    native: objc2::rc::Retained<MtlPipeline>,
}

impl MetalReplayResidualAdd {
    /// MSL を実行時コンパイルする（独立ライブラリ。失敗しても既存カーネルへ波及しない）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let library = pipeline::compile_source(ctx.device(), MSL_SRC)?;
        Ok(Self {
            add: pipeline::make_pipeline(ctx.device(), &library, "replay_residual_add_f32")?,
            native: pipeline::make_pipeline(
                ctx.device(),
                &library,
                "replay_residual_add_native_f32",
            )?,
        })
    }
}

fn view_spec<'a>(v: &DeviceBufferView<'a>, len: usize) -> ViewSpec<'a> {
    ViewSpec {
        shape: v.shape(),
        offset: v.offset(),
        buf_len: len,
    }
}

/// 残差加算の本体。戻り値は行優先 `[m, n]` の新規バッファ。
/// `merge` が真なら勾配合流（soft-f64）、偽なら forward（ネイティブ加算）。
pub(crate) fn residual_add_tracked_impl(
    merge: bool,
    a: DeviceBufferView<'_>,
    a_layout: DeviceMatrixLayout,
    b: DeviceBufferView<'_>,
    b_layout: DeviceMatrixLayout,
    token: &DispatchFailureCell,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let ah = view_handle(&a, "residual_add a")?;
    let bh = view_handle(&b, "residual_add b")?;
    let (shape, launch) = plan_residual_add(
        (view_spec(&a, handle_len(ah)), a_layout),
        (view_spec(&b, handle_len(bh)), b_layout),
    )?;
    let mem = crate::ops::static_metal_memory()?;
    let Some(l) = launch else {
        return mem.alloc_zeroed(&shape);
    };
    let a_buf = raw_of(ah, "residual_add a")?;
    let b_buf = raw_of(bh, "residual_add b")?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = context_cache::cached_replay_residual_add(&ctx).map_err(launch_err)?;
    let out = mem.alloc_zeroed(&shape)?;
    let out_buf: &MetalBuffer =
        raw_of(metal_handle(&out, "residual_add out")?, "residual_add out")?;
    let status = new_status(&ctx)?;
    let pso = if merge { &k.add } else { &k.native };
    let width = THREADGROUP_WIDTH
        .min(pso.maxTotalThreadsPerThreadgroup())
        .max(1);
    ctx.encode_with_status(
        "replay_residual_add",
        &[a_buf.raw(), b_buf.raw(), out_buf.raw()],
        token,
        status,
        |encoder, status_raw| {
            encoder.setComputePipelineState(pso);
            set_buffer_arg(encoder, a_buf.raw(), 0);
            set_buffer_arg(encoder, b_buf.raw(), 1);
            set_buffer_arg(encoder, out_buf.raw(), 2);
            set_buffer_arg(encoder, status_raw, 3);
            set_u32_args(
                encoder,
                &[
                    l.total, l.m, l.n, l.a_off, l.b_off, l.a_tr, l.b_tr, l.a_end, l.b_end,
                    l.out_end,
                ],
                4,
            );
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (l.total as usize).div_ceil(width),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width,
                    height: 1,
                    depth: 1,
                },
            );
        },
    )
    .map_err(launch_err)?;
    Ok(out)
}
