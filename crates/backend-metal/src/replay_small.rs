//! 記録と再生の部品（`BackendOps::*_tracked`）の Metal 実装（macOS 限定）。`ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → `replay_small_model::plan_*`（形・区間・u32 上限）→ バッファ取り出し → 確保 → encode。
//!   encode より前の失敗はすべて `Err` で、出力には書かない。待たず、完了と失敗は `token` で回収する。
//! - カーネル: `shaders/replay_small.metal`。範囲違反は status 経由でその `token` だけを失敗にする。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::replay_parts::{ColumnBlock, GemmNnDims, RowFill};

use crate::buffer::MetalBuffer;
use crate::context::{MetalContext, StatusArg};
use crate::context_cache;
use crate::conv_forward_model::ViewSpec;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::memory::{MetalBufferHandle, map_metal_error};
use crate::pipeline::{self, MtlPipeline};
use crate::replay_encode_runtime;
use crate::replay_small_model::{
    DropoutLaunch, FillLaunch, OutSpec, PadCopyLaunch, TransposeLaunch, plan_concat_dropout,
    plan_fill_rows, plan_gemm_nn_pad, plan_pad_copy, plan_split_dropout_backward, plan_transpose,
};
use crate::tile;

const MSL_SRC: &str = include_str!("shaders/replay_small.metal");
const THREADGROUP_WIDTH: usize = 256;

/// 小カーネル 5 本のコンパイル済みパイプライン。
pub struct MetalReplaySmall {
    transpose: objc2::rc::Retained<MtlPipeline>,
    concat_dropout: objc2::rc::Retained<MtlPipeline>,
    split_dropout_bwd: objc2::rc::Retained<MtlPipeline>,
    fill_rows: objc2::rc::Retained<MtlPipeline>,
    pad_copy: objc2::rc::Retained<MtlPipeline>,
}

pub(crate) fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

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

impl MetalReplaySmall {
    /// MSL を実行時コンパイルして 5 本のパイプラインを構築する（`pipeline::compile_options` = Safe / Precise）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        let make = |name: &'static str| pipeline::make_pipeline(ctx.device(), &library, name);
        Ok(Self {
            transpose: make("replay_transpose_f32")?,
            concat_dropout: make("replay_concat_dropout_f32")?,
            split_dropout_bwd: make("replay_split_dropout_bwd_f32")?,
            fill_rows: make("replay_fill_rows_u32")?,
            pad_copy: make("replay_pad_copy_u32")?,
        })
    }

    fn encode_transpose(
        &self,
        ctx: &MetalContext,
        (src, out): (&MetalBuffer, &MetalBuffer),
        l: &TransposeLaunch,
        status: StatusArg,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        ctx.encode_with_status_at(
            "replay_transpose",
            &[src.raw(), out.raw()],
            token,
            (status, 2),
            |encoder, status| {
                encoder.setComputePipelineState(&self.transpose);
                set_buffer_arg(encoder, src.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                status.bind(encoder);
                set_u32_args(
                    encoder,
                    &[
                        l.total, l.p, l.q, l.src_off, l.out_off, l.src_end, l.out_end,
                    ],
                    3,
                );
                dispatch_elements(encoder, &self.transpose, l.total as usize);
            },
        )
    }

    fn encode_dropout(
        &self,
        ctx: &MetalContext,
        (label, pipeline): (&'static str, &MtlPipeline),
        (a, mask, out): (&MetalBuffer, &MetalBuffer, &MetalBuffer),
        l: &DropoutLaunch,
        status: StatusArg,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        ctx.encode_with_status_at(
            label,
            &[a.raw(), mask.raw(), out.raw()],
            token,
            (status, 3),
            |encoder, status| {
                encoder.setComputePipelineState(pipeline);
                set_buffer_arg(encoder, a.raw(), 0);
                set_buffer_arg(encoder, mask.raw(), 1);
                set_buffer_arg(encoder, out.raw(), 2);
                status.bind(encoder);
                set_u32_args(
                    encoder,
                    &[
                        l.total, l.width, l.w_total, l.col_off, l.a_off, l.mask_off, l.out_off,
                        l.a_end, l.mask_end, l.out_end,
                    ],
                    4,
                );
                dispatch_elements(encoder, pipeline, l.total as usize);
            },
        )
    }

    fn encode_fill(
        &self,
        ctx: &MetalContext,
        dst: &MetalBuffer,
        (l, value_bits): (&FillLaunch, u32),
        status: StatusArg,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        ctx.encode_with_status_at(
            "replay_fill_rows",
            &[dst.raw()],
            token,
            (status, 1),
            |encoder, status| {
                encoder.setComputePipelineState(&self.fill_rows);
                set_buffer_arg(encoder, dst.raw(), 0);
                status.bind(encoder);
                set_u32_args(encoder, &[l.total, l.start, l.dst_end, value_bits], 2);
                dispatch_elements(encoder, &self.fill_rows, l.total as usize);
            },
        )
    }

    fn encode_pad_copy(
        &self,
        ctx: &MetalContext,
        (src, out): (&MetalBuffer, &MetalBuffer),
        l: &PadCopyLaunch,
        status: StatusArg,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        ctx.encode_with_status_at(
            "replay_pad_copy",
            &[src.raw(), out.raw()],
            token,
            (status, 2),
            |encoder, status| {
                encoder.setComputePipelineState(&self.pad_copy);
                set_buffer_arg(encoder, src.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                status.bind(encoder);
                set_u32_args(
                    encoder,
                    &[
                        l.total,
                        l.out_cols,
                        l.copy_rows,
                        l.copy_cols,
                        l.src_ld,
                        l.src_off,
                        l.out_off,
                        l.src_end,
                        l.out_end,
                    ],
                    3,
                );
                dispatch_elements(encoder, &self.pad_copy, l.total as usize);
            },
        )
    }
}

// ---- DeviceBuffer の取り出し ----

pub(crate) fn metal_handle<'a>(
    buf: &'a DeviceBuffer<f32>,
    what: &str,
) -> Result<&'a MetalBufferHandle, BackendError> {
    if buf.device() != Device::Metal {
        return Err(BackendError::DeviceMismatch);
    }
    buf.downcast_handle::<MetalBufferHandle>()
        .ok_or_else(|| BackendError::DeviceAllocationFailed(format!("{what}: not a Metal buffer")))
}

pub(crate) fn handle_len(h: &MetalBufferHandle) -> usize {
    h.buffer.as_ref().map_or(0, MetalBuffer::len)
}

pub(crate) fn raw_of<'a>(
    h: &'a MetalBufferHandle,
    what: &str,
) -> Result<&'a MetalBuffer, BackendError> {
    h.buffer.as_ref().ok_or_else(|| {
        BackendError::DeviceAllocationFailed(format!(
            "{what}: buffer has numel > 0 but no device allocation"
        ))
    })
}

pub(crate) fn buf_id(b: &MetalBuffer) -> usize {
    std::ptr::from_ref(b.raw()).cast::<()>() as usize
}

fn out_spec(out: &DeviceBuffer<f32>, offset: usize) -> Result<OutSpec, BackendError> {
    let h = metal_handle(out, "replay out")?;
    Ok(OutSpec {
        offset,
        cap: out.numel().min(handle_len(h)),
    })
}

fn not_aliased(out: &MetalBuffer, inputs: &[(&str, &MetalBuffer)]) -> Result<(), BackendError> {
    for (name, b) in inputs {
        if buf_id(b) == buf_id(out) {
            return Err(BackendError::InvalidArgument(format!(
                "replay: out aliases the {name} buffer"
            )));
        }
    }
    Ok(())
}

/// 呼び出しごとの 1 要素の status（0 初期化）。
pub(crate) fn new_status(ctx: &MetalContext) -> Result<MetalIndexBuffer, BackendError> {
    replay_encode_runtime::record_small_buffers(1);
    MetalIndexBuffer::new_with_u32(ctx, &[0u32]).map_err(launch_err)
}

/// 再生の部品へ渡す status（削減ありはバッチの束のスロット、なしは呼び出しごとのバッファ）。
pub(crate) fn status_arg(ctx: &MetalContext) -> Result<StatusArg, BackendError> {
    if replay_encode_runtime::lean() {
        return Ok(StatusArg::Slot);
    }
    new_status(ctx).map(StatusArg::Owned)
}

fn kernel(
    ctx: &std::sync::Arc<MetalContext>,
) -> Result<std::sync::Arc<MetalReplaySmall>, BackendError> {
    context_cache::cached_replay_small(ctx).map_err(launch_err)
}

/// view の検査用スペック。実体が無いとき `buf_len` は 0。
fn spec<'a>(v: &DeviceBufferView<'a>, h: &MetalBufferHandle) -> ViewSpec<'a> {
    ViewSpec {
        shape: v.shape(),
        offset: v.offset(),
        buf_len: handle_len(h),
    }
}

pub(crate) fn view_handle<'a>(
    v: &DeviceBufferView<'a>,
    what: &str,
) -> Result<&'a MetalBufferHandle, BackendError> {
    metal_handle(v.buffer(), what)
}

// ---- 5 部品の実体 ----

pub(crate) fn transpose_copy_tracked_impl(
    src: DeviceBufferView<'_>,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let sh = view_handle(&src, "transpose src")?;
    let oh = out_spec(out, out_offset)?;
    let Some(l) = plan_transpose(spec(&src, sh), oh)? else {
        return Ok(());
    };
    let src_buf = raw_of(sh, "transpose src")?;
    let out_h = metal_handle(out, "transpose out")?;
    let out_buf = raw_of(out_h, "transpose out")?;
    not_aliased(out_buf, &[("src", src_buf)])?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = kernel(&ctx)?;
    let status = status_arg(&ctx)?;
    k.encode_transpose(&ctx, (src_buf, out_buf), &l, status, token)
        .map_err(launch_err)
}

pub(crate) fn concat_dropout_tracked_impl(
    src: DeviceBufferView<'_>,
    mask: DeviceBufferView<'_>,
    block: ColumnBlock,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let sh = view_handle(&src, "concat_dropout src")?;
    let mh = view_handle(&mask, "concat_dropout mask")?;
    let o = out_spec(out, out_offset)?;
    let Some(l) = plan_concat_dropout(spec(&src, sh), spec(&mask, mh), block, o)? else {
        return Ok(());
    };
    let (src_buf, mask_buf) = (
        raw_of(sh, "concat_dropout src")?,
        raw_of(mh, "concat_dropout mask")?,
    );
    let out_buf = raw_of(
        metal_handle(out, "concat_dropout out")?,
        "concat_dropout out",
    )?;
    not_aliased(out_buf, &[("src", src_buf), ("mask", mask_buf)])?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = kernel(&ctx)?;
    let status = status_arg(&ctx)?;
    k.encode_dropout(
        &ctx,
        ("replay_concat_dropout", &k.concat_dropout),
        (src_buf, mask_buf, out_buf),
        &l,
        status,
        token,
    )
    .map_err(launch_err)
}

pub(crate) fn split_dropout_backward_tracked_impl(
    g: DeviceBufferView<'_>,
    mask: DeviceBufferView<'_>,
    block: ColumnBlock,
    width: usize,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let gh = view_handle(&g, "split_dropout_backward g")?;
    let mh = view_handle(&mask, "split_dropout_backward mask")?;
    let o = out_spec(out, out_offset)?;
    let Some(l) = plan_split_dropout_backward(spec(&g, gh), spec(&mask, mh), block, width, o)?
    else {
        return Ok(());
    };
    let (g_buf, mask_buf) = (
        raw_of(gh, "split_dropout_backward g")?,
        raw_of(mh, "split_dropout_backward mask")?,
    );
    let out_buf = raw_of(
        metal_handle(out, "split_dropout_backward out")?,
        "split_dropout_backward out",
    )?;
    not_aliased(out_buf, &[("g", g_buf), ("mask", mask_buf)])?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = kernel(&ctx)?;
    let status = status_arg(&ctx)?;
    k.encode_dropout(
        &ctx,
        ("replay_split_dropout_bwd", &k.split_dropout_bwd),
        (g_buf, mask_buf, out_buf),
        &l,
        status,
        token,
    )
    .map_err(launch_err)
}

pub(crate) fn fill_rows_tracked_impl(
    dst: &mut DeviceBuffer<f32>,
    rows: RowFill,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let h = metal_handle(dst, "fill_rows dst")?;
    let cap = dst.numel().min(handle_len(h));
    let Some(l) = plan_fill_rows(rows, cap)? else {
        return Ok(());
    };
    let dst_buf = raw_of(h, "fill_rows dst")?;
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = kernel(&ctx)?;
    let status = status_arg(&ctx)?;
    k.encode_fill(&ctx, dst_buf, (&l, rows.value.to_bits()), status, token)
        .map_err(launch_err)
}

/// 待たない NN GEMM。実際に使った経路を返す（実機テストが eager と突き合わせる）。
///
/// - 詰め: 8 の倍数でない側（と offset が 0 でない側）は、デバイス上で 0 詰めした一時バッファへ写す。
/// - 書き込み: `out` へ書くのは最後の切り出し 1 回だけで、それまでの失敗は `out` を変えない。
pub(crate) fn gemm_nn_auto_tracked_impl(
    a: DeviceBufferView<'_>,
    b: DeviceBufferView<'_>,
    dims: GemmNnDims,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
    token: &DispatchFailureCell,
) -> Result<tile::GemmRoute, BackendError> {
    let GemmNnDims { m, n, k } = dims;
    let ah = view_handle(&a, "gemm_nn_auto a")?;
    let bh = view_handle(&b, "gemm_nn_auto b")?;
    let o = out_spec(out, out_offset)?;
    if a.shape() != [m, k] || b.shape() != [k, n] {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: a.shape().to_vec(),
            rhs: b.shape().to_vec(),
        }));
    }
    let pp = plan_gemm_nn_pad(m, n, k, a.offset(), b.offset())?;
    let a_pad = (!pp.a_direct)
        .then(|| {
            plan_pad_copy(
                (a.offset(), k, handle_len(ah)),
                (m, k),
                (pp.m_eff, pp.k_eff),
                OutSpec {
                    offset: 0,
                    cap: pp.a_pad_len,
                },
            )
        })
        .transpose()?
        .flatten();
    let b_pad = (!pp.b_direct)
        .then(|| {
            plan_pad_copy(
                (b.offset(), n, handle_len(bh)),
                (k, n),
                (pp.k_eff, pp.n_eff),
                OutSpec {
                    offset: 0,
                    cap: pp.b_pad_len,
                },
            )
        })
        .transpose()?
        .flatten();
    let c_copy = plan_pad_copy((0, pp.n_eff, pp.c_pad_len), (m, n), (m, n), o)?
        .ok_or_else(|| BackendError::Unsupported("gemm_nn_auto: empty output".into()))?;
    // 直結線の側も、論理形ぶんの実体があることを書き込み前に確かめる。
    for (h, len, what) in [(ah, m * k, "a"), (bh, k * n, "b")] {
        if handle_len(h) < len {
            return Err(BackendError::InvalidArgument(format!(
                "gemm_nn_auto: {what} buffer shorter than the logical shape"
            )));
        }
    }
    let (a_buf, b_buf) = (raw_of(ah, "gemm_nn_auto a")?, raw_of(bh, "gemm_nn_auto b")?);
    let out_buf = raw_of(metal_handle(out, "gemm_nn_auto out")?, "gemm_nn_auto out")?;
    not_aliased(out_buf, &[("a", a_buf), ("b", b_buf)])?;

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k_small = kernel(&ctx)?;
    let gemm = context_cache::cached_gemm(&ctx).map_err(launch_err)?;
    let plan = gemm
        .plan_auto_nn_padded(&ctx, m, n, k)
        .map_err(launch_err)?;
    let alloc = |len: usize| MetalBuffer::alloc_uninit_pooled(&ctx, len).map_err(launch_err);
    let a_tmp = a_pad.map(|_| alloc(pp.a_pad_len)).transpose()?;
    let b_tmp = b_pad.map(|_| alloc(pp.b_pad_len)).transpose()?;
    let c_tmp = alloc(pp.c_pad_len)?;
    // 削減なしは従来どおり 3 個を先に作る（詰めない側の 1 個は使われない）。削減ありは使う分だけ。
    let mut pre = if replay_encode_runtime::lean() {
        [None, None, None]
    } else {
        [
            Some(new_status(&ctx)?),
            Some(new_status(&ctx)?),
            Some(new_status(&ctx)?),
        ]
    };
    let mut status_for = |i: usize| match pre[i].take() {
        Some(s) => Ok(StatusArg::Owned(s)),
        None => status_arg(&ctx),
    };

    if let (Some(l), Some(t)) = (a_pad.as_ref(), a_tmp.as_ref()) {
        k_small
            .encode_pad_copy(&ctx, (a_buf, t), l, status_for(0)?, token)
            .map_err(launch_err)?;
    }
    if let (Some(l), Some(t)) = (b_pad.as_ref(), b_tmp.as_ref()) {
        k_small
            .encode_pad_copy(&ctx, (b_buf, t), l, status_for(1)?, token)
            .map_err(launch_err)?;
    }
    gemm.encode_auto_nn_padded_tracked(
        &ctx,
        &plan,
        a_tmp.as_ref().unwrap_or(a_buf),
        b_tmp.as_ref().unwrap_or(b_buf),
        &c_tmp,
        token,
    )
    .map_err(launch_err)?;
    k_small
        .encode_pad_copy(&ctx, (&c_tmp, out_buf), &c_copy, status_for(2)?, token)
        .map_err(launch_err)?;
    // 一時バッファは各 encode の resources に保持され、プールへの返却は GPU 完了まで保留される。
    Ok(plan.route)
}

/// status の束（R3）の実機確認。失敗はその呼び出しの token だけへ付き、成功の token は無傷のまま。
#[cfg(all(test, target_os = "macos"))]
mod status_slot_tests {
    use fandhe_ai_tensor_core::DispatchFailureCell;
    use fandhe_ai_tensor_core::device::BackendError;

    use super::*;
    use crate::replay_encode_runtime as rt;

    /// 既定（削減あり）へ戻す。
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            rt::set_lean(rt::REPLAY_ENCODE_LEAN_DEFAULT);
        }
    }

    /// `ok` は dst[0..2]（範囲内）、偽なら dst[2..6]（4 要素の dst を越えるので status が立つ）を埋める。
    fn fill(
        ctx: &MetalContext,
        k: &MetalReplaySmall,
        dst: &MetalBuffer,
        ok: bool,
        token: &DispatchFailureCell,
    ) {
        let l = if ok {
            FillLaunch {
                total: 2,
                start: 0,
                dst_end: 4,
            }
        } else {
            FillLaunch {
                total: 4,
                start: 2,
                dst_end: 4,
            }
        };
        let status = status_arg(ctx).unwrap();
        k.encode_fill(ctx, dst, (&l, 7.0f32.to_bits()), status, token)
            .unwrap();
    }

    fn run(lean: bool) -> u64 {
        rt::set_lean(lean);
        // 専有の context: 他のテストの encode・同期がバッチの境界を動かさない。
        let ctx = MetalContext::new().unwrap();
        let k = kernel(&context_cache::cached_context().unwrap()).unwrap();
        let dst = MetalBuffer::new_with_data(&ctx, &[0.0f32; 4]).unwrap();
        let pattern = [true, false, true, false, true];
        let tokens: Vec<DispatchFailureCell> =
            pattern.iter().map(|_| DispatchFailureCell::new()).collect();
        let before = rt::snapshot().small_buffers;
        for (ok, t) in pattern.iter().zip(&tokens) {
            fill(&ctx, &k, &dst, *ok, t);
        }
        ctx.synchronize().unwrap();
        let made = rt::snapshot().small_buffers - before;
        for (i, (ok, t)) in pattern.iter().zip(&tokens).enumerate() {
            if *ok {
                assert!(!t.is_set(), "lean={lean} #{i}: 成功の token が失敗になった");
            } else {
                assert!(
                    matches!(t.take(), Some(BackendError::InvalidArgument(_))),
                    "lean={lean} #{i}: 失敗が付かない"
                );
            }
        }
        // 範囲内の書き込みは行われ、範囲外は書かれない。
        let got: Vec<u32> = dst.read_to_vec().iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, vec![7.0f32.to_bits(); 4], "lean={lean}");
        made
    }

    #[test]
    #[ignore = "Metal 実機"]
    fn failures_land_only_on_their_own_token() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let _restore = Restore;
        // 削減なしは呼び出しごとに 1 個、削減ありはバッチの束 1 個だけを作る。
        assert_eq!(run(false), 5);
        assert_eq!(run(true), 1);
    }

    #[test]
    #[ignore = "Metal 実機"]
    fn slots_span_auto_flushed_batches() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let _restore = Restore;
        rt::set_lean(true);
        // 専有の context: 他のテストの encode・同期がバッチの境界を動かさない。
        let ctx = MetalContext::new().unwrap();
        let k = kernel(&context_cache::cached_context().unwrap()).unwrap();
        let dst = MetalBuffer::new_with_data(&ctx, &[0.0f32; 4]).unwrap();
        // 自動 flush（256 dispatch）をまたぐ。最後の 1 個だけ失敗させる。
        let n = crate::batch_state::MAX_DISPATCHES_PER_BATCH + 44;
        let tokens: Vec<DispatchFailureCell> = (0..n).map(|_| DispatchFailureCell::new()).collect();
        let before = rt::snapshot().small_buffers;
        for (i, t) in tokens.iter().enumerate() {
            fill(&ctx, &k, &dst, i + 1 != n, t);
        }
        ctx.synchronize().unwrap();
        assert_eq!(
            rt::snapshot().small_buffers - before,
            2,
            "束はバッチごとに 1 個"
        );
        for (i, t) in tokens.iter().enumerate() {
            assert_eq!(t.is_set(), i + 1 == n, "#{i}");
        }
    }
}
