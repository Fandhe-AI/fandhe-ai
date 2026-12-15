//! 3 枝の embedding gather 融合順伝播（`shaders/replay_c3_fused.metal`）の起動 API（macOS 限定）。
//! `ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → 切り替え・形（`replay_c3_fused_model::plan_multi_forward`）→ 領域・別名 → 確保 → encode 1 回。
//!   encode より前の失敗はすべて `Err` で、出力には書かない。待たず、完了と失敗は `token` で回収する。
//! - 数値は枝ごとの `conv_pool_fused` と `to_bits` 一致する契約（実機テストが突き合わせる）。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::replay_parts::EmbedConvPoolMultiForwardArgs;

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::context_cache;
use crate::conv_pool_fused_model::FusedGate;
use crate::encoder_args::{
    BufferArg, CheckedBufferArg, check_buffer_args, set_buffer_arg, set_buffer_arg_at, set_u32_args,
};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::memory::{MetalBufferHandle, map_metal_error};
use crate::pipeline::{self, MtlPipeline};
use crate::replay_c3_fused_model::{BranchShape, MultiPlan, THREADS, plan_multi_forward};

const MSL_SRC: &str = include_str!("shaders/replay_c3_fused.metal");

/// 融合カーネルのコンパイル済みパイプライン。
pub struct MetalReplayC3Fused {
    fwd: objc2::rc::Retained<MtlPipeline>,
}

pub(crate) fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

impl MetalReplayC3Fused {
    /// MSL を実行時コンパイルする（独立ライブラリ。失敗しても既存カーネルへ波及しない）。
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
            fwd: pipeline::make_pipeline(ctx.device(), &library, "embed_conv_pool_multi_forward")?,
        })
    }

    fn gate(&self, ctx: &MetalContext) -> FusedGate {
        FusedGate {
            apple7: ctx.caps().metal_apple7_supported,
            simdgroup_enabled: crate::conv_simdgroup_runtime::enabled(),
            resident_enabled: crate::conv_forward_resident_runtime::conv_forward_resident_enabled(),
            simd_width: self.fwd.threadExecutionWidth(),
            max_threads: self.fwd.maxTotalThreadsPerThreadgroup(),
        }
    }
}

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

/// 入力 view（device 一致と論理要素数だけ確認済み。実体バッファは計画の検査後に [`InView::resolve`] で取る）。
pub(crate) struct InView<'a> {
    handle: &'a MetalBufferHandle,
    offset: usize,
    pub(crate) numel: usize,
    what: &'static str,
}

pub(crate) fn in_view<'a>(
    v: &DeviceBufferView<'a>,
    what: &'static str,
) -> Result<InView<'a>, BackendError> {
    let handle = metal_handle(v.buffer(), what)?;
    let numel = v
        .shape()
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    Ok(InView {
        handle,
        offset: v.offset(),
        numel,
        what,
    })
}

/// 解決済みの入力（実体バッファ付き）。
pub(crate) struct ResolvedIn<'a> {
    pub(crate) buf: &'a MetalBuffer,
    pub(crate) offset: usize,
    pub(crate) numel: usize,
}

impl<'a> InView<'a> {
    pub(crate) fn resolve(&self) -> Result<ResolvedIn<'a>, BackendError> {
        Ok(ResolvedIn {
            buf: raw_of(self.handle, self.what)?,
            offset: self.offset,
            numel: self.numel,
        })
    }
}

/// 出力の実体。`required` 以上の長さ（論理長と実体長の小さい方）を要求する。
/// 実体が無い（0 要素で未割当）ときの長さは 0 とみなし、不足は実体の取り出しより先に `InvalidArgument` にする。
fn out_view<'a>(
    out: &'a DeviceBuffer<f32>,
    required: usize,
    what: &str,
) -> Result<&'a MetalBuffer, BackendError> {
    let h = metal_handle(out, what)?;
    let real_len = h.buffer.as_ref().map_or(0, MetalBuffer::len);
    if out.numel().min(real_len) < required {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: buffer shorter than the required {required} elements"
        )));
    }
    raw_of(h, what)
}

/// 3 枝融合順伝播の本体。
pub(crate) fn embed_conv_pool_multi_forward_tracked_impl(
    args: EmbedConvPoolMultiForwardArgs<'_>,
    pooled3: &mut DeviceBuffer<f32>,
    info: &mut DeviceBuffer<f32>,
    bits: &mut DeviceBuffer<f32>,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    // device の一致を最優先で検査する（形の判定より前）。
    for (b, what) in [(&*pooled3, "pooled3"), (&*info, "info"), (&*bits, "bits")] {
        metal_handle(b, what)?;
    }
    let ids = in_view(&args.ids, "ids")?;
    let table = in_view(&args.table, "table")?;
    let mut branch_views = Vec::with_capacity(args.branches.len());
    for br in args.branches {
        let w = in_view(&br.w, "w")?;
        let b = br.b.as_ref().map(|v| in_view(v, "bias")).transpose()?;
        let m = in_view(&br.mask, "mask")?;
        branch_views.push((w, b, m));
    }

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = context_cache::cached_replay_c3_fused(&ctx).map_err(launch_err)?;
    // 計画（形・u32 の収まり・装置の判定）は実体バッファの取り出しより前に行う。
    let shapes: Vec<BranchShape<'_>> = args
        .branches
        .iter()
        .map(|br| BranchShape {
            w: br.w.shape(),
            b: br.b.as_ref().map(DeviceBufferView::shape),
            mask: br.mask.shape(),
            padding: br.padding,
        })
        .collect();
    let plan: MultiPlan =
        plan_multi_forward(args.ids.shape(), args.table.shape(), &shapes, k.gate(&ctx))?;
    let l = &plan.layout;

    // 形の検査を通ってから実体バッファを取り出す（0 要素で未割当の入力は ShapeMismatch 等が先に返る）。
    let ids = ids.resolve()?;
    let table = table.resolve()?;
    let branch_views = branch_views
        .iter()
        .map(|(w, b, m)| {
            Ok((
                w.resolve()?,
                b.as_ref().map(InView::resolve).transpose()?,
                m.resolve()?,
            ))
        })
        .collect::<Result<Vec<_>, BackendError>>()?;

    let pooled_buf = out_view(pooled3, l.pooled_len, "pooled3")?;
    let info_buf = out_view(info, l.info_len, "info")?;
    let bits_buf = out_view(bits, l.bits_len, "bits")?;
    // 出力どうし・出力と入力が同じ MTLBuffer を指すなら拒否する。
    let outs = [
        ("pooled3", buf_id(pooled_buf)),
        ("info", buf_id(info_buf)),
        ("bits", buf_id(bits_buf)),
    ];
    for (i, (name, id)) in outs.iter().enumerate() {
        if outs[..i].iter().any(|(_, o)| o == id) {
            return Err(BackendError::InvalidArgument(format!(
                "embed_conv_pool_multi_forward: {name} aliases another output"
            )));
        }
        let aliased_in = [&ids.buf, &table.buf]
            .into_iter()
            .chain(branch_views.iter().flat_map(|(w, b, m)| {
                [Some(&w.buf), b.as_ref().map(|v| &v.buf), Some(&m.buf)]
                    .into_iter()
                    .flatten()
            }))
            .any(|b| buf_id(b) == *id);
        if aliased_in {
            return Err(BackendError::InvalidArgument(format!(
                "embed_conv_pool_multi_forward: {name} aliases an input buffer"
            )));
        }
    }

    // 結線の検査（offset 付き・長さ・書き込み範囲の重なり）。
    let dummy = MetalBuffer::new_with_data(&ctx, &[0.0f32]).map_err(launch_err)?;
    let mut specs = vec![
        input_arg(&ids, 0),
        input_arg(&table, 1),
        output_arg(pooled_buf, l.pooled_len, 11),
        output_arg(info_buf, l.info_len, 12),
        output_arg(bits_buf, l.bits_len, 13),
    ];
    for (i, (w, b, m)) in branch_views.iter().enumerate() {
        specs.push(input_arg(w, 2 + 3 * i));
        if let Some(b) = b {
            specs.push(input_arg(b, 3 + 3 * i));
        }
        specs.push(input_arg(m, 4 + 3 * i));
    }
    let checked = check_buffer_args(&specs).map_err(|e| {
        BackendError::InvalidArgument(format!("embed_conv_pool_multi_forward: {e:?}"))
    })?;

    let params = plan.params_u32();
    let params_buf = MetalIndexBuffer::new_with_u32(&ctx, &params).map_err(launch_err)?;
    let status = MetalIndexBuffer::new_with_u32(&ctx, &[0u32]).map_err(launch_err)?;
    let scalars = plan.u32_args();
    let (gx, gy) = plan.grid();

    // 使わない枝・無い bias は 1 要素のダミーを結線する（カーネルは長さ 0 の枝を読まない）。
    let mut resources = vec![
        ids.buf.raw(),
        table.buf.raw(),
        pooled_buf.raw(),
        info_buf.raw(),
        bits_buf.raw(),
        params_buf.raw(),
        dummy.raw(),
    ];
    for (w, b, m) in &branch_views {
        resources.push(w.buf.raw());
        if let Some(b) = b {
            resources.push(b.buf.raw());
        }
        resources.push(m.buf.raw());
    }
    let bound: Vec<usize> = specs.iter().map(|s| s.index).collect();
    let by_index = |i: usize| -> Option<&CheckedBufferArg<'_>> {
        bound.iter().position(|&x| x == i).map(|p| &checked[p])
    };

    ctx.encode_with_status(
        "embed_conv_pool_multi_forward",
        &resources,
        token,
        status,
        |encoder, status_raw| {
            encoder.setComputePipelineState(&k.fwd);
            for idx in 0..=13usize {
                match by_index(idx) {
                    Some(a) => set_buffer_arg_at(encoder, a),
                    None => set_buffer_arg(encoder, dummy.raw(), idx),
                }
            }
            set_buffer_arg(encoder, status_raw, 14);
            set_buffer_arg(encoder, params_buf.raw(), 15);
            set_u32_args(encoder, &scalars, 16);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gx,
                    height: gy,
                    depth: 1,
                },
                MTLSize {
                    width: THREADS,
                    height: 1,
                    depth: 1,
                },
            );
        },
    )
    .map_err(launch_err)
}

pub(crate) fn input_arg<'a>(v: &ResolvedIn<'a>, index: usize) -> BufferArg<'a> {
    BufferArg {
        buf: v.buf,
        offset_elems: v.offset,
        numel: v.numel,
        elem_size: 4,
        writable: false,
        index,
    }
}

fn output_arg(buf: &MetalBuffer, numel: usize, index: usize) -> BufferArg<'_> {
    BufferArg {
        buf,
        offset_elems: 0,
        numel,
        elem_size: 4,
        writable: true,
        index,
    }
}
