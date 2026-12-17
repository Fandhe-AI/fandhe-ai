//! 再生の非有限検査 `nonfinite_flags_or_tracked`（`shaders/replay_nonfinite.metal`）の起動 API（macOS 限定）。
//! `ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → `plan_nonfinite`（区間の全長・カテゴリのビット・u32 上限）→ 別名の検査 →
//!   結線の検査（`check_buffer_args`）→ encode。encode より前の失敗はすべて `Err` で、フラグには書かない。
//! - 区間は最大 4 つを 1 回の dispatch に束ねる。待たず、完了と失敗は `token` で回収する。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::buffer::DeviceBuffer;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::NonFiniteRange;

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::context_cache;
use crate::encoder_args::{
    BufferArg, check_buffer_args, set_buffer_arg, set_buffer_arg_at, set_u32_args,
};
use crate::error::MetalError;
use crate::memory::map_metal_error;
use crate::pipeline::{self, MtlPipeline};
use crate::replay_nonfinite_model::{GROUP_LANES, SourceSpec, plan_nonfinite};
use crate::replay_small::{buf_id, handle_len, launch_err, metal_handle, raw_of, view_handle};

const MSL_SRC: &str = include_str!("shaders/replay_nonfinite.metal");
const THREADGROUP_WIDTH: usize = 256;
/// `[[buffer(i)]]`: 区間 0〜3、フラグ、以降は `total`・`len*`・`bits*`・`ran_bit`。
const FLAGS_INDEX: usize = 4;
const SCALARS_INDEX: usize = 5;

/// 非有限検査のコンパイル済みパイプライン。
pub struct MetalReplayNonFinite {
    or: objc2::rc::Retained<MtlPipeline>,
}

impl MetalReplayNonFinite {
    /// MSL を実行時コンパイルする（独立ライブラリ。失敗しても既存カーネルへ波及しない）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let library = pipeline::compile_source(ctx.device(), MSL_SRC)?;
        Ok(Self {
            or: pipeline::make_pipeline(ctx.device(), &library, "replay_nonfinite_or_u32")?,
        })
    }
}

pub(crate) fn nonfinite_flags_or_tracked_impl(
    ranges: &[NonFiniteRange<'_>],
    flags: &mut DeviceBuffer<f32>,
    word: usize,
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let flag_handle = metal_handle(flags, "nonfinite flags")?;
    let flag_len = flags.numel().min(handle_len(flag_handle));
    let mut specs = Vec::with_capacity(ranges.len());
    let mut handles = Vec::with_capacity(ranges.len());
    for r in ranges {
        let h = view_handle(&r.src, "nonfinite src")?;
        specs.push(SourceSpec {
            offset: r.src.offset(),
            len: r.src.numel(),
            buf_len: handle_len(h),
            bits: r.bits,
        });
        handles.push(h);
    }
    let groups = plan_nonfinite(&specs, (word, flag_len))?;
    if groups.is_empty() {
        return Ok(());
    }
    let flag_buf = raw_of(flag_handle, "nonfinite flags")?;
    let mut srcs: Vec<Option<&MetalBuffer>> = vec![None; ranges.len()];
    for g in &groups {
        for &i in &g.members[..g.count] {
            let b = raw_of(handles[i], "nonfinite src")?;
            if buf_id(b) == buf_id(flag_buf) {
                return Err(BackendError::InvalidArgument(
                    "nonfinite: the flag buffer aliases a checked buffer".into(),
                ));
            }
            srcs[i] = Some(b);
        }
    }
    // 全 dispatch の結線を、最初の encode より前に検査する。
    let mut checked = Vec::with_capacity(groups.len());
    for g in &groups {
        let mut args = Vec::with_capacity(g.count + 1);
        for (lane, &i) in g.members[..g.count].iter().enumerate() {
            let buf = srcs[i].ok_or_else(|| {
                BackendError::InvalidArgument("nonfinite: source buffer is missing".into())
            })?;
            args.push(BufferArg {
                buf,
                offset_elems: specs[i].offset,
                numel: specs[i].len,
                elem_size: 4,
                writable: false,
                index: lane,
            });
        }
        args.push(BufferArg {
            buf: flag_buf,
            offset_elems: word,
            numel: 1,
            elem_size: 4,
            writable: true,
            index: FLAGS_INDEX,
        });
        checked.push(
            check_buffer_args(&args)
                .map_err(|e| BackendError::InvalidArgument(format!("nonfinite: {e:?}")))?,
        );
    }

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = context_cache::cached_replay_nonfinite(&ctx).map_err(launch_err)?;
    let width = THREADGROUP_WIDTH
        .min(k.or.maxTotalThreadsPerThreadgroup())
        .max(1);
    for (g, args) in groups.iter().zip(&checked) {
        let first = srcs[g.members[0]].ok_or_else(|| {
            BackendError::InvalidArgument("nonfinite: source buffer is missing".into())
        })?;
        let mut resources = vec![flag_buf.raw()];
        resources.extend(
            g.members[..g.count]
                .iter()
                .filter_map(|&i| srcs[i])
                .map(|b| b.raw()),
        );
        let scalars = [
            g.total, g.lens[0], g.lens[1], g.lens[2], g.lens[3], g.bits[0], g.bits[1], g.bits[2],
            g.bits[3], g.ran_bit,
        ];
        ctx.encode("replay_nonfinite", &resources, Some(token), |encoder| {
            encoder.setComputePipelineState(&k.or);
            for arg in &args[..g.count] {
                set_buffer_arg_at(encoder, arg);
            }
            // 使わない区間は読まない（長さ 0）。結線だけ先頭の実体で埋める。
            for lane in g.count..GROUP_LANES {
                set_buffer_arg(encoder, first.raw(), lane);
            }
            set_buffer_arg_at(encoder, &args[g.count]);
            set_u32_args(encoder, &scalars, SCALARS_INDEX);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (g.total as usize).div_ceil(width),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width,
                    height: 1,
                    depth: 1,
                },
            );
        })
        .map_err(launch_err)?;
    }
    Ok(())
}
