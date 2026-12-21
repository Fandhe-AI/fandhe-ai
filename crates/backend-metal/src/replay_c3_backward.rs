//! 3 枝の疎な逆伝播と dX 合流の融合カーネル（`shaders/replay_c3_backward.metal`）の起動 API（macOS 限定）。
//! `ops.rs` が薄く委譲する。
//!
//! - 順序: device 一致 → 計画（`replay_c3_backward_model::plan_multi_backward`）→ 別名 → 結線の検査 → encode 1 回。
//!   encode より前の失敗はすべて `Err` で、出力には書かない。待たず、完了と失敗は `token` で回収する。
//! - 数値は枝ごとの `conv_pool_fused_backward` を流し eager と同じ f32 加算で合流した結果と `to_bits` 一致する契約。
//! - dX の合流は、両項が 0 または指数部 27〜254 の正規数のときだけ GPU のネイティブ f32 加算で行い、それ以外は
//!   binary64 経由で足す。どちらも同じ bit 列になる（条件はシェーダ冒頭の契約）。
//! - 結線は `encoder_args` の安全ヘルパだけを使い、新規 `unsafe` を持たない。

use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::buffer::DeviceBuffer;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::replay_parts::ConvPoolMultiBackwardArgs;

use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::context::MetalContext;
use crate::context_cache;
use crate::conv_pool_fused_backward::BACKWARD_ENABLED;
use crate::encoder_args::{
    BufferArg, CheckedBufferArg, check_buffer_args, set_buffer_arg, set_buffer_arg_at, set_u32_args,
};
use crate::error::MetalError;
use crate::memory::map_metal_error;
use crate::pipeline::{self, MtlPipeline};
use crate::replay_c3_backward_model::{
    BackwardBranchShape, BackwardInputs, MultiBackwardPlan, THREADS, plan_multi_backward,
};
use crate::replay_c3_fused::{
    InView, buf_id, in_view, input_arg, launch_err, metal_handle, raw_of,
};
use objc2_metal::MTLComputePipelineState;

/// 融合カーネル（`embedding_backward_csr.metal` の soft-f64 部品を前置して共有する）。
const MSL_SRC: &str = concat!(
    include_str!("shaders/embedding_backward_csr.metal"),
    "\n",
    include_str!("shaders/replay_c3_backward.metal")
);

/// カーネルのコンパイル済みパイプライン。
pub struct MetalReplayC3Backward {
    bwd: objc2::rc::Retained<MtlPipeline>,
}

impl MetalReplayC3Backward {
    /// MSL を実行時コンパイルする（独立ライブラリ。失敗しても既存カーネルへ波及しない）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let library = pipeline::compile_source(ctx.device(), MSL_SRC)?;
        Ok(Self {
            bwd: pipeline::make_pipeline(ctx.device(), &library, "conv_pool_multi_backward")?,
        })
    }
}

/// 出力バッファの確保実体と論理要素数の小さい方。実体が無いときは 0。
fn out_cap(out: &DeviceBuffer<f32>, what: &str) -> Result<usize, BackendError> {
    let h = metal_handle(out, what)?;
    Ok(out
        .numel()
        .min(h.buffer.as_ref().map_or(0, MetalBuffer::len)))
}

/// 1 個のスロットの結線先。
enum Slot<'a, 'b> {
    Checked(&'a CheckedBufferArg<'b>),
    Dummy(&'a MtlBuffer),
}

/// 3 枝融合逆伝播の本体。
pub(crate) fn conv_pool_multi_backward_tracked_impl(
    args: ConvPoolMultiBackwardArgs<'_>,
    grad: &mut DeviceBuffer<f32>,
    dx: (&mut DeviceBuffer<f32>, usize),
    token: &DispatchFailureCell,
) -> Result<(), BackendError> {
    let (dx_out, dx_offset) = dx;
    if !BACKWARD_ENABLED {
        return Err(BackendError::Unsupported(
            "conv_pool_multi_backward(metal): disabled".into(),
        ));
    }
    // device の一致を最優先で検査する（形の判定より前）。
    let grad_cap = out_cap(grad, "grad")?;
    let dx_cap = out_cap(dx_out, "dx")?;
    let ids = in_view(&args.ids, "ids")?;
    let table = in_view(&args.table, "table")?;
    let info = in_view(&args.info, "info")?;
    let bits = in_view(&args.bits, "bits")?;
    let mut branch_views = Vec::with_capacity(args.branches.len());
    for br in args.branches {
        branch_views.push((in_view(&br.w, "w")?, in_view(&br.g, "g")?));
    }

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let k = context_cache::cached_replay_c3_backward(&ctx).map_err(launch_err)?;
    let shapes: Vec<BackwardBranchShape<'_>> = args
        .branches
        .iter()
        .map(|br| BackwardBranchShape {
            w: br.w.shape(),
            g: br.g.shape(),
            padding: br.padding,
            need: br.need,
            dw_offset: br.dw_offset,
            db_offset: br.db_offset,
        })
        .collect();
    let plan: MultiBackwardPlan = plan_multi_backward(&BackwardInputs {
        ids_shape: args.ids.shape(),
        table_shape: args.table.shape(),
        info_numel: info.numel,
        bits_numel: bits.numel,
        branches: &shapes,
        merge_order: args.merge_order,
        grad_cap,
        dx_offset,
        dx_cap,
        max_threads: k.bwd.maxTotalThreadsPerThreadgroup(),
    })?;

    // 形の検査を通ってから実体バッファを取り出す。
    let ids = ids.resolve()?;
    let table = table.resolve()?;
    let info = info.resolve()?;
    let bits = bits.resolve()?;
    let branch_views = branch_views
        .iter()
        .map(|(w, g): &(InView<'_>, InView<'_>)| Ok((w.resolve()?, g.resolve()?)))
        .collect::<Result<Vec<_>, BackendError>>()?;
    // dW・db を求める枝が無いときは grad を使わない（未割当の 0 要素でも失敗させない）。
    let grad_needed = args.branches.iter().any(|b| b.need.dw || b.need.db);
    let grad_buf = if grad_needed {
        Some(raw_of(metal_handle(grad, "grad")?, "grad")?)
    } else {
        None
    };
    let dx_buf = raw_of(metal_handle(dx_out, "dx")?, "dx")?;

    // 出力どうし・出力と入力が同じ MTLBuffer を指すなら拒否する。
    let (grad_id, dx_id) = (grad_buf.map(buf_id), buf_id(dx_buf));
    if grad_id == Some(dx_id) {
        return Err(BackendError::InvalidArgument(
            "conv_pool_multi_backward: dx aliases grad".into(),
        ));
    }
    let inputs = [&ids.buf, &table.buf, &info.buf, &bits.buf]
        .into_iter()
        .chain(branch_views.iter().flat_map(|(w, g)| [&w.buf, &g.buf]));
    for b in inputs {
        let id = buf_id(b);
        if grad_id == Some(id) || id == dx_id {
            return Err(BackendError::InvalidArgument(
                "conv_pool_multi_backward: an output aliases an input buffer".into(),
            ));
        }
    }

    // 結線の検査（offset 付き・長さ・書き込み範囲の重なり）。
    let dummy = crate::replay_shared::readonly_dummy(&ctx).map_err(launch_err)?;
    // grad（10）は書き込み可能なので、未使用でも共有の dummy を結線しない。
    let grad_dummy = match grad_buf {
        Some(_) => None,
        None => Some(crate::replay_shared::writable_dummy(&ctx, &dummy).map_err(launch_err)?),
    };
    let mut specs = vec![
        input_arg(&ids, 0),
        input_arg(&table, 1),
        input_arg(&info, 2),
        input_arg(&bits, 3),
        BufferArg {
            buf: dx_buf,
            offset_elems: dx_offset,
            numel: plan.dx_len,
            elem_size: 4,
            writable: true,
            index: 11,
        },
    ];
    if let Some(buf) = grad_buf {
        specs.push(BufferArg {
            buf,
            offset_elems: 0,
            numel: grad_cap,
            elem_size: 4,
            writable: true,
            index: 10,
        });
    }
    for (i, (w, g)) in branch_views.iter().enumerate() {
        specs.push(input_arg(w, 4 + 2 * i));
        specs.push(input_arg(g, 5 + 2 * i));
    }
    let checked = check_buffer_args(&specs)
        .map_err(|e| BackendError::InvalidArgument(format!("conv_pool_multi_backward: {e:?}")))?;

    let params_buf =
        crate::replay_shared::params_table(&ctx, &plan.params_u32()).map_err(launch_err)?;
    let status = crate::replay_small::status_arg(&ctx)?;
    let scalars = plan.u32_args();

    // 使わない枝の w・g は 1 要素のダミーを結線する（カーネルは枝の数を超えて読まない）。
    let mut resources = vec![
        ids.buf.raw(),
        table.buf.raw(),
        info.buf.raw(),
        bits.buf.raw(),
        dx_buf.raw(),
        &*params_buf,
        &*dummy,
    ];
    resources.extend(grad_buf.map(|b| b.raw()));
    resources.extend(grad_dummy.as_deref());
    for (w, g) in &branch_views {
        resources.push(w.buf.raw());
        resources.push(g.buf.raw());
    }
    let bound: Vec<usize> = specs.iter().map(|s| s.index).collect();
    let by_index = |i: usize| -> Option<&CheckedBufferArg<'_>> {
        bound.iter().position(|&x| x == i).map(|p| &checked[p])
    };
    // slot 10（書き込み可能）は grad か専用 dummy だけを結線する。どちらも無ければ encode 前に失敗させる。
    let bindings = (0..=11usize)
        .map(|idx| match by_index(idx) {
            Some(a) => Ok(Slot::Checked(a)),
            None if idx == 10 => grad_dummy.as_deref().map(Slot::Dummy).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "conv_pool_multi_backward: writable slot 10 has neither grad nor its own dummy"
                        .into(),
                )
            }),
            None => Ok(Slot::Dummy(&dummy)),
        })
        .collect::<Result<Vec<_>, BackendError>>()?;
    let grid = plan.grid();

    ctx.encode_with_status_at(
        "conv_pool_multi_backward",
        &resources,
        token,
        (status, 12),
        |encoder, status| {
            encoder.setComputePipelineState(&k.bwd);
            for (idx, slot) in bindings.iter().enumerate() {
                match slot {
                    Slot::Checked(a) => set_buffer_arg_at(encoder, a),
                    Slot::Dummy(d) => set_buffer_arg(encoder, d, idx),
                }
            }
            status.bind(encoder);
            set_buffer_arg(encoder, &params_buf, 13);
            set_u32_args(encoder, &scalars, 14);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: grid,
                    height: 1,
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
