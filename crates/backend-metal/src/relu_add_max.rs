//! `relu → broadcast 加算 → 軸 max` を 1 回の upload・同期・download で実行する（イシュー #4896）。
//!
//! 最終軸の縮約で mask の形が合えば融合カーネル 1 dispatch（`crate::relu_mask_max`。イシュー #5059）、
//! 合わなければ per-op 経路と同じ 3 カーネル（`relu_f32`・`add_bcast_f32`・`reduce_max_axis_f32`）を
//! 1 つの `dispatch_sync` に順に積む。カーネル・オペランド順が同じなので値は per-op と bit 一致する。
//! 照合・形の検査は `crate::relu_add_max_model` が起動前に済ませる。

use fandhe_ai_tensor_core::{BackendError, Tensor};

use crate::broadcast_elementwise_model::plan_broadcast_binary;
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::elementwise::MetalElementwise;
use crate::error::MetalError;
use crate::reduce::MetalReduce;
use crate::relu_add_max_model::ReluAddMaxProgram;
use crate::relu_mask_max::{FusedInput, run as fused_run};
use crate::relu_mask_max_model::mask_div_for_shapes;

fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

/// 計画に従い `(加算結果, 軸 max)` を返す。
/// - 前提: `program` は同じ `x`・`mask` の形で `match_relu_add_max` を通っている
/// - エラー: 非連続入力・確保失敗・起動失敗は `KernelLaunchFailed`
pub(crate) fn run(
    ctx: &MetalContext,
    ew: &MetalElementwise,
    reduce: &MetalReduce,
    program: &ReluAddMaxProgram,
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    max_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
    let (a_shape, b_shape) = if program.mask_is_lhs {
        (mask.shape(), x.shape())
    } else {
        (x.shape(), mask.shape())
    };
    let bcast = plan_broadcast_binary(a_shape, b_shape)
        .ok_or_else(|| BackendError::KernelLaunchFailed("relu_add_max: broadcast plan".into()))?;
    let x_slice = x
        .as_slice()
        .ok_or_else(|| BackendError::KernelLaunchFailed("relu_add_max: x not contiguous".into()))?;
    let m_slice = mask.as_slice().ok_or_else(|| {
        BackendError::KernelLaunchFailed("relu_add_max: mask not contiguous".into())
    })?;
    if x_slice.len() != bcast.numel()
        || m_slice.len()
            != if program.mask_is_lhs {
                bcast.a_len()
            } else {
                bcast.b_len()
            }
    {
        return Err(BackendError::KernelLaunchFailed(
            "relu_add_max: leaf length mismatch".into(),
        ));
    }
    // 融合カーネル（1 dispatch）。最終軸の縮約で、mask が `[.., 1.., T]` の形のときだけ。
    // `inner == 1` と最終軸の長さの一致で、縮約軸が最終軸であることを確かめる（fill 側の `axis_index + 1 == n` と同じ条件）。
    // 外れたら下の 3 dispatch 経路へ戻る（fail-closed）。
    if ew.relu_mask_max_available()
        && program.axis.inner == 1
        && x.shape().last() == Some(&program.axis.axis_len)
        && crate::relu_mask_max_model::fused_grid_fits(program.axis.lanes)
        && let Some(mask_div) = mask_div_for_shapes(x.shape(), mask.shape())
    {
        let input = FusedInput {
            mode: u32::from(!program.mask_is_lhs),
            fill_value: 0.0,
            x: x_slice,
            mask: m_slice,
            mask_div,
            lanes: program.axis.lanes,
            axis_len: program.axis.axis_len,
        };
        return fused_run(ctx, ew, &input, x.shape(), max_shape);
    }
    let numel = bcast.numel();
    let lanes = program.axis.lanes;
    let to_u32 = |v: usize| {
        u32::try_from(v)
            .map_err(|_| BackendError::KernelLaunchFailed("relu_add_max: u32 overflow".into()))
    };
    let (numel_u, lanes_u, axis_len_u, inner_u) = (
        to_u32(numel)?,
        to_u32(lanes)?,
        to_u32(program.axis.axis_len)?,
        to_u32(program.axis.inner)?,
    );

    let x_buf = MetalBuffer::new_with_data(ctx, x_slice).map_err(launch_err)?;
    let m_buf = MetalBuffer::new_with_data(ctx, m_slice).map_err(launch_err)?;
    let tmp_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel).map_err(launch_err)?;
    let y_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel).map_err(launch_err)?;
    let max_buf = MetalBuffer::alloc_uninit_pooled(ctx, lanes).map_err(launch_err)?;

    ctx.dispatch_sync(|encoder| {
        ew.encode_relu(encoder, &x_buf, &tmp_buf, numel_u);
        if program.mask_is_lhs {
            ew.encode_add_bcast(encoder, &m_buf, &tmp_buf, &y_buf, &bcast);
        } else {
            ew.encode_add_bcast(encoder, &tmp_buf, &m_buf, &y_buf, &bcast);
        }
        reduce.encode_max_axis(encoder, &y_buf, &max_buf, lanes_u, axis_len_u, inner_u);
    })
    .map_err(launch_err)?;

    let y = Tensor::new(y_buf.read_to_vec(), x.shape()).map_err(BackendError::ShapeMismatch)?;
    let m = Tensor::new(max_buf.read_to_vec(), max_shape).map_err(BackendError::ShapeMismatch)?;
    Ok((y, m))
}
