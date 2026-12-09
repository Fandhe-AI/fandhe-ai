//! `relu → masked_fill → 軸 max` を 1 回の upload・同期・download で実行する（イシュー #5009）。
//!
//! 新しい MSL は持たず、per-op 経路と同じ 3 カーネル（`relu_f32`・`ew_masked_fill_f32`・
//! `reduce_max_axis_f32`）を 1 つの `dispatch_sync` に順に積む。カーネル・引数順が同じなので
//! 値は per-op と bit 一致する。照合は `crate::relu_masked_fill_max_model` が起動前に済ませる。

use fandhe_ai_tensor_core::{BackendError, Tensor, reduce_out_shape};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::elementwise::MetalElementwise;
use crate::error::MetalError;
use crate::reduce::MetalReduce;
use crate::relu_masked_fill_max_model::ReluMaskedFillMaxProgram;

fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

/// 計画に従い `(masked_fill の出力 y, 軸 max)` を返す。
/// - 前提: `program` は同じ形で `match_relu_masked_fill_max` を通り、`mask` は `x` と同 shape の連続テンソル
/// - エラー: 非連続入力・長さ不整合・確保失敗・起動失敗は `KernelLaunchFailed`
pub(crate) fn run(
    ctx: &MetalContext,
    ew: &MetalElementwise,
    reduce: &MetalReduce,
    program: &ReluMaskedFillMaxProgram,
    x: &Tensor<f32>,
    mask: &Tensor<f32>,
    value: f32,
) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
    let x_slice = x.as_slice().ok_or_else(|| {
        BackendError::KernelLaunchFailed("relu_masked_fill_max: x not contiguous".into())
    })?;
    let m_slice = mask.as_slice().ok_or_else(|| {
        BackendError::KernelLaunchFailed("relu_masked_fill_max: mask not contiguous".into())
    })?;
    if x_slice.len() != program.numel || m_slice.len() != program.numel {
        return Err(BackendError::KernelLaunchFailed(
            "relu_masked_fill_max: length mismatch".into(),
        ));
    }
    let max_shape = reduce_out_shape(x.shape(), Some(program.axis_index))
        .map_err(BackendError::ShapeMismatch)?;
    let to_u32 = |v: usize| {
        u32::try_from(v).map_err(|_| {
            BackendError::KernelLaunchFailed("relu_masked_fill_max: u32 overflow".into())
        })
    };
    let (numel_u, lanes_u, axis_len_u, inner_u) = (
        to_u32(program.numel)?,
        to_u32(program.axis.lanes)?,
        to_u32(program.axis.axis_len)?,
        to_u32(program.axis.inner)?,
    );

    let x_buf = MetalBuffer::new_with_data(ctx, x_slice).map_err(launch_err)?;
    let m_buf = MetalBuffer::new_with_data(ctx, m_slice).map_err(launch_err)?;
    let tmp_buf = MetalBuffer::alloc_uninit_pooled(ctx, program.numel).map_err(launch_err)?;
    let y_buf = MetalBuffer::alloc_uninit_pooled(ctx, program.numel).map_err(launch_err)?;
    let max_buf = MetalBuffer::alloc_uninit_pooled(ctx, program.axis.lanes).map_err(launch_err)?;

    ctx.dispatch_sync(|encoder| {
        ew.encode_relu(encoder, &x_buf, &tmp_buf, numel_u);
        ew.encode_masked_fill(encoder, &tmp_buf, &m_buf, &y_buf, value, numel_u);
        reduce.encode_max_axis(encoder, &y_buf, &max_buf, lanes_u, axis_len_u, inner_u);
    })
    .map_err(launch_err)?;

    let y = Tensor::new(y_buf.read_to_vec(), x.shape()).map_err(BackendError::ShapeMismatch)?;
    let m = Tensor::new(max_buf.read_to_vec(), &max_shape).map_err(BackendError::ShapeMismatch)?;
    Ok((y, m))
}
