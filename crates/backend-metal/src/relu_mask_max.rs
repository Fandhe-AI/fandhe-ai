//! `relu → マスク（add／masked_fill）→ 最終軸 max` を 1 dispatch で実行する（イシュー #5059）。
//!
//! 3 dispatch 経路（`relu_add_max`・`relu_masked_fill_max`）の置き換え先。カーネルは
//! `ew_relu_mask_max_f32`（`shaders/elementwise.metal`）で、y と max を bit 一致で書く。
//! 形の照合は `crate::relu_mask_max_model`、起動可否は `MetalElementwise::relu_mask_max_available`。

use fandhe_ai_tensor_core::{BackendError, Tensor};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::elementwise::{MetalElementwise, ReluMaskMaxArgs};
use crate::error::MetalError;

fn launch_err(e: MetalError) -> BackendError {
    BackendError::KernelLaunchFailed(e.to_string())
}

/// 融合カーネルへ渡す入力。
pub(crate) struct FusedInput<'a> {
    /// 0 = `mask + relu`・1 = `relu + mask`・2 = `masked_fill`。
    pub mode: u32,
    pub fill_value: f32,
    /// `[lanes, axis_len]` の連続 x。
    pub x: &'a [f32],
    /// 連続 mask（`(lanes / mask_div) * axis_len` 要素）。
    pub mask: &'a [f32],
    pub mask_div: u32,
    pub lanes: usize,
    pub axis_len: usize,
}

/// `(y, max)` を返す。
/// - 前提: `ew.relu_mask_max_available()` が真
/// - エラー: 長さ不整合・u32 超過・確保失敗・起動失敗は `KernelLaunchFailed`
pub(crate) fn run(
    ctx: &MetalContext,
    ew: &MetalElementwise,
    inp: &FusedInput<'_>,
    x_shape: &[usize],
    max_shape: &[usize],
) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
    let bad = |what: &str| BackendError::KernelLaunchFailed(format!("relu_mask_max: {what}"));
    let numel = inp
        .lanes
        .checked_mul(inp.axis_len)
        .ok_or_else(|| bad("numel overflow"))?;
    let div = inp.mask_div as usize;
    if inp.lanes == 0
        || inp.axis_len == 0
        || div == 0
        || !inp.lanes.is_multiple_of(div)
        || inp.x.len() != numel
        || inp.mask.len() != (inp.lanes / div) * inp.axis_len
        || inp.mode > 2
        || !crate::relu_mask_max_model::fused_grid_fits(inp.lanes)
    {
        return Err(bad("length mismatch"));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| bad("u32 overflow"));
    let args = ReluMaskMaxArgs {
        lanes: to_u32(inp.lanes)?,
        axis_len: to_u32(inp.axis_len)?,
        mask_div: inp.mask_div,
        mask_len: to_u32(inp.mask.len())?,
        mode: inp.mode,
        fill_value: inp.fill_value,
    };
    to_u32(numel)?;

    let x_buf = MetalBuffer::new_with_data(ctx, inp.x).map_err(launch_err)?;
    let m_buf = MetalBuffer::new_with_data(ctx, inp.mask).map_err(launch_err)?;
    let y_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel).map_err(launch_err)?;
    let max_buf = MetalBuffer::alloc_uninit_pooled(ctx, inp.lanes).map_err(launch_err)?;

    ctx.dispatch_sync(|encoder| {
        ew.encode_relu_mask_max(encoder, &x_buf, &m_buf, &y_buf, &max_buf, &args);
    })
    .map_err(launch_err)?;

    let y = Tensor::new(y_buf.read_to_vec(), x_shape).map_err(BackendError::ShapeMismatch)?;
    let m = Tensor::new(max_buf.read_to_vec(), max_shape).map_err(BackendError::ShapeMismatch)?;
    Ok((y, m))
}
