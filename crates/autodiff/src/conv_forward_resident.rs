//! tape の `Var::conv2d` 順伝播を、常駐 forward 部品で 1 回の完了待ちにまとめる経路
//! （設計 `docs/metal-conv-backward-tape-resident-design.md` §9）。
//!
//! 能力ゲート（`BackendOps::conv2d_forward_prefers_resident`）が `true` のバックエンドだけが使う。
//! encode 前に判る未対応は `Ok(None)`（従来合成へ戻す）。encode 後の失敗は黙ってホストへ落とさずエラーで返す。

use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, Conv2dParams, DispatchFailureCell, Tensor,
    conv2d_out_shape,
};

use crate::error::AutodiffError;

/// 能力ゲート付きの入口。`prefers_resident` が `false` なら `Ok(None)`。
pub(crate) fn conv2d_forward_resident(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &Conv2dParams,
    out_shape: &[usize],
) -> Result<Option<Tensor<f32>>, AutodiffError> {
    if !ops.conv2d_forward_prefers_resident() {
        return Ok(None);
    }
    conv2d_forward_resident_unchecked(ops, input, weight, bias, params, out_shape)
}

/// 能力ゲートを迂回する検証入口（CPU で本体を検証するために公開。内部用）。
///
/// - `Ok(None)`: encode 前に判る未対応（`memory_ops` なし・rank・空・shape 不整合・先頭部品の `Unsupported`）。
/// - `Err`: encode 後の失敗（`token` 含む）。ホストへは落とさない。
#[doc(hidden)]
pub fn conv2d_forward_resident_unchecked(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    params: &Conv2dParams,
    out_shape: &[usize],
) -> Result<Option<Tensor<f32>>, AutodiffError> {
    let Some(mem) = ops.memory_ops() else {
        return Ok(None);
    };
    let (in_shape, w_shape) = (input.shape(), weight.shape());
    if in_shape.len() != 4 || w_shape.len() != 4 {
        return Ok(None);
    }
    if in_shape.contains(&0) || w_shape.contains(&0) || out_shape.contains(&0) {
        return Ok(None);
    }
    if let Some(b) = bias
        && b.shape() != [w_shape[0]]
    {
        return Ok(None);
    }
    match conv2d_out_shape(in_shape, w_shape, params) {
        Ok(s) if s == out_shape => {}
        _ => return Ok(None),
    }

    let be = AutodiffError::Backend;
    let x_dev = mem.upload(input).map_err(be)?;
    let w_dev = mem.upload(weight).map_err(be)?;
    let b_dev = bias.map(|b| mem.upload(b)).transpose().map_err(be)?;
    let w_view = DeviceBufferView::new(&w_dev, 0, w_shape).map_err(be)?;
    let b_shape = [w_shape[0]];
    let b_view = b_dev
        .as_ref()
        .map(|b| DeviceBufferView::new(b, 0, &b_shape))
        .transpose()
        .map_err(be)?;
    let token = DispatchFailureCell::new();

    // tape の relu は別 Op のため活性化は融合しない。
    let out = match ops.conv2d_forward_device_tracked(
        &x_dev,
        w_view,
        b_view,
        params,
        Activation::None,
        &token,
    ) {
        Ok(o) => o,
        // 何も積まれていない段階の未対応だけ従来合成へ戻す。
        Err(BackendError::Unsupported(_)) => return Ok(None),
        Err(e) => return Err(be(e)),
    };
    let host = mem.download(&out).map_err(be)?;
    if let Some(e) = token.take() {
        return Err(be(e));
    }
    if host.shape() != out_shape {
        return Err(AutodiffError::Backend(BackendError::ShapeMismatch(
            fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                lhs: host.shape().to_vec(),
                rhs: out_shape.to_vec(),
            },
        )));
    }
    Ok(Some(host))
}
