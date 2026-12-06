//! tape の `Op::Conv2d` VJP を、常駐 backward 部品で 1 回の完了待ちにまとめる経路
//! （設計 `docs/metal-conv-backward-tape-resident-design.md` §4 の第 1 段）。
//!
//! 能力ゲート（`BackendOps::conv2d_backward_prefers_resident`）が `true` のバックエンドだけが使う。
//! db は GPU に積まず、上流勾配からホストの f64 逐次和（`bias_grad_channels_f64`）で作る。
//! encode 前に判る未対応は `Ok(None)`（従来合成へ戻す）。encode 後の失敗は黙ってホストへ落とさずエラーで返す。

use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::grad_reduce_ref::bias_grad_channels_f64;
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, DispatchFailureCell, ShapeError, Tensor,
    conv2d_out_shape,
};

use crate::error::AutodiffError;

/// dX・dW・db（bias 無しなら `None`）。
pub type ConvGrads = (Tensor<f32>, Tensor<f32>, Option<Tensor<f32>>);

/// encode 前に判る形の前提（rank 4・0 次元なし・上流勾配が出力形と一致）。
fn resident_prechecks(
    in_shape: &[usize],
    w_shape: &[usize],
    g_shape: &[usize],
    params: &Conv2dParams,
) -> bool {
    if in_shape.len() != 4 || w_shape.len() != 4 || g_shape.len() != 4 {
        return false;
    }
    if in_shape.contains(&0) || w_shape.contains(&0) || g_shape.contains(&0) {
        return false;
    }
    matches!(conv2d_out_shape(in_shape, w_shape, params), Ok(s) if s == g_shape)
}

/// 順伝播の時点で、逆伝播が常駐 backward を選ぶ見込みかを返す（`saved_col` を保持するかの判定）。
///
/// - 能力ゲート・`memory_ops`・形の前提は `conv2d_backward_resident_unchecked` と同じ条件。
/// - encode 後にしか判らない未対応は予測できない。その場合は逆伝播が col を再計算する。
pub(crate) fn conv2d_backward_expects_resident(
    ops: &dyn BackendOps,
    in_shape: &[usize],
    w_shape: &[usize],
    params: &Conv2dParams,
) -> bool {
    if !ops.conv2d_backward_prefers_resident() || ops.memory_ops().is_none() {
        return false;
    }
    match conv2d_out_shape(in_shape, w_shape, params) {
        Ok(g) => resident_prechecks(in_shape, w_shape, &g, params),
        Err(_) => false,
    }
}

/// 能力ゲート付きの入口。`prefers_resident` が `false` なら `Ok(None)`。
pub(crate) fn conv2d_backward_resident(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    upstream: &Tensor<f32>,
    params: &Conv2dParams,
    want_bias: bool,
) -> Result<Option<ConvGrads>, AutodiffError> {
    if !ops.conv2d_backward_prefers_resident() {
        return Ok(None);
    }
    conv2d_backward_resident_unchecked(ops, input, weight, upstream, params, want_bias)
}

/// 能力ゲートを迂回する検証入口（CPU で本体を検証するために公開。内部用）。
///
/// - `Ok(None)`: encode 前に判る未対応（`memory_ops` なし・rank・空・shape 不整合・先頭部品の `Unsupported`）。
/// - `Err`: encode 後の失敗（`token` 含む）。ホストへは落とさない。
#[doc(hidden)]
pub fn conv2d_backward_resident_unchecked(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    upstream: &Tensor<f32>,
    params: &Conv2dParams,
    want_bias: bool,
) -> Result<Option<ConvGrads>, AutodiffError> {
    let Some(mem) = ops.memory_ops() else {
        return Ok(None);
    };
    let (in_shape, w_shape, g_shape) = (input.shape(), weight.shape(), upstream.shape());
    if !resident_prechecks(in_shape, w_shape, g_shape, params) {
        return Ok(None);
    }
    let (w_numel, cout) = (weight.numel(), w_shape[0]);

    let be = AutodiffError::Backend;
    // 順伝播は device buffer を持ち越さず（`Tape` は `Send` で保持できない）、host 値の同一性も
    // 保証できないため、3 本とも毎回 upload する（設計記録 §7）。
    let x_dev = mem.upload(input).map_err(be)?;
    let w_dev = mem.upload(weight).map_err(be)?;
    let g_dev = mem.upload(upstream).map_err(be)?;
    let mut grad = mem.alloc_zeroed(&[w_numel]).map_err(be)?;
    let token = DispatchFailureCell::new();

    let x_view = DeviceBufferView::new(&x_dev, 0, in_shape).map_err(be)?;
    let w_view = DeviceBufferView::new(&w_dev, 0, w_shape).map_err(be)?;
    let g_view = DeviceBufferView::new(&g_dev, 0, g_shape).map_err(be)?;

    match ops.conv2d_backward_weight_device_tracked(
        x_view,
        g_view,
        params,
        &mut grad,
        (0, None),
        &token,
    ) {
        Ok(()) => {}
        // 何も積まれていない段階の未対応だけ従来合成へ戻す。
        Err(BackendError::Unsupported(_)) => return Ok(None),
        Err(e) => return Err(be(e)),
    }
    let dx = ops
        .conv2d_backward_input_device_tracked(w_view, g_view, in_shape, params, &token)
        .map_err(be)?;

    let mut host = mem.download_many(&[&grad, &dx]).map_err(be)?.into_iter();
    if let Some(e) = token.take() {
        return Err(be(e));
    }
    let (Some(grad_h), Some(dx_h)) = (host.next(), host.next()) else {
        return Err(AutodiffError::InvalidArgument(
            "conv2d resident: download_many returned fewer tensors".into(),
        ));
    };
    if grad_h.numel() != w_numel {
        return Err(AutodiffError::InvalidArgument(
            "conv2d resident: grad readback length mismatch".into(),
        ));
    }
    let dw = grad_h.reshape(w_shape).map_err(AutodiffError::Shape)?;
    // db は (n, p) 昇順の f64 逐次和（token 確認後。GPU 失敗時に無駄な計算をしない）。
    let db = if want_bias {
        let p = g_shape[2]
            .checked_mul(g_shape[3])
            .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
        let g = crate::eval::dense_vec_ref(upstream);
        let data = bias_grad_channels_f64(&g, g_shape[0], cout, p).map_err(AutodiffError::Shape)?;
        Some(Tensor::new(data, &[cout]).map_err(AutodiffError::Shape)?)
    } else {
        None
    };
    Ok(Some((dx_h, dw, db)))
}
