//! tape の `Op::Conv2d` VJP を、常駐 backward 部品で 1 回の完了待ちにまとめる経路
//! （設計 `docs/metal-conv-backward-tape-resident-design.md` §4 の第 1 段）。
//!
//! 能力ゲート（`BackendOps::conv2d_backward_prefers_resident`）が `true` のバックエンドだけが使う。
//! 積む段（`begin`）と読み戻す段（`finish`）に分け、完了待ちは `finish` の 1 回だけ。
//! db は GPU に積まず、上流勾配からホストの f64 逐次和（`bias_grad_channels_f64`）で作る。
//! encode 前に判る未対応は `Ok(None)`（従来合成へ戻す）。encode 後の失敗は黙ってホストへ落とさずエラーで返す。

use std::cell::Cell;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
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

/// 積む段の結果。dW・dX のカーネルを積み終え、読み戻し（完了待ち）を残した状態。
///
/// - device 側の値だけを持つ。`Tape` は `Send` を保つため、`Tape`・`Gradients` へは持たせない。
/// - 読み戻しの完了まで入力側の device buffer を保持する（寿命を `finish` の終わりに揃える）。
#[doc(hidden)]
pub struct ConvBackwardPending {
    _x_dev: DeviceBuffer<f32>,
    _w_dev: DeviceBuffer<f32>,
    _g_dev: DeviceBuffer<f32>,
    grad: DeviceBuffer<f32>,
    dx: DeviceBuffer<f32>,
    token: DispatchFailureCell,
    w_shape: Vec<usize>,
    g_shape: Vec<usize>,
    w_numel: usize,
    cout: usize,
    /// db 用の上流勾配。bias 無しなら保持しない（`Some` のときだけ db を計算する）。
    bias_upstream: Option<Tensor<f32>>,
}

/// 能力ゲート付きの積む段。`prefers_resident` が `false` なら `Ok(None)`。
pub(crate) fn conv2d_backward_resident_begin(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    upstream: &Tensor<f32>,
    params: &Conv2dParams,
    want_bias: bool,
) -> Result<Option<ConvBackwardPending>, AutodiffError> {
    if !ops.conv2d_backward_prefers_resident() {
        return Ok(None);
    }
    conv2d_backward_resident_begin_unchecked(ops, input, weight, upstream, params, want_bias)
}

/// 能力ゲートを迂回する積む段（CPU で検証するために公開。内部用）。読み戻しはしない。
///
/// - `Ok(None)`: encode 前に判る未対応（`memory_ops` なし・rank・空・shape 不整合・先頭部品の `Unsupported`）。
/// - `Err`: encode 後の失敗。ホストへは落とさない。
#[doc(hidden)]
pub fn conv2d_backward_resident_begin_unchecked(
    ops: &dyn BackendOps,
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    upstream: &Tensor<f32>,
    params: &Conv2dParams,
    want_bias: bool,
) -> Result<Option<ConvBackwardPending>, AutodiffError> {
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

    Ok(Some(ConvBackwardPending {
        _x_dev: x_dev,
        _w_dev: w_dev,
        _g_dev: g_dev,
        grad,
        dx,
        token,
        w_shape: w_shape.to_vec(),
        g_shape: g_shape.to_vec(),
        w_numel,
        cout,
        bias_upstream: want_bias.then(|| upstream.clone()),
    }))
}

/// 読み戻す段。ここで初めて完了を待ち、dX・dW・db を返す。
///
/// 失敗（`token` 含む）はホストへ落とさず `Err`。db は token 確認の後に計算する。
#[doc(hidden)]
pub fn conv2d_backward_resident_finish(
    ops: &dyn BackendOps,
    pending: ConvBackwardPending,
) -> Result<ConvGrads, AutodiffError> {
    let mut out = conv2d_backward_resident_finish_many(ops, vec![pending])?;
    out.pop().ok_or_else(|| {
        AutodiffError::InvalidArgument("conv2d resident: finish_many returned no result".into())
    })
}

/// 複数の積む段の結果を、完了待ち 1 回（`download_many` 1 回）でまとめて読み戻す。
///
/// - 全件の `token` を確認してから、各件の長さ検査・reshape・db を作る（戻りは入力順）。
/// - 失敗はホストへ落とさず `Err`。
#[doc(hidden)]
pub fn conv2d_backward_resident_finish_many(
    ops: &dyn BackendOps,
    pendings: Vec<ConvBackwardPending>,
) -> Result<Vec<ConvGrads>, AutodiffError> {
    if pendings.is_empty() {
        return Ok(Vec::new());
    }
    let be = AutodiffError::Backend;
    let mem = ops.memory_ops().ok_or_else(|| {
        AutodiffError::InvalidArgument("conv2d resident: memory_ops unavailable at finish".into())
    })?;
    let bufs: Vec<&DeviceBuffer<f32>> = pendings.iter().flat_map(|p| [&p.grad, &p.dx]).collect();
    let mut host = mem.download_many(&bufs).map_err(be)?.into_iter();
    for p in &pendings {
        if let Some(e) = p.token.take() {
            return Err(be(e));
        }
    }
    let mut results = Vec::with_capacity(pendings.len());
    for pending in &pendings {
        let (Some(grad_h), Some(dx_h)) = (host.next(), host.next()) else {
            return Err(AutodiffError::InvalidArgument(
                "conv2d resident: download_many returned fewer tensors".into(),
            ));
        };
        if grad_h.numel() != pending.w_numel {
            return Err(AutodiffError::InvalidArgument(
                "conv2d resident: grad readback length mismatch".into(),
            ));
        }
        let dw = grad_h
            .reshape(&pending.w_shape)
            .map_err(AutodiffError::Shape)?;
        // db は (n, p) 昇順の f64 逐次和（token 確認後。GPU 失敗時に無駄な計算をしない）。
        let db = if let Some(upstream) = &pending.bias_upstream {
            let g_shape = &pending.g_shape;
            let p = g_shape[2]
                .checked_mul(g_shape[3])
                .ok_or(AutodiffError::Shape(ShapeError::ElementCountOverflow))?;
            let g = crate::eval::dense_vec_ref(upstream);
            let data = ops
                .bias_grad_channels_f64(&g, g_shape[0], pending.cout, p)
                .map_err(AutodiffError::Backend)?;
            Some(Tensor::new(data, &[pending.cout]).map_err(AutodiffError::Shape)?)
        } else {
            None
        };
        results.push((dx_h, dw, db));
    }
    Ok(results)
}

thread_local! {
    static DEFER_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// [`__conv_backward_defer_scope`] の復帰用ガード（Drop で元の設定へ戻す）。
#[doc(hidden)]
pub struct ConvBackwardDeferGuard {
    prev: Option<bool>,
}

impl Drop for ConvBackwardDeferGuard {
    fn drop(&mut self) {
        let _ = DEFER_OVERRIDE.try_with(|c| c.set(self.prev));
    }
}

/// 現スレッドで逆伝播の読み戻し遅延を強制的に有効／無効にする（検証・診断用。内部用）。
#[doc(hidden)]
pub fn __conv_backward_defer_scope(enabled: bool) -> ConvBackwardDeferGuard {
    ConvBackwardDeferGuard {
        prev: DEFER_OVERRIDE.with(|c| c.replace(Some(enabled))),
    }
}

/// 逆伝播が conv の読み戻しを遅らせてよいか（既定 `true`）。
pub(crate) fn defer_enabled() -> bool {
    DEFER_OVERRIDE
        .try_with(|c| c.get())
        .ok()
        .flatten()
        .unwrap_or(true)
}

/// 演算を待たずに積み、読み戻しを 1 回にまとめてよいか（畳み込み以外の演算も使う）。
///
/// - `conv2d_forward_prefers_resident` を流用する理由: 待たない版を既定で使う装置（Metal）を表す
///   能力が、公開 trait にはこれしか無い。
/// - 前提: 真を返す backend は、積んだ演算の buffer を完了まで保持する。
pub(crate) fn batched_readback_enabled(ops: &dyn BackendOps) -> bool {
    defer_enabled() && ops.conv2d_forward_prefers_resident()
}

/// 能力ゲートを迂回する一括検証入口（`begin_unchecked` → `finish`。内部用）。
///
/// - `Ok(None)`: encode 前に判る未対応。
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
    match conv2d_backward_resident_begin_unchecked(ops, input, weight, upstream, params, want_bias)?
    {
        Some(pending) => conv2d_backward_resident_finish(ops, pending).map(Some),
        None => Ok(None),
    }
}
