//! 学習ステップ入口（常駐チェーン）の CPU 部品（イシュー #3253。決定記録
//! `docs/compat-resident-train-step-decision.md` §13・設計 `docs/train-step-resident-parts-design.md`）。
//!
//! # 役割と呼び出し文脈
//! `autodiff::DeviceParamStore::train_step_device_chain` はバックエンド非依存の 1 本のループで、
//! MSE・ReLU マスク・dW（bias 縮約の融合）・d_input の各部品を `BackendOps` 越しに呼ぶ。Metal（#3251）・
//! CUDA（#3252）は専用実装を持ち、CPU は本モジュールの部品を `ops.rs` の `impl BackendOps` から
//! 委譲することで**同じループを再利用する**（チェーンを 2 本にしない。決定記録 §11）。
//!
//! # bit 一致の方針
//! 比較先は同じ CPU のホスト版（Tape 経路）。新しい縮約や stride 読みの核は書かず、ホスト経路と
//! **同じ核を同じ選択入力で呼ぶ**ことで bit 一致を構造的に保つ。FMA 契約・`f64` アキュムレータ契約・
//! tolerance・baseline は変えない。CPU は呼び出し内で完了するため `DispatchFailureCell` は使わず、
//! エラーは同期的に `Err` で返す。
//!
//! # 境界検査（REQ-8・OWASP A03）
//! shape・offset の積と和は `checked_*`、スライス取得は `get(range)` で行い panic させない。
//! 検査はすべて書き込みより前に済ませ、`Err` のとき `out` は一切変わらない。

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{
    Activation, BackendOps, Conv2dParams, DeviceMatrixLayout, MseReduction, Pool2dParams,
    ScatterReduce, ShapeError, Tensor, conv2d_out_shape, im2col_out_shape, pool2d_out_shape,
};

use super::{CpuBackendOps, shared_cpu_memory};
use crate::gemm_blis::{gemm_blis_parallel, gemm_blis_parallel_nt, gemm_blis_parallel_tn};
use crate::memory::CpuBufferHandle;
use crate::mse;

pub(super) fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

pub(super) fn shape_mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

/// MSE の最終スカラー（`Mean` は `sum_sq / numel`、`numel == 0` は 0.0）。ホスト版
/// `CpuBackendOps::mse_loss` と本部品が同じ式を共有する（別式で書くと bit がずれる）。
pub(super) fn mse_reduce_value(
    sum_sq: f32,
    numel: usize,
    reduction: MseReduction,
    ctx: &str,
) -> Result<f32, BackendError> {
    match reduction {
        MseReduction::Mean => Ok(if numel == 0 {
            0.0
        } else {
            sum_sq / numel as f32
        }),
        MseReduction::Sum => Ok(sum_sq),
        _ => Err(BackendError::Unsupported(format!(
            "{ctx}: unsupported MseReduction variant {reduction:?}"
        ))),
    }
}

/// `_into` 版の出力 `out` の事前検査（device → shape → 実体長）。CUDA の `check_into_out` と同型。
pub(super) fn check_cpu_into_out(
    out: &DeviceBuffer<f32>,
    expected_shape: &[usize],
) -> Result<(), BackendError> {
    if out.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if out.shape() != expected_shape {
        return Err(shape_mismatch(out.shape(), expected_shape));
    }
    let handle = out
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    if handle.data().len() != out.numel() {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch {
                expected: out.numel(),
                actual: handle.data().len(),
            },
        ));
    }
    Ok(())
}

/// `out` の先頭 `len` 要素への可変スライス（`check_cpu_into_out` 後に使う）。
pub(super) fn out_slice_mut(
    out: &mut DeviceBuffer<f32>,
    len: usize,
) -> Result<&mut [f32], BackendError> {
    let handle = out
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle
        .data_mut()
        .get_mut(..len)
        .ok_or_else(|| invalid(format!("out slice length {len} exceeds backing buffer")))
}

/// view の範囲をスライスとして取り出す（範囲外は panic ではなく `InvalidArgument`）。
pub(super) fn view_slice<'a>(v: &DeviceBufferView<'a>) -> Result<&'a [f32], BackendError> {
    if v.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let handle = v
        .buffer()
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let end = v
        .offset()
        .checked_add(v.numel())
        .ok_or_else(|| invalid("view offset + numel overflowed usize".into()))?;
    handle
        .data()
        .get(v.offset()..end)
        .ok_or_else(|| invalid(format!("view range [{}, {end}) exceeds buffer", v.offset())))
}

/// ビューのバッファが CPU ハンドルであることだけを検証する（範囲・要素は見ない）。
/// 空形状の早期 return より前に呼び、ハンドル型違いの空ビューを `DeviceMismatch` で拒否する（設計 §3）。
pub(super) fn check_cpu_handle(v: &DeviceBufferView<'_>) -> Result<(), BackendError> {
    v.buffer()
        .downcast_handle::<CpuBufferHandle>()
        .map(|_| ())
        .ok_or(BackendError::DeviceMismatch)
}

pub(super) fn buffer_slice(b: &DeviceBuffer<f32>) -> Result<&[f32], BackendError> {
    if b.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let handle = b
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle
        .data()
        .get(..b.numel())
        .ok_or_else(|| invalid("buffer length is smaller than its numel".into()))
}

/// 先頭 `len` 要素のスライス（`len` は呼び出し側が検査済みの要素数。`numel()` を使わない）。
/// 実体が `len` に満たなければ panic ではなく `InvalidArgument`。
fn cpu_buffer_prefix(b: &DeviceBuffer<f32>, len: usize) -> Result<&[f32], BackendError> {
    if b.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let handle = b
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle
        .data()
        .get(..len)
        .ok_or_else(|| invalid("buffer length is smaller than its element count".into()))
}

pub(super) fn wrap(data: Vec<f32>, shape: Vec<usize>) -> Result<DeviceBuffer<f32>, BackendError> {
    shared_cpu_memory().wrap_vec(data, shape)
}

fn unsupported_empty(name: &str) -> BackendError {
    BackendError::Unsupported(format!(
        "{name}: empty/degenerate shape is left to the allocating path"
    ))
}

/// `mse_loss_device`／`mse_loss_device_into_tracked` の共有本体。出力は shape `[]`。
/// `out` が `Some` で `numel == 0` のときは契約どおり `Unsupported`（確保版へ任せる）。
pub(super) fn mse_loss_device_core(
    pred: &DeviceBuffer<f32>,
    target: &DeviceBuffer<f32>,
    reduction: MseReduction,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    if pred.device() != Device::Cpu || target.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if pred.shape() != target.shape() {
        return Err(shape_mismatch(pred.shape(), target.shape()));
    }
    let numel = pred.numel();
    let ctx = "mse_loss_device";
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty("mse_loss_device_into_tracked"));
    }
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &[])?;
    }
    let sum_sq = mse::mse_sum_sq_f32(buffer_slice(pred)?, buffer_slice(target)?)?;
    let value = mse_reduce_value(sum_sq, numel, reduction, ctx)?;
    match out {
        None => wrap(vec![value], vec![]).map(Some),
        Some(o) => {
            let dst = out_slice_mut(o, 1)?;
            dst[0] = value;
            Ok(None)
        }
    }
}

/// `mse_loss_backward_device`／`..._into_tracked` の共有本体。出力は `pred.shape()`。
pub(super) fn mse_loss_backward_device_core(
    pred: &DeviceBuffer<f32>,
    target: &DeviceBuffer<f32>,
    scale: f32,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    if pred.device() != Device::Cpu || target.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if pred.shape() != target.shape() {
        return Err(shape_mismatch(pred.shape(), target.shape()));
    }
    let numel = pred.numel();
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty("mse_loss_backward_device_into_tracked"));
    }
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, pred.shape())?;
    }
    let (p, t) = (buffer_slice(pred)?, buffer_slice(target)?);
    match out {
        None => {
            let mut dst = fandhe_ai_tensor_core::alloc::take_zeroed_f32(numel);
            mse::mse_loss_backward_f32(p, t, scale, &mut dst)?;
            wrap(dst, pred.shape().to_vec()).map(Some)
        }
        Some(o) => {
            let dst = out_slice_mut(o, numel)?;
            // 全要素を代入する核だが、確保版（`take_zeroed_f32`）と前提をそろえる。
            dst.fill(0.0);
            mse::mse_loss_backward_f32(p, t, scale, dst)?;
            Ok(None)
        }
    }
}

/// ReLU の backward マスク（乗算ではなく選択）の共有本体。`out[i] = mask[i] > 0 ? g[i] : +0.0`。
/// 参照は `autodiff::grad::elementwise_mul_mask(.., |v| v > 0.0)`。
pub(super) fn relu_backward_mask_device_core(
    g: DeviceBufferView<'_>,
    g_layout: DeviceMatrixLayout,
    mask_src: DeviceBufferView<'_>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let g_shape = g.shape();
    if g_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g_shape.len(),
        }));
    }
    let (rows, cols) = match g_layout {
        DeviceMatrixLayout::RowMajor => (g_shape[0], g_shape[1]),
        DeviceMatrixLayout::Transposed => (g_shape[1], g_shape[0]),
        _ => {
            return Err(BackendError::Unsupported(format!(
                "relu_backward_mask_device: unsupported layout {g_layout:?}"
            )));
        }
    };
    let logical = [rows, cols];
    if mask_src.shape() != logical {
        return Err(shape_mismatch(mask_src.shape(), &logical));
    }
    let numel = rows.checked_mul(cols).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty("relu_backward_mask_device_into_tracked"));
    }
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &logical)?;
    }
    let (gs, ms) = (view_slice(&g)?, view_slice(&mask_src)?);
    let fill = |dst: &mut [f32]| match g_layout {
        DeviceMatrixLayout::Transposed => {
            // 格納 [cols, rows] の (j, i) を論理 (i, j) として読む。
            for i in 0..rows {
                for j in 0..cols {
                    let idx = i * cols + j;
                    dst[idx] = if ms[idx] > 0.0 { gs[j * rows + i] } else { 0.0 };
                }
            }
        }
        _ => {
            for ((o, &gv), &mv) in dst.iter_mut().zip(gs.iter()).zip(ms.iter()) {
                *o = if mv > 0.0 { gv } else { 0.0 };
            }
        }
    };
    match out {
        None => {
            let mut dst = vec![0.0f32; numel];
            fill(&mut dst);
            wrap(dst, logical.to_vec()).map(Some)
        }
        Some(o) => {
            fill(out_slice_mut(o, numel)?);
            Ok(None)
        }
    }
}

/// 検査済みの活性化種別（`#[non_exhaustive]` の `Activation` を網羅 match するための内部列挙。
/// 未知の variant は `check_chain_act` が書き込み前に拒否するので、以降は panic 経路なしで分岐できる）。
#[derive(Clone, Copy)]
enum ChainAct {
    Sigmoid,
    Tanh,
    Gelu,
}

/// 活性化部品の種別検査（Sigmoid／Tanh／Gelu のみ。他は書き込み前に `Unsupported`。A08）。
fn check_chain_act(act: Activation, name: &str) -> Result<ChainAct, BackendError> {
    match act {
        Activation::Sigmoid => Ok(ChainAct::Sigmoid),
        Activation::Tanh => Ok(ChainAct::Tanh),
        Activation::Gelu => Ok(ChainAct::Gelu),
        _ => Err(BackendError::Unsupported(format!(
            "{name}: unsupported activation {act:?} (only Sigmoid/Tanh/Gelu)"
        ))),
    }
}

/// 常駐チェーンの活性化 forward の共有本体（イシュー #4371）。`out = act(src)`。
/// 式は Tape 経路（`Var::sigmoid` = `eval::sigmoid` の符号分岐形・`Var::tanh` = `tanh_slice`）を
/// 逐語で写し、同じ CPU 内の bit 一致を構造的に保つ。Gelu（#4372）は `Var::gelu` が通る
/// `ScalarUnaryOp::Gelu.apply`（`backend-cpu::scalar_elementwise::scalar_unary` と同じ核）を使う。
pub(super) fn activation_forward_device_core(
    act: Activation,
    src: DeviceBufferView<'_>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "activation_forward_device_into_tracked"
    } else {
        "activation_forward_device_tracked"
    };
    let kind = check_chain_act(act, name)?;
    let shape = src.shape().to_vec();
    let numel = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    // 入出力のデバイス・形状検証を先に行い、有効な空形状に限って確保版へ切り替える合図の
    // `Unsupported` を返す（ShapeMismatch／DeviceMismatch を `Unsupported` で隠さない。設計 §3）。
    if src.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(&src)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &shape)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    let xs = view_slice(&src)?;
    let fill = |dst: &mut [f32]| match kind {
        ChainAct::Sigmoid => {
            for (o, &x) in dst.iter_mut().zip(xs.iter()) {
                *o = fandhe_ai_tensor_core::scalar_op::sigmoid_scalar(x);
            }
        }
        ChainAct::Tanh => crate::elementwise::tanh_slice(xs, dst),
        ChainAct::Gelu => {
            for (o, &x) in dst.iter_mut().zip(xs.iter()) {
                *o = fandhe_ai_tensor_core::scalar_op::ScalarUnaryOp::Gelu.apply(x);
            }
        }
    };
    match out {
        None => {
            let mut dst = vec![0.0f32; numel];
            fill(&mut dst);
            wrap(dst, shape).map(Some)
        }
        Some(o) => {
            fill(out_slice_mut(o, numel)?);
            Ok(None)
        }
    }
}

/// 常駐チェーンの活性化 backward の共有本体（イシュー #4371）。`out = g * factor(v)`。
/// `src` は Sigmoid・Tanh では forward の出力値 `v`、Gelu（#4372）では前活性値 `x`
/// （`factor = gelu_erf_grad(x)`。Tape の `unary_grad_factors` と同じく f32 確定後に 1 回だけ掛ける）。参照は `autodiff::grad` の `tanh_grad_factor`／`sigmoid_grad_factor`
/// （`factor` を f32 で確定）＋ `eval::mul(upstream, factor)`。`mul_add` は使わない。
pub(super) fn activation_backward_device_core(
    act: Activation,
    g: DeviceBufferView<'_>,
    g_layout: DeviceMatrixLayout,
    src: DeviceBufferView<'_>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "activation_backward_device_into_tracked"
    } else {
        "activation_backward_device_tracked"
    };
    let kind = check_chain_act(act, name)?;
    let g_shape = g.shape();
    if g_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g_shape.len(),
        }));
    }
    let (rows, cols) = match g_layout {
        DeviceMatrixLayout::RowMajor => (g_shape[0], g_shape[1]),
        DeviceMatrixLayout::Transposed => (g_shape[1], g_shape[0]),
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{name}: unsupported layout {g_layout:?}"
            )));
        }
    };
    let logical = [rows, cols];
    if src.shape() != logical {
        return Err(shape_mismatch(src.shape(), &logical));
    }
    let numel = rows.checked_mul(cols).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    // 入出力のデバイス・形状検証を先に行い、有効な空形状に限って確保版へ切り替える合図の
    // `Unsupported` を返す（ShapeMismatch／DeviceMismatch を `Unsupported` で隠さない。設計 §3）。
    if g.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if src.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(&g)?;
    check_cpu_handle(&src)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &logical)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    // 確保版の空形状（`[rows, 0]` の転置入力を含む）は行ループを回さず空バッファを返す。
    if numel == 0 {
        return wrap(Vec::new(), logical.to_vec()).map(Some);
    }
    let (gs, vs) = (view_slice(&g)?, view_slice(&src)?);
    let factor = |v: f32| -> f32 {
        match kind {
            ChainAct::Sigmoid => v * (1.0 - v),
            ChainAct::Tanh => 1.0 - v * v,
            ChainAct::Gelu => fandhe_ai_tensor_core::scalar_op::gelu_erf_grad(v),
        }
    };
    let fill = |dst: &mut [f32]| match g_layout {
        DeviceMatrixLayout::Transposed => {
            for i in 0..rows {
                for j in 0..cols {
                    let idx = i * cols + j;
                    dst[idx] = gs[j * rows + i] * factor(vs[idx]);
                }
            }
        }
        _ => {
            for ((o, &gv), &v) in dst.iter_mut().zip(gs.iter()).zip(vs.iter()) {
                *o = gv * factor(v);
            }
        }
    };
    match out {
        None => {
            let mut dst = vec![0.0f32; numel];
            fill(&mut dst);
            wrap(dst, logical.to_vec()).map(Some)
        }
        Some(o) => {
            fill(out_slice_mut(o, numel)?);
            Ok(None)
        }
    }
}
/// `eval::reduce_bias_grad_rows` と同一アルゴリズムの bias 縮約（`.claude/rules/coding-rust.md` の
/// `f64` アキュムレータ契約）。論理 `b: [k, n]` の行方向和を行昇順に `f64` で逐次加算し、最後に
/// 1 回だけ `f32` へ downcast する。`k == 1` は値をそのまま複製する（`-0.0` を保持する）。
/// 列ごとに独立した累積なので、列ループを外側に置いても加算順序（行昇順）は変わらない。
fn reduce_bias_rows_f64(
    b: &[f32],
    b_layout: DeviceMatrixLayout,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    for (col, d) in dst.iter_mut().enumerate().take(n) {
        let at = |row: usize| match b_layout {
            DeviceMatrixLayout::Transposed => b[col * k + row],
            _ => b[row * n + col],
        };
        *d = if k == 1 {
            at(0)
        } else {
            let mut acc = 0f64;
            for row in 0..k {
                acc += f64::from(at(row));
            }
            acc as f32
        };
    }
}

/// dW の GEMM（`gemm_fp32_strict_into_device`）の本体。`bias` が `Some` なら必ず書いて `Ok(true)`。
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_fp32_strict_into_device_core(
    a: DeviceBufferView<'_>,
    a_layout: DeviceMatrixLayout,
    b: DeviceBufferView<'_>,
    b_layout: DeviceMatrixLayout,
    out: &mut DeviceBuffer<f32>,
    out_offset: usize,
    bias: Option<(usize, usize)>,
) -> Result<bool, BackendError> {
    const NAME: &str = "gemm_fp32_strict_into_device";
    if a.device() != Device::Cpu || b.device() != Device::Cpu || out.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let (a_s, b_s) = (a.shape(), b.shape());
    for s in [a_s, b_s] {
        if s.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: s.len(),
            }));
        }
    }
    let (m, k) = match a_layout {
        DeviceMatrixLayout::RowMajor => (a_s[0], a_s[1]),
        DeviceMatrixLayout::Transposed => (a_s[1], a_s[0]),
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: unsupported a_layout"
            )));
        }
    };
    let (kb, n) = match b_layout {
        DeviceMatrixLayout::RowMajor => (b_s[0], b_s[1]),
        DeviceMatrixLayout::Transposed => (b_s[1], b_s[0]),
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: unsupported b_layout"
            )));
        }
    };
    if k != kb {
        return Err(shape_mismatch(a_s, b_s));
    }
    // ホストは (Transposed, Transposed) を contiguous() 実体化の別経路で解く。1 対 1 の核が無く、
    // 別の核で黙って計算しないため `Unsupported` とする（チェーンは使わない形）。
    if matches!(
        (a_layout, b_layout),
        (
            DeviceMatrixLayout::Transposed,
            DeviceMatrixLayout::Transposed
        )
    ) {
        return Err(BackendError::Unsupported(format!(
            "{NAME}: (Transposed, Transposed) has no one-to-one host kernel"
        )));
    }
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| invalid(format!("{NAME}: m * n overflowed usize")))?;
    let end = out_offset
        .checked_add(mn)
        .ok_or_else(|| invalid(format!("{NAME}: out_offset + m * n overflowed usize")))?;
    if end > out.numel() {
        return Err(invalid(format!(
            "{NAME}: write range [{out_offset}, {end}) exceeds out buffer length {}",
            out.numel()
        )));
    }
    let bias_range = match bias {
        Some((boff, nb)) => {
            if nb != n {
                return Err(invalid(format!("{NAME}: bias width {nb} != n {n}")));
            }
            let bend = boff
                .checked_add(n)
                .ok_or_else(|| invalid(format!("{NAME}: bias_offset + n overflowed usize")))?;
            if bend > out.numel() {
                return Err(invalid(format!(
                    "{NAME}: bias range [{boff}, {bend}) exceeds out buffer length {}",
                    out.numel()
                )));
            }
            // weight 範囲との重なりは禁止（空範囲は重ならない）。
            if n > 0 && mn > 0 && boff < end && out_offset < bend {
                return Err(invalid(format!(
                    "{NAME}: bias range [{boff}, {bend}) overlaps weight range \
                     [{out_offset}, {end})"
                )));
            }
            Some((boff, bend))
        }
        None => None,
    };
    let (a_data, b_data) = (view_slice(&a)?, view_slice(&b)?);
    // 書き込み前に out の実体長を検査する（Err 時は weight も bias も書かない契約）。
    check_out_backing(out)?;
    let all = out_slice_mut(out, out.numel())?;

    let dst = &mut all[out_offset..end];
    // BLIS 核は C を load して書き戻すため、再利用する出力は 0 埋めが必須（ホストと同じ）。
    dst.fill(0.0);
    // 退化形状（m・n・k のいずれかが 0）は全 0 のまま（ホストは別分岐だが結果は全 0 で一致）。
    if m > 0 && n > 0 && k > 0 {
        let r = match (a_layout, b_layout) {
            (DeviceMatrixLayout::Transposed, _) => {
                gemm_blis_parallel_tn(a_data, b_data, dst, m, n, k)
            }
            (_, DeviceMatrixLayout::Transposed) => {
                gemm_blis_parallel_nt(a_data, b_data, dst, m, n, k)
            }
            _ => gemm_blis_parallel(a_data, b_data, dst, m, n, k),
        };
        r.map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
    }
    if let Some((boff, bend)) = bias_range {
        reduce_bias_rows_f64(b_data, b_layout, k, n, &mut all[boff..bend]);
        return Ok(true);
    }
    Ok(false)
}

fn check_out_backing(out: &DeviceBuffer<f32>) -> Result<(), BackendError> {
    check_cpu_into_out(out, out.shape())
}

/// d_input の GEMM（`W @ op(B)`）の共有本体。`W: [p, q]` 行優先、`B` の論理形は `[q, r]`。出力 `[p, r]`。
pub(super) fn gemm_resident_lhs_device_core(
    w: DeviceBufferView<'_>,
    b: DeviceBufferView<'_>,
    b_layout: DeviceMatrixLayout,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let (w_s, b_s) = (w.shape(), b.shape());
    for s in [w_s, b_s] {
        if s.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: s.len(),
            }));
        }
    }
    let (p, q) = (w_s[0], w_s[1]);
    let (qb, r) = match b_layout {
        DeviceMatrixLayout::RowMajor => (b_s[0], b_s[1]),
        DeviceMatrixLayout::Transposed => (b_s[1], b_s[0]),
        _ => {
            return Err(BackendError::Unsupported(
                "gemm_resident_lhs_device: unsupported b_layout".into(),
            ));
        }
    };
    if q != qb {
        return Err(shape_mismatch(w_s, b_s));
    }
    let numel = p.checked_mul(r).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    if out.is_some() && (numel == 0 || q == 0) {
        return Err(unsupported_empty("gemm_resident_lhs_device_into_tracked"));
    }
    let out_shape = [p, r];
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &out_shape)?;
    }
    let (w_data, b_data) = (view_slice(&w)?, view_slice(&b)?);
    let run = |dst: &mut [f32]| -> Result<(), BackendError> {
        dst.fill(0.0);
        if numel == 0 || q == 0 {
            return Ok(());
        }
        let res = match b_layout {
            DeviceMatrixLayout::Transposed => gemm_blis_parallel_nt(w_data, b_data, dst, p, r, q),
            _ => gemm_blis_parallel(w_data, b_data, dst, p, r, q),
        };
        res.map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))
    };
    match out {
        None => {
            let mut dst = fandhe_ai_tensor_core::alloc::take_zeroed_f32(numel);
            run(&mut dst)?;
            wrap(dst, out_shape.to_vec()).map(Some)
        }
        Some(o) => {
            run(out_slice_mut(o, numel)?)?;
            Ok(None)
        }
    }
}
// ---------------------------------------------------------------------------------------------
// CrossEntropy（mean）部品（イシュー #4363。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9）
// ---------------------------------------------------------------------------------------------
//
// 比較先は同じ CPU の Tape 経路（`autodiff::eval::cross_entropy_loss`／`grad::cross_entropy_loss_vjp`
// → `eval::softmax_along`）。backend-cpu は autodiff に依存できないため、**演算順を逐語で写す**
// （行最大値 `nan_propagating_max` の左畳み込み → `exp(x − m)` の f32 逐次和 → `lse = m + ln(sum)` →
// 行ごとの `lse − x[t]` を f32 で行順に加算 → `/ m`）。Tape 参照の CE は f32 蓄積であり（`eval.rs`
// の既存経路不変の注記）、bit 一致を優先して同じ f32 蓄積にする。これは f64 アキュムレータ契約の
// 変更ではない。

/// `NaN` 伝播する 2 項最大値（`autodiff::eval::nan_propagating_max` と同じ定義の写し）。
#[inline]
fn nan_propagating_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// [`ce_inputs`] の戻り値（logits スライス・m・C・検証済みの f32 符号化添字）。
type CeInputs<'a> = (&'a [f32], usize, usize, &'a [f32]);

/// CE 部品の入力検査。logits `[m, C]`・targets `[m]`（f32 符号化のクラス添字）を検証し、
/// `(logits の行優先スライス, m, C, 検証済みの添字スライス)` を返す。
/// 添字は確保せず全件を先に検証し、呼び出し側が検証済みの値を `t as usize` で復号する。
/// 添字は**復号前に**有限・整数・`0 <= t < C` を確かめる（REQ-8・A03）。書き込みより前に呼ぶ。
/// 空形状（`m == 0` または `C == 0`）は確保版・`_into` 版の**どちらの入口でも**対象外で、
/// `Unsupported` を返す（MSE 部品は確保版が空形状を扱えるため `_into` 版だけが確保版へ委ねるが、
/// CE 部品は確保版も本関数を通るので委ねる先がない。Tape 参照が空バッチに返す平均 loss `0.0` の
/// 再現はスコープ外。チェーン入口 `train_step_device_chain*` も `m == 0` を `Unsupported` で拒否する）。
fn ce_inputs<'a>(
    logits: &'a DeviceBuffer<f32>,
    targets: &'a DeviceBuffer<f32>,
    ctx: &str,
) -> Result<CeInputs<'a>, BackendError> {
    if logits.device() != Device::Cpu || targets.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if logits.shape().len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: logits.shape().len(),
        }));
    }
    let (m, c) = (logits.shape()[0], logits.shape()[1]);
    if targets.shape() != [m] {
        return Err(shape_mismatch(targets.shape(), &[m]));
    }
    if m == 0 || c == 0 {
        return Err(BackendError::Unsupported(format!(
            "{ctx}: empty shape (m == 0 or C == 0) is out of scope for both the allocating and \
             the _into entry points of CrossEntropy"
        )));
    }
    // `DeviceBuffer::numel()` は検査なしの積（`DeviceBuffer::new` も shape の積を検証しない）ため、
    // バッファを参照する前に `[m, C]` の積を `checked_mul` で確かめ、その要素数で実体長を確認する
    // （積が `usize` を超える shape のバッファでも panic せず型付きエラーにする。forward・backward・
    // `_into` で共通）。targets は shape が `[m]` と確認済みで、積は `m` そのもの（溢れない）。
    let numel = m.checked_mul(c).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let x = cpu_buffer_prefix(logits, numel)?;
    let t_raw = cpu_buffer_prefix(targets, m)?;
    for &t in t_raw {
        // `c as f32` は C > 2^24 で丸められるため、範囲判定は丸めを伴わない整数比較で行う
        // （決定記録 §4 E5 の符号化範囲。f32 は 2^24 超でも整数値を表せるが C 側が丸まる）。
        if !t.is_finite() || t.fract() != 0.0 || t < 0.0 {
            return Err(invalid(format!(
                "{ctx}: target {t} is not an integer class index in [0, {c})"
            )));
        }
        // t は有限・非負・整数なので u64 への変換は飽和せず厳密（f32 最大値 < 2^128 だが
        // `as u64` は飽和し c(usize) 以上となって下の比較で拒否される）。
        let ti = t as u64;
        if ti >= c as u64 {
            return Err(invalid(format!("{ctx}: target {ti} out of range [0, {c})")));
        }
    }
    Ok((x, m, c, t_raw))
}

/// `cross_entropy_loss_device_tracked`／`..._into_tracked` の共有本体。出力は shape `[]`。
pub(super) fn cross_entropy_loss_device_core(
    logits: &DeviceBuffer<f32>,
    targets: &DeviceBuffer<f32>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let ctx = if out.is_some() {
        "cross_entropy_loss_device_into_tracked"
    } else {
        "cross_entropy_loss_device_tracked"
    };
    let (x, m, c, t_raw) = ce_inputs(logits, targets, ctx)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &[])?;
    }
    let mut total = 0f32;
    for (s, &t) in t_raw.iter().enumerate() {
        let t = t as usize;
        let row = x
            .get(s * c..(s + 1) * c)
            .ok_or_else(|| invalid(format!("{ctx}: logits row {s} out of range")))?;
        let mut mx = f32::NEG_INFINITY;
        for &v in row {
            mx = nan_propagating_max(mx, v);
        }
        let mut sum_exp = 0f32;
        for &v in row {
            sum_exp += (v - mx).exp();
        }
        let lse = mx + sum_exp.ln();
        total += lse - row[t];
    }
    let value = total / m as f32;
    match out {
        None => wrap(vec![value], vec![]).map(Some),
        Some(o) => {
            out_slice_mut(o, 1)?[0] = value;
            Ok(None)
        }
    }
}

/// `argmax_rows_device_tracked` の本体（イシュー #4376。`BackendOps::argmax_rows_device_tracked` の契約）。
/// 出力は shape `[m]` で、各要素はクラス添字を `f32` で表した値。走査は `reduction::argmax`
/// （`dim = Some(1)`）と同じ: 昇順・`v > best` の厳密比較のみ更新（タイは最初の添字）・NaN は無視
/// （全要素 NaN の行は 0）。形状検査は全バックエンド共通の `argmax_rows_plan`。
pub(super) fn argmax_rows_device_core(
    logits: &DeviceBuffer<f32>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    if logits.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let (m, c) = fandhe_ai_tensor_core::argmax_rows_plan(logits.shape())?;
    // `argmax_rows_plan` は rank 2 の `[m, C]` を確認済みだが、積が `usize` を超える形状でも panic せず
    // 型付きエラーにするため、バッファ参照の前に `checked_mul` で確かめる（`ce_inputs` と同じ）。
    let numel = m.checked_mul(c).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let x = cpu_buffer_prefix(logits, numel)?;
    let mut out = Vec::with_capacity(m);
    for row in x.chunks_exact(c) {
        let mut best: Option<f32> = None;
        let mut best_idx = 0usize;
        for (j, &v) in row.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if best.is_none_or(|b| v > b) {
                best = Some(v);
                best_idx = j;
            }
        }
        out.push(best_idx as f32);
    }
    wrap(out, vec![m])
}

/// `cross_entropy_loss_backward_device_tracked`／`..._into_tracked` の共有本体。出力は `logits.shape()`。
/// `d = (softmax(logits) − onehot(t)) · scale`（`softmax_along`・`cross_entropy_loss_vjp` と同順）。
pub(super) fn cross_entropy_loss_backward_device_core(
    logits: &DeviceBuffer<f32>,
    targets: &DeviceBuffer<f32>,
    scale: f32,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let ctx = if out.is_some() {
        "cross_entropy_loss_backward_device_into_tracked"
    } else {
        "cross_entropy_loss_backward_device_tracked"
    };
    let (x, _, c, t_raw) = ce_inputs(logits, targets, ctx)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, logits.shape())?;
    }
    // 非有限（NaN・±inf）の `scale` は書き込みの前に拒否する（チェーンが渡す `1/m`（m >= 1）は
    // 常に有限で通常経路は不変）。検証順序はデバイス〜出力形状の検査の最後に置き、
    // 既存の `Err` の優先順位を変えない。出力へは 1 要素も書かない（`run` より前）。
    if !scale.is_finite() {
        return Err(invalid(format!(
            "{ctx}: scale must be finite (got {scale})"
        )));
    }
    let numel = x.len(); // `ce_inputs` が `[m, C]` の積で切り出した長さ（検査済み）
    let run = |dst: &mut [f32]| -> Result<(), BackendError> {
        for (s, &t) in t_raw.iter().enumerate() {
            let t = t as usize;
            let (lo, hi) = (s * c, (s + 1) * c);
            let row = x
                .get(lo..hi)
                .ok_or_else(|| invalid(format!("{ctx}: logits row {s} out of range")))?;
            let drow = dst
                .get_mut(lo..hi)
                .ok_or_else(|| invalid(format!("{ctx}: out row {s} out of range")))?;
            let mut mx = f32::NEG_INFINITY;
            for &v in row {
                mx = nan_propagating_max(mx, v);
            }
            let mut sum_exp = 0f32;
            for (d, &v) in drow.iter_mut().zip(row) {
                let e = (v - mx).exp();
                *d = e;
                sum_exp += e;
            }
            for d in drow.iter_mut() {
                *d /= sum_exp;
            }
            drow[t] -= 1.0;
            for d in drow.iter_mut() {
                *d *= scale;
            }
        }
        Ok(())
    };
    match out {
        None => {
            let mut dst = fandhe_ai_tensor_core::alloc::take_zeroed_f32(numel);
            run(&mut dst)?;
            wrap(dst, logits.shape().to_vec()).map(Some)
        }
        Some(o) => {
            run(out_slice_mut(o, numel)?)?;
            Ok(None)
        }
    }
}

/// LayerNorm の `eps` 検査（有限かつ 0 以上。`run_layer_norm_f32` と同じ条件を書き込み前に型付きで拒否する）。
fn check_ln_eps(eps: f32, name: &str) -> Result<(), BackendError> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name}: eps must be finite and non-negative, got {eps}"
        )))
    }
}

/// LayerNorm 部品が受ける rank 2 入力 `[rows, hidden]` の形状取り出し（rank 違いは `ShapeMismatch`）。
fn ln_rows_hidden(shape: &[usize]) -> Result<(usize, usize), BackendError> {
    match shape {
        [rows, hidden] => Ok((*rows, *hidden)),
        other => Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: other.len(),
        })),
    }
}

/// 常駐チェーンの LayerNorm forward の共有本体（イシュー #4387）。ホスト経路 `CpuBackendOps::layer_norm`
/// と**同じ核 `layer_norm::run_layer_norm_f32`** を呼ぶので、Tape の forward と bit 一致する（新しい縮約を
/// 書かない。モジュール doc「bit 一致の方針」）。`out` が `Some` で `numel == 0` のときは契約どおり
/// `Unsupported`（確保版へ任せる）。検査はすべて書き込み前。
pub(super) fn layer_norm_forward_device_core(
    src: DeviceBufferView<'_>,
    weight: Option<DeviceBufferView<'_>>,
    bias: Option<DeviceBufferView<'_>>,
    eps: f32,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "layer_norm_forward_device_into_tracked"
    } else {
        "layer_norm_forward_device_tracked"
    };
    let (rows, hidden) = ln_rows_hidden(src.shape())?;
    check_ln_eps(eps, name)?;
    let logical = [rows, hidden];
    for p in [weight.as_ref(), bias.as_ref()].into_iter().flatten() {
        if p.shape() != [hidden] {
            return Err(shape_mismatch(p.shape(), &[hidden]));
        }
    }
    let numel = rows.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    if src.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(&src)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &logical)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    let xs = view_slice(&src)?;
    let ws = weight.as_ref().map(view_slice).transpose()?;
    let bs = bias.as_ref().map(view_slice).transpose()?;
    let data = crate::layer_norm::run_layer_norm_f32(xs, ws, bs, eps, rows, hidden)
        .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
    match out {
        None => wrap(data, logical.to_vec()).map(Some),
        Some(o) => {
            let dst = out_slice_mut(o, numel)?;
            if data.len() != dst.len() {
                return Err(invalid(format!(
                    "{name}: kernel produced {} elements, expected {}",
                    data.len(),
                    dst.len()
                )));
            }
            dst.copy_from_slice(&data);
            Ok(None)
        }
    }
}

/// 系列平均の部品が受ける rank 3 入力 `[B, L, D]` の形状取り出しと検査（rank 違いは `ShapeMismatch`、
/// 0 長は `InvalidArgument`、要素数のオーバーフローは `ElementCountOverflow`。書き込み前に呼ぶ）。
fn mean_seq_dims(
    shape: &[usize],
    name: &str,
) -> Result<(usize, usize, usize, usize), BackendError> {
    let &[b, l, d] = shape else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 3,
            actual: shape.len(),
        }));
    };
    if b == 0 || l == 0 || d == 0 {
        return Err(invalid(format!(
            "{name}: B, L and D must be non-zero, got [{b}, {l}, {d}]"
        )));
    }
    let numel =
        b.checked_mul(l)
            .and_then(|v| v.checked_mul(d))
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
    Ok((b, l, d, numel))
}

/// 常駐チェーンの系列平均 forward の共有本体（イシュー #4499。`CpuBackendOps::mean_seq_forward_device_tracked`
/// から呼ぶ）。Tape の `Var::mean_dims(&[1], false)` と同じ核を同じ順で呼ぶ（新しい縮約を書かない）:
/// ホストの `sum(x, Some(1))`（`reduction::sum`。`f64` アキュムレータ）の `f32` 結果を `/ L as f32` で
/// 1 回だけ割る（`crate::reduce_dims::mean_value` 相当。逆数の乗算にしない）ので bit 一致する。
pub(super) fn mean_seq_forward_device_core(
    x: DeviceBufferView<'_>,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let name = "mean_seq_forward_device_tracked";
    let (b, l, d, _numel) = mean_seq_dims(x.shape(), name)?;
    if x.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(&x)?;
    let xs = view_slice(&x)?;
    let t = Tensor::new(xs.to_vec(), &[b, l, d]).map_err(BackendError::ShapeMismatch)?;
    let summed = crate::reduction::sum(&t, Some(1))
        .map_err(|e| BackendError::KernelLaunchFailed(format!("{name}: {e}")))?;
    let sums = summed
        .contiguous()
        .as_slice()
        .map(<[f32]>::to_vec)
        .ok_or_else(|| {
            invalid(format!(
                "{name}: reduction produced a non-contiguous tensor"
            ))
        })?;
    if sums.len() != b * d {
        return Err(invalid(format!(
            "{name}: reduction produced {} elements, expected {}",
            sums.len(),
            b * d
        )));
    }
    let n = l as f32;
    let data: Vec<f32> = sums.into_iter().map(|v| v / n).collect();
    wrap(data, vec![b, d])
}

/// 常駐チェーンの系列平均 backward の共有本体（イシュー #4499）。Tape の `mean_vjp` と同じく
/// `g / L as f32` を `f32` で 1 回だけ計算し、L 方向へそのまま複製する（bit 一致）。
pub(super) fn mean_seq_backward_device_core(
    g: DeviceBufferView<'_>,
    seq_len: usize,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let name = "mean_seq_backward_device_tracked";
    let &[b, d] = g.shape() else {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g.shape().len(),
        }));
    };
    let (_, l, _, numel) = mean_seq_dims(&[b, seq_len, d], name)?;
    if g.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    check_cpu_handle(&g)?;
    let gs = view_slice(&g)?;
    let n = l as f32;
    let mut data = fandhe_ai_tensor_core::alloc::take_zeroed_f32(numel);
    for bi in 0..b {
        let src = &gs[bi * d..(bi + 1) * d];
        for li in 0..l {
            let at = (bi * l + li) * d;
            for (o, &v) in data[at..at + d].iter_mut().zip(src) {
                *o = v / n;
            }
        }
    }
    wrap(data, vec![b, l, d])
}

/// `grad` の `[offset, offset + len)` への可変スライス（範囲は `checked_add` と `get_mut` で検査し panic させない）。
fn grad_range_mut(
    grad: &mut DeviceBuffer<f32>,
    offset: usize,
    len: usize,
) -> Result<&mut [f32], BackendError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| invalid("grad offset + hidden overflowed usize".into()))?;
    let numel = grad.numel();
    let handle = grad
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle
        .data_mut()
        .get_mut(..numel)
        .and_then(|s| s.get_mut(offset..end))
        .ok_or_else(|| {
            invalid(format!(
                "grad range [{offset}, {end}) exceeds the gradient buffer"
            ))
        })
}

/// 常駐チェーンの LayerNorm backward の共有本体（イシュー #4387）。ホスト経路（`CpuBackendOps` が
/// `layer_norm_backward` を上書きしないため Tape が使う）と**同じ核 `row_norm_ref::layer_norm_vjp_rows`** を
/// 呼ぶので、dx・dγ・dβ とも Tape の LayerNorm 逆伝播と bit 一致する（f64 縮約契約もその核が満たす）。
/// `g` が `Transposed` のときは行優先へ純粋に転置コピー（演算なし）してから核を呼ぶ。dγ・dβ は
/// `grad` の指定範囲へ**上書き**する。検査（形・device・offset の範囲と重なり・`out`）はすべて書き込み前。
#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm_backward_device_core(
    x: DeviceBufferView<'_>,
    weight: Option<DeviceBufferView<'_>>,
    g: DeviceBufferView<'_>,
    g_layout: DeviceMatrixLayout,
    eps: f32,
    grad: &mut DeviceBuffer<f32>,
    dw_offset: Option<usize>,
    db_offset: Option<usize>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "layer_norm_backward_device_into_tracked"
    } else {
        "layer_norm_backward_device_tracked"
    };
    let (rows, hidden) = ln_rows_hidden(x.shape())?;
    check_ln_eps(eps, name)?;
    let g_shape = g.shape();
    if g_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g_shape.len(),
        }));
    }
    let g_logical = match g_layout {
        DeviceMatrixLayout::RowMajor => [g_shape[0], g_shape[1]],
        DeviceMatrixLayout::Transposed => [g_shape[1], g_shape[0]],
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{name}: unsupported layout {g_layout:?}"
            )));
        }
    };
    let logical = [rows, hidden];
    if g_logical != logical {
        return Err(shape_mismatch(&g_logical, &logical));
    }
    if let Some(w) = weight.as_ref()
        && w.shape() != [hidden]
    {
        return Err(shape_mismatch(w.shape(), &[hidden]));
    }
    // dγ は weight があるときだけ、dβ は bias があるときだけ要る（呼び出し側が offset の有無で伝える）。
    if weight.is_some() != dw_offset.is_some() {
        return Err(invalid(format!(
            "{name}: dw_offset must be Some exactly when weight is Some"
        )));
    }
    let numel = rows.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    for dev in [x.device(), g.device(), grad.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&x)?;
    check_cpu_handle(&g)?;
    // grad の範囲（overflow・範囲外・dγ と dβ の重なり）を書き込み前に確かめる。
    let grad_numel = grad.numel();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
    for off in [dw_offset, db_offset].into_iter().flatten() {
        let end = off
            .checked_add(hidden)
            .ok_or_else(|| invalid(format!("{name}: grad offset + hidden overflowed usize")))?;
        if end > grad_numel {
            return Err(invalid(format!(
                "{name}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_numel})"
            )));
        }
        ranges.push((off, end));
    }
    if let [(a0, a1), (b0, b1)] = ranges[..]
        && hidden > 0
        && a0 < b1
        && b0 < a1
    {
        return Err(invalid(format!(
            "{name}: dw and db ranges overlap in the gradient buffer"
        )));
    }
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &logical)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    let xs = view_slice(&x)?;
    let gs = view_slice(&g)?;
    let ws = weight.as_ref().map(view_slice).transpose()?;
    // 核は行優先の dy を受ける。Transposed は純粋な転置コピー（格納 [hidden, rows] の (j, i) が論理 (i, j)）。
    let g_rm: std::borrow::Cow<'_, [f32]> = match g_layout {
        DeviceMatrixLayout::Transposed => {
            let mut v = vec![0.0f32; numel];
            for i in 0..rows {
                for j in 0..hidden {
                    v[i * hidden + j] = gs[j * rows + i];
                }
            }
            std::borrow::Cow::Owned(v)
        }
        _ => std::borrow::Cow::Borrowed(gs),
    };
    let (dx, dw, db) = fandhe_ai_tensor_core::row_norm_ref::layer_norm_vjp_rows(
        xs,
        ws,
        db_offset.is_some(),
        eps,
        rows,
        hidden,
        &g_rm,
    )
    .map_err(BackendError::ShapeMismatch)?;
    // ここから書き込み（以降の失敗は内部矛盾のみ）。
    if let (Some(off), Some(dw)) = (dw_offset, dw) {
        grad_range_mut(grad, off, hidden)?.copy_from_slice(&dw);
    }
    if let (Some(off), Some(db)) = (db_offset, db) {
        grad_range_mut(grad, off, hidden)?.copy_from_slice(&db);
    }
    match out {
        None => wrap(dx, logical.to_vec()).map(Some),
        Some(o) => {
            out_slice_mut(o, numel)?.copy_from_slice(&dx);
            Ok(None)
        }
    }
}

/// Embedding の ids（f32 に符号化した行番号。`upload_embedding_ids` が検証済みだが、部品側でも信用せず
/// 再検査する。REQ-8・A03）を行番号へ戻す。各要素が有限・整数・`0 <= id < num_embeddings` でなければ
/// `InvalidArgument`。呼び出し側は書き込み前にこれを済ませる（`out`・`grad` を変えずに拒否するため）。
fn decode_embedding_ids(
    ids: &[f32],
    num_embeddings: usize,
    name: &str,
) -> Result<Vec<usize>, BackendError> {
    let mut out = Vec::with_capacity(ids.len());
    for &v in ids {
        if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || (v as f64) >= num_embeddings as f64 {
            return Err(invalid(format!(
                "{name}: id {v} is not an integer in [0, {num_embeddings})"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

/// 常駐チェーンの Embedding forward の共有本体（イシュー #4388）。`Var::embedding` は ids を `[m, D]` へ
/// 展開して gather するが、gather は値を行単位でコピーするだけ（演算なし）なので、行コピーで bit 一致する
/// （NaN・符号付きゼロ・inf もそのまま）。検査（形・device・ids の値）はすべて書き込み前。`out` が `Some` で
/// `numel == 0` のときは契約どおり `Unsupported`（確保版へ任せる）。
pub(super) fn embedding_forward_device_core(
    ids: DeviceBufferView<'_>,
    weight: DeviceBufferView<'_>,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "embedding_forward_device_into_tracked"
    } else {
        "embedding_forward_device_tracked"
    };
    let (vocab, dim) = ln_rows_hidden(weight.shape())?;
    let m = match ids.shape() {
        [m] => *m,
        other => {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 1,
                actual: other.len(),
            }));
        }
    };
    let logical = [m, dim];
    let numel = m.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    for dev in [ids.device(), weight.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&ids)?;
    check_cpu_handle(&weight)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &logical)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    let rows = decode_embedding_ids(view_slice(&ids)?, vocab, name)?;
    let ws = view_slice(&weight)?;
    let mut data = Vec::with_capacity(numel);
    for &r in &rows {
        // `r < vocab` は検査済み。`ws` は `vocab * dim` 要素なので範囲内（`get` で panic も避ける）。
        let row = ws
            .get(r * dim..(r + 1) * dim)
            .ok_or_else(|| invalid(format!("{name}: weight row {r} exceeds the weight buffer")))?;
        data.extend_from_slice(row);
    }
    match out {
        None => wrap(data, logical.to_vec()).map(Some),
        Some(o) => {
            out_slice_mut(o, numel)?.copy_from_slice(&data);
            Ok(None)
        }
    }
}

/// 常駐チェーンの残差加算 `out = a + b` の共有本体（イシュー #4496）。
///
/// # 役割と呼び出し文脈
/// `autodiff` の学習チェーン（`train_chain.rs` の `ResidentChainNode::Residual`）が、forward の
/// `skip + block` と、skip 元での勾配の合流（`g_R + g_prev`）の 2 か所で `BackendOps` 越しに呼ぶ。
/// Tape 経路は `Var::add`（CPU は `CpuBackendOps::add`）と `accumulate`（`vjp_elementwise_add` →
/// `eval::add`）で同じ加算を行うので、式を写し直さず **`CpuBackendOps::add` をそのまま呼び**、
/// 要素ごとに 1 回の IEEE 加算で bit 一致を構造的に保つ（FMA 縮約なし。NaN はクラス一致。REQ-2）。
/// `Transposed` の operand は演算なしの純粋な転置コピーで行優先へ揃えてから加算する
/// （LayerNorm backward と同じ方式。格納 `[n, m]` の `(j, i)` が論理 `(i, j)`）。
///
/// # 境界検査（REQ-8・OWASP A03）
/// rank・論理形の一致・device・ハンドル型・`out` の shape は、すべて書き込み前に検査する。
/// `out` が `Some` で要素数 0 のときは契約どおり `Unsupported`（確保版へ任せる）。
pub(super) fn residual_add_device_core(
    a: DeviceBufferView<'_>,
    a_layout: DeviceMatrixLayout,
    b: DeviceBufferView<'_>,
    b_layout: DeviceMatrixLayout,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    let name = if out.is_some() {
        "residual_add_device_into_tracked"
    } else {
        "residual_add_device_tracked"
    };
    let logical_of = |v: &DeviceBufferView<'_>, layout: DeviceMatrixLayout| {
        let s = v.shape();
        if s.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: s.len(),
            }));
        }
        match layout {
            DeviceMatrixLayout::RowMajor => Ok([s[0], s[1]]),
            DeviceMatrixLayout::Transposed => Ok([s[1], s[0]]),
            _ => Err(BackendError::Unsupported(format!(
                "{name}: unsupported layout {layout:?}"
            ))),
        }
    };
    let a_logical = logical_of(&a, a_layout)?;
    let b_logical = logical_of(&b, b_layout)?;
    if a_logical != b_logical {
        return Err(shape_mismatch(&a_logical, &b_logical));
    }
    let [m, n] = a_logical;
    let numel = m.checked_mul(n).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    for dev in [a.device(), b.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&a)?;
    check_cpu_handle(&b)?;
    if let Some(o) = out.as_deref() {
        check_cpu_into_out(o, &a_logical)?;
    }
    if out.is_some() && numel == 0 {
        return Err(unsupported_empty(name));
    }
    // 行優先の `Tensor` へ揃える（Transposed は純粋な転置コピー）。
    let to_row_major = |v: &DeviceBufferView<'_>, layout: DeviceMatrixLayout| {
        let src = view_slice(v)?;
        let short = || invalid(format!("{name}: view is smaller than its logical shape"));
        let data: Vec<f32> = match layout {
            DeviceMatrixLayout::Transposed => {
                let mut d = vec![0.0f32; numel];
                for i in 0..m {
                    for j in 0..n {
                        d[i * n + j] = src.get(j * m + i).copied().ok_or_else(short)?;
                    }
                }
                d
            }
            _ => src.get(..numel).ok_or_else(short)?.to_vec(),
        };
        Tensor::new(data, &a_logical).map_err(BackendError::ShapeMismatch)
    };
    let ta = to_row_major(&a, a_layout)?;
    let tb = to_row_major(&b, b_layout)?;
    let sum = CpuBackendOps.add(&ta, &tb)?.contiguous();
    let data = sum
        .as_slice()
        .ok_or_else(|| invalid(format!("{name}: result is not contiguous")))?;
    match out {
        None => wrap(data.to_vec(), a_logical.to_vec()).map(Some),
        Some(o) => {
            out_slice_mut(o, numel)?.copy_from_slice(data);
            Ok(None)
        }
    }
}

/// Embedding 重み勾配の行蓄積核（常駐チェーンと host の `embedding_backward` が共有）。
/// `dst`（長さ `V*D`）へ、`rows` の昇順に `acc[r*D+d] += g[i,d]` を `f64`（初期値 +0.0）で加え、
/// `padding_idx` 行を 0 にして最後に 1 回 `f32` へ丸めて書く。`scatter(Add)` ＋行の 0 上書きと
/// 加算順・精度が同一で bit 一致する。`g` は `[m, D]`、`transposed` なら `[D, m]` 格納。
/// 呼び出し元が `rows[i] < V`・`padding_idx < V`・`dst.len() == V*D`・`g.len() == m*D` を検査済みの契約。
pub(super) fn accumulate_embedding_grad_rows(
    rows: &[usize],
    g: &[f32],
    transposed: bool,
    dim: usize,
    padding_idx: Option<usize>,
    dst: &mut [f32],
) {
    let m = rows.len();
    let mut acc = vec![0.0f64; dst.len()];
    for (i, &r) in rows.iter().enumerate() {
        let a = &mut acc[r * dim..(r + 1) * dim];
        if transposed {
            for (d, x) in a.iter_mut().enumerate() {
                *x += f64::from(g[d * m + i]);
            }
        } else {
            for (x, &v) in a.iter_mut().zip(&g[i * dim..(i + 1) * dim]) {
                *x += f64::from(v);
            }
        }
    }
    if let Some(p) = padding_idx {
        acc[p * dim..(p + 1) * dim].fill(0.0);
    }
    for (o, v) in dst.iter_mut().zip(&acc) {
        *o = *v as f32;
    }
}

/// `embedding_forward` の本体（#4897）。1 次元 `ids` で `weight` の行を `[N, D]` へコピーする。
/// 検査（rank・overflow・id の範囲）はすべて出力の確保・書き込みより前に行い、id は 1 回ずつ検査する。
pub(super) fn embedding_forward_host(
    weight: &Tensor<f32>,
    ids: &Tensor<i32>,
) -> Result<Tensor<f32>, BackendError> {
    let wshape = weight.shape();
    if wshape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: wshape.len(),
        }));
    }
    if ids.shape().len() != 1 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 1,
            actual: ids.shape().len(),
        }));
    }
    let (vocab, dim) = (wshape[0], wshape[1]);
    let n = ids.shape()[0];
    let overflow = || BackendError::ShapeMismatch(ShapeError::ElementCountOverflow);
    let numel = n.checked_mul(dim).ok_or_else(overflow)?;
    let bytes_ok = numel
        .checked_mul(std::mem::size_of::<f32>())
        .is_some_and(|b| b <= isize::MAX as usize);
    if !bytes_ok {
        return Err(overflow());
    }
    let ws = weight.host_slice();
    let is = ids.host_slice();
    // 範囲検査を先に済ませ、確保後は書き込みだけにする（dim == 0 でも検査する）。
    let out_of_range = |id: i32| {
        BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
            dim: 0,
            index: i64::from(id),
            dim_size: vocab,
        })
    };
    if let Some(&bad) = is.iter().find(|&&id| id < 0 || (id as usize) >= vocab) {
        return Err(out_of_range(bad));
    }
    let mut out = Vec::with_capacity(numel);
    for &id in is.iter() {
        let r = id as usize;
        let row = ws
            .get(r * dim..(r + 1) * dim)
            .ok_or_else(|| out_of_range(id))?;
        out.extend_from_slice(row);
    }
    Tensor::new(out, &[n, dim]).map_err(BackendError::ShapeMismatch)
}

/// tape の Embedding VJP 用 host 版（[`BackendOps::embedding_backward`] の CPU 本体。#4837）。
/// `index`（展開済み `[N, D]`）の各行が一様（D 個とも同じ id）のときだけ行蓄積核で計算し、
/// 一様でなければ `Unsupported`（呼び出し側が汎用 scatter 経路へ落とす）。検査はすべて書き込み前。
pub(super) fn embedding_backward_host(
    index: &Tensor<i32>,
    upstream: &Tensor<f32>,
    vocab: usize,
    padding_idx: Option<usize>,
) -> Result<Tensor<f32>, BackendError> {
    let shape = index.shape();
    if shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        }));
    }
    if upstream.shape() != shape {
        return Err(shape_mismatch(upstream.shape(), shape));
    }
    let (n, dim) = (shape[0], shape[1]);
    if let Some(p) = padding_idx
        && p >= vocab
    {
        return Err(invalid(format!(
            "embedding_backward: padding_idx {p} is outside [0, {vocab})"
        )));
    }
    let total = vocab.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    // f32 出力と f64 蓄積の双方が isize::MAX バイト以下であること（超過は確保 panic になる）。
    let bytes_ok = total
        .checked_mul(std::mem::size_of::<f64>())
        .is_some_and(|b| b <= isize::MAX as usize);
    if !bytes_ok {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ));
    }
    let idx = index.host_slice();
    // dim == 0 では n が任意に大きくなりうるため、行バッファは dim > 0 のときだけ確保する。
    let mut rows = Vec::new();
    if dim > 0 {
        rows.reserve(n);
        for row in idx.chunks_exact(dim) {
            let first = row[0];
            if first < 0 || (first as usize) >= vocab {
                return Err(BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                    dim: 0,
                    index: i64::from(first),
                    dim_size: vocab,
                }));
            }
            if row.iter().any(|&v| v != first) {
                return Err(BackendError::Unsupported(
                    "embedding_backward: non-uniform index row".to_string(),
                ));
            }
            rows.push(first as usize);
        }
    }
    let g = upstream.host_slice();
    let mut out = vec![0.0f32; total];
    if dim > 0 {
        accumulate_embedding_grad_rows(&rows, &g, false, dim, padding_idx, &mut out);
    }
    Tensor::new(out, &[vocab, dim]).map_err(BackendError::ShapeMismatch)
}

/// 常駐チェーンの Embedding backward の共有本体（イシュー #4388）。意味論は `Tape` の Embedding VJP と同じ
/// （算術は [`accumulate_embedding_grad_rows`]）。`g` が `Transposed` の
/// ときは添字を読み替えるだけ（コピー・丸めなし）。`grad[offset..offset+V*D)` を上書きし、範囲の外は
/// 触らない。検査（形・device・ids の値・offset の範囲と overflow・`padding_idx`）はすべて書き込み前。
pub(super) fn embedding_backward_device_core(
    ids: DeviceBufferView<'_>,
    g: DeviceBufferView<'_>,
    g_layout: DeviceMatrixLayout,
    target: fandhe_ai_tensor_core::EmbeddingGradTarget,
    grad: &mut DeviceBuffer<f32>,
) -> Result<(), BackendError> {
    const NAME: &str = "embedding_backward_device_tracked";
    let m = match ids.shape() {
        [m] => *m,
        other => {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 1,
                actual: other.len(),
            }));
        }
    };
    let g_shape = g.shape();
    if g_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g_shape.len(),
        }));
    }
    let transposed = match g_layout {
        DeviceMatrixLayout::RowMajor => false,
        DeviceMatrixLayout::Transposed => true,
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: unsupported layout {g_layout:?}"
            )));
        }
    };
    let (g_rows, dim) = if transposed {
        (g_shape[1], g_shape[0])
    } else {
        (g_shape[0], g_shape[1])
    };
    if g_rows != m {
        return Err(shape_mismatch(&[g_rows, dim], &[m, dim]));
    }
    let vocab = target.num_embeddings;
    if let Some(p) = target.padding_idx
        && p >= vocab
    {
        return Err(invalid(format!(
            "{NAME}: padding_idx {p} is outside [0, {vocab})"
        )));
    }
    let total = vocab.checked_mul(dim).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let end = target
        .offset
        .checked_add(total)
        .ok_or_else(|| invalid(format!("{NAME}: grad offset + V*D overflowed usize")))?;
    if end > grad.numel() {
        return Err(invalid(format!(
            "{NAME}: grad range [{}, {end}) exceeds the gradient buffer ({})",
            target.offset,
            grad.numel()
        )));
    }
    for dev in [ids.device(), g.device(), grad.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&ids)?;
    check_cpu_handle(&g)?;
    let rows = decode_embedding_ids(view_slice(&ids)?, vocab, NAME)?;
    let gs = view_slice(&g)?;
    // ここまで書き込みなし。
    let dst = grad_range_mut(grad, target.offset, total)?;
    accumulate_embedding_grad_rows(&rows, gs, transposed, dim, target.padding_idx, dst);
    Ok(())
}

#[cfg(test)]
mod ce_tests_4363 {
    use super::*;

    fn upload(data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
        shared_cpu_memory().wrap_vec(data, shape.to_vec()).unwrap()
    }

    fn host(b: &DeviceBuffer<f32>) -> Vec<f32> {
        buffer_slice(b).unwrap().to_vec()
    }

    // Tape 参照（eval.rs）の演算順を、テスト内で独立に写した参照。
    fn ref_loss(x: &[f32], t: &[usize], c: usize) -> f32 {
        let mut total = 0f32;
        for (s, &ti) in t.iter().enumerate() {
            let row = &x[s * c..(s + 1) * c];
            let mut m = f32::NEG_INFINITY;
            for &v in row {
                m = nan_propagating_max(m, v);
            }
            let mut se = 0f32;
            for &v in row {
                se += (v - m).exp();
            }
            total += (m + se.ln()) - row[ti];
        }
        total / t.len() as f32
    }

    fn sample() -> (Vec<f32>, Vec<usize>) {
        let x: Vec<f32> = (0..12)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.37)
            .collect();
        (x, vec![2, 0, 3])
    }

    /// C = 2^24 + 1・t = 2^24 は `c as f32` の丸めで誤拒否されない。
    #[test]
    fn class_index_above_f32_exact_range_is_accepted() {
        let c = (1usize << 24) + 1;
        let lg = upload(vec![0.0; c], &[1, c]);
        let tg = upload(vec![(1u32 << 24) as f32], &[1]);
        assert!(cross_entropy_loss_device_core(&lg, &tg, None).is_ok());
        let d = cross_entropy_loss_backward_device_core(&lg, &tg, 1.0, None)
            .unwrap()
            .unwrap();
        assert!(host(&d)[1 << 24] < 0.0);
        let bad = upload(vec![((1u32 << 24) + 2) as f32], &[1]); // C 以上で f32 表現可能な最小値
        assert!(cross_entropy_loss_device_core(&lg, &bad, None).is_err());
    }

    #[test]
    fn forward_and_backward_match_reference_bits() {
        let (x, t) = sample();
        let lg = upload(x.clone(), &[3, 4]);
        let tg = upload(t.iter().map(|&v| v as f32).collect(), &[3]);
        let loss = cross_entropy_loss_device_core(&lg, &tg, None)
            .unwrap()
            .unwrap();
        assert_eq!(host(&loss)[0].to_bits(), ref_loss(&x, &t, 4).to_bits());
        let d = cross_entropy_loss_backward_device_core(&lg, &tg, 1.0 / 3.0, None)
            .unwrap()
            .unwrap();
        let got = host(&d);
        for (s, &ti) in t.iter().enumerate() {
            let row = &x[s * 4..(s + 1) * 4];
            let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let es: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
            let sum: f32 = es.iter().sum();
            for a in 0..4 {
                let mut v = es[a] / sum;
                if a == ti {
                    v -= 1.0;
                }
                assert_eq!(got[s * 4 + a].to_bits(), (v * (1.0 / 3.0)).to_bits());
            }
        }
    }

    #[test]
    fn into_variants_match_and_reject_bad_out() {
        let (x, t) = sample();
        let lg = upload(x, &[3, 4]);
        let tg = upload(t.iter().map(|&v| v as f32).collect(), &[3]);
        let a = cross_entropy_loss_device_core(&lg, &tg, None)
            .unwrap()
            .unwrap();
        let mut o = upload(vec![9.0], &[]);
        cross_entropy_loss_device_core(&lg, &tg, Some(&mut o)).unwrap();
        assert_eq!(host(&o)[0].to_bits(), host(&a)[0].to_bits());
        let mut bad = upload(vec![9.0; 3], &[3]);
        assert!(cross_entropy_loss_device_core(&lg, &tg, Some(&mut bad)).is_err());
        assert_eq!(host(&bad), vec![9.0; 3]);
        let mut bo = upload(vec![7.0; 12], &[3, 4]);
        cross_entropy_loss_backward_device_core(&lg, &tg, 0.5, Some(&mut bo)).unwrap();
        let ab = cross_entropy_loss_backward_device_core(&lg, &tg, 0.5, None)
            .unwrap()
            .unwrap();
        assert_eq!(host(&bo), host(&ab));
    }

    /// 非有限 `scale`（NaN・±inf）は確保版・`_into` 版とも `InvalidArgument` で拒否し、`_into` の出力は不変。
    /// 有限の極端な値（f32::MAX・最小の非正規化数・±0.0・負値）は従来どおり計算する（契約 #4365）。
    #[test]
    fn non_finite_scale_is_rejected_and_finite_extremes_compute() {
        let (x, t) = sample();
        let lg = upload(x, &[3, 4]);
        let tg = upload(t.iter().map(|&v| v as f32).collect(), &[3]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let r = cross_entropy_loss_backward_device_core(&lg, &tg, bad, None);
            assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{bad}");
            let mut o = upload(vec![7.0; 12], &[3, 4]);
            let r = cross_entropy_loss_backward_device_core(&lg, &tg, bad, Some(&mut o));
            assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{bad}");
            assert_eq!(host(&o), vec![7.0; 12]);
        }
        // 有限の極端な scale は、期待値が明確な入力（logits 全 0 → softmax = 0.25 ちょうど。
        // target 位置は 0.25 - 1 = -0.75）の bit 一致で確かめる。各入口（確保版・`_into`）が同じ値を返す。
        // 期待値（f32 の積）: 0 → (+0, -0)・-0 → (-0, +0)・MAX → (MAX/4, -0.75*MAX)・
        // 最小の非正規化数 → (0.25 は 0 へ丸め +0, -0.75 は -最小非正規化数へ丸め)・負値は符号反転。
        let lg0 = upload(vec![0.0; 8], &[2, 4]);
        let tg0 = upload(vec![0.0, 1.0], &[2]);
        let tiny = f32::from_bits(1);
        let cases: [(f32, f32, f32); 6] = [
            (0.0, 0.0, -0.0),
            (-0.0, -0.0, 0.0),
            (f32::MAX, f32::MAX * 0.25, f32::MAX * -0.75),
            (tiny, 0.0, -tiny),
            (-0.5, -0.125, 0.375),
            (-f32::MAX, -f32::MAX * 0.25, f32::MAX * 0.75),
        ];
        for (scale, off, hit) in cases {
            let expect: Vec<f32> = (0..2)
                .flat_map(|row| (0..4).map(move |j| (row, j)))
                .map(|(row, j)| if j == row { hit } else { off })
                .collect();
            let a = cross_entropy_loss_backward_device_core(&lg0, &tg0, scale, None)
                .unwrap()
                .unwrap();
            let mut o = upload(vec![7.0; 8], &[2, 4]);
            cross_entropy_loss_backward_device_core(&lg0, &tg0, scale, Some(&mut o)).unwrap();
            for got in [host(&a), host(&o)] {
                assert_eq!(got.len(), 8);
                for (u, v) in got.iter().zip(&expect) {
                    assert_eq!(u.to_bits(), v.to_bits(), "scale={scale} got={u} want={v}");
                }
            }
        }
        // 既存の `Err` の優先順位: 空形状の Unsupported は非有限 scale より先。
        let empty = upload(vec![], &[0, 4]);
        let te = upload(vec![], &[0]);
        let r = cross_entropy_loss_backward_device_core(&empty, &te, f32::NAN, None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    }

    #[test]
    fn invalid_targets_are_rejected_before_any_write() {
        let lg = upload(vec![0.5; 8], &[2, 4]);
        for bad in [4.0f32, -1.0, 1.5, f32::NAN, f32::INFINITY, 16_777_217.0] {
            let tg = upload(vec![0.0, bad], &[2]);
            let mut o = upload(vec![9.0; 8], &[2, 4]);
            let r = cross_entropy_loss_backward_device_core(&lg, &tg, 1.0, Some(&mut o));
            assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{bad}");
            assert_eq!(host(&o), vec![9.0; 8]);
            let mut s = upload(vec![9.0], &[]);
            let r = cross_entropy_loss_device_core(&lg, &tg, Some(&mut s));
            assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{bad}");
            assert_eq!(host(&s), vec![9.0]);
        }
    }

    /// `[m, C]` の積が `usize` を超える shape のバッファは、バッファ参照（`numel()` の未検査の積）より前に
    /// 型付きエラーで拒否し、panic しない（forward・backward・`_into` 共通）。
    #[test]
    fn overflowing_logits_shape_is_rejected_without_panic() {
        let c = usize::MAX / 2 + 1;
        let lg = shared_cpu_memory().wrap_vec_unchecked_shape_for_test(vec![0.0; 4], vec![2, c]);
        let tg = upload(vec![0.0, 1.0], &[2]);
        let mut s = upload(vec![9.0], &[]);
        let mut o = upload(vec![9.0; 4], &[2, 2]);
        for out in [None, Some(&mut s)] {
            let r = cross_entropy_loss_device_core(&lg, &tg, out);
            assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        }
        for out in [None, Some(&mut o)] {
            let r = cross_entropy_loss_backward_device_core(&lg, &tg, 1.0, out);
            assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        }
        assert_eq!(host(&s), vec![9.0]);
        assert_eq!(host(&o), vec![9.0; 4]);
        // 積は溢れないが実体が足りないバッファは InvalidArgument（panic しない）。
        let short = shared_cpu_memory().wrap_vec_unchecked_shape_for_test(vec![0.0; 3], vec![2, 4]);
        let r = cross_entropy_loss_device_core(&short, &tg, None);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    #[test]
    fn shape_and_empty_contracts() {
        let lg = upload(vec![0.5; 8], &[2, 4]);
        let wrong = upload(vec![0.0; 3], &[3]);
        assert!(matches!(
            cross_entropy_loss_device_core(&lg, &wrong, None),
            Err(BackendError::ShapeMismatch(_))
        ));
        let rank3 = upload(vec![0.5; 8], &[2, 2, 2]);
        let t2 = upload(vec![0.0; 2], &[2]);
        assert!(matches!(
            cross_entropy_loss_device_core(&rank3, &t2, None),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 空形状（m == 0・C == 0）は確保版・`_into` 版の両方で対象外（確保版へは委ねない）。
        let empty = upload(vec![], &[0, 4]);
        let te = upload(vec![], &[0]);
        let no_cls = upload(vec![], &[2, 0]);
        let t2z = upload(vec![0.0; 2], &[2]);
        let mut s = upload(vec![9.0], &[]);
        for (lg_e, tg_e) in [(&empty, &te), (&no_cls, &t2z)] {
            for out in [None, Some(&mut s)] {
                let r = cross_entropy_loss_device_core(lg_e, tg_e, out);
                assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
            }
            for out in [None, Some(&mut s)] {
                let r = cross_entropy_loss_backward_device_core(lg_e, tg_e, 1.0, out);
                assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
            }
        }
        assert_eq!(host(&s), vec![9.0]);
    }
}

/// `argmax_rows_device_core`（イシュー #4376）のテスト。参照は同じ CPU の `reduction::argmax`
/// （`dim = Some(1)`）で、タイ・NaN・±0・全 NaN の行・大きい C を含む。
#[cfg(test)]
mod argmax_rows_tests_4376 {
    use super::*;

    fn upload(data: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
        shared_cpu_memory().wrap_vec(data, shape.to_vec()).unwrap()
    }

    fn host(b: &DeviceBuffer<f32>) -> Vec<f32> {
        buffer_slice(b).unwrap().to_vec()
    }

    #[test]
    fn matches_the_host_argmax_reference_including_ties_nan_and_signed_zero() {
        let nan = f32::NAN;
        let rows: Vec<Vec<f32>> = vec![
            vec![nan, nan, nan],    // 全要素 NaN → 0
            vec![nan, 3.0, 3.0],    // NaN を飛ばし、タイは最初の添字 → 1
            vec![-0.0, 0.0, -1.0],  // ±0 は同値 → 0
            vec![1.0, 5.0, 5.0],    // タイ → 1
            vec![-3.0, -2.0, -2.5], // 負値の最大 → 1
            vec![f32::NEG_INFINITY, f32::INFINITY, 0.0],
        ];
        let c = 3usize;
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let m = rows.len();
        let t = fandhe_ai_tensor_core::Tensor::new(flat.clone(), &[m, c]).unwrap();
        let reference = crate::reduction::argmax(&t, Some(1)).unwrap();
        let out = argmax_rows_device_core(&upload(flat, &[m, c])).unwrap();
        assert_eq!(out.shape(), [m]);
        let got: Vec<i32> = host(&out).iter().map(|&v| v as i32).collect();
        assert_eq!(got.as_slice(), reference.as_slice().unwrap());
        assert_eq!(got, vec![0, 1, 0, 1, 1, 1]);
    }

    #[test]
    fn a_large_class_count_is_exact_and_over_the_bound_is_rejected() {
        let c = 5000usize;
        let mut row = vec![0.0f32; c];
        row[4321] = 1.0;
        let out = argmax_rows_device_core(&upload(row, &[1, c])).unwrap();
        assert_eq!(host(&out), vec![4321.0]);
        // f32 が整数を損失なく表せる上限（2^24）を超える C は書き込み前に拒否する。
        let over = fandhe_ai_tensor_core::ARGMAX_ROWS_MAX_CLASSES + 1;
        let lg = upload(vec![0.0; over], &[1, over]);
        let r = argmax_rows_device_core(&lg);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    #[test]
    fn shape_and_empty_errors_are_typed() {
        let rank3 = upload(vec![0.5; 8], &[2, 2, 2]);
        assert!(matches!(
            argmax_rows_device_core(&rank3),
            Err(BackendError::ShapeMismatch(_))
        ));
        for shape in [[0usize, 4], [3, 0]] {
            let lg = upload(vec![], &shape);
            assert!(matches!(
                argmax_rows_device_core(&lg),
                Err(BackendError::Unsupported(_))
            ));
        }
    }
}

/// `conv2d_forward_device_tracked` の本体（イシュー #4380。決定記録
/// `docs/compat-gpu-fit-entry-decision.md` §17）。
///
/// # 役割と呼び出し文脈
/// `autodiff` の常駐チェーン forward（`ResidentChainLayer::Conv2d`）が `BackendOps` 越しに呼ぶ。
/// CPU の「デバイス」はホストメモリそのものなので、デバイスバッファのスライスから `Tensor` を
/// 組み、Tape 経路 `conv2d_with_fallback` が CPU で実際に呼ぶ関数
/// （`CpuBackendOps::im2col`／`gemm_batched`／`add`／`relu`）を**同じ順で**呼ぶ。式を写し直さず
/// 関数そのものを共有することで、bit 一致を構造で保つ（FMA 契約・tolerance は不変）。
///
/// # 境界検査（REQ-8・OWASP A03）
/// 入力・重み・bias・`out` の形状を `conv2d_out_shape`／`im2col_out_shape` で検査し直す。
/// 検査はすべて計算より前に済ませる。出力 `out` を呼び出し元から受け取る版は、組み立てた手順が
/// 層ごとに確保する本チェーンでは使わないため設けない（backward を足す #4381 が必要なら足す）。
pub(super) fn conv2d_forward_device_core(
    input: &DeviceBuffer<f32>,
    weight: DeviceBufferView<'_>,
    bias: Option<DeviceBufferView<'_>>,
    params: &Conv2dParams,
    act: Activation,
) -> Result<DeviceBuffer<f32>, BackendError> {
    if input.device() != Device::Cpu || weight.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    // ハンドル型は形状検査より前に確かめる（空形状でも別型ハンドルを DeviceMismatch で拒否する）。
    check_cpu_handle(&weight)?;
    if let Some(b) = bias.as_ref() {
        if b.device() != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
        check_cpu_handle(b)?;
    }
    input
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    // 未対応 act は計算・書き込みの前に拒否する（fail-closed）。
    match act {
        Activation::None | Activation::Relu => {}
        _ => {
            return Err(BackendError::Unsupported(format!(
                "conv2d_forward_device: unsupported activation {act:?}"
            )));
        }
    }
    let w_shape = weight.shape();
    if w_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: w_shape.len(),
        }));
    }
    if [w_shape[2], w_shape[3]] != params.kernel_size() {
        return Err(invalid(format!(
            "conv2d_forward_device: weight kernel {:?} != params.kernel_size {:?}",
            [w_shape[2], w_shape[3]],
            params.kernel_size()
        )));
    }
    let out_shape =
        conv2d_out_shape(input.shape(), w_shape, params).map_err(BackendError::ShapeMismatch)?;
    let im2col_shape =
        im2col_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
    let cout = w_shape[0];
    if let Some(b) = bias.as_ref()
        && b.shape() != [cout]
    {
        return Err(shape_mismatch(b.shape(), &[cout]));
    }
    let out_numel = out_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;

    let to_tensor = |data: &[f32], shape: &[usize]| -> Result<Tensor<f32>, BackendError> {
        Tensor::new(data.to_vec(), shape).map_err(BackendError::ShapeMismatch)
    };
    let x = to_tensor(buffer_slice(input)?, input.shape())?;
    let w = to_tensor(view_slice(&weight)?, w_shape)?;
    let ops = CpuBackendOps;
    // `conv2d_with_fallback` と同じ手順（im2col → gemm_batched → reshape → bias add）。
    let col = ops.im2col(&x, params)?;
    let groups = im2col_shape[1];
    let k_g = im2col_shape[2];
    let cout_g = cout / groups.max(1);
    let w_mat = w
        .contiguous()
        .reshape(&[groups, cout_g, k_g])
        .map_err(BackendError::ShapeMismatch)?;
    let out_mat = ops.gemm_batched(&w_mat, &col)?;
    let mut y = out_mat
        .reshape(&out_shape)
        .map_err(BackendError::ShapeMismatch)?;
    if let Some(b) = bias.as_ref() {
        let bt = to_tensor(view_slice(b)?, b.shape())?
            .contiguous()
            .reshape(&[1, cout, 1, 1])
            .map_err(BackendError::ShapeMismatch)?;
        y = ops.add(&y, &bt)?;
    }
    if act == Activation::Relu {
        y = ops.relu(&y)?;
    }
    let y = y.contiguous();
    let data = y
        .as_slice()
        .ok_or_else(|| invalid("conv2d_forward_device: result is not contiguous".to_string()))?;
    if y.shape() != out_shape.as_slice() || data.len() != out_numel {
        return Err(shape_mismatch(y.shape(), &out_shape));
    }
    wrap(data.to_vec(), out_shape)
}
/// Conv2d backward の共通検査（weight 形状の導出・shape の連鎖）。返す `(w_shape, im2col_shape)` は
/// `conv2d_out_shape(input, w_shape, params) == g_shape` を満たす。`w_shape` が `None` のときは
/// `g`・`input`・`params` から `[Cout, Cin/groups, kH, kW]` を導く。
fn conv2d_backward_shapes(
    name: &str,
    input_shape: &[usize],
    g_shape: &[usize],
    w_shape: Option<&[usize]>,
    params: &Conv2dParams,
) -> Result<(Vec<usize>, Vec<usize>), BackendError> {
    let im2col_shape =
        im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
    if g_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: g_shape.len(),
        }));
    }
    let groups = params.groups();
    let cout = g_shape[1];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(invalid(format!(
            "{name}: Cout {cout} is not divisible by groups {groups}"
        )));
    }
    let [kh, kw] = params.kernel_size();
    let w_shape: Vec<usize> = match w_shape {
        Some(w) => {
            if w.len() != 4 {
                return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                    expected: 4,
                    actual: w.len(),
                }));
            }
            if [w[2], w[3]] != params.kernel_size() {
                return Err(invalid(format!(
                    "{name}: weight kernel {:?} != params.kernel_size {:?}",
                    [w[2], w[3]],
                    params.kernel_size()
                )));
            }
            w.to_vec()
        }
        None => vec![cout, input_shape[1] / groups, kh, kw],
    };
    let out_shape =
        conv2d_out_shape(input_shape, &w_shape, params).map_err(BackendError::ShapeMismatch)?;
    if out_shape != g_shape {
        return Err(shape_mismatch(g_shape, &out_shape));
    }
    Ok((w_shape, im2col_shape))
}

/// `data`（形状 `shape`）を `Tensor` へ複製する。
fn tensor_from(data: &[f32], shape: &[usize]) -> Result<Tensor<f32>, BackendError> {
    Tensor::new(data.to_vec(), shape).map_err(BackendError::ShapeMismatch)
}

/// 常駐チェーンの Conv2d backward（dW・db）の本体（イシュー #4381）。Tape の `Op::Conv2d` VJP
/// （`autodiff::grad::vjp`）と**同じ関数を同じ順で**呼ぶ: `im2col` → `gemm_batched_fp32_strict(g4, colᵀ)` →
/// N 軸の `f64` 縮約（`grad_reduce_ref::reduce_leading_axis_f64`。Tape の dW 縮約と同じ核）。
/// db は `g4`（`[N, Cout, P]` と同一配置）を転置コピーせず `grad_reduce_ref::bias_grad_channels_f64` で直に縮約する
/// （Tape の VJP と同じ核）。bit 一致を構造で保つ。
///
/// # 境界検査（REQ-8・OWASP A03）
/// shape・groups・offset の範囲（`checked_add`・重なり）・デバイスとハンドル型はすべて計算より前に、
/// 計算はすべて書き込みより前に済ませる。`Err` のとき `grad` は変えない。dW・db は上書き（加算しない）。
pub(super) fn conv2d_backward_weight_device_core(
    input: DeviceBufferView<'_>,
    g: DeviceBufferView<'_>,
    params: &Conv2dParams,
    grad: &mut DeviceBuffer<f32>,
    offsets: (usize, Option<usize>),
) -> Result<(), BackendError> {
    const NAME: &str = "conv2d_backward_weight_device";
    let (dw_offset, db_offset) = offsets;
    for dev in [input.device(), g.device(), grad.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&input)?;
    check_cpu_handle(&g)?;
    grad.downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let (w_shape, im2col_shape) =
        conv2d_backward_shapes(NAME, input.shape(), g.shape(), None, params)?;
    let w_numel = w_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    let cout = w_shape[0];
    // grad の範囲（overflow・範囲外・dW と db の重なり）を書き込み前に確かめる。
    let grad_numel = grad.numel();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
    for (off, len) in [(Some(dw_offset), w_numel), (db_offset, cout)] {
        let Some(off) = off else { continue };
        let end = off
            .checked_add(len)
            .ok_or_else(|| invalid(format!("{NAME}: grad offset + length overflowed usize")))?;
        if end > grad_numel {
            return Err(invalid(format!(
                "{NAME}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_numel})"
            )));
        }
        ranges.push((off, end));
    }
    if let [(a0, a1), (b0, b1)] = ranges[..]
        && a0 < b1
        && b0 < a1
    {
        return Err(invalid(format!(
            "{NAME}: dW and db ranges overlap in the gradient buffer"
        )));
    }

    let groups = im2col_shape[1];
    let k_g = im2col_shape[2];
    let p = im2col_shape[3];
    let n_batch = input.shape()[0];
    let cout_g = cout / groups;
    let ops = CpuBackendOps;
    let x = tensor_from(view_slice(&input)?, input.shape())?;
    let gt = tensor_from(view_slice(&g)?, g.shape())?;
    let g4 = gt
        .contiguous()
        .reshape(&[n_batch, groups, cout_g, p])
        .map_err(BackendError::ShapeMismatch)?;
    let col = ops.im2col(&x, params)?;
    let col_t = col.transpose(2, 3).map_err(BackendError::ShapeMismatch)?;
    let dw_full = ops.gemm_batched_fp32_strict(&g4, &col_t)?.contiguous();
    let dw_data = dw_full
        .as_slice()
        .ok_or_else(|| invalid(format!("{NAME}: dW partials are not contiguous")))?;
    let dw: Vec<f32> = if dw_full.numel() == 0 {
        vec![0.0; w_numel]
    } else {
        let inner = groups
            .checked_mul(cout_g)
            .and_then(|v| v.checked_mul(k_g))
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        fandhe_ai_tensor_core::grad_reduce_ref::reduce_leading_axis_f64(dw_data, n_batch, inner)
            .map_err(BackendError::ShapeMismatch)?
    };
    if dw.len() != w_numel {
        return Err(invalid(format!(
            "{NAME}: dW length {} != weight numel {w_numel}",
            dw.len()
        )));
    }
    let db: Option<Vec<f32>> = if db_offset.is_some() {
        let data = g4
            .as_slice()
            .ok_or_else(|| invalid(format!("{NAME}: db rows are not contiguous")))?;
        Some(
            fandhe_ai_tensor_core::grad_reduce_ref::bias_grad_channels_f64(data, n_batch, cout, p)
                .map_err(BackendError::ShapeMismatch)?,
        )
    } else {
        None
    };
    // ここから書き込み（以降の失敗は内部矛盾のみ）。
    grad_range_mut(grad, dw_offset, w_numel)?.copy_from_slice(&dw);
    if let (Some(off), Some(db)) = (db_offset, db) {
        grad_range_mut(grad, off, cout)?.copy_from_slice(&db);
    }
    Ok(())
}

/// 常駐チェーンの Conv2d backward（dX）の本体（イシュー #4381）。Tape の `Op::Conv2d` VJP と同じ手順
/// （`gemm_batched_fp32_strict(w_matᵀ, g4)` → `col2im`）を同じ関数で行う。検査は計算より前に済ませる。
pub(super) fn conv2d_backward_input_device_core(
    weight: DeviceBufferView<'_>,
    g: DeviceBufferView<'_>,
    input_shape: &[usize],
    params: &Conv2dParams,
) -> Result<DeviceBuffer<f32>, BackendError> {
    const NAME: &str = "conv2d_backward_input_device";
    for dev in [weight.device(), g.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&weight)?;
    check_cpu_handle(&g)?;
    let (_w_shape, im2col_shape) =
        conv2d_backward_shapes(NAME, input_shape, g.shape(), Some(weight.shape()), params)?;
    input_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    let groups = im2col_shape[1];
    let k_g = im2col_shape[2];
    let p = im2col_shape[3];
    let n_batch = input_shape[0];
    let cout = weight.shape()[0];
    let cout_g = cout / groups;
    let ops = CpuBackendOps;
    let w = tensor_from(view_slice(&weight)?, weight.shape())?;
    let gt = tensor_from(view_slice(&g)?, g.shape())?;
    let g4 = gt
        .contiguous()
        .reshape(&[n_batch, groups, cout_g, p])
        .map_err(BackendError::ShapeMismatch)?;
    let w_mat = w
        .contiguous()
        .reshape(&[groups, cout_g, k_g])
        .map_err(BackendError::ShapeMismatch)?;
    let w_mat_t = w_mat.transpose(1, 2).map_err(BackendError::ShapeMismatch)?;
    let d_col = ops.gemm_batched_fp32_strict(&w_mat_t, &g4)?;
    let d_input = ops.col2im(&d_col, input_shape, params)?.contiguous();
    if d_input.shape() != input_shape {
        return Err(shape_mismatch(d_input.shape(), input_shape));
    }
    let data = d_input
        .as_slice()
        .ok_or_else(|| invalid(format!("{NAME}: result is not contiguous")))?;
    wrap(data.to_vec(), input_shape.to_vec())
}

/// `max_pool2d_forward_device_tracked` の本体（イシュー #4384。決定記録
/// `docs/compat-gpu-fit-entry-decision.md` §17）。
///
/// # 役割と呼び出し文脈
/// `autodiff` の学習チェーン（`train_chain/conv_train.rs`）が `BackendOps` 越しに呼ぶ。Tape 経路
/// `max_pool2d_with_fallback` が CPU で呼ぶのと同じ `CpuBackendOps::max_pool2d`（`pool2d_out_shape`・
/// `H·W <= i32::MAX` の再検査を含む）をそのまま呼び、値だけをデバイスバッファへ包む。勝者の索引は
/// 捨てる（backward が `input` から同じ関数で再計算する）。式を写し直さず関数を共有して bit 一致を構造で保つ。
///
/// # 境界検査（REQ-8・OWASP A03）
/// デバイス・ハンドル型・形状・索引範囲はすべて計算より前に検査し、`Err` のとき出力は作らない。
pub(super) fn max_pool2d_forward_device_core(
    input: &DeviceBuffer<f32>,
    params: &Pool2dParams,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let data = buffer_slice(input)?;
    let x = tensor_from(data, input.shape())?;
    let (value, _index) = CpuBackendOps.max_pool2d(&x, params)?;
    let value = value.contiguous();
    let out = value.as_slice().ok_or_else(|| {
        invalid("max_pool2d_forward_device: result is not contiguous".to_string())
    })?;
    wrap(out.to_vec(), value.shape().to_vec())
}

/// `max_pool2d_backward_device_tracked` の本体（イシュー #4384）。Tape の `Op::MaxPool2d` VJP
/// （`autodiff::grad::vjp`）を逐語で写す: 索引を `CpuBackendOps::max_pool2d` で再計算 →
/// `[N·C, H·W]`／`[N·C, Hout·Wout]` へ reshape → 索引範囲の検査 → ゼロ `[N·C, H·W]` へ
/// `CpuBackendOps::scatter(.., Add)` → `[N, C, H, W]` へ戻す。直接代入や別アキュムレータは書かない
/// （窓が重なる構成の加算順・符号付きゼロの扱いを Tape と一致させるため）。
///
/// # 境界検査（REQ-8・OWASP A03）
/// 形状（rank 4・`g` の shape 一致）・numel の積・索引範囲は計算より前に検査し panic させない。
pub(super) fn max_pool2d_backward_device_core(
    input: DeviceBufferView<'_>,
    g: DeviceBufferView<'_>,
    params: &Pool2dParams,
) -> Result<DeviceBuffer<f32>, BackendError> {
    const NAME: &str = "max_pool2d_backward_device";
    for dev in [input.device(), g.device()] {
        if dev != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
    }
    check_cpu_handle(&input)?;
    check_cpu_handle(&g)?;
    let in_shape = input.shape().to_vec();
    let out_shape = pool2d_out_shape(&in_shape, params).map_err(BackendError::ShapeMismatch)?;
    if g.shape() != out_shape.as_slice() {
        return Err(shape_mismatch(g.shape(), &out_shape));
    }
    let (n, c, h, w) = (in_shape[0], in_shape[1], in_shape[2], in_shape[3]);
    let overflow = BackendError::ShapeMismatch(ShapeError::ElementCountOverflow);
    let hw = h.checked_mul(w).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let nc = n.checked_mul(c).ok_or(overflow)?;
    let out_hw = out_shape[2]
        .checked_mul(out_shape[3])
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    in_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
    let ops = CpuBackendOps;
    let x = tensor_from(view_slice(&input)?, &in_shape)?;
    let (_value, index) = ops.max_pool2d(&x, params)?;
    let flat_in = [nc, hw];
    let flat_out = [nc, out_hw];
    let g_flat = tensor_from(view_slice(&g)?, g.shape())?
        .contiguous()
        .reshape(&flat_out)
        .map_err(BackendError::ShapeMismatch)?;
    let index_flat = index
        .contiguous()
        .reshape(&flat_out)
        .map_err(BackendError::ShapeMismatch)?;
    let idx = index_flat
        .as_slice()
        .ok_or_else(|| invalid(format!("{NAME}: index is not contiguous")))?;
    for &v in idx {
        let vi = i64::from(v);
        if vi < 0 || (vi as usize) >= hw {
            return Err(invalid(format!(
                "{NAME}: index {vi} is outside [0, H*W)=[0, {hw})"
            )));
        }
    }
    let zeros = Tensor::zeros(&flat_in).map_err(BackendError::ShapeMismatch)?;
    let d_flat = ops.scatter(&zeros, 1, &index_flat, &g_flat, ScatterReduce::Add)?;
    let d_input = d_flat
        .reshape(&in_shape)
        .map_err(BackendError::ShapeMismatch)?
        .contiguous();
    let data = d_input
        .as_slice()
        .ok_or_else(|| invalid(format!("{NAME}: result is not contiguous")))?;
    wrap(data.to_vec(), in_shape)
}
