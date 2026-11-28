//! 常駐チェーンの LayerNorm（`BackendOps::layer_norm_{forward,backward}_device_tracked` の Metal 実装。
//! イシュー #4516・親 #4488）の検査・dispatch 計画の純関数モデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::layer_norm_{forward,backward}_device_impl`（macOS 限定）が、**最初の確保・
//! encode より前**に [`plan_layer_norm_forward_device`]・[`plan_layer_norm_backward_device`] を呼んで
//! 全検査（A03・A04）を済ませる。`conv_forward_model`・`max_pool_device_model` と同じ設計判断で `objc2`
//! 系 FFI に触れないため `cfg(target_os)` を付けず、検査と写像を Linux（CI）で単体テストできる。
//! 検査の順序とエラー型は CPU 部品（`backend-cpu::ops_train_chain_parts::layer_norm_{forward,backward}
//! _device_core`）に揃える（rank → eps → 重みの shape → 要素数 overflow → layout → view の範囲）。device・
//! ハンドル型の検査は buffer 長を得るために呼び出し側（`ops.rs`）が先に行う。
//!
//! # Metal 固有の上限
//! 常駐経路にホストフォールバックはない（Tape の `MetalBackendOps::layer_norm` は上限超過をホストへ
//! 落とす）。`rows`・`hidden`・`numel > i32::MAX`（`row_kernel::validate_row_kernel_launch`）と
//! `hidden > 2^24`（`(float)hidden` が丸め無しで表せる上限。`layer_norm.rs`・`norm_backward_model.rs`）は
//! 書き込み前に `Unsupported` で拒否する。
//!
//! # Transposed の g（im2col を転置器として流用する）
//! 上流 Linear の d_input は転置格納 `[hidden, rows]` で渡る。Metal に汎用の device 転置カーネルは無いので、
//! 既存の `im2col_f32`（純コピーで演算を含まない）を転置器として使う（監査記録 §4.2 の MT-4 の流用先の
//! 追加。新しい `unsafe`・新しいシェーダーなし）。格納 `[hidden, rows]` を image `[1, 1, H = hidden,
//! W = rows]`、kernel `(1, rows)`・stride 1・padding 0・dilation 1・groups 1 とみなすと col は
//! `[1, 1, K = rows, P = hidden]` で、`col[k][p] = image[p][k] = stored[p * rows + k]`。これは論理形
//! `[rows, hidden]` の行優先 `dy[r * hidden + h] = stored[h * rows + r]` と同じ配置になる。
//! [`transpose_via_im2col_model`] がこの写像のホスト参照で、CPU 部品の転置ループと一致することを
//! 単体テストで固定する。

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{Conv2dParams, DeviceMatrixLayout, ShapeError};

use crate::conv_forward_model::ViewSpec;
use crate::im2col_model::{self, Im2colDims};
use crate::row_kernel;

/// `(float)hidden` が丸め無しで表現できる上限（`layer_norm.rs`・`norm_backward_model.rs` と同値）。
pub const LN_DEVICE_MAX_HIDDEN_EXACT_F32: usize = 1 << 24;

/// forward の計画。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct LnForwardPlan {
    pub rows: usize,
    pub hidden: usize,
    /// `rows * hidden`。0 のとき呼び出し側は起動せずゼロ確保だけ返す。
    pub numel: usize,
    pub out_shape: Vec<usize>,
    pub x_off: usize,
    pub w_off: Option<usize>,
    pub b_off: Option<usize>,
}

/// 転置コピー（im2col の流用）の計画。
#[derive(Debug, Clone)]
pub struct TransposePlan {
    pub dims: Im2colDims,
    /// 転置先（行優先 `[rows, hidden]`）の要素数。
    pub numel: usize,
}

/// backward の計画。検査はすべて済んでいる。
#[derive(Debug, Clone)]
pub struct LnBackwardPlan {
    pub rows: usize,
    pub hidden: usize,
    pub numel: usize,
    pub out_shape: Vec<usize>,
    pub x_off: usize,
    pub w_off: Option<usize>,
    pub g_off: usize,
    pub dw_off: Option<usize>,
    pub db_off: Option<usize>,
    /// `Transposed` の g を行優先へ写す計画（`RowMajor` なら `None`）。`numel == 0` では常に `None`。
    pub transpose: Option<TransposePlan>,
}

fn invalid(msg: String) -> BackendError {
    BackendError::InvalidArgument(msg)
}

fn shape_mismatch(lhs: &[usize], rhs: &[usize]) -> BackendError {
    BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    })
}

fn rows_hidden(shape: &[usize]) -> Result<(usize, usize), BackendError> {
    match shape {
        [r, h] => Ok((*r, *h)),
        other => Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: other.len(),
        })),
    }
}

fn check_eps(eps: f32, name: &str) -> Result<(), BackendError> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name}: eps must be finite and non-negative, got {eps}"
        )))
    }
}

/// view `[offset, offset + n)` が裏のバッファの論理長に収まること（`checked_add`）。
fn check_view(name: &str, what: &str, v: &ViewSpec<'_>, n: usize) -> Result<(), BackendError> {
    let end = v
        .offset
        .checked_add(n)
        .ok_or_else(|| invalid(format!("{name}: {what} view range overflows")))?;
    if end > v.buf_len {
        return Err(invalid(format!(
            "{name}: {what} view range [{}, {end}) exceeds backing buffer length {}",
            v.offset, v.buf_len
        )));
    }
    Ok(())
}

/// Metal カーネルの上限（常駐経路にホストフォールバックはないため `Unsupported`）。
fn check_metal_limits(
    name: &str,
    rows: usize,
    hidden: usize,
    numel: usize,
) -> Result<(), BackendError> {
    row_kernel::validate_row_kernel_launch(rows, hidden, numel, None, None)
        .map_err(|e| BackendError::Unsupported(format!("{name}: {e}")))?;
    if hidden > LN_DEVICE_MAX_HIDDEN_EXACT_F32 {
        return Err(BackendError::Unsupported(format!(
            "{name}: hidden={hidden} exceeds the exact f32 integer range (2^24)"
        )));
    }
    Ok(())
}

fn checked_numel(rows: usize, hidden: usize) -> Result<usize, BackendError> {
    rows.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))
}

/// forward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。
pub fn plan_layer_norm_forward_device(
    x: ViewSpec<'_>,
    w: Option<ViewSpec<'_>>,
    b: Option<ViewSpec<'_>>,
    eps: f32,
) -> Result<LnForwardPlan, BackendError> {
    const NAME: &str = "layer_norm_forward_device_tracked";
    let (rows, hidden) = rows_hidden(x.shape)?;
    check_eps(eps, NAME)?;
    for p in [w.as_ref(), b.as_ref()].into_iter().flatten() {
        if p.shape != [hidden] {
            return Err(shape_mismatch(p.shape, &[hidden]));
        }
    }
    let numel = checked_numel(rows, hidden)?;
    check_metal_limits(NAME, rows, hidden, numel)?;
    check_view(NAME, "input", &x, numel)?;
    if let Some(p) = w.as_ref() {
        check_view(NAME, "weight", p, hidden)?;
    }
    if let Some(p) = b.as_ref() {
        check_view(NAME, "bias", p, hidden)?;
    }
    Ok(LnForwardPlan {
        rows,
        hidden,
        numel,
        out_shape: vec![rows, hidden],
        x_off: x.offset,
        w_off: w.map(|p| p.offset),
        b_off: b.map(|p| p.offset),
    })
}

/// 格納 `[hidden, rows]` を行優先 `[rows, hidden]` へ写す im2col の dims を導出する
/// （`rows > 0 && hidden > 0` のとき）。
pub fn transpose_plan(rows: usize, hidden: usize) -> Result<TransposePlan, BackendError> {
    const NAME: &str = "layer_norm_backward_device_tracked";
    let numel = checked_numel(rows, hidden)?;
    let in_shape = [1usize, 1, hidden, rows];
    let col_shape = [1usize, 1, rows, hidden];
    let params = Conv2dParams::new([1, rows], [1, 1], [0, 0], [1, 1], 1)?;
    let dims = im2col_model::derive_im2col_dims(&in_shape, &col_shape, &params, numel)
        .map_err(|e| BackendError::Unsupported(format!("{NAME}: transpose plan: {e}")))?;
    Ok(TransposePlan { dims, numel })
}

/// 転置計画のホスト参照: im2col の逐語モデルで格納 `[hidden, rows]` から行優先 `[rows, hidden]` を作る。
/// CPU 部品の転置ループと一致することを単体テストで固定する（GPU の挙動の検証ではない）。
pub fn transpose_via_im2col_model(
    stored: &[f32],
    rows: usize,
    hidden: usize,
) -> Result<Vec<f32>, BackendError> {
    let plan = transpose_plan(rows, hidden)?;
    im2col_model::im2col_model(stored, &plan.dims)
        .map_err(|e| BackendError::InvalidArgument(format!("transpose_via_im2col_model: {e}")))
}

/// backward の検査と計画の導出（最初の確保・encode より前に呼ぶ）。`grad_len` は `grad` の論理長。
#[allow(clippy::too_many_arguments)] // 部品の契約（x・w・g・layout・eps・grad・offset 2 つ）を 1 か所に保つ。
pub fn plan_layer_norm_backward_device(
    x: ViewSpec<'_>,
    w: Option<ViewSpec<'_>>,
    g: ViewSpec<'_>,
    g_layout: DeviceMatrixLayout,
    eps: f32,
    grad_len: usize,
    dw_offset: Option<usize>,
    db_offset: Option<usize>,
) -> Result<LnBackwardPlan, BackendError> {
    const NAME: &str = "layer_norm_backward_device_tracked";
    let (rows, hidden) = rows_hidden(x.shape)?;
    check_eps(eps, NAME)?;
    if g.shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: g.shape.len(),
        }));
    }
    let (g_logical, transposed) = match g_layout {
        DeviceMatrixLayout::RowMajor => ([g.shape[0], g.shape[1]], false),
        DeviceMatrixLayout::Transposed => ([g.shape[1], g.shape[0]], true),
        _ => {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: unsupported layout {g_layout:?}"
            )));
        }
    };
    if g_logical != [rows, hidden] {
        return Err(shape_mismatch(&g_logical, &[rows, hidden]));
    }
    if let Some(p) = w.as_ref()
        && p.shape != [hidden]
    {
        return Err(shape_mismatch(p.shape, &[hidden]));
    }
    if w.is_some() != dw_offset.is_some() {
        return Err(invalid(format!(
            "{NAME}: dw_offset must be Some exactly when weight is Some"
        )));
    }
    let numel = checked_numel(rows, hidden)?;
    // grad の範囲（overflow・範囲外・dγ と dβ の重なり）。
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
    for off in [dw_offset, db_offset].into_iter().flatten() {
        let end = off
            .checked_add(hidden)
            .ok_or_else(|| invalid(format!("{NAME}: grad offset + hidden overflowed usize")))?;
        if end > grad_len {
            return Err(invalid(format!(
                "{NAME}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_len})"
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
            "{NAME}: dw and db ranges overlap in the gradient buffer"
        )));
    }
    check_metal_limits(NAME, rows, hidden, numel)?;
    check_view(NAME, "input", &x, numel)?;
    if let Some(p) = w.as_ref() {
        check_view(NAME, "weight", p, hidden)?;
    }
    check_view(NAME, "g", &g, numel)?;
    let transpose = if transposed && numel > 0 {
        // im2col は入力全体（offset 0・論理長 == numel）を要求する。チェーンの `g_view` は常に満たす。
        if g.offset != 0 || g.buf_len != numel {
            return Err(invalid(format!(
                "{NAME}: Transposed g must cover its whole buffer (offset 0, length {numel}); got offset {} and buffer length {}",
                g.offset, g.buf_len
            )));
        }
        Some(transpose_plan(rows, hidden)?)
    } else {
        None
    };
    Ok(LnBackwardPlan {
        rows,
        hidden,
        numel,
        out_shape: vec![rows, hidden],
        x_off: x.offset,
        w_off: w.map(|p| p.offset),
        g_off: g.offset,
        dw_off: dw_offset,
        db_off: db_offset,
        transpose,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v<'a>(shape: &'a [usize], offset: usize, buf_len: usize) -> ViewSpec<'a> {
        ViewSpec {
            shape,
            offset,
            buf_len,
        }
    }

    #[test]
    fn forward_plan_basic_and_offsets() {
        let p = plan_layer_norm_forward_device(
            v(&[4, 7], 3, 40),
            Some(v(&[7], 10, 30)),
            Some(v(&[7], 17, 30)),
            1e-5,
        )
        .unwrap();
        assert_eq!((p.rows, p.hidden, p.numel), (4, 7, 28));
        assert_eq!((p.x_off, p.w_off, p.b_off), (3, Some(10), Some(17)));
        assert_eq!(p.out_shape, vec![4, 7]);
    }

    #[test]
    fn forward_rejects_in_cpu_order() {
        // rank
        let e = plan_layer_norm_forward_device(v(&[4], 0, 4), None, None, 1e-5).unwrap_err();
        assert!(matches!(
            e,
            BackendError::ShapeMismatch(ShapeError::RankMismatch { .. })
        ));
        // eps
        for eps in [f32::NAN, f32::INFINITY, -1.0] {
            let e = plan_layer_norm_forward_device(v(&[2, 3], 0, 6), None, None, eps).unwrap_err();
            assert!(matches!(e, BackendError::InvalidArgument(_)));
        }
        // weight shape
        let e = plan_layer_norm_forward_device(v(&[2, 3], 0, 6), Some(v(&[4], 0, 4)), None, 0.0)
            .unwrap_err();
        assert!(matches!(
            e,
            BackendError::ShapeMismatch(ShapeError::ShapeMismatch { .. })
        ));
        // numel overflow
        let e =
            plan_layer_norm_forward_device(v(&[usize::MAX, 2], 0, 0), None, None, 0.0).unwrap_err();
        assert!(matches!(
            e,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn forward_rejects_view_overrun_before_anything_else() {
        let e = plan_layer_norm_forward_device(v(&[2, 3], 1, 6), None, None, 0.0).unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        let e = plan_layer_norm_forward_device(v(&[2, 3], 0, 6), Some(v(&[3], 5, 7)), None, 0.0)
            .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        let e = plan_layer_norm_forward_device(
            v(&[2, 3], 0, 6),
            None,
            Some(v(&[3], usize::MAX, 7)),
            0.0,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
    }

    #[test]
    fn metal_limits_are_unsupported_not_invalid() {
        let big = LN_DEVICE_MAX_HIDDEN_EXACT_F32 + 1;
        let e = check_metal_limits("t", 1, big, big).unwrap_err();
        assert!(matches!(e, BackendError::Unsupported(_)));
        assert!(check_metal_limits("t", 1, LN_DEVICE_MAX_HIDDEN_EXACT_F32, 1 << 24).is_ok());
        let e = check_metal_limits("t", (i32::MAX as usize) + 1, 1, (i32::MAX as usize) + 1)
            .unwrap_err();
        assert!(matches!(e, BackendError::Unsupported(_)));
    }

    #[test]
    fn forward_empty_numel_is_planned_not_rejected() {
        let p = plan_layer_norm_forward_device(v(&[0, 5], 0, 0), None, None, 0.0).unwrap();
        assert_eq!(p.numel, 0);
        let p = plan_layer_norm_forward_device(v(&[3, 0], 0, 0), None, None, 0.0).unwrap();
        assert_eq!(p.numel, 0);
    }

    fn bw(
        rows: usize,
        hidden: usize,
        layout: DeviceMatrixLayout,
        w: bool,
        grad_len: usize,
        dw: Option<usize>,
        db: Option<usize>,
    ) -> Result<LnBackwardPlan, BackendError> {
        let xs = [rows, hidden];
        let gs: [usize; 2] = match layout {
            DeviceMatrixLayout::Transposed => [hidden, rows],
            _ => [rows, hidden],
        };
        let ws = [hidden];
        let n = rows * hidden;
        plan_layer_norm_backward_device(
            v(&xs, 0, n),
            w.then(|| v(&ws, 0, hidden)),
            v(&gs, 0, n),
            layout,
            1e-5,
            grad_len,
            dw,
            db,
        )
    }

    #[test]
    fn backward_plan_row_major_and_transposed() {
        let p = bw(
            4,
            7,
            DeviceMatrixLayout::RowMajor,
            true,
            100,
            Some(5),
            Some(20),
        )
        .unwrap();
        assert!(p.transpose.is_none());
        assert_eq!((p.dw_off, p.db_off), (Some(5), Some(20)));
        let p = bw(
            4,
            7,
            DeviceMatrixLayout::Transposed,
            true,
            100,
            Some(5),
            Some(20),
        )
        .unwrap();
        let t = p.transpose.expect("transposed g needs a transpose plan");
        assert_eq!(t.numel, 28);
    }

    #[test]
    fn backward_rejects_bad_grad_ranges_and_overlap() {
        // dw と db の重なり
        let e = bw(
            2,
            8,
            DeviceMatrixLayout::RowMajor,
            true,
            100,
            Some(0),
            Some(7),
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        // 隣接は可
        assert!(
            bw(
                2,
                8,
                DeviceMatrixLayout::RowMajor,
                true,
                100,
                Some(0),
                Some(8)
            )
            .is_ok()
        );
        // 範囲外・overflow
        let e = bw(
            2,
            8,
            DeviceMatrixLayout::RowMajor,
            true,
            15,
            Some(0),
            Some(8),
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        let e = bw(
            2,
            8,
            DeviceMatrixLayout::RowMajor,
            true,
            100,
            Some(usize::MAX),
            None,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
    }

    #[test]
    fn backward_weight_and_dw_offset_must_agree() {
        let e = bw(2, 3, DeviceMatrixLayout::RowMajor, true, 100, None, Some(0)).unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        let e = bw(
            2,
            3,
            DeviceMatrixLayout::RowMajor,
            false,
            100,
            Some(0),
            None,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        // bias のみ（weight なし）は可。
        assert!(
            bw(
                2,
                3,
                DeviceMatrixLayout::RowMajor,
                false,
                100,
                None,
                Some(0)
            )
            .is_ok()
        );
        // どちらも不要なら grad に触れない。
        assert!(bw(2, 3, DeviceMatrixLayout::RowMajor, false, 0, None, None).is_ok());
    }

    #[test]
    fn backward_rejects_g_logical_mismatch_and_transposed_offset() {
        let xs = [2usize, 3];
        let gs = [2usize, 3]; // Transposed なら論理 [3, 2] で不一致
        let e = plan_layer_norm_backward_device(
            v(&xs, 0, 6),
            None,
            v(&gs, 0, 6),
            DeviceMatrixLayout::Transposed,
            1e-5,
            0,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::ShapeMismatch(_)));
        // Transposed で offset != 0 は im2col の前提（バッファ全体）を満たさず拒否。
        let gs = [3usize, 2];
        let e = plan_layer_norm_backward_device(
            v(&xs, 0, 6),
            None,
            v(&gs, 2, 8),
            DeviceMatrixLayout::Transposed,
            1e-5,
            0,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        // 論理長がバッファ全体と異なる場合も拒否。
        let e = plan_layer_norm_backward_device(
            v(&xs, 0, 6),
            None,
            v(&gs, 0, 9),
            DeviceMatrixLayout::Transposed,
            1e-5,
            0,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        // RowMajor なら offset 付き view は可。
        let gs = [2usize, 3];
        assert!(
            plan_layer_norm_backward_device(
                v(&xs, 0, 6),
                None,
                v(&gs, 2, 8),
                DeviceMatrixLayout::RowMajor,
                1e-5,
                0,
                None,
                None,
            )
            .is_ok()
        );
    }

    #[test]
    fn backward_rows_zero_plans_without_transpose() {
        let p = bw(
            0,
            5,
            DeviceMatrixLayout::Transposed,
            true,
            20,
            Some(0),
            Some(5),
        )
        .unwrap();
        assert_eq!(p.numel, 0);
        assert!(p.transpose.is_none());
    }

    /// 転置の写像（im2col の流用）が CPU 部品の転置ループ
    /// （`v[i * hidden + j] = gs[j * rows + i]`）と一致する。非正方・rows 1・hidden 1・hidden > 32。
    #[test]
    fn transpose_via_im2col_matches_cpu_loop() {
        for &(rows, hidden) in &[
            (1usize, 1usize),
            (1, 7),
            (7, 1),
            (4, 7),
            (6, 33),
            (33, 6),
            (5, 70),
            (8, 8),
        ] {
            let stored: Vec<f32> = (0..rows * hidden).map(|i| i as f32 * 0.5 - 3.0).collect();
            let mut expect = vec![0.0f32; rows * hidden];
            for i in 0..rows {
                for j in 0..hidden {
                    expect[i * hidden + j] = stored[j * rows + i];
                }
            }
            let got = transpose_via_im2col_model(&stored, rows, hidden).unwrap();
            assert_eq!(got.len(), expect.len());
            for (a, b) in got.iter().zip(&expect) {
                assert_eq!(a.to_bits(), b.to_bits(), "rows={rows} hidden={hidden}");
            }
        }
    }

    #[test]
    fn transpose_preserves_nan_and_inf_bits() {
        let stored = [
            f32::NAN,
            f32::INFINITY,
            -0.0,
            f32::NEG_INFINITY,
            1e30,
            -1e-30,
        ];
        let got = transpose_via_im2col_model(&stored, 3, 2).unwrap();
        // 格納 [2, 3] → 行優先 [3, 2]
        let expect = [
            stored[0], stored[3], stored[1], stored[4], stored[2], stored[5],
        ];
        for (a, b) in got.iter().zip(&expect) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
