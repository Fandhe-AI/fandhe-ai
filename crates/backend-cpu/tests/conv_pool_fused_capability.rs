//! 融合順伝播の形の問い合わせ（`supports_conv1d_relu_add_max_forward`）が、順伝播の形由来の
//! `Unsupported`／`ShapeMismatch` と食い違わないことを形の表で確かめる。

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Tensor};

struct Row {
    x: [usize; 3],
    w: [usize; 3],
    bias: Option<usize>,
    mask: [usize; 3],
    pad: usize,
}

fn zeros(shape: &[usize]) -> Tensor<f32> {
    Tensor::new(vec![0.0; shape.iter().product()], shape).unwrap()
}

#[test]
fn query_agrees_with_forward_rejection() {
    let ops = CpuBackendOps::new();
    #[rustfmt::skip]
    let rows = [
        // 対応する形（C3 に近い形・mask の o 軸が 1／o・bias なし）。
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: Some(16), mask: [4, 1, 20], pad: 1 },
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: None, mask: [4, 16, 20], pad: 1 },
        Row { x: [2, 3, 5], w: [1, 3, 5], bias: Some(1), mask: [2, 1, 1], pad: 0 },
        // N < 2（Unsupported）。
        Row { x: [1, 8, 20], w: [16, 8, 3], bias: None, mask: [1, 1, 20], pad: 1 },
        // C 不一致・t_out < 1・bias の形・mask の形（ShapeMismatch）。
        Row { x: [4, 8, 20], w: [16, 7, 3], bias: None, mask: [4, 1, 20], pad: 1 },
        Row { x: [4, 8, 2], w: [16, 8, 5], bias: None, mask: [4, 1, 1], pad: 0 },
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: Some(15), mask: [4, 1, 20], pad: 1 },
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: None, mask: [4, 1, 19], pad: 1 },
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: None, mask: [4, 2, 20], pad: 1 },
        Row { x: [4, 8, 20], w: [16, 8, 3], bias: None, mask: [3, 1, 20], pad: 1 },
    ];
    for (i, r) in rows.iter().enumerate() {
        let b_shape = r.bias.map(|o| [o]);
        let asked = ops.supports_conv1d_relu_add_max_forward(
            &r.x,
            &r.w,
            b_shape.as_ref().map(|s| s.as_slice()),
            &r.mask,
            r.pad,
        );
        let (x, w, m) = (zeros(&r.x), zeros(&r.w), zeros(&r.mask));
        let b = b_shape.map(|s| zeros(&s));
        let rejected = matches!(
            ops.conv1d_relu_add_max_forward(&x, &w, b.as_ref(), &m, r.pad),
            Err(BackendError::Unsupported(_) | BackendError::ShapeMismatch(_))
        );
        assert_eq!(asked, !rejected, "row {i}");
    }
}

#[test]
fn query_is_false_when_shape_arithmetic_overflows() {
    let ops = CpuBackendOps::new();
    assert!(!ops.supports_conv1d_relu_add_max_forward(
        &[2, 1, 4],
        &[1, 1, 2],
        None,
        &[2, 1, 1],
        usize::MAX
    ));
    assert!(!ops.supports_conv1d_relu_add_max_forward(
        &[2, usize::MAX, 4],
        &[1, usize::MAX, 2],
        None,
        &[2, 1, 3],
        0
    ));
}
