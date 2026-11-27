//! `CpuBackendOps::conv2d_forward_device_tracked`／`_into_tracked` の受け入れ基準対応テスト
//! （イシュー #4380。決定記録 `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! 比較先は同じ CPU のホスト経路（Tape の `conv2d_with_fallback` と同じ合成:
//! `im2col` → `gemm_batched` → `[1, Cout, 1, 1]` へ reshape した bias の `add` →（Relu）`relu`）。
//! 数式が同一のため REQ-2 統一複合判定ではなく `to_bits()` の bit 完全一致で比べる
//! （NaN はクラス一致）。tolerance・baseline は変えない。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, Conv2dParams, DispatchFailureCell, Tensor,
    conv2d_out_shape, im2col_out_shape,
};

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

/// ホスト経路の参照（`conv2d_with_fallback` の合成を `CpuBackendOps` の関数で再現）。
fn reference(
    ops: &CpuBackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    p: &Conv2dParams,
    act: Activation,
) -> Tensor<f32> {
    let out_shape = conv2d_out_shape(x.shape(), w.shape(), p).unwrap();
    let ims = im2col_out_shape(x.shape(), p).unwrap();
    let col = ops.im2col(x, p).unwrap();
    let (g, kg, cout) = (ims[1], ims[2], w.shape()[0]);
    let w_mat = w.contiguous().reshape(&[g, cout / g, kg]).unwrap();
    let mut y = ops
        .gemm_batched(&w_mat, &col)
        .unwrap()
        .reshape(&out_shape)
        .unwrap();
    if let Some(b) = bias {
        let br = b.contiguous().reshape(&[1, cout, 1, 1]).unwrap();
        y = ops.add(&y, &br).unwrap();
    }
    if act == Activation::Relu {
        y = ops.relu(&y).unwrap();
    }
    y
}

fn assert_bits_eq(a: &Tensor<f32>, b: &Tensor<f32>, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}");
    let (a, b) = (a.contiguous(), b.contiguous());
    for (i, (x, y)) in a
        .as_slice()
        .unwrap()
        .iter()
        .zip(b.as_slice().unwrap())
        .enumerate()
    {
        let same = if x.is_nan() || y.is_nan() {
            x.is_nan() && y.is_nan()
        } else {
            x.to_bits() == y.to_bits()
        };
        assert!(same, "{ctx}: index {i}: {x} vs {y}");
    }
}

struct Case {
    n: usize,
    cin: usize,
    h: usize,
    w: usize,
    cout: usize,
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { n: 1, cin: 1, h: 5, w: 5, cout: 1, k: [3, 3], stride: [1, 1], pad: [0, 0], dil: [1, 1], groups: 1 },
    Case { n: 2, cin: 3, h: 9, w: 7, cout: 5, k: [3, 2], stride: [2, 1], pad: [1, 2], dil: [1, 2], groups: 1 },
    Case { n: 3, cin: 4, h: 8, w: 11, cout: 6, k: [2, 3], stride: [1, 3], pad: [2, 0], dil: [2, 1], groups: 2 },
    Case { n: 1, cin: 4, h: 6, w: 6, cout: 4, k: [3, 3], stride: [1, 1], pad: [1, 1], dil: [1, 1], groups: 4 },
    Case { n: 2, cin: 2, h: 13, w: 10, cout: 7, k: [5, 4], stride: [3, 2], pad: [2, 1], dil: [1, 1], groups: 1 },
];

fn build(c: &Case) -> (Tensor<f32>, Tensor<f32>, Tensor<f32>, Conv2dParams) {
    let p = Conv2dParams::new(c.k, c.stride, c.pad, c.dil, c.groups).unwrap();
    let x = Tensor::new(
        rand_vec(11 + c.h as u64, c.n * c.cin * c.h * c.w),
        &[c.n, c.cin, c.h, c.w],
    )
    .unwrap();
    let wl = c.cout * (c.cin / c.groups) * c.k[0] * c.k[1];
    let w = Tensor::new(
        rand_vec(23 + c.cout as u64, wl),
        &[c.cout, c.cin / c.groups, c.k[0], c.k[1]],
    )
    .unwrap();
    let b = Tensor::new(rand_vec(37 + c.cout as u64, c.cout), &[c.cout]).unwrap();
    (x, w, b, p)
}

#[test]
fn conv2d_forward_device_matches_host_path_bitwise() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for (ci, c) in CASES.iter().enumerate() {
        let (x, w, b, p) = build(c);
        for has_bias in [false, true] {
            for act in [Activation::None, Activation::Relu] {
                let ctx = format!("case={ci} bias={has_bias} act={act:?}");
                let bias = has_bias.then_some(&b);
                let expected = reference(&ops, &x, &w, bias, &p, act);
                let x_dev = mem.upload(&x).unwrap();
                let w_dev = mem.upload(&w).unwrap();
                let b_dev = mem.upload(&b).unwrap();
                let wv = DeviceBufferView::new(&w_dev, 0, w.shape()).unwrap();
                let bv = has_bias.then(|| DeviceBufferView::new(&b_dev, 0, b.shape()).unwrap());

                let y = ops
                    .conv2d_forward_device_tracked(&x_dev, wv, bv, &p, act, &token)
                    .unwrap();
                assert_bits_eq(&mem.download(&y).unwrap(), &expected, &ctx);
            }
        }
    }
}

/// NaN・inf・±0・非正規化数と padding 位置の取り違えを bit で検出する。
#[test]
fn conv2d_forward_device_special_values_match() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[1];
    let (x, w, b, p) = build(c);
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e-40];
    let mut xs = x.contiguous().as_slice().unwrap().to_vec();
    let mut ws = w.contiguous().as_slice().unwrap().to_vec();
    for (i, s) in specials.iter().enumerate() {
        xs[i * 7] = *s;
        ws[i * 5 + 1] = *s;
    }
    // 先頭の weight を inf にして padding タップとの積（0 × inf）の扱いも通す。
    ws[0] = f32::INFINITY;
    let x = Tensor::new(xs, x.shape()).unwrap();
    let w = Tensor::new(ws, w.shape()).unwrap();
    for act in [Activation::None, Activation::Relu] {
        let expected = reference(&ops, &x, &w, Some(&b), &p, act);
        let (xd, wd, bd) = (
            mem.upload(&x).unwrap(),
            mem.upload(&w).unwrap(),
            mem.upload(&b).unwrap(),
        );
        let y = ops
            .conv2d_forward_device_tracked(
                &xd,
                DeviceBufferView::new(&wd, 0, w.shape()).unwrap(),
                Some(DeviceBufferView::new(&bd, 0, b.shape()).unwrap()),
                &p,
                act,
                &token,
            )
            .unwrap();
        assert_bits_eq(&mem.download(&y).unwrap(), &expected, &format!("{act:?}"));
    }
}

#[test]
fn conv2d_forward_device_rejects_bad_inputs_with_typed_errors() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[0];
    let (x, w, _b, p) = build(c);
    let (xd, wd) = (mem.upload(&x).unwrap(), mem.upload(&w).unwrap());
    let wv = || DeviceBufferView::new(&wd, 0, w.shape()).unwrap();

    // 未対応 act は Unsupported。
    let r = ops.conv2d_forward_device_tracked(&xd, wv(), None, &p, Activation::Sigmoid, &token);
    assert!(matches!(r, Err(BackendError::Unsupported(_))));

    // kernel_size と weight の形状の不一致。
    let p2 = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let r = ops.conv2d_forward_device_tracked(&xd, wv(), None, &p2, Activation::None, &token);
    assert!(r.is_err());

    // rank 3 の入力。
    let x3 = mem
        .upload(&Tensor::new(vec![0.0; 25], &[1, 5, 5]).unwrap())
        .unwrap();
    let r = ops.conv2d_forward_device_tracked(&x3, wv(), None, &p, Activation::None, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));

    // bias の形状違い。
    let b2 = mem
        .upload(&Tensor::new(vec![0.0; 3], &[3]).unwrap())
        .unwrap();
    let r = ops.conv2d_forward_device_tracked(
        &xd,
        wv(),
        Some(DeviceBufferView::new(&b2, 0, &[3]).unwrap()),
        &p,
        Activation::None,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
}
