//! `fandhe_ai_autodiff::conv_backward_resident::conv2d_backward_resident_unchecked`（tape の
//! `Op::Conv2d` VJP を常駐 backward 部品へ回す経路。設計
//! `docs/metal-conv-backward-tape-resident-design.md` §4）の CPU 検証。
//!
//! 比較先は同じ CPU の Tape（従来合成。CPU は能力ゲート `false`）。`to_bits()` 完全一致（NaN はクラス一致）。
//! tolerance は変えない。ゲート・フォールバックの契約も併せて確かめる。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_backward_resident::conv2d_backward_resident_unchecked;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor, conv2d_out_shape};

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
    }
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

#[derive(Clone, Copy)]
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
    // conv1d 形（H = 1）。
    Case { n: 1, cin: 2, h: 1, w: 32, cout: 4, k: [1, 3], stride: [1, 1], pad: [0, 1], dil: [1, 1], groups: 1 },
    Case { n: 4, cin: 2, h: 1, w: 40, cout: 3, k: [1, 5], stride: [1, 2], pad: [0, 2], dil: [1, 1], groups: 1 },
    Case { n: 3, cin: 2, h: 1, w: 40, cout: 3, k: [1, 7], stride: [1, 1], pad: [0, 3], dil: [1, 1], groups: 1 },
];

impl Case {
    fn params(&self) -> Conv2dParams {
        Conv2dParams::new(self.k, self.stride, self.pad, self.dil, self.groups).unwrap()
    }
    fn x_shape(&self) -> Vec<usize> {
        vec![self.n, self.cin, self.h, self.w]
    }
    fn w_shape(&self) -> Vec<usize> {
        vec![self.cout, self.cin / self.groups, self.k[0], self.k[1]]
    }
    fn g_shape(&self) -> Vec<usize> {
        conv2d_out_shape(&self.x_shape(), &self.w_shape(), &self.params()).unwrap()
    }
}

type Grads = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

fn tape_backward(c: &Case, x: &[f32], w: &[f32], g: &[f32], bias: Option<&[f32]>) -> Grads {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &c.x_shape()).unwrap());
    let wv = tape.var(&Tensor::new(w.to_vec(), &c.w_shape()).unwrap());
    let bv = bias.map(|b| tape.var(&Tensor::new(b.to_vec(), &[c.cout]).unwrap()));
    let y = xv
        .conv2d(&wv, bv.as_ref(), c.stride, c.pad, c.dil, c.groups)
        .unwrap();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &c.g_shape()).unwrap());
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| {
        grads
            .get(v)
            .unwrap()
            .map(|t| t.contiguous().as_slice().unwrap().to_vec())
    };
    (
        get(&xv).unwrap(),
        get(&wv).unwrap(),
        bv.as_ref().and_then(get),
    )
}

fn resident(c: &Case, x: &[f32], w: &[f32], g: &[f32], has_bias: bool) -> Grads {
    let ops = CpuBackendOps::new();
    let (xt, wt, gt) = (
        Tensor::new(x.to_vec(), &c.x_shape()).unwrap(),
        Tensor::new(w.to_vec(), &c.w_shape()).unwrap(),
        Tensor::new(g.to_vec(), &c.g_shape()).unwrap(),
    );
    let (dx, dw, db) =
        conv2d_backward_resident_unchecked(&ops, &xt, &wt, &gt, &c.params(), has_bias)
            .unwrap()
            .expect("CPU は常駐 backward 部品を持つ");
    let v = |t: &Tensor<f32>| t.contiguous().as_slice().unwrap().to_vec();
    (v(&dx), v(&dw), db.as_ref().map(v))
}

fn check(ci: usize, c: &Case, x: &[f32], w: &[f32], g: &[f32], has_bias: bool, tag: &str) {
    let b = fill(41 + c.cout as u64, c.cout);
    let (rdx, rdw, rdb) = tape_backward(c, x, w, g, has_bias.then_some(&b[..]));
    let (pdx, pdw, pdb) = resident(c, x, w, g, has_bias);
    let ctx = format!("case={ci} bias={has_bias} {tag}");
    assert_bits(&pdx, &rdx, &format!("{ctx} dX"));
    assert_bits(&pdw, &rdw, &format!("{ctx} dW"));
    match (pdb, rdb) {
        (Some(a), Some(b)) => assert_bits(&a, &b, &format!("{ctx} db")),
        (None, None) => {}
        _ => panic!("{ctx}: db presence mismatch"),
    }
}

#[test]
fn resident_matches_tape_bit_exact() {
    for (ci, c) in CASES.iter().enumerate() {
        let x = fill(11 + ci as u64, c.x_shape().iter().product());
        let w = fill(23 + ci as u64, c.w_shape().iter().product());
        let g = fill(31 + ci as u64, c.g_shape().iter().product());
        for has_bias in [false, true] {
            check(ci, c, &x, &w, &g, has_bias, "random");
        }
    }
}

#[test]
fn resident_matches_tape_with_special_values() {
    let c = &CASES[1];
    let x = fill(5, c.x_shape().iter().product());
    let mut w = fill(6, c.w_shape().iter().product());
    let mut g = fill(7, c.g_shape().iter().product());
    w[0] = -0.0;
    w[1] = f32::NAN;
    g[2] = -0.0;
    g[5] = f32::NAN;
    for has_bias in [false, true] {
        check(1, c, &x, &w, &g, has_bias, "special");
    }
}

#[test]
fn cpu_gate_is_off_and_unsupported_inputs_fall_back() {
    let ops = CpuBackendOps::new();
    assert!(!ops.conv2d_backward_prefers_resident());
    let c = &CASES[0];
    let p = c.params();
    let run = |x: &Tensor<f32>, w: &Tensor<f32>, g: &Tensor<f32>| {
        conv2d_backward_resident_unchecked(&ops, x, w, g, &p, false).unwrap()
    };
    // 空入力・rank 不一致・shape 不整合は encode 前に Ok(None)。
    let w = Tensor::new(fill(1, 9), &c.w_shape()).unwrap();
    let empty = Tensor::new(vec![], &[0, 1, 5, 5]).unwrap();
    let empty_g = Tensor::new(vec![], &[0, 1, 3, 3]).unwrap();
    assert!(run(&empty, &w, &empty_g).is_none());
    let x = Tensor::new(fill(2, 25), &c.x_shape()).unwrap();
    let bad_g = Tensor::new(fill(3, 4), &[1, 1, 2, 2]).unwrap();
    assert!(run(&x, &w, &bad_g).is_none());
    let rank3 = Tensor::new(fill(4, 9), &[1, 3, 3]).unwrap();
    assert!(run(&x, &w, &rank3).is_none());
}

#[test]
fn resident_dw_db_share_one_readback_without_copy() {
    let c = &CASES[1];
    let x = Tensor::new(fill(1, c.x_shape().iter().product()), &c.x_shape()).unwrap();
    let w = Tensor::new(fill(2, c.w_shape().iter().product()), &c.w_shape()).unwrap();
    let g = Tensor::new(fill(3, c.g_shape().iter().product()), &c.g_shape()).unwrap();
    let ops = CpuBackendOps::new();
    let (_, dw, db) = conv2d_backward_resident_unchecked(&ops, &x, &w, &g, &c.params(), true)
        .unwrap()
        .unwrap();
    let db = db.expect("bias あり");
    assert_eq!(dw.shape(), &c.w_shape()[..]);
    assert_eq!(db.shape(), &[c.cout][..]);
    let dw_ptr = dw.as_slice().unwrap().as_ptr();
    let db_ptr = db.as_slice().unwrap().as_ptr();
    assert_eq!(
        dw_ptr.wrapping_add(dw.numel()),
        db_ptr,
        "同一バッファの連続領域"
    );

    let (_, dw2, db2) = conv2d_backward_resident_unchecked(&ops, &x, &w, &g, &c.params(), false)
        .unwrap()
        .unwrap();
    assert!(db2.is_none());
    assert_bits(
        dw2.as_slice().unwrap(),
        dw.as_slice().unwrap(),
        "dW bias 有無",
    );
}

use fandhe_ai_tensor_core::{
    BackendError, Device, DeviceBuffer, DeviceBufferView, DispatchFailureCell, MemoryOps,
};

/// `upload` の回数だけを数える `BackendOps` ラッパー（他は CPU へ委譲）。
struct CountingOps {
    inner: CpuBackendOps,
    uploads: std::cell::Cell<usize>,
}

impl MemoryOps for CountingOps {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.alloc_zeroed(shape)
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        self.uploads.set(self.uploads.get() + 1);
        self.inner.upload(t)
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.download(b)
    }
}

macro_rules! delegate_unary {
    ($($name:ident),*) => {$(
        fn $name(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
            self.inner.$name(a)
        }
    )*};
}

impl BackendOps for CountingOps {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    delegate_unary!(relu, exp, tanh);
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.max(a, dim)
    }
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        Some(self)
    }
    fn conv2d_backward_weight_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .conv2d_backward_weight_device_tracked(input, g, params, grad, offsets, token)
    }
    fn conv2d_backward_input_device_tracked(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner
            .conv2d_backward_input_device_tracked(weight, g, input_shape, params, token)
    }
}

/// 入力・重み・上流は毎回 upload へ戻り（呼び出しをまたぐ持ち越しが無い）、
/// 値を差し替えれば出力が追従する（古い値の再利用がない）。
#[test]
fn resident_uploads_every_operand_each_call_and_tracks_replaced_values() {
    let c = &CASES[1];
    let mk = |seed: u64, shape: &[usize]| {
        Tensor::new(fill(seed, shape.iter().product()), shape).unwrap()
    };
    let ops = CountingOps {
        inner: CpuBackendOps::new(),
        uploads: std::cell::Cell::new(0),
    };
    let g = mk(3, &c.g_shape());
    let run = |x: &Tensor<f32>, w: &Tensor<f32>| {
        let before = ops.uploads.get();
        let (dx, dw, _) = conv2d_backward_resident_unchecked(&ops, x, w, &g, &c.params(), false)
            .unwrap()
            .unwrap();
        assert_eq!(ops.uploads.get() - before, 3, "入力・重み・上流の 3 本");
        (
            dx.contiguous().as_slice().unwrap().to_vec(),
            dw.contiguous().as_slice().unwrap().to_vec(),
        )
    };
    let (x1, w1) = (mk(1, &c.x_shape()), mk(2, &c.w_shape()));
    let (dx_a, dw_a) = run(&x1, &w1);
    let (dx_b, dw_b) = run(&x1, &w1);
    assert_bits(&dx_a, &dx_b, "同一 Tensor の再実行 dX");
    assert_bits(&dw_a, &dw_b, "同一 Tensor の再実行 dW");

    let (x2, w2) = (mk(11, &c.x_shape()), mk(12, &c.w_shape()));
    let (dx_c, dw_c) = run(&x2, &w2);
    let (rdx, rdw, _) = tape_backward(
        c,
        x2.as_slice().unwrap(),
        w2.as_slice().unwrap(),
        g.as_slice().unwrap(),
        None,
    );
    assert_bits(&dx_c, &rdx, "差し替え後 dX");
    assert_bits(&dw_c, &rdw, "差し替え後 dW");
    assert!(
        dx_c.iter()
            .zip(&dx_a)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "値が変われば出力も変わる"
    );
}
