//! `fandhe_ai_autodiff::conv_forward_resident::conv2d_forward_resident_unchecked`（tape の
//! `Var::conv2d` 順伝播を常駐 forward 部品へ回す経路。設計
//! `docs/metal-conv-backward-tape-resident-design.md` §9）の CPU 検証。
//!
//! 比較先は同じ CPU の Tape（従来合成。CPU は能力ゲート `false`）。`to_bits()` 完全一致（NaN はクラス一致）。
//! tolerance は変えない。ゲートの結線・フォールバックの契約も併せて確かめる。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_forward_resident::conv2d_forward_resident_unchecked;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, Conv2dParams, Device, DeviceBuffer, DeviceBufferView,
    DispatchFailureCell, MemoryOps, Tensor, conv2d_out_shape,
};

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
    fn o_shape(&self) -> Vec<usize> {
        conv2d_out_shape(&self.x_shape(), &self.w_shape(), &self.params()).unwrap()
    }
}

fn tape_forward(
    ops: Box<dyn BackendOps + Send>,
    c: &Case,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
) -> Result<Vec<f32>, fandhe_ai_autodiff::AutodiffError> {
    let tape = Tape::new_with_ops(ops);
    let xv = tape.var(x);
    let wv = tape.var(w);
    let bv = bias.map(|b| tape.var(b));
    let y = xv.conv2d(&wv, bv.as_ref(), c.stride, c.pad, c.dil, c.groups)?;
    let v = y.value().contiguous().as_slice().unwrap().to_vec();
    Ok(v)
}

fn resident(c: &Case, x: &Tensor<f32>, w: &Tensor<f32>, bias: Option<&Tensor<f32>>) -> Vec<f32> {
    let ops = CpuBackendOps::new();
    let out = conv2d_forward_resident_unchecked(&ops, x, w, bias, &c.params(), &c.o_shape())
        .unwrap()
        .expect("CPU は常駐 forward 部品を持つ");
    assert_eq!(out.shape(), &c.o_shape()[..]);
    out.contiguous().as_slice().unwrap().to_vec()
}

fn check(ci: usize, c: &Case, x: &Tensor<f32>, w: &Tensor<f32>, has_bias: bool, tag: &str) {
    let b = Tensor::new(fill(41 + c.cout as u64, c.cout), &[c.cout]).unwrap();
    let bias = has_bias.then_some(&b);
    let r = tape_forward(Box::new(CpuBackendOps::new()), c, x, w, bias).unwrap();
    let p = resident(c, x, w, bias);
    assert_bits(&p, &r, &format!("case={ci} bias={has_bias} {tag}"));
}

fn tensors(ci: usize, c: &Case) -> (Tensor<f32>, Tensor<f32>) {
    let xn = c.x_shape().iter().product();
    let wn = c.w_shape().iter().product();
    (
        Tensor::new(fill(11 + ci as u64, xn), &c.x_shape()).unwrap(),
        Tensor::new(fill(23 + ci as u64, wn), &c.w_shape()).unwrap(),
    )
}

#[test]
fn resident_matches_tape_bit_exact() {
    for (ci, c) in CASES.iter().enumerate() {
        let (x, w) = tensors(ci, c);
        for has_bias in [false, true] {
            check(ci, c, &x, &w, has_bias, "random");
        }
    }
}

#[test]
fn resident_matches_tape_with_special_values() {
    let c = &CASES[1];
    let mut xs = fill(5, c.x_shape().iter().product());
    let mut ws = fill(6, c.w_shape().iter().product());
    xs[0] = -0.0;
    xs[1] = f32::INFINITY;
    xs[2] = f32::MIN_POSITIVE / 4.0;
    ws[0] = f32::NAN;
    ws[3] = -0.0;
    ws[4] = f32::NEG_INFINITY;
    let x = Tensor::new(xs, &c.x_shape()).unwrap();
    let w = Tensor::new(ws, &c.w_shape()).unwrap();
    for has_bias in [false, true] {
        check(1, c, &x, &w, has_bias, "special");
    }
}

#[test]
fn resident_matches_tape_with_non_contiguous_operands() {
    // 転置した view を入力・重みへ渡す（upload の内部で実体化される）。
    let c = Case {
        n: 2,
        cin: 3,
        h: 6,
        w: 6,
        cout: 4,
        k: [3, 3],
        stride: [1, 1],
        pad: [1, 1],
        dil: [1, 1],
        groups: 1,
    };
    let x = Tensor::new(fill(1, 2 * 3 * 6 * 6), &[2, 3, 6, 6])
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    let w = Tensor::new(fill(2, 4 * 3 * 3 * 3), &[4, 3, 3, 3])
        .unwrap()
        .transpose(2, 3)
        .unwrap();
    assert!(!x.is_contiguous() && !w.is_contiguous());
    for has_bias in [false, true] {
        let b = Tensor::new(fill(9, 4), &[4]).unwrap();
        let bias = has_bias.then_some(&b);
        let r = tape_forward(Box::new(CpuBackendOps::new()), &c, &x, &w, bias).unwrap();
        let p = resident(&c, &x, &w, bias);
        assert_bits(&p, &r, &format!("non-contiguous bias={has_bias}"));
    }
}

#[test]
fn cpu_gate_is_off_and_unsupported_inputs_fall_back() {
    let ops = CpuBackendOps::new();
    assert!(!ops.conv2d_forward_prefers_resident());
    let c = &CASES[0];
    let p = c.params();
    let o = c.o_shape();
    let (x, w) = tensors(0, c);
    let run = |x: &Tensor<f32>, w: &Tensor<f32>, b: Option<&Tensor<f32>>, o: &[usize]| {
        conv2d_forward_resident_unchecked(&ops, x, w, b, &p, o).unwrap()
    };
    assert!(run(&x, &w, None, &o).is_some());
    // 空入力・rank 不一致・bias shape 不一致・out_shape 不一致は encode 前に Ok(None)。
    let empty = Tensor::new(vec![], &[0, 1, 5, 5]).unwrap();
    assert!(run(&empty, &w, None, &[0, 1, 3, 3]).is_none());
    let rank3 = Tensor::new(fill(4, 25), &[1, 5, 5]).unwrap();
    assert!(run(&rank3, &w, None, &o).is_none());
    let bad_bias = Tensor::new(fill(5, 2), &[2]).unwrap();
    assert!(run(&x, &w, Some(&bad_bias), &o).is_none());
    assert!(run(&x, &w, None, &[1, 1, 2, 2]).is_none());
}

#[derive(Clone, Copy, PartialEq)]
enum Forward {
    Delegate,
    Unsupported,
    Fail,
}

/// ゲートを `true` にし、forward 部品の呼び出しとホスト読み戻しの回数を数える CPU ラッパー。
struct GatedOps {
    inner: CpuBackendOps,
    mode: Forward,
    forward_calls: Arc<AtomicUsize>,
    downloads: Arc<AtomicUsize>,
    composed_gemm: Arc<AtomicUsize>,
}

type Counters = (Arc<AtomicUsize>, Arc<AtomicUsize>, Arc<AtomicUsize>);

fn gated(mode: Forward) -> (GatedOps, Counters) {
    let (f, d, g) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let ops = GatedOps {
        inner: CpuBackendOps::new(),
        mode,
        forward_calls: f.clone(),
        downloads: d.clone(),
        composed_gemm: g.clone(),
    };
    (ops, (f, d, g))
}

impl MemoryOps for GatedOps {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.alloc_zeroed(shape)
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.upload(t)
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        self.downloads.fetch_add(1, Ordering::SeqCst);
        self.inner.download(b)
    }
}

impl BackendOps for GatedOps {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.composed_gemm.fetch_add(1, Ordering::SeqCst);
        self.inner.gemm_batched(a, b)
    }
    fn im2col(&self, i: &Tensor<f32>, p: &Conv2dParams) -> Result<Tensor<f32>, BackendError> {
        self.inner.im2col(i, p)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.max(a, dim)
    }
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        Some(self)
    }
    fn conv2d_forward_prefers_resident(&self) -> bool {
        true
    }
    fn conv2d_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.forward_calls.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            Forward::Delegate => self
                .inner
                .conv2d_forward_device_tracked(input, weight, bias, params, act, token),
            Forward::Unsupported => Err(BackendError::Unsupported("test".into())),
            Forward::Fail => Err(BackendError::InvalidArgument("test failure".into())),
        }
    }
}

#[test]
fn gate_true_routes_var_conv2d_through_resident_with_single_readback() {
    let c = &CASES[1];
    let (x, w) = tensors(1, c);
    let b = Tensor::new(fill(3, c.cout), &[c.cout]).unwrap();
    let reference = tape_forward(Box::new(CpuBackendOps::new()), c, &x, &w, Some(&b)).unwrap();

    let (ops, (forward, downloads, composed)) = gated(Forward::Delegate);
    let got = tape_forward(Box::new(ops), c, &x, &w, Some(&b)).unwrap();
    assert_bits(&got, &reference, "gate=true Var::conv2d");
    assert_eq!(forward.load(Ordering::SeqCst), 1, "forward 部品 1 回");
    assert_eq!(downloads.load(Ordering::SeqCst), 1, "読み戻し 1 回");
    assert_eq!(
        composed.load(Ordering::SeqCst),
        0,
        "合成（gemm_batched）へ落ちない"
    );
}

#[test]
fn unsupported_forward_falls_back_to_composition() {
    let c = &CASES[1];
    let (x, w) = tensors(1, c);
    let reference = tape_forward(Box::new(CpuBackendOps::new()), c, &x, &w, None).unwrap();
    let (ops, (forward, downloads, _)) = gated(Forward::Unsupported);
    assert!(
        conv2d_forward_resident_unchecked(&ops, &x, &w, None, &c.params(), &c.o_shape())
            .unwrap()
            .is_none()
    );
    assert_eq!(forward.load(Ordering::SeqCst), 1);
    assert_eq!(downloads.load(Ordering::SeqCst), 0);
    let (ops, _) = gated(Forward::Unsupported);
    let got = tape_forward(Box::new(ops), c, &x, &w, None).unwrap();
    assert_bits(&got, &reference, "Unsupported -> 合成");
}

#[test]
fn non_unsupported_forward_error_is_returned_not_swallowed() {
    let c = &CASES[1];
    let (x, w) = tensors(1, c);
    let (ops, _) = gated(Forward::Fail);
    assert!(
        conv2d_forward_resident_unchecked(&ops, &x, &w, None, &c.params(), &c.o_shape()).is_err()
    );
    let (ops, _) = gated(Forward::Fail);
    assert!(tape_forward(Box::new(ops), c, &x, &w, None).is_err());
}
