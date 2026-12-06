//! `Var::conv2d`／`Var::conv1d` が、逆伝播が常駐 backward を選ぶ見込みのときだけ col を保持しないこと
//! （`Op::Conv2d::saved_col`）と、判定がずれても勾配が bit 一致することの CPU 検証。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, Device, DeviceBuffer, DeviceBufferView,
    DispatchFailureCell, MemoryOps, Tensor,
};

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

#[derive(Clone, Copy, PartialEq)]
enum Backward {
    Delegate,
    Unsupported,
}

/// ゲートを `true` にし、im2col の呼び出しを数える CPU ラッパー。
struct Gated {
    inner: CpuBackendOps,
    mode: Backward,
    im2col_calls: Arc<AtomicUsize>,
}

fn gated(mode: Backward) -> (Gated, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    (
        Gated {
            inner: CpuBackendOps::new(),
            mode,
            im2col_calls: calls.clone(),
        },
        calls,
    )
}

impl MemoryOps for Gated {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.alloc_zeroed(shape)
    }
    fn upload(&self, t: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        self.inner.upload(t)
    }
    fn download(&self, b: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.download(b)
    }
}

impl BackendOps for Gated {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm_batched(a, b)
    }
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm_batched_fp32_strict(a, b)
    }
    fn im2col(&self, i: &Tensor<f32>, p: &Conv2dParams) -> Result<Tensor<f32>, BackendError> {
        self.im2col_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.im2col(i, p)
    }
    fn col2im(
        &self,
        d: &Tensor<f32>,
        shape: &[usize],
        p: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        self.inner.col2im(d, shape, p)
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
    fn conv2d_backward_prefers_resident(&self) -> bool {
        true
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
        match self.mode {
            Backward::Delegate => self
                .inner
                .conv2d_backward_weight_device_tracked(input, g, params, grad, offsets, token),
            Backward::Unsupported => Err(BackendError::Unsupported("test".into())),
        }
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

struct Case {
    x: [usize; 4],
    w: [usize; 4],
    stride: [usize; 2],
    pad: [usize; 2],
    groups: usize,
    bias: bool,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { x: [2, 3, 7, 6], w: [4, 3, 3, 2], stride: [1, 2], pad: [1, 0], groups: 1, bias: true },
    Case { x: [2, 4, 6, 5], w: [6, 2, 2, 3], stride: [1, 1], pad: [0, 1], groups: 2, bias: false },
    // conv1d 形（H = 1）
    Case { x: [3, 4, 1, 20], w: [5, 4, 1, 5], stride: [1, 1], pad: [0, 2], groups: 1, bias: true },
];

/// (保持バイト数, [dx, dw, db?] の bit 列)。
fn run(ops: Box<dyn BackendOps + Send>, c: &Case) -> (usize, Vec<Vec<u32>>) {
    let tape = Tape::new_with_ops(ops);
    let n = |s: &[usize]| s.iter().product::<usize>();
    let x = tape.var(&Tensor::new(fill(1, n(&c.x)), &c.x).unwrap());
    let w = tape.var(&Tensor::new(fill(2, n(&c.w)), &c.w).unwrap());
    let b = tape.var(&Tensor::new(fill(3, c.w[0]), &[c.w[0]]).unwrap());
    let y = x
        .conv2d(&w, c.bias.then_some(&b), c.stride, c.pad, [1, 1], c.groups)
        .unwrap();
    let held = tape.__saved_conv_col_bytes();
    let loss = y.sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let bits = |v: &fandhe_ai_autodiff::Var<'_>| {
        grads
            .get(v)
            .unwrap()
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .map(|f| f.to_bits())
            .collect::<Vec<_>>()
    };
    let mut g = vec![bits(&x), bits(&w)];
    if c.bias {
        g.push(bits(&b));
    }
    (held, g)
}

fn expected_col_bytes(c: &Case) -> usize {
    let p = |i: usize| (c.x[2 + i] + 2 * c.pad[i] - c.w[2 + i]) / c.stride[i] + 1;
    let kg = c.w[1] * c.w[2] * c.w[3];
    c.x[0] * c.groups * kg * p(0) * p(1) * 4
}

#[test]
fn cpu_keeps_col() {
    for c in CASES {
        let (held, _) = run(Box::new(CpuBackendOps::new()), c);
        assert_eq!(held, expected_col_bytes(c));
    }
}

#[test]
fn resident_expected_drops_col_with_identical_grads() {
    for c in CASES {
        let (_, want) = run(Box::new(CpuBackendOps::new()), c);
        let (ops, calls) = gated(Backward::Delegate);
        let (held, got) = run(Box::new(ops), c);
        assert_eq!(held, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 1, "順伝播の im2col のみ");
        assert_eq!(got, want);
    }
}

#[test]
fn misprediction_recomputes_col_with_identical_grads() {
    for c in CASES {
        let (_, want) = run(Box::new(CpuBackendOps::new()), c);
        let (ops, calls) = gated(Backward::Unsupported);
        let (held, got) = run(Box::new(ops), c);
        assert_eq!(held, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 2, "逆伝播で再計算");
        assert_eq!(got, want);
    }
}
