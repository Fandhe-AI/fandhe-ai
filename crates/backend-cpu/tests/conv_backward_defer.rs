//! conv 逆伝播の読み戻しの遅延（`backward_run` の保留・一括読み戻し）の CPU 検証。
//!
//! 能力ゲートを `true` にした CPU ラッパーで、`download_many` の呼び出し回数と
//! 勾配の bit 一致（遅延あり／なし）を確かめる。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::conv_backward_resident::__conv_backward_defer_scope;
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
            // 振幅差を大きくして、加算順が変わると bit が変わるようにする。
            let v = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            if s & 3 == 0 { v * 4096.0 } else { v }
        })
        .collect()
}

/// ゲートを `true` にし、`download_many` の呼び出しを数える CPU ラッパー。
struct Gated {
    inner: CpuBackendOps,
    device: Device,
    many_calls: Arc<AtomicUsize>,
    many_buffers: Arc<AtomicUsize>,
    submits: Arc<AtomicUsize>,
}

struct Counters {
    calls: Arc<AtomicUsize>,
    buffers: Arc<AtomicUsize>,
    submits: Arc<AtomicUsize>,
}

fn gated(device: Device) -> (Gated, Counters) {
    let calls = Arc::new(AtomicUsize::new(0));
    let buffers = Arc::new(AtomicUsize::new(0));
    let submits = Arc::new(AtomicUsize::new(0));
    (
        Gated {
            inner: CpuBackendOps::new(),
            device,
            many_calls: calls.clone(),
            many_buffers: buffers.clone(),
            submits: submits.clone(),
        },
        Counters {
            calls,
            buffers,
            submits,
        },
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
    fn download_many(&self, bs: &[&DeviceBuffer<f32>]) -> Result<Vec<Tensor<f32>>, BackendError> {
        self.many_calls.fetch_add(1, Ordering::SeqCst);
        self.many_buffers.fetch_add(bs.len(), Ordering::SeqCst);
        bs.iter().map(|b| self.inner.download(b)).collect()
    }
}

impl BackendOps for Gated {
    fn device(&self) -> Device {
        self.device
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
    fn submit_device_work(&self) -> Result<(), BackendError> {
        self.submits.fetch_add(1, Ordering::SeqCst);
        Ok(())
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

const N: usize = 2;
const L: usize = 12;
const E: usize = 4;
const COUT: usize = 3;
const KS: [usize; 3] = [3, 5, 7];

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    /// k = 3・5・7 が別々の重み・bias を持つ（C3 形）。
    Distinct,
    /// 重みと bias を 3 本で共有し、bias の葉を conv 以外も読む。
    Shared,
    /// 入力の埋め込みを勾配追跡なしにする。
    NoGradInput,
}

/// (`download_many` の呼び出し回数, 引数バッファ総数, 全 Var の勾配の bit 列)。
fn run(device: Device, shape: Shape, defer: bool, hook: bool) -> (usize, usize, Vec<Vec<u32>>) {
    let (calls, buffers, _submits, bits) = run_counted(device, shape, defer, hook);
    (calls, buffers, bits)
}

/// `run` に `submit_device_work` の呼び出し回数を加えた版。
fn run_counted(
    device: Device,
    shape: Shape,
    defer: bool,
    hook: bool,
) -> (usize, usize, usize, Vec<Vec<u32>>) {
    let (ops, c) = gated(device);
    let tape = Tape::new_with_ops(Box::new(ops));
    let t =
        |seed: u64, dims: &[usize]| Tensor::new(fill(seed, dims.iter().product()), dims).unwrap();
    let emb = if shape == Shape::NoGradInput {
        tape.var_no_grad(&t(1, &[N, L, E]))
    } else {
        tape.var(&t(1, &[N, L, E]))
    };
    let ws: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(10 + k as u64, &[COUT, E, k])))
        .collect();
    let bs: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(20 + k as u64, &[COUT])))
        .collect();
    let mut leaves = vec![emb];
    leaves.extend(ws.iter().copied());
    leaves.extend(bs.iter().copied());
    if hook {
        tape.register_backward_hook(&emb, |_| Ok(())).unwrap();
    }
    let x = emb.transpose(1, 2).unwrap();
    let mut acc: Option<fandhe_ai_autodiff::Var<'_>> = None;
    let mut all = Vec::new();
    for (i, &k) in KS.iter().enumerate() {
        let (w, b) = if shape == Shape::Shared {
            (&ws[0], &bs[0])
        } else {
            (&ws[i], &bs[i])
        };
        if shape == Shape::Shared && i == 0 {
            // 同じ bias の葉を conv より前に別経路で読む（行き先への入れ違い）。
            let z = bs[0].mul(&bs[0]).unwrap().sum(None).unwrap();
            acc = Some(z);
        }
        // 共有重みは k が同じ必要があるため、Shared では k = 3 に揃える。
        let k = if shape == Shape::Shared { KS[0] } else { k };
        let y = x.conv1d(w, Some(b), 1, k / 2, 1, 1).unwrap();
        let y = y.relu().max(Some(2)).unwrap();
        all.push(y);
        let s = y.sum(None).unwrap();
        acc = Some(match acc {
            Some(a) => a.add(&s).unwrap(),
            None => s,
        });
    }
    let loss = acc.unwrap();
    let _guard = __conv_backward_defer_scope(defer);
    let grads = tape.backward(&loss).unwrap();
    let mut vars = leaves;
    vars.push(x);
    vars.extend(all);
    let bits = vars
        .iter()
        .map(|v| match grads.get(v) {
            Ok(Some(g)) => g
                .contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .map(|f| f.to_bits())
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    (
        c.calls.load(Ordering::SeqCst),
        c.buffers.load(Ordering::SeqCst),
        c.submits.load(Ordering::SeqCst),
        bits,
    )
}

fn spoof() -> Device {
    // 非 CPU の device を名乗り、conv1d の `contiguous_shared` 経路（C3 と同じ演算列）を通す。
    Device::Cuda(0)
}

#[test]
fn defers_three_readbacks_into_one_wait() {
    let (calls_off, bufs_off, want) = run(spoof(), Shape::Distinct, false, false);
    let (calls_on, bufs_on, got) = run(spoof(), Shape::Distinct, true, false);
    assert_eq!(calls_off, 3);
    assert_eq!(calls_on, 1);
    assert_eq!(bufs_on, bufs_off);
    assert_eq!(bufs_on, 6);
    assert_eq!(got, want);
    assert!(want.iter().any(|v| !v.is_empty()));
}

#[test]
fn shared_weights_and_interleaved_consumer_keep_bits() {
    let (_, _, want) = run(spoof(), Shape::Shared, false, false);
    let (calls, _, got) = run(spoof(), Shape::Shared, true, false);
    // 行き先が共有されると、次の conv を積む前に先に読み戻す。
    assert_eq!(calls, 3);
    assert_eq!(got, want);
}

#[test]
fn untracked_input_keeps_bits() {
    let (_, _, want) = run(spoof(), Shape::NoGradInput, false, false);
    let (calls, _, got) = run(spoof(), Shape::NoGradInput, true, false);
    assert_eq!(calls, 1);
    assert_eq!(got, want);
}

#[test]
fn backward_hook_disables_deferral() {
    let (_, _, want) = run(spoof(), Shape::Distinct, false, true);
    let (calls, _, got) = run(spoof(), Shape::Distinct, true, true);
    assert_eq!(calls, 3);
    assert_eq!(got, want);
}

#[test]
fn cpu_device_view_path_keeps_bits() {
    let (_, _, want) = run(Device::Cpu, Shape::Distinct, false, false);
    let (calls, _, got) = run(Device::Cpu, Shape::Distinct, true, false);
    assert!(calls <= 3);
    assert_eq!(got, want);
}

#[test]
fn tape_reset_then_rerun_keeps_bits() {
    let (ops, c) = gated(spoof());
    let mut tape = Tape::new_with_ops(Box::new(ops));
    let mut results = Vec::new();
    for _ in 0..2 {
        let w = tape.var(&Tensor::new(fill(2, COUT * E * 3), &[COUT, E, 3]).unwrap());
        let b = tape.var(&Tensor::new(fill(3, COUT), &[COUT]).unwrap());
        let e = tape.var(&Tensor::new(fill(1, N * L * E), &[N, L, E]).unwrap());
        let loss = {
            let x = e.transpose(1, 2).unwrap();
            let y = x.conv1d(&w, Some(&b), 1, 1, 1, 1).unwrap();
            y.sum(None).unwrap()
        };
        let g = tape.backward(&loss).unwrap();
        let bits: Vec<u32> = g
            .get(&w)
            .unwrap()
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .map(|f| f.to_bits())
            .collect();
        results.push(bits);
        drop(g);
        tape.reset();
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(c.calls.load(Ordering::SeqCst), 2);
}

/// 積む段ごとに commit だけの入口が 1 回呼ばれ（3 本）、遅延 off では呼ばれない。結果は bit 一致。
#[test]
fn submits_once_per_deferred_conv() {
    let (_, _, subs_off, want) = run_counted(spoof(), Shape::Distinct, false, false);
    let (calls_on, _, subs_on, got) = run_counted(spoof(), Shape::Distinct, true, false);
    assert_eq!(subs_off, 0);
    assert_eq!(subs_on, 3);
    assert_eq!(calls_on, 1);
    assert_eq!(got, want);
}
