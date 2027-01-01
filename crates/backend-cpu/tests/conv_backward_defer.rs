//! conv 逆伝播の読み戻しの遅延（`backward_run` の保留・一括読み戻し）と、融合順伝播の読み戻しの遅延の CPU 検証。
//!
//! 能力ゲートを `true` にした CPU ラッパーで、`download_many` の呼び出し回数と
//! 勾配の bit 一致（遅延あり／なし）を確かめる。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use fandhe_ai_autodiff::conv_backward_resident::__conv_backward_defer_scope;
use fandhe_ai_autodiff::conv_pool_fused::__conv_pool_fused_stats_take;
use fandhe_ai_autodiff::{AutodiffError, Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolForward, ConvPoolGrads, ConvPoolNeed};
use fandhe_ai_tensor_core::replay_parts::{
    ColumnBlock, ConvPoolBackwardDeviceArgs, ConvPoolForwardDeviceArgs, GemmNnDims,
};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, Device, DeviceBuffer, DeviceBufferView,
    DeviceMatrixLayout, DispatchFailureCell, FusedOpKind, FusionPlan, MemoryOps, Tensor,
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
    /// 装置上の加算を未対応にする（dX を合流できない backend）。
    no_device_add: bool,
    device: Device,
    many_calls: Arc<AtomicUsize>,
    many_buffers: Arc<AtomicUsize>,
    submits: Arc<AtomicUsize>,
    /// 融合順伝播も待たずに積むか。
    forward: Forward,
    /// 小さい演算（dropout・matmul・add と、matmul の逆伝播）のふるまい。
    small: Small,
    /// 融合される要素ごとの演算のふるまい。
    elementwise: Elementwise,
    /// `run_fused` に渡った計画の演算列。
    plans: Plans,
}

type Plans = Arc<Mutex<Vec<Vec<FusedOpKind>>>>;

/// 融合される要素ごとの演算を、どの段で計算するか。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Elementwise {
    /// 融合カーネルなし。1 演算ずつ計算する。
    PerOp,
    /// 融合カーネルで計算する。
    Fused,
    /// relu は 1 演算ずつでも計算できない（`to_tensor` は autodiff の参照実装へ落ちる）。
    ReluUnsupported,
}

/// 待たない小さい演算のふるまい。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Small {
    Ok,
    Unsupported(Part),
    /// 積むのは成功し、token にだけ失敗が残る。
    FailsLater(Part),
    /// matmul の逆伝播の 1 本目は積めて後で失敗し、2 本目は未対応。
    LhsFailsRhsUnsupported,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Part {
    Dropout,
    Matmul,
    Add,
    /// matmul の逆伝播の 1 本目（左辺の勾配）。
    MatmulVjpLhs,
    /// matmul の逆伝播の 2 本目（右辺の勾配）。
    MatmulVjpRhs,
}

impl Gated {
    fn small(&self, part: Part, token: &DispatchFailureCell) -> Result<(), BackendError> {
        let partial = self.small == Small::LhsFailsRhsUnsupported;
        if self.small == Small::Unsupported(part) || (partial && part == Part::MatmulVjpRhs) {
            return Err(BackendError::Unsupported("test".into()));
        }
        if self.small == Small::FailsLater(part) || (partial && part == Part::MatmulVjpLhs) {
            token.set(BackendError::KernelLaunchFailed("small fault".into()));
        }
        Ok(())
    }
}

/// 融合順伝播の待たない版のふるまい。
#[derive(Clone, Copy, PartialEq)]
enum Forward {
    /// 能力ゲートが偽（待つ版を使う）。
    Off,
    Ok,
    /// 幅 5 の 1 本が GPU 上で失敗する（積むのは成功し、token にだけ残る）。
    FailsLater,
    /// 幅 5 の 1 本が、範囲外の位置を成功として返す（backend の契約違反）。
    BreaksContract,
}

struct Counters {
    calls: Arc<AtomicUsize>,
    buffers: Arc<AtomicUsize>,
    submits: Arc<AtomicUsize>,
    plans: Plans,
}

fn gated(device: Device) -> (Gated, Counters) {
    let calls = Arc::new(AtomicUsize::new(0));
    let buffers = Arc::new(AtomicUsize::new(0));
    let submits = Arc::new(AtomicUsize::new(0));
    let plans = Plans::default();
    (
        Gated {
            inner: CpuBackendOps::new(),
            no_device_add: false,
            device,
            many_calls: calls.clone(),
            many_buffers: buffers.clone(),
            submits: submits.clone(),
            forward: Forward::Off,
            small: Small::Ok,
            elementwise: Elementwise::PerOp,
            plans: plans.clone(),
        },
        Counters {
            calls,
            buffers,
            submits,
            plans,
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
        if self.elementwise == Elementwise::ReluUnsupported {
            return Err(BackendError::Unsupported("test".into()));
        }
        self.inner.relu(a)
    }
    fn run_fused(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
    ) -> Result<Tensor<f32>, BackendError> {
        self.plans.lock().unwrap().push(plan.ops().collect());
        if self.elementwise != Elementwise::Fused {
            return Err(BackendError::Unsupported("test".into()));
        }
        self.inner.run_fused(plan, leaves)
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
    fn conv2d_forward_prefers_resident(&self) -> bool {
        self.forward != Forward::Off
    }
    fn conv1d_relu_add_max_forward_tracked(
        &self,
        args: ConvPoolForwardDeviceArgs<'_>,
        pooled: &mut DeviceBuffer<f32>,
        arg: &mut DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        if self.forward == Forward::FailsLater && args.w.shape()[2] == 5 {
            token.set(BackendError::KernelLaunchFailed("gpu fault".into()));
        }
        let broken = self.forward == Forward::BreaksContract && args.w.shape()[2] == 5;
        self.inner
            .conv1d_relu_add_max_forward_tracked(args, pooled, arg, token)?;
        if broken {
            let out_of_range = Tensor::from_shape_fill(arg.shape(), |_| f32::from_bits(1 << 20));
            *arg = self.inner.upload(&out_of_range.unwrap())?;
        }
        Ok(())
    }
    fn concat_dropout_tracked(
        &self,
        src: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: ColumnBlock,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.small(Part::Dropout, token)?;
        self.inner
            .concat_dropout_tracked(src, mask, block, out, out_offset, token)
    }
    fn gemm_nn_auto_tracked(
        &self,
        a: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        dims: GemmNnDims,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.small(Part::Matmul, token)?;
        self.inner
            .gemm_nn_auto_tracked(a, b, dims, out, out_offset, token)
    }
    fn gemm_fp32_strict_into_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        let part = if a_layout == DeviceMatrixLayout::Transposed {
            Part::MatmulVjpRhs
        } else {
            Part::MatmulVjpLhs
        };
        self.small(part, token)?;
        self.inner.gemm_fp32_strict_into_device_tracked(
            a, a_layout, b, b_layout, out, out_offset, bias, token,
        )
    }
    fn residual_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.small(Part::Add, token)?;
        self.inner
            .residual_add_device_tracked(a, a_layout, b, b_layout, token)
    }
    fn supports_conv1d_relu_add_max_forward(
        &self,
        x: &[usize],
        w: &[usize],
        b: Option<&[usize]>,
        mask: &[usize],
        padding: usize,
    ) -> bool {
        self.inner
            .supports_conv1d_relu_add_max_forward(x, w, b, mask, padding)
    }
    fn conv1d_relu_add_max_forward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        b: Option<&Tensor<f32>>,
        mask: &Tensor<f32>,
        padding: usize,
    ) -> Result<ConvPoolForward, BackendError> {
        self.inner
            .conv1d_relu_add_max_forward(x, w, b, mask, padding)
    }
    fn conv1d_relu_add_max_backward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        arg: &Tensor<i32>,
        g: &Tensor<f32>,
        padding: usize,
        need: ConvPoolNeed,
    ) -> Result<ConvPoolGrads, BackendError> {
        self.inner
            .conv1d_relu_add_max_backward(x, w, arg, g, padding, need)
    }
    fn conv1d_relu_add_max_backward_tracked(
        &self,
        args: ConvPoolBackwardDeviceArgs<'_>,
        grad: &mut DeviceBuffer<f32>,
        dx: Option<(&mut DeviceBuffer<f32>, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.inner
            .conv1d_relu_add_max_backward_tracked(args, grad, dx, token)
    }
    fn residual_merge_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if self.no_device_add {
            return Err(BackendError::Unsupported("test".into()));
        }
        self.inner
            .residual_merge_add_device_tracked(a, a_layout, b, b_layout, token)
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

/// 融合 Op の枝の並び。
#[derive(Clone, Copy, PartialEq)]
enum Fused {
    /// k = 3・5・7 の融合 3 本（C3 形）。
    Three,
    /// 入力は勾配追跡なし、bias なし。
    WeightOnly,
    /// 重みと bias を 3 本で共有する。
    Shared,
    /// 2 本目だけ融合しない conv1d。入力へ view 経由の寄与が割り込む。
    Mixed,
    /// 2 本目の上流勾配が非有限で、密な再計算へ落ちる。
    NonFinite,
    /// 3 本の逆伝播より前に、別の演算の寄与が入力へ入る。
    Preloaded,
    /// 装置上の加算が未対応。
    NoDeviceAdd,
}

/// (`download_many` の回数, 引数バッファ総数, submit の回数, 全 Var の勾配の bit 列)。
fn run_fused(device: Device, shape: Fused, defer: bool) -> (usize, usize, usize, Vec<Vec<u32>>) {
    let (mut ops, c) = gated(device);
    ops.no_device_add = shape == Fused::NoDeviceAdd;
    let tape = Tape::new_with_ops(Box::new(ops));
    let t =
        |seed: u64, dims: &[usize]| Tensor::new(fill(seed, dims.iter().product()), dims).unwrap();
    let emb = if shape == Fused::WeightOnly {
        tape.var_no_grad(&t(1, &[N, L, E]))
    } else {
        tape.var(&t(1, &[N, L, E]))
    };
    // 葉は先に登録する（未確定の葉を走査が踏むと、その前に読み戻すため）。
    let mut vars = vec![emb];
    for k in KS {
        vars.push(tape.var(&t(10 + k as u64, &[COUT, E, k])));
        vars.push(tape.var(&t(20 + k as u64, &[COUT])));
    }
    let x = emb.transpose(1, 2).unwrap();
    let mut loss = None;
    for (i, &k) in KS.iter().enumerate() {
        let (i, k) = if shape == Fused::Shared {
            (0, 3)
        } else {
            (i, k)
        };
        let (w, b) = (vars[1 + 2 * i], vars[2 + 2 * i]);
        let b = (shape != Fused::WeightOnly).then_some(&b);
        let mut y = if shape == Fused::Mixed && i == 1 {
            let y = x.conv1d(&w, b, 1, k / 2, 1, 1).unwrap();
            y.relu().max(Some(2)).unwrap()
        } else {
            x.conv1d_relu_masked_max(&w, b, k / 2, None).unwrap()
        };
        if shape == Fused::NonFinite && i == 1 {
            let inf = Tensor::new(vec![f32::INFINITY; N * COUT], &[N, COUT]).unwrap();
            y = y.mul(&tape.var_no_grad(&inf)).unwrap();
        }
        let s = y.sum(None).unwrap();
        loss = Some(loss.map_or(s, |a: fandhe_ai_autodiff::Var<'_>| a.add(&s).unwrap()));
    }
    if shape == Fused::Preloaded {
        // 後に積んだ演算ほど先に逆伝播する。
        let s = x.mul(&x).unwrap().sum(None).unwrap();
        loss = Some(loss.unwrap().add(&s).unwrap());
    }
    vars.push(x);
    let _guard = __conv_backward_defer_scope(defer);
    let grads = tape.backward(&loss.unwrap()).unwrap();
    let bit = |f: &f32| if f.is_nan() { u32::MAX } else { f.to_bits() };
    let bits = vars
        .iter()
        .map(|v| match grads.get(v) {
            Ok(Some(g)) => g.contiguous().as_slice().unwrap().iter().map(bit).collect(),
            _ => Vec::new(),
        })
        .collect();
    let load = |a: &AtomicUsize| a.load(Ordering::SeqCst);
    (load(&c.calls), load(&c.buffers), load(&c.submits), bits)
}

#[test]
fn fused_backwards_share_one_wait() {
    // (形, `download_many` の回数, バッファ数)。dX は合流済みの 1 本だけを読み戻し、
    // 合流しない形（下の 2 つ）では 3 本とも読み戻して作成順に足す。
    for (shape, calls, buffers) in [
        (Fused::Three, 1, 4),
        (Fused::WeightOnly, 1, 3),
        (Fused::Shared, 1, 4),
        (Fused::Preloaded, 1, 6),
        (Fused::NoDeviceAdd, 1, 6),
    ] {
        let (_, _, submits_off, want) = run_fused(spoof(), shape, false);
        let _ = __conv_pool_fused_stats_take();
        let (got_calls, got_buffers, submits, got) = run_fused(spoof(), shape, true);
        let stats = __conv_pool_fused_stats_take();
        assert_eq!((got_calls, got_buffers), (calls, buffers));
        assert_eq!((submits_off, submits), (0, 3));
        assert_eq!((stats.fwd_fused, stats.bwd_sparse_backend), (3, 3));
        assert_eq!(got, want);
        assert!(want.iter().any(|v| !v.is_empty()));
    }
}

#[test]
fn fused_backwards_keep_bits_with_other_paths_between() {
    // `Device::Cpu` の conv1d は前処理が view になり、保留した view の合流を通る。
    for (device, shape) in [
        (Device::Cpu, Fused::Mixed),
        (spoof(), Fused::Mixed),
        (spoof(), Fused::NonFinite),
    ] {
        let (_, _, _, want) = run_fused(device, shape, false);
        let _ = __conv_pool_fused_stats_take();
        let (_, _, submits, got) = run_fused(device, shape, true);
        let stats = __conv_pool_fused_stats_take();
        assert_eq!(stats.bwd_sparse_backend, 2);
        assert_eq!(submits, if shape == Fused::Mixed { 3 } else { 2 });
        assert_eq!(got, want);
    }
}

/// 融合 3 本を続けて積む。
fn three_forwards<'t>(tape: &'t Tape, x: &Var<'t>, vars: &mut Vec<Var<'t>>) -> Vec<Var<'t>> {
    KS.iter()
        .map(|&k| {
            let t = |seed: u64, dims: &[usize]| {
                tape.var(&Tensor::new(fill(seed, dims.iter().product()), dims).unwrap())
            };
            let (w, b) = (t(10 + k as u64, &[COUT, E, k]), t(20 + k as u64, &[COUT]));
            vars.extend([w, b]);
            x.conv1d_relu_masked_max(&w, Some(&b), k / 2, None).unwrap()
        })
        .collect()
}

fn forward_tape(forward: Forward) -> (Tape, Counters) {
    let (mut ops, c) = gated(spoof());
    ops.forward = forward;
    (Tape::new_with_ops(Box::new(ops)), c)
}

fn embedding(tape: &Tape) -> Var<'_> {
    tape.var(&Tensor::new(fill(1, N * L * E), &[N, L, E]).unwrap())
}

fn bits_of(t: &Tensor<f32>) -> Vec<u32> {
    t.host_slice().iter().map(|f| f.to_bits()).collect()
}

/// 待ちは最初に値が要る演算の 1 回だけで、出力と全勾配は待つ版と bit 一致する。
#[test]
fn fused_forwards_share_one_wait() {
    let run = |forward| {
        let (tape, c) = forward_tape(forward);
        let emb = embedding(&tape);
        let x = emb.transpose(1, 2).unwrap();
        let mut vars = vec![emb];
        let ys = three_forwards(&tape, &x, &mut vars);
        let load = |a: &AtomicUsize| a.load(Ordering::SeqCst);
        let pushed = (load(&c.calls), load(&c.submits));
        let cat = Var::cat(&ys, 1).unwrap();
        assert_eq!(load(&c.calls), 0, "cat は値を読まない");
        let loss = cat.mul(&cat).unwrap().sum(None).unwrap();
        let read = (load(&c.calls), load(&c.buffers));
        let grads = tape.backward(&loss).unwrap();
        let mut out = vec![bits_of(&loss.to_tensor()), bits_of(&cat.to_tensor())];
        out.extend(vars.iter().map(|v| bits_of(grads.get(v).unwrap().unwrap())));
        (pushed, read, out)
    };
    let (pushed, read, want) = run(Forward::Off);
    assert_eq!((pushed, read), ((0, 0), (0, 0)));
    let (pushed, read, got) = run(Forward::Ok);
    assert_eq!((pushed, read), ((0, 3), (1, 6)));
    assert_eq!(got, want);
}

/// 値を読む前に `reset` したテープの保留分は、次の読み戻しに混ざらない。
#[test]
fn reset_discards_unread_forwards() {
    let (mut tape, c) = forward_tape(Forward::Ok);
    three_forwards(
        &tape,
        &embedding(&tape).transpose(1, 2).unwrap(),
        &mut vec![],
    );
    tape.reset();
    let x = embedding(&tape).transpose(1, 2).unwrap();
    let ys = three_forwards(&tape, &x, &mut vec![]);
    ys[0].sum(None).unwrap();
    assert_eq!(c.buffers.load(Ordering::SeqCst), 6);
}

/// 保留分を残した `Tape` を別スレッドへ移すと、`Var` は移せないので保留ノードは読めず、結果は捨てられる。
/// 移した先の計算（同じ葉を入力に使うものも含む）と、移した元のスレッドの別のテープには混ざらない。
#[test]
fn moving_a_tape_with_unread_forwards_keeps_both_threads_correct() {
    let input = || Tensor::new(fill(1, N * L * E), &[N, E, L]).unwrap();
    let step = |tape: &Tape, x: &Var<'_>| {
        let mut vars = vec![];
        let ys = three_forwards(tape, x, &mut vars);
        let cat = Var::cat(&ys, 1).unwrap();
        let loss = cat.mul(&cat).unwrap().sum(None).unwrap();
        let grads = tape.backward(&loss).unwrap();
        let mut out = vec![bits_of(&cat.to_tensor())];
        out.push(bits_of(grads.get(x).unwrap().unwrap()));
        out.extend(vars.iter().map(|v| bits_of(grads.get(v).unwrap().unwrap())));
        out
    };
    let (plain, _) = forward_tape(Forward::Off);
    let want = step(&plain, &plain.var(&input()));

    let (tape, moved) = forward_tape(Forward::Ok);
    let x = tape.var(&input());
    three_forwards(&tape, &x, &mut vec![]);
    let calls = moved.calls.clone();
    let got = std::thread::spawn(move || {
        // 取り直せるのは葉だけで、全部読んでも保留分の読み戻しは起きない。
        let leaves: Vec<_> = (0..tape.len()).filter_map(|i| tape.leaf(i)).collect();
        assert!((1..tape.len()).contains(&leaves.len()));
        leaves.iter().for_each(|v| drop(v.to_tensor()));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        step(&tape, &tape.leaf(0).unwrap())
    })
    .join()
    .unwrap();
    assert_eq!(got, want);
    // 移した先の 1 step だけが読み戻す（移す前の 3 本は混ざらない）。
    let read = moved.buffers.load(Ordering::SeqCst);

    let (here, stayed) = forward_tape(Forward::Ok);
    assert_eq!(step(&here, &here.var(&input())), want);
    assert_eq!(stayed.buffers.load(Ordering::SeqCst), read);
}

/// GPU の失敗を残した保留分ごと `Tape` を移しても、移した先の計算は失敗を引き継がない。
#[test]
fn failure_of_unread_forwards_does_not_follow_a_moved_tape() {
    let (tape, _) = forward_tape(Forward::FailsLater);
    let x = tape.var(&Tensor::new(fill(1, N * L * E), &[N, E, L]).unwrap());
    three_forwards(&tape, &x, &mut vec![]);
    std::thread::spawn(move || {
        let x = tape.leaf(0).unwrap();
        let w = tape.var(&Tensor::new(fill(2, COUT * E * 3), &[COUT, E, 3]).unwrap());
        let y = x.conv1d_relu_masked_max(&w, None, 1, None).unwrap();
        let loss = y.sum(None).unwrap();
        assert!(loss.to_tensor().host_slice()[0].is_finite());
        tape.backward(&loss).unwrap();
    })
    .join()
    .unwrap();
}

/// GPU の失敗は、最初に値を使う演算が `Err` で返し、同じ組のほかの出力も以後は使えない。
#[test]
fn forward_failure_surfaces_at_first_use() {
    let (tape, _) = forward_tape(Forward::FailsLater);
    let x = embedding(&tape).transpose(1, 2).unwrap();
    let ys = three_forwards(&tape, &x, &mut vec![]);
    let cat = Var::cat(&ys, 1).unwrap();
    let err = cat.sum(None).err().unwrap();
    assert!(
        matches!(&err, AutodiffError::Backend(BackendError::KernelLaunchFailed(m)) if m == "gpu fault"),
        "{err:?}"
    );
    for y in ys.iter().chain([&cat]) {
        assert!(y.sum(None).is_err());
        assert!(y.relu().sum(None).is_err());
    }
}

/// `Err` を返せない `to_tensor` は NaN を返し、続く演算と逆伝播は `Err` になる。
#[test]
fn forward_failure_is_visible_through_to_tensor() {
    let (tape, _) = forward_tape(Forward::FailsLater);
    let x = embedding(&tape).transpose(1, 2).unwrap();
    let ys = three_forwards(&tape, &x, &mut vec![]);
    for y in &ys {
        assert!(y.to_tensor().host_slice().iter().all(|v| v.is_nan()));
        assert!(y.relu().to_tensor().shape() == [N, COUT]);
        assert!(y.sum(None).is_err());
    }
}

/// 間に演算を挟まず逆伝播を始めても、失敗は `backward` の `Err` になる。
#[test]
fn forward_failure_surfaces_from_backward() {
    let _ = __conv_pool_fused_stats_take();
    let (tape, _) = forward_tape(Forward::FailsLater);
    let x = embedding(&tape).transpose(1, 2).unwrap();
    let w = tape.var(&Tensor::new(fill(2, COUT * E * 5), &[COUT, E, 5]).unwrap());
    let y = x.conv1d_relu_masked_max(&w, None, 2, None).unwrap();
    let stats = __conv_pool_fused_stats_take();
    assert_eq!(stats.fwd_fused, 1, "{stats:?}");
    let err = tape.backward(&y).err();
    assert!(
        matches!(
            &err,
            Some(AutodiffError::Backend(BackendError::KernelLaunchFailed(_)))
        ),
        "{err:?}"
    );
}

/// 組の途中の 1 本が契約違反の結果を返したら、先に検査が通った 1 本目も値を確定させない。
#[test]
fn contract_violation_in_one_forward_fails_the_whole_group() {
    let (tape, _) = forward_tape(Forward::BreaksContract);
    let x = embedding(&tape).transpose(1, 2).unwrap();
    let ys = three_forwards(&tape, &x, &mut vec![]);
    assert_ne!(KS[0], 5, "契約違反は 2 本目以降");
    let err = ys[1].sum(None).err().unwrap();
    assert!(
        matches!(
            &err,
            AutodiffError::Backend(BackendError::KernelLaunchFailed(_))
        ),
        "{err:?}"
    );
    for y in &ys {
        assert!(y.to_tensor().host_slice().iter().all(|v| v.is_nan()));
        assert!(y.sum(None).is_err());
    }
}

/// 分類器の順伝播の形。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Head {
    /// cat → dropout → 全結合（C3 形）。
    Full,
    /// 推論と同じく dropout なし。
    NoDropout,
    /// 融合 1 本だけに dropout → 全結合。
    Single,
    /// 途中の値を読みながら進む。
    ReadBetween,
    /// 全結合の後に、融合される elementwise が続く。
    ReluAfter,
    /// 右辺も同じ組の未確定の値。
    PendingRhs,
    /// 右辺が確定済みの転置 view。
    TransposedRhs,
    /// 右辺が 1 列の転置 view（`is_contiguous()` は真）。
    TransposedColumn,
    /// 全結合までを checkpoint 区間に入れる。
    Checkpoint,
}

/// 大域の乱数を使う間、ほかの試験を待たせる。
static RNG: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 途中のノードと、損失の前のノードを返す。
fn head<'t>(tape: &'t Tape, x: &Var<'t>, head: Head, vars: &mut Vec<Var<'t>>) -> Vec<Var<'t>> {
    let _rng = RNG.lock().unwrap_or_else(|e| e.into_inner());
    fandhe_ai_autodiff::manual_seed(7);
    let t = |seed: u64, dims: &[usize]| {
        tape.var(&Tensor::new(fill(seed, dims.iter().product()), dims).unwrap())
    };
    let ys = three_forwards(tape, x, vars);
    let cat = if head == Head::Single {
        ys[0]
    } else {
        Var::cat(&ys, 1).unwrap()
    };
    if head == Head::ReadBetween {
        cat.to_tensor();
    }
    let h = if head == Head::NoDropout {
        cat
    } else {
        cat.dropout(0.5, true).unwrap()
    };
    let k = if head == Head::Single { COUT } else { 3 * COUT };
    let n = match head {
        Head::PendingRhs => N,
        Head::TransposedColumn => 1,
        _ => 5,
    };
    let w = match head {
        Head::PendingRhs => h.transpose(0, 1).unwrap(),
        Head::TransposedRhs | Head::TransposedColumn => t(40, &[n, k]).transpose(0, 1).unwrap(),
        _ => t(40, &[k, n]),
    };
    let b = t(41, &[n]);
    vars.extend([w, b]);
    let m = h.matmul(&w).unwrap();
    if head == Head::ReadBetween {
        m.to_tensor();
    }
    let mut out = m.add(&b).unwrap();
    if head == Head::ReluAfter {
        out = out.relu();
    }
    vec![cat, h, m, out]
}

/// (損失を求めた時点の `download_many` の回数, 途中の値・損失・全勾配の bit 列)。
fn run_head(shape: Head, forward: Forward, small: Small) -> (usize, Vec<Vec<u32>>) {
    let (mut ops, c) = gated(spoof());
    (ops.forward, ops.small) = (forward, small);
    let tape = Tape::new_with_ops(Box::new(ops));
    let emb = embedding(&tape);
    let x = emb.transpose(1, 2).unwrap();
    let mut vars = vec![emb];
    let mut mids = vec![];
    if shape == Head::Checkpoint {
        let mut inner = vec![];
        let out = tape.checkpoint(|| {
            mids = head(&tape, &x, shape, &mut inner);
            Ok(mids[3])
        });
        out.unwrap();
        vars.extend(inner);
    } else {
        mids = head(&tape, &x, shape, &mut vars);
    }
    let y = mids[3];
    let loss = y.mul(&y).unwrap().sum(None).unwrap();
    let calls = c.calls.load(Ordering::SeqCst);
    let grads = tape.backward(&loss).unwrap();
    let mut out: Vec<_> = mids.iter().map(|v| bits_of(&v.to_tensor())).collect();
    out.push(bits_of(&loss.to_tensor()));
    out.extend(
        vars.iter()
            .map(|v| grads.get(v).unwrap().map_or(vec![], bits_of)),
    );
    (calls, out)
}

/// 融合順伝播に続く cat・dropout・matmul・add は前段の確定を待たず、値と全勾配は待つ版と bit 一致する。
#[test]
fn small_ops_after_fused_forwards_share_the_wait() {
    // (形, 勾配を持たない Var の数)。Single は使わない 2 枝の重みと bias。
    for (shape, no_grad) in [
        (Head::Full, 0),
        (Head::NoDropout, 0),
        (Head::Single, 4),
        (Head::ReadBetween, 0),
        (Head::ReluAfter, 0),
        (Head::PendingRhs, 0),
        (Head::Checkpoint, 0),
    ] {
        let (none, want) = run_head(shape, Forward::Off, Small::Ok);
        assert_eq!(none, 0);
        let (calls, got) = run_head(shape, Forward::Ok, Small::Ok);
        assert_eq!(calls, 1, "{shape:?}");
        assert_eq!(got, want, "{shape:?}");
        let empty = want.iter().filter(|v| v.is_empty()).count();
        assert_eq!(empty, no_grad, "{shape:?}");
        for part in [Part::Dropout, Part::Matmul, Part::Add] {
            let (_, got) = run_head(shape, Forward::Ok, Small::Unsupported(part));
            assert_eq!(got, want, "{shape:?} {part:?}");
        }
    }
}

/// 札を持つ `add` に続く relu を最初に読むと、融合計画は `add` を取り込まず葉として読む。
/// どの段で計算しても、値と全勾配は待つ版と bit 一致する。
#[test]
fn elementwise_after_a_ticketed_node_reads_it_as_a_leaf() {
    let run = |forward, elementwise| {
        let (mut ops, c) = gated(spoof());
        (ops.forward, ops.elementwise) = (forward, elementwise);
        let tape = Tape::new_with_ops(Box::new(ops));
        let emb = embedding(&tape);
        let x = emb.transpose(1, 2).unwrap();
        let mut vars = vec![emb];
        let y = head(&tape, &x, Head::ReluAfter, &mut vars)[3];
        let value = bits_of(&y.to_tensor());
        let plans = c.plans.lock().unwrap().clone();
        let calls = c.calls.load(Ordering::SeqCst);
        let grads = tape.backward(&y.sum(None).unwrap()).unwrap();
        let mut out = vec![value];
        out.extend(vars.iter().map(|v| bits_of(grads.get(v).unwrap().unwrap())));
        (calls, plans, out)
    };
    let leaf_then_relu = [
        FusedOpKind::Input { leaf_index: 0 },
        FusedOpKind::Relu { input: 0 },
    ];
    for elementwise in [
        Elementwise::PerOp,
        Elementwise::Fused,
        Elementwise::ReluUnsupported,
    ] {
        let (_, _, want) = run(Forward::Off, elementwise);
        let (calls, plans, got) = run(Forward::Ok, elementwise);
        assert_eq!(calls, 1, "{elementwise:?}");
        assert_eq!(plans, [leaf_then_relu], "{elementwise:?}");
        assert_eq!(got, want, "{elementwise:?}");
        assert!(want[0].iter().any(|&b| b != 0), "{elementwise:?}");
    }
}

/// 転置 view の右辺は、待つ版が別のカーネルを使いうるので、続けて積まない。
#[test]
fn matmul_with_a_transposed_rhs_is_not_deferred() {
    for shape in [Head::TransposedRhs, Head::TransposedColumn] {
        let (_, want) = run_head(shape, Forward::Off, Small::Ok);
        // 積んでいれば失敗が残り、`run_head` の中の読み出しが失敗する。
        let (calls, got) = run_head(shape, Forward::Ok, Small::FailsLater(Part::Matmul));
        assert_eq!((calls, got), (1, want), "{shape:?}");
    }
}

/// 続けて積んだ演算の失敗も最初に値が要る演算の `Err` になり、同じ組のどのノードも以後は使えない。
#[test]
fn failure_of_a_small_op_fails_the_whole_group() {
    for part in [Part::Dropout, Part::Matmul, Part::Add] {
        for read_first in [false, true] {
            let (mut ops, _) = gated(spoof());
            (ops.forward, ops.small) = (Forward::Ok, Small::FailsLater(part));
            let tape = Tape::new_with_ops(Box::new(ops));
            let x = embedding(&tape).transpose(1, 2).unwrap();
            let nodes = head(&tape, &x, Head::Full, &mut vec![]);
            let y = nodes[3];
            if read_first {
                assert!(y.to_tensor().host_slice().iter().all(|v| v.is_nan()));
            } else {
                let err = y.sum(None).err().unwrap();
                assert!(
                    matches!(&err, AutodiffError::Backend(BackendError::KernelLaunchFailed(m)) if m == "small fault"),
                    "{part:?} {err:?}"
                );
            }
            for v in &nodes {
                assert!(v.sum(None).is_err(), "{part:?}");
                assert!(v.relu().sum(None).is_err(), "{part:?}");
                assert!(tape.backward(v).is_err(), "{part:?}");
                assert!(v.to_tensor().host_slice().iter().all(|v| v.is_nan()));
            }
        }
    }
}

/// (逆伝播の間の `download_many` の回数, 両辺の勾配の bit 列)。両辺とも確定済みの葉。
fn matmul_grads(
    dims: [usize; 3],
    transposed: bool,
    forward: Forward,
    small: Small,
) -> Result<(usize, Vec<Vec<u32>>), AutodiffError> {
    let [m, k, n] = dims;
    let (mut ops, c) = gated(spoof());
    (ops.forward, ops.small) = (forward, small);
    let tape = Tape::new_with_ops(Box::new(ops));
    let b = tape.var(&Tensor::new(fill(2, k * n), &[k, n]).unwrap());
    let (a, lhs);
    if transposed {
        a = tape.var(&Tensor::new(fill(1, m * k), &[k, m]).unwrap());
        lhs = a.transpose(0, 1).unwrap();
    } else {
        a = tape.var(&Tensor::new(fill(1, m * k), &[m, k]).unwrap());
        lhs = a;
    }
    let y = lhs.matmul(&b).unwrap();
    let grads = tape.backward(&y.mul(&y).unwrap().sum(None).unwrap())?;
    let bits = [a, b].map(|v| bits_of(grads.get(&v).unwrap().unwrap()));
    Ok((c.calls.load(Ordering::SeqCst), bits.to_vec()))
}

/// rank 2 の matmul の逆伝播 2 本は 1 回の読み戻しで済み、1 本ずつ待つ版と bit 一致する。
#[test]
fn matmul_backward_shares_one_wait() {
    // (形, 左辺が転置の view か, まとめて読み戻す回数)。別のカーネルになりうる形はまとめない。
    for (dims, transposed, calls) in [
        ([64, 384, 4], false, 1),
        ([7, 5, 3], false, 1),
        ([7, 5, 3], true, 0),
        ([1, 5, 3], false, 0),
        ([7, 1, 3], false, 0),
        ([7, 5, 1], false, 0),
        ([1, 1, 1], false, 0),
    ] {
        let run = |forward, small| matmul_grads(dims, transposed, forward, small).unwrap();
        let (none, want) = run(Forward::Off, Small::Ok);
        assert_eq!(none, 0);
        assert_eq!(
            run(Forward::Ok, Small::Ok),
            (calls, want.clone()),
            "{dims:?}"
        );
        // 1 本目だけ積まれた場合は、捨てた 1 本の失敗も結果に影響しない。
        for small in [
            Small::Unsupported(Part::MatmulVjpLhs),
            Small::Unsupported(Part::MatmulVjpRhs),
            Small::LhsFailsRhsUnsupported,
        ] {
            assert_eq!(
                run(Forward::Ok, small),
                (0, want.clone()),
                "{dims:?} {small:?}"
            );
        }
    }
}

/// 2 本のどちらかの GPU の失敗は `backward` の `Err` になる。
#[test]
fn matmul_backward_failure_surfaces() {
    for part in [Part::MatmulVjpLhs, Part::MatmulVjpRhs] {
        let small = Small::FailsLater(part);
        let err = matmul_grads([7, 5, 3], false, Forward::Ok, small).unwrap_err();
        assert!(
            matches!(&err, AutodiffError::Backend(BackendError::KernelLaunchFailed(m)) if m == "small fault"),
            "{part:?}: {err:?}"
        );
    }
}
