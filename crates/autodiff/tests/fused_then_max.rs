//! `BackendOps::run_fused_then_max`（イシュー #4896）を経由する `relu → マスク加算 → max` の検証。
//! 融合経路と従来経路（既定 `Unsupported`）で出力・勾配・中間 Add ノードの値が bit 一致し、
//! 往復が融合側で 1 回に収まること、契約違反・非 `Unsupported` エラーが握りつぶされないことを固定する。

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use fandhe_ai_autodiff::Tape;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Device, FusedOpKind, FusionPlan, Tensor};

#[derive(Clone, Copy)]
enum Mode {
    /// 自前の relu・add・max で組み合わせて返す。
    Fused,
    /// 既定どおり `Unsupported`。
    Unsupported,
    /// `KernelLaunchFailed`。
    Fail,
    /// 契約違反の shape を返す。
    BadShape,
}

#[derive(Default)]
struct Counts {
    fused_then_max: AtomicUsize,
    relu: AtomicUsize,
    add: AtomicUsize,
    max: AtomicUsize,
}

struct MockOps {
    inner: common::NaiveOps,
    mode: Mode,
    counts: Arc<Counts>,
}

impl BackendOps for MockOps {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.counts.add.fetch_add(1, Ordering::SeqCst);
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.counts.relu.fetch_add(1, Ordering::SeqCst);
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
        self.counts.max.fetch_add(1, Ordering::SeqCst);
        self.inner.max(a, dim)
    }
    fn run_fused_then_max(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        dim: Option<usize>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        self.counts.fused_then_max.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            Mode::Unsupported => Err(BackendError::Unsupported("mock".into())),
            Mode::Fail => Err(BackendError::KernelLaunchFailed("mock failure".into())),
            Mode::BadShape => {
                let t = Tensor::new(vec![0.0; 1], &[1]).unwrap();
                Ok((t.clone(), t))
            }
            Mode::Fused => {
                // 葉の添字順は作成順に依存するため、plan を構造どおりに評価する。
                let mut values: Vec<Tensor<f32>> = Vec::new();
                for kind in plan.ops() {
                    let v = match kind {
                        FusedOpKind::Input { leaf_index } => leaves[leaf_index].clone(),
                        FusedOpKind::Add { lhs, rhs } => {
                            self.inner.add(&values[lhs], &values[rhs])?
                        }
                        FusedOpKind::Relu { input } => self.inner.relu(&values[input])?,
                        _ => return Err(BackendError::Unsupported("mock: op".into())),
                    };
                    values.push(v);
                }
                let y = values
                    .last()
                    .cloned()
                    .ok_or_else(|| BackendError::Unsupported("empty".into()))?;
                let m = self.inner.max(&y, dim)?;
                Ok((y, m))
            }
        }
    }
}

struct Run {
    max_out: Vec<f32>,
    add_value: Vec<f32>,
    grad_x: Vec<f32>,
}

fn x_data() -> Vec<f32> {
    // [2,3,4]。負値・0・同値・全行負値を含む。
    vec![
        0.5, -1.0, 2.0, 0.0, -3.0, -0.5, 1.5, 1.5, 0.25, 4.0, -2.0, 0.0, //
        -1.0, -2.0, -3.0, -4.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0,
    ]
}

fn mask_data() -> Vec<f32> {
    // [2,1,4]。-1e9 のパディングを含む。
    vec![0.0, 0.0, -1.0e9, 0.0, 0.0, 0.5, 0.0, -1.0e9]
}

fn run(mode: Mode) -> Result<(Run, Arc<Counts>), String> {
    let counts = Arc::new(Counts::default());
    let tape = Tape::new_with_ops(Box::new(MockOps {
        inner: common::NaiveOps,
        mode,
        counts: counts.clone(),
    }));
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let mask = tape.var(&Tensor::new(mask_data(), &[2, 1, 4]).unwrap());
    let y = x.relu().add(&mask).map_err(|e| e.to_string())?;
    let m = y.max(Some(2)).map_err(|e| e.to_string())?;
    let loss = m.sum(None).map_err(|e| e.to_string())?;
    let grads = tape.backward(&loss).map_err(|e| e.to_string())?;
    let gx = grads
        .get(&x)
        .map_err(|e| e.to_string())?
        .ok_or("no grad")?
        .contiguous();
    let run = Run {
        max_out: m.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        add_value: y.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        grad_x: gx.as_slice().unwrap().to_vec(),
    };
    Ok((run, counts))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn fused_then_max_matches_per_op_bit_for_bit() {
    let (fused, fc) = run(Mode::Fused).unwrap();
    let (base, bc) = run(Mode::Unsupported).unwrap();
    assert_eq!(bits(&fused.max_out), bits(&base.max_out));
    assert_eq!(bits(&fused.add_value), bits(&base.add_value));
    assert_eq!(bits(&fused.grad_x), bits(&base.grad_x));
    // 融合側は専用エントリ 1 回で、per-op の max は呼ばれない（relu は逆伝播のマスク計算で呼ばれうる）。
    assert_eq!(fc.fused_then_max.load(Ordering::SeqCst), 1);
    assert_eq!(fc.max.load(Ordering::SeqCst), 0);
    // 従来経路は per-op を通る。
    assert_eq!(bc.fused_then_max.load(Ordering::SeqCst), 1);
    assert_eq!(bc.max.load(Ordering::SeqCst), 1);
    assert!(bc.relu.load(Ordering::SeqCst) >= 1);
}

#[test]
fn non_unsupported_error_propagates() {
    let err = run(Mode::Fail).err().expect("must fail");
    assert!(err.contains("mock failure"), "{err}");
}

#[test]
fn shape_contract_violation_is_typed_error() {
    let err = run(Mode::BadShape).err().expect("must fail");
    assert!(err.contains("shape contract violation"), "{err}");
}

#[test]
fn materialized_input_skips_fused_entry() {
    let counts = Arc::new(Counts::default());
    let tape = Tape::new_with_ops(Box::new(MockOps {
        inner: common::NaiveOps,
        mode: Mode::Fused,
        counts: counts.clone(),
    }));
    let x = tape.var(&Tensor::new(x_data(), &[2, 3, 4]).unwrap());
    let mask = tape.var(&Tensor::new(mask_data(), &[2, 1, 4]).unwrap());
    let y = x.relu().add(&mask).unwrap();
    let _ = y.to_tensor(); // 先に実体化
    let _ = y.max(Some(2)).unwrap();
    assert_eq!(counts.fused_then_max.load(Ordering::SeqCst), 0);
    assert_eq!(counts.max.load(Ordering::SeqCst), 1);
}
