//! `Var::conv1d` が CPU で転置 view 入力を実体化せず im2col へ渡す経路の受け入れテスト。
//! 共有入力 `emb.transpose(1, 2)` を k=3/5/7 の 3 層へ渡し、contiguous 入力の tape と
//! 順伝播出力・dx・dw・db が bit 一致すること、`Op::Contiguous` が積まれないことを固定する。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Device, Tensor, TypedOps};

/// device だけ非 CPU を名乗る `BackendOps`（`Var::conv1d` の非 CPU 分岐を Linux で通す）。
struct SpoofGpu(CpuBackendOps);

impl BackendOps for SpoofGpu {
    fn device(&self) -> Device {
        Device::Cuda(0)
    }
    fn typed_ops_f64(&self) -> Option<&dyn TypedOps<f64>> {
        None
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::gemm(&self.0, a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::add(&self.0, a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::mul(&self.0, a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::relu(&self.0, a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::exp(&self.0, a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::tanh(&self.0, a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::sum(&self.0, a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        BackendOps::max(&self.0, a, dim)
    }
}

const N: usize = 3;
const L: usize = 17;
const E: usize = 6;
const COUT: usize = 4;
const KS: [usize; 3] = [3, 5, 7];

fn leaf(seed: u64, shape: &[usize]) -> Tensor<f32> {
    let numel: usize = shape.iter().product();
    Tensor::new(Xorshift64Star::new(seed).fill_vec(numel), shape).expect("shape 一致")
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

struct Run {
    outs: Vec<Vec<u32>>,
    dx_emb: Vec<u32>,
    dws: Vec<Vec<u32>>,
    dbs: Vec<Vec<u32>>,
    nodes: usize,
}

/// `strided = true`: `emb [N, L, E]` を `transpose(1, 2)`。false: 同じ値を `[N, E, L]` の
/// contiguous leaf として渡す（dx は `[N, L, E]` へ戻して返す）。
fn run(strided: bool, tape: &Tape) -> Run {
    let emb_data = leaf(1, &[N, L, E]);
    let emb = tape.var(&emb_data);
    let emb_t_leaf = tape.var(&emb_data.transpose(1, 2).unwrap().contiguous());
    let x = if strided {
        emb.transpose(1, 2).unwrap()
    } else {
        emb_t_leaf
    };
    let mut ws = Vec::new();
    let mut bs = Vec::new();
    let mut loss: Option<fandhe_ai_autodiff::Var<'_>> = None;
    let mut outs = Vec::new();
    for (i, &k) in KS.iter().enumerate() {
        let w = tape.var(&leaf(10 + i as u64, &[COUT, E, k]));
        let b = tape.var(&leaf(20 + i as u64, &[COUT]));
        let y = x.conv1d(&w, Some(&b), 1, k / 2, 1, 1).unwrap();
        outs.push(bits(&y.to_tensor()));
        let s = y.sum(None).unwrap();
        loss = Some(match loss {
            None => s,
            Some(acc) => acc.add(&s).unwrap(),
        });
        ws.push(w);
        bs.push(b);
    }
    let nodes = tape.len();
    let grads = tape.backward(&loss.unwrap()).unwrap();
    let dx = if strided {
        grads.get(&emb).unwrap().expect("到達する").clone()
    } else {
        grads
            .get(&emb_t_leaf)
            .unwrap()
            .expect("到達する")
            .transpose(1, 2)
            .unwrap()
    };
    Run {
        outs,
        dx_emb: bits(&dx),
        dws: ws
            .iter()
            .map(|w| bits(grads.get(w).unwrap().expect("到達する")))
            .collect(),
        dbs: bs
            .iter()
            .map(|b| bits(grads.get(b).unwrap().expect("到達する")))
            .collect(),
        nodes,
    }
}

#[test]
fn strided_input_matches_contiguous_input_bit_exact() {
    let v = run(true, &cpu_tape());
    let d = run(false, &cpu_tape());
    assert_eq!(v.outs, d.outs, "forward");
    assert_eq!(v.dx_emb, d.dx_emb, "dx");
    assert_eq!(v.dws, d.dws, "dw");
    assert_eq!(v.dbs, d.dbs, "db");
}

#[test]
fn strided_input_pushes_no_contiguous_node() {
    // view 側は `Transpose` が 1 つ増えるだけ。`Op::Contiguous` が層ごとに積まれれば 3 以上差が付く。
    let v = run(true, &cpu_tape());
    let d = run(false, &cpu_tape());
    assert_eq!(v.nodes, d.nodes + 1);
}

fn cpu_tape() -> Tape {
    Tape::new_with_ops(Box::new(CpuBackendOps::new()))
}

fn spoof_tape() -> Tape {
    Tape::new_with_ops(Box::new(SpoofGpu(CpuBackendOps::new())))
}

#[test]
fn non_cpu_tape_shares_one_contiguous_node_and_matches_bit_exact() {
    let v = run(true, &spoof_tape());
    let d = run(false, &spoof_tape());
    assert_eq!(v.outs, d.outs, "forward");
    assert_eq!(v.dx_emb, d.dx_emb, "dx");
    assert_eq!(v.dws, d.dws, "dw");
    assert_eq!(v.dbs, d.dbs, "db");
    // Transpose 1 + 共有 Contiguous 1。層ごとに積まれれば +4 になる。
    assert_eq!(v.nodes, d.nodes + 2);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn metal_tape_shares_one_contiguous_node_and_matches_bit_exact() {
    let mk = || Tape::new_with_ops(Box::new(fandhe_ai_backend_metal::MetalBackendOps::new()));
    let v = run(true, &mk());
    let d = run(false, &mk());
    assert_eq!(v.outs, d.outs, "forward");
    assert_eq!(v.dx_emb, d.dx_emb, "dx");
    assert_eq!(v.dws, d.dws, "dw");
    assert_eq!(v.dbs, d.dbs, "db");
    assert_eq!(v.nodes, d.nodes + 2);
}
