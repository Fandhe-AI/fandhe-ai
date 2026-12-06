//! `Var::conv1d` の転置入力の実体化共有（`Var::contiguous_shared`）のテスト。
//! 非 CPU の device を名乗る `BackendOps` で非 CPU 分岐を通す。

#![cfg(test)]

use crate::tape::{Op, Tape};
use crate::test_support::test_ops;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Device, Tensor, TypedOps};

struct SpoofDevice(Box<dyn BackendOps + Send>, Device);

impl BackendOps for SpoofDevice {
    fn device(&self) -> Device {
        self.1
    }
    fn typed_ops_f64(&self) -> Option<&dyn TypedOps<f64>> {
        None
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.0.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.0.max(a, dim)
    }
}

fn gpu_tape() -> Tape {
    Tape::new_with_ops(Box::new(SpoofDevice(test_ops(), Device::Cuda(0))))
}

fn data(len: usize, seed: f32) -> Vec<f32> {
    (0..len).map(|i| ((i as f32) * 0.37 + seed).sin()).collect()
}

const N: usize = 2;
const L: usize = 12;
const E: usize = 4;
const COUT: usize = 3;
const KS: [usize; 3] = [3, 5, 7];

fn emb() -> Tensor<f32> {
    Tensor::new(data(N * L * E, 0.1), &[N, L, E]).unwrap()
}

fn weight(k: usize) -> Tensor<f32> {
    Tensor::new(data(COUT * E * k, k as f32), &[COUT, E, k]).unwrap()
}

fn contiguous_count(tape: &Tape, input: usize) -> usize {
    tape.nodes
        .borrow()
        .iter()
        .filter(|n| matches!(&n.op, Op::Contiguous { input: i } if i.0 == input))
        .count()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

struct Out {
    ys: Vec<Vec<u32>>,
    dx: Vec<u32>,
    dw: Vec<Vec<u32>>,
    db: Vec<Vec<u32>>,
    n_contig: usize,
}

/// (順伝播 3 出力, dx, dw 3 個, db 3 個, Contiguous 総数)。`shared=false` は従来の演算列。
fn run(shared: bool) -> Out {
    let tape = gpu_tape();
    let e = tape.var(&emb());
    let x = e.transpose(1, 2).unwrap();
    let mut ws = vec![];
    let mut bs = vec![];
    let mut ys = vec![];
    let mut loss: Option<crate::var::Var<'_>> = None;
    for &k in &KS {
        let w = tape.var(&weight(k));
        let b = tape.var(&Tensor::new(data(COUT, 9.0 + k as f32), &[COUT]).unwrap());
        let y = if shared {
            x.conv1d(&w, Some(&b), 1, 1, 1, 1).unwrap()
        } else {
            let x4 = x.contiguous().unwrap().reshape(&[N, E, 1, L]).unwrap();
            let w4 = w.reshape(&[COUT, E, 1, k]).unwrap();
            let y4 = x4.conv2d(&w4, Some(&b), [1, 1], [0, 1], [1, 1], 1).unwrap();
            let lout = y4.shape()[3];
            y4.reshape(&[N, COUT, lout]).unwrap()
        };
        let s = y.sum(None).unwrap();
        loss = Some(match loss {
            None => s,
            Some(acc) => acc.add(&s).unwrap(),
        });
        ys.push(bits(&y.to_tensor()));
        ws.push(w);
        bs.push(b);
    }
    let grads = tape.backward(&loss.unwrap()).unwrap();
    let dx = bits(grads.get(&e).unwrap().unwrap());
    let dw = ws
        .iter()
        .map(|w| bits(grads.get(w).unwrap().unwrap()))
        .collect();
    let db = bs
        .iter()
        .map(|b| bits(grads.get(b).unwrap().unwrap()))
        .collect();
    let n_contig = tape
        .nodes
        .borrow()
        .iter()
        .filter(|n| matches!(n.op, Op::Contiguous { .. }))
        .count();
    Out {
        ys,
        dx,
        dw,
        db,
        n_contig,
    }
}

#[test]
fn shared_contiguous_is_pushed_once_and_matches_legacy_bits() {
    let (s, l) = (run(true), run(false));
    assert_eq!(s.n_contig, 1);
    assert_eq!(l.n_contig, 3);
    assert_eq!(s.ys, l.ys);
    assert_eq!(s.dx, l.dx);
    assert_eq!(s.dw, l.dw);
    assert_eq!(s.db, l.db);
}

#[test]
fn shared_gradient_sums_all_layers_in_legacy_order() {
    // 層ごとの寄与を単独 tape で求め、(g7 + g5) + g3 の順に足した値と共有版 dx が bit 一致する。
    let single = |k: usize| -> Tensor<f32> {
        let tape = gpu_tape();
        let e = tape.var(&emb());
        let x = e.transpose(1, 2).unwrap();
        let w = tape.var(&weight(k));
        let b = tape.var(&Tensor::new(data(COUT, 9.0 + k as f32), &[COUT]).unwrap());
        let loss = x
            .conv1d(&w, Some(&b), 1, 1, 1, 1)
            .unwrap()
            .sum(None)
            .unwrap();
        tape.backward(&loss)
            .unwrap()
            .get(&e)
            .unwrap()
            .unwrap()
            .clone()
    };
    let (g3, g5, g7) = (single(3), single(5), single(7));
    let ops = test_ops();
    let acc = ops.add(&g7, &g5).unwrap();
    let acc = ops.add(&acc, &g3).unwrap();
    assert_eq!(bits(&acc), run(true).dx);
}

#[test]
fn memo_is_validated_and_invalidated() {
    let tape = gpu_tape();
    let e = tape.var(&emb());
    let x = e.transpose(1, 2).unwrap();
    let c1 = x.contiguous_shared().unwrap();
    let c2 = x.contiguous_shared().unwrap();
    assert_eq!(c1.node_id(), c2.node_id());
    assert_eq!(contiguous_count(&tape, x.node_id().0), 1);

    // contiguous な入力は self を返し、表へ登録しない。
    assert_eq!(e.contiguous_shared().unwrap().node_id(), e.node_id());
    assert!(!tape.contiguous_memo.borrow().contains_key(&e.node_id().0));

    // 共有ノードより前へ戻した後は新しく積み直す。
    let point = (x.node_id().0 + 1, None);
    tape.rollback_to(point);
    assert!(tape.contiguous_memo.borrow().is_empty());
    let c3 = x.contiguous_shared().unwrap();
    assert_eq!(contiguous_count(&tape, x.node_id().0), 1);
    assert_eq!(c3.node_id(), c1.node_id());

    // 範囲外の古い項目は使わず捨てる。
    tape.contiguous_memo
        .borrow_mut()
        .insert(x.node_id().0, 10_000);
    let c4 = x.contiguous_shared().unwrap();
    assert_ne!(c4.node_id().0, 10_000);
    assert_eq!(contiguous_count(&tape, x.node_id().0), 2);
}

#[test]
fn reset_clears_memo() {
    let mut tape = gpu_tape();
    {
        let e = tape.var(&emb());
        let x = e.transpose(1, 2).unwrap();
        x.contiguous_shared().unwrap();
    }
    assert!(!tape.contiguous_memo.borrow().is_empty());
    tape.reset();
    assert!(tape.contiguous_memo.borrow().is_empty());
}

#[test]
fn cpu_tape_does_not_materialize() {
    let tape = Tape::new_with_ops(test_ops());
    let e = tape.var(&emb());
    let x = e.transpose(1, 2).unwrap();
    let w = tape.var(&weight(3));
    x.conv1d(&w, None, 1, 1, 1, 1).unwrap();
    assert_eq!(contiguous_count(&tape, x.node_id().0), 0);
}
