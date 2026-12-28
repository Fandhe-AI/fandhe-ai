//! `Op::Conv2d` が forward の col を保持し、backward が im2col を再計算しないこと（イシュー #4898）。

#![cfg(test)]

use crate::error::AutodiffError;
use crate::grad::vjp;
use crate::tape::{NodeId, Op, Tape, TapeId, TapeNode};
use crate::test_support::test_ops;
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, Device, Tensor, TypedOps, im2col_out_shape,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `im2col` の呼び出し回数を数えて委譲する。
struct Counting {
    inner: Box<dyn BackendOps + Send>,
    im2col_calls: Arc<AtomicUsize>,
}

fn leaf_node(value: Tensor<f32>) -> TapeNode {
    TapeNode {
        op: Op::Leaf,
        shape: value.shape().to_vec(),
        value: std::cell::OnceCell::from(value),
        lazy_chain_size: 0,
        recompute: false,
        recompute_failed: std::cell::Cell::new(false),
        requires_grad: true,
        fp32_strict: false,
        low_precision: false,
        no_create_graph: false,
        ticket: None,
    }
}

impl BackendOps for Counting {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn typed_ops_f64(&self) -> Option<&dyn TypedOps<f64>> {
        None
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
    fn im2col(&self, x: &Tensor<f32>, p: &Conv2dParams) -> Result<Tensor<f32>, BackendError> {
        self.im2col_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.im2col(x, p)
    }
    fn col2im(
        &self,
        d: &Tensor<f32>,
        shape: &[usize],
        p: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        self.inner.col2im(d, shape, p)
    }
}

fn data(len: usize, seed: f32) -> Vec<f32> {
    (0..len).map(|i| ((i as f32) * 0.37 + seed).sin()).collect()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn t(len_shape: &[usize], seed: f32) -> Tensor<f32> {
    let n = len_shape.iter().product();
    Tensor::new(data(n, seed), len_shape).unwrap()
}

/// (x, w, 出力形, params)。
struct Case {
    x: Vec<usize>,
    w: Vec<usize>,
    params: Conv2dParams,
    bias: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            x: vec![2, 3, 5, 6],
            w: vec![4, 3, 3, 2],
            params: Conv2dParams::new([3, 2], [1, 2], [1, 0], [1, 1], 1).unwrap(),
            bias: true,
        },
        Case {
            x: vec![2, 4, 6, 5],
            w: vec![6, 2, 2, 3],
            params: Conv2dParams::new([2, 3], [1, 1], [0, 1], [1, 2], 2).unwrap(),
            bias: false,
        },
        Case {
            x: vec![3, 4, 1, 12],
            w: vec![3, 4, 1, 5],
            params: Conv2dParams::new([1, 5], [1, 1], [0, 2], [1, 1], 1).unwrap(),
            bias: true,
        },
    ]
}

fn out_shape(c: &Case) -> Vec<usize> {
    fandhe_ai_tensor_core::conv2d_out_shape(&c.x, &c.w, &c.params).unwrap()
}

/// 単体 VJP: `saved_col = Some(im2col(x))` と `None`（再計算）が bit 一致する。
#[test]
fn vjp_with_saved_col_matches_recompute_bits() {
    let ops = test_ops();
    for c in cases() {
        let x = t(&c.x, 0.1);
        let w = t(&c.w, 0.7);
        let cout = c.w[0];
        let os = out_shape(&c);
        let up = t(&os, 1.3);
        let mut nodes = vec![leaf_node(x.clone()), leaf_node(w)];
        if c.bias {
            nodes.push(leaf_node(t(&[cout], 2.0)));
        }
        let col_shape = im2col_out_shape(&c.x, &c.params).unwrap();
        let col = crate::grad::im2col_with_fallback(&*ops, &x, &c.params, &col_shape).unwrap();
        let mk = |saved_col| Op::Conv2d {
            input: NodeId(0),
            weight: NodeId(1),
            bias: c.bias.then_some(NodeId(2)),
            params: c.params.clone(),
            compute_dtype: fandhe_ai_tensor_core::ScalarDType::F32,
            saved_col,
        };
        let run = |op: &Op| {
            let g = vjp(op, &up, &up, &nodes, &*ops, None, TapeId::for_test(0), 0).unwrap();
            g.iter().map(|(id, v)| (id.0, bits(v))).collect::<Vec<_>>()
        };
        assert_eq!(run(&mk(Some(col))), run(&mk(None)));
    }
}

/// shape の合わない `saved_col` は再計算で隠さず fail-closed にする。
#[test]
fn vjp_rejects_mismatched_saved_col() {
    let ops = test_ops();
    let c = &cases()[0];
    let x = t(&c.x, 0.1);
    let w = t(&c.w, 0.7);
    let up = t(&out_shape(c), 1.3);
    let nodes = vec![leaf_node(x), leaf_node(w)];
    let op = Op::Conv2d {
        input: NodeId(0),
        weight: NodeId(1),
        bias: None,
        params: c.params.clone(),
        compute_dtype: fandhe_ai_tensor_core::ScalarDType::F32,
        saved_col: Some(t(&[1, 1, 1, 1], 0.0)),
    };
    let err = vjp(&op, &up, &up, &nodes, &*ops, None, TapeId::for_test(0), 0).unwrap_err();
    assert!(matches!(
        err,
        AutodiffError::Backend(BackendError::ShapeMismatch(_))
    ));
}

fn saved_cols(tape: &Tape) -> Vec<Option<Tensor<f32>>> {
    tape.nodes
        .borrow()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Conv2d { saved_col, .. } => Some(saved_col.clone()),
            _ => None,
        })
        .collect()
}

/// tape 端から端まで: im2col は forward の 1 回だけで、保持を外した参照と bit 一致する。
#[test]
fn tape_backward_reuses_col_and_matches_bits() {
    for c in cases() {
        let calls = Arc::new(AtomicUsize::new(0));
        let tape = Tape::new_with_ops(Box::new(Counting {
            inner: test_ops(),
            im2col_calls: calls.clone(),
        }));
        let x = tape.var(&t(&c.x, 0.1));
        let w = tape.var(&t(&c.w, 0.7));
        let b = tape.var(&t(&[c.w[0]], 2.0));
        let y = x
            .conv2d(
                &w,
                c.bias.then_some(&b),
                c.params.stride(),
                c.params.padding(),
                c.params.dilation(),
                c.params.groups(),
            )
            .unwrap();
        let loss = y.sum(None).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let cols = saved_cols(&tape);
        let col = cols[0].as_ref().expect("合成経路は col を保持する");
        assert_eq!(
            col.shape(),
            im2col_out_shape(&c.x, &c.params).unwrap().as_slice()
        );

        let grads = tape.backward(&loss).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let got = (
            bits(grads.get(&x).unwrap().unwrap()),
            bits(grads.get(&w).unwrap().unwrap()),
            c.bias.then(|| bits(grads.get(&b).unwrap().unwrap())),
        );
        drop(grads);

        // 保持を外して再計算経路にした参照。
        for n in tape.nodes.borrow_mut().iter_mut() {
            if let Op::Conv2d { saved_col, .. } = &mut n.op {
                *saved_col = None;
            }
        }
        let grads = tape.backward(&loss).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let want = (
            bits(grads.get(&x).unwrap().unwrap()),
            bits(grads.get(&w).unwrap().unwrap()),
            c.bias.then(|| bits(grads.get(&b).unwrap().unwrap())),
        );
        assert_eq!(got, want);
    }
}

/// 低精度 forward も col を保持する。
#[test]
fn low_precision_forward_keeps_col() {
    let tape = Tape::new_with_ops(Box::new(crate::test_support::LowPrecisionTestOps));
    let c = &cases()[0];
    let x = tape.var(&t(&c.x, 0.1));
    let w = tape.var(&t(&c.w, 0.7));
    x.conv2d_low_precision(
        &w,
        None,
        c.params.stride(),
        c.params.padding(),
        c.params.dilation(),
        c.params.groups(),
        fandhe_ai_tensor_core::ScalarDType::F16,
    )
    .unwrap();
    assert!(saved_cols(&tape)[0].is_some());
}
