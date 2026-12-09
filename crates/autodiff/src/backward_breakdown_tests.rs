//! 逆伝播の段別計測（`backward_breakdown`）の単体テスト。

#![cfg(test)]

use crate::backward_breakdown::{
    __diagnostic_backward_breakdown_scope, __diagnostic_backward_breakdown_take, BackwardPhase,
    label_from_debug,
};
use crate::tape::Tape;
use crate::test_support::test_ops;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::diag_timer::DiagKind;

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("shape")
}

/// x[2,3] @ w[3,2] → y、y + y（fan-out）→ sum。勾配の bit 列と反復後の累積を返す。
fn run_graph() -> (Vec<u32>, Vec<u32>, usize) {
    let tape = Tape::new_with_ops(test_ops());
    let x = tape.var(&t((0..6).map(|v| v as f32 * 0.5 - 1.0).collect(), &[2, 3]));
    let w = tape.var(&t((0..6).map(|v| 0.25 * v as f32 + 0.1).collect(), &[3, 2]));
    let y = x.matmul(&w).expect("matmul");
    let z = y.add(&y).expect("add");
    let loss = z.sum(None).expect("sum");
    let grads = tape.backward(&loss).expect("backward");
    let bits = |v: &crate::var::Var<'_>| -> Vec<u32> {
        grads
            .get(v)
            .expect("get")
            .expect("some")
            .as_slice()
            .expect("contiguous")
            .to_vec()
            .iter()
            .map(|f| f.to_bits())
            .collect()
    };
    let reached = grads.grad_slots().iter().filter(|g| g.is_some()).count();
    (bits(&x), bits(&w), reached)
}

#[test]
fn off_by_default_records_nothing() {
    let _ = __diagnostic_backward_breakdown_take();
    let _ = run_graph();
    let snap = __diagnostic_backward_breakdown_take();
    assert_eq!(snap.calls, 0);
    assert_eq!(snap.total_ns, 0);
    assert!(snap.vjp_by_label.is_empty());
}

#[test]
fn on_counts_phases_and_labels() {
    let _ = __diagnostic_backward_breakdown_take();
    let reached;
    {
        let _g = __diagnostic_backward_breakdown_scope();
        reached = run_graph().2;
    }
    let snap = __diagnostic_backward_breakdown_take();
    assert_eq!(snap.calls, 1);
    assert_eq!(snap.phase_count[BackwardPhase::LossSeed as usize], 1);
    assert_eq!(
        snap.phase_count[BackwardPhase::Vjp as usize],
        reached as u64
    );
    assert_eq!(snap.phase_count[BackwardPhase::AccumulateAdd as usize], 1);
    assert!(snap.phase_count[BackwardPhase::AccumulateMove as usize] >= 1);
    assert_eq!(snap.phase_count[BackwardPhase::Finalize as usize], 1);
    let by_label: u64 = snap.vjp_by_label.iter().map(|s| s.count).sum();
    assert_eq!(by_label, reached as u64);
    assert!(snap.vjp_by_label.iter().any(|s| s.label == "MatMul"));
    assert!(snap.phase_sum_ns() <= snap.total_ns);
}

#[test]
fn on_and_off_gradients_are_bit_identical() {
    let off = run_graph();
    let on = {
        let _g = __diagnostic_backward_breakdown_scope();
        run_graph()
    };
    let _ = __diagnostic_backward_breakdown_take();
    assert_eq!(off, on);
}

#[test]
fn contiguous_inside_a_phase_is_attributed_to_that_phase() {
    let _ = __diagnostic_backward_breakdown_take();
    {
        let _g = __diagnostic_backward_breakdown_scope();
        let tape = Tape::new_with_ops(test_ops());
        let x = tape.var(&t((0..6).map(|v| v as f32).collect(), &[2, 3]));
        let loss = x.mul(&x).expect("mul").sum(None).expect("sum");
        // hook 内で非 contiguous テンソルを実体化させ、Hooks 段へ帰属させる。
        tape.register_backward_hook(&x, |_g| {
            let src = Tensor::new(vec![0.0f32; 6], &[2, 3]).expect("shape");
            let _ = src.transpose(0, 1).expect("transpose").contiguous();
            Ok(())
        })
        .expect("hook");
        let _ = tape.backward(&loss).expect("backward");
    }
    let snap = __diagnostic_backward_breakdown_take();
    let k = DiagKind::ContiguousCopy as usize;
    let in_phases: u64 = snap.phase_inner.iter().map(|i| i.count[k]).sum();
    assert_eq!(in_phases, snap.total_inner.count[k]);
    assert_eq!(
        snap.phase_inner[BackwardPhase::Hooks as usize].count[k],
        1,
        "Hooks 段へ帰属しない"
    );
}

#[test]
fn deferred_elementwise_loss_counts_recompute() {
    let _ = __diagnostic_backward_breakdown_take();
    {
        let _g = __diagnostic_backward_breakdown_scope();
        let tape = Tape::new_with_ops(test_ops());
        let a = tape.var(&t(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
        let b = tape.var(&t(vec![0.5, 1.5, 2.5, 3.5], &[2, 2]));
        let loss = a.mul(&b).expect("mul").relu();
        let _ = tape.backward(&loss).expect("backward");
    }
    let snap = __diagnostic_backward_breakdown_take();
    assert!(snap.total_inner.count[DiagKind::DeferredRecompute as usize] >= 1);
}

#[test]
fn checkpoint_release_is_counted_and_result_matches() {
    let build = |use_ckpt: bool| -> Vec<u32> {
        let tape = Tape::new_with_ops(test_ops());
        let x = tape.var(&t((0..6).map(|v| v as f32 * 0.3).collect(), &[2, 3]));
        let w = tape.var(&t((0..6).map(|v| 0.2 * v as f32 - 0.4).collect(), &[3, 2]));
        let h = if use_ckpt {
            tape.checkpoint(|| x.matmul(&w).and_then(|y| y.add(&y)))
                .expect("ckpt")
        } else {
            x.matmul(&w).and_then(|y| y.add(&y)).expect("plain")
        };
        let loss = h.sum(None).expect("sum");
        let grads = tape.backward(&loss).expect("backward");
        grads
            .get(&x)
            .expect("get")
            .expect("some")
            .as_slice()
            .expect("contiguous")
            .to_vec()
            .iter()
            .map(|f| f.to_bits())
            .collect()
    };
    let off = build(true);
    let _ = __diagnostic_backward_breakdown_take();
    let on = {
        let _g = __diagnostic_backward_breakdown_scope();
        build(true)
    };
    let snap = __diagnostic_backward_breakdown_take();
    assert_eq!(off, on);
    assert!(snap.phase_count[BackwardPhase::CheckpointRelease as usize] >= 1);
    assert_eq!(build(false), on);
}

#[test]
fn backward_accumulate_works_with_breakdown() {
    let _ = __diagnostic_backward_breakdown_take();
    let _g = __diagnostic_backward_breakdown_scope();
    let tape = Tape::new_with_ops(test_ops());
    let x = tape.var(&t(vec![1.0, 2.0, 3.0], &[3]));
    let loss = x.mul(&x).expect("mul").sum(None).expect("sum");
    let mut grads = tape.backward(&loss).expect("backward");
    tape.backward_accumulate(&loss, &mut grads).expect("acc");
    let g = grads
        .get(&x)
        .expect("get")
        .expect("some")
        .as_slice()
        .expect("contiguous")
        .to_vec();
    assert_eq!(g, vec![4.0, 8.0, 12.0]);
    assert_eq!(__diagnostic_backward_breakdown_take().calls, 2);
}

#[test]
fn label_extraction() {
    assert_eq!(label_from_debug("MatMul"), "MatMul");
    assert_eq!(label_from_debug("Add(NodeId(1), NodeId(2))"), "Add");
    assert_eq!(label_from_debug("Conv1d { stride: 1 }"), "Conv1d");
    assert_eq!(label_from_debug(""), "");
}

#[test]
fn end_vjp_extra_adds_time_without_count() {
    use crate::backward_breakdown::{ActiveSink, BreakdownSink};
    use crate::tape::Op;
    let _ = __diagnostic_backward_breakdown_take();
    let _g = __diagnostic_backward_breakdown_scope();
    let mut sink = ActiveSink::new();
    let m = sink.mark();
    sink.end_vjp(&Op::Leaf, m);
    let m = sink.mark();
    sink.end_vjp_extra(&Op::Leaf, m);
    sink.finish();
    let snap = __diagnostic_backward_breakdown_take();
    assert_eq!(snap.phase_count[BackwardPhase::Vjp as usize], 1);
    assert_eq!(snap.vjp_by_label.len(), 1);
    assert_eq!(snap.vjp_by_label[0].count, 1);
}
