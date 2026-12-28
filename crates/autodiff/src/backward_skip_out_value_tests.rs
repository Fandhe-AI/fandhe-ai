//! 出力値を読まない Op の実体化省略（`Op::vjp_reads_out_value`）の単体テスト。

#![cfg(test)]

use crate::backward::SkipOutValueOffGuard;
use crate::backward_breakdown::{
    __diagnostic_backward_breakdown_scope, __diagnostic_backward_breakdown_take, BackwardPhase,
};
use crate::grad;
use crate::tape::{NodeId, Op, Tape, TapeId, TapeNode};
use crate::test_support::test_ops;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::diag_timer::DiagKind;

fn t(data: Vec<f32>, shape: &[usize]) -> Tensor<f32> {
    Tensor::new(data, shape).expect("shape")
}

fn data(n: usize, k: f32, o: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * k + o).sin() * 2.0).collect()
}

fn bits(g: &Tensor<f32>) -> Vec<u32> {
    g.as_slice()
        .expect("contig")
        .iter()
        .map(|f| f.to_bits())
        .collect()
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

/// loss = sum(relu(relu(a + b) * c + d))。a・b・c・d の勾配 bit 列。
fn chain(preload: bool) -> Vec<Vec<u32>> {
    let tape = Tape::new_with_ops(test_ops());
    let a = tape.var(&t(data(12, 0.7, 0.1), &[3, 4]));
    let b = tape.var(&t(data(12, 0.3, 1.0), &[3, 4]));
    let c = tape.var(&t(data(12, 0.9, 2.0), &[3, 4]));
    let d = tape.var(&t(data(12, 0.5, 3.0), &[3, 4]));
    let s = a.add(&b).unwrap();
    let r1 = s.relu();
    let m = r1.mul(&c).unwrap();
    let y = m.add(&d).unwrap();
    let r2 = y.relu();
    let loss = r2.sum(None).unwrap();
    if preload {
        for v in [&s, &r1, &m, &y, &r2] {
            let _ = v.value();
        }
    }
    let g = tape.backward(&loss).unwrap();
    [&a, &b, &c, &d]
        .iter()
        .map(|v| bits(g.get(v).unwrap().unwrap()))
        .collect()
}

#[test]
fn chain_matches_off_and_preloaded() {
    let on = chain(false);
    let off = {
        let _g = SkipOutValueOffGuard::new();
        chain(false)
    };
    assert_eq!(on, off);
    assert_eq!(on, chain(true));
}

/// 遅延 relu `y` を Mul（値を読む）と Add（読まない）の 2 か所で使う。
fn fanout() -> Vec<Vec<u32>> {
    let tape = Tape::new_with_ops(test_ops());
    let a = tape.var(&t(data(8, 0.8, 0.2), &[2, 4]));
    let b = tape.var(&t(data(8, 0.4, 1.5), &[2, 4]));
    let y = a.add(&b).unwrap().relu();
    let p = y.mul(&b).unwrap();
    let q = y.add(&a).unwrap();
    let loss = p.add(&q).unwrap().sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    [&a, &b]
        .iter()
        .map(|v| bits(g.get(v).unwrap().unwrap()))
        .collect()
}

#[test]
fn fanout_matches_off() {
    let on = fanout();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, fanout());
}

fn recompute_count(off: bool) -> u64 {
    let _ = __diagnostic_backward_breakdown_take();
    {
        let _off = off.then(SkipOutValueOffGuard::new);
        let _g = __diagnostic_backward_breakdown_scope();
        let _ = chain(false);
    }
    let snap = __diagnostic_backward_breakdown_take();
    snap.phase_inner[BackwardPhase::NodeMaterialize as usize].count
        [DiagKind::DeferredRecompute as usize]
}

#[test]
fn skip_removes_node_materialize_recompute() {
    assert_eq!(recompute_count(false), 0);
    assert!(recompute_count(true) >= 1);
}

#[test]
fn loss_is_deferred_relu() {
    let run = || {
        let tape = Tape::new_with_ops(test_ops());
        let a = tape.var(&t(data(6, 0.6, 0.3), &[2, 3]));
        let b = tape.var(&t(data(6, 0.2, 0.9), &[2, 3]));
        let loss = a.mul(&b).unwrap().relu();
        let g = tape.backward(&loss).unwrap();
        bits(g.get(&a).unwrap().unwrap())
    };
    let on = run();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, run());
}

#[test]
fn value_after_backward_matches_off() {
    let run = || {
        let tape = Tape::new_with_ops(test_ops());
        let a = tape.var(&t(data(6, 0.6, 0.3), &[2, 3]));
        let b = tape.var(&t(data(6, 0.2, 0.9), &[2, 3]));
        let r = a.add(&b).unwrap().relu();
        let loss = r.sum(None).unwrap();
        let _ = tape.backward(&loss).unwrap();
        bits(&r.value())
    };
    let on = run();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, run());
}

fn repeated_and_accumulate() -> Vec<Vec<u32>> {
    let tape = Tape::new_with_ops(test_ops());
    let a = tape.var(&t(data(6, 0.6, 0.3), &[2, 3]));
    let b = tape.var(&t(data(6, 0.2, 0.9), &[2, 3]));
    let loss = a
        .add(&b)
        .unwrap()
        .relu()
        .mul(&b)
        .unwrap()
        .sum(None)
        .unwrap();
    let g1 = tape.backward(&loss).unwrap();
    let mut g2 = tape.backward(&loss).unwrap();
    tape.backward_accumulate(&loss, &mut g2).unwrap();
    vec![
        bits(g1.get(&a).unwrap().unwrap()),
        bits(g2.get(&a).unwrap().unwrap()),
        bits(g2.get(&b).unwrap().unwrap()),
    ]
}

#[test]
fn repeated_backward_matches_off() {
    let on = repeated_and_accumulate();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, repeated_and_accumulate());
}

fn second_order() -> Vec<Vec<u32>> {
    let tape = Tape::new_with_ops(test_ops());
    let child = Tape::new_with_ops(test_ops());
    let x = tape.var(&t(data(6, 0.6, 0.3), &[2, 3]));
    let w = tape.var(&t(data(6, 0.4, 1.1), &[2, 3]));
    let loss = x
        .add(&w)
        .unwrap()
        .relu()
        .mul(&x)
        .unwrap()
        .mul(&w)
        .unwrap()
        .sum(None)
        .unwrap();
    let cg = tape.backward_create_graph(&loss, &child).unwrap();
    let gx = cg.grad(&x).unwrap().expect("g");
    let first = bits(&gx.value());
    let s = gx.sum(None).unwrap();
    let g2 = child.backward(&s).unwrap();
    let cx = cg.child_var(&x).unwrap().expect("cx");
    vec![first, bits(g2.get(&cx).unwrap().unwrap())]
}

#[test]
fn create_graph_matches_off() {
    let on = second_order();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, second_order());
}

fn checkpointed() -> Vec<u32> {
    let tape = Tape::new_with_ops(test_ops());
    let a = tape.var(&t(data(6, 0.6, 0.3), &[2, 3]));
    let b = tape.var(&t(data(6, 0.2, 0.9), &[2, 3]));
    let h = tape
        .checkpoint(|| a.add(&b)?.relu().mul(&b)?.add(&a))
        .unwrap();
    let loss = h.sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    bits(g.get(&a).unwrap().unwrap())
}

#[test]
fn checkpoint_matches_off() {
    let on = checkpointed();
    let _g = SkipOutValueOffGuard::new();
    assert_eq!(on, checkpointed());
}

/// `vjp_reads_out_value() == false` の Op は out_value の値・shape に依存しない。
#[test]
fn skipped_ops_ignore_out_value() {
    let a = t(data(6, 0.6, 0.3), &[2, 3]);
    let b = t(data(6, 0.2, 0.9), &[2, 3]);
    let g = t(data(6, 0.5, 0.7), &[2, 3]);
    let nodes = vec![leaf_node(a), leaf_node(b)];
    for op in [
        Op::Add(NodeId(0), NodeId(1)),
        Op::Mul(NodeId(0), NodeId(1)),
        Op::Relu(NodeId(0)),
    ] {
        assert!(!op.vjp_reads_out_value());
        let call = |ov: &Tensor<f32>| {
            grad::vjp(
                &op,
                ov,
                &g,
                &nodes,
                &*test_ops(),
                None,
                TapeId::for_test(0),
                0,
            )
            .unwrap()
            .into_iter()
            .map(|(n, c)| (n.0, bits(&c)))
            .collect::<Vec<_>>()
        };
        let real = call(&t(data(6, 1.1, 0.0), &[2, 3]));
        assert_eq!(real, call(&t(vec![f32::NAN; 6], &[2, 3])));
        assert_eq!(real, call(&Tensor::scalar(f32::NAN)));
    }
    assert!(Op::Exp(NodeId(0)).vjp_reads_out_value());
}

#[test]
fn ensure_not_poisoned_reports_flag() {
    let nodes = vec![leaf_node(t(data(6, 0.6, 0.3), &[2, 3]))];
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(0)).is_ok());
    nodes[0].recompute_failed.set(true);
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(0)).is_err());
}

/// 未実体化 view・checkpoint 解放済みノードの祖先の poison も検出する（fail-closed）。
#[test]
fn ensure_not_poisoned_follows_unmaterialized_view_and_released_nodes() {
    let mut view = leaf_node(t(data(6, 0.6, 0.3), &[2, 3]));
    view.op = Op::Reshape { input: NodeId(0) };
    view.value = std::cell::OnceCell::new();
    view.requires_grad = false;
    let mut released = leaf_node(t(data(6, 0.6, 0.3), &[2, 3]));
    released.op = Op::Relu(NodeId(0));
    released.value = std::cell::OnceCell::new();
    released.recompute = true;
    let mut add = leaf_node(t(data(6, 0.6, 0.3), &[2, 3]));
    add.op = Op::Add(NodeId(1), NodeId(2));
    add.value = std::cell::OnceCell::new();
    let nodes = vec![
        leaf_node(t(data(6, 0.6, 0.3), &[2, 3])),
        view,
        released,
        add,
    ];
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(3)).is_ok());
    nodes[0].recompute_failed.set(true);
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(3)).is_err());
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(1)).is_err());
    assert!(crate::tape::ensure_not_poisoned(&nodes, NodeId(2)).is_err());
}
