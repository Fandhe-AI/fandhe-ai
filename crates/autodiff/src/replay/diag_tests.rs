//! 形ごとの計画・影の突き合わせの単体テスト（合成 `BackendOps`）。bit 一致の正例は backend-cpu のテストが持つ。

use fandhe_ai_tensor_core::Tensor;

use super::Lowering;
use super::diag::__ReplayTrainer;
use super::run::{MaskInput, PostUpdate, StepInput};
use super::run_tests::ReplayTestOps;
use super::set::{RecordInput, RecordOutcome, ReplaySet, SetStep};
use super::tests::{Cfg, adamw, build, tape_of};
use crate::tape::{NodeId, Tape};

pub(super) struct Inputs {
    tape: Tape,
    params: Vec<NodeId>,
    loss: NodeId,
    ids: Tensor<i32>,
    masks: Vec<Tensor<f32>>,
    targets: Tensor<i32>,
    zero_grads: Vec<Tensor<f32>>,
    host_params: Vec<Tensor<f32>>,
}

pub(super) fn inputs() -> Inputs {
    inputs_with(&Cfg::default())
}

fn inputs_with(c: &Cfg) -> Inputs {
    let tape = tape_of(c.mode);
    let (params, loss) = build(&tape, c);
    let (host_params, masks) = {
        let nodes = tape.nodes.borrow();
        let hp: Vec<Tensor<f32>> = params
            .iter()
            .map(|id| nodes[id.0].value.get().expect("param").clone())
            .collect();
        let ms = nodes
            .iter()
            .filter(|n| matches!(n.op, crate::tape::Op::Leaf) && !n.requires_grad)
            .map(|n| n.value.get().expect("mask").clone())
            .collect();
        (hp, ms)
    };
    let ids: Vec<i32> = (0..c.b * c.t)
        .map(|i| ((i * 3 + c.seed) % c.vocab) as i32)
        .collect();
    let targets: Vec<i32> = (0..c.b).map(|i| (i % c.classes) as i32).collect();
    let zero_grads = host_params
        .iter()
        .map(|p| Tensor::new(vec![0.0; p.shape().iter().product()], p.shape()).unwrap())
        .collect();
    Inputs {
        tape,
        params,
        loss,
        ids: Tensor::new(ids, &[c.b, c.t]).unwrap(),
        masks,
        targets: Tensor::new(targets, &[c.b]).unwrap(),
        zero_grads,
        host_params,
    }
}

impl Inputs {
    fn step_input(&self) -> StepInput<'_> {
        StepInput {
            ids: &self.ids,
            masks: MaskInput::Additive(&self.masks),
            targets: &self.targets,
            lr: 1e-2,
            weight_decay: 0.01,
        }
    }

    pub(super) fn record<'a>(&'a self, opt: &'a crate::nn::optim::AdamW) -> RecordInput<'a> {
        RecordInput {
            tape: &self.tape,
            params: &self.params,
            loss: self.loss,
            dropout_p: Some(Cfg::default().p),
            // 影の値とは一致しない eager の値（1 ビットでも違えば拒否される）。
            eager_loss: 0.0,
            eager_grads: &self.zero_grads,
            post_params: &self.host_params,
            opt,
            input: self.step_input(),
            post: PostUpdate::default(),
        }
    }
}

#[test]
fn zero_plans_is_rejected() {
    assert!(ReplaySet::new(0).is_err());
    assert!(__ReplayTrainer::with_max_plans(0).is_err());
    assert!(__ReplayTrainer::with_max_plans(1).is_ok());
}

#[test]
fn a_step_without_a_state_writes_nothing() {
    let ops = ReplayTestOps::new();
    let i = inputs();
    let mut set = ReplaySet::new(4).unwrap();
    let step = set.step(&ops, &i.step_input()).unwrap();
    assert_eq!(step, SetStep::Unsupported("state_not_imported"));
    assert_eq!((ops.part_calls(), ops.sync_calls.get()), (0, 0));
    let _ = set.step(&ops, &i.step_input());
    let c = set.counters();
    assert_eq!(c.fallbacks, vec![("state_not_imported", 2)]);
}

#[test]
fn a_mismatching_shadow_is_rejected_without_adamw() {
    let ops = ReplayTestOps::new();
    let i = inputs();
    let opt = adamw(true, 1e-2, 0.01);
    let mut set = ReplaySet::new(4).unwrap();
    let out = set.try_record(&ops, &i.record(&opt)).unwrap();
    assert_eq!(out, RecordOutcome::Rejected("shadow_mismatch"));

    let c = set.counters();
    assert_eq!(
        (c.plans, c.shadows_matched, c.shadows_mismatched),
        (0, 0, 1)
    );
    assert_eq!(c.fallbacks, vec![("shadow_mismatch", 1)]);
    // 影は逆伝播までで、AdamW も後処理も流さない。待ちは step の計数に入れない。
    let calls = ops.calls.borrow();
    assert!(!calls.contains(&"adam") && !calls.contains(&"fill_rows"));
    assert_eq!((c.waits_total, ops.sync_calls.get()), (0, 2));
    drop(calls);

    // 同じ形の再記録は、影を流さずに拒否する。
    let parts = ops.part_calls();
    let out = set.try_record(&ops, &i.record(&opt)).unwrap();
    assert_eq!(out, RecordOutcome::Rejected("shadow_mismatch_cached"));
    assert_eq!(ops.part_calls(), parts);
}

#[test]
fn invalid_post_rows_and_lengths_are_rejected_before_any_work() {
    use super::run::ZeroRows;
    let ops = ReplayTestOps::new();
    let i = inputs();
    let opt = adamw(true, 1e-2, 0.01);
    let mut set = ReplaySet::new(4).unwrap();
    for (param, rows) in [
        (99usize, 0..1),
        (0, std::ops::Range { start: 5, end: 2 }),
        (0, 0..usize::MAX),
    ] {
        let mut r = i.record(&opt);
        r.post = PostUpdate {
            zero_rows: vec![ZeroRows { param, rows }],
        };
        assert!(set.try_record(&ops, &r).is_err());
    }
    let mut r = i.record(&opt);
    r.eager_grads = &i.zero_grads[..1];
    assert!(set.try_record(&ops, &r).is_err());
    assert_eq!((ops.part_calls(), ops.sync_calls.get()), (0, 0));
}

/// 4 枝は B で下ろせない。自動（最初に B）は eager へ戻さず A で計画を作り、`lowering_unsupported` を数えない。
#[test]
fn auto_builds_an_a_plan_when_b_cannot_lower_the_shape() {
    let four = Cfg {
        ks: vec![3, 5, 3, 3],
        ..Cfg::default()
    };
    let i = inputs_with(&four);
    let opt = adamw(true, 1e-2, 0.01);

    let ops = ReplayTestOps::new();
    let mut auto = ReplaySet::new(4).unwrap();
    auto.auto_first_for_test = Some(Lowering::B);
    // 計画ができたので影まで進み、eager の値と合わず拒否される（`shadow_mismatch`）。
    let out = auto.try_record(&ops, &i.record(&opt)).unwrap();
    assert_eq!(out, RecordOutcome::Rejected("shadow_mismatch"));
    assert_eq!(auto.counters().fallbacks, vec![("shadow_mismatch", 1)]);

    // 明示した B は従来どおり、計画を作らず eager へ戻る。
    let ops = ReplayTestOps::new();
    let mut fixed = ReplaySet::with_lowering(4, Lowering::B).unwrap();
    let out = fixed.try_record(&ops, &i.record(&opt)).unwrap();
    assert_eq!(out, RecordOutcome::Rejected("lowering_unsupported"));
    assert_eq!(
        fixed.counters().fallbacks,
        vec![("lowering_unsupported", 1)]
    );
}

/// 待ち方は集合の構築時に確定し、記録で作る計画（影の待ちを含む）へ渡る。既定は wait。
#[test]
fn the_wait_mode_of_a_set_reaches_the_shadow_waits() {
    let i = inputs();
    let opt = adamw(true, 1e-2, 0.01);
    for (spin, want) in [(false, (0, 2)), (true, (2, 0))] {
        let ops = ReplayTestOps::new();
        let mut set = ReplaySet::new(4).unwrap().with_wait_spin_for_test(spin);
        let out = set.try_record(&ops, &i.record(&opt)).unwrap();
        assert_eq!(out, RecordOutcome::Rejected("shadow_mismatch"));
        assert_eq!((ops.spin_calls.get(), ops.sync_calls.get()), want, "{spin}");
    }
}

/// 計画が spin の待ちを使うかが計数に出る（診断 JSON の `replay_wait` の根拠）。
#[test]
fn counters_report_the_plans_that_wait_by_spin() {
    for spin in [false, true] {
        let super::run_tests::Fixture { state, runner, .. } =
            super::run_tests::fixture(true, super::run::PostUpdate::default());
        let mut set = ReplaySet::new(4).unwrap();
        set.install_for_test(state, runner.with_wait_spin(spin));
        let c = set.counters();
        assert_eq!((c.plans, c.spin_wait_plans), (1, usize::from(spin)));
    }
}
