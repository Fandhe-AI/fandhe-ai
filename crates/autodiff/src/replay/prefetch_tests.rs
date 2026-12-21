//! 次 step の準備の前倒し（先読み・submit/finish）の単体テスト（合成 `BackendOps`）。
//!
//! 乱数はグローバルで並列テストと共有されるため、ここでは bit 一致は見ない（eager との一致は
//! backend-cpu の `replay_c3_cpu`）。置き場の使用・破棄・呼び出しの順・状態の巻き戻しを見る。

use fandhe_ai_tensor_core::Tensor;

use super::diag_tests::inputs;
use super::run::{MaskInput, PostUpdate, StepInput};
use super::run_tests::{Fixture, Inject, ReplayTestOps, fixture, snapshot_of};
use super::set::{PrefetchOutcome, ReplaySet, SetStep, SetSubmit};
use super::tests::{Cfg, adamw};
use crate::nn::optim::AdamW;

struct Rig {
    ops: ReplayTestOps,
    set: ReplaySet,
    opt: AdamW,
    ids: Tensor<i32>,
    masks: Vec<Tensor<f32>>,
    targets: Tensor<i32>,
}

type Case = (&'static str, Tensor<i32>, Vec<Tensor<f32>>, Tensor<i32>);

fn rig(prefetch: bool) -> Rig {
    let Fixture {
        ops,
        state,
        runner,
        opt,
        ids,
        masks,
        targets,
        ..
    } = fixture(true, PostUpdate::default());
    let mut set = ReplaySet::new(4).unwrap().with_prefetch_for_test(prefetch);
    set.install_for_test(state, runner);
    Rig {
        ops,
        set,
        opt,
        ids,
        masks,
        targets,
    }
}

fn mk<'a>(
    ids: &'a Tensor<i32>,
    masks: &'a [Tensor<f32>],
    targets: &'a Tensor<i32>,
    lr: f32,
) -> StepInput<'a> {
    StepInput {
        ids,
        masks: MaskInput::Additive(masks),
        targets,
        lr,
        weight_decay: 0.01,
    }
}

fn applied(s: SetStep) -> f32 {
    match s {
        SetStep::Applied { loss } => loss,
        other => panic!("expected Applied, got {other:?}"),
    }
}

fn i32_data(t: &Tensor<i32>) -> Vec<i32> {
    t.contiguous().as_slice().unwrap().to_vec()
}

fn step_count(set: &mut ReplaySet) -> u64 {
    set.state_for_test().unwrap().scalars().step_count
}

fn discarded(r: &Rig, why: &str) -> usize {
    r.set
        .prefetch_counters()
        .discarded
        .iter()
        .find(|(k, _)| *k == why)
        .map_or(0, |(_, n)| *n)
}

#[test]
fn the_new_entries_are_rejected_when_prefetch_is_off_and_step_is_unchanged() {
    let mut r = rig(false);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    assert!(r.set.submit(&r.ops, &inp).is_err());
    assert!(r.set.finish(&r.ops).is_err());
    assert!(r.set.prefetch(&inp).is_err());
    assert!(r.set.step_with_lookahead(&r.ops, &inp, Some(&inp)).is_err());
    assert_eq!(r.ops.sync_calls.get(), 0, "rejected before any work");

    applied(r.set.step(&r.ops, &inp).unwrap());
    assert_eq!(*r.ops.log.borrow(), ["sync", "sync"], "no early submit");
    assert_eq!(r.set.counters().waits_last_step, 2);
    let c = r.set.prefetch_counters();
    assert_eq!((c.staged, c.hits, c.discarded.len()), (0, 0, 0));
}

#[test]
fn lookahead_commits_cb2_early_then_waits_once_more_and_the_staged_input_is_used() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    let l = r.set.step_with_lookahead(&r.ops, &inp, Some(&inp)).unwrap();
    assert!(applied(l).is_finite());
    assert_eq!(*r.ops.log.borrow(), ["sync", "submit", "sync"]);
    assert_eq!(r.set.counters().waits_last_step, 2);
    assert_eq!(r.set.counters().batches_last_step, 2);
    assert_eq!(r.set.prefetch_counters().staged, 1);

    // lr だけが違う入力でも置き場は使える（lr・wd は入口の `prepare_adamw` が読む）。
    let next = mk(&r.ids, &r.masks, &r.targets, 2e-2);
    applied(r.set.step(&r.ops, &next).unwrap());
    let c = r.set.prefetch_counters();
    assert_eq!((c.staged, c.hits), (1, 1));
    assert_eq!(r.set.counters().waits_last_step, 2);
    assert_eq!(
        *r.ops.log.borrow(),
        ["sync", "submit", "sync", "sync", "sync"],
        "a plain step never commits early"
    );
    assert_eq!(step_count(&mut r.set), 2);
}

#[test]
fn a_staged_input_that_differs_is_discarded_and_the_input_is_checked_again() {
    let vocab = Cfg::default().vocab as i32;
    let mut r = rig(true);
    let base = (r.ids.clone(), r.masks.clone(), r.targets.clone());
    let ids2 = Tensor::new(
        i32_data(&base.0).iter().map(|v| (v + 1) % vocab).collect(),
        base.0.shape(),
    )
    .unwrap();
    let mut t2 = i32_data(&base.2);
    t2[0] = (t2[0] + 1) % Cfg::default().classes as i32;
    let targets2 = Tensor::new(t2, base.2.shape()).unwrap();
    let mut m2 = base.1.clone();
    let mut d = m2[0].contiguous().as_slice().unwrap().to_vec();
    d[0] = if d[0] == 0.0 {
        fandhe_ai_tensor_core::conv_pool_ref::PAD_FILL
    } else {
        0.0
    };
    m2[0] = Tensor::new(d, m2[0].shape()).unwrap();

    let cases: [Case; 3] = [
        ("ids", ids2, base.1.clone(), base.2.clone()),
        ("targets", base.0.clone(), base.1.clone(), targets2),
        ("mask", base.0.clone(), m2, base.2.clone()),
    ];
    for (n, (what, ids, masks, targets)) in cases.iter().enumerate() {
        let a = mk(&base.0, &base.1, &base.2, 1e-2);
        let b = mk(ids, masks, targets, 1e-2);
        assert_eq!(
            r.set.prefetch(&a).unwrap(),
            PrefetchOutcome::Staged,
            "{what}"
        );
        applied(r.set.step(&r.ops, &b).unwrap());
        assert_eq!(r.set.prefetch_counters().hits, 0, "{what}");
        assert_eq!(discarded(&r, "mismatch"), n + 1, "{what}");
    }
}

#[test]
fn an_invalid_next_input_is_not_staged_and_does_not_touch_the_current_step() {
    let vocab = Cfg::default().vocab as i32;
    let mut r = rig(true);
    let mut bad = i32_data(&r.ids);
    bad[0] = vocab;
    let bad = Tensor::new(bad, r.ids.shape()).unwrap();
    let good = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    let next = mk(&bad, &r.masks, &r.targets, 1e-2);

    applied(
        r.set
            .step_with_lookahead(&r.ops, &good, Some(&next))
            .unwrap(),
    );
    assert_eq!(step_count(&mut r.set), 1, "the current step is applied");
    assert_eq!(discarded(&r, "invalid_input"), 1);
    assert_eq!(r.set.prefetch_counters().staged, 0);

    // 次の入口が同じ検査を `NotRun` で返す。計画も状態も無傷。
    assert!(r.set.step(&r.ops, &next).is_err());
    assert_eq!(
        r.set.counters().fallbacks,
        vec![("not_run", 1)],
        "reported as not_run"
    );
    applied(r.set.step(&r.ops, &good).unwrap());
    assert_eq!(step_count(&mut r.set), 2);
}

#[test]
fn a_shape_no_plan_accepts_is_not_staged() {
    let mut r = rig(true);
    let ids = Tensor::new(vec![0i32; 3], &[1, 3]).unwrap();
    let next = mk(&ids, &r.masks, &r.targets, 1e-2);
    assert_eq!(
        r.set.prefetch(&next).unwrap(),
        PrefetchOutcome::Discarded("new_shape")
    );
    assert_eq!(discarded(&r, "new_shape"), 1);
}

#[test]
fn a_diverged_step_drops_the_staged_input_and_restores_the_state() {
    for inject in [Inject::Upstream, Inject::Params, Inject::Moments] {
        let mut r = rig(true);
        let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
        applied(r.set.step(&r.ops, &inp).unwrap());
        let mut opt = adamw(true, 1e-2, 0.01);
        let before = snapshot_of(&r.ops, r.set.state_for_test().unwrap(), &mut opt).unwrap();

        r.ops.inject.set(Some(inject));
        let s = r.set.step_with_lookahead(&r.ops, &inp, Some(&inp)).unwrap();
        assert_eq!(s, SetStep::Diverged);
        assert_eq!(r.set.counters().waits_last_step, 3, "restore adds one wait");
        let c = r.set.prefetch_counters();
        assert_eq!((c.staged, c.hits), (1, 0));
        assert_eq!(discarded(&r, "diverged"), 1);
        let mut opt = adamw(true, 1e-2, 0.01);
        let after = snapshot_of(&r.ops, r.set.state_for_test().unwrap(), &mut opt).unwrap();
        assert_eq!(after, before, "{}", step_count(&mut r.set));

        // 続けて流せる。捨てた置き場は使われない。
        applied(r.set.step(&r.ops, &inp).unwrap());
        assert_eq!(r.set.prefetch_counters().hits, 0);
        assert_eq!(step_count(&mut r.set), 2);
    }
}

#[test]
fn a_step_that_diverges_before_cb2_leaves_nothing_in_flight() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    r.ops.inject.set(Some(Inject::Pooled));
    let s = r.set.submit(&r.ops, &inp).unwrap();
    assert_eq!(s, SetSubmit::Done(SetStep::Diverged));
    assert!(r.set.finish(&r.ops).is_err(), "nothing to finish");
    applied(r.set.step(&r.ops, &inp).unwrap());
}

#[test]
fn while_a_step_is_in_flight_every_other_entry_is_rejected_without_side_effects() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    assert_eq!(r.set.submit(&r.ops, &inp).unwrap(), SetSubmit::InFlight);
    let waits = r.ops.sync_calls.get();

    assert!(r.set.step(&r.ops, &inp).is_err());
    assert!(r.set.submit(&r.ops, &inp).is_err());
    assert!(r.set.step_with_lookahead(&r.ops, &inp, None).is_err());
    assert!(r.set.export(&r.ops, &mut r.opt).is_err());
    assert!(r.set.import(&r.ops, &r.opt, &[]).is_err());
    assert!(r.set.last_grads(&r.ops).is_err());
    assert_eq!(r.ops.sync_calls.get(), waits, "no work was done");

    assert_eq!(r.set.prefetch(&inp).unwrap(), PrefetchOutcome::Staged);
    applied(r.set.finish(&r.ops).unwrap());
    assert_eq!(step_count(&mut r.set), 1);
    assert!(r.set.finish(&r.ops).is_err(), "already finished");
    applied(r.set.step(&r.ops, &inp).unwrap());
    assert_eq!(r.set.prefetch_counters().hits, 1);
}

#[test]
fn export_and_import_drop_the_staged_input() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    applied(r.set.step_with_lookahead(&r.ops, &inp, Some(&inp)).unwrap());
    let params = r.set.export(&r.ops, &mut r.opt).unwrap();
    assert_eq!(discarded(&r, "export"), 1);
    r.set.import(&r.ops, &r.opt, &params).unwrap();

    assert_eq!(r.set.prefetch(&inp).unwrap(), PrefetchOutcome::Staged);
    r.set.import(&r.ops, &r.opt, &params).unwrap();
    assert_eq!(discarded(&r, "import"), 1);
    applied(r.set.step(&r.ops, &inp).unwrap());
    assert_eq!(r.set.prefetch_counters().hits, 0);
}

#[test]
fn a_failed_finish_poisons_and_drops_everything_it_held() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    // 待ちは 1 回目（cb1）が通り、2 回目（cb2）が失敗する。
    r.ops.fail_sync_at.set(Some(r.ops.sync_calls.get() + 2));
    assert!(r.set.step_with_lookahead(&r.ops, &inp, Some(&inp)).is_err());
    assert_eq!(r.set.counters().fallbacks, vec![("poisoned", 1)]);
    assert_eq!(discarded(&r, "reset"), 1);
    assert_eq!(
        r.set.step(&r.ops, &inp).unwrap(),
        SetStep::Unsupported("state_not_imported")
    );
    assert!(r.set.finish(&r.ops).is_err(), "nothing is in flight");
}

#[test]
fn submit_without_a_resident_state_does_nothing_and_has_nothing_to_finish() {
    let r = rig(true);
    let mut set = ReplaySet::new(4).unwrap().with_prefetch_for_test(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    assert_eq!(
        set.submit(&r.ops, &inp).unwrap(),
        SetSubmit::Done(SetStep::Unsupported("state_not_imported"))
    );
    assert!(set.finish(&r.ops).is_err());
    assert_eq!(r.ops.sync_calls.get(), 0);
}

#[test]
fn try_record_drops_the_staged_input_and_is_rejected_while_in_flight() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    let rec = inputs();
    let opt = adamw(true, 1e-2, 0.01);

    assert_eq!(r.set.submit(&r.ops, &inp).unwrap(), SetSubmit::InFlight);
    assert!(r.set.try_record(&r.ops, &rec.record(&opt)).is_err());
    assert_eq!(
        discarded(&r, "record"),
        0,
        "rejected before touching anything"
    );
    applied(r.set.finish(&r.ops).unwrap());

    assert_eq!(r.set.prefetch(&inp).unwrap(), PrefetchOutcome::Staged);
    // 結果（採否）は問わない。呼ぶ時点で置き場は捨てられる。
    let _ = r.set.try_record(&r.ops, &rec.record(&opt));
    assert_eq!(discarded(&r, "record"), 1);
}

/// マスクの先読みはホストの置き場に載せるだけで、デバイスの部品も待ちも早期投入も呼ばない
/// （`prefetch` は `BackendOps` を受け取らない。実行中の cb が読むバッファへは書かない）。
/// グローバル RNG の値は並列テストと共有されるため、一致の検査は backend-cpu の `replay_c3_cpu` が持つ。
#[test]
fn the_mask_prefetch_only_fills_the_host_slot_and_never_calls_the_device() {
    let mut r = rig(true);
    let inp = mk(&r.ids, &r.masks, &r.targets, 1e-2);
    assert_eq!(r.set.submit(&r.ops, &inp).unwrap(), SetSubmit::InFlight);
    let (parts, log) = (r.ops.part_calls(), r.ops.log.borrow().clone());
    assert_eq!(r.set.prefetch(&inp).unwrap(), PrefetchOutcome::Staged);
    assert_eq!(r.ops.part_calls(), parts, "no device part");
    assert_eq!(*r.ops.log.borrow(), log, "no wait and no submit");
    let c = r.set.prefetch_counters();
    assert_eq!((c.mask_staged, c.mask_used), (1, 0));
    applied(r.set.finish(&r.ops).unwrap());
    // 載せたマスクは次の step の入口で消費される（使うか捨てるかは RNG の状態次第）。
    applied(r.set.step(&r.ops, &inp).unwrap());
    let c = r.set.prefetch_counters();
    assert_eq!(
        c.mask_used + c.mask_discarded.iter().map(|(_, n)| n).sum::<usize>(),
        1
    );
}
