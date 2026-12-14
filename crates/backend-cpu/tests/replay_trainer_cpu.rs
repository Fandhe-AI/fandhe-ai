//! `__ReplayTrainer`（影の突き合わせ・形ごとの計画）の CPU 実行。eager は `Tape`・`AdamW`、再生は `CpuBackendOps`。
//! dropout は全体 RNG を使うので、テストは `Mutex` で直列化する。

use std::sync::Mutex;

use fandhe_ai_autodiff::conv_pool_fused::__conv1d_relu_add_max;
use fandhe_ai_autodiff::nn::optim::{AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai_autodiff::{
    __RecordArgs, __RecordOutcome, __ReplayMasks, __ReplayStep, __ReplayStepInput, __ReplayTrainer,
    Reduction, Tape, Var, manual_seed, rand,
};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::conv_pool_ref::PAD_FILL;

const VOCAB: usize = 10;
const D: usize = 8;
const T: usize = 12;
const O: usize = 3;
const KS: [usize; 3] = [3, 5, 3];
const CLASSES: usize = 4;
const P: f32 = 0.3;

fn lock() -> &'static Mutex<()> {
    static L: Mutex<()> = Mutex::new(());
    &L
}

fn vals(len: usize, seed: usize) -> Vec<f32> {
    const TABLE: [f32; 9] = [0.5, -0.5, 1.0, 2.0, -1.0, 1.5, 0.25, -0.25, 0.75];
    (0..len)
        .map(|i| TABLE[(i * 7 + i / 3 + seed * 5) % TABLE.len()] * 0.3)
        .collect()
}

fn tensor(shape: &[usize], seed: usize) -> Tensor<f32> {
    Tensor::new(vals(shape.iter().product(), seed), shape).unwrap()
}

fn contig(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().unwrap().to_vec()
}

fn new_opt() -> AdamW {
    AdamW::new(AdamWConfig {
        lr: 1e-2,
        weight_decay: 0.01,
        ..AdamWConfig::default()
    })
    .unwrap()
}

struct Model {
    params: Vec<Tensor<f32>>,
    opt: AdamW,
}

fn model() -> Model {
    let hidden = O * KS.len();
    let mut params = vec![tensor(&[VOCAB, D], 1)];
    for (i, &k) in KS.iter().enumerate() {
        params.push(tensor(&[O, D, k], 10 * i + 2));
        params.push(tensor(&[O], 10 * i + 3));
    }
    params.push(tensor(&[hidden, CLASSES], 4));
    params.push(tensor(&[CLASSES], 5));
    Model {
        params,
        opt: new_opt(),
    }
}

struct Batch {
    ids: Tensor<i32>,
    targets: Tensor<i32>,
    masks: Vec<Tensor<f32>>,
}

fn batch(b: usize, salt: usize) -> Batch {
    let ids: Vec<i32> = (0..b * T)
        .map(|i| ((i * 3 + salt) % VOCAB) as i32)
        .collect();
    let targets: Vec<i32> = (0..b).map(|i| (i % CLASSES) as i32).collect();
    let masks = KS
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let t_out = T + 2 * (k / 2) + 1 - k;
            let m: Vec<f32> = (0..b * t_out)
                .map(|j| {
                    if j % t_out != 0 && (j * 5 + salt + i).is_multiple_of(3) {
                        PAD_FILL
                    } else {
                        0.0
                    }
                })
                .collect();
            Tensor::new(m, &[b, 1, t_out]).unwrap()
        })
        .collect();
    Batch {
        ids: Tensor::new(ids, &[b, T]).unwrap(),
        targets: Tensor::new(targets, &[b]).unwrap(),
        masks,
    }
}

fn input(b: &Batch) -> __ReplayStepInput<'_> {
    __ReplayStepInput {
        ids: &b.ids,
        masks: __ReplayMasks::Additive(&b.masks),
        targets: &b.targets,
        lr: 1e-2,
        weight_decay: 0.01,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tweak {
    None,
    FlipLossBit,
    FlipGradBit,
    /// 記録済みの形のまま、計画の組み立てが拒否される dropout_p を渡す。
    WrongDropout,
}

/// eager の 1 step。`rec` があれば、更新後に `try_record` を呼ぶ（Tape が生きているうちに）。
fn eager(
    m: &mut Model,
    b: &Batch,
    seed: u64,
    rec: Option<(&mut __ReplayTrainer, &CpuBackendOps, Tweak)>,
) -> (f32, Option<__RecordOutcome>) {
    manual_seed(seed);
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let leaves: Vec<Var> = m.params.iter().map(|p| tape.var(p)).collect();
    let e = leaves[0].embedding(&b.ids, Some(0)).unwrap();
    let x = e.transpose(1, 2).unwrap();
    let mut pooled = Vec::new();
    for (i, &k) in KS.iter().enumerate() {
        let mask = tape.var_no_grad(&b.masks[i]);
        pooled.push(
            __conv1d_relu_add_max(
                &x,
                &leaves[1 + 2 * i],
                Some(&leaves[2 + 2 * i]),
                &mask,
                k / 2,
            )
            .unwrap(),
        );
    }
    let cat = Var::cat(&pooled, 1).unwrap();
    let h = cat.dropout(P, true).unwrap();
    let n = leaves.len();
    let logits = h
        .matmul(&leaves[n - 2])
        .unwrap()
        .add(&leaves[n - 1])
        .unwrap();
    let loss = logits
        .cross_entropy_loss(&b.targets, 1, Reduction::Mean)
        .unwrap();
    let grads = tape.backward(&loss).unwrap();
    let eager_grads: Vec<Tensor<f32>> = leaves
        .iter()
        .map(|v| grads.get(v).unwrap().unwrap().clone())
        .collect();
    let loss_v = contig(&loss.value())[0];
    let pg: Vec<(&Tensor<f32>, &Tensor<f32>)> = m.params.iter().zip(&eager_grads).collect();
    let mut new = m.opt.step(&pg).unwrap();
    let mut emb = contig(&new[0]);
    emb[..D].fill(0.0);
    new[0] = Tensor::new(emb, &[VOCAB, D]).unwrap();
    m.params = new;

    let outcome = rec.map(|(tr, ops, tweak)| {
        let mut grads_in = eager_grads.clone();
        let mut loss_in = loss_v;
        match tweak {
            Tweak::None | Tweak::WrongDropout => {}
            Tweak::FlipLossBit => loss_in = f32::from_bits(loss_v.to_bits() ^ 1),
            Tweak::FlipGradBit => {
                let mut g = contig(&grads_in[0]);
                g[D + 1] = f32::from_bits(g[D + 1].to_bits() ^ 1);
                grads_in[0] = Tensor::new(g, &[VOCAB, D]).unwrap();
            }
        }
        let pv: Vec<&Var> = leaves.iter().collect();
        // 影・計画の組み立ては全体 RNG を引かない（記録の前後で乱数列が進まない）。
        manual_seed(99);
        let out = tr
            .try_record(
                ops,
                __RecordArgs {
                    params: &pv,
                    loss: &loss,
                    dropout_p: Some(if tweak == Tweak::WrongDropout {
                        P + 0.25
                    } else {
                        P
                    }),
                    eager_loss: loss_in,
                    eager_grads: &grads_in,
                    post_params: &m.params,
                    opt: &m.opt,
                    input: input(b),
                    zero_rows: &[(0, 0..1)],
                },
            )
            .unwrap();
        let after = contig(&rand(&[4]).unwrap());
        manual_seed(99);
        assert_eq!(
            after,
            contig(&rand(&[4]).unwrap()),
            "try_record consumed RNG"
        );
        out
    });
    (loss_v, outcome)
}

fn bits_of(t: &Tensor<f32>) -> Vec<u32> {
    contig(t).iter().map(|v| v.to_bits()).collect()
}

fn applied(s: __ReplayStep) -> f32 {
    match s {
        __ReplayStep::Applied { loss } => loss,
        other => panic!("expected Applied, got {other:?}"),
    }
}

fn fallback_count(tr: &__ReplayTrainer, why: &str) -> usize {
    tr.counters()
        .fallbacks
        .iter()
        .find(|(k, _)| *k == why)
        .map_or(0, |(_, n)| *n)
}

#[test]
fn matching_shadow_is_accepted_and_the_state_equals_eager() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let mut m = model();
    let mut tr = __ReplayTrainer::new();
    let b8 = batch(8, 1);
    let (_, out) = eager(&mut m, &b8, 7, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Accepted));
    assert_eq!(tr.counters().shadows_matched, 1);
    assert_eq!(tr.counters().plans, 1);
    // 影が書いた勾配は eager と同じ形で取り出せる。
    assert_eq!(tr.last_grads(&ops).unwrap().len(), m.params.len());

    // 記録直後の常駐状態は、eager の更新後の params と AdamW の状態に一致する。
    let mut back = new_opt();
    let params = tr.export(&ops, &mut back).unwrap();
    for (a, b) in params.iter().zip(&m.params) {
        assert_eq!(bits_of(a), bits_of(b));
    }
    let (want, got) = (m.opt.state_dict().unwrap(), back.state_dict().unwrap());
    assert_eq!(want.len(), got.len());
    for (k, v) in &want {
        assert_eq!(bits_of(v), bits_of(&got[k]), "{k}");
    }
    tr.import(&ops, &back, &params).unwrap();

    let before = tr.counters().waits_total;
    let loss = applied(tr.step(&ops, &input(&b8)).unwrap());
    assert!(loss.is_finite());
    let c = tr.counters();
    assert_eq!((c.steps_replayed, c.waits_last_step), (1, 2));
    assert_eq!(c.waits_total, before + 2);
    assert_eq!(c.batches_last_step, 2);
    assert!(c.parts_last_step > 0);
}

#[test]
fn a_mismatching_shadow_drops_the_plan_and_eager_continues() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    for tweak in [Tweak::FlipGradBit, Tweak::FlipLossBit] {
        let mut m = model();
        let mut tr = __ReplayTrainer::new();
        let b8 = batch(8, 1);
        let (_, out) = eager(&mut m, &b8, 7, Some((&mut tr, &ops, tweak)));
        assert_eq!(out, Some(__RecordOutcome::Rejected("shadow_mismatch")));
        let c = tr.counters();
        assert_eq!(
            (c.plans, c.shadows_mismatched, c.shadows_matched),
            (0, 1, 0)
        );
        assert_eq!(fallback_count(&tr, "shadow_mismatch"), 1);
        assert_eq!(
            tr.step(&ops, &input(&b8)).unwrap(),
            __ReplayStep::Unsupported("state_not_imported")
        );
        for s in 0..3 {
            let (l, _) = eager(&mut m, &b8, 20 + s, None);
            assert!(l.is_finite());
        }
        // 同じ形の再記録は影を流さずに拒否する。
        let (_, out) = eager(&mut m, &b8, 30, Some((&mut tr, &ops, Tweak::None)));
        assert_eq!(
            out,
            Some(__RecordOutcome::Rejected("shadow_mismatch_cached"))
        );
        assert_eq!(tr.counters().shadows_mismatched, 1);
    }
}

#[test]
fn a_rejected_re_record_invalidates_the_old_plan_of_that_shape() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let mut m = model();
    let mut tr = __ReplayTrainer::new();
    let b8 = batch(8, 1);
    let (_, out) = eager(&mut m, &b8, 7, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Accepted));
    assert_eq!(tr.counters().plans, 1);

    // 同じ入力形の再記録が組み立てで拒否されたら、旧計画を残さず eager へ戻す。
    m.params = tr.export(&ops, &mut m.opt).unwrap();
    let (_, out) = eager(&mut m, &b8, 8, Some((&mut tr, &ops, Tweak::WrongDropout)));
    assert!(matches!(out, Some(__RecordOutcome::Rejected(_))), "{out:?}");
    assert_eq!(tr.counters().plans, 0);
    assert!(matches!(
        tr.step(&ops, &input(&b8)).unwrap(),
        __ReplayStep::Unsupported(_)
    ));
}

#[test]
fn a_shape_over_the_limit_runs_eager() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let mut m = model();
    let mut tr = __ReplayTrainer::with_max_plans(1).unwrap();
    let (b8, b5) = (batch(8, 1), batch(5, 2));
    let (_, out) = eager(&mut m, &b8, 7, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Accepted));

    let waits = tr.counters().waits_total;
    assert_eq!(
        tr.step(&ops, &input(&b5)).unwrap(),
        __ReplayStep::Unsupported("new_shape")
    );
    assert_eq!(tr.counters().waits_total, waits);

    m.params = tr.export(&ops, &mut m.opt).unwrap();
    let (_, out) = eager(&mut m, &b5, 8, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Rejected("plan_limit")));
    assert_eq!(tr.counters().plans, 1);
    assert_eq!(fallback_count(&tr, "plan_limit"), 1);
    // 状態は eager の更新後の値になり、記録済みの形は再生を続けられる。
    applied(tr.step(&ops, &input(&b8)).unwrap());
    assert_eq!(
        tr.step(&ops, &input(&b5)).unwrap(),
        __ReplayStep::Unsupported("new_shape")
    );
}

#[test]
fn shapes_share_one_state() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let ops = CpuBackendOps::new();
    let mut m = model();
    let mut tr = __ReplayTrainer::new();
    let (b8, b5) = (batch(8, 1), batch(5, 2));
    let (_, out) = eager(&mut m, &b8, 7, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Accepted));
    assert_eq!(
        tr.step(&ops, &input(&b5)).unwrap(),
        __ReplayStep::Unsupported("new_shape")
    );
    m.params = tr.export(&ops, &mut m.opt).unwrap();
    let (_, out) = eager(&mut m, &b5, 8, Some((&mut tr, &ops, Tweak::None)));
    assert_eq!(out, Some(__RecordOutcome::Accepted));
    assert_eq!(tr.counters().plans, 2);
    applied(tr.step(&ops, &input(&b8)).unwrap());
    applied(tr.step(&ops, &input(&b5)).unwrap());
    applied(tr.step(&ops, &input(&b8)).unwrap());
    assert_eq!(tr.counters().steps_replayed, 3);
}
