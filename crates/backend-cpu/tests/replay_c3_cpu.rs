//! 縮小版 C3 の学習 step を、eager（`Tape`・`AdamW`）と `__ReplayTrainer` の記録・再生で流し、
//! 毎 step の loss・全勾配・更新後 params・AdamW の状態を `to_bits` で突き合わせる（設計 §10）。
//! 縮小は出力チャネル・T・batch だけ。NaN のクラス一致の逃げ道は置かず、非有限は失敗にする。
//! dropout は全体 RNG を使うので、テストは `Mutex` で直列化する。

use std::sync::Mutex;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::nn::optim::{AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai_autodiff::{
    __RecordArgs, __RecordOutcome, __ReplayLowering, __ReplayMasks, __ReplayStep,
    __ReplayStepInput, __ReplaySubmit, __ReplayTrainer, Reduction, Tape, Var, manual_seed,
};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::Tensor;

const VOCAB: usize = 257;
const EMB: usize = 64;
const KS: [usize; 3] = [3, 5, 7];
const CLASSES: usize = 9;
const P: f32 = 0.3;
const LR: f32 = 1e-3;
const WD: f32 = 1e-4;
const SEED_BASE: u64 = 4242;

fn lock() -> &'static Mutex<()> {
    static L: Mutex<()> = Mutex::new(());
    &L
}

#[derive(Clone, Copy)]
struct Dims {
    ch: usize,
    t: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// 再生 step の間に export も import もしない。
    FreeRun,
    /// 毎 step の後に export して eager と突き合わせ、import で戻す。
    PerStepExport,
    /// 毎 step の前に eager の更新前の値を import して、再生側を eager にそろえる。
    Aligned,
}

fn new_opt(bias_correction: bool) -> AdamW {
    AdamW::new(AdamWConfig {
        lr: LR,
        weight_decay: WD,
        ..AdamWConfig::default()
    })
    .unwrap()
    .with_bias_correction(bias_correction)
}

/// グローバル RNG の次の 4 個（状態の指紋。引くので呼ぶと状態が進む）。
fn probe() -> Vec<u32> {
    contig(&fandhe_ai_tensor_core::rng::rand(&[4]).unwrap())
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn contig(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().unwrap().to_vec()
}

struct Model {
    params: Vec<Tensor<f32>>,
    opt: AdamW,
}

fn init_params(d: &Dims) -> Vec<Tensor<f32>> {
    let mut rng = Xorshift64Star::new(7);
    let mut mk = |shape: &[usize]| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = rng.fill_vec(n).into_iter().map(|x| x * 0.1).collect();
        Tensor::new(v, shape).unwrap()
    };
    let mut emb = contig(&mk(&[VOCAB, EMB]));
    emb[..EMB].fill(0.0);
    let mut params = vec![Tensor::new(emb, &[VOCAB, EMB]).unwrap()];
    for &k in &KS {
        params.push(mk(&[d.ch, EMB, k]));
        params.push(mk(&[d.ch]));
    }
    params.push(mk(&[KS.len() * d.ch, CLASSES]));
    params.push(mk(&[CLASSES]));
    params
}

struct Batch {
    ids: Tensor<i32>,
    targets: Tensor<i32>,
    valid: Tensor<bool>,
}

/// 0（padding_idx）を含む ids と、各行に無効な位置を含む有効マスク（位置 0 は常に有効）。
fn batch(d: &Dims, b: usize, seed: u64) -> Batch {
    let mut rng = Xorshift64Star::new(seed);
    let ids: Vec<i32> = (0..b * d.t)
        .map(|i| {
            if i % 7 == 3 {
                0
            } else {
                (rng.next_u64() % VOCAB as u64) as i32
            }
        })
        .collect();
    let targets: Vec<i32> = (0..b)
        .map(|_| (rng.next_u64() % CLASSES as u64) as i32)
        .collect();
    let valid: Vec<bool> = (0..b * d.t)
        .map(|i| i % d.t == 0 || !rng.next_u64().is_multiple_of(4))
        .collect();
    Batch {
        ids: Tensor::new(ids, &[b, d.t]).unwrap(),
        targets: Tensor::new(targets, &[b]).unwrap(),
        valid: Tensor::new(valid, &[b, d.t]).unwrap(),
    }
}

fn input(b: &Batch) -> __ReplayStepInput<'_> {
    __ReplayStepInput {
        ids: &b.ids,
        masks: __ReplayMasks::Valid(Some(&b.valid)),
        targets: &b.targets,
        lr: LR,
        weight_decay: WD,
    }
}

struct StepOut {
    loss: f32,
    grads: Vec<Tensor<f32>>,
    outcome: Option<__RecordOutcome>,
}

/// eager の 1 step（公開メソッドの経路）。`rec` があれば更新後に `try_record` を呼ぶ。
fn eager(
    m: &mut Model,
    b: &Batch,
    seed: u64,
    rec: Option<(&mut __ReplayTrainer, &CpuBackendOps)>,
) -> StepOut {
    manual_seed(seed);
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let leaves: Vec<Var> = m.params.iter().map(|p| tape.var(p)).collect();
    let x = leaves[0]
        .embedding(&b.ids, Some(0))
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let pooled: Vec<Var> = KS
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            x.conv1d_relu_masked_max(
                &leaves[1 + 2 * i],
                Some(&leaves[2 + 2 * i]),
                k / 2,
                Some(&b.valid),
            )
            .unwrap()
        })
        .collect();
    let h = Var::cat(&pooled, 1).unwrap().dropout(P, true).unwrap();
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
    let grads: Vec<Tensor<f32>> = leaves
        .iter()
        .map(|v| grads.get(v).unwrap().unwrap().clone())
        .collect();
    let loss_v = contig(&loss.value())[0];
    let pg: Vec<(&Tensor<f32>, &Tensor<f32>)> = m.params.iter().zip(&grads).collect();
    let mut new = m.opt.step(&pg).unwrap();
    let mut emb = contig(&new[0]);
    emb[..EMB].fill(0.0);
    new[0] = Tensor::new(emb, &[VOCAB, EMB]).unwrap();
    m.params = new;

    let outcome = rec.map(|(tr, ops)| {
        let pv: Vec<&Var> = leaves.iter().collect();
        tr.try_record(
            ops,
            __RecordArgs {
                params: &pv,
                loss: &loss,
                dropout_p: Some(P),
                eager_loss: loss_v,
                eager_grads: &grads,
                post_params: &m.params,
                opt: &m.opt,
                input: input(b),
                zero_rows: &[(0, 0..1)],
            },
        )
        .unwrap()
    });
    StepOut {
        loss: loss_v,
        grads,
        outcome,
    }
}

fn assert_same(ctx: &str, got: &Tensor<f32>, want: &Tensor<f32>) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape");
    let (g, w) = (contig(got), contig(want));
    for (i, (a, b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{ctx}[{i}]: non-finite {a} / {b}"
        );
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}[{i}]: got {a} want {b}");
    }
}

fn assert_loss(ctx: &str, got: f32, want: f32) {
    assert!(got.is_finite() && want.is_finite(), "{ctx}: non-finite");
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{ctx}: got {got} want {want}"
    );
}

fn assert_grads(ctx: &str, got: &[Tensor<f32>], want: &[Tensor<f32>]) {
    assert_eq!(got.len(), want.len(), "{ctx}: grad count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_same(&format!("{ctx} grad[{i}]"), g, w);
    }
}

/// params と AdamW の状態（m・v・step 数・β の累乗）が eager と bit 一致するか。
fn assert_state(ctx: &str, params: &[Tensor<f32>], opt: &AdamW, e: &Model) {
    assert_eq!(params.len(), e.params.len(), "{ctx}: param count");
    for (i, (g, w)) in params.iter().zip(&e.params).enumerate() {
        assert_same(&format!("{ctx} param[{i}]"), g, w);
    }
    let (got, want) = (opt.state_dict().unwrap(), e.opt.state_dict().unwrap());
    assert_eq!(got.len(), want.len(), "{ctx}: state_dict size");
    for (k, v) in &want {
        assert_same(&format!("{ctx} opt[{k}]"), &got[k], v);
    }
}

fn run(bias_correction: bool, mode: Mode, d: &Dims, sched: &[usize]) {
    run_with(__ReplayLowering::A, bias_correction, mode, d, sched);
}

fn run_with(
    lowering: __ReplayLowering,
    bias_correction: bool,
    mode: Mode,
    d: &Dims,
    sched: &[usize],
) {
    run_entry(Some(lowering), lowering, bias_correction, mode, d, sched);
}

/// 再生 step の呼び方。`Plain` 以外は次 step の準備の前倒し（診断スイッチ有効）。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Drive {
    Plain,
    /// `step_with_lookahead`（次の入力を渡す）。
    Lookahead,
    /// `step_submit` → 次の seed 設定 → `prefetch` → `step_finish`（次の dropout マスクの先読みが使われる呼び方）。
    Split,
}

/// 診断スイッチを戻す（テストが失敗しても残さない）。
struct RestorePrefetch;
impl Drop for RestorePrefetch {
    fn drop(&mut self) {
        fandhe_ai_autodiff::__set_replay_prefetch(false);
    }
}

/// `explicit` が `None` のときは下ろし方を指定しない入口（`new`）を使う。`lowering` は部品数で確かめる下ろし方。
fn run_entry(
    explicit: Option<__ReplayLowering>,
    lowering: __ReplayLowering,
    bias_correction: bool,
    mode: Mode,
    d: &Dims,
    sched: &[usize],
) {
    run_drive(
        explicit,
        lowering,
        bias_correction,
        mode,
        d,
        sched,
        Drive::Plain,
    );
}

fn run_drive(
    explicit: Option<__ReplayLowering>,
    lowering: __ReplayLowering,
    bias_correction: bool,
    mode: Mode,
    d: &Dims,
    sched: &[usize],
    drive: Drive,
) {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestorePrefetch;
    assert!(!fandhe_ai_autodiff::__replay_prefetch());
    fandhe_ai_autodiff::__set_replay_prefetch(drive != Drive::Plain);
    let ops = CpuBackendOps::new();
    let init = init_params(d);
    let mut e = Model {
        params: init.clone(),
        opt: new_opt(bias_correction),
    };
    // 再生側の eager（記録 step と export の受け皿）。
    let mut r = Model {
        params: init,
        opt: new_opt(bias_correction),
    };
    let mut tr = match explicit {
        None => __ReplayTrainer::new(),
        Some(l) => __ReplayTrainer::with_lowering(4, l).unwrap(),
    };
    let mut seen: Vec<usize> = Vec::new();
    // 先読みを置き場へ載せられた回数（次の step の形に計画があるときだけ載る）。
    let mut expected_staged = 0usize;

    for (k, &bs) in sched.iter().enumerate() {
        let ctx = format!("{mode:?} bc={bias_correction} step {k} (B={bs})");
        let b = batch(d, bs, 1000 + k as u64);
        let seed = SEED_BASE + k as u64;
        let before = tr.counters().waits_total;
        if mode == Mode::Aligned && k > 0 {
            tr.import(&ops, &e.opt, &e.params).unwrap();
        }
        manual_seed(seed);
        let next = sched
            .get(k + 1)
            .map(|&nb| batch(d, nb, 1000 + (k + 1) as u64));
        let s = match drive {
            Drive::Plain => tr.step(&ops, &input(&b)).unwrap(),
            Drive::Lookahead => {
                let n = next.as_ref().map(input);
                tr.step_with_lookahead(&ops, &input(&b), n.as_ref())
                    .unwrap()
            }
            Drive::Split => match tr.step_submit(&ops, &input(&b)).unwrap() {
                __ReplaySubmit::InFlight => {
                    if let Some(n) = &next {
                        // マスクの先読みは RNG の写しを取るので、次の seed を先に設定する（finish は RNG を引かない）。
                        manual_seed(SEED_BASE + (k + 1) as u64);
                        tr.prefetch(&input(n)).unwrap();
                    }
                    tr.step_finish(&ops).unwrap()
                }
                __ReplaySubmit::Done(s) => s,
            },
        };
        match s {
            __ReplayStep::Applied { loss } => {
                assert!(seen.contains(&bs), "{ctx}: replayed an unrecorded shape");
                if drive != Drive::Plain && sched.get(k + 1).is_some_and(|nb| seen.contains(nb)) {
                    expected_staged += 1;
                }
                let c = tr.counters();
                assert_eq!(c.waits_last_step, 2, "{ctx}: waits");
                assert_eq!(c.waits_total, before + 2, "{ctx}: waits_total");
                assert_eq!(c.batches_last_step, 2, "{ctx}: batches");
                // 部品数: cb1 + 逆伝播 + 更新（予備 3・AdamW・zero_rows 1）。
                let k = KS.len();
                let want_parts = match lowering {
                    __ReplayLowering::A => (4 + 2 * k) + (4 + 2 * k + (k - 1)) + 5,
                    __ReplayLowering::B => 4 + (4 + k) + 5,
                };
                assert_eq!(c.parts_last_step, want_parts, "{ctx}: parts");
                let grads = tr.last_grads(&ops).unwrap();
                // step 後のグローバル RNG の状態（次の 4 個）が eager と一致する（消費順・量が同じ）。
                // 窓で次の seed を設定する呼び方では、step 後の状態は見えない（`mask_run` が 2 step 目で確かめる）。
                let replay_probe = matches!(drive, Drive::Plain | Drive::Lookahead).then(probe);
                let eo = eager(&mut e, &b, seed, None);
                if let Some(p) = replay_probe {
                    assert_eq!(p, probe(), "{ctx}: global rng after the step");
                }
                assert_loss(&ctx, loss, eo.loss);
                assert_grads(&ctx, &grads, &eo.grads);
                if mode == Mode::Aligned {
                    let params = tr.export(&ops, &mut r.opt).unwrap();
                    assert_state(&ctx, &params, &r.opt, &e);
                }
            }
            __ReplayStep::Unsupported(why) => {
                assert!(
                    !seen.contains(&bs),
                    "{ctx}: fell back on a recorded shape: {why}"
                );
                assert_eq!(
                    why,
                    if k == 0 {
                        "state_not_imported"
                    } else {
                        "new_shape"
                    }
                );
                if mode == Mode::FreeRun && why == "new_shape" {
                    // 形の切り替えで export する。eager の更新前の値と一致する。
                    r.params = tr.export(&ops, &mut r.opt).unwrap();
                    assert_state(&format!("{ctx} export"), &r.params, &r.opt, &e);
                }
                if mode == Mode::PerStepExport && why == "new_shape" {
                    r.params = tr.export(&ops, &mut r.opt).unwrap();
                    assert_state(&format!("{ctx} export"), &r.params, &r.opt, &e);
                    tr.import(&ops, &r.opt, &r.params).unwrap();
                }
                if mode == Mode::Aligned {
                    // E 自身の step で記録する（記録は更新後の値を常駐状態へ import する）。
                    let eo = eager(&mut e, &b, seed, Some((&mut tr, &ops)));
                    assert_eq!(eo.outcome, Some(__RecordOutcome::Accepted), "{ctx}");
                } else {
                    let eo = eager(&mut e, &b, seed, None);
                    let ro = eager(&mut r, &b, seed, Some((&mut tr, &ops)));
                    assert_eq!(ro.outcome, Some(__RecordOutcome::Accepted), "{ctx}");
                    assert_loss(&ctx, ro.loss, eo.loss);
                    assert_grads(&ctx, &ro.grads, &eo.grads);
                    assert_state(&format!("{ctx} post"), &r.params, &r.opt, &e);
                }
                seen.push(bs);
            }
            other => panic!("{ctx}: unexpected {other:?}"),
        }
        if mode == Mode::PerStepExport {
            r.params = tr.export(&ops, &mut r.opt).unwrap();
            assert_state(&format!("{ctx} per-step export"), &r.params, &r.opt, &e);
            tr.import(&ops, &r.opt, &r.params).unwrap();
        }
    }
    if mode == Mode::FreeRun {
        r.params = tr.export(&ops, &mut r.opt).unwrap();
        assert_state("FreeRun final export", &r.params, &r.opt, &e);
    }

    let distinct = seen.len();
    let c = tr.counters();
    assert_eq!(c.plans, distinct);
    assert_eq!(c.shadows_matched, distinct);
    assert_eq!(c.shadows_mismatched, 0);
    assert_eq!(c.steps_diverged, 0);
    assert_eq!(c.steps_replayed, sched.len() - distinct);
    if drive != Drive::Plain {
        let p = tr.prefetch_counters();
        assert_eq!(p.staged, expected_staged, "staged");
        assert!(expected_staged > 0);
        let dropped = |why: &str| {
            p.discarded
                .iter()
                .find(|(k, _)| *k == why)
                .map_or(0, |(_, n)| *n)
        };
        let mask_dropped = |why: &str| {
            p.mask_discarded
                .iter()
                .find(|(k, _)| *k == why)
                .map_or(0, |(_, n)| *n)
        };
        if mode == Mode::FreeRun {
            // 置き場は次の step が必ず使う（export・import で壊さない）。
            assert_eq!(p.hits, expected_staged, "hits");
            assert_eq!(dropped("mismatch"), 0);
            // マスクは置き場と同じ回数載る。次の seed を先に設定する呼び方（Split）では毎回照合に通って使われ、
            // seed を後から設定する呼び方（Lookahead）では毎回 RNG の状態が合わず捨てる。
            assert_eq!(p.mask_staged, expected_staged, "mask staged");
            if drive == Drive::Split {
                assert_eq!(p.mask_used, expected_staged, "mask used");
                assert!(p.mask_discarded.is_empty(), "{:?}", p.mask_discarded);
            } else {
                assert_eq!(p.mask_used, 0, "mask used");
                assert_eq!(mask_dropped("rng_mismatch"), expected_staged);
            }
        } else {
            // 毎 step の export が置き場とマスクを捨てる。
            assert_eq!((p.hits, dropped("export")), (0, expected_staged));
            assert_eq!(p.mask_staged, expected_staged, "mask staged");
            assert_eq!(
                (p.mask_used, mask_dropped("export")),
                (0, expected_staged),
                "mask discarded by export"
            );
        }
    } else {
        let p = tr.prefetch_counters();
        assert_eq!((p.staged, p.hits, p.discarded.len()), (0, 0, 0));
        assert_eq!(
            (p.mask_staged, p.mask_used, p.mask_discarded.len()),
            (0, 0, 0)
        );
    }
    let mut want: Vec<(&str, usize)> = vec![("state_not_imported", 1)];
    if distinct > 1 {
        want.push(("new_shape", distinct - 1));
    }
    let mut got = c.fallbacks.clone();
    got.sort();
    want.sort();
    assert_eq!(got, want, "fallbacks");
}

fn small() -> Dims {
    Dims { ch: 16, t: 32 }
}

const SCHED: [usize; 10] = [8, 8, 8, 5, 5, 5, 8, 8, 8, 8];

#[test]
fn free_run_matches_eager_with_bias_correction() {
    run(true, Mode::FreeRun, &small(), &SCHED);
}

#[test]
fn free_run_matches_eager_without_bias_correction() {
    run(false, Mode::FreeRun, &small(), &SCHED);
}

#[test]
fn per_step_export_matches_eager_with_bias_correction() {
    run(true, Mode::PerStepExport, &small(), &SCHED);
}

#[test]
fn per_step_export_matches_eager_without_bias_correction() {
    run(false, Mode::PerStepExport, &small(), &SCHED);
}

#[test]
fn aligned_each_step_matches_eager_with_bias_correction() {
    run(true, Mode::Aligned, &small(), &SCHED);
}

#[test]
fn aligned_each_step_matches_eager_without_bias_correction() {
    run(false, Mode::Aligned, &small(), &SCHED);
}

const MODES: [Mode; 3] = [Mode::FreeRun, Mode::PerStepExport, Mode::Aligned];

/// 明示で検査を GPU 側にすると、部品が未対応の CPU はホスト検査の再生へ戻らず計画を作らない。
/// 未指定（既定）と明示 host は CPU ではホスト検査で記録できる。
#[test]
fn gpu_nonfinite_switch_on_cpu_does_not_fall_back_to_the_host_check() {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            fandhe_ai_autodiff::__reset_replay_nonfinite();
        }
    }
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = Restore;
    fandhe_ai_autodiff::__reset_replay_nonfinite();
    assert_eq!(fandhe_ai_autodiff::__replay_nonfinite_gpu(), None);
    let ops = CpuBackendOps::new();
    let d = small();
    let record = |explicit: Option<bool>| {
        match explicit {
            Some(on) => fandhe_ai_autodiff::__set_replay_nonfinite_gpu(on),
            None => fandhe_ai_autodiff::__reset_replay_nonfinite(),
        }
        let mut m = Model {
            params: init_params(&d),
            opt: new_opt(true),
        };
        let mut tr = __ReplayTrainer::with_lowering(4, __ReplayLowering::A).unwrap();
        let b = batch(&d, 8, 1000);
        let eo = eager(&mut m, &b, SEED_BASE, Some((&mut tr, &ops)));
        let c = tr.counters();
        (eo.outcome, c.fallbacks.clone(), c.nonfinite_gpu_plans)
    };
    let (on, fallbacks, gpu_plans) = record(Some(true));
    assert_eq!(on, Some(__RecordOutcome::Rejected("replay_setup")));
    assert!(fallbacks.iter().any(|(k, _)| *k == "replay_setup"));
    assert_eq!(gpu_plans, 0);
    for explicit in [None, Some(false)] {
        let (out, _, gpu_plans) = record(explicit);
        assert_eq!(out, Some(__RecordOutcome::Accepted), "{explicit:?}");
        assert_eq!(gpu_plans, 0, "{explicit:?}: CPU のホスト検査");
    }
}

/// CPU では、下ろし方を指定しない入口は A になる（部品数が A の式）。
#[test]
fn default_entry_lowers_as_a_on_cpu() {
    for mode in MODES {
        for bc in [true, false] {
            run_entry(None, __ReplayLowering::A, bc, mode, &small(), &SCHED);
        }
    }
}

#[test]
fn lowering_b_matches_eager_with_bias_correction() {
    for mode in MODES {
        run_with(__ReplayLowering::B, true, mode, &small(), &SCHED);
    }
}

#[test]
fn lowering_b_matches_eager_without_bias_correction() {
    for mode in MODES {
        run_with(__ReplayLowering::B, false, mode, &small(), &SCHED);
    }
}

/// 前倒しを有効にしても、毎 step の loss・勾配・params・AdamW の状態が eager と bit 一致する
/// （下ろし方 A・B、3 つの運用形、2 つの呼び方）。
#[test]
fn prefetch_matches_eager_in_every_drive_lowering_and_mode() {
    for drive in [Drive::Lookahead, Drive::Split] {
        for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
            for mode in MODES {
                for bc in [true, false] {
                    run_drive(Some(lowering), lowering, bc, mode, &small(), &SCHED, drive);
                }
            }
        }
    }
}

fn bits(ts: &[Tensor<f32>]) -> Vec<Vec<u32>> {
    ts.iter()
        .map(|t| contig(t).iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// 非有限の step で、前倒しで用意した次 step の置き場が捨てられ、常駐状態が step 前へ戻る。
/// `params` は待ち 2 の後（待ち 3 回）、そうでなければ待ち 1 の後（cb2 を積む前）で止まる。
fn prefetch_diverge(lowering: __ReplayLowering, drive: Drive, params: bool) {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestorePrefetch;
    fandhe_ai_autodiff::__set_replay_prefetch(true);
    let d = small();
    let ops = CpuBackendOps::new();
    let mut r = Model {
        params: init_params(&d),
        opt: new_opt(true),
    };
    let mut tr = __ReplayTrainer::with_lowering(4, lowering).unwrap();
    let b = batch(&d, 8, 1000);
    let ro = eager(&mut r, &b, SEED_BASE, Some((&mut tr, &ops)));
    assert_eq!(ro.outcome, Some(__RecordOutcome::Accepted));

    let mut bad_input = input(&b);
    let mut bad = r.params.clone();
    if params {
        (bad_input.lr, bad_input.weight_decay) = (3.0e38, 100.0);
    } else {
        // 畳み込みの bias を +Inf にして、待ち 1 の後の pooled を非有限にする。
        let n = contig(&bad[2]).len();
        bad[2] = Tensor::new(vec![f32::INFINITY; n], &[n]).unwrap();
        tr.import(&ops, &r.opt, &bad).unwrap();
    }
    let next = input(&b);
    manual_seed(SEED_BASE + 1);
    let s = match drive {
        Drive::Split => match tr.step_submit(&ops, &bad_input).unwrap() {
            __ReplaySubmit::InFlight => {
                assert!(params, "only a wait-2 failure leaves a step in flight");
                tr.prefetch(&next).unwrap();
                tr.step_finish(&ops).unwrap()
            }
            __ReplaySubmit::Done(s) => s,
        },
        _ => tr
            .step_with_lookahead(&ops, &bad_input, Some(&next))
            .unwrap(),
    };
    assert!(matches!(s, __ReplayStep::Diverged), "{s:?}");
    let c = tr.counters();
    assert_eq!(c.waits_last_step, if params { 3 } else { 1 });
    let p = tr.prefetch_counters();
    assert_eq!(p.hits, 0);
    assert_eq!(p.staged, usize::from(params));
    let diverged = p.discarded.iter().find(|(k, _)| *k == "diverged");
    assert_eq!(diverged.map(|(_, n)| *n), params.then_some(1));

    // 常駐状態は step 前（params を差し替えた場合はその値）へ戻っている。
    let mut opt = new_opt(true);
    let restored = tr.export(&ops, &mut opt).unwrap();
    assert_eq!(bits(&restored), bits(if params { &r.params } else { &bad }));

    // 続けて流せ、捨てた置き場は使われず、eager と bit 一致する。
    tr.import(&ops, &r.opt, &r.params).unwrap();
    manual_seed(SEED_BASE + 2);
    let loss = match tr.step(&ops, &input(&b)).unwrap() {
        __ReplayStep::Applied { loss } => loss,
        other => panic!("the step after Diverged must apply: {other:?}"),
    };
    assert_eq!(tr.prefetch_counters().hits, 0);
    let eo = eager(&mut r, &b, SEED_BASE + 2, None);
    assert_loss("after diverged", loss, eo.loss);
}

#[test]
fn prefetch_diverged_steps_drop_the_staged_input_and_restore_the_state() {
    for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
        for drive in [Drive::Lookahead, Drive::Split] {
            for params in [true, false] {
                prefetch_diverge(lowering, drive, params);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Disturb {
    /// 何もしない。
    None,
    /// 窓の後・次の step の前に、グローバル RNG から別の値を引く。
    ForeignDraw,
    /// 窓の後・次の step の前に、別の seed を設定する。
    Reseed,
    /// 次の step の前に export → import する（置き場を捨てる）。
    ExportImport,
    /// 先読みを挟む step が `Diverged` になる。
    Diverged,
}

struct MaskRun {
    /// 各 step の loss のビットと、2 step 目の勾配・RNG の次の 4 個。
    bits: Vec<u32>,
    grads: Vec<Vec<u32>>,
    staged: usize,
    used: usize,
    discarded: Vec<(&'static str, usize)>,
}

/// 記録 → 1 step 目（窓で次の seed 設定 →〈`prefetch` なら〉先読み）→ 乱し → 2 step 目、を流す。
/// `prefetch` なしが前倒しなしの参照になる。
fn mask_run(prefetch: bool, lowering: __ReplayLowering, kind: Disturb) -> MaskRun {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestorePrefetch;
    fandhe_ai_autodiff::__set_replay_prefetch(true);
    let d = small();
    let ops = CpuBackendOps::new();
    let mut r = Model {
        params: init_params(&d),
        opt: new_opt(true),
    };
    let mut tr = __ReplayTrainer::with_lowering(4, lowering).unwrap();
    let b = batch(&d, 8, 1000);
    let ro = eager(&mut r, &b, SEED_BASE, Some((&mut tr, &ops)));
    assert_eq!(ro.outcome, Some(__RecordOutcome::Accepted));

    let mut first = input(&b);
    if matches!(kind, Disturb::Diverged) {
        (first.lr, first.weight_decay) = (3.0e38, 100.0);
    }
    let mut bits = Vec::new();
    manual_seed(SEED_BASE + 1);
    let s = match tr.step_submit(&ops, &first).unwrap() {
        __ReplaySubmit::InFlight => {
            manual_seed(SEED_BASE + 2);
            if prefetch {
                tr.prefetch(&input(&b)).unwrap();
            }
            tr.step_finish(&ops).unwrap()
        }
        __ReplaySubmit::Done(s) => s,
    };
    match (kind, s) {
        (Disturb::Diverged, __ReplayStep::Diverged) => {}
        (Disturb::Diverged, other) => panic!("expected Diverged: {other:?}"),
        (_, __ReplayStep::Applied { loss }) => bits.push(loss.to_bits()),
        (_, other) => panic!("expected Applied: {other:?}"),
    }
    match kind {
        Disturb::ForeignDraw => {
            fandhe_ai_tensor_core::rng::rand(&[3]).unwrap();
        }
        Disturb::Reseed => manual_seed(999),
        Disturb::ExportImport => {
            let mut opt = new_opt(true);
            let p = tr.export(&ops, &mut opt).unwrap();
            tr.import(&ops, &opt, &p).unwrap();
        }
        Disturb::None | Disturb::Diverged => {}
    }
    let loss = match tr.step(&ops, &input(&b)).unwrap() {
        __ReplayStep::Applied { loss } => loss,
        other => panic!("the second step must apply: {other:?}"),
    };
    bits.push(loss.to_bits());
    bits.extend(probe());
    let grads = bits_of(&tr.last_grads(&ops).unwrap());
    let c = tr.prefetch_counters();
    MaskRun {
        bits,
        grads,
        staged: c.mask_staged,
        used: c.mask_used,
        discarded: c.mask_discarded,
    }
}

fn bits_of(ts: &[Tensor<f32>]) -> Vec<Vec<u32>> {
    bits(ts)
}

/// マスクの前倒しは、使ったとき・外れたとき・捨てたときのどれでも、loss・勾配・step 後の RNG の状態が
/// 前倒しなし（先読みを呼ばない）と bit 一致する。使用・捨てた回数は場合ごとの期待どおり。
#[test]
fn mask_prefetch_matches_no_prefetch_in_every_case() {
    for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
        for (kind, used, discarded) in [
            (Disturb::None, 1, None),
            (Disturb::ForeignDraw, 0, Some("rng_mismatch")),
            (Disturb::Reseed, 0, Some("rng_mismatch")),
            (Disturb::ExportImport, 0, Some("export")),
            (Disturb::Diverged, 0, Some("diverged")),
        ] {
            let off = mask_run(false, lowering, kind);
            let on = mask_run(true, lowering, kind);
            let ctx = format!("{lowering:?} {kind:?}");
            assert_eq!(off.bits, on.bits, "{ctx}: loss と RNG の状態");
            assert_eq!(off.grads, on.grads, "{ctx}: 勾配");
            assert_eq!((off.staged, off.used), (0, 0), "{ctx}");
            assert!(off.discarded.is_empty(), "{ctx}");
            assert_eq!((on.staged, on.used), (1, used), "{ctx}");
            let want: Vec<(&str, usize)> = discarded.map(|k| (k, 1)).into_iter().collect();
            assert_eq!(on.discarded, want, "{ctx}");
        }
    }
}

/// スイッチが無効（既定）の trainer では、新しい入口は `Err` で、`step` は今のまま。
#[test]
fn prefetch_entries_fail_closed_when_the_switch_is_off() {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    assert!(!fandhe_ai_autodiff::__replay_prefetch());
    let ops = CpuBackendOps::new();
    let d = small();
    let b = batch(&d, 8, 1000);
    let mut tr = __ReplayTrainer::with_lowering(4, __ReplayLowering::A).unwrap();
    assert!(tr.prefetch(&input(&b)).is_err());
    assert!(tr.step_submit(&ops, &input(&b)).is_err());
    assert!(tr.step_finish(&ops).is_err());
    assert!(tr.step_with_lookahead(&ops, &input(&b), None).is_err());
    assert_eq!(
        tr.step(&ops, &input(&b)).unwrap(),
        __ReplayStep::Unsupported("state_not_imported")
    );
}

/// 実寸 C3（CH 128・T 256・B 64/53）。CI では流さない。`--release` で手動実行する。
#[test]
#[ignore = "実寸 C3。cargo test -p fandhe-ai-backend-cpu --release --test replay_c3_cpu -- --ignored"]
fn full_size_free_run_matches_eager() {
    run(
        true,
        Mode::FreeRun,
        &Dims { ch: 128, t: 256 },
        &[64, 64, 53, 53, 64],
    );
}

#[test]
#[ignore = "実寸 C3（下ろし方 B）。cargo test -p fandhe-ai-backend-cpu --release --test replay_c3_cpu -- --ignored"]
fn full_size_free_run_matches_eager_lowering_b() {
    run_with(
        __ReplayLowering::B,
        true,
        Mode::FreeRun,
        &Dims { ch: 128, t: 256 },
        &[64, 64, 53, 53, 64],
    );
}
