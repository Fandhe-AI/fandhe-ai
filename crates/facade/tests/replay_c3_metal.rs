//! Metal 実機で、C3 の学習 step を eager（`Tape`・`AdamW`）と `__ReplayTrainer` の記録・再生で流し、
//! 毎 step の loss・全勾配・更新後 params・AdamW の状態を `to_bits` で突き合わせる（設計 §10）。
//! 雛形は `crates/backend-cpu/tests/replay_c3_cpu.rs`。NaN のクラス一致の逃げ道は置かず、非有限は失敗にする。
//! dropout は全体 RNG を使うので、テストは `Mutex` で直列化する。
//! 下ろし方 A と B（融合部品）の両方を同じ比較項目で回す。encode の削減（既定 ON）の有無も切り替えて回す。
//! 非有限検査は既定（未指定）で GPU 側（検査部品）になる。明示 host・明示 gpu の回も、同じ比較項目と、非有限の注入で
//! ホスト検査と同じ結果になることを確かめる。
//! 環境変数 `REPLAY_C3_METAL_OUT` に出力先を渡すと、結果を JSON で書く。
#![cfg(target_os = "macos")]

use std::fmt::Write as _;
use std::sync::Mutex;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::nn::optim::{AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai_autodiff::{
    __RecordArgs, __RecordOutcome, __ReplayLowering, __ReplayMasks, __ReplayStep,
    __ReplayStepInput, __ReplaySubmit, __ReplayTrainer, Reduction, Tape, Var, manual_seed,
};
use fandhe_ai_backend_metal::MetalBackendOps;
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

/// 突き合わせた件数。assert を通った要素だけを数える。
#[derive(Default, Clone)]
struct Stats {
    steps_replayed: usize,
    steps_recorded: usize,
    loss_compared: usize,
    grad_tensors: usize,
    grad_elems: usize,
    param_tensors: usize,
    param_elems: usize,
    opt_tensors: usize,
    opt_elems: usize,
    waits: Vec<usize>,
    /// 再生 step ごとの（小さな MTLBuffer の新規作成数, AdamW の encoder 設定の呼び出し数, encode 数）。
    encode_deltas: Vec<(u64, u64, usize)>,
}

/// encode の削減・非有限検査の置き場・次 step の前倒しの切り替えを既定へ戻す。
struct RestoreEncode;
impl Drop for RestoreEncode {
    fn drop(&mut self) {
        fandhe_ai_autodiff::__reset_replay_nonfinite();
        fandhe_ai_autodiff::__set_replay_prefetch(false);
        fandhe_ai_backend_metal::__set_replay_encode_lean(
            fandhe_ai_backend_metal::replay_encode_runtime::REPLAY_ENCODE_LEAN_DEFAULT,
        );
    }
}

/// 非有限検査の置き場を明示する。`None` は未指定（既定）。
fn set_nonfinite(explicit: Option<bool>) {
    match explicit {
        Some(on) => fandhe_ai_autodiff::__set_replay_nonfinite_gpu(on),
        None => fandhe_ai_autodiff::__reset_replay_nonfinite(),
    }
}

fn encode_counts() -> (u64, u64, usize) {
    let c = fandhe_ai_backend_metal::__diagnostic_replay_encode_counters();
    let b = fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot().unwrap();
    (c.small_buffers, c.adam_encoder_calls, b.encode_calls)
}

thread_local! {
    static STATS: std::cell::RefCell<Stats> = std::cell::RefCell::new(Stats::default());
}

fn stat(f: impl FnOnce(&mut Stats)) {
    STATS.with(|s| f(&mut s.borrow_mut()));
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
    rec: Option<(&mut __ReplayTrainer, &MetalBackendOps)>,
) -> StepOut {
    manual_seed(seed);
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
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

fn assert_same(ctx: &str, got: &Tensor<f32>, want: &Tensor<f32>) -> usize {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape");
    let (g, w) = (contig(got), contig(want));
    for (i, (a, b)) in g.iter().zip(&w).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{ctx}[{i}]: non-finite {a} / {b}"
        );
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}[{i}]: got {a} want {b}");
    }
    g.len()
}

fn assert_loss(ctx: &str, got: f32, want: f32) {
    assert!(got.is_finite() && want.is_finite(), "{ctx}: non-finite");
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{ctx}: got {got} want {want}"
    );
    stat(|s| s.loss_compared += 1);
}

fn assert_grads(ctx: &str, got: &[Tensor<f32>], want: &[Tensor<f32>]) {
    assert_eq!(got.len(), want.len(), "{ctx}: grad count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let n = assert_same(&format!("{ctx} grad[{i}]"), g, w);
        stat(|s| {
            s.grad_tensors += 1;
            s.grad_elems += n;
        });
    }
}

/// params と AdamW の状態（m・v・step 数・β の累乗）が eager と bit 一致するか。
fn assert_state(ctx: &str, params: &[Tensor<f32>], opt: &AdamW, e: &Model) {
    assert_eq!(params.len(), e.params.len(), "{ctx}: param count");
    for (i, (g, w)) in params.iter().zip(&e.params).enumerate() {
        let n = assert_same(&format!("{ctx} param[{i}]"), g, w);
        stat(|s| {
            s.param_tensors += 1;
            s.param_elems += n;
        });
    }
    let (got, want) = (opt.state_dict().unwrap(), e.opt.state_dict().unwrap());
    assert_eq!(got.len(), want.len(), "{ctx}: state_dict size");
    for (k, v) in &want {
        let n = assert_same(&format!("{ctx} opt[{k}]"), &got[k], v);
        stat(|s| {
            s.opt_tensors += 1;
            s.opt_elems += n;
        });
    }
}

fn lowering_name(l: __ReplayLowering) -> &'static str {
    match l {
        __ReplayLowering::A => "a",
        __ReplayLowering::B => "b",
    }
}

/// `explicit` が `None` のときは下ろし方を指定しない入口（`new`）を使う。`lowering` は部品数で確かめる下ろし方。
/// `lean` は encode の削減の有無（`fandhe_ai_backend_metal::__set_replay_encode_lean`）、
/// `gpu_check` は非有限検査の置き場の明示（`fandhe_ai_autodiff::__set_replay_nonfinite_gpu`。`None` は未指定で、Metal の既定は GPU 側）。
#[allow(clippy::too_many_arguments)]
fn run(
    explicit: Option<__ReplayLowering>,
    lowering: __ReplayLowering,
    (lean, gpu_check): (bool, Option<bool>),
    bias_correction: bool,
    mode: Mode,
    d: &Dims,
    sched: &[usize],
) -> Stats {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreEncode;
    fandhe_ai_backend_metal::__set_replay_encode_lean(lean);
    set_nonfinite(gpu_check);
    STATS.with(|s| *s.borrow_mut() = Stats::default());
    let gpu_on = gpu_check.unwrap_or(true);
    let ops = MetalBackendOps::new();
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

    for (k, &bs) in sched.iter().enumerate() {
        let ctx = format!(
            "{} {mode:?} bc={bias_correction} step {k} (B={bs})",
            lowering_name(lowering)
        );
        let b = batch(d, bs, 1000 + k as u64);
        let seed = SEED_BASE + k as u64;
        let before = tr.counters().waits_total;
        if mode == Mode::Aligned && k > 0 {
            tr.import(&ops, &e.opt, &e.params).unwrap();
        }
        manual_seed(seed);
        let c0 = encode_counts();
        let s = tr.step(&ops, &input(&b)).unwrap();
        let c1 = encode_counts();
        match s {
            __ReplayStep::Applied { loss } => {
                stat(|s| {
                    s.encode_deltas
                        .push((c1.0 - c0.0, c1.1 - c0.1, c1.2 - c0.2))
                });
                assert!(seen.contains(&bs), "{ctx}: replayed an unrecorded shape");
                let c = tr.counters();
                assert_eq!(c.waits_last_step, 2, "{ctx}: waits");
                stat(|s| {
                    s.steps_replayed += 1;
                    s.waits.push(c.waits_last_step);
                });
                assert_eq!(c.waits_total, before + 2, "{ctx}: waits_total");
                assert_eq!(c.batches_last_step, 2, "{ctx}: batches");
                // 部品数: cb1 + 逆伝播 + 更新（予備 3・AdamW・zero_rows 1）。GPU 検査は cb ごとに 1 部品。
                let k = KS.len();
                let want_parts = match lowering {
                    __ReplayLowering::A => (4 + 2 * k) + (4 + 2 * k + (k - 1)) + 5,
                    __ReplayLowering::B => 4 + (4 + k) + 5,
                } + 2 * usize::from(gpu_on);
                assert_eq!(c.parts_last_step, want_parts, "{ctx}: parts");
                let grads = tr.last_grads(&ops).unwrap();
                let eo = eager(&mut e, &b, seed, None);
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
                stat(|s| s.steps_recorded += 1);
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
    assert_eq!(
        c.nonfinite_gpu_plans,
        if gpu_on { distinct } else { 0 },
        "非有限検査の置き場"
    );
    let mut want: Vec<(&str, usize)> = vec![("state_not_imported", 1)];
    if distinct > 1 {
        want.push(("new_shape", distinct - 1));
    }
    let mut got = c.fallbacks.clone();
    got.sort();
    want.sort();
    assert_eq!(got, want, "fallbacks");
    STATS.with(|s| s.borrow().clone())
}

/// 実寸 C3（CH 128・T 135）。batch 64 と端数 53 を行き来し、形ごとに記録 1 回・残りは再生にする。
const FULL: Dims = Dims { ch: 128, t: 135 };
const SCHED: [usize; 10] = [64, 64, 64, 53, 53, 53, 64, 64, 53, 64];

fn json_case(name: &str, lowering: __ReplayLowering, bc: bool, mode: Mode, st: &Stats) -> String {
    let mut o = String::new();
    let waits_ok = st.waits.iter().all(|&w| w == 2);
    let _ = write!(
        o,
        "{{\"case\":\"{name}\"{},\"mode\":\"{mode:?}\",\"bias_correction\":{bc},\"schedule\":{SCHED:?},\"ch\":{},\"t\":{},\"steps_replayed\":{},\"steps_recorded\":{},\"loss_bits_equal\":{},\"grad_tensors_equal\":{},\"grad_elems_equal\":{},\"param_tensors_equal\":{},\"param_elems_equal\":{},\"opt_tensors_equal\":{},\"opt_elems_equal\":{},\"mismatch\":0,\"waits_per_replayed_step\":{:?},\"waits_all_2\":{waits_ok}}}",
        match lowering {
            __ReplayLowering::A => "",
            __ReplayLowering::B => ",\"lowering\":\"b\"",
        },
        FULL.ch,
        FULL.t,
        st.steps_replayed,
        st.steps_recorded,
        st.loss_compared,
        st.grad_tensors,
        st.grad_elems,
        st.param_tensors,
        st.param_elems,
        st.opt_tensors,
        st.opt_elems,
        st.waits,
    );
    o
}

/// 非有限検査は未指定（既定）のまま回す。
fn case(name: &str, explicit: bool, lowering: __ReplayLowering, bc: bool, mode: Mode) {
    case_full(name, explicit, lowering, (true, None), bc, mode);
}

fn case_with(
    name: &str,
    explicit: bool,
    lowering: __ReplayLowering,
    lean: bool,
    bc: bool,
    mode: Mode,
) -> Stats {
    case_full(name, explicit, lowering, (lean, Some(false)), bc, mode)
}

fn case_full(
    name: &str,
    explicit: bool,
    lowering: __ReplayLowering,
    switches: (bool, Option<bool>),
    bc: bool,
    mode: Mode,
) -> Stats {
    let entry = explicit.then_some(lowering);
    let st = run(entry, lowering, switches, bc, mode, &FULL, &SCHED);
    // B の計画が使われたことは `run` の部品数（`parts_last_step`）と記録の採否で確かめる。
    assert!(st.steps_replayed > 0 && st.waits.iter().all(|&w| w == 2));
    let line = json_case(name, lowering, bc, mode, &st);
    println!("{line}");
    if let Ok(dir) = std::env::var("REPLAY_C3_METAL_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/{name}.json"), format!("{line}\n")).unwrap();
    }
    st
}

macro_rules! metal_case {
    ($name:ident, $lowering:expr, $bc:expr, $mode:expr) => {
        #[test]
        #[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
        fn $name() {
            case(stringify!($name), true, $lowering, $bc, $mode);
        }
    };
}

/// 下ろし方を指定しない入口。Metal では B になる（部品数が B の式）。
macro_rules! metal_default_case {
    ($name:ident, $bc:expr, $mode:expr) => {
        #[test]
        #[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
        fn $name() {
            case(stringify!($name), false, __ReplayLowering::B, $bc, $mode);
        }
    };
}

metal_case!(
    free_run_with_bias_correction,
    __ReplayLowering::A,
    true,
    Mode::FreeRun
);
metal_case!(
    free_run_without_bias_correction,
    __ReplayLowering::A,
    false,
    Mode::FreeRun
);
metal_case!(
    per_step_export_with_bias_correction,
    __ReplayLowering::A,
    true,
    Mode::PerStepExport
);
metal_case!(
    per_step_export_without_bias_correction,
    __ReplayLowering::A,
    false,
    Mode::PerStepExport
);
metal_case!(
    aligned_with_bias_correction,
    __ReplayLowering::A,
    true,
    Mode::Aligned
);
metal_case!(
    aligned_without_bias_correction,
    __ReplayLowering::A,
    false,
    Mode::Aligned
);

metal_case!(
    lowering_b_free_run_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::FreeRun
);
metal_case!(
    lowering_b_free_run_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::FreeRun
);
metal_case!(
    lowering_b_per_step_export_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::PerStepExport
);
metal_case!(
    lowering_b_per_step_export_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::PerStepExport
);
metal_case!(
    lowering_b_aligned_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::Aligned
);
metal_case!(
    lowering_b_aligned_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::Aligned
);

metal_default_case!(
    default_entry_free_run_with_bias_correction,
    true,
    Mode::FreeRun
);
metal_default_case!(
    default_entry_aligned_without_bias_correction,
    false,
    Mode::Aligned
);

/// encode の削減なし（従来経路）でも eager と bit 一致する。
macro_rules! metal_legacy_encode_case {
    ($name:ident, $lowering:expr, $bc:expr, $mode:expr) => {
        #[test]
        #[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
        fn $name() {
            case_with(stringify!($name), true, $lowering, false, $bc, $mode);
        }
    };
}

metal_legacy_encode_case!(
    legacy_encode_free_run_with_bias_correction,
    __ReplayLowering::A,
    true,
    Mode::FreeRun
);
metal_legacy_encode_case!(
    lowering_b_legacy_encode_free_run_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::FreeRun
);
metal_legacy_encode_case!(
    lowering_b_legacy_encode_per_step_export_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::PerStepExport
);
metal_legacy_encode_case!(
    lowering_b_legacy_encode_aligned_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::Aligned
);

/// 削減の有無で経路が実際に変わることを数で確かめる（B・C3 の形。設計記録 §6）。
/// 最後の再生 step（params 表のキャッシュが温まった後）で、小さな MTLBuffer は 21 → 4（束 2・CSR 2）、
/// AdamW の encoder 設定は 135 → 95、encode 数は変わらない。
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn lowering_b_encode_lean_changes_the_route() {
    let legacy = case_with(
        "lowering_b_encode_counts_legacy",
        true,
        __ReplayLowering::B,
        false,
        true,
        Mode::FreeRun,
    );
    let lean = case_with(
        "lowering_b_encode_counts_lean",
        true,
        __ReplayLowering::B,
        true,
        true,
        Mode::FreeRun,
    );
    println!("legacy {:?}", legacy.encode_deltas);
    println!("lean {:?}", lean.encode_deltas);
    let (l, n) = (
        *legacy.encode_deltas.last().unwrap(),
        *lean.encode_deltas.last().unwrap(),
    );
    assert_eq!((l.0, n.0), (21, 4), "小さな MTLBuffer");
    assert_eq!((l.1, n.1), (135, 95), "AdamW の encoder 設定");
    assert_eq!(l.2, n.2, "encode 数");
    for (a, b) in legacy.encode_deltas.iter().zip(&lean.encode_deltas) {
        assert!(b.0 < a.0 && b.1 < a.1 && a.2 == b.2, "{a:?} / {b:?}");
    }
}

/// 非有限検査を GPU 側にした回も、eager と bit 一致し、待ちが 2 回のまま（部品数は cb ごとに 1 増える）。
macro_rules! metal_gpu_check_case {
    ($name:ident, $lowering:expr, $bc:expr, $mode:expr) => {
        #[test]
        #[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
        fn $name() {
            case_full(
                stringify!($name),
                true,
                $lowering,
                (true, Some(true)),
                $bc,
                $mode,
            );
        }
    };
}

metal_gpu_check_case!(
    gpu_check_free_run_with_bias_correction,
    __ReplayLowering::A,
    true,
    Mode::FreeRun
);
metal_gpu_check_case!(
    gpu_check_aligned_without_bias_correction,
    __ReplayLowering::A,
    false,
    Mode::Aligned
);
metal_gpu_check_case!(
    gpu_check_lowering_b_free_run_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::FreeRun
);
metal_gpu_check_case!(
    gpu_check_lowering_b_per_step_export_with_bias_correction,
    __ReplayLowering::B,
    true,
    Mode::PerStepExport
);
metal_gpu_check_case!(
    gpu_check_lowering_b_aligned_without_bias_correction,
    __ReplayLowering::B,
    false,
    Mode::Aligned
);

/// GPU 検査で足す encode は、待ち 1 側が 1 回・待ち 2 側が 2 回（区間 6 個を 4 個ずつ束ねる）。待ちは増えない。
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn gpu_check_adds_three_encodes_and_no_wait() {
    let host = case_full(
        "gpu_check_encode_counts_host",
        true,
        __ReplayLowering::B,
        (true, Some(false)),
        true,
        Mode::FreeRun,
    );
    let gpu = case_full(
        "gpu_check_encode_counts_gpu",
        true,
        __ReplayLowering::B,
        (true, Some(true)),
        true,
        Mode::FreeRun,
    );
    let (h, g) = (
        *host.encode_deltas.last().unwrap(),
        *gpu.encode_deltas.last().unwrap(),
    );
    println!("host {:?} gpu {:?}", host.encode_deltas, gpu.encode_deltas);
    assert_eq!(g.2, h.2 + 3, "encode 数");
    assert!(host.waits.iter().chain(&gpu.waits).all(|&w| w == 2));
}

/// 未指定の既定は Metal では GPU 検査（明示 gpu と同じ encode 数・部品数・計画の置き場）。明示 host だけがホスト検査。
/// 置き場は `run` が `nonfinite_gpu_plans` と部品数（GPU のとき +2）で確かめる。
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn default_nonfinite_check_is_gpu_on_metal() {
    let run_b = |name: &str, gpu: Option<bool>| {
        case_full(
            name,
            true,
            __ReplayLowering::B,
            (true, gpu),
            true,
            Mode::FreeRun,
        )
    };
    let host = run_b("nonfinite_default_explicit_host", Some(false));
    let gpu = run_b("nonfinite_default_explicit_gpu", Some(true));
    let auto = run_b("nonfinite_default_unspecified", None);
    let last = |s: &Stats| *s.encode_deltas.last().unwrap();
    assert_eq!(
        last(&auto).2,
        last(&gpu).2,
        "既定は明示 gpu と同じ encode 数"
    );
    assert_eq!(
        last(&auto).2,
        last(&host).2 + 3,
        "既定は host より 3 encode 多い"
    );
    assert!(auto.waits.iter().all(|&w| w == 2));
}

#[derive(Clone, Copy, Debug)]
enum Inject {
    /// 畳み込みの bias を +Inf にする（待ち 1 の後の pooled が非有限）。
    Pooled,
    /// 重み減衰の係数を -Inf にする（待ち 2 の後の params が非有限）。
    Params,
}

/// 注入した step の結果。ホスト検査と GPU 検査で全項目が一致する。
#[derive(Debug, PartialEq)]
struct Diverged {
    waits: usize,
    /// 戻した後の常駐状態（export した params の bit 列）。
    restored: Vec<Vec<u32>>,
    /// 次の健全な step の loss の bit。
    next_loss: u32,
    steps_diverged: usize,
}

fn bits(ts: &[Tensor<f32>]) -> Vec<Vec<u32>> {
    ts.iter()
        .map(|t| contig(t).iter().map(|v| v.to_bits()).collect())
        .collect()
}

fn diverge_run(lowering: __ReplayLowering, gpu_check: Option<bool>, inject: Inject) -> Diverged {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreEncode;
    set_nonfinite(gpu_check);
    let d = Dims { ch: 16, t: 32 };
    let ops = MetalBackendOps::new();
    let mut r = Model {
        params: init_params(&d),
        opt: new_opt(true),
    };
    let mut tr = __ReplayTrainer::with_lowering(4, lowering).unwrap();
    let b = batch(&d, 8, 1000);
    let ro = eager(&mut r, &b, SEED_BASE, Some((&mut tr, &ops)));
    assert_eq!(ro.outcome, Some(__RecordOutcome::Accepted));

    let mut bad = r.params.clone();
    let (mut lr, mut wd) = (LR, WD);
    match inject {
        Inject::Pooled => {
            let n = contig(&bad[2]).len();
            bad[2] = Tensor::new(vec![f32::INFINITY; n], &[n]).unwrap();
        }
        Inject::Params => {
            lr = 3.0e38;
            wd = 100.0;
        }
    }
    tr.import(&ops, &r.opt, &bad).unwrap();
    manual_seed(SEED_BASE + 1);
    let mut inp = input(&b);
    (inp.lr, inp.weight_decay) = (lr, wd);
    let s = tr.step(&ops, &inp).unwrap();
    assert!(matches!(s, __ReplayStep::Diverged), "{inject:?}: {s:?}");
    let waits = tr.counters().waits_last_step;
    let mut opt = new_opt(true);
    let restored = tr.export(&ops, &mut opt).unwrap();
    assert_eq!(bits(&restored), bits(&bad), "{inject:?}: state is restored");

    tr.import(&ops, &r.opt, &r.params).unwrap();
    manual_seed(SEED_BASE + 2);
    let next_loss = match tr.step(&ops, &input(&b)).unwrap() {
        __ReplayStep::Applied { loss } => loss.to_bits(),
        other => panic!("{inject:?}: the step after Diverged must apply: {other:?}"),
    };
    Diverged {
        waits,
        restored: bits(&restored),
        next_loss,
        steps_diverged: tr.counters().steps_diverged,
    }
}

/// 非有限を注入した step は、ホスト検査と GPU 検査で同じ結果（同じ step で Diverged・同じ待ちの回数・戻した状態・
/// 次の step が Applied）になる。`DivergePoint` の一致は合成バックエンドのテスト（`run_tests.rs`）が担保する。
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn gpu_check_diverges_like_the_host_check() {
    for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
        for (inject, waits) in [(Inject::Pooled, 1), (Inject::Params, 3)] {
            let host = diverge_run(lowering, Some(false), inject);
            let gpu = diverge_run(lowering, Some(true), inject);
            let auto = diverge_run(lowering, None, inject);
            println!("{lowering:?} {inject:?}: {gpu:?}");
            assert_eq!(host.waits, waits, "{lowering:?} {inject:?} host waits");
            assert_eq!(host, gpu, "{lowering:?} {inject:?}");
            assert_eq!(host, auto, "{lowering:?} {inject:?} default");
        }
    }
}

/// 再生 step の呼び方。`Plain` 以外は次 step の準備の前倒し（診断スイッチ有効）。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Drive {
    Plain,
    /// `step_with_lookahead`。
    Lookahead,
    /// `step_submit` → `prefetch`・seed 設定 → `step_finish`。
    Split,
}

fn drive_step(
    tr: &mut __ReplayTrainer,
    ops: &MetalBackendOps,
    drive: Drive,
    cur: &Batch,
    next: Option<(&Batch, u64)>,
) -> __ReplayStep {
    match drive {
        Drive::Plain => tr.step(ops, &input(cur)).unwrap(),
        Drive::Lookahead => {
            let n = next.map(|(b, _)| input(b));
            tr.step_with_lookahead(ops, &input(cur), n.as_ref())
                .unwrap()
        }
        Drive::Split => match tr.step_submit(ops, &input(cur)).unwrap() {
            __ReplaySubmit::InFlight => {
                if let Some((b, seed)) = next {
                    tr.prefetch(&input(b)).unwrap();
                    manual_seed(seed);
                }
                tr.step_finish(ops).unwrap()
            }
            __ReplaySubmit::Done(s) => s,
        },
    }
}

/// 6 step を eager と突き合わせ、再生 step ごとの（encode 数・cb 数・完了待ちの数）の増分を返す。
fn prefetch_run(
    lowering: __ReplayLowering,
    drive: Drive,
    gpu_check: bool,
) -> Vec<(usize, usize, usize)> {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreEncode;
    fandhe_ai_autodiff::__set_replay_nonfinite_gpu(gpu_check);
    fandhe_ai_autodiff::__set_replay_prefetch(drive != Drive::Plain);
    let d = Dims { ch: 16, t: 32 };
    let ops = MetalBackendOps::new();
    let init = init_params(&d);
    let mut e = Model {
        params: init.clone(),
        opt: new_opt(true),
    };
    let mut r = Model {
        params: init,
        opt: new_opt(true),
    };
    let mut tr = __ReplayTrainer::with_lowering(4, lowering).unwrap();
    let n = 6;
    let batches: Vec<Batch> = (0..n).map(|k| batch(&d, 8, 1000 + k as u64)).collect();
    let counts = || fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot().unwrap();

    let eo = eager(&mut e, &batches[0], SEED_BASE, None);
    let ro = eager(&mut r, &batches[0], SEED_BASE, Some((&mut tr, &ops)));
    assert_eq!(ro.outcome, Some(__RecordOutcome::Accepted));
    assert_loss("record", ro.loss, eo.loss);

    let mut deltas = Vec::new();
    for k in 1..n {
        let ctx = format!("{lowering:?} {drive:?} gpu_check={gpu_check} step {k}");
        let seed = SEED_BASE + k as u64;
        manual_seed(seed);
        let next = batches.get(k + 1).map(|b| (b, seed + 1));
        let c0 = counts();
        let s = drive_step(&mut tr, &ops, drive, &batches[k], next);
        let c1 = counts();
        let __ReplayStep::Applied { loss } = s else {
            panic!("{ctx}: {s:?}");
        };
        let c = tr.counters();
        assert_eq!((c.waits_last_step, c.batches_last_step), (2, 2), "{ctx}");
        let grads = tr.last_grads(&ops).unwrap();
        let eo = eager(&mut e, &batches[k], seed, None);
        assert_loss(&ctx, loss, eo.loss);
        assert_grads(&ctx, &grads, &eo.grads);
        deltas.push((
            c1.encode_calls - c0.encode_calls,
            c1.command_buffers - c0.command_buffers,
            c1.wait_until_completed - c0.wait_until_completed,
        ));
    }
    let p = tr.prefetch_counters();
    if drive != Drive::Plain {
        assert_eq!((p.staged, p.hits), (n - 2, n - 2), "{lowering:?} {drive:?}");
    }
    let params = tr.export(&ops, &mut r.opt).unwrap();
    assert_state("final export", &params, &r.opt, &e);
    deltas
}

/// 前倒しを有効にしても、毎 step の loss・勾配・最終の params・AdamW の状態が eager と bit 一致し、
/// 1 step の encode 数・cb 数・完了待ちの数は前倒しなしと同じ（早期投入で cb が増えない）。
#[test]
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn prefetch_matches_eager_and_keeps_the_batch_counts() {
    for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
        for gpu_check in [false, true] {
            let plain = prefetch_run(lowering, Drive::Plain, gpu_check);
            println!("{lowering:?} gpu_check={gpu_check} plain {plain:?}");
            for drive in [Drive::Lookahead, Drive::Split] {
                let got = prefetch_run(lowering, drive, gpu_check);
                assert_eq!(got, plain, "{lowering:?} {drive:?} gpu_check={gpu_check}");
            }
        }
    }
}

/// 非有限の step で、前倒しで用意した置き場が捨てられ、常駐状態が step 前へ戻り、続けて流せる。
fn prefetch_diverge(lowering: __ReplayLowering, drive: Drive, params: bool) {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreEncode;
    fandhe_ai_autodiff::__set_replay_prefetch(true);
    let d = Dims { ch: 16, t: 32 };
    let ops = MetalBackendOps::new();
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
    assert_eq!(tr.counters().waits_last_step, if params { 3 } else { 1 });
    let p = tr.prefetch_counters();
    assert_eq!((p.hits, p.staged), (0, usize::from(params)));
    let dropped = p.discarded.iter().find(|(k, _)| *k == "diverged");
    assert_eq!(dropped.map(|(_, n)| *n), params.then_some(1));

    let mut opt = new_opt(true);
    let restored = tr.export(&ops, &mut opt).unwrap();
    assert_eq!(bits(&restored), bits(if params { &r.params } else { &bad }));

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
#[ignore = "Metal 実機。cargo test -p fandhe-ai --release --test replay_c3_metal -- --ignored"]
fn prefetch_diverged_steps_drop_the_staged_input_and_restore_the_state() {
    for lowering in [__ReplayLowering::A, __ReplayLowering::B] {
        for drive in [Drive::Lookahead, Drive::Split] {
            for params in [true, false] {
                prefetch_diverge(lowering, drive, params);
            }
        }
    }
}
