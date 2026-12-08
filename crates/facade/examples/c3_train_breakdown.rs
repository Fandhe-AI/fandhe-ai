//! C3（バイト入力の小型 CNN）の学習 1 step の時間内訳を測る診断用 example（イシュー #4701）。
//!
//! 役割: `fandhe_ai` の公開面だけで C3 相当の学習ループを組み、CPU／Metal それぞれで
//! 1 step の壁時計（層 0）・区間別の内訳（層 A）・op 単体の順伝播／逆伝播（層 B）・逆伝播の
//! tape 走査の段別内訳（層 d。イシュー #4922）を JSONL で出す。
//! 実行は `scripts/bench/framework-compare/run_breakdown_train_c3_4701.sh` が呼ぶ。
//! 記録は `docs/perf/train-c3-step-breakdown.md`、事前登録規則は
//! `docs/perf/logs/train-c3-breakdown-4701/RULE.txt`。
//!
//! - 学習データは合成（決定的 xorshift）。本文は含めない。
//! - 層 A は区間境界ごとに結果をホストへ読み出して同期するため、層 0 より遅くなる
//!   （観測負荷。`sum_of_sections_us` と `step_us` の差で併記する）。
//! - 層 0/A/B の計時はこの example の呼び出し側だけで行う。層 d だけが、autodiff／tensor-core／
//!   backend-metal の既定 OFF の診断フック（`#[doc(hidden)]`）を逆伝播の間だけ有効にする。
//!
//! 使い方: `cargo run --release -p fandhe-ai --example c3_train_breakdown -- \
//!   --device cpu|metal --layer 0|a|b|d --seq-len 128 --steps 70 --warmup 10 [--mask-mode add|fill] --out <jsonl>`
//!
//! `--mask-mode`（既定 add）: 詰め物の書き方。add は `relu + mask → max`、fill は
//! `masked_fill(pad, -1e9) → amax`。出力の全行に `mask_mode` を載せる。

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

#[cfg(target_os = "macos")]
use fandhe_ai::Device;
use fandhe_ai::nn::loss::Reduction;
use fandhe_ai::optim::{AdamW, AdamWConfig};
use fandhe_ai::{Tape, Tensor, Var};
use fandhe_ai_autodiff::backward_breakdown::BackwardPhase;
use fandhe_ai_tensor_core::diag_timer::{DiagKind, DiagTimerSnapshot};

type Err = Box<dyn std::error::Error>;

const BATCH: usize = 64;
const VOCAB: usize = 257;
const EMB: usize = 64;
const CH: usize = 128;
const KERNELS: [usize; 3] = [3, 5, 7];
const CLASSES: usize = 9;
const DROPOUT: f32 = 0.3;
const PAD_NEG: f32 = -1e9;

/// 詰め物マスクの書き方。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MaskMode {
    Add,
    Fill,
}
impl MaskMode {
    fn as_str(self) -> &'static str {
        match self {
            MaskMode::Add => "add",
            MaskMode::Fill => "fill",
        }
    }
    fn parse(s: &str) -> Result<Self, Err> {
        match s {
            "add" => Ok(MaskMode::Add),
            "fill" => Ok(MaskMode::Fill),
            _ => Err(format!("未知の --mask-mode {s}（add|fill）").into()),
        }
    }
}

/// `mask_max` に渡すマスク。
enum MaskArg<'a, 't> {
    Add(&'a Var<'t>),
    Fill(&'a Tensor<bool>),
}

/// 時間軸（dim 2）のマスク付き最大値。本体・層 B・テストが共通で通る。
fn mask_max<'t>(r: &Var<'t>, m: MaskArg<'_, 't>) -> Result<Var<'t>, Err> {
    Ok(match m {
        MaskArg::Add(mask) => r.add(mask)?.max(Some(2))?,
        MaskArg::Fill(pad) => r.masked_fill(pad, PAD_NEG)?.amax(Some(2))?,
    })
}

/// 加算マスク（0 か `PAD_NEG`）から、0 でない位置を真にした bool マスクを作る。
fn pad_mask(mask: &Tensor<f32>) -> Result<Tensor<bool>, Err> {
    let v: Vec<bool> = mask
        .as_slice()
        .ok_or("mask が非 contiguous")?
        .iter()
        .map(|x| *x != 0.0)
        .collect();
    Ok(Tensor::from_slice(&v, mask.shape())?)
}

/// 決定的な xorshift64*。暗号用途ではない。
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn uniform(rng: &mut Rng, shape: &[usize], bound: f32) -> Result<Tensor<f32>, Err> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * bound).collect();
    Ok(Tensor::from_slice(&v, shape)?)
}

/// C3 の全パラメータ。順序: emb, (conv w, conv b) x3, fc w, fc b。
fn init_params(seed: u64) -> Result<Vec<Tensor<f32>>, Err> {
    let mut rng = Rng(seed);
    let mut p = vec![uniform(&mut rng, &[VOCAB, EMB], 0.1)?];
    for k in KERNELS {
        let bound = 1.0 / ((EMB * k) as f32).sqrt();
        p.push(uniform(&mut rng, &[CH, EMB, k], bound)?);
        p.push(uniform(&mut rng, &[CH], bound)?);
    }
    let fb = 1.0 / ((CH * 3) as f32).sqrt();
    p.push(uniform(&mut rng, &[CH * 3, CLASSES], fb)?);
    p.push(uniform(&mut rng, &[CLASSES], fb)?);
    Ok(p)
}

struct Batch {
    ids: Tensor<i32>,
    mask: Tensor<f32>,
    targets: Tensor<i32>,
}

/// バイト id（1..=256、詰め物 0）の `[B, T]`、詰め物マスク `[B, 1, T]`、ラベル `[B]` を作る。
fn make_batch(rng: &mut Rng, t: usize) -> Result<Batch, Err> {
    let mut ids = vec![0i32; BATCH * t];
    let mut mask = vec![0f32; BATCH * t];
    let mut targets = vec![0i32; BATCH];
    for b in 0..BATCH {
        let len = t / 4 + rng.below(t - t / 4 + 1);
        for j in 0..t {
            if j < len {
                ids[b * t + j] = 1 + rng.below(256) as i32;
            } else {
                mask[b * t + j] = PAD_NEG;
            }
        }
        targets[b] = rng.below(CLASSES) as i32;
    }
    Ok(Batch {
        ids: Tensor::from_slice(&ids, &[BATCH, t])?,
        mask: Tensor::from_slice(&mask, &[BATCH, 1, t])?,
        targets: Tensor::from_slice(&targets, &[BATCH])?,
    })
}

/// 区間の累積時間（マイクロ秒）。層 0 では無効にして計時しない。
struct Prof {
    on: bool,
    acc: BTreeMap<&'static str, f64>,
    t0: Instant,
}
impl Prof {
    fn new(on: bool) -> Self {
        Prof {
            on,
            acc: BTreeMap::new(),
            t0: Instant::now(),
        }
    }
    fn start(&mut self) {
        if self.on {
            self.t0 = Instant::now();
        }
    }
    /// 区間を閉じる。`sync` は結果をホストへ読み出して非同期実行を確定させる。
    fn end(&mut self, name: &'static str, sync: Option<&Var<'_>>) {
        if !self.on {
            return;
        }
        if let Some(v) = sync {
            let _ = v.to_tensor();
        }
        *self.acc.entry(name).or_insert(0.0) += self.t0.elapsed().as_secs_f64() * 1e6;
        self.t0 = Instant::now();
    }
}

struct StepResult {
    step_us: f64,
    loss: f32,
    sections: BTreeMap<&'static str, f64>,
    bd: Option<BdStep>,
}

/// 層 d の 1 step ぶん。
struct BdStep {
    snap: fandhe_ai_autodiff::backward_breakdown::BackwardBreakdownSnapshot,
    /// `tape.backward` 呼び出しの壁時計（マイクロ秒）。
    backward_us: f64,
    /// `drop(grads)`・`drop(tape)`（層 A の backward 区間の外）の時間（マイクロ秒）。
    teardown_us: f64,
    /// backward 区間の Metal 転送カウンタ差分（macOS のみ）。
    #[cfg(target_os = "macos")]
    metal: fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot,
}

/// `train_step` の計測設定。
#[derive(Clone, Copy)]
struct StepCfg {
    t: usize,
    prof_on: bool,
    bd_on: bool,
    mask_mode: MaskMode,
}

/// 1 step（データ準備 → 順伝播 → 逆伝播 → AdamW 更新 → padding 行のゼロ戻し）。
fn train_step(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    params: &mut Vec<Tensor<f32>>,
    opt: &mut AdamW,
    rng: &mut Rng,
    cfg: StepCfg,
) -> Result<StepResult, Err> {
    let StepCfg {
        t,
        prof_on,
        bd_on,
        mask_mode,
    } = cfg;
    let mut prof = Prof::new(prof_on);
    let t_start = Instant::now();

    prof.start();
    let batch = make_batch(rng, t)?;
    let pad = match mask_mode {
        MaskMode::Fill => Some(pad_mask(&batch.mask)?),
        MaskMode::Add => None,
    };
    prof.end("data_prep", None);

    prof.start();
    let tape = mk_tape()?;
    prof.end("tape_create", None);

    prof.start();
    let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var(p)).collect();
    let mask = tape.var_no_grad(&batch.mask);
    prof.end("leaf_upload", leaves.last());

    let emb = leaves[0].embedding(&batch.ids, Some(0))?;
    let x = emb.transpose(1, 2)?;
    prof.end("fwd_embedding", Some(&x));

    let mut pooled = Vec::new();
    for (i, k) in KERNELS.iter().enumerate() {
        let c = x.conv1d(&leaves[1 + 2 * i], Some(&leaves[2 + 2 * i]), 1, k / 2, 1, 1)?;
        prof.end(conv_name(i), Some(&c));
        let r = c.relu();
        let arg = match &pad {
            Some(p) => MaskArg::Fill(p),
            None => MaskArg::Add(&mask),
        };
        let mx = mask_max(&r, arg)?;
        prof.end("fwd_relu_mask_max", Some(&mx));
        pooled.push(mx);
    }
    let feat = Var::cat(&pooled, 1)?;
    prof.end("fwd_cat", Some(&feat));
    let feat = feat.dropout(DROPOUT, true)?;
    prof.end("fwd_dropout", Some(&feat));
    let logits = feat.matmul(&leaves[7])?.add(&leaves[8])?;
    prof.end("fwd_linear", Some(&logits));
    let loss = logits.cross_entropy_loss(&batch.targets, 1, Reduction::Mean)?;
    prof.end("fwd_loss", Some(&loss));

    let (grads, bd_part) = if bd_on {
        let _ = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let m0 =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot();
        let guard = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_scope();
        let tb = Instant::now();
        let grads = tape.backward(&loss)?;
        let backward_us = tb.elapsed().as_secs_f64() * 1e6;
        drop(guard);
        let snap = fandhe_ai_autodiff::backward_breakdown::__diagnostic_backward_breakdown_take();
        #[cfg(target_os = "macos")]
        let metal =
            fandhe_ai_backend_metal::fixed_cost_diag::__diagnostic_fixed_cost_counters_snapshot()
                .delta_since(&m0);
        let part = BdStep {
            snap,
            backward_us,
            teardown_us: 0.0,
            #[cfg(target_os = "macos")]
            metal,
        };
        (grads, Some(part))
    } else {
        (tape.backward(&loss)?, None)
    };
    prof.end("backward", None);

    let mut g: Vec<Tensor<f32>> = Vec::with_capacity(leaves.len());
    for l in &leaves {
        g.push(grads.get(l)?.ok_or("勾配が None")?.clone());
    }
    prof.end("grad_readout", None);

    let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> = params.iter().zip(g.iter()).collect();
    let updated = opt.step(&pairs)?;
    prof.end("adamw_update", None);

    let t_td = Instant::now();
    drop(grads);
    let mut teardown_us = t_td.elapsed().as_secs_f64() * 1e6;
    let loss_value = loss.to_tensor().get(&[]).ok_or("loss がスカラーでない")?;
    drop((loss, logits, feat, pooled, x, emb, mask, leaves));
    let t_td = Instant::now();
    drop(tape);
    teardown_us += t_td.elapsed().as_secs_f64() * 1e6;
    let step_us = t_start.elapsed().as_secs_f64() * 1e6;

    // 計時の外: 次 step のための更新反映と padding 行のゼロ戻し（compat 側の同等処理）。
    prof.start();
    *params = updated;
    zero_row0(&mut params[0])?;
    prof.end("pad_zero", None);

    Ok(StepResult {
        step_us,
        loss: loss_value,
        sections: prof.acc,
        bd: bd_part.map(|mut b| {
            b.teardown_us = teardown_us;
            b
        }),
    })
}

fn conv_name(i: usize) -> &'static str {
    ["fwd_conv1d_k3", "fwd_conv1d_k5", "fwd_conv1d_k7"][i]
}

fn zero_row0(emb: &mut Tensor<f32>) -> Result<(), Err> {
    let mut v = emb.as_slice().ok_or("emb が非 contiguous")?.to_vec();
    v[..EMB].iter_mut().for_each(|x| *x = 0.0);
    *emb = Tensor::from_slice(&v, &[VOCAB, EMB])?;
    Ok(())
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

struct Args {
    device: String,
    layer: String,
    seq_len: usize,
    steps: usize,
    warmup: usize,
    out: String,
    mask_mode: MaskMode,
}

fn parse_args() -> Result<Args, Err> {
    let mut a = Args {
        device: "cpu".into(),
        layer: "0".into(),
        seq_len: 128,
        steps: 70,
        warmup: 10,
        out: String::new(),
        mask_mode: MaskMode::Add,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or("引数の値がない")?;
        match k.as_str() {
            "--device" => a.device = v,
            "--layer" => a.layer = v,
            "--seq-len" => a.seq_len = v.parse()?,
            "--steps" => a.steps = v.parse()?,
            "--warmup" => a.warmup = v.parse()?,
            "--out" => a.out = v,
            "--mask-mode" => a.mask_mode = MaskMode::parse(&v)?,
            _ => return Err(format!("未知の引数 {k}").into()),
        }
    }
    if a.out.is_empty() {
        return Err("--out が必要".into());
    }
    Ok(a)
}

fn make_tape_fn(device: &str) -> Result<Box<dyn Fn() -> Result<Tape, Err>>, Err> {
    match device {
        "cpu" => Ok(Box::new(|| Ok(fandhe_ai::tape()))),
        #[cfg(target_os = "macos")]
        "metal" => {
            fandhe_ai::tape_for(Device::Metal)?;
            Ok(Box::new(|| Ok(fandhe_ai::tape_for(Device::Metal)?)))
        }
        other => Err(format!("このビルドで使えない device: {other}").into()),
    }
}

/// op 単体（層 B）の順伝播と逆伝播を別々に `reps` 回測り、中央値（マイクロ秒）を返す。
fn bench_op<F>(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    reps: usize,
    build: F,
) -> Result<(f64, f64), Err>
where
    F: for<'t> Fn(&'t Tape) -> Result<(Vec<Var<'t>>, Var<'t>), Err>,
{
    let (mut fw, mut bw) = (Vec::new(), Vec::new());
    for i in 0..reps + 3 {
        let tape = mk_tape()?;
        // 順伝播は eager のため build 内で実行される。葉の登録を含めて計り、出力を読み出して確定する。
        let t0 = Instant::now();
        let (leaves, out) = build(&tape)?;
        let _ = out.to_tensor();
        let f = t0.elapsed().as_secs_f64() * 1e6;
        let loss = out.sum(None)?;
        let t1 = Instant::now();
        let grads = tape.backward(&loss)?;
        for l in &leaves {
            let _ = grads.get(l)?.map(|g| g.numel());
        }
        let b = t1.elapsed().as_secs_f64() * 1e6;
        if i >= 3 {
            fw.push(f);
            bw.push(b);
        }
    }
    fw.sort_by(|a, b| a.total_cmp(b));
    bw.sort_by(|a, b| a.total_cmp(b));
    Ok((pct(&fw, 0.5), pct(&bw, 0.5)))
}

fn layer_b(
    mk_tape: &dyn Fn() -> Result<Tape, Err>,
    t: usize,
    w: &mut dyn Write,
    device: &str,
    mode: MaskMode,
) -> Result<(), Err> {
    let mut rng = Rng(7);
    let reps = 30;
    let mut emit = |name: &str, r: (f64, f64)| -> Result<(), Err> {
        writeln!(
            w,
            "{{\"kind\":\"op\",\"device\":\"{device}\",\"seq_len\":{t},\"op\":\"{name}\",\"fwd_us\":{:.1},\"bwd_us\":{:.1},\"mask_mode\":\"{}\"}}",
            r.0,
            r.1,
            mode.as_str()
        )?;
        Ok(())
    };
    let ids = make_batch(&mut rng, t)?.ids;
    let emb_w = uniform(&mut rng, &[VOCAB, EMB], 0.1)?;
    emit(
        "embedding",
        bench_op(mk_tape, reps, |tp| {
            let w = tp.var(&emb_w);
            let o = w.embedding(&ids, Some(0))?;
            Ok((vec![w], o))
        })?,
    )?;
    let x = uniform(&mut rng, &[BATCH, EMB, t], 1.0)?;
    for k in KERNELS {
        let cw = uniform(&mut rng, &[CH, EMB, k], 0.1)?;
        let cb = uniform(&mut rng, &[CH], 0.1)?;
        let name = format!("conv1d_k{k}");
        emit(
            &name,
            bench_op(mk_tape, reps, |tp| {
                let (xv, wv, bv) = (tp.var(&x), tp.var(&cw), tp.var(&cb));
                let o = xv.conv1d(&wv, Some(&bv), 1, k / 2, 1, 1)?;
                Ok((vec![xv, wv, bv], o))
            })?,
        )?;
    }
    let c = uniform(&mut rng, &[BATCH, CH, t], 1.0)?;
    let mk = make_batch(&mut rng, t)?.mask;
    let pad = match mode {
        MaskMode::Fill => Some(pad_mask(&mk)?),
        MaskMode::Add => None,
    };
    emit(
        "relu_mask_max",
        bench_op(mk_tape, reps, |tp| {
            let cv = tp.var(&c);
            let o = match &pad {
                Some(p) => mask_max(&cv.relu(), MaskArg::Fill(p))?,
                None => {
                    let mv = tp.var_no_grad(&mk);
                    mask_max(&cv.relu(), MaskArg::Add(&mv))?
                }
            };
            Ok((vec![cv], o))
        })?,
    )?;
    let p = uniform(&mut rng, &[BATCH, CH], 1.0)?;
    emit(
        "cat3",
        bench_op(mk_tape, reps, |tp| {
            let (a, b, c) = (tp.var(&p), tp.var(&p), tp.var(&p));
            let o = Var::cat(&[a, b, c], 1)?;
            Ok((vec![a, b, c], o))
        })?,
    )?;
    let f = uniform(&mut rng, &[BATCH, CH * 3], 1.0)?;
    let fw = uniform(&mut rng, &[CH * 3, CLASSES], 0.1)?;
    let fb = uniform(&mut rng, &[CLASSES], 0.1)?;
    emit(
        "linear",
        bench_op(mk_tape, reps, |tp| {
            let (fv, wv, bv) = (tp.var(&f), tp.var(&fw), tp.var(&fb));
            let o = fv.matmul(&wv)?.add(&bv)?;
            Ok((vec![fv, wv, bv], o))
        })?,
    )?;
    Ok(())
}

fn main() -> Result<(), Err> {
    let args = parse_args()?;
    let mk_tape = make_tape_fn(&args.device)?;
    let mut out = std::fs::File::create(&args.out)?;
    fandhe_ai::manual_seed(1234);
    if args.layer == "b" {
        return layer_b(
            &*mk_tape,
            args.seq_len,
            &mut out,
            &args.device,
            args.mask_mode,
        );
    }
    let prof_on = args.layer == "a";
    let bd_on = args.layer == "d";
    let mut bd_steps: Vec<BdStep> = Vec::new();
    let mut params = init_params(42)?;
    zero_row0(&mut params[0])?;
    let mut opt = AdamW::new(AdamWConfig {
        lr: 1e-3,
        weight_decay: 1e-4,
        ..AdamWConfig::default()
    })?;
    let mut rng = Rng(99);
    let mut times = Vec::new();
    let mut sec_tot: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut losses = Vec::new();
    for s in 0..args.warmup + args.steps {
        let r = train_step(
            &*mk_tape,
            &mut params,
            &mut opt,
            &mut rng,
            StepCfg {
                t: args.seq_len,
                prof_on,
                bd_on,
                mask_mode: args.mask_mode,
            },
        )?;
        losses.push(r.loss);
        if s >= args.warmup {
            if let Some(b) = r.bd {
                bd_steps.push(b);
            }
            times.push(r.step_us);
            for (k, v) in r.sections {
                sec_tot.entry(k).or_default().push(v);
            }
        }
    }
    let pad_ok = params[0].as_slice().ok_or("emb 非 contiguous")?[..EMB]
        .iter()
        .all(|x| *x == 0.0);
    let all_finite = losses.iter().all(|l| l.is_finite());
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut sec_json = String::new();
    let mut sum_med = 0.0;
    for (k, v) in &mut sec_tot {
        v.sort_by(|a, b| a.total_cmp(b));
        let m = pct(v, 0.5);
        sum_med += m;
        sec_json.push_str(&format!("\"{k}\":{m:.1},"));
    }
    let sec_json = sec_json.trim_end_matches(',');
    writeln!(
        out,
        "{{\"kind\":\"step\",\"layer\":\"{}\",\"device\":\"{}\",\"seq_len\":{},\"steps\":{},\"step_us_median\":{:.1},\"step_us_q1\":{:.1},\"step_us_q3\":{:.1},\"sections_us_median\":{{{}}},\"sum_of_sections_us\":{:.1},\"loss_first\":{},\"loss_last\":{},\"all_finite\":{},\"pad_row_zero\":{},\"mask_mode\":\"{}\"}}",
        args.layer,
        args.device,
        args.seq_len,
        times.len(),
        pct(&sorted, 0.5),
        pct(&sorted, 0.25),
        pct(&sorted, 0.75),
        sec_json,
        sum_med,
        losses[0],
        losses[losses.len() - 1],
        all_finite,
        pad_ok,
        args.mask_mode.as_str()
    )?;
    if bd_on {
        emit_bd(&mut out, &args, &bd_steps, pct(&sorted, 0.5))?;
    }
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    pct(&v, 0.5)
}

/// 内側種別ごとの中央値（マイクロ秒・回数・バイト）を JSON 断片にする。
fn inner_json(items: &[&DiagTimerSnapshot]) -> String {
    let mut parts = Vec::new();
    for k in DiagKind::ALL {
        let i = k as usize;
        let us = median(items.iter().map(|d| d.ns[i] as f64 / 1e3).collect());
        let c = median(items.iter().map(|d| d.count[i] as f64).collect());
        let b = median(items.iter().map(|d| d.bytes[i] as f64).collect());
        parts.push(format!(
            "\"{}\":{{\"us\":{us:.1},\"count\":{c:.0},\"bytes\":{b:.0}}}",
            k.name()
        ));
    }
    parts.join(",")
}

/// 層 d の集計行。段・op ラベル・内側種別ごとの中央値（マイクロ秒）を 1 行の JSON で出す。
fn emit_bd(
    w: &mut dyn Write,
    args: &Args,
    steps: &[BdStep],
    step_us_median: f64,
) -> Result<(), Err> {
    let n = steps.len();
    let mut phases = Vec::new();
    for ph in BackwardPhase::ALL {
        let i = ph as usize;
        let us = median(
            steps
                .iter()
                .map(|s| s.snap.phase_ns[i] as f64 / 1e3)
                .collect(),
        );
        let c = median(steps.iter().map(|s| s.snap.phase_count[i] as f64).collect());
        let inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.phase_inner[i]).collect();
        phases.push(format!(
            "\"{}\":{{\"us\":{us:.1},\"count\":{c:.0},\"inner\":{{{}}}}}",
            ph.name(),
            inner_json(&inner)
        ));
    }
    let mut labels: Vec<String> = Vec::new();
    for st in steps {
        for l in &st.snap.vjp_by_label {
            if !labels.contains(&l.label) {
                labels.push(l.label.clone());
            }
        }
    }
    let empty = DiagTimerSnapshot::default();
    let mut vjp = Vec::new();
    for lab in &labels {
        let rows: Vec<_> = steps
            .iter()
            .map(|s| {
                s.snap
                    .vjp_by_label
                    .iter()
                    .find(|x| &x.label == lab)
                    .cloned()
            })
            .collect();
        let us = median(
            rows.iter()
                .map(|r| r.as_ref().map_or(0.0, |x| x.ns as f64 / 1e3))
                .collect(),
        );
        let c = median(
            rows.iter()
                .map(|r| r.as_ref().map_or(0.0, |x| x.count as f64))
                .collect(),
        );
        let inner: Vec<&DiagTimerSnapshot> = rows
            .iter()
            .map(|r| r.as_ref().map_or(&empty, |x| &x.inner))
            .collect();
        vjp.push(format!(
            "\"{lab}\":{{\"us\":{us:.1},\"count\":{c:.0},\"inner\":{{{}}}}}",
            inner_json(&inner)
        ));
    }
    let total_inner: Vec<&DiagTimerSnapshot> = steps.iter().map(|s| &s.snap.total_inner).collect();
    let total = median(steps.iter().map(|s| s.snap.total_ns as f64 / 1e3).collect());
    let sum_ph = median(
        steps
            .iter()
            .map(|s| s.snap.phase_sum_ns() as f64 / 1e3)
            .collect(),
    );
    let resid = median(
        steps
            .iter()
            .map(|s| s.snap.loop_residual_ns() as f64 / 1e3)
            .collect(),
    );
    let wall = median(steps.iter().map(|s| s.backward_us).collect());
    let tear = median(steps.iter().map(|s| s.teardown_us).collect());
    #[cfg(target_os = "macos")]
    let metal = {
        let m =
            |f: fn(&fandhe_ai_backend_metal::fixed_cost_diag::FixedCostCountersSnapshot) -> u64| {
                median(steps.iter().map(|s| f(&s.metal) as f64).collect())
            };
        format!(
            ",\"metal_counters\":{{\"host_uploads\":{:.0},\"upload_bytes\":{:.0},\"host_downloads\":{:.0},\"download_bytes\":{:.0}}}",
            m(|c| c.host_uploads),
            m(|c| c.upload_bytes),
            m(|c| c.host_downloads),
            m(|c| c.download_bytes)
        )
    };
    #[cfg(not(target_os = "macos"))]
    let metal = String::new();
    writeln!(
        w,
        "{{\"kind\":\"backward_breakdown\",\"device\":\"{}\",\"seq_len\":{},\"steps\":{n},\"step_us_median_layer_d\":{step_us_median:.1},\"backward_wall_us\":{wall:.1},\"total_us\":{total:.1},\"phase_sum_us\":{sum_ph:.1},\"loop_residual_us\":{resid:.1},\"teardown_outside_backward_us\":{tear:.1},\"total_inner\":{{{}}},\"phases\":{{{}}},\"vjp_by_label\":{{{}}}{metal},\"mask_mode\":\"{}\"}}",
        args.device,
        args.seq_len,
        inner_json(&total_inner),
        phases.join(","),
        vjp.join(","),
        args.mask_mode.as_str()
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1 step 目の損失を、指定の書き方で計算する（状態を毎回そろえる）。
    fn first_loss(mode: MaskMode, t: usize) -> f32 {
        fandhe_ai::manual_seed(1234);
        let mut params = init_params(42).unwrap();
        zero_row0(&mut params[0]).unwrap();
        let mut opt = AdamW::new(AdamWConfig {
            lr: 1e-3,
            weight_decay: 1e-4,
            ..AdamWConfig::default()
        })
        .unwrap();
        let mut rng = Rng(99);
        let cfg = StepCfg {
            t,
            prof_on: false,
            bd_on: false,
            mask_mode: mode,
        };
        let mk: &dyn Fn() -> Result<Tape, Err> = &|| Ok(fandhe_ai::tape());
        train_step(mk, &mut params, &mut opt, &mut rng, cfg)
            .unwrap()
            .loss
    }

    #[test]
    fn fill_loss_matches_add_first_step() {
        for t in [8usize, 13] {
            let a = first_loss(MaskMode::Add, t);
            let f = first_loss(MaskMode::Fill, t);
            assert!(a.is_finite() && f.is_finite());
            assert_eq!(a, f, "t={t}");
        }
    }

    #[test]
    fn mask_max_forward_matches() {
        let mut rng = Rng(5);
        let t = 13;
        let c = uniform(&mut rng, &[BATCH, CH, t], 1.0).unwrap();
        let mask = make_batch(&mut rng, t).unwrap().mask;
        let pad = pad_mask(&mask).unwrap();
        let tp = fandhe_ai::tape();
        let cv = tp.var(&c);
        let mv = tp.var_no_grad(&mask);
        let a = mask_max(&cv.relu(), MaskArg::Add(&mv)).unwrap().to_tensor();
        let f = mask_max(&cv.relu(), MaskArg::Fill(&pad))
            .unwrap()
            .to_tensor();
        assert_eq!(a.as_slice().unwrap(), f.as_slice().unwrap());
    }
}
