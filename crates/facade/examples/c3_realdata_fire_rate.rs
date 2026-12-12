//! 実データでの融合 Op（`Op::Conv1dReluAddMax`）の発火率と同点の割合の集計（イシュー #5096）。
//!
//! 手元で作り直した学習・validation データ（バイト id・ラベル・seed ごとの初期重みと各 epoch の並び）を
//! 引数のディレクトリから読み、C3（emb 64・conv 64→128 k=3/5/7・relu・加算マスク・時間 max・cat・
//! dropout 0.3・Linear 384→9・CE・AdamW）を 40 epoch 学習する。融合 on と eager（off）を同じ seed で
//! 回し、呼び出しごとの逆伝播の経路・lane ごとの正の同点の割合・loss と更新後 params の bit 一致を数える。
//! 出力は件数と割合だけで、データの中身は出さない。データはリポジトリに置かない。
//!
//! 使い方: `c3_realdata_fire_rate --data <dir> [--seeds 42,43,44] [--epochs 40]`

use fandhe_ai::nn::loss::Reduction;
use fandhe_ai::optim::{AdamW, AdamWConfig};
use fandhe_ai::{Device, Tape, Tensor, Var};
use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, ConvPoolFusedStats};

type Err = Box<dyn std::error::Error>;

const BATCH: usize = 64;
const VOCAB: usize = 257;
const EMB: usize = 64;
const CH: usize = 128;
const KERNELS: [usize; 3] = [3, 5, 7];
const CLASSES: usize = 9;
const PAD_NEG: f32 = -1e9;

fn read_le<T>(p: &str, f: fn([u8; 4]) -> T) -> Result<Vec<T>, Err> {
    let b = std::fs::read(p)?;
    let (words, rest) = b.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{p}: size is not a multiple of 4").into());
    }
    Ok(words.iter().map(|w| f(*w)).collect())
}

fn meta_usize(meta: &str, key: &str) -> Result<usize, Err> {
    let i = meta.find(&format!("\"{key}\"")).ok_or("meta key")?;
    let rest = meta.get(i + key.len() + 3..).ok_or("meta value")?;
    let num: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    Ok(num.parse()?)
}

struct Data {
    ids: Vec<i32>,
    t: usize,
    labels: Vec<i32>,
    val_ids: Vec<i32>,
    t_val: usize,
    val_labels: Vec<i32>,
}

fn load(dir: &str) -> Result<Data, Err> {
    let meta = std::fs::read_to_string(format!("{dir}/meta.json"))?;
    let rd = |n: &str| read_le(&format!("{dir}/{n}"), i32::from_le_bytes);
    let d = Data {
        ids: rd("train_ids.i32")?,
        t: meta_usize(&meta, "t_train")?,
        labels: rd("train_labels.i32")?,
        val_ids: rd("val_ids.i32")?,
        t_val: meta_usize(&meta, "t_val")?,
        val_labels: rd("val_labels.i32")?,
    };
    let ok_ids = |v: &[i32], t: usize| {
        t > 0 && v.len().is_multiple_of(t) && v.iter().all(|&x| (0..VOCAB as i32).contains(&x))
    };
    if !ok_ids(&d.ids, d.t)
        || !ok_ids(&d.val_ids, d.t_val)
        || d.ids.len() / d.t != d.labels.len()
        || d.val_ids.len() / d.t_val != d.val_labels.len()
        || !d.labels.iter().all(|&y| (0..CLASSES as i32).contains(&y))
        || !d
            .val_labels
            .iter()
            .all(|&y| (0..CLASSES as i32).contains(&y))
    {
        return Err("data is inconsistent".into());
    }
    Ok(d)
}

fn read_order(dir: &str, seed: u64, n: usize, epochs: usize) -> Result<Vec<usize>, Err> {
    let v = read_le(&format!("{dir}/order_{seed}.i32"), i32::from_le_bytes)?;
    if v.len() < epochs * n {
        return Err(format!("order_{seed}.i32 is too short").into());
    }
    v.into_iter()
        .take(epochs * n)
        .map(|r| {
            usize::try_from(r)
                .ok()
                .filter(|&r| r < n)
                .ok_or_else(|| "order row out of range".into())
        })
        .collect()
}

fn init_params(dir: &str, seed: u64) -> Result<Vec<Tensor<f32>>, Err> {
    let v = read_le(&format!("{dir}/init_{seed}.f32"), f32::from_le_bytes)?;
    let mut shapes: Vec<Vec<usize>> = vec![vec![VOCAB, EMB]];
    for k in KERNELS {
        shapes.push(vec![CH, EMB, k]);
        shapes.push(vec![CH]);
    }
    shapes.push(vec![CH * 3, CLASSES]);
    shapes.push(vec![CLASSES]);
    let mut off = 0;
    let mut out = Vec::new();
    for s in shapes {
        let n: usize = s.iter().product();
        let part = v.get(off..off + n).ok_or("init file too short")?;
        out.push(Tensor::from_slice(part, &s)?);
        off += n;
    }
    if off != v.len() {
        return Err("init file too long".into());
    }
    Ok(out)
}

fn gather(ids: &[i32], t: usize, rows: &[usize]) -> Result<(Tensor<i32>, Tensor<f32>), Err> {
    let mut x = Vec::with_capacity(rows.len() * t);
    for &r in rows {
        x.extend_from_slice(&ids[r * t..(r + 1) * t]);
    }
    let m: Vec<f32> = x
        .iter()
        .map(|&v| if v > 0 { 0.0 } else { PAD_NEG })
        .collect();
    Ok((
        Tensor::from_slice(&x, &[rows.len(), t])?,
        Tensor::from_slice(&m, &[rows.len(), 1, t])?,
    ))
}

fn zero_row0(emb: &mut Tensor<f32>) -> Result<(), Err> {
    let mut v = emb
        .as_slice()
        .ok_or("embedding is not contiguous")?
        .to_vec();
    v[..EMB].iter_mut().for_each(|x| *x = 0.0);
    *emb = Tensor::from_slice(&v, &[VOCAB, EMB])?;
    Ok(())
}

/// lane ごとの同点の計数。`lanes` は max が正の lane 数、`ties` はそのうち最大値が 2 箇所以上の lane 数。
#[derive(Default, Clone, Copy)]
struct TieCount {
    all_lanes: u64,
    lanes: u64,
    ties: u64,
}

impl TieCount {
    fn add(&mut self, o: &TieCount) {
        self.all_lanes += o.all_lanes;
        self.lanes += o.lanes;
        self.ties += o.ties;
    }
}

/// eager 合成の `relu(conv) + mask`（`[N, O, T]`）から lane ごとの正の同点を数える。
fn count_ties(a: &Tensor<f32>) -> Result<TieCount, Err> {
    let t = *a.shape().last().ok_or("rank")?;
    let v = a.as_slice().ok_or("a is not contiguous")?;
    let mut c = TieCount::default();
    for lane in v.chunks_exact(t) {
        c.all_lanes += 1;
        let m = lane.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if m > 0.0 {
            c.lanes += 1;
            if lane.iter().filter(|&&x| x == m).count() >= 2 {
                c.ties += 1;
            }
        }
    }
    Ok(c)
}

#[allow(clippy::too_many_arguments)]
fn forward<'t>(
    leaves: &[Var<'t>],
    ids: &Tensor<i32>,
    mask: &Var<'t>,
    dropout: f32,
    train: bool,
    fused: bool,
    ties: Option<&mut TieCount>,
) -> Result<Var<'t>, Err> {
    let emb = leaves[0].embedding(ids, Some(0))?;
    let x = emb.transpose(1, 2)?;
    let mut ties = ties;
    let mut pooled = Vec::new();
    for (i, k) in KERNELS.iter().enumerate() {
        let (w, b) = (&leaves[1 + 2 * i], &leaves[2 + 2 * i]);
        if let Some(tc) = ties.as_deref_mut() {
            // 同点の計数専用の eager 合成（逆伝播には使わない。診断カウンタは増えない）。
            let a = x
                .conv1d(w, Some(b), 1, k / 2, 1, 1)?
                .relu()
                .add(mask)?
                .to_tensor();
            tc.add(&count_ties(&a)?);
        }
        let mx = if fused {
            fandhe_ai_autodiff::conv_pool_fused::__conv1d_relu_add_max(&x, w, Some(b), mask, k / 2)?
        } else {
            x.conv1d(w, Some(b), 1, k / 2, 1, 1)?
                .relu()
                .add(mask)?
                .max(Some(2))?
        };
        pooled.push(mx);
    }
    let mut feat = Var::cat(&pooled, 1)?;
    if dropout > 0.0 {
        feat = feat.dropout(dropout, train)?;
    }
    Ok(feat.matmul(&leaves[7])?.add(&leaves[8])?)
}

fn predict(
    device: Device,
    params: &[Tensor<f32>],
    ids: &[i32],
    t: usize,
    fused: bool,
    ties: &mut TieCount,
) -> Result<Vec<usize>, Err> {
    let n = ids.len() / t;
    let mut out = Vec::with_capacity(n);
    for start in (0..n).step_by(BATCH) {
        let rows: Vec<usize> = (start..(start + BATCH).min(n)).collect();
        let (idt, mask_t) = gather(ids, t, &rows)?;
        let tape: Tape = fandhe_ai::tape_for(device)?;
        let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var_no_grad(p)).collect();
        let mask = tape.var_no_grad(&mask_t);
        let logits = forward(&leaves, &idt, &mask, 0.0, false, fused, Some(ties))?.to_tensor();
        let v = logits.as_slice().ok_or("logits are not contiguous")?;
        for row in v.as_chunks::<CLASSES>().0 {
            let mut best = 0;
            for (j, x) in row.iter().enumerate() {
                if *x > row[best] {
                    best = j;
                }
            }
            out.push(best);
        }
    }
    Ok(out)
}

struct RunOut {
    loss_bits: Vec<u32>,
    param_bits: Vec<u32>,
    val_correct: usize,
    val_correct_per_epoch: Vec<usize>,
    train_stats: ConvPoolFusedStats,
    val_stats: ConvPoolFusedStats,
    train_ties: TieCount,
    val_ties: TieCount,
    nonfinite_loss: u64,
}

fn merge(dst: &mut ConvPoolFusedStats, s: ConvPoolFusedStats) {
    dst.fwd_fused += s.fwd_fused;
    dst.bwd_sparse_backend += s.bwd_sparse_backend;
    dst.bwd_sparse_ref += s.bwd_sparse_ref;
    for (k, v) in s.fwd_eager {
        *dst.fwd_eager.entry(k).or_insert(0) += v;
    }
    for (k, v) in s.bwd_dense {
        *dst.bwd_dense.entry(k).or_insert(0) += v;
    }
}

fn run(dir: &str, data: &Data, seed: u64, epochs: usize, fused: bool) -> Result<RunOut, Err> {
    let device = Device::Cpu;
    let n = data.labels.len();
    let order = read_order(dir, seed, n, epochs)?;
    fandhe_ai::manual_seed(seed);
    let mut params = init_params(dir, seed)?;
    zero_row0(&mut params[0])?;
    let mut opt = AdamW::new(AdamWConfig {
        lr: 1e-3,
        weight_decay: 1e-4,
        ..AdamWConfig::default()
    })?
    .with_bias_correction(false);
    let _ = fandhe_ai::tape_for(device)?;
    let _ = __conv_pool_fused_stats_take();
    let mut o = RunOut {
        loss_bits: Vec::new(),
        param_bits: Vec::new(),
        val_correct: 0,
        val_correct_per_epoch: Vec::new(),
        train_stats: ConvPoolFusedStats::default(),
        val_stats: ConvPoolFusedStats::default(),
        train_ties: TieCount::default(),
        val_ties: TieCount::default(),
        nonfinite_loss: 0,
    };
    for e in 0..epochs {
        for chunk in order[e * n..(e + 1) * n].chunks(BATCH) {
            let (ids, mask_t) = gather(&data.ids, data.t, chunk)?;
            let tg: Vec<i32> = chunk.iter().map(|&r| data.labels[r]).collect();
            let targets = Tensor::from_slice(&tg, &[chunk.len()])?;
            let tape: Tape = fandhe_ai::tape_for(device)?;
            let leaves: Vec<Var<'_>> = params.iter().map(|p| tape.var(p)).collect();
            let mask = tape.var_no_grad(&mask_t);
            let logits = forward(
                &leaves,
                &ids,
                &mask,
                0.3,
                true,
                fused,
                if fused { Some(&mut o.train_ties) } else { None },
            )?;
            let loss = logits.cross_entropy_loss(&targets, 1, Reduction::Mean)?;
            let grads = tape.backward(&loss)?;
            let mut g: Vec<Tensor<f32>> = Vec::with_capacity(leaves.len());
            for l in &leaves {
                g.push(grads.get(l)?.ok_or("gradient is missing")?.clone());
            }
            let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> = params.iter().zip(g.iter()).collect();
            let updated = opt.step(&pairs)?;
            let lv = loss.to_tensor().get(&[]).ok_or("loss is not a scalar")?;
            if !lv.is_finite() {
                o.nonfinite_loss += 1;
            }
            o.loss_bits.push(lv.to_bits());
            drop(grads);
            drop((loss, logits, mask, leaves));
            drop(tape);
            params = updated;
            zero_row0(&mut params[0])?;
        }
        merge(&mut o.train_stats, __conv_pool_fused_stats_take());
        let pred = predict(
            device,
            &params,
            &data.val_ids,
            data.t_val,
            fused,
            &mut o.val_ties,
        )?;
        merge(&mut o.val_stats, __conv_pool_fused_stats_take());
        o.val_correct = pred
            .iter()
            .zip(&data.val_labels)
            .filter(|(p, y)| **p as i32 == **y)
            .count();
        o.val_correct_per_epoch.push(o.val_correct);
    }
    for p in &params {
        o.param_bits
            .extend(p.as_slice().ok_or("param")?.iter().map(|v| v.to_bits()));
    }
    Ok(o)
}

fn pct(a: u64, b: u64) -> String {
    if b == 0 {
        "n/a".into()
    } else {
        format!("{:.4}%", 100.0 * a as f64 / b as f64)
    }
}

fn report(tag: &str, s: &ConvPoolFusedStats, ties: &TieCount) {
    let dense: u64 = s.bwd_dense.values().sum();
    let sparse = s.bwd_sparse_backend + s.bwd_sparse_ref;
    let eager: u64 = s.fwd_eager.values().sum();
    // 使用率の分母は順伝播で eager に戻った呼び出しも含む全呼び出し。
    let calls = sparse + dense + eager;
    println!(
        "  [{tag}] fwd_fused={} fwd_eager={} {:?} | calls={calls} sparse={sparse} ({}) \
         (backend={} ref={}) dense={dense} {:?}",
        s.fwd_fused,
        eager,
        s.fwd_eager,
        pct(sparse, calls),
        s.bwd_sparse_backend,
        s.bwd_sparse_ref,
        s.bwd_dense
    );
    println!(
        "  [{tag}] lanes={} positive_max_lanes={} positive_tie_lanes={} (of positive: {}, of all: {})",
        ties.all_lanes,
        ties.lanes,
        ties.ties,
        pct(ties.ties, ties.lanes),
        pct(ties.ties, ties.all_lanes)
    );
}

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

fn main() -> Result<(), Err> {
    let args: Vec<String> = std::env::args().collect();
    let dir = arg(&args, "--data").ok_or("--data <dir>")?.to_string();
    let epochs: usize = arg(&args, "--epochs").unwrap_or("40").parse()?;
    let seeds: Vec<u64> = arg(&args, "--seeds")
        .unwrap_or("42,43,44")
        .split(',')
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let data = load(&dir)?;
    println!(
        "train_rows={} val_rows={} epochs={epochs}",
        data.labels.len(),
        data.val_labels.len()
    );
    let mut all_train = ConvPoolFusedStats::default();
    let mut all_ties = TieCount::default();
    for seed in seeds {
        let on = run(&dir, &data, seed, epochs, true)?;
        let off = run(&dir, &data, seed, epochs, false)?;
        println!("seed {seed}:");
        report("train on", &on.train_stats, &on.train_ties);
        report("val   on", &on.val_stats, &on.val_ties);
        let loss_eq = on.loss_bits == off.loss_bits;
        let first_diff = on
            .loss_bits
            .iter()
            .zip(&off.loss_bits)
            .position(|(a, b)| a != b);
        let param_diff = on
            .param_bits
            .iter()
            .zip(&off.param_bits)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "  steps={} nonfinite_loss={} loss_bits_equal={loss_eq} first_loss_diff_step={first_diff:?} \
             param_bits_diff_elems={param_diff}/{} val_correct on={} off={} (per-epoch equal={})",
            on.loss_bits.len(),
            on.nonfinite_loss,
            on.param_bits.len(),
            on.val_correct,
            off.val_correct,
            on.val_correct_per_epoch == off.val_correct_per_epoch
        );
        merge(&mut all_train, on.train_stats);
        all_ties.add(&on.train_ties);
    }
    println!("all seeds:");
    report("train on", &all_train, &all_ties);
    Ok(())
}
