//! 融合 Op の疎な逆伝播（dX・dW・db）と順伝播を単独で呼ぶ診断専用プローブ（イシュー #5149）。
//!
//! 役割: 実 step では dX・dW・db が 1 コマンドバッファ（cb）に入って分けられないため、
//! `MetalBackendOps::conv1d_relu_add_max_backward` を `need` を 1 つずつ立てて単独で呼び、
//! Metal System Trace の cb 単位の GPU 時間で比べる。製品経路は変えず、公開 API だけを使う。
//! 集計は `summarize_probe_5149.py`（標準出力の JSON Lines ブロック順序表と xctrace の
//! `metal-gpu-intervals` を突き合わせる）。
//!
//! 入力は `crates/facade/examples/c3_train_breakdown.rs` の層 0・seq-len 135・加算マスク・batch 64 を再現する
//! （同じ xorshift・init_params(42)・make_batch(Rng(99)) の 1 回目）。embedding の padding 行（id 0）は
//! 更新後の定常状態に合わせて 0 に戻す。g は dlogits（一様 softmax − one-hot、/batch）を fc 重みで引き戻し、
//! 確率 0.3 で 0・他は 1/0.7 倍する dropout 相当をシード固定で掛けた値。
//! arg は同じ x・w で `conv1d_relu_add_max_forward` を走らせて得る。
//!
//! ```sh
//! cargo build --release --example kernel_probe_5149 -p fandhe-ai-backend-metal
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("backend-metal kernel_probe_5149 example requires macOS (Apple Silicon).");
}

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = macos_impl::run() {
        eprintln!("kernel_probe_5149: {e}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::time::Duration;

    use fandhe_ai_backend_metal::MetalBackendOps;
    use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed;
    use fandhe_ai_tensor_core::{BackendOps, Tensor};

    type Err = Box<dyn std::error::Error>;

    const BATCH: usize = 64;
    const VOCAB: usize = 257;
    const EMB: usize = 64;
    const CH: usize = 128;
    const KERNELS: [usize; 3] = [3, 5, 7];
    const CLASSES: usize = 9;
    const T: usize = 135;
    const DROPOUT: f32 = 0.3;
    const PAD_NEG: f32 = -1e9;
    const WARMUP: usize = 5;
    const ITERS: usize = 20;

    /// facade の example と同じ決定的 xorshift64*。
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

    fn uniform(rng: &mut Rng, n: usize, bound: f32) -> Vec<f32> {
        (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * bound).collect()
    }

    struct Params {
        emb: Vec<f32>,
        conv_w: Vec<Vec<f32>>,
        conv_b: Vec<Vec<f32>>,
        fc_w: Vec<f32>,
    }

    /// facade の `init_params(42, 128)` と同じ消費順（emb → (w, b) x3 → fc w → fc b）。
    fn init_params(seed: u64) -> Params {
        let mut rng = Rng(seed);
        let emb = uniform(&mut rng, VOCAB * EMB, 0.1);
        let (mut conv_w, mut conv_b) = (Vec::new(), Vec::new());
        for k in KERNELS {
            let bound = 1.0 / ((EMB * k) as f32).sqrt();
            conv_w.push(uniform(&mut rng, CH * EMB * k, bound));
            conv_b.push(uniform(&mut rng, CH, bound));
        }
        let fb = 1.0 / ((CH * 3) as f32).sqrt();
        let fc_w = uniform(&mut rng, CH * 3 * CLASSES, fb);
        Params {
            emb,
            conv_w,
            conv_b,
            fc_w,
        }
    }

    /// facade の `make_batch`（加算マスク形）と同じ乱数消費。
    fn make_batch(rng: &mut Rng) -> (Vec<i32>, Vec<f32>, Vec<usize>) {
        let mut ids = vec![0i32; BATCH * T];
        let mut mask = vec![0f32; BATCH * T];
        let mut targets = vec![0usize; BATCH];
        for b in 0..BATCH {
            let len = T / 4 + rng.below(T - T / 4 + 1);
            for j in 0..T {
                if j < len {
                    ids[b * T + j] = 1 + rng.below(256) as i32;
                } else {
                    mask[b * T + j] = PAD_NEG;
                }
            }
            targets[b] = rng.below(CLASSES);
        }
        (ids, mask, targets)
    }

    fn t(data: &[f32], shape: &[usize]) -> Result<Tensor<f32>, Err> {
        Ok(Tensor::from_slice(data, shape)?)
    }

    fn line(idx: &mut usize, k: usize, kind: &str, iters: usize) {
        println!("{{\"block_index\":{idx},\"k\":{k},\"kind\":\"{kind}\",\"iters\":{iters}}}");
        *idx += 1;
    }

    pub fn run() -> Result<(), Err> {
        // ブロックの間の休止。PROBE_GAP_MS（0〜1000）で変えられる。既定 100 ms。
        let gap_ms: u64 = std::env::var("PROBE_GAP_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v <= 1000)
            .unwrap_or(100);
        let gap = Duration::from_millis(gap_ms);
        let p = init_params(42);
        let (ids, mask, targets) = make_batch(&mut Rng(99));

        // x: [B, EMB, T]（embedding 出力の transpose を連続化。padding 行は 0）。
        let mut x = vec![0f32; BATCH * EMB * T];
        for b in 0..BATCH {
            for j in 0..T {
                let id = ids[b * T + j] as usize;
                if id == 0 {
                    continue;
                }
                for c in 0..EMB {
                    x[(b * EMB + c) * T + j] = p.emb[id * EMB + c];
                }
            }
        }
        let x = t(&x, &[BATCH, EMB, T])?;
        let mask = t(&mask, &[BATCH, 1, T])?;

        // g: 上流勾配の再現。dlogits = (1/CLASSES - onehot) / BATCH を fc 重みで引き戻し、dropout 相当を掛ける。
        let mut drop_rng = Rng(1234);
        let mut feat_g = vec![0f32; BATCH * CH * 3];
        for b in 0..BATCH {
            for f in 0..CH * 3 {
                let mut s = 0f32;
                for c in 0..CLASSES {
                    let dl = (1.0 / CLASSES as f32 - f32::from(u8::from(c == targets[b])))
                        / BATCH as f32;
                    s += dl * p.fc_w[f * CLASSES + c];
                }
                let keep = drop_rng.unit() >= DROPOUT;
                feat_g[b * CH * 3 + f] = if keep { s / (1.0 - DROPOUT) } else { 0.0 };
            }
        }

        let ops = MetalBackendOps::new();
        let mut ws = Vec::new();
        let mut args = Vec::new();
        let mut gs = Vec::new();
        let mut idx = 0usize;
        for (i, k) in KERNELS.iter().enumerate() {
            let w = t(&p.conv_w[i], &[CH, EMB, *k])?;
            let b = t(&p.conv_b[i], &[CH])?;
            let f = ops.conv1d_relu_add_max_forward(&x, &w, Some(&b), &mask, k / 2)?;
            args.push(f.arg);
            let mut g = vec![0f32; BATCH * CH];
            for n in 0..BATCH {
                g[n * CH..(n + 1) * CH]
                    .copy_from_slice(&feat_g[n * CH * 3 + i * CH..n * CH * 3 + (i + 1) * CH]);
            }
            gs.push(t(&g, &[BATCH, CH])?);
            ws.push((w, b));
        }
        line(&mut idx, 0, "setup", KERNELS.len());
        // GPU のクロックを実 step と同じ高い状態へ上げるための負荷。PROBE_PREHEAT（0〜5000 回）。既定 0。
        let preheat: usize = std::env::var("PROBE_PREHEAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v <= 5000)
            .unwrap_or(0);
        if preheat > 0 {
            let last = KERNELS.len() - 1;
            for _ in 0..preheat {
                ops.conv1d_relu_add_max_forward(
                    &x,
                    &ws[last].0,
                    Some(&ws[last].1),
                    &mask,
                    KERNELS[last] / 2,
                )?;
            }
            line(&mut idx, KERNELS[last], "preheat", preheat);
        }
        std::thread::sleep(gap);

        let need = |dx, dw, db| ConvPoolNeed { dx, dw, db };
        let kinds = [
            ("all", need(true, true, true)),
            ("dx", need(true, false, false)),
            ("dw", need(false, true, false)),
            ("db", need(false, false, true)),
        ];
        for (i, k) in KERNELS.iter().enumerate() {
            let call = |n: ConvPoolNeed| -> Result<(), Err> {
                ops.conv1d_relu_add_max_backward(&x, &ws[i].0, &args[i], &gs[i], k / 2, n)?;
                Ok(())
            };
            for _ in 0..WARMUP {
                call(kinds[0].1)?;
            }
            line(&mut idx, *k, "warmup", WARMUP);
            std::thread::sleep(gap);
            for (name, n) in kinds {
                for _ in 0..ITERS {
                    call(n)?;
                }
                line(&mut idx, *k, name, ITERS);
                std::thread::sleep(gap);
            }
        }
        for (i, k) in KERNELS.iter().enumerate() {
            for _ in 0..ITERS {
                ops.conv1d_relu_add_max_forward(&x, &ws[i].0, Some(&ws[i].1), &mask, k / 2)?;
            }
            line(&mut idx, *k, "fwd", ITERS);
            std::thread::sleep(gap);
        }
        Ok(())
    }
}
