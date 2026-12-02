//! CPU GEMM 計測バイナリ（#24・TASK-1.6d）。
//!
//! 計測コアは `bench-harness::protocol::run`（warmup/計測とも 20 回以上・中央値/Q1/Q3 集計）。
//! `gemm::BlockSizes`／`gemm_parallel_tuned` のオーバーサブスクリプション係数を実測スイープできる。
//!
//! - ターゲット名: `Cargo.toml` の `[[example]]` で `cpu_gemm_bench` に指定する。
//!   `crates/backend-metal`・`crates/facade` にも同名の `examples/gemm_bench.rs` があり、
//!   素の名前では出力先（`target/debug/examples/gemm_bench`）が衝突するため。
//! - `examples/` に置く理由: `dev-dependencies`（`bench-harness`）を使いつつ、通常の
//!   `cargo test`／CI では実行せず、ビルド検証だけを走らせる（self-hosted runner を占有しない。`ci.md`）。
//!
//! ## 使い方
//!
//! - `cargo run --release -p fandhe-ai-backend-cpu --example cpu_gemm_bench` — 既定サイズ
//!   （512/2048/4096）で naive/blocked/parallel を計測し、改善比・並列効率を表示する
//!   （naive@4096 は所要時間過大のため計測せず、blocked@4096 を分母に使う）
//! - 同 `-- sweep` — M=N=K=2048 での MC/KC/NC 座標降下法スイープと、
//!   512/2048 でのオーバーサブスクリプション係数（1/2/4）スイープ
//!
//! いずれも `MeasurementConfig::default()`（warmup 20・iters 20）を使う。

use bench_harness::rng::Xorshift64Star;
use bench_harness::{Measurement, MeasurementConfig, run as bench_run};
use fandhe_ai_backend_cpu::gemm::{BlockSizes, gemm_blocked, gemm_naive, gemm_parallel_tuned};
use std::fmt::Write as _;

/// 決定的シード（PoC-v2-1・PoC-v2-5 と同一値。`rng.rs` の xorshift64* 系列を
/// 揃えることで、本計測と過去 PoC 実測が同じ入力分布に基づくことを保証する）。
const SEED: u64 = 0xC0FFEE;

/// `/proc/loadavg` の 1 分平均値を読む（Linux 限定。読み取り失敗時は計測を
/// 止めずに `None` を返す）。並列実行される他エージェントのビルド負荷が
/// 計測に混入していないかを記録に残すための補助情報（advisor 指摘。
/// `docs/perf/cpu-gemm-rayon-tuning.md` に転記する）。
fn loadavg_1min() -> Option<f64> {
    let content = std::fs::read_to_string("/proc/loadavg").ok()?;
    content.split_whitespace().next()?.parse().ok()
}

fn tflops(size: usize, median_secs: f64) -> f64 {
    let flops = 2.0 * (size as f64).powi(3);
    flops / median_secs / 1e12
}

fn measure(
    name: &str,
    size: usize,
    config: &MeasurementConfig,
    kernel: impl FnMut(&[f32], &[f32], &mut [f32], usize, usize, usize),
) -> Measurement {
    let mut kernel = kernel;
    let mut rng = Xorshift64Star::new(SEED);
    let a = rng.fill_vec(size * size);
    let b = rng.fill_vec(size * size);
    let mut c = vec![0.0f32; size * size];

    let measurement = bench_run(config, || {
        c.iter_mut().for_each(|v| *v = 0.0);
        kernel(&a, &b, &mut c, size, size, size);
    })
    .expect("MeasurementConfig::default は下限（20/20）を満たすため失敗しない");

    // `q1_secs`／`q3_secs` は所要時間（秒）の四分位で、TFLOPS は時間の逆数のため大小が反転する。
    // 表示ラベルどおり tflops_q1 ≦ tflops_q3（スループットの昇順）になるよう、変換後に値を入れ替えて渡す。
    let tflops_median = tflops(size, measurement.median_secs);
    let tflops_q1 = tflops(size, measurement.q3_secs);
    let tflops_q3 = tflops(size, measurement.q1_secs);
    println!(
        "kernel={name} size={size} warmup={} iters={} median_tflops={:.4} tflops_q1={:.4} tflops_q3={:.4} loadavg={:?}",
        measurement.warmup,
        measurement.iters,
        tflops_median,
        tflops_q1,
        tflops_q3,
        loadavg_1min(),
    );
    measurement
}

/// 既定モード: naive/blocked/parallel を同一 `MeasurementConfig` で計測し
/// 改善比・並列効率を表示する（受け入れ条件「PoC-v2-1 比の性能改善比が
/// 再現される」の直接確認）。
///
/// naive@2048 以上は 1 回あたり数秒〜十数秒かかり 40 回（warmup20+iters20）
/// では数分〜十数分に達する（本環境は QEMU Virtual CPU であり PoC-v2-1
/// 実測環境の Apple M4 Max より実測 TFLOPS が 1 桁以上小さいことが 512 での
/// 事前計測で判明した。当初計画は 4096 のみ naive を省く想定だったが、
/// 本環境の実測に基づき閾値を 2048 に前倒しした）。プロトコル遵守
/// （20/20 必須。TASK-8.1）を保ったまま実行時間を抑えるため、2048 以上では
/// naive を計測せず blocked を単一スレッド基準（分母）として使う
/// （PoC README「計測結果」節が「blocked は naive とほぼ同等、2048/4096
/// ではむしろ naive をやや下回る」と記録しており、blocked を分母にする
/// ことは改善比を過大評価しない安全側の選択である）。
fn run_default(sizes: &[usize]) {
    let config = MeasurementConfig::default();
    println!("threads={}", rayon::current_num_threads());
    println!("loadavg_before={:?}", loadavg_1min());

    for &size in sizes {
        let blocked = measure("blocked", size, &config, |a, b, c, m, n, k| {
            gemm_blocked(a, b, c, m, n, k).unwrap();
        });
        // baseline_name は実際に分母として使った median_secs の由来カーネル名と一致させる。
        // `.min()` で選ぶのは naive・blocked のうち実測が速い方なので、比較結果に応じて
        // 明示的にラベルを選ぶ（512 では blocked が naive を上回りうる）。
        let (baseline_name, baseline_median) = if size >= 2048 {
            ("blocked", blocked.median_secs)
        } else {
            let naive = measure("naive", size, &config, |a, b, c, m, n, k| {
                gemm_naive(a, b, c, m, n, k).unwrap();
            });
            if naive.median_secs <= blocked.median_secs {
                ("naive", naive.median_secs)
            } else {
                ("blocked", blocked.median_secs)
            }
        };
        let parallel = measure("parallel", size, &config, |a, b, c, m, n, k| {
            gemm_parallel_tuned(a, b, c, m, n, k, BlockSizes::poc_v2_1_default(), 1).unwrap();
        });

        let ratio = baseline_median / parallel.median_secs;
        let threads = rayon::current_num_threads().max(1) as f64;
        let efficiency = ratio / threads;
        println!(
            "size={size} improvement_ratio(parallel/{baseline_name})={ratio:.3}x parallel_efficiency={efficiency:.3} (poc_range=0.37-0.53)"
        );
    }
    println!("loadavg_after={:?}", loadavg_1min());
}

/// `sweep` モード: MC/KC/NC の座標降下法スイープ（M=N=K=2048）と、
/// オーバーサブスクリプション係数（1/2/4）スイープ（512・2048）。
///
/// 27（=3^3）通りの全数探索は 1 点あたり計測 20/20 回で数十秒かかり非現実的なため、
/// 「MC → KC → NC の順に、直前で選んだ最良値を固定して次を振る」座標降下法（9 点）に縮小した
/// （全数探索ではない旨を記録に明記する）。各段の median_secs 最小の候補を `best` に反映して
/// 次段へ引き継ぐ。採否は median_secs の単純比較で、Q1〜Q3 幅による有意差判定は行わず、
/// 出力の中央値を目視で `docs/perf/cpu-gemm-rayon-tuning.md` へ転記する。
fn run_sweep() {
    let config = MeasurementConfig::default();
    println!("threads={}", rayon::current_num_threads());
    println!("loadavg_before={:?}", loadavg_1min());

    let size = 2048usize;
    // 座標降下法の「直前で選んだ最良値を固定」を実装する。各段の計測後に
    // `median_secs` 最小の候補で `best` を更新し、次段へ引き継ぐ。
    let mut best = BlockSizes::poc_v2_1_default();

    let mut best_mc_secs = f64::INFINITY;
    for &mc in &[64usize, 128, 256] {
        let blocks = BlockSizes { mc, ..best };
        let m = measure(
            &format!("sweep_mc={mc}"),
            size,
            &config,
            move |a, b, c, m, n, k| {
                gemm_parallel_tuned(a, b, c, m, n, k, blocks, 1).unwrap();
            },
        );
        if m.median_secs < best_mc_secs {
            best_mc_secs = m.median_secs;
            best.mc = mc;
        }
    }

    let mut best_kc_secs = f64::INFINITY;
    for &kc in &[128usize, 256, 512] {
        let blocks = BlockSizes { kc, ..best };
        let m = measure(
            &format!("sweep_kc={kc}"),
            size,
            &config,
            move |a, b, c, m, n, k| {
                gemm_parallel_tuned(a, b, c, m, n, k, blocks, 1).unwrap();
            },
        );
        if m.median_secs < best_kc_secs {
            best_kc_secs = m.median_secs;
            best.kc = kc;
        }
    }

    let mut best_nc_secs = f64::INFINITY;
    for &nc in &[256usize, 512, 1024] {
        let blocks = BlockSizes { nc, ..best };
        let m = measure(
            &format!("sweep_nc={nc}"),
            size,
            &config,
            move |a, b, c, m, n, k| {
                gemm_parallel_tuned(a, b, c, m, n, k, blocks, 1).unwrap();
            },
        );
        if m.median_secs < best_nc_secs {
            best_nc_secs = m.median_secs;
            best.nc = nc;
        }
    }
    println!("sweep_best mc={} kc={} nc={}", best.mc, best.kc, best.nc);

    for &osize in &[512usize, 2048] {
        for &oversub in &[1usize, 2, 4] {
            measure(
                &format!("sweep_oversub={oversub}"),
                osize,
                &config,
                move |a, b, c, m, n, k| {
                    gemm_parallel_tuned(a, b, c, m, n, k, BlockSizes::poc_v2_1_default(), oversub)
                        .unwrap();
                },
            );
        }
    }

    println!("loadavg_after={:?}", loadavg_1min());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("sweep") {
        run_sweep();
        return;
    }

    let sizes: Vec<usize> = args
        .get(1)
        .map(|s| {
            s.split(',')
                .map(|part| {
                    part.parse().unwrap_or_else(|e| {
                        let mut msg = String::new();
                        let _ = write!(msg, "不正なサイズ指定 {part:?}: {e}");
                        panic!("{msg}");
                    })
                })
                .collect()
        })
        .unwrap_or_else(|| vec![512, 2048, 4096]);

    run_default(&sizes);
}
