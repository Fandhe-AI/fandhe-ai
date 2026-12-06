//! C3 conv1d（N=64・Cin=64・Cout=128・L=256・G=1）が `gemm_batched` へ渡す 9 形について、
//! 戦略選択（`choose_batch_strategy`）と SME 選択・時間を記録する診断（イシュー #4899）。
//! - 呼び出しは `Tape` 上の本物の conv1d 順伝播・逆伝播を `RecordingOps` で記録して得る。
//! - CI で回るのは形表の一致と戦略の判定だけ。時間の `#[ignore]` 診断は Mac mini で測る。
//! - 時間の大小には `assert` しない。手順と解釈は `docs/perf/train-c3-step-breakdown.md` §15.6。

use std::sync::{Arc, Mutex};
use std::time::Instant;

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

use super::*;

const KERNELS: [usize; 3] = [3, 5, 7];
const CIN: usize = 64;
const COUT: usize = 128;
const LEN: usize = 256;

#[derive(Clone)]
struct Call {
    strict: bool,
    a: Tensor<f32>,
    b: Tensor<f32>,
    batch_shape: Vec<usize>,
    mkn: (usize, usize, usize),
    ta: bool,
    tb: bool,
    a_bcast: bool,
}

type Log = Arc<Mutex<Vec<Call>>>;

/// `gemm_batched*` の引数を記録して `CpuBackendOps` へ委譲する。既定実装へ落とさないため明示委譲する。
struct RecordingOps {
    inner: CpuBackendOps,
    log: Log,
}

impl RecordingOps {
    fn record(&self, strict: bool, a: &Tensor<f32>, b: &Tensor<f32>) {
        let plan = fandhe_ai_tensor_core::batched_matmul_plan(a.shape(), b.shape()).unwrap();
        let bs = plan.batch_shape().to_vec();
        let (m, k, n) = (plan.m(), plan.k(), plan.n());
        let ta = BatchedOperand::view(a, &bs, m, k).is_some_and(|v| v.transposed);
        let tb = BatchedOperand::view(b, &bs, k, n).is_some_and(|v| v.transposed);
        let batch_len: usize = bs.iter().product();
        let a_batch: usize = a.shape()[..a.rank() - 2].iter().product();
        self.log.lock().unwrap().push(Call {
            strict,
            a: a.clone(),
            b: b.clone(),
            batch_shape: bs,
            mkn: (m, k, n),
            ta,
            tb,
            a_bcast: a_batch == 1 && batch_len > 1,
        });
    }
}

impl BackendOps for RecordingOps {
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.gemm(a, b)
    }
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.record(false, a, b);
        self.inner.gemm_batched(a, b)
    }
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.record(true, a, b);
        self.inner.gemm_batched_fp32_strict(a, b)
    }
    fn im2col(
        &self,
        input: &Tensor<f32>,
        params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        self.inner.im2col(input, params)
    }
    fn col2im(
        &self,
        d_col: &Tensor<f32>,
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        self.inner.col2im(d_col, input_shape, params)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.inner.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.sum(a, dim)
    }
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.inner.max(a, dim)
    }
}

fn rand_tensor(rng: &mut Xorshift64Star, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(rng.fill_vec(n), shape).unwrap()
}

/// k=3/5/7 の C3 conv1d を順に順伝播・逆伝播し、k ごとの `gemm_batched*` 呼び出しを返す。
fn record_c3_calls(n_batch: usize) -> Vec<(usize, Call)> {
    let mut rng = Xorshift64Star::new(0x4899);
    let mut out = Vec::new();
    for &k in &KERNELS {
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let ops = RecordingOps {
            inner: CpuBackendOps::new(),
            log: Arc::clone(&log),
        };
        let tape = Tape::new_with_ops(Box::new(ops));
        let x = tape.var(&rand_tensor(&mut rng, &[n_batch, CIN, LEN]));
        let w = tape.var(&rand_tensor(&mut rng, &[COUT, CIN, k]));
        let b = tape.var(&rand_tensor(&mut rng, &[COUT]));
        let y = x.conv1d(&w, Some(&b), 1, k / 2, 1, 1).unwrap();
        let loss = y.sum(None).unwrap();
        tape.backward(&loss).unwrap();
        out.extend(log.lock().unwrap().drain(..).map(|c| (k, c)));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Fwd,
    Dw,
    Dx,
}

impl Section {
    fn name(self) -> &'static str {
        match self {
            Section::Fwd => "fwd",
            Section::Dw => "dW",
            Section::Dx => "dX",
        }
    }
}

/// `(k_conv, 区分, m, k, n, 転置 (a,b), A の broadcast)`。バッチは `[N, 1]`。
type ShapeRow = (usize, Section, usize, usize, usize, (bool, bool), bool);

fn c3_gemm_shapes() -> Vec<ShapeRow> {
    let mut v = Vec::new();
    for &kc in &KERNELS {
        let kk = CIN * kc;
        v.push((kc, Section::Fwd, COUT, kk, LEN, (false, false), true));
        v.push((kc, Section::Dw, COUT, LEN, kk, (false, true), false));
        v.push((kc, Section::Dx, kk, COUT, LEN, (true, false), true));
    }
    v
}

fn section_of(c: &Call) -> Section {
    match (c.strict, c.ta, c.tb) {
        (false, _, _) => Section::Fwd,
        (true, false, true) => Section::Dw,
        _ => Section::Dx,
    }
}

fn row_of(k_conv: usize, c: &Call) -> ShapeRow {
    let (m, k, n) = c.mkn;
    (k_conv, section_of(c), m, k, n, (c.ta, c.tb), c.a_bcast)
}

/// 本番 SME 経路を選ぶ形か。aarch64 以外では常に `false`。
fn sme_selected(m: usize, n: usize, k: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        crate::gemm_blis::sme_kernel_selected_for_shape(m, n, k)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (m, n, k);
        false
    }
}

fn transpose_of(t: (bool, bool)) -> GemmTranspose {
    match t {
        (false, false) => GemmTranspose::Nn,
        (true, false) => GemmTranspose::Tn,
        _ => GemmTranspose::Nt,
    }
}

#[test]
fn c3_gemm_batched_calls_match_shape_table() {
    let calls = record_c3_calls(2);
    assert_eq!(calls.len(), 9, "gemm_batched* の呼び出し数");
    let mut got: Vec<ShapeRow> = calls.iter().map(|(k, c)| row_of(*k, c)).collect();
    let mut want = c3_gemm_shapes();
    got.sort();
    want.sort();
    assert_eq!(got, want);
    assert!(calls.iter().all(|(_, c)| c.batch_shape == [2, 1]));
}

#[test]
fn c3_strategy_matches_sme_gate() {
    for threads in [8usize, 10] {
        for (kc, sec, m, k, n, t, _) in c3_gemm_shapes() {
            let got = choose_batch_strategy(64, (m, k, n), threads, t);
            let sme = sme_selected(m, n, k);
            let want = if sme {
                BatchGemmStrategy::PerGemmParallel
            } else {
                BatchGemmStrategy::BatchParallel
            };
            assert_eq!(got, want, "k_conv={kc} {} m={m} k={k} n={n}", sec.name());
            let elig = batch_parallel_serial_eligible(m, n, k, transpose_of(t));
            assert!(!sme || !elig);
        }
    }
}

fn median_min_max(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

fn time_arm(c: &Call, s: BatchGemmStrategy) -> (Vec<f32>, (f64, f64, f64)) {
    let (m, k, n) = c.mkn;
    let total: usize = c.batch_shape.iter().product::<usize>() * m * n;
    let run = || {
        let mut out = zeroed_output(total);
        gemm_batched_into_with_strategy(&c.a, &c.b, &c.batch_shape, (m, k, n), &mut out, Some(s))
            .unwrap();
        out
    };
    let mut last = Vec::new();
    for _ in 0..3 {
        last = run();
    }
    let mut ms = Vec::new();
    for _ in 0..11 {
        let t = Instant::now();
        last = run();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    (last, median_min_max(ms))
}

/// 実行: `cargo test --release -p fandhe-ai-backend-cpu --lib batch_strategy_c3_diag::c3_gemm_batched_strategy_report
/// -- --ignored --exact --nocapture --test-threads=1`。`C3DIAG ` 行が機械可読の 1 形 1 行。
#[test]
#[ignore = "実機計測用の診断（Mac mini で実行。docs/perf/train-c3-step-breakdown.md §15.6）"]
fn c3_gemm_batched_strategy_report() {
    let threads = crate::thread_limit::effective_num_threads(rayon::current_num_threads());
    let sme = crate::sme_detect::sme_report();
    println!(
        "C3ENV arch={} rayon_threads={} effective_threads={} sme_production_enabled={} sme_os_flag={} sme_svl_bytes={:?} sme_kernel_enabled={}",
        std::env::consts::ARCH,
        rayon::current_num_threads(),
        threads,
        crate::gemm_blis::sme_production_enabled(),
        sme.os_flag,
        sme.svl_bytes,
        sme.kernel_enabled
    );
    for (kc, c) in record_c3_calls(64) {
        let (kconv, sec, m, k, n, t, bcast) = row_of(kc, &c);
        let batch_len: usize = c.batch_shape.iter().product();
        let auto = choose_batch_strategy(batch_len, (m, k, n), threads, t);
        let sme_sel = sme_selected(m, n, k);
        let elig = batch_parallel_serial_eligible(m, n, k, transpose_of(t));
        let (xo, (pm, pmin, pmax)) = time_arm(&c, BatchGemmStrategy::PerGemmParallel);
        let (yo, (bm, bmin, bmax)) = time_arm(&c, BatchGemmStrategy::BatchParallel);
        let mismatch = xo
            .iter()
            .zip(&yo)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        let max_abs = xo
            .iter()
            .zip(&yo)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        if !sme_sel {
            assert_eq!(
                mismatch,
                0,
                "SME 非選択の形は bit 一致（k_conv={kconv} {})",
                sec.name()
            );
        }
        println!(
            "C3DIAG k_conv={kconv} section={} batch={batch_len} m={m} k={k} n={n} transpose={:?} a_bcast={bcast} work={} auto={:?} sme_selected={sme_sel} serial_eligible={elig} per_gemm_ms_median={pm:.4} per_gemm_ms_min={pmin:.4} per_gemm_ms_max={pmax:.4} batch_ms_median={bm:.4} batch_ms_min={bmin:.4} batch_ms_max={bmax:.4} bit_mismatch={mismatch} max_abs_diff={max_abs:e}",
            sec.name(),
            transpose_of(t),
            m * n * k,
            auto
        );
    }
}
