//! 空と小さいコマンドバッファ（cb）の commit〜GPU 開始・GPU 終了〜完了通知の固定費を測る診断バイナリ
//! （イシュー #4990）。C3 学習から切り離し、ライブラリの `encode_inner`・`flush_locked` と同じ順序
//! （autoreleasepool 内で cb 生成 → encoder → commit → waitUntilCompleted）を `ctx.queue()` 上で再現する。
//!
//! 1 cb = 1 行の jsonl を `--out`（絶対パス・新規作成のみ）へ書く。時刻は `systemUptime` と同じ時間軸の秒。
//! 手順・指標・判定規則は `docs/perf/logs/train-c3-breakdown-4701/cmdbuf-fixed-cost-4990/PROCEDURE.txt`、
//! 集計は `scripts/bench/framework-compare/summarize_cmdbuf_fixed_cost_4990.py`。
//!
//! ```sh
//! cargo run -p fandhe-ai-backend-metal --example cmdbuf_fixed_cost --release -- --round=1 --out=/abs/path.jsonl
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {
    println!(
        "backend-metal cmdbuf_fixed_cost example requires macOS (Apple Silicon). \
         run: cargo run -p fandhe-ai-backend-metal --example cmdbuf_fixed_cost --release -- --round=1 --out=<abs path>"
    );
}

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = macos_impl::run() {
        eprintln!("cmdbuf_fixed_cost: {e}");
        std::process::exit(1);
    }
}

/// 引数・条件表・順序検査・jsonl 整形の純関数（Linux の `cargo test` でも検証する）。
#[cfg(any(target_os = "macos", test))]
mod core {
    /// 間隔（sync の直前に GPU を空ける時間。µs）。C3 の cb 間 0.23〜5.65 ms を挟む。
    pub const GAPS_US: [u64; 5] = [0, 250, 1000, 5000, 20000];
    /// burst の 1 バッチあたりの cb 数（C3 の add 16・fill 22）。
    pub const BURST_KS: [usize; 2] = [16, 22];
    pub const SYNC_COUNT: usize = 200;
    pub const BURST_BATCHES: usize = 30;
    pub const WARMUP_COUNT: usize = 50;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        Empty,
        Small,
    }

    impl Kind {
        pub fn name(self) -> &'static str {
            match self {
                Kind::Empty => "empty",
                Kind::Small => "small",
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        Sync { gap_us: u64 },
        Burst { k: usize },
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Cond {
        pub kind: Kind,
        pub mode: Mode,
    }

    impl Cond {
        pub fn name(&self) -> String {
            match self.mode {
                Mode::Sync { gap_us } => format!("sync-{}-g{gap_us}", self.kind.name()),
                Mode::Burst { k } => format!("burst-{}-k{k}", self.kind.name()),
            }
        }

        /// 計測対象（warmup を除く）の cb 数。
        #[cfg(test)]
        pub fn cb_count(&self) -> usize {
            match self.mode {
                Mode::Sync { .. } => SYNC_COUNT,
                Mode::Burst { k } => k * BURST_BATCHES,
            }
        }
    }

    /// 14 条件（sync 10 + burst 4）。
    pub fn conds() -> Vec<Cond> {
        let mut v = Vec::new();
        for kind in [Kind::Empty, Kind::Small] {
            for gap_us in GAPS_US {
                v.push(Cond {
                    kind,
                    mode: Mode::Sync { gap_us },
                });
            }
        }
        for kind in [Kind::Empty, Kind::Small] {
            for k in BURST_KS {
                v.push(Cond {
                    kind,
                    mode: Mode::Burst { k },
                });
            }
        }
        v
    }

    /// round r（1 始まり）は r 番目の条件から始めて巡回する。
    pub fn rotated(conds: &[Cond], round: usize) -> Vec<Cond> {
        if conds.is_empty() {
            return Vec::new();
        }
        let s = (round.max(1) - 1) % conds.len();
        conds[s..]
            .iter()
            .chain(conds[..s].iter())
            .copied()
            .collect()
    }

    /// 1 プロセスの期待 cb 数（warmup + 全条件）。
    #[cfg(test)]
    pub fn expected_cb_total(conds: &[Cond]) -> usize {
        WARMUP_COUNT + conds.iter().map(Cond::cb_count).sum::<usize>()
    }

    #[derive(Debug, PartialEq)]
    pub struct Args {
        pub round: usize,
        pub out: String,
        pub probe_empty: bool,
    }

    /// 許可リスト方式で解析する。未知の引数・重複・相対パスの `--out` は拒否する。
    pub fn parse_args<I: IntoIterator<Item = String>>(it: I) -> Result<Args, String> {
        let mut round: Option<usize> = None;
        let mut out: Option<String> = None;
        let mut probe = false;
        for arg in it {
            if let Some(v) = arg.strip_prefix("--round=") {
                if round.is_some() {
                    return Err("--round が重複している".into());
                }
                let r: usize = v.parse().map_err(|_| format!("--round が不正: '{v}'"))?;
                if r == 0 {
                    return Err("--round は 1 以上".into());
                }
                round = Some(r);
            } else if let Some(v) = arg.strip_prefix("--out=") {
                if out.is_some() {
                    return Err("--out が重複している".into());
                }
                if !v.starts_with('/') || v.contains('\n') {
                    return Err("--out は絶対パスのみ".into());
                }
                out = Some(v.to_string());
            } else if arg == "--probe-empty" {
                if probe {
                    return Err("--probe-empty が重複している".into());
                }
                probe = true;
            } else {
                return Err(format!(
                    "未知の引数: '{arg}'（--round=<N> --out=<abs path> [--probe-empty]）"
                ));
            }
        }
        Ok(Args {
            round: round.ok_or("--round が必要")?,
            out: out.ok_or("--out が必要")?,
            probe_empty: probe,
        })
    }

    /// sync の時刻順序: `pre_commit <= gpu_start <= gpu_end <= post_wait`（GPU 時刻が 0 なら不成立）。
    pub fn sync_order_ok(pre_commit: f64, gpu_start: f64, gpu_end: f64, post_wait: f64) -> bool {
        gpu_start > 0.0 && pre_commit <= gpu_start && gpu_start <= gpu_end && gpu_end <= post_wait
    }

    pub struct Row<'a> {
        pub round: usize,
        pub cond: &'a str,
        pub mode: &'a str,
        pub kind: &'a str,
        pub gap_us: u64,
        pub k: usize,
        pub idx: usize,
        pub warmup: bool,
        pub pre_commit: f64,
        pub post_commit: f64,
        /// burst の最後の cb 以外は None（JSON では null）。
        pub post_wait: Option<f64>,
        pub gpu_start: f64,
        pub gpu_end: f64,
        pub status: i64,
    }

    pub fn row_json(r: &Row<'_>) -> String {
        let pw = match r.post_wait {
            Some(v) => format!("{v:.9}"),
            None => "null".to_string(),
        };
        format!(
            "{{\"round\":{},\"cond\":\"{}\",\"mode\":\"{}\",\"kind\":\"{}\",\"gap_us\":{},\"k\":{},\"idx\":{},\"warmup\":{},\"host_pre_commit\":{:.9},\"host_post_commit\":{:.9},\"host_post_wait\":{},\"gpu_start\":{:.9},\"gpu_end\":{:.9},\"status\":{}}}",
            r.round,
            r.cond,
            r.mode,
            r.kind,
            r.gap_us,
            r.k,
            r.idx,
            r.warmup,
            r.pre_commit,
            r.post_commit,
            pw,
            r.gpu_start,
            r.gpu_end,
            r.status
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn a(v: &[&str]) -> Vec<String> {
            v.iter().map(|s| s.to_string()).collect()
        }

        #[test]
        fn parse_ok_and_errors() {
            let ok = parse_args(a(&["--round=2", "--out=/tmp/x.jsonl", "--probe-empty"])).unwrap();
            assert_eq!(ok.round, 2);
            assert!(ok.probe_empty);
            assert!(parse_args(a(&["--round=0", "--out=/x"])).is_err());
            assert!(parse_args(a(&["--round=1", "--out=rel"])).is_err());
            assert!(parse_args(a(&["--round=1"])).is_err());
            assert!(parse_args(a(&["--round=1", "--round=2", "--out=/x"])).is_err());
            assert!(parse_args(a(&["--round=1", "--out=/x", "--bogus"])).is_err());
        }

        #[test]
        fn cond_table_counts() {
            let c = conds();
            assert_eq!(c.len(), 14);
            // sync 10 条件 × 200 + burst (16+22) × 2 種 × 30 + warmup 50
            assert_eq!(expected_cb_total(&c), 50 + 10 * 200 + 2 * 38 * 30);
            assert_eq!(c[0].name(), "sync-empty-g0");
            assert_eq!(c[13].name(), "burst-small-k22");
        }

        #[test]
        fn rotation_wraps() {
            let c = conds();
            assert_eq!(rotated(&c, 1)[0], c[0]);
            let r3 = rotated(&c, 3);
            assert_eq!(r3[0], c[2]);
            assert_eq!(r3[12], c[0]);
            assert_eq!(r3.len(), 14);
            assert_eq!(rotated(&c, 15)[0], c[0]);
        }

        #[test]
        fn order_boundaries() {
            assert!(sync_order_ok(1.0, 1.0, 1.0, 1.0));
            assert!(!sync_order_ok(1.0, 0.0, 0.0, 1.0));
            assert!(!sync_order_ok(2.0, 1.0, 3.0, 4.0));
            assert!(!sync_order_ok(1.0, 3.0, 2.0, 4.0));
            assert!(!sync_order_ok(1.0, 2.0, 5.0, 4.0));
        }

        #[test]
        fn json_shape() {
            let s = row_json(&Row {
                round: 1,
                cond: "sync-small-g0",
                mode: "sync",
                kind: "small",
                gap_us: 0,
                k: 1,
                idx: 0,
                warmup: false,
                pre_commit: 1.0,
                post_commit: 1.1,
                post_wait: None,
                gpu_start: 1.2,
                gpu_end: 1.3,
                status: 4,
            });
            assert!(s.contains("\"host_post_wait\":null"));
            assert!(s.starts_with('{') && s.ends_with('}'));
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::time::{Duration, Instant};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::{NSProcessInfo, NSString};
    use objc2_metal::{
        MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
        MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLSize,
    };

    use super::core::*;
    use fandhe_ai_backend_metal::MetalContext;

    const PROBE_COUNT: usize = 20;
    const BURST_GAP_US: u64 = 1000;
    const COND_SEPARATOR_MS: u64 = 200;

    const NOOP_MSL: &str = "#include <metal_stdlib>\nkernel void c4990_noop(uint tid [[thread_position_in_grid]]) {}\n";

    type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    fn now() -> f64 {
        NSProcessInfo::processInfo().systemUptime()
    }

    fn spin(us: u64) {
        let t = Instant::now();
        let d = Duration::from_micros(us);
        while t.elapsed() < d {
            std::hint::spin_loop();
        }
    }

    /// `fixed_overhead_diagnosis` と同じ `Safe`・`Precise` でコンパイルする。
    fn build_pso(ctx: &MetalContext) -> Result<Pso, String> {
        let dev = ctx.device();
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(NOOP_MSL), Some(&opts))
            .map_err(|e| format!("library: {}", e.localizedDescription()))?;
        let f = lib
            .newFunctionWithName(&NSString::from_str("c4990_noop"))
            .ok_or("function c4990_noop not found")?;
        dev.newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| format!("pso: {}", e.localizedDescription()))
    }

    type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

    /// cb を作って commit する（ライブラリと同じく autoreleasepool 内）。戻り値は (cb, commit 直前, commit 直後)。
    fn submit(
        ctx: &MetalContext,
        pso: &Pso,
        kind: Kind,
        label: &str,
    ) -> Result<(Cb, f64, f64), String> {
        autoreleasepool(|_| {
            let cb = ctx.queue().commandBuffer().ok_or("commandBuffer failed")?;
            cb.setLabel(Some(&NSString::from_str(label)));
            if kind == Kind::Small {
                let enc = cb
                    .computeCommandEncoder()
                    .ok_or("computeCommandEncoder failed")?;
                enc.setComputePipelineState(pso);
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: 1024,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                enc.endEncoding();
            }
            let pre = now();
            cb.commit();
            let post = now();
            Ok((cb, pre, post))
        })
    }

    fn status_i(cb: &Cb) -> i64 {
        cb.status().0 as i64
    }

    fn completed(cb: &Cb) -> bool {
        cb.status() == MTLCommandBufferStatus::Completed
    }

    struct Sink {
        f: std::fs::File,
    }

    impl Sink {
        fn line(&mut self, s: &str) -> Result<(), String> {
            writeln!(self.f, "{s}").map_err(|e| format!("write: {e}"))
        }
    }

    fn run_cond(
        ctx: &MetalContext,
        pso: &Pso,
        sink: &mut Sink,
        round: usize,
        cond: &Cond,
        count_override: Option<usize>,
        warmup: bool,
    ) -> Result<(), String> {
        let name = if warmup {
            "warmup".to_string()
        } else {
            cond.name()
        };
        match cond.mode {
            Mode::Sync { gap_us } => {
                let n = count_override.unwrap_or(SYNC_COUNT);
                for idx in 0..n {
                    spin(gap_us);
                    let label = format!("c4990:{name}:{idx}");
                    let (cb, pre, post) = submit(ctx, pso, cond.kind, &label)?;
                    cb.waitUntilCompleted();
                    let pw = now();
                    if !completed(&cb) {
                        return Err(format!("cb {label} status={}", status_i(&cb)));
                    }
                    let (gs, ge) = (cb.GPUStartTime(), cb.GPUEndTime());
                    if cond.kind == Kind::Small && !sync_order_ok(pre, gs, ge, pw) {
                        return Err(format!(
                            "時刻順序違反 {label}: pre={pre} gs={gs} ge={ge} pw={pw}"
                        ));
                    }
                    sink.line(&row_json(&Row {
                        round,
                        cond: &name,
                        mode: "sync",
                        kind: cond.kind.name(),
                        gap_us,
                        k: 1,
                        idx,
                        warmup,
                        pre_commit: pre,
                        post_commit: post,
                        post_wait: Some(pw),
                        gpu_start: gs,
                        gpu_end: ge,
                        status: status_i(&cb),
                    }))?;
                }
            }
            Mode::Burst { k } => {
                for batch in 0..BURST_BATCHES {
                    spin(BURST_GAP_US);
                    let mut cbs: Vec<(Cb, f64, f64)> = Vec::with_capacity(k);
                    for i in 0..k {
                        let label = format!("c4990:{name}:{batch}:{i}");
                        cbs.push(submit(ctx, pso, cond.kind, &label)?);
                    }
                    if let Some((last, _, _)) = cbs.last() {
                        last.waitUntilCompleted();
                    }
                    let pw = now();
                    if cond.kind == Kind::Small {
                        for (i, (cb, pre, _)) in cbs.iter().enumerate() {
                            let (gs, ge) = (cb.GPUStartTime(), cb.GPUEndTime());
                            if !sync_order_ok(*pre, gs, ge, pw) {
                                return Err(format!(
                                    "burst 時刻順序違反 batch={batch} i={i}: pre={pre} gs={gs} ge={ge} pw={pw}"
                                ));
                            }
                        }
                    }
                    for (i, (cb, pre, post)) in cbs.iter().enumerate() {
                        if !completed(cb) {
                            return Err(format!("burst cb status={}", status_i(cb)));
                        }
                        sink.line(&row_json(&Row {
                            round,
                            cond: &name,
                            mode: "burst",
                            kind: cond.kind.name(),
                            gap_us: BURST_GAP_US,
                            k,
                            idx: batch * k + i,
                            warmup,
                            pre_commit: *pre,
                            post_commit: *post,
                            post_wait: if i + 1 == k { Some(pw) } else { None },
                            gpu_start: cb.GPUStartTime(),
                            gpu_end: cb.GPUEndTime(),
                            status: status_i(cb),
                        }))?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args(std::env::args().skip(1))?;
        let ctx = MetalContext::new().map_err(|e| format!("MetalContext::new: {e}"))?;
        let pso = build_pso(&ctx)?;
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args.out)
            .map_err(|e| format!("--out を新規作成できない: {e}"))?;
        let mut sink = Sink { f };
        sink.line(&format!(
            "{{\"meta\":true,\"round\":{},\"probe_empty\":{},\"os\":\"{}\"}}",
            args.round,
            args.probe_empty,
            std::env::consts::OS
        ))?;
        if args.probe_empty {
            let c = Cond {
                kind: Kind::Empty,
                mode: Mode::Sync { gap_us: 0 },
            };
            return run_cond(
                &ctx,
                &pso,
                &mut sink,
                args.round,
                &c,
                Some(PROBE_COUNT),
                false,
            );
        }
        let warm = Cond {
            kind: Kind::Small,
            mode: Mode::Sync { gap_us: 0 },
        };
        run_cond(
            &ctx,
            &pso,
            &mut sink,
            args.round,
            &warm,
            Some(WARMUP_COUNT),
            true,
        )?;
        for c in rotated(&conds(), args.round) {
            std::thread::sleep(Duration::from_millis(COND_SEPARATOR_MS));
            run_cond(&ctx, &pso, &mut sink, args.round, &c, None, false)?;
        }
        Ok(())
    }
}
