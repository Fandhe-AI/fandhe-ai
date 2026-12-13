//! conv 逆伝播（C3 形）の dW・dX の GEMM を、旧カーネル（T）とレジスタブロッキング版（R2・R4）で A/B 計時する診断。
//! GPU 時間は `GPUEndTime - GPUStartTime`。`#[ignore]`（Metal 実機のみ）。
//!
//! 実行: `CONVBWD_4893_OUT=<jsonl> [CONVBWD_4893_REVERSE=1] [CONVBWD_4893_ROUND=<n>] cargo test -p fandhe-ai-backend-metal --release --lib conv_bwd_gemm_regblock_diag_tests_4893 -- --ignored --nocapture`
//! 出力は 1 行 1 JSON（形状・腕ごとの中央値 µs と bit 一致）。

use std::io::Write;

use bench_harness::rng::Xorshift64Star;

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_gemm};
use crate::gemm_batch_model::{BatchStrides, StridedBatchedGemmCall, StridedBatchedKernel};
use crate::layout::MatrixLayout;

const WARMUP: usize = 10;
const MEASURE: usize = 60;
const BATCH_N: usize = 64;

fn layout(rows: usize, cols: usize, transposed: bool) -> MatrixLayout {
    MatrixLayout {
        rows,
        cols,
        ld: if transposed { rows } else { cols },
        transposed,
    }
}

fn median_of_samples(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

/// dW 型（`is_dw`: B 転置）／dX 型（A 転置・A はバッチ間共有）の C3 形。
fn call_for(is_dw: bool, ks: usize) -> (StridedBatchedGemmCall, usize, usize, usize) {
    let (m, n, k) = if is_dw {
        (128, 64 * ks, 256)
    } else {
        (64 * ks, 256, 128)
    };
    let call = StridedBatchedGemmCall {
        a_offset: 0,
        a_layout: layout(m, k, !is_dw),
        b_offset: 0,
        b_layout: layout(k, n, is_dw),
        c_offset: 0,
        m,
        n,
        k,
        batch: BatchStrides {
            count_n: BATCH_N,
            groups: 1,
            a_sn: if is_dw { m * k } else { 0 },
            a_sg: 0,
            b_sn: n * k,
            b_sg: 0,
            c_sn: m * n,
            c_sg: 0,
        },
    };
    let a_len = if is_dw { BATCH_N * m * k } else { m * k };
    (call, a_len, BATCH_N * n * k, BATCH_N * m * n)
}

#[test]
#[ignore = "Metal 実機のみ（診断）"]
fn regblock_gpu_time_ab() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let ctx = cached_context().expect("Metal context");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let reverse = std::env::var("CONVBWD_4893_REVERSE").is_ok_and(|v| v == "1");
    let round: usize = std::env::var("CONVBWD_4893_ROUND")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut arms = [
        ("T", StridedBatchedKernel::Tiled16),
        ("R2", StridedBatchedKernel::RegBlock2x2),
        ("R4", StridedBatchedKernel::RegBlock4x4),
    ];
    if reverse {
        arms.reverse();
    }
    let mut out_file = std::env::var("CONVBWD_4893_OUT").ok().map(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .expect("open out")
    });
    for is_dw in [true, false] {
        for ks in [3usize, 5, 7] {
            let (call, a_len, b_len, c_len) = call_for(is_dw, ks);
            let mut rng = Xorshift64Star::new(7);
            let av: Vec<f32> = rng.fill_vec(a_len).iter().map(|x| x - 0.5).collect();
            let bv: Vec<f32> = rng.fill_vec(b_len).iter().map(|x| x - 0.5).collect();
            let a = MetalBuffer::new_with_data(&ctx, &av).expect("a");
            let b = MetalBuffer::new_with_data(&ctx, &bv).expect("b");
            let c = MetalBuffer::new_zeroed(&ctx, c_len).expect("c");
            let mut reference: Option<Vec<f32>> = None;
            for (label, kernel) in arms {
                let mut times = Vec::new();
                let mut bit_equal = true;
                for it in 0..WARMUP + MEASURE {
                    gemm.encode_strided_batched_prepared_tracked_with_kernel(
                        &ctx, &a, &b, &c, &call, None, kernel,
                    )
                    .expect("encode");
                    let batches = ctx.synchronize_with_gpu_timestamps().expect("sync");
                    let secs: f64 = batches
                        .iter()
                        .map(|t| t.kernel_gpu_secs().expect("GPU タイムスタンプが取れない"))
                        .sum();
                    let got = c.read_to_vec();
                    match &reference {
                        None => reference = Some(got),
                        Some(r) => bit_equal &= same(r, &got),
                    }
                    if it >= WARMUP {
                        times.push(secs * 1e6);
                    }
                }
                let line = format!(
                    "{{\"round\":{round},\"gemm\":\"{}\",\"k\":{ks},\"arm\":\"{label}\",\"median_us\":{:.1},\"bit_equal\":{bit_equal}}}",
                    if is_dw { "dW" } else { "dX" },
                    median_of_samples(times)
                );
                println!("{line}");
                if let Some(f) = out_file.as_mut() {
                    writeln!(f, "{line}").expect("write");
                }
            }
        }
    }
}
