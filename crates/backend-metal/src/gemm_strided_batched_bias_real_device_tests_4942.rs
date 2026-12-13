//! bias 融合バッチ GEMM（`gemm_tiled_strided_batched_bias{,_rb2,_rb4}`）が、ホスト FMA 参照
//! （kk 昇順の `f32::mul_add` → `+ bias` → 任意の ReLU）と bit 一致することを確かめる実機テスト。`#[ignore]`。
//! 3 カーネルすべてを明示指定で通し、既定選択の入口とも一致させる。C は毎回ゼロ初期化して渡す。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib gemm_strided_batched_bias_real_device_tests_4942 -- --ignored`

use bench_harness::rng::Xorshift64Star;

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_gemm};
use crate::gemm::BatchedBias;
use crate::gemm_batch_model::{BatchStrides, StridedBatchedGemmCall, StridedBatchedKernel};
use crate::layout::MatrixLayout;

const ARMS: [StridedBatchedKernel; 3] = [
    StridedBatchedKernel::Tiled16,
    StridedBatchedKernel::RegBlock2x2,
    StridedBatchedKernel::RegBlock4x4,
];

fn vals(seed: u64, len: usize) -> Vec<f32> {
    let mut v: Vec<f32> = Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|x| x - 0.5)
        .collect();
    // ±0 を散らす。inf・NaN・subnormal は MSL の既定（fast-math）とホスト IEEE 参照で結果が分かれうるため入れない。
    for i in (0..len).step_by(89) {
        v[i] = [0.0, -0.0][(i / 89) % 2];
    }
    v
}

/// 最初の不一致の添字（NaN はクラス一致）。長さ違いは `usize::MAX`。
fn first_mismatch(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(usize::MAX);
    }
    a.iter()
        .zip(b)
        .position(|(x, y)| !(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())))
}

fn layout(rows: usize, cols: usize, transposed: bool) -> MatrixLayout {
    MatrixLayout {
        rows,
        cols,
        ld: if transposed { rows } else { cols },
        transposed,
    }
}

struct Case {
    count_n: usize,
    groups: usize,
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    bias_off: usize,
    /// bias の進み幅は `m + sg_extra`。
    sg_extra: usize,
}

fn check(c: &Case, relu: bool) {
    let (count_n, groups, m, n, k) = (c.count_n, c.groups, c.m, c.n, c.k);
    let tot = count_n * groups;
    let call = StridedBatchedGemmCall {
        a_offset: 3,
        a_layout: layout(m, k, c.ta),
        b_offset: 5,
        b_layout: layout(k, n, c.tb),
        c_offset: 7,
        m,
        n,
        k,
        batch: BatchStrides {
            count_n,
            groups,
            a_sn: groups * m * k,
            a_sg: m * k,
            b_sn: groups * n * k,
            b_sg: n * k,
            c_sn: groups * m * n,
            c_sg: m * n,
        },
    };
    let sg = m + c.sg_extra;
    let tag = format!(
        "n={count_n} g={groups} m={m} n={n} k={k} ta={} tb={} boff={} sg={sg} relu={relu}",
        c.ta, c.tb, c.bias_off
    );
    let a_h = vals(1, 3 + tot * m * k + 1);
    let b_h = vals(2, 5 + tot * n * k + 1);
    let bias_h = vals(3, c.bias_off + (groups - 1) * sg + m + 2);
    let clen = 7 + tot * m * n;

    // ホスト参照: 出力ごとに kk 昇順の mul_add。未書き込みの先頭 7 要素は 0 のまま。
    let mut reference = vec![0.0f32; clen];
    for z in 0..tot {
        let (ni, gi) = (z / groups, z % groups);
        let ao = call.a_offset + ni * call.batch.a_sn + gi * call.batch.a_sg;
        let bo = call.b_offset + ni * call.batch.b_sn + gi * call.batch.b_sg;
        let co = call.c_offset + ni * call.batch.c_sn + gi * call.batch.c_sg;
        for i in 0..m {
            let bv = bias_h[c.bias_off + gi * sg + i];
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    let av = if c.ta {
                        a_h[ao + kk * m + i]
                    } else {
                        a_h[ao + i * k + kk]
                    };
                    let bw = if c.tb {
                        b_h[bo + j * k + kk]
                    } else {
                        b_h[bo + kk * n + j]
                    };
                    acc = av.mul_add(bw, acc);
                }
                let mut v = acc + bv;
                if relu {
                    v = if v > 0.0 { v } else { 0.0 };
                }
                reference[co + i * n + j] = v;
            }
        }
    }

    let ctx = cached_context().expect("Metal context");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let a = MetalBuffer::new_with_data(&ctx, &a_h).expect("a");
    let b = MetalBuffer::new_with_data(&ctx, &b_h).expect("b");
    let bias_buf = MetalBuffer::new_with_data(&ctx, &bias_h).expect("bias");
    let mk = || BatchedBias {
        buf: &bias_buf,
        offset: c.bias_off,
        sg,
        act_relu: relu,
    };
    for kernel in ARMS {
        let out = MetalBuffer::new_zeroed(&ctx, clen).expect("c");
        gemm.encode_strided_batched_bias_prepared_tracked_with_kernel(
            &ctx,
            &a,
            &b,
            &out,
            &call,
            mk(),
            None,
            kernel,
        )
        .expect("batched bias encode");
        ctx.synchronize().expect("sync");
        let got = out.read_to_vec();
        if let Some(i) = first_mismatch(&reference, &got) {
            panic!(
                "{kernel:?} {tag}: bit 不一致 index={i} ref={:?} got={:?}",
                reference.get(i),
                got.get(i)
            );
        }
    }
    let out = MetalBuffer::new_zeroed(&ctx, clen).expect("c");
    gemm.encode_strided_batched_bias_prepared_tracked(&ctx, &a, &b, &out, &call, mk(), None)
        .expect("default encode");
    ctx.synchronize().expect("sync");
    if let Some(i) = first_mismatch(&reference, &out.read_to_vec()) {
        panic!("default {tag}: bit 不一致 index={i}");
    }
}

/// ReLU なし・ありの両方で検査する。
fn run(c: Case) {
    for relu in [false, true] {
        check(&c, relu);
    }
}

fn case(
    (count_n, groups): (usize, usize),
    (m, n, k): (usize, usize, usize),
    (bias_off, sg_extra): (usize, usize),
) -> Case {
    Case {
        count_n,
        groups,
        m,
        n,
        k,
        ta: false,
        tb: false,
        bias_off,
        sg_extra,
    }
}

/// M-1: ReLU 融合（`act == 1`）・`bias_offset != 0`・bias の進み幅に隙間がある形・layout 4 通り。
#[test]
#[ignore = "Metal 実機のみ"]
fn relu_bias_offset_and_layouts_match_host_fma() {
    let _gpu = crate::test_gpu_lock::exclusive();
    for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
        for bias_pair in [(0, 0), (5, 0), (11, 3)] {
            run(Case {
                ta,
                tb,
                ..case((3, 2), (19, 21, 37), bias_pair)
            });
        }
    }
    run(case((1, 1), (1, 1, 1), (0, 0)));
}

/// M-1・M-3: `MAX_BATCH_PER_DISPATCH`（65535）超の複数チャンク（`batch_base != 0`）。
#[test]
#[ignore = "Metal 実機のみ"]
fn multi_chunk_batches_match_host_fma() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(case((65541, 1), (5, 7, 3), (11, 1)));
    run(case((32771, 2), (4, 6, 16), (2, 0)));
    run(case((21847, 3), (3, 5, 32), (4, 2)));
}

/// M-3: groups > 2（Tiled16・rb2・rb4）と K が 16 の倍数。
#[test]
#[ignore = "Metal 実機のみ"]
fn many_groups_and_k_multiple_of_16_match_host_fma() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(case((2, 3), (64, 64, 16), (0, 0)));
    run(case((1, 4), (33, 70, 48), (7, 0)));
    run(case((2, 5), (130, 70, 50), (3, 2)));
    run(case((4, 3), (65, 17, 32), (0, 0)));
    run(case((2, 3), (40, 50, 64), (9, 0)));
}

/// M-3: n が 65535 を超える形（grid x が 4096 超）。
#[test]
#[ignore = "Metal 実機のみ"]
fn n_beyond_65535_matches_host_fma() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(case((1, 2), (3, 65540, 16), (1, 0)));
    run(case((1, 1), (70, 65537, 5), (0, 0)));
}

/// 既定選択が rb4 になる形（m・n ≥ 64）の conv 同型（bias の進み幅 = m）。
#[test]
#[ignore = "Metal 実機のみ"]
fn conv_like_rb4_shape_matches_host_fma() {
    let _gpu = crate::test_gpu_lock::exclusive();
    run(case((8, 2), (80, 100, 72), (0, 0)));
}
