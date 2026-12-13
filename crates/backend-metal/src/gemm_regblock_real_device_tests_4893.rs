//! レジスタブロッキング版 `gemm_tiled_strided_batched_rb2`／`_rb4` が、旧カーネルおよび GEMM ごとの dispatch と
//! bit 一致することを確かめる実機テスト。`#[ignore]`（Metal 実機のみ）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib gemm_regblock_real_device_tests_4893 -- --ignored`

use bench_harness::rng::Xorshift64Star;

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_gemm};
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
    // 特殊値（+0・-0・subnormal・inf・NaN）を散らす。
    for i in (0..len).step_by(89) {
        v[i] = [0.0, -0.0, f32::from_bits(1), f32::INFINITY, f32::NAN][(i / 89) % 5];
    }
    v
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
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
}

fn check(c: &Case) {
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
    let tag = format!(
        "n={count_n} g={groups} m={m} n={n} k={k} ta={} tb={}",
        c.ta, c.tb
    );
    let ctx = cached_context().expect("Metal context");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let a = MetalBuffer::new_with_data(&ctx, &vals(1, 3 + tot * m * k + 1)).expect("a");
    let b = MetalBuffer::new_with_data(&ctx, &vals(2, 5 + tot * n * k + 1)).expect("b");
    let clen = 7 + tot * m * n;
    let c_loop = MetalBuffer::new_zeroed(&ctx, clen).expect("c");
    let bs = call.batch;
    for i in 0..tot {
        let (ni, gi) = (i / groups, i % groups);
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx,
            &a,
            call.a_offset + ni * bs.a_sn + gi * bs.a_sg,
            call.a_layout,
            &b,
            call.b_offset + ni * bs.b_sn + gi * bs.b_sg,
            call.b_layout,
            None,
            false,
            &c_loop,
            call.c_offset + ni * bs.c_sn + gi * bs.c_sg,
            m,
            n,
            k,
            None,
        )
        .expect("loop encode");
    }
    ctx.synchronize().expect("sync");
    let reference = c_loop.read_to_vec();
    for kernel in ARMS {
        let out = MetalBuffer::new_zeroed(&ctx, clen).expect("c");
        gemm.encode_strided_batched_prepared_tracked_with_kernel(
            &ctx, &a, &b, &out, &call, None, kernel,
        )
        .expect("batched encode");
        ctx.synchronize().expect("sync");
        assert!(same(&reference, &out.read_to_vec()), "{kernel:?} {tag}");
    }
}

#[test]
#[ignore = "Metal 実機のみ"]
fn regblock_matches_baseline_and_loop_bit_for_bit() {
    let _gpu = crate::test_gpu_lock::exclusive();
    let shapes = [
        (1, 1, 1, 1, 1),
        (1, 1, 65, 17, 17),
        (1, 1, 33, 63, 31),
        (3, 2, 19, 21, 37),
        (2, 3, 64, 64, 16),
        (2, 1, 128, 192, 256),
        (2, 2, 130, 70, 50),
        (1, 1, 5, 7, 0),
    ];
    for (count_n, groups, m, n, k) in shapes {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            check(&Case {
                count_n,
                groups,
                m,
                n,
                k,
                ta,
                tb,
            });
        }
    }
}

/// conv 逆伝播の C3 形（dW: B 転置、dX: A 転置）。k = 3・5・7、N = 64。
#[test]
#[ignore = "Metal 実機のみ"]
fn regblock_matches_on_c3_backward_shapes() {
    let _gpu = crate::test_gpu_lock::exclusive();
    for ks in [3usize, 5, 7] {
        check(&Case {
            count_n: 64,
            groups: 1,
            m: 128,
            n: 64 * ks,
            k: 256,
            ta: false,
            tb: true,
        });
        check(&Case {
            count_n: 64,
            groups: 1,
            m: 64 * ks,
            n: 256,
            k: 128,
            ta: true,
            tb: false,
        });
    }
}
