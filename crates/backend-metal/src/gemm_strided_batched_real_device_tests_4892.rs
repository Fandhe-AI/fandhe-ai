//! `gemm_tiled_strided_batched`（バッチ軸 1 dispatch）が、GEMM ごとの dispatch と bit 一致することを確かめる実機テスト。
//! `pub(crate)` 面に届くよう兄弟モジュールに置く。`#[ignore]`（Metal 実機のみ）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --lib gemm_strided_batched_real_device_tests_4892 -- --ignored`

use bench_harness::rng::Xorshift64Star;

use crate::buffer::MetalBuffer;
use crate::context_cache::{cached_context, cached_gemm};
use crate::gemm_batch_model::{BatchStrides, StridedBatchedGemmCall};
use crate::layout::MatrixLayout;

fn vals(seed: u64, len: usize) -> Vec<f32> {
    let mut v: Vec<f32> = Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|x| x - 0.5)
        .collect();
    for i in (0..len).step_by(97) {
        v[i] = [0.0, -0.0, f32::from_bits(1), f32::INFINITY][(i / 97) % 4];
    }
    v
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn check(call: StridedBatchedGemmCall, lens: (usize, usize, usize), tag: &str) {
    let ctx = cached_context().expect("Metal context");
    let gemm = cached_gemm(&ctx).expect("gemm");
    let a = MetalBuffer::new_with_data(&ctx, &vals(1, lens.0)).expect("a");
    let b = MetalBuffer::new_with_data(&ctx, &vals(2, lens.1)).expect("b");
    let c_loop = MetalBuffer::new_zeroed(&ctx, lens.2).expect("c");
    let c_batch = MetalBuffer::new_zeroed(&ctx, lens.2).expect("c");
    let bs = call.batch;
    for i in 0..bs.count_n * bs.groups {
        let (n, g) = (i / bs.groups, i % bs.groups);
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx,
            &a,
            call.a_offset + n * bs.a_sn + g * bs.a_sg,
            call.a_layout,
            &b,
            call.b_offset + n * bs.b_sn + g * bs.b_sg,
            call.b_layout,
            None,
            false,
            &c_loop,
            call.c_offset + n * bs.c_sn + g * bs.c_sg,
            call.m,
            call.n,
            call.k,
            None,
        )
        .expect("loop encode");
    }
    gemm.encode_strided_batched_prepared_tracked(&ctx, &a, &b, &c_batch, &call, None)
        .expect("batched encode");
    ctx.synchronize().expect("sync");
    assert!(
        same(&c_loop.read_to_vec(), &c_batch.read_to_vec()),
        "{tag}: bit 不一致"
    );
}

fn plain(rows: usize, cols: usize) -> MatrixLayout {
    MatrixLayout {
        rows,
        cols,
        ld: cols,
        transposed: false,
    }
}

fn transposed(rows: usize, cols: usize) -> MatrixLayout {
    MatrixLayout {
        rows,
        cols,
        ld: rows,
        transposed: true,
    }
}

/// dW 型（B が転置 view）と dX 型（A が転置 view で n に依存しない）を、16 の倍数でない形で比べる。
#[test]
#[ignore = "Metal 実機のみ"]
fn batched_matches_per_gemm_dispatch_bit_for_bit() {
    let _gpu = crate::test_gpu_lock::exclusive();
    for (count_n, groups, m, n, k) in [(3, 2, 19, 21, 37), (1, 1, 16, 16, 16), (5, 4, 7, 33, 50)] {
        let (mn, tot) = (m * n, count_n * groups);
        let dw = StridedBatchedGemmCall {
            a_offset: 3,
            a_layout: plain(m, k),
            b_offset: 5,
            b_layout: transposed(k, n),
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
                c_sn: groups * mn,
                c_sg: mn,
            },
        };
        check(
            dw,
            (3 + tot * m * k, 5 + tot * n * k, 7 + tot * mn),
            "dW 型",
        );
        let dx = StridedBatchedGemmCall {
            a_offset: 2,
            a_layout: transposed(m, k),
            b_offset: 4,
            b_layout: plain(k, n),
            c_offset: 1,
            m,
            n,
            k,
            batch: BatchStrides {
                count_n,
                groups,
                a_sn: 0,
                a_sg: m * k,
                b_sn: groups * k * n,
                b_sg: k * n,
                c_sn: groups * mn,
                c_sg: mn,
            },
        };
        check(
            dx,
            (2 + groups * m * k, 4 + tot * k * n, 1 + tot * mn),
            "dX 型",
        );
    }
}
