//! conv 逆伝播の dW・db 並列縮約が逐次版（`grad_reduce_ref`）と bit 一致することの検査（#5050）。
//! 実定数の並列経路に入る C3 実形と、スレッド数 1・4 のプールを使う。

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::BackendOps;
use fandhe_ai_tensor_core::grad_reduce_ref as seq;

fn lcg(len: usize) -> Vec<f32> {
    let mut s = 0x1234_5678u32;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 1e4
        })
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        if x.is_nan() {
            assert!(y.is_nan());
        } else {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

fn pool(t: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(t)
        .build()
        .expect("pool")
}

#[test]
fn dw_c3_shape_bit_identical_across_thread_counts() {
    let ops = CpuBackendOps::new();
    for (n, inner) in [(64usize, 24576usize), (64, 4097), (3, 50_000), (64, 2048)] {
        let d = lcg(n * inner);
        let want = seq::reduce_leading_axis_f64(&d, n, inner).unwrap();
        same_bits(&want, &ops.reduce_leading_axis_f64(&d, n, inner).unwrap());
        for t in [1, 4] {
            let got = pool(t).install(|| ops.reduce_leading_axis_f64(&d, n, inner).unwrap());
            same_bits(&want, &got);
        }
    }
}

#[test]
fn db_c3_shape_bit_identical_across_thread_counts() {
    let ops = CpuBackendOps::new();
    for (n, c, p) in [(64usize, 128usize, 135usize), (64, 129, 135), (8, 5, 5000)] {
        let d = lcg(n * c * p);
        let want = seq::bias_grad_channels_f64(&d, n, c, p).unwrap();
        same_bits(&want, &ops.bias_grad_channels_f64(&d, n, c, p).unwrap());
        for t in [1, 4] {
            let got = pool(t).install(|| ops.bias_grad_channels_f64(&d, n, c, p).unwrap());
            same_bits(&want, &got);
        }
    }
}

#[test]
fn special_values_and_cancellation_match() {
    let ops = CpuBackendOps::new();
    let (n, inner) = (4usize, 40_000usize);
    let mut d = lcg(n * inner);
    let big = 16_777_216.0f32;
    for (j, col) in [0usize, 2047, 2048, 39_999].into_iter().enumerate() {
        d[col] = big;
        d[inner + col] = 1.0;
        d[2 * inner + col] = 1.0;
        d[3 * inner + col] = -big;
        if j == 1 {
            d[col] = f32::NAN;
        }
    }
    d[5] = f32::INFINITY;
    d[inner + 5] = f32::NEG_INFINITY;
    for r in 0..n {
        d[r * inner + 7] = -0.0;
    }
    let want = seq::reduce_leading_axis_f64(&d, n, inner).unwrap();
    same_bits(&want, &ops.reduce_leading_axis_f64(&d, n, inner).unwrap());

    let (n, c, p) = (4usize, 64usize, 1000usize);
    let mut d = vec![-0.0f32; n * c * p];
    d[10] = f32::NAN;
    d[p + 3] = f32::INFINITY;
    let want = seq::bias_grad_channels_f64(&d, n, c, p).unwrap();
    same_bits(&want, &ops.bias_grad_channels_f64(&d, n, c, p).unwrap());
}

#[test]
fn invalid_input_returns_error() {
    let ops = CpuBackendOps::new();
    assert!(ops.reduce_leading_axis_f64(&[0.0; 5], 2, 3).is_err());
    assert!(ops.bias_grad_channels_f64(&[0.0; 5], 2, 2, 2).is_err());
    assert!(
        ops.reduce_leading_axis_f64(&[0.0; 5], usize::MAX, 2)
            .is_err()
    );
    assert!(
        ops.bias_grad_channels_f64(&[0.0; 5], usize::MAX, 2, 2)
            .is_err()
    );
}
