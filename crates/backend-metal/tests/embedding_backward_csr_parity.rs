//! #4838: `BackendOps::embedding_backward` の Metal 実装（CSR カーネル）と CPU 本体の bit 一致検証。
//!
//! macOS 実機でのみコンパイル・実行する（`#[ignore]`）。NaN のみクラス一致
//! （`soft_f64::f32_bits_match`）。tolerance・判定は変更しない。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal --release --test embedding_backward_csr_parity -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_backend_metal::soft_f64::f32_bits_match;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

fn expand(ids: &[i32], dim: usize) -> Tensor<i32> {
    let v: Vec<i32> = ids
        .iter()
        .flat_map(|&i| std::iter::repeat_n(i, dim))
        .collect();
    Tensor::new(v, &[ids.len(), dim]).unwrap()
}

fn assert_parity(ids: &[i32], dim: usize, g: Vec<f32>, vocab: usize, pad: Option<usize>) {
    let idx = expand(ids, dim);
    let gt = Tensor::new(g, &[ids.len(), dim]).unwrap();
    let cpu = CpuBackendOps::new()
        .embedding_backward(&idx, &gt, vocab, pad)
        .expect("cpu");
    let metal = MetalBackendOps::new()
        .embedding_backward(&idx, &gt, vocab, pad)
        .expect("metal");
    assert_eq!(cpu.shape(), metal.shape());
    let (c, m) = (cpu.host_slice(), metal.host_slice());
    for (k, (a, b)) in c.iter().zip(m.iter()).enumerate() {
        assert!(f32_bits_match(*b, *a), "k={k}: cpu={a:?} metal={b:?}");
    }
}

fn ids_mod(n: usize, vocab: usize, mul: usize) -> Vec<i32> {
    (0..n).map(|i| (i * mul % vocab) as i32).collect()
}

#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn duplicates_padding_and_c3_shape_match_cpu() {
    let ids = ids_mod(300, 13, 7);
    let g = Xorshift64Star::new(1).fill_vec(300 * 5);
    assert_parity(&ids, 5, g.clone(), 20, None);
    assert_parity(&ids, 5, g, 20, Some(3));
    // C3 の形（V=257・D=64・N=16384）。
    let ids = ids_mod(16384, 257, 31);
    let g = Xorshift64Star::new(2).fill_vec(16384 * 64);
    assert_parity(&ids, 64, g, 257, Some(0));
}

#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn special_values_match_cpu() {
    let ids = [0, 0, 1, 1, 2, 2, 3];
    let g = vec![
        -0.0,
        -0.0,
        f32::NAN,
        1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE / 4.0,
    ];
    assert_parity(&ids, 1, g.clone(), 6, None);
    assert_parity(&ids, 1, g, 6, Some(1));
}

/// padding 行の勾配に NaN・inf があっても出力は +0（CPU と bit 一致）。
#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn padding_row_with_nan_inf_is_positive_zero() {
    let ids = [0, 1, 1, 1, 2];
    let g = vec![1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0];
    assert_parity(&ids, 1, g.clone(), 4, Some(1));
    let out = MetalBackendOps::new()
        .embedding_backward(
            &expand(&ids, 1),
            &Tensor::new(g, &[5, 1]).unwrap(),
            4,
            Some(1),
        )
        .expect("metal");
    assert_eq!(out.host_slice()[1].to_bits(), 0);
}

#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn edge_shapes_and_errors_do_not_panic() {
    assert_parity(&[], 3, vec![], 4, None);
    assert_parity(&[1, 2], 0, vec![], 4, None);
    assert_parity(&[0, 0, 0], 2, Xorshift64Star::new(3).fill_vec(6), 1, None);
    let ops = MetalBackendOps::new();
    let g = Tensor::new(vec![0.0f32; 4], &[2, 2]).unwrap();
    let nonuniform = Tensor::new(vec![0i32, 1, 0, 0], &[2, 2]).unwrap();
    assert!(matches!(
        ops.embedding_backward(&nonuniform, &g, 4, None),
        Err(BackendError::Unsupported(_))
    ));
    let oob = expand(&[0, 9], 2);
    assert!(ops.embedding_backward(&oob, &g, 4, None).is_err());
    assert!(
        ops.embedding_backward(&expand(&[0, 1], 2), &g, 4, Some(4))
            .is_err()
    );
}

/// Tape 経由（`Var::embedding` → backward）の重み勾配が CPU テープと bit 一致する。
#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn embedding_tape_backward_matches_cpu_tape() {
    use fandhe_ai_autodiff::Tape;
    let (vocab, dim, n) = (17usize, 6usize, 200usize);
    let w = Xorshift64Star::new(10).fill_vec(vocab * dim);
    let ids = Tensor::new(ids_mod(n, vocab, 5), &[n]).unwrap();
    for pad in [None, Some(2usize)] {
        let run = |ops: Box<dyn BackendOps + Send>| -> Vec<f32> {
            let tape = Tape::new_with_ops(ops);
            let x = tape.var(&Tensor::new(w.clone(), &[vocab, dim]).unwrap());
            let out = x.embedding(&ids, pad).expect("embedding");
            let loss = out.sum(None).expect("sum");
            let grads = tape.backward(&loss).expect("backward");
            grads.get(&x).unwrap().unwrap().as_slice().unwrap().to_vec()
        };
        let cpu = run(Box::new(CpuBackendOps::new()));
        let metal = run(Box::new(MetalBackendOps::new()));
        assert_eq!(cpu.len(), metal.len());
        for (a, b) in cpu.iter().zip(metal.iter()) {
            assert!(f32_bits_match(*b, *a), "cpu={a} metal={b} pad={pad:?}");
        }
    }
}
