//! #4838: `BackendOps::embedding_backward` の Metal 実装（小さければホスト計算、超えれば CSR カーネル）と CPU 本体の bit 一致検証。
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
use fandhe_ai_backend_metal::embedding_backward_csr_model::HOST_MAX_ELEMS;
use fandhe_ai_backend_metal::soft_f64::f32_bits_match;
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::diag_timer::{self, DiagKind};
use fandhe_ai_tensor_core::{BackendOps, Tensor};

fn expand(ids: &[i32], dim: usize) -> Tensor<i32> {
    let v: Vec<i32> = ids
        .iter()
        .flat_map(|&i| std::iter::repeat_n(i, dim))
        .collect();
    Tensor::new(v, &[ids.len(), dim]).unwrap()
}

/// 元の大きさ（ホスト計算）と、ゼロ勾配の行を足して `HOST_MAX_ELEMS` を超えさせた大きさ（カーネル）の両方で比べる。
fn assert_parity(ids: &[i32], dim: usize, g: Vec<f32>, vocab: usize, pad: Option<usize>) {
    assert_same_as_cpu(ids, dim, g.clone(), vocab, pad);
    if dim == 0 {
        return;
    }
    // 足す行は新しい id に散らす（1 行に集めるとカーネルの逐次加算が長くなる）。
    const EXTRA_VOCAB: usize = 4096;
    let extra = HOST_MAX_ELEMS / dim + 1;
    let mut big_ids = ids.to_vec();
    big_ids.extend((0..extra).map(|i| (vocab + i % EXTRA_VOCAB) as i32));
    let mut big_g = g;
    big_g.resize(big_ids.len() * dim, 0.0);
    assert_same_as_cpu(&big_ids, dim, big_g, vocab + EXTRA_VOCAB, pad);
}

fn assert_same_as_cpu(ids: &[i32], dim: usize, g: Vec<f32>, vocab: usize, pad: Option<usize>) {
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

/// 整数経路（`ebc_x_*`）の切り替え・相殺・桁差・非正規化数・±0・非有限を突く 8 項の列（#5153）。
fn exact_sum_probe_sequences() -> Vec<[f32; 8]> {
    let p = |e: i32| 2f32.powi(e);
    let s = f32::from_bits;
    vec![
        [1.0, p(-60), 3.0, -1.0, 0.5, -3.0, p(-60), 1.0],
        [p(48), p(24), 1.0, -p(48), -p(24), 0.25, -1.0, 2.0],
        [1.0, p(-52), p(-53), -1.0, p(-53), 4.0, -4.0, 0.0],
        [
            f32::MAX,
            f32::MAX,
            -f32::MAX,
            -f32::MAX,
            1.0,
            -1.0,
            0.0,
            0.0,
        ],
        [
            s(1),
            s(1),
            s(3),
            -s(5),
            s(0x7F_FFFF),
            s(1),
            -f32::MIN_POSITIVE,
            0.0,
        ],
        [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0],
        [1.5, -1.5, -0.0, 0.0, -0.0, 2.0, -2.0, -0.0],
        [1.0, f32::INFINITY, 2.0, -3.0, 0.0, 1.0, 1.0, 1.0],
        [
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [1.0, f32::NAN, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1e30, 1.0, -1e30, 1e-30, -1.0, 3.0, 1e-20, -3.0],
        [0.1, 0.2, 0.3, -0.6, 1e-8, 7.0, -7.0, 0.1],
        [3.0, 5.0, -8.0, 0.125, 1024.0, -1024.0, 0.0625, -0.1875],
        [1e-10, 1.0, -1.0, 1e-10, 1e10, -1e10, 2e-10, 1.0],
        [-2.5, p(30), p(-30), -p(30), 2.5, -p(-30), 1.0, -1.0],
        [
            f32::MIN_POSITIVE,
            -s(1),
            p(-100),
            p(100),
            -p(100),
            -p(-100),
            1.0,
            0.0,
        ],
    ]
}

/// 同じ id の 8 行を足す列ごとに、切り替え・相殺・非有限の列を当てる（列 = 1 つの和）。
#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn exact_sum_switch_sequences_match_cpu() {
    let seqs = exact_sum_probe_sequences();
    let dim = seqs.len();
    let ids = vec![2i32; 8];
    let mut g = vec![0.0f32; 8 * dim];
    for (col, s) in seqs.iter().enumerate() {
        for (row, &v) in s.iter().enumerate() {
            g[row * dim + col] = v;
        }
    }
    assert_parity(&ids, dim, g.clone(), 5, None);
    assert_parity(&ids, dim, g, 5, Some(4));
}

/// C3 の大きさの embedding の順・逆が、GPU の完了待ちを 1 回も起こさない。上限を超えた逆伝播は GPU で待つ。
#[test]
#[ignore = "Apple Silicon 実機（Metal）が必要"]
fn small_embedding_does_not_wait_for_gpu() {
    let _guard = diag_timer::override_for_scope(true);
    let ops = MetalBackendOps::new();
    let waits = |f: &dyn Fn()| {
        let before = diag_timer::snapshot();
        f();
        diag_timer::snapshot().delta_since(&before).count[DiagKind::DeviceWait as usize]
    };
    let (vocab, dim) = (6000usize, 64usize);
    let w = Tensor::new(Xorshift64Star::new(4).fill_vec(vocab * dim), &[vocab, dim]).unwrap();
    let ids = ids_mod(64 * 135, vocab, 7919);
    let ids_t = Tensor::new(ids.clone(), &[ids.len()]).unwrap();
    assert_eq!(
        waits(&|| drop(ops.embedding_forward(&w, &ids_t).unwrap())),
        0
    );
    let backward = |ids: &[i32]| {
        let g = Tensor::new(vec![0.5f32; ids.len() * dim], &[ids.len(), dim]).unwrap();
        let idx = expand(ids, dim);
        waits(&|| drop(ops.embedding_backward(&idx, &g, vocab, Some(0)).unwrap()))
    };
    assert_eq!(backward(&ids), 0);
    assert!(backward(&ids_mod(HOST_MAX_ELEMS / dim + 1, vocab, 7919)) > 0);
}
