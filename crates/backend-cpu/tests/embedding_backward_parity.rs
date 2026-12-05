//! `CpuBackendOps::embedding_backward`（tape の Embedding VJP 専用経路。イシュー #4837）の受け入れ基準テスト。
//!
//! # 判定
//! - 参照は旧経路を独立に計算した値: `scatter(zeros[V, D], 0, index, g, Add)` の後に `padding_idx` 行を +0.0 で上書き。
//! - 比較は `to_bits()` 一致（NaN のみクラス一致）。重複 id・`padding_idx` あり／なし・`-0.0`・NaN・端のケースを含む。
//! - 異常系（一様でない index・範囲外 id・形状不一致・`padding_idx >= V`）は panic せずエラーを返す。
//! - Tape 経由（`Var::embedding` → backward）の重み勾配も、専用経路なしの `NaiveOps` と bit 一致する。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendError, BackendOps, ScatterReduce, ShapeError, Tensor};

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
    }
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn expand(ids: &[i32], dim: usize) -> Tensor<i32> {
    let mut v = Vec::with_capacity(ids.len() * dim);
    for &i in ids {
        v.extend(std::iter::repeat_n(i, dim));
    }
    Tensor::new(v, &[ids.len(), dim]).unwrap()
}

fn host(t: &Tensor<f32>) -> Vec<f32> {
    t.host_slice().into_owned()
}

/// 旧経路の独立参照（scatter Add → padding 行 +0.0）。
fn reference(
    ids: &[i32],
    g: &[f32],
    vocab: usize,
    dim: usize,
    padding_idx: Option<usize>,
) -> Vec<f32> {
    let ops = CpuBackendOps::new();
    let zeros = Tensor::<f32>::zeros(&[vocab, dim]).unwrap();
    let gt = Tensor::new(g.to_vec(), &[ids.len(), dim]).unwrap();
    let s = ops
        .scatter(&zeros, 0, &expand(ids, dim), &gt, ScatterReduce::Add)
        .unwrap();
    let mut out = host(&s);
    if let Some(p) = padding_idx {
        out[p * dim..(p + 1) * dim].fill(0.0);
    }
    out
}

fn new_path(
    ids: &[i32],
    g: &Tensor<f32>,
    vocab: usize,
    dim: usize,
    padding_idx: Option<usize>,
) -> Vec<f32> {
    let r = CpuBackendOps::new()
        .embedding_backward(&expand(ids, dim), g, vocab, padding_idx)
        .unwrap();
    assert_eq!(r.shape(), &[vocab, dim]);
    host(&r)
}

fn check(ids: &[i32], g: Vec<f32>, vocab: usize, dim: usize, what: &str) {
    for p in [None, Some(0), Some(vocab - 1)] {
        let want = reference(ids, &g, vocab, dim, p);
        let gt = Tensor::new(g.clone(), &[ids.len(), dim]).unwrap();
        assert_bits(
            &new_path(ids, &gt, vocab, dim, p),
            &want,
            &format!("{what} {p:?}"),
        );
    }
}

#[test]
fn duplicate_ids_match_reference() {
    let (v, d) = (257usize, 64usize);
    let ids: Vec<i32> = fill(5, 4096)
        .iter()
        .map(|x| ((x + 0.5) * 257.0) as i32 % 257)
        .collect();
    check(&ids, fill(6, ids.len() * d), v, d, "c3-like");
}

#[test]
fn signed_zero_nan_and_unseen_rows() {
    let (v, d) = (6usize, 3usize);
    let ids = [1, 1, 2, 2, 3, 3, 0, 0];
    let mut g = vec![0.5f32; ids.len() * d];
    g[0..6].copy_from_slice(&[-0.0, -0.0, -0.0, -0.0, -0.0, -0.0]); // 行 1: -0.0 のみ
    g[6..12].copy_from_slice(&[-0.0, 0.0, 1.0, 0.0, -0.0, -1.0]); // 行 2: 混在
    g[12..18].copy_from_slice(&[f32::NAN, 1.0, 2.0, 1.0, 1.0, 1.0]); // 行 3: NaN
    g[18..24].copy_from_slice(&[f32::INFINITY, 1.0, 1.0, f32::NEG_INFINITY, 1.0, 1.0]); // 行 0: inf - inf
    check(&ids, g.clone(), v, d, "special");
    let gt = Tensor::new(g, &[ids.len(), d]).unwrap();
    let got = new_path(&ids, &gt, v, d, None);
    // 行 1 は -0.0 のみ → +0.0（初期値 +0.0 と加算）
    assert!(got[d..2 * d].iter().all(|x| x.to_bits() == 0));
    // 行 0 は inf + (-inf) → NaN
    assert!(got[0].is_nan());
    // 一度も現れない行 4・5 は +0.0
    assert!(got[4 * d..].iter().all(|x| x.to_bits() == 0));
}

#[test]
fn edge_shapes() {
    let ops = CpuBackendOps::new();
    let r = ops
        .embedding_backward(
            &Tensor::<i32>::new(vec![], &[0, 3]).unwrap(),
            &Tensor::<f32>::new(vec![], &[0, 3]).unwrap(),
            2,
            Some(1),
        )
        .unwrap();
    assert_eq!(r.shape(), &[2, 3]);
    assert!(host(&r).iter().all(|x| x.to_bits() == 0));
    let r = ops
        .embedding_backward(
            &Tensor::<i32>::new(vec![], &[2, 0]).unwrap(),
            &Tensor::<f32>::new(vec![], &[2, 0]).unwrap(),
            4,
            None,
        )
        .unwrap();
    assert_eq!(r.shape(), &[4, 0]);
    check(&[0, 0, 0], vec![1.0, 2.0, 3.0], 1, 1, "v1");
}

#[test]
fn non_contiguous_upstream() {
    let (v, d) = (5usize, 4usize);
    let ids = [4, 0, 4, 2, 2];
    let g = fill(9, ids.len() * d);
    let gt = Tensor::new(g, &[d, ids.len()])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let dense: Vec<f32> = host(&gt);
    let want = reference(&ids, &dense, v, d, Some(2));
    assert_bits(
        &new_path(&ids, &gt, v, d, Some(2)),
        &want,
        "transposed view",
    );
}

#[test]
fn errors_do_not_panic() {
    let ops = CpuBackendOps::new();
    let g = Tensor::<f32>::new(vec![1.0; 4], &[2, 2]).unwrap();
    let nonuni = Tensor::<i32>::new(vec![0, 1, 0, 0], &[2, 2]).unwrap();
    assert!(matches!(
        ops.embedding_backward(&nonuni, &g, 3, None),
        Err(BackendError::Unsupported(_))
    ));
    for bad in [3, -1] {
        let idx = Tensor::<i32>::new(vec![0, 0, bad, bad], &[2, 2]).unwrap();
        assert!(matches!(
            ops.embedding_backward(&idx, &g, 3, None),
            Err(BackendError::ShapeMismatch(
                ShapeError::IndexOutOfRange { .. }
            ))
        ));
    }
    let idx = expand(&[0, 1], 2);
    let g3 = Tensor::<f32>::new(vec![1.0; 6], &[2, 3]).unwrap();
    assert!(matches!(
        ops.embedding_backward(&idx, &g3, 3, None),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ops.embedding_backward(&idx, &g, 3, Some(3)),
        Err(BackendError::InvalidArgument(_))
    ));
    assert!(matches!(
        ops.embedding_backward(&idx, &g, usize::MAX, None),
        Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow
        ))
    ));
}

#[test]
fn degenerate_huge_shapes_do_not_panic() {
    let ops = CpuBackendOps::new();
    // dim=0・n=usize::MAX の空入力でも行バッファ確保で panic しない。
    let idx = Tensor::<i32>::new(vec![], &[usize::MAX, 0]).unwrap();
    let g = Tensor::<f32>::new(vec![], &[usize::MAX, 0]).unwrap();
    let out = ops.embedding_backward(&idx, &g, 4, None).unwrap();
    assert_eq!(out.shape(), &[4, 0]);
    // 要素数は収まるがバイト数が isize::MAX を超える形状は型付きエラー。
    let idx = Tensor::<i32>::new(vec![], &[0, 1]).unwrap();
    let g = Tensor::<f32>::new(vec![], &[0, 1]).unwrap();
    assert!(matches!(
        ops.embedding_backward(&idx, &g, usize::MAX, None),
        Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow
        ))
    ));
}

fn tape_grad(
    tape: &Tape,
    w: &[f32],
    ids: &[i32],
    dy: &[f32],
    (v, d): (usize, usize),
    p: Option<usize>,
    two_d: bool,
) -> Vec<f32> {
    let wv = tape.var(&Tensor::new(w.to_vec(), &[v, d]).unwrap());
    let shape: Vec<usize> = if two_d {
        vec![2, ids.len() / 2]
    } else {
        vec![ids.len()]
    };
    let idx = Tensor::new(ids.to_vec(), &shape).unwrap();
    let y = wv.embedding(&idx, p).unwrap();
    let yshape = y.value().shape().to_vec();
    let dyv = tape.var_no_grad(&Tensor::new(dy.to_vec(), &yshape).unwrap());
    let loss = y.mul(&dyv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    host(grads.get(&wv).unwrap().unwrap())
}

#[test]
fn tape_wiring_matches_generic_path() {
    let (v, d) = (9usize, 5usize);
    let ids = [3, 3, 0, 8, 8, 8, 1, 0];
    let w = fill(1, v * d);
    let mut dy = fill(2, ids.len() * d);
    dy[0] = f32::NAN;
    for two_d in [false, true] {
        for p in [None, Some(3), Some(0)] {
            let cpu = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
            let naive = Tape::new();
            let got = tape_grad(&cpu, &w, &ids, &dy, (v, d), p, two_d);
            let want = tape_grad(&naive, &w, &ids, &dy, (v, d), p, two_d);
            assert_bits(&got, &want, &format!("tape {p:?} 2d={two_d}"));
            assert_bits(&got, &reference(&ids, &dy, v, d, p), "tape vs ref");
        }
    }
}
