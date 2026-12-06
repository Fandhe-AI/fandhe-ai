//! `CpuBackendOps::embedding_forward`（tape の Embedding 順伝播専用経路。イシュー #4897）の受け入れ基準テスト。
//!
//! # 判定
//! - 参照は旧経路 `gather(weight, 0, expand(ids, D))`。比較は `to_bits()` の完全一致（純粋なコピー）。
//! - 異常系（範囲外 id・rank 違い）は panic せず、`gather` と同じ型付きエラーを返す。
//! - Tape 経由では `gather` を `Unsupported` 以外で失敗させるラッパーでも成功し、専用経路を通ることを示す。

use fandhe_ai_autodiff::{AutodiffError, Tape};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Device, ShapeError, Tensor};

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what} idx {i}: {x} vs {y}");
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
    let v: Vec<i32> = ids
        .iter()
        .flat_map(|&i| std::iter::repeat_n(i, dim))
        .collect();
    Tensor::new(v, &[ids.len(), dim]).unwrap()
}

fn host(t: &Tensor<f32>) -> Vec<f32> {
    t.host_slice().into_owned()
}

fn check(w: &Tensor<f32>, ids: &[i32], what: &str) {
    let ops = CpuBackendOps::new();
    let dim = w.shape()[1];
    let want = ops.gather(w, 0, &expand(ids, dim)).unwrap();
    let it = Tensor::new(ids.to_vec(), &[ids.len()]).unwrap();
    let got = ops.embedding_forward(w, &it).unwrap();
    assert_eq!(got.shape(), &[ids.len(), dim], "{what}: shape");
    assert_bits(&host(&got), &host(&want), what);
}

#[test]
fn matches_gather_bit_exact() {
    let mut w = fill(1, 9 * 5);
    w[0] = -0.0;
    w[1] = f32::NAN;
    w[2] = f32::INFINITY;
    w[3] = f32::NEG_INFINITY;
    w[44] = f32::from_bits(0x7fc0_1234);
    let wt = Tensor::new(w, &[9, 5]).unwrap();
    check(&wt, &[3, 3, 0, 8, 8, 8, 1, 0], "dup/edges");
    check(&wt, &[], "n=0");
    check(
        &Tensor::new(fill(2, 5), &[1, 5]).unwrap(),
        &[0, 0, 0],
        "v=1",
    );
}

#[test]
fn matches_gather_c3_shape() {
    let (v, d, n) = (257usize, 64usize, 16384usize);
    let w = Tensor::new(fill(3, v * d), &[v, d]).unwrap();
    let ids: Vec<i32> = (0..n).map(|i| ((i * 7919 + 13) % v) as i32).collect();
    check(&w, &ids, "c3");
}

#[test]
fn matches_gather_non_contiguous_weight() {
    let base = Tensor::new(fill(4, 6 * 4), &[4, 6]).unwrap();
    let wt = base.transpose(0, 1).unwrap();
    assert!(wt.as_slice().is_none());
    check(&wt, &[5, 0, 3, 3], "transposed");
}

#[test]
fn errors_are_typed() {
    let ops = CpuBackendOps::new();
    let w = Tensor::new(fill(5, 4 * 3), &[4, 3]).unwrap();
    for bad in [-1, 4, i32::MAX] {
        let ids = Tensor::new(vec![0, bad], &[2]).unwrap();
        let got = ops.embedding_forward(&w, &ids).unwrap_err();
        let want = ops.gather(&w, 0, &expand(&[0, bad], 3)).unwrap_err();
        assert!(
            matches!(
                got,
                BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                    dim: 0,
                    index,
                    dim_size: 4
                }) if index == i64::from(bad)
            ),
            "{got:?}"
        );
        assert!(
            matches!(
                want,
                BackendError::ShapeMismatch(ShapeError::IndexOutOfRange { .. })
            ),
            "{want:?}"
        );
    }
    let ids2d = Tensor::new(vec![0, 1], &[1, 2]).unwrap();
    assert!(matches!(
        ops.embedding_forward(&w, &ids2d),
        Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 1,
            ..
        }))
    ));
    let w1 = Tensor::new(vec![0.0; 4], &[4]).unwrap();
    let ids = Tensor::new(vec![0], &[1]).unwrap();
    assert!(matches!(
        ops.embedding_forward(&w1, &ids),
        Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            ..
        }))
    ));
    // dim == 0 でも範囲検査は行う。
    let w0 = Tensor::<f32>::new(vec![], &[4, 0]).unwrap();
    let bad = Tensor::new(vec![9], &[1]).unwrap();
    assert!(ops.embedding_forward(&w0, &bad).is_err());
    let ok = Tensor::new(vec![3], &[1]).unwrap();
    assert_eq!(ops.embedding_forward(&w0, &ok).unwrap().shape(), &[1, 0]);
}

/// `embedding_forward` は CPU へ委譲し、`gather` は `Unsupported` 以外で失敗する ops。
struct NoGather(CpuBackendOps);

impl BackendOps for NoGather {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.gemm(a, b)
    }
    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.add(a, b)
    }
    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.mul(a, b)
    }
    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.relu(a)
    }
    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.exp(a)
    }
    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.0.tanh(a)
    }
    fn sum(&self, a: &Tensor<f32>, d: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.0.sum(a, d)
    }
    fn max(&self, a: &Tensor<f32>, d: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.0.max(a, d)
    }
    fn gather(
        &self,
        _input: &Tensor<f32>,
        _dim: usize,
        _index: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::InvalidArgument(
            "gather must not be called".to_string(),
        ))
    }
    fn embedding_forward(
        &self,
        weight: &Tensor<f32>,
        ids: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.0.embedding_forward(weight, ids)
    }
}

fn tape_forward(
    tape: &Tape,
    w: &[f32],
    ids: &[i32],
    shape: &[usize],
    p: Option<usize>,
) -> Vec<f32> {
    let wv = tape.var(&Tensor::new(w.to_vec(), &[9, 5]).unwrap());
    let idx = Tensor::new(ids.to_vec(), shape).unwrap();
    host(&wv.embedding(&idx, p).unwrap().value())
}

#[test]
fn tape_uses_specialized_path_and_matches_naive() {
    let mut w = fill(6, 9 * 5);
    w[7] = f32::NAN;
    w[8] = -0.0;
    let ids = [3, 3, 0, 8, 8, 8, 1, 0];
    let shapes: [&[usize]; 3] = [&[8], &[2, 4], &[2, 2, 2]];
    for shape in shapes {
        for p in [None, Some(3)] {
            let naive = Tape::new();
            let want = tape_forward(&naive, &w, &ids, shape, p);
            let cpu = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
            assert_bits(&tape_forward(&cpu, &w, &ids, shape, p), &want, "cpu");
            let probe = Tape::new_with_ops(Box::new(NoGather(CpuBackendOps::new())));
            assert_bits(&tape_forward(&probe, &w, &ids, shape, p), &want, "probe");
        }
    }
    // rank 0 の ids（`N = 1`）。
    let probe = Tape::new_with_ops(Box::new(NoGather(CpuBackendOps::new())));
    let wv = probe.var(&Tensor::new(w.clone(), &[9, 5]).unwrap());
    let idx = Tensor::new(vec![4], &[]).unwrap();
    let got = host(&wv.embedding(&idx, None).unwrap().value());
    assert_bits(&got, &w[20..25], "rank0");
}

#[test]
fn tape_out_of_range_keeps_invalid_argument() {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let wv = tape.var(&Tensor::new(fill(7, 9 * 5), &[9, 5]).unwrap());
    let idx = Tensor::new(vec![0, 9], &[2]).unwrap();
    match wv.embedding(&idx, None) {
        Err(AutodiffError::InvalidArgument(m)) => {
            assert!(m.starts_with("Var::embedding: index 添字"), "{m}")
        }
        other => panic!("unexpected: {:?}", other.map(|_| ())),
    }
}
