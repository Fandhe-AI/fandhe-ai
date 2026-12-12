//! 融合 Op（conv1d → relu → マスク加算 → 時間軸 max）の CUDA 順伝播が、同じ backend の eager 合成と
//! `to_bits` 一致することを確かめる（等級 1。pooled・dX・dW・db）。逆伝播は参照核（`bwd_sparse_ref`）。
//!
//! 環境適応スモークと検証系は CI で実行する。実機の parity は `#[ignore]` で分離し CI では実行しない。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test conv_pool_fused_parity -- --ignored --nocapture --test-threads=1
//! ```

use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, __conv1d_relu_add_max};
use fandhe_ai_autodiff::{AutodiffError, Tape, Var};
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::{BackendError, BackendOps, Tensor};

const PAD: f32 = -1e9;

#[derive(Clone, Debug)]
struct Case {
    n: usize,
    c: usize,
    o: usize,
    t: usize,
    k: usize,
    pad: usize,
    seed: usize,
    bias: bool,
    strided_x: bool,
    x_grad: bool,
    full_mask: bool,
    /// 0: pad なし、1: 後ろ側、2: 途中に挟まる、3: 全 pad（戻りの検査用）。
    mask_kind: usize,
    /// 0: 同点の多い格子、1: 0 が多い、2: 負側アンダーフロー、3: pad を超える大値、4: NaN（戻りの検査用）。
    vmode: usize,
    /// 上流: 0: 正の重み、1: 0・-0・±1 の混在、2: 微小な負。
    gmode: usize,
}

impl Case {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }
    fn table(&self) -> &'static [f32] {
        match self.vmode {
            1 => &[0.0, 0.0, 0.0, 0.5, -0.5, 0.0, -0.0, 1.0],
            _ => &[0.0, 0.5, -0.5, 1.0, 2.0, -1.0, -0.0, 1.5, 0.25],
        }
    }
    fn grid(&self, len: usize, seed: usize, scale: f32) -> Vec<f32> {
        let tb = self.table();
        (0..len)
            .map(|i| tb[(i * 7 + i / 3 + seed * 5) % tb.len()] * scale)
            .collect()
    }
    /// 元の保持形（strided なら `[N,T,C]`）。
    fn x_src(&self) -> Tensor<f32> {
        let xs = match self.vmode {
            2 => 1e-30,
            3 => 1e5,
            4 => f32::NAN,
            _ => 1.0,
        };
        let shape = if self.strided_x {
            [self.n, self.t, self.c]
        } else {
            [self.n, self.c, self.t]
        };
        Tensor::new(self.grid(self.n * self.c * self.t, self.seed, xs), &shape).unwrap()
    }
    fn w(&self) -> Tensor<f32> {
        let ws = if self.vmode == 3 { 1e5 } else { 1.0 };
        Tensor::new(
            self.grid(self.o * self.c * self.k, self.seed + 1, ws),
            &[self.o, self.c, self.k],
        )
        .unwrap()
    }
    fn b(&self) -> Tensor<f32> {
        Tensor::new(self.grid(self.o, self.seed + 2, 1.0), &[self.o]).unwrap()
    }
    fn mask(&self) -> Tensor<f32> {
        let to = self.t_out();
        let rows = if self.full_mask {
            self.n * self.o
        } else {
            self.n
        };
        let mut v = vec![0.0f32; rows * to];
        for (i, e) in v.iter_mut().enumerate() {
            let col = i % to;
            let pad = match self.mask_kind {
                1 => col >= to - to / 2,
                2 => col != 0 && (i * 5 + self.seed).is_multiple_of(3),
                3 => true,
                _ => false,
            };
            if pad {
                *e = PAD;
            }
        }
        let shape = if self.full_mask {
            [self.n, self.o, to]
        } else {
            [self.n, 1, to]
        };
        Tensor::new(v, &shape).unwrap()
    }
    fn up(&self) -> Tensor<f32> {
        let v = (0..self.n * self.o)
            .map(|i| match self.gmode {
                1 => [0.0, -0.0, 1.0, -1.0, 0.0, 2.0][(i + self.seed) % 6],
                2 => -1e-20 * (1.0 + (i % 5) as f32),
                _ => 1.0 + 0.37 * i as f32,
            })
            .collect();
        Tensor::new(v, &[self.n, self.o]).unwrap()
    }
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.host_slice().iter().map(|v| v.to_bits()).collect()
}

#[derive(Debug, PartialEq)]
struct Out {
    pooled: Vec<u32>,
    dx: Option<Vec<u32>>,
    dw: Option<Vec<u32>>,
    db: Option<Vec<u32>>,
}

fn cuda_tape() -> Tape {
    Tape::new_with_ops(Box::new(CudaBackendOps::new(0)))
}

/// 融合入口（`fused = true`）か eager 合成で順伝播し、`sum(pooled * c)` を逆伝播する。
fn run(cs: &Case, fused: bool) -> Result<Out, AutodiffError> {
    let tape = cuda_tape();
    let src = if cs.x_grad {
        tape.var(&cs.x_src())
    } else {
        tape.var_no_grad(&cs.x_src())
    };
    let x = if cs.strided_x {
        src.transpose(1, 2)?
    } else {
        src
    };
    let w = tape.var(&cs.w());
    let b = cs.bias.then(|| tape.var(&cs.b()));
    let mask = tape.var_no_grad(&cs.mask());
    let pooled = if fused {
        __conv1d_relu_add_max(&x, &w, b.as_ref(), &mask, cs.pad)?
    } else {
        x.conv1d(&w, b.as_ref(), 1, cs.pad, 1, 1)?
            .relu()
            .add(&mask)?
            .max(Some(2))?
    };
    let c = tape.var_no_grad(&cs.up());
    let loss = pooled.mul(&c)?.sum(None)?;
    let g = tape.backward(&loss)?;
    let get = |v: &Var<'_>| g.get(v).ok().flatten().map(bits);
    Ok(Out {
        pooled: bits(&pooled.to_tensor()),
        dx: if cs.x_grad { get(&src) } else { None },
        dw: get(&w),
        db: b.as_ref().and_then(get),
    })
}

fn check(cs: &Case) {
    let _ = __conv_pool_fused_stats_take();
    let want = run(cs, false).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.fwd_fused, 0, "eager 側でカウンタが動いた: {cs:?}");
    let got = run(cs, true).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.fwd_fused, 1, "融合されていない: {cs:?} {st:?}");
    assert!(st.fwd_eager.is_empty(), "eager へ戻った: {cs:?} {st:?}");
    assert_eq!(st.bwd_sparse_ref, 1, "{cs:?} {st:?}");
    assert_eq!(st.bwd_sparse_backend, 0, "{cs:?} {st:?}");
    assert_eq!(got, want, "{cs:?}");
}

fn mk(n: usize, c: usize, o: usize, t: usize, k: usize, pad: usize, i: usize) -> Option<Case> {
    if t + 2 * pad < k {
        return None;
    }
    Some(Case {
        n,
        c,
        o,
        t,
        k,
        pad,
        seed: i % 4,
        bias: i.is_multiple_of(2),
        strided_x: i % 3 == 1,
        x_grad: i % 5 != 4,
        full_mask: (i / 2) % 2 == 1,
        mask_kind: i % 3,
        vmode: i % 4,
        gmode: (i / 3) % 3,
    })
}

fn small_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut i = 0;
    for n in [2, 3] {
        for c in [1, 4] {
            for o in [1, 5] {
                for t in [1, 2, 7, 135] {
                    for k in [1, 3, 5, 7] {
                        for pad in [0, k / 2] {
                            if let Some(cs) = mk(n, c, o, t, k, pad, i) {
                                v.push(cs);
                                i += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    v
}

fn large_cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut i = 0;
    for (n, c, o, t) in [
        (64, 1, 1, 7),
        (64, 4, 5, 135),
        (2, 64, 5, 7),
        (2, 4, 128, 7),
        (3, 64, 128, 7),
        (64, 64, 5, 7),
        (64, 4, 128, 7),
    ] {
        for k in [1, 3, 5, 7] {
            if let Some(cs) = mk(n, c, o, t, k, k / 2, i) {
                v.push(cs);
                i += 1;
            }
        }
    }
    // C3 に近い形。
    for k in [3, 5, 7] {
        v.extend(mk(64, 64, 128, 135, k, k / 2, i));
        i += 1;
    }
    v
}

/// `T_out` と `C*k` がともに 4 の倍数になる形（GEMM の選択が両方通るように入れる）。
fn aligned_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (i, (c, k, t, pad)) in [(4, 4, 11, 0), (8, 3, 12, 1), (4, 8, 15, 2)]
        .into_iter()
        .enumerate()
    {
        v.extend(mk(3, c, 6, t, k, pad, i));
    }
    v
}

#[test]
#[ignore = "CUDA 実機が必要"]
fn small_matrix_matches_eager() {
    for cs in small_cases() {
        check(&cs);
    }
}

#[test]
#[ignore = "CUDA 実機が必要"]
fn large_matrix_matches_eager() {
    for cs in large_cases().into_iter().chain(aligned_cases()) {
        check(&cs);
    }
}

fn check_fallback(cs: &Case, reason: &'static str) {
    let _ = __conv_pool_fused_stats_take();
    let want = run(cs, false).unwrap();
    let _ = __conv_pool_fused_stats_take();
    let got = run(cs, true).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.fwd_fused, 0, "{reason}: {st:?}");
    assert_eq!(st.fwd_eager.get(reason), Some(&1), "{reason}: {st:?}");
    assert_eq!(got, want, "{reason}");
}

#[test]
#[ignore = "CUDA 実機が必要"]
fn eager_fallbacks_match_eager() {
    let mut cs = mk(1, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    check_fallback(&cs, "batch_one");
    let mut cs = mk(3, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    cs.mask_kind = 3;
    check_fallback(&cs, "all_pad_row");
    let mut cs = mk(3, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    cs.vmode = 4;
    check_fallback(&cs, "non_finite");
}

#[test]
#[ignore = "CUDA 実機が必要"]
fn repeated_runs_are_bitwise_identical() {
    let cs = mk(3, 4, 5, 135, 5, 2, 3).unwrap();
    let _ = __conv_pool_fused_stats_take();
    let a = run(&cs, true).unwrap();
    let b = run(&cs, true).unwrap();
    assert_eq!(a, b);
}

/// 非有限の上流（層 B）。NaN は bit パターンまで eager と一致させる。
#[test]
#[ignore = "CUDA 実機が必要"]
fn non_finite_upstream_matches_eager() {
    let cs = mk(3, 2, 3, 7, 3, 1, 0).unwrap();
    let dw_of = |fused: bool| {
        let tape = cuda_tape();
        let x = tape.var(&cs.x_src());
        let w = tape.var(&cs.w());
        let mask = tape.var_no_grad(&cs.mask());
        let pooled = if fused {
            __conv1d_relu_add_max(&x, &w, None, &mask, cs.pad).unwrap()
        } else {
            x.conv1d(&w, None, 1, cs.pad, 1, 1)
                .unwrap()
                .relu()
                .add(&mask)
                .unwrap()
                .max(Some(2))
                .unwrap()
        };
        let up = Tensor::new(vec![f32::INFINITY; cs.n * cs.o], &[cs.n, cs.o]).unwrap();
        let c = tape.var_no_grad(&up);
        let loss = pooled.mul(&c).unwrap().sum(None).unwrap();
        let g = tape.backward(&loss).unwrap();
        g.get(&w).unwrap().map(bits)
    };
    assert_eq!(dw_of(false), dw_of(true));
}

fn smoke_inputs() -> (Tensor<f32>, Tensor<f32>, Tensor<f32>) {
    let x = Tensor::new(vec![1.0; 2 * 2 * 5], &[2, 2, 5]).unwrap();
    let w = Tensor::new(vec![0.5; 3 * 2 * 3], &[3, 2, 3]).unwrap();
    let m = Tensor::new(vec![0.0; 2 * 3], &[2, 1, 3]).unwrap();
    (x, w, m)
}

/// CUDA 非搭載なら `CudaUnavailable`、搭載なら `Ok`。panic しない。
#[test]
fn smoke_ok_or_cuda_unavailable() {
    let (x, w, m) = smoke_inputs();
    match CudaBackendOps::new(0).conv1d_relu_add_max_forward(&x, &w, None, &m, 0) {
        Ok(r) => assert_eq!(r.pooled.shape(), [2, 3]),
        Err(BackendError::CudaUnavailable(_)) => {}
        Err(e) => panic!("unexpected: {e:?}"),
    }
}

/// 契約外は driver に触れる前に型付きエラーで返る。
#[test]
fn invalid_inputs_return_typed_errors() {
    let (x, w, m) = smoke_inputs();
    let ops = CudaBackendOps::new(0);
    let n1 = Tensor::new(vec![1.0; 2 * 5], &[1, 2, 5]).unwrap();
    assert!(matches!(
        ops.conv1d_relu_add_max_forward(&n1, &w, None, &m, 0),
        Err(BackendError::Unsupported(_))
    ));
    let bad_b = Tensor::new(vec![0.0; 2], &[2]).unwrap();
    assert!(matches!(
        ops.conv1d_relu_add_max_forward(&x, &w, Some(&bad_b), &m, 0),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ops.conv1d_relu_add_max_forward(&x, &w, None, &m, usize::MAX),
        Err(BackendError::ShapeMismatch(_))
    ));
}
