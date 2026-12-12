//! 融合 Op（conv1d → relu → マスク加算 → 時間軸 max）の CPU 実装が、eager 合成と `to_bits` 一致することを確かめる（等級 1）。
//! 比較は pooled・dX・dW・db。融合を期待する行ではカウンタで素通り（eager への戻り）を検出する。
//! 全数の交差は `#[ignore]` の `full_cross_matrix`（`--include-ignored`）。

use fandhe_ai_autodiff::conv_pool_fused::{__conv_pool_fused_stats_take, __conv1d_relu_add_max};

use fandhe_ai_autodiff::{AutodiffError, Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::conv_pool_fused::sparse_backward_with;
use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
use fandhe_ai_tensor_core::{BackendError, Tensor};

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

fn cpu_tape() -> Tape {
    Tape::new_with_ops(Box::new(CpuBackendOps::new()))
}

/// 融合入口（`fused = true`）か eager 合成で順伝播し、`sum(pooled * c)` を逆伝播する。
fn run(cs: &Case, fused: bool) -> Result<Out, AutodiffError> {
    let tape = cpu_tape();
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
    assert!(st.fwd_eager.is_empty(), "{cs:?}");
    let got = run(cs, true).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.fwd_fused, 1, "融合されていない: {cs:?} {st:?}");
    assert!(st.fwd_eager.is_empty(), "eager へ戻った: {cs:?} {st:?}");
    assert_eq!(st.bwd_sparse_backend, 1, "{cs:?} {st:?}");
    assert_eq!(st.bwd_sparse_ref, 0, "{cs:?} {st:?}");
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

#[test]
fn small_matrix_matches_eager() {
    for cs in small_cases() {
        check(&cs);
    }
}

#[test]
fn large_matrix_matches_eager() {
    for cs in large_cases() {
        check(&cs);
    }
}

/// 副次の軸を全交差する（x86・Mac の手動確認用）。
#[test]
#[ignore = "全交差。数分かかる。手動で --include-ignored"]
fn full_cross_matrix() {
    for base in small_cases().into_iter().step_by(7) {
        for strided_x in [false, true] {
            for x_grad in [false, true] {
                for bias in [false, true] {
                    for full_mask in [false, true] {
                        for mask_kind in 0..3 {
                            for vmode in 0..4 {
                                for gmode in 0..3 {
                                    check(&Case {
                                        strided_x,
                                        x_grad,
                                        bias,
                                        full_mask,
                                        mask_kind,
                                        vmode,
                                        gmode,
                                        ..base.clone()
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn eager_fallbacks_match_eager() {
    // N=1 → 形の問い合わせ（precheck の batch_one より前）で戻る
    let mut cs = mk(1, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    check_fallback(&cs, "backend_query_false");
    // 全 pad の行 → all_pad_row
    let mut cs = mk(3, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    cs.mask_kind = 3;
    check_fallback(&cs, "all_pad_row");
    // 非有限の x → non_finite
    let mut cs = mk(3, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    cs.vmode = 4;
    check_fallback(&cs, "non_finite");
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

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

fn rep_cases() -> Vec<Case> {
    let mut v = vec![
        mk(2, 4, 5, 135, 7, 3, 1).unwrap(),
        mk(64, 4, 5, 135, 5, 2, 2).unwrap(),
    ];
    v.extend(mk(3, 64, 128, 7, 3, 1, 3));
    v
}

#[test]
fn thread_count_and_determinism_mode_do_not_change_bits() {
    for det in [false, true] {
        fandhe_ai_autodiff::determinism::set_deterministic(det);
        for cs in rep_cases() {
            let one = pool(1).install(|| run(&cs, true).unwrap());
            let four = pool(4).install(|| run(&cs, true).unwrap());
            assert_eq!(one, four, "det={det} {cs:?}");
            assert_eq!(one, run(&cs, false).unwrap(), "det={det} {cs:?}");
        }
    }
    fandhe_ai_autodiff::determinism::set_deterministic(false);
}

fn lcg_tensor(len: usize, shape: &[usize], seed: u64) -> Tensor<f32> {
    let mut s = seed;
    let v = (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 33) as u32 % 2001) as f32 / 1000.0 - 1.0;
            if v.abs() < 0.05 { 0.0 } else { v }
        })
        .collect();
    Tensor::new(v, shape).unwrap()
}

fn grads_bits(g: &fandhe_ai_tensor_core::conv_pool_ref::ConvPoolGrads) -> [Option<Vec<u32>>; 3] {
    [&g.dx, &g.dw, &g.db].map(|t| t.as_ref().map(bits))
}

#[test]
fn parallel_kernel_matches_reference() {
    let p4 = pool(4);
    for (n, c, o, t, k, pad) in [
        (2, 1, 1, 5, 3, 1),
        (3, 4, 5, 7, 5, 2),
        (5, 3, 7, 20, 7, 3),
        (64, 4, 9, 33, 3, 0),
    ] {
        let t_out = t + 2 * pad + 1 - k;
        let x = lcg_tensor(n * c * t, &[n, c, t], 1);
        let w = lcg_tensor(o * c * k, &[o, c, k], 2);
        let g = lcg_tensor(n * o, &[n, o], 3);
        let arg: Vec<i32> = (0..n * o)
            .map(|i| {
                if i % 4 == 3 {
                    -1
                } else {
                    (i * 5 % t_out) as i32
                }
            })
            .collect();
        let arg = Tensor::new(arg, &[n, o]).unwrap();
        for need in [
            (true, true, true),
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (false, true, true),
        ] {
            let need = ConvPoolNeed {
                dx: need.0,
                dw: need.1,
                db: need.2,
            };
            let want = sparse_backward_ref(&x, &w, &arg, &g, pad, need).unwrap();
            for og in [1, 3, 1000] {
                let got = p4
                    .install(|| sparse_backward_with(&x, &w, &arg, &g, pad, need, og, 0).unwrap());
                assert_eq!(
                    grads_bits(&got),
                    grads_bits(&want),
                    "{n} {c} {o} {t} {k} {pad} og={og}"
                );
            }
        }
    }
}

#[test]
fn parallel_kernel_errors_match_reference() {
    let p4 = pool(4);
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    let x = lcg_tensor(3 * 2 * 6, &[3, 2, 6], 1);
    let w = lcg_tensor(4 * 2 * 3, &[4, 2, 3], 2);
    let g = lcg_tensor(12, &[3, 4], 3);
    let ok_arg = Tensor::new(vec![0i32; 12], &[3, 4]).unwrap();
    let bad_arg = Tensor::new(vec![99i32; 12], &[3, 4]).unwrap();
    let kind = |r: Result<_, BackendError>| match r {
        Ok(_) => "ok",
        Err(BackendError::Unsupported(_)) => "unsupported",
        Err(BackendError::ShapeMismatch(_)) => "shape",
        Err(_) => "other",
    };
    let x1 = lcg_tensor(2 * 6, &[1, 2, 6], 1);
    let g1 = lcg_tensor(4, &[1, 4], 3);
    let arg1 = Tensor::new(vec![0i32; 4], &[1, 4]).unwrap();
    let w_bad = lcg_tensor(4 * 3 * 3, &[4, 3, 3], 2);
    let g_bad = lcg_tensor(6, &[3, 2], 3);
    for (x, w, a, g, want) in [
        (&x1, &w, &arg1, &g1, "unsupported"),
        (&x, &w, &bad_arg, &g, "shape"),
        (&x, &w_bad, &ok_arg, &g, "shape"),
        (&x, &w, &ok_arg, &g_bad, "shape"),
        (&x, &w, &ok_arg, &g, "ok"),
    ] {
        let par = p4.install(|| kind(sparse_backward_with(x, w, a, g, 1, need, 2, 0)));
        let seq = kind(sparse_backward_ref(x, w, a, g, 1, need));
        assert_eq!((par, seq), (want, want));
    }
}

/// 空形（c == 0・t == 0・k 付き空 w）でも並列経路が panic せず、参照核と同じ結果になる。
#[test]
fn parallel_kernel_empty_shapes_match_reference() {
    let p4 = pool(4);
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    // (n, c, o, t, k, padding)
    for (n, c, o, t, k, pad) in [(2, 2, 3, 0, 2, 3), (2, 0, 3, 6, 2, 1), (2, 2, 0, 6, 2, 1)] {
        let x = lcg_tensor(n * c * t, &[n, c, t], 1);
        let w = lcg_tensor(o * c * k, &[o, c, k], 2);
        let t_out = t + 2 * pad + 1 - k;
        let g = lcg_tensor(n * o, &[n, o], 3);
        let arg = Tensor::new(vec![0i32; n * o], &[n, o]).unwrap();
        assert!(t_out >= 1);
        for og in [0, 1, 2] {
            let par = p4.install(|| sparse_backward_with(&x, &w, &arg, &g, pad, need, og, 0));
            let seq = sparse_backward_ref(&x, &w, &arg, &g, pad, need);
            match (par, seq) {
                (Ok(a), Ok(b)) => assert_eq!(grads_bits(&a), grads_bits(&b)),
                (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
                (a, b) => panic!("par={:?} seq={:?}", a.is_ok(), b.is_ok()),
            }
        }
    }
}

/// 上流・pooled が非有限の行。層 B（密な逆伝播）が未実装でも壊れないことだけを要求し、
/// 逆伝播が `Ok` のときは eager と `to_bits` 一致を確かめる。
#[test]
fn non_finite_upstream_or_pooled_is_consistent_with_eager() {
    for (name, up_inf, x_scale) in [
        ("upstream inf", true, 1.0f32),
        ("pooled inf", false, 1.0e19),
    ] {
        let cs = mk(3, 2, 3, 7, 3, 1, 4).unwrap();
        let mut cs = cs;
        cs.strided_x = false;
        cs.vmode = 0;
        let run_one = |fused: bool| -> Result<Out, AutodiffError> {
            let tape = cpu_tape();
            let xt = cs.x_src();
            let xt = Tensor::new(
                xt.host_slice().iter().map(|v| v * x_scale).collect(),
                xt.shape(),
            )
            .unwrap();
            let wt = cs.w();
            let wt = Tensor::new(
                wt.host_slice().iter().map(|v| v * x_scale).collect(),
                wt.shape(),
            )
            .unwrap();
            let (x, w) = (tape.var(&xt), tape.var(&wt));
            let mask = tape.var_no_grad(&cs.mask());
            let pooled = if fused {
                __conv1d_relu_add_max(&x, &w, None, &mask, cs.pad)?
            } else {
                x.conv1d(&w, None, 1, cs.pad, 1, 1)?
                    .relu()
                    .add(&mask)?
                    .max(Some(2))?
            };
            let mut up = cs.up().host_slice().to_vec();
            if up_inf {
                up[1] = f32::INFINITY;
            }
            let c = tape.var_no_grad(&Tensor::new(up, &[cs.n, cs.o]).unwrap());
            let loss = pooled.mul(&c)?.sum(None)?;
            let g = tape.backward(&loss)?;
            let get = |v: &Var<'_>| g.get(v).ok().flatten().map(bits);
            Ok(Out {
                pooled: bits(&pooled.to_tensor()),
                dx: get(&x),
                dw: get(&w),
                db: None,
            })
        };
        let want = run_one(false).unwrap();
        let _ = __conv_pool_fused_stats_take();
        let got = run_one(true);
        let st = __conv_pool_fused_stats_take();
        assert_eq!(st.fwd_fused, 1, "{name}: {st:?}");
        match got {
            Ok(got) => assert_eq!(got, want, "{name}"),
            Err(AutodiffError::Backward(_)) => {}
            Err(e) => panic!("{name}: {e}"),
        }
        let pooled_nonfinite = want.pooled.iter().any(|b| !f32::from_bits(*b).is_finite());
        assert_eq!(
            pooled_nonfinite, !up_inf,
            "{name}: 入力の作り方が想定と違う"
        );
    }
}

/// 巨大な `o_group` でも分割幅の乗算が overflow・幅 0 にならず、参照核と一致する。
#[test]
fn parallel_kernel_huge_o_group_matches_reference() {
    let p4 = pool(4);
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    let (n, c, o, t, k) = (2, 2, 1, 1, 1);
    let x = lcg_tensor(n * c * t, &[n, c, t], 1);
    let w = lcg_tensor(o * c * k, &[o, c, k], 2);
    let g = lcg_tensor(n * o, &[n, o], 3);
    let arg = Tensor::new(vec![0i32; n * o], &[n, o]).unwrap();
    let want = sparse_backward_ref(&x, &w, &arg, &g, 0, need).unwrap();
    for og in [1usize << (usize::BITS - 1), usize::MAX] {
        let got = p4.install(|| sparse_backward_with(&x, &w, &arg, &g, 0, need, og, 0).unwrap());
        assert_eq!(grads_bits(&got), grads_bits(&want), "og={og}");
    }
}

/// padding が極端に大きい境界値でも、出力長の再計算で panic せず参照核と同じ結果（Ok / Err）になる。
#[test]
fn huge_padding_does_not_panic_and_matches_reference() {
    let x = Tensor::new(vec![0f32; 4], &[2, 1, 2]).unwrap();
    let w = Tensor::new(vec![0f32; 1], &[1, 1, 1]).unwrap();
    let arg = Tensor::new(vec![0i32; 2], &[2, 1]).unwrap();
    let g = Tensor::new(vec![0f32; 2], &[2, 1]).unwrap();
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: false,
    };
    for padding in [usize::MAX / 2, usize::MAX / 2 + 1, usize::MAX] {
        let r = sparse_backward_ref(&x, &w, &arg, &g, padding, need);
        let f = sparse_backward_with(&x, &w, &arg, &g, padding, need, 1, 0);
        assert_eq!(r.is_ok(), f.is_ok(), "padding={padding}");
    }
}

// ---- 1 パス本体（im2col なし）と合成版の直接比較 ----

use fandhe_ai_backend_cpu::conv_pool_fused::{
    OnePassKernel, forward, forward_composed, forward_one_pass_with,
};
use fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward;

fn fwd_bits(r: &ConvPoolForward) -> (Vec<u32>, Vec<i32>, bool) {
    (bits(&r.pooled), r.arg.host_slice().to_vec(), r.dense_bwd)
}

fn inputs(cs: &Case) -> (Tensor<f32>, Tensor<f32>, Option<Tensor<f32>>, Tensor<f32>) {
    let src = cs.x_src();
    let x = if cs.strided_x {
        src.transpose(1, 2).unwrap()
    } else {
        src
    };
    (x, cs.w(), cs.bias.then(|| cs.b()), cs.mask())
}

fn host_kernels() -> Vec<OnePassKernel> {
    let mut v = vec![OnePassKernel::Auto, OnePassKernel::Scalar];
    #[cfg(target_arch = "x86_64")]
    v.push(OnePassKernel::Avx2);
    #[cfg(all(target_arch = "x86_64", avx512_stable))]
    v.push(OnePassKernel::Avx512);
    #[cfg(target_arch = "aarch64")]
    v.push(OnePassKernel::Neon);
    v
}

fn check_one_pass(cs: &Case, kernels: &[OnePassKernel], kcs: &[usize]) {
    let ops = CpuBackendOps::new();
    let (x, w, b, m) = inputs(cs);
    let want = fwd_bits(&forward_composed(&ops, &x, &w, b.as_ref(), &m, cs.pad).unwrap());
    let prod = fwd_bits(&forward(&ops, &x, &w, b.as_ref(), &m, cs.pad).unwrap());
    assert_eq!(prod, want, "forward {cs:?}");
    for &kern in kernels {
        for &kc in kcs {
            let Some(r) = forward_one_pass_with(&x, &w, b.as_ref(), &m, cs.pad, kern, kc).unwrap()
            else {
                continue;
            };
            assert_eq!(fwd_bits(&r), want, "{kern:?} kc={kc} {cs:?}");
        }
    }
}

#[test]
fn one_pass_matches_composed_small_and_large() {
    for cs in small_cases().iter().chain(&large_cases()) {
        check_one_pass(cs, &host_kernels(), &[256]);
    }
}

/// K = C·k が KC=256 をまたぐ形と、端タイル（o・t_out が MR・NR の倍数でない）を含めた K 分割の全域。
#[test]
fn one_pass_kc_splits_match_composed() {
    let mut i = 0;
    for k in [3, 5, 7] {
        for o in [1, 5, 128] {
            for t in [7, 135] {
                let Some(cs) = mk(2, 64, o, t, k, k / 2, i) else {
                    continue;
                };
                i += 1;
                let ck = 64 * k;
                check_one_pass(&cs, &host_kernels(), &[1, 7, 64, 191, 192, 256, ck, ck + 1]);
            }
        }
    }
}

#[test]
fn one_pass_thread_count_does_not_change_bits() {
    for cs in rep_cases() {
        let (x, w, b, m) = inputs(&cs);
        let f = || {
            fwd_bits(
                &forward_one_pass_with(&x, &w, b.as_ref(), &m, cs.pad, OnePassKernel::Auto, 256)
                    .unwrap()
                    .unwrap(),
            )
        };
        assert_eq!(pool(1).install(f), pool(4).install(f), "{cs:?}");
    }
}

/// x・w・b が NaN・inf でも、backend 直呼びの 1 パスは合成版と bit 一致する。
#[test]
fn one_pass_non_finite_inputs_match_composed() {
    let ops = CpuBackendOps::new();
    let (n, c, o, t, k, pad) = (3, 2, 3, 9, 3, 1);
    let to = t + 2 * pad + 1 - k;
    for (xv, wv, bv) in [
        (f32::NAN, 1.0, 0.0),
        (f32::INFINITY, 1.0, 0.0),
        (1.0, f32::NAN, 0.0),
        (1.0, f32::NEG_INFINITY, 0.0),
        (1.0, 1.0, f32::NAN),
        (1.0, 1.0, f32::INFINITY),
        (1.0, 1.0, -0.0),
    ] {
        let mut x = lcg_tensor(n * c * t, &[n, c, t], 11).host_slice().to_vec();
        x[5] = xv;
        let mut w = lcg_tensor(o * c * k, &[o, c, k], 12).host_slice().to_vec();
        w[2] = wv;
        let mut b = lcg_tensor(o, &[o], 13).host_slice().to_vec();
        b[1] = bv;
        let (x, w, b) = (
            Tensor::new(x, &[n, c, t]).unwrap(),
            Tensor::new(w, &[o, c, k]).unwrap(),
            Tensor::new(b, &[o]).unwrap(),
        );
        let m = lcg_tensor(n * to, &[n, 1, to], 14);
        let want = fwd_bits(&forward_composed(&ops, &x, &w, Some(&b), &m, pad).unwrap());
        for kern in host_kernels() {
            let r = forward_one_pass_with(&x, &w, Some(&b), &m, pad, kern, 3).unwrap();
            if let Some(r) = r {
                assert_eq!(fwd_bits(&r), want, "{kern:?} {xv} {wv} {bv}");
            }
        }
    }
}

#[test]
fn one_pass_errors_match_composed() {
    let ops = CpuBackendOps::new();
    let x = lcg_tensor(2 * 2 * 5, &[2, 2, 5], 1);
    let w = lcg_tensor(3 * 2 * 3, &[3, 2, 3], 2);
    let b = lcg_tensor(3, &[3], 3);
    let m = lcg_tensor(2 * 3, &[2, 1, 3], 4);
    let ok = forward(&ops, &x, &w, Some(&b), &m, 0);
    assert!(ok.is_ok());
    let w_bad_c = lcg_tensor(3 * 4 * 3, &[3, 4, 3], 2);
    let b_bad = lcg_tensor(4, &[4], 3);
    let m_bad = lcg_tensor(2 * 4, &[2, 1, 4], 4);
    let x_n1 = lcg_tensor(2 * 5, &[1, 2, 5], 1);
    let m_n1 = lcg_tensor(3, &[1, 1, 3], 4);
    let x_rank = lcg_tensor(10, &[10], 1);
    let w_wide = lcg_tensor(2 * 9, &[1, 2, 9], 2);
    let m_wide = lcg_tensor(2, &[2, 1, 1], 4);
    type ErrCase<'a> = (
        Tensor<f32>,
        Tensor<f32>,
        Option<&'a Tensor<f32>>,
        Tensor<f32>,
        usize,
    );
    let cases: Vec<ErrCase<'_>> = vec![
        (x.clone(), w_bad_c, Some(&b), m.clone(), 0),
        (x.clone(), w.clone(), Some(&b_bad), m.clone(), 0),
        (x.clone(), w.clone(), Some(&b), m_bad, 0),
        (x_n1, w.clone(), Some(&b), m_n1, 0),
        (x_rank, w.clone(), None, m.clone(), 0),
        (x.clone(), w_wide, None, m_wide, 0),
        (x.clone(), w.clone(), Some(&b), m.clone(), usize::MAX),
    ];
    for (i, (x, w, b, m, pad)) in cases.iter().enumerate() {
        let want = forward_composed(&ops, x, w, *b, m, *pad);
        let got = forward(&ops, x, w, *b, m, *pad);
        assert!(want.is_err(), "case {i}");
        assert_eq!(
            std::mem::discriminant(&want.unwrap_err()),
            std::mem::discriminant(&got.unwrap_err()),
            "case {i}"
        );
    }
    assert!(matches!(
        forward_one_pass_with(&x, &w, Some(&b), &m, 0, OnePassKernel::Auto, 0),
        Err(BackendError::InvalidArgument(_))
    ));
}

/// SME 搭載の aarch64 実機（Mac mini）で main セッションが実行する。
#[test]
#[ignore = "SME 搭載の Mac mini 実機で main セッションが実行"]
fn one_pass_sme_matches_composed() {
    #[cfg(target_arch = "aarch64")]
    {
        let mut ran = false;
        for cs in small_cases().iter().chain(&large_cases()) {
            let (x, w, b, m) = inputs(cs);
            let ops = CpuBackendOps::new();
            let want = fwd_bits(&forward_composed(&ops, &x, &w, b.as_ref(), &m, cs.pad).unwrap());
            for kc in [7, 192, 256] {
                let Some(r) =
                    forward_one_pass_with(&x, &w, b.as_ref(), &m, cs.pad, OnePassKernel::Sme, kc)
                        .unwrap()
                else {
                    eprintln!("SME が使えないためスキップ");
                    return;
                };
                ran = true;
                assert_eq!(fwd_bits(&r), want, "kc={kc} {cs:?}");
            }
        }
        assert!(ran);
    }
    #[cfg(not(target_arch = "aarch64"))]
    eprintln!("aarch64 以外のためスキップ");
}

// ---- 後ろ側 pad の省略（上界の検査つき）----

const NEG: f32 = -1.0e9;

/// n ごとの有効長 `valid[n]`（以降は pad）の mask。`full` なら `[n, o, t_out]`（行ごとに `valid + row % 3` 以内で変える）。
fn tail_mask(valid: &[usize], o: usize, t_out: usize, full: bool) -> Tensor<f32> {
    let rows = if full { o } else { 1 };
    let mut v = Vec::new();
    for &l in valid {
        for r in 0..rows {
            let l = if full { (l + r % 3).min(t_out) } else { l };
            v.extend((0..t_out).map(|i| if i < l { 0.0 } else { NEG }));
        }
    }
    Tensor::new(v, &[valid.len(), rows, t_out]).unwrap()
}

fn lcg_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    lcg_tensor(len, &[len], seed)
        .host_slice()
        .iter()
        .map(|v| v * scale)
        .collect()
}

struct Pad {
    x: Tensor<f32>,
    w: Tensor<f32>,
    b: Option<Tensor<f32>>,
    m: Tensor<f32>,
    pad: usize,
}

fn pad_case(n: usize, c: usize, o: usize, t: usize, k: usize, valid: &[usize], full: bool) -> Pad {
    let pad = k / 2;
    let t_out = t + 2 * pad + 1 - k;
    Pad {
        x: Tensor::new(lcg_vec(n * c * t, 31, 1.0), &[n, c, t]).unwrap(),
        w: Tensor::new(lcg_vec(o * c * k, 32, 1.0), &[o, c, k]).unwrap(),
        b: Some(Tensor::new(lcg_vec(o, 33, 1.0), &[o]).unwrap()),
        m: tail_mask(valid, o, t_out, full),
        pad,
    }
}

fn check_pad(p: &Pad, kcs: &[usize]) {
    let ops = CpuBackendOps::new();
    let want = fwd_bits(&forward_composed(&ops, &p.x, &p.w, p.b.as_ref(), &p.m, p.pad).unwrap());
    let prod = fwd_bits(&forward(&ops, &p.x, &p.w, p.b.as_ref(), &p.m, p.pad).unwrap());
    assert_eq!(prod, want, "forward");
    let ck = p.w.shape()[1] * p.w.shape()[2];
    for kern in host_kernels() {
        for &kc in kcs.iter().chain(&[ck, ck + 1]) {
            let Some(r) =
                forward_one_pass_with(&p.x, &p.w, p.b.as_ref(), &p.m, p.pad, kern, kc).unwrap()
            else {
                continue;
            };
            assert_eq!(fwd_bits(&r), want, "{kern:?} kc={kc}");
        }
    }
}

/// 後ろ側 pad（省略が働く小さい値）。NR 境界の前後・n ごとに有効長が違う・行ごとに違う形を含む。
#[test]
fn trailing_pad_skip_matches_composed() {
    for k in [3, 5, 7] {
        for full in [false, true] {
            let t = 135;
            let t_out = t + 2 * (k / 2) + 1 - k;
            let valid = [1, 7, 8, 9, 15, 16, 17, t_out - 1, t_out, 40];
            check_pad(
                &pad_case(valid.len(), 64, 128, t, k, &valid, full),
                &[1, 7, 192, 256],
            );
        }
    }
    let valid = [3, 5, 12];
    check_pad(&pad_case(3, 4, 5, 20, 3, &valid, true), &[1, 2, 3]);
}

/// 有効位置の値が極端に大きくても（上界不成立で全位置を計算するため）合成版と一致し、
/// 合成版の arg が pad の領域を指す（省略が危険な入力であること）。
#[test]
fn trailing_pad_large_values_match_composed() {
    let (n, c, o, t, k) = (2, 3, 4, 40, 3);
    let valid = [10, 25];
    let mut p = pad_case(n, c, o, t, k, &valid, false);
    // 窓が pad 領域にかかる後ろの時刻だけ巨大、有効位置は小さい。
    let mut x = lcg_vec(n * c * t, 41, 0.01);
    for ni in 0..n {
        for ci in 0..c {
            for ti in 30..t {
                x[(ni * c + ci) * t + ti] = 1e9;
            }
        }
    }
    p.x = Tensor::new(x, &[n, c, t]).unwrap();
    p.w = Tensor::new(vec![1.0; o * c * k], &[o, c, k]).unwrap();
    let ops = CpuBackendOps::new();
    let r = forward_composed(&ops, &p.x, &p.w, p.b.as_ref(), &p.m, p.pad).unwrap();
    assert!(
        r.arg.host_slice().iter().any(|&a| a >= valid[0] as i32),
        "入力が省略の危険を含まない"
    );
    check_pad(&p, &[1, 5, 256]);
}

/// 途中に挟まる pad では省かない。最初の pad より後ろの有効位置だけが一意の max になる。
#[test]
fn interior_pad_is_not_skipped() {
    let (n, c, o, t, k) = (2, 1, 2, 20, 1);
    let mut x = vec![0.1f32; n * t];
    let mut m = vec![0.0f32; n * t];
    for ni in 0..n {
        x[ni * t + 15] = 5.0;
        m[ni * t + 8..ni * t + 12].fill(NEG);
        m[ni * t + 16..(ni + 1) * t].fill(NEG);
    }
    let p = Pad {
        x: Tensor::new(x, &[n, c, t]).unwrap(),
        w: Tensor::new(vec![1.0; o], &[o, c, k]).unwrap(),
        b: None,
        m: Tensor::new(m, &[n, 1, t]).unwrap(),
        pad: 0,
    };
    let ops = CpuBackendOps::new();
    let r = forward_composed(&ops, &p.x, &p.w, None, &p.m, 0).unwrap();
    assert!(r.arg.host_slice().iter().all(|&a| a == 15));
    check_pad(&p, &[1, 3]);
}

/// 省く n・大値で省かない n・途中 pad の n・pad なしの n を同じバッチに混ぜる。
#[test]
fn mixed_batch_matches_composed() {
    let (n, c, o, t, k) = (4, 2, 3, 30, 3);
    let t_out = t;
    let mut x = lcg_vec(n * c * t, 51, 1.0);
    for v in &mut x[(c * t)..(2 * c * t)] {
        *v *= 1e9;
    }
    let mut m = Vec::new();
    for ni in 0..n {
        m.extend((0..t_out).map(|i| {
            let pad = match ni {
                0 | 1 => i >= 9,
                2 => (4..6).contains(&i),
                _ => false,
            };
            if pad { NEG } else { 0.0 }
        }));
    }
    let p = Pad {
        x: Tensor::new(x, &[n, c, t]).unwrap(),
        w: Tensor::new(lcg_vec(o * c * k, 52, 1.0), &[o, c, k]).unwrap(),
        b: Some(Tensor::new(lcg_vec(o, 53, 1.0), &[o]).unwrap()),
        m: Tensor::new(m, &[n, 1, t_out]).unwrap(),
        pad: 1,
    };
    check_pad(&p, &[1, 4, 256]);
}

/// 後ろ側 pad の mask と x・w・b の非有限の組み合わせ（backend 直呼び）。
#[test]
fn trailing_pad_non_finite_matches_composed() {
    for (xv, wv, bv) in [
        (f32::NAN, 1.0, 0.0),
        (f32::INFINITY, 1.0, 0.0),
        (1.0, f32::NAN, 0.0),
        (1.0, f32::NEG_INFINITY, 0.0),
        (1.0, 1.0, f32::NAN),
        (1.0, 1.0, f32::INFINITY),
    ] {
        let mut p = pad_case(3, 2, 3, 12, 3, &[2, 6, 12], false);
        let mut x = p.x.host_slice().to_vec();
        x[5] = xv;
        let mut w = p.w.host_slice().to_vec();
        w[2] = wv;
        let mut b = p.b.as_ref().unwrap().host_slice().to_vec();
        b[1] = bv;
        p.x = Tensor::new(x, &[3, 2, 12]).unwrap();
        p.w = Tensor::new(w, &[3, 2, 3]).unwrap();
        p.b = Some(Tensor::new(b, &[3]).unwrap());
        check_pad(&p, &[3]);
    }
}

#[test]
fn trailing_pad_thread_count_does_not_change_bits() {
    let valid = [5, 17, 30, 8];
    let p = pad_case(4, 8, 16, 40, 5, &valid, true);
    let f = || {
        fwd_bits(
            &forward_one_pass_with(
                &p.x,
                &p.w,
                p.b.as_ref(),
                &p.m,
                p.pad,
                OnePassKernel::Auto,
                256,
            )
            .unwrap()
            .unwrap(),
        )
    };
    assert_eq!(pool(1).install(f), pool(4).install(f));
}
