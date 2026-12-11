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
    // N=1 → batch_one
    let mut cs = mk(1, 2, 3, 7, 3, 1, 0).unwrap();
    cs.strided_x = false;
    check_fallback(&cs, "batch_one");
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
