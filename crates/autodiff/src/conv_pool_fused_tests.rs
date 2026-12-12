//! `conv_pool_fused`（内部融合 Op）の単体テスト。合成 `BackendOps`（`FusedPoolTestOps`）で、
//! 融合経路と eager 合成の `to_bits` 一致・戻し理由ごとのカウンタ・逆伝播の境界を固定する。
//!
//! `compute_dtype` 理由は autodiff から到達しない（eager の `Var::conv1d` は常に f32）ため、
//! ここでは扱わず tensor-core の `conv_pool_ref` 単体テストが担う。実 backend の parity は別 issue。

use fandhe_ai_tensor_core::Tensor;

use crate::conv_pool_fused::{
    __conv_pool_fused_stats_take, __conv1d_relu_add_max, conv1d_relu_add_max_core,
};
use crate::error::AutodiffError;
use crate::tape::{Op, Tape};
use crate::test_support::{FusedBwdMode, FusedFwdMode, fused_pool_test_ops, test_ops};
use crate::var::Var;

const PAD: f32 = -1e9;

/// 同点・0・-0.0・負値を多く含む決定的な値。
fn grid(len: usize, seed: usize) -> Vec<f32> {
    const TABLE: [f32; 9] = [0.0, 0.5, -0.5, 1.0, 2.0, -1.0, -0.0, 1.5, 0.25];
    (0..len)
        .map(|i| TABLE[(i * 7 + i / 3 + seed * 5) % TABLE.len()])
        .collect()
}

#[derive(Clone)]
struct Case {
    n: usize,
    c: usize,
    t: usize,
    o: usize,
    k: usize,
    pad: usize,
    seed: usize,
    bias: bool,
    full_mask: bool,
}

impl Case {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }
    fn x(&self) -> Tensor<f32> {
        Tensor::new(
            grid(self.n * self.c * self.t, self.seed),
            &[self.n, self.c, self.t],
        )
        .unwrap()
    }
    fn w(&self) -> Tensor<f32> {
        Tensor::new(
            grid(self.o * self.c * self.k, self.seed + 1),
            &[self.o, self.c, self.k],
        )
        .unwrap()
    }
    fn b(&self) -> Tensor<f32> {
        Tensor::new(grid(self.o, self.seed + 2), &[self.o]).unwrap()
    }
    /// 各行の先頭列は pad にしない（全 pad 行を作らない）。
    fn mask(&self) -> Tensor<f32> {
        let to = self.t_out();
        let rows = if self.full_mask {
            self.n * self.o
        } else {
            self.n
        };
        let mut v = vec![0.0f32; rows * to];
        for (i, e) in v.iter_mut().enumerate() {
            if !i.is_multiple_of(to) && (i * 5 + self.seed).is_multiple_of(3) {
                *e = PAD;
            }
        }
        let shape = if self.full_mask {
            vec![self.n, self.o, to]
        } else {
            vec![self.n, 1, to]
        };
        Tensor::new(v, &shape).unwrap()
    }
    fn weights(&self) -> Tensor<f32> {
        let v = (0..self.n * self.o)
            .map(|i| 1.0 + 0.37 * i as f32)
            .collect();
        Tensor::new(v, &[self.n, self.o]).unwrap()
    }
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.host_slice().iter().map(|v| v.to_bits()).collect()
}

struct Out {
    pooled: Vec<u32>,
    dx: Option<Vec<u32>>,
    dw: Option<Vec<u32>>,
    db: Option<Vec<u32>>,
}

/// 融合入口（`fused = true`）か eager 合成で順伝播し、`sum(pooled * c)` を逆伝播する。
fn run(tape: &Tape, cs: &Case, fused: bool, x_grad: bool) -> Result<Out, AutodiffError> {
    run_with(tape, cs, fused, x_grad, &cs.weights())
}

/// 上流の重み `c`（`[N, O]`）を指定して逆伝播する。
fn run_with(
    tape: &Tape,
    cs: &Case,
    fused: bool,
    x_grad: bool,
    c: &Tensor<f32>,
) -> Result<Out, AutodiffError> {
    let x = if x_grad {
        tape.var(&cs.x())
    } else {
        tape.var_no_grad(&cs.x())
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
    let c = tape.var_no_grad(c);
    let loss = pooled.mul(&c)?.sum(None)?;
    let g = tape.backward(&loss)?;
    let get = |v: &Var<'_>| g.get(v).ok().flatten().map(bits);
    Ok(Out {
        pooled: bits(&pooled.to_tensor()),
        dx: get(&x),
        dw: get(&w),
        db: b.as_ref().and_then(get),
    })
}

fn assert_same(a: &Out, b: &Out, what: &str) {
    assert_eq!(a.pooled, b.pooled, "{what}: pooled");
    assert_eq!(a.dx, b.dx, "{what}: dx");
    assert_eq!(a.dw, b.dw, "{what}: dw");
    assert_eq!(a.db, b.db, "{what}: db");
}

fn base() -> Case {
    Case {
        n: 2,
        c: 2,
        t: 6,
        o: 3,
        k: 3,
        pad: 1,
        seed: 0,
        bias: true,
        full_mask: false,
    }
}

#[test]
fn fused_matches_eager_to_bits() {
    for bwd in [FusedBwdMode::Unsupported, FusedBwdMode::Ref] {
        for n in [2, 3] {
            for k in [1, 3, 5] {
                for pad in [0, k / 2] {
                    for (bias, full_mask) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        for seed in 0..3 {
                            let cs = Case {
                                n,
                                k,
                                pad,
                                bias,
                                full_mask,
                                seed,
                                ..base()
                            };
                            let eager_tape = Tape::new_with_ops(test_ops());
                            let want = run(&eager_tape, &cs, false, true).unwrap();
                            let tape =
                                Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, bwd));
                            let _ = __conv_pool_fused_stats_take();
                            let got = run(&tape, &cs, true, true).unwrap();
                            let st = __conv_pool_fused_stats_take();
                            let what = format!(
                                "n={n} k={k} pad={pad} bias={bias} full={full_mask} seed={seed} {bwd:?}"
                            );
                            assert_same(&got, &want, &what);
                            assert_eq!(st.fwd_fused, 1, "{what}");
                            assert!(st.fwd_eager.is_empty(), "{what}");
                            match bwd {
                                FusedBwdMode::Ref => {
                                    assert_eq!((st.bwd_sparse_backend, st.bwd_sparse_ref), (1, 0))
                                }
                                _ => assert_eq!((st.bwd_sparse_backend, st.bwd_sparse_ref), (0, 1)),
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn fused_without_x_grad_matches_eager() {
    let cs = base();
    let want = run(&Tape::new_with_ops(test_ops()), &cs, false, false).unwrap();
    let tape = Tape::new_with_ops(fused_pool_test_ops(
        FusedFwdMode::Ok,
        FusedBwdMode::Unsupported,
    ));
    let got = run(&tape, &cs, true, false).unwrap();
    assert_same(&got, &want, "x no grad");
    assert!(got.dx.is_none());
}

#[test]
fn fan_out_shared_input_matches_eager() {
    fn one<'t>(x: &Var<'t>, w: &Var<'t>, mask: &Var<'t>, pad: usize, fused: bool) -> Var<'t> {
        if fused {
            __conv1d_relu_add_max(x, w, None, mask, pad).unwrap()
        } else {
            x.conv1d(w, None, 1, pad, 1, 1)
                .unwrap()
                .relu()
                .add(mask)
                .unwrap()
                .max(Some(2))
                .unwrap()
        }
    }
    let cs = base();
    let w2 = Tensor::new(grid(cs.o * cs.c * cs.k, 9), &[cs.o, cs.c, cs.k]).unwrap();
    let go = |fused: bool, tape: &Tape| {
        let x = tape.var(&cs.x());
        let (w1, w2) = (tape.var(&cs.w()), tape.var(&w2));
        let mask = tape.var_no_grad(&cs.mask());
        let loss = one(&x, &w1, &mask, cs.pad, fused)
            .add(&one(&x, &w2, &mask, cs.pad, fused))
            .unwrap()
            .sum(None)
            .unwrap();
        let g = tape.backward(&loss).unwrap();
        (
            bits(g.get(&x).unwrap().unwrap()),
            bits(g.get(&w1).unwrap().unwrap()),
        )
    };
    let want = go(false, &Tape::new_with_ops(test_ops()));
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref));
    let _ = __conv_pool_fused_stats_take();
    assert_eq!(go(true, &tape), want);
    assert_eq!(__conv_pool_fused_stats_take().fwd_fused, 2);
}

/// 連続していない `x`（転置した view）を 3 枝で共有しても eager と一致し、連続化は 1 回だけ
/// （全ノードが同じバッファを持つ）。別の `x` とは共有しない。
#[test]
fn non_contiguous_input_is_packed_once_and_matches_eager() {
    let cs = base();
    let src = Tensor::new(grid(cs.n * cs.c * cs.t, 3), &[cs.n, cs.t, cs.c]).unwrap();
    let w_of =
        |i: usize| Tensor::new(grid(cs.o * cs.c * cs.k, 4 + i), &[cs.o, cs.c, cs.k]).unwrap();
    let go = |fused: bool, tape: &Tape| {
        let leaf = tape.var(&src);
        let x = leaf.transpose(1, 2).unwrap();
        let other = leaf.transpose(1, 2).unwrap();
        let mask = tape.var_no_grad(&cs.mask());
        let ws: Vec<Var<'_>> = (0..4).map(|i| tape.var(&w_of(i))).collect();
        let mut loss = None;
        for (i, w) in ws.iter().enumerate() {
            let x = if i == 3 { &other } else { &x };
            let y = if fused {
                __conv1d_relu_add_max(x, w, None, &mask, cs.pad).unwrap()
            } else {
                let c = x.conv1d(w, None, 1, cs.pad, 1, 1).unwrap();
                c.relu().add(&mask).unwrap().max(Some(2)).unwrap()
            };
            loss = Some(match loss {
                None => y,
                Some(l) => y.add(&l).unwrap(),
            });
        }
        let loss = loss.unwrap().sum(None).unwrap();
        let g = tape.backward(&loss).unwrap();
        let mut out = vec![
            bits(&loss.to_tensor()),
            bits(g.get(&leaf).unwrap().unwrap()),
        ];
        out.extend(ws.iter().map(|w| bits(g.get(w).unwrap().unwrap())));
        out
    };
    let want = go(false, &Tape::new_with_ops(test_ops()));
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref));
    let _ = __conv_pool_fused_stats_take();
    assert_eq!(go(true, &tape), want);
    let s = __conv_pool_fused_stats_take();
    assert_eq!((s.fwd_fused, s.bwd_sparse_backend), (4, 4), "{s:?}");
    let nodes = tape.nodes.borrow();
    let ptrs: Vec<*const f32> = nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Conv1dReluAddMax { x_packed, .. } => Some(x_packed.as_slice().unwrap().as_ptr()),
            _ => None,
        })
        .collect();
    assert_eq!(ptrs.len(), 4);
    assert!(ptrs[0] == ptrs[1] && ptrs[1] == ptrs[2]);
    assert_ne!(ptrs[0], ptrs[3]);
}

/// x・w・b・mask・mask の requires_grad・stride。
type Inputs = (
    Tensor<f32>,
    Tensor<f32>,
    Option<Tensor<f32>>,
    Tensor<f32>,
    bool,
    usize,
);

/// 層 A: 戻した結果が eager と一致し、鍵が 1 回だけ数えられる。
fn assert_layer_a(key: &str, mutate: impl Fn(&Tape, &Case) -> Inputs) {
    let cs = base();
    let eager_tape = Tape::new_with_ops(test_ops());
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref));
    let call = |t: &Tape, fused: bool| {
        let (x, w, b, m, mask_grad, stride) = mutate(t, &cs);
        let (x, w) = (t.var(&x), t.var(&w));
        let b = b.map(|b| t.var(&b));
        let m = if mask_grad {
            t.var(&m)
        } else {
            t.var_no_grad(&m)
        };
        let r = if fused {
            conv1d_relu_add_max_core(&x, &w, b.as_ref(), &m, cs.pad, stride, 1, 1)
        } else {
            x.conv1d(&w, b.as_ref(), stride, cs.pad, 1, 1)
                .and_then(|v| v.relu().add(&m))
                .and_then(|v| v.max(Some(2)))
        };
        r.map(|v| bits(&v.to_tensor()))
    };
    let want = call(&eager_tape, false);
    let _ = __conv_pool_fused_stats_take();
    let got = call(&tape, true);
    let st = __conv_pool_fused_stats_take();
    match (&got, &want) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "{key}"),
        (Err(_), Err(_)) => {}
        _ => panic!("{key}: eager との成否が違う"),
    }
    assert_eq!(st.fwd_fused, 0, "{key}");
    assert_eq!(st.fwd_eager.get(key), Some(&1), "{key}: {st:?}");
    assert_eq!(st.fwd_eager.len(), 1, "{key}");
}

fn std_inputs(cs: &Case) -> Inputs {
    (cs.x(), cs.w(), Some(cs.b()), cs.mask(), false, 1)
}

#[test]
fn layer_a_params() {
    // stride=2: T_out = (6 + 2 - 3) / 2 + 1 = 3。
    assert_layer_a("params", |_, cs| {
        let m = Tensor::new(vec![0.0; cs.n * 3], &[cs.n, 1, 3]).unwrap();
        (cs.x(), cs.w(), Some(cs.b()), m, false, 2)
    });
}

#[test]
fn layer_a_mask_requires_grad() {
    assert_layer_a("mask_requires_grad", |_, cs| {
        let (x, w, b, m, _, s) = std_inputs(cs);
        (x, w, b, m, true, s)
    });
}

#[test]
fn layer_a_shape() {
    assert_layer_a("shape", |_, cs| {
        let (x, w, _, m, g, s) = std_inputs(cs);
        (
            x,
            w,
            Some(Tensor::new(vec![0.0; cs.o + 1], &[cs.o + 1]).unwrap()),
            m,
            g,
            s,
        )
    });
}

#[test]
fn layer_a_mask_shape() {
    assert_layer_a("mask_shape", |_, cs| {
        let (x, w, b, _, g, s) = std_inputs(cs);
        let m = Tensor::new(vec![0.0; cs.t_out()], &[1, 1, cs.t_out()]).unwrap();
        (x, w, b, m, g, s)
    });
}

#[test]
fn layer_a_batch_one() {
    assert_layer_a("batch_one", |_, cs| {
        let one = Case { n: 1, ..cs.clone() };
        (one.x(), one.w(), Some(one.b()), one.mask(), false, 1)
    });
}

#[test]
fn layer_a_mask_value() {
    for bad in [-0.0f32, 0.5] {
        assert_layer_a("mask_value", move |_, cs| {
            let (x, w, b, m, g, s) = std_inputs(cs);
            let mut v = m.host_slice().to_vec();
            v[1] = bad;
            (x, w, b, Tensor::new(v, m.shape()).unwrap(), g, s)
        });
    }
}

#[test]
fn layer_a_all_pad_row() {
    assert_layer_a("all_pad_row", |_, cs| {
        let (x, w, b, m, g, s) = std_inputs(cs);
        let to = cs.t_out();
        let mut v = m.host_slice().to_vec();
        v[..to].iter_mut().for_each(|e| *e = PAD);
        (x, w, b, Tensor::new(v, m.shape()).unwrap(), g, s)
    });
}

#[test]
fn layer_a_non_finite() {
    for bad in [f32::NAN, f32::INFINITY] {
        assert_layer_a("non_finite", move |_, cs| {
            let (x, w, b, m, g, s) = std_inputs(cs);
            let mut v = x.host_slice().to_vec();
            v[0] = bad;
            (Tensor::new(v, x.shape()).unwrap(), w, b, m, g, s)
        });
    }
}

fn eager_value(cs: &Case) -> Vec<u32> {
    let tape = Tape::new_with_ops(test_ops());
    let (x, w, b, m) = (
        tape.var(&cs.x()),
        tape.var(&cs.w()),
        tape.var(&cs.b()),
        tape.var_no_grad(&cs.mask()),
    );
    let v = x
        .conv1d(&w, Some(&b), 1, cs.pad, 1, 1)
        .unwrap()
        .relu()
        .add(&m)
        .unwrap()
        .max(Some(2))
        .unwrap();
    bits(&v.to_tensor())
}

fn fused_call(
    mode: FusedFwdMode,
) -> (
    Result<Vec<u32>, AutodiffError>,
    crate::conv_pool_fused::ConvPoolFusedStats,
) {
    let cs = base();
    let tape = Tape::new_with_ops(fused_pool_test_ops(mode, FusedBwdMode::Ref));
    let (x, w, b, m) = (
        tape.var(&cs.x()),
        tape.var(&cs.w()),
        tape.var(&cs.b()),
        tape.var_no_grad(&cs.mask()),
    );
    let _ = __conv_pool_fused_stats_take();
    let r = __conv1d_relu_add_max(&x, &w, Some(&b), &m, cs.pad).map(|v| bits(&v.to_tensor()));
    (r, __conv_pool_fused_stats_take())
}

#[test]
fn layer_a_prime_backend_unsupported_and_shape_mismatch() {
    for (mode, key) in [
        (FusedFwdMode::Unsupported, "backend_unsupported"),
        (FusedFwdMode::ShapeMismatch, "backend_shape_mismatch"),
    ] {
        let (r, st) = fused_call(mode);
        assert_eq!(r.unwrap(), eager_value(&base()), "{key}");
        assert_eq!(st.fwd_fused, 0);
        assert_eq!(st.fwd_eager.get(key), Some(&1), "{key}");
    }
}

/// 問い合わせが `false` なら、値の検査（`precheck`）も能力の順伝播も呼ばず、理由は 1 つだけ数える。
/// 非有限の入力でも `non_finite`（値を読んだときの理由）にはならず、順伝播の呼び出しは失敗として表れる。
#[test]
fn query_false_skips_value_checks_and_forward() {
    let cs = base();
    let tape = Tape::new_with_ops(fused_pool_test_ops(
        FusedFwdMode::QueryFalse,
        FusedBwdMode::Ref,
    ));
    let mut xv = cs.x().host_slice().to_vec();
    xv[0] = f32::NAN;
    let x = Tensor::new(xv, cs.x().shape()).unwrap();
    let (x, w, b, m) = (
        tape.var(&x),
        tape.var(&cs.w()),
        tape.var(&cs.b()),
        tape.var_no_grad(&cs.mask()),
    );
    let _ = __conv_pool_fused_stats_take();
    let r = __conv1d_relu_add_max(&x, &w, Some(&b), &m, cs.pad);
    let st = __conv_pool_fused_stats_take();
    assert!(r.is_ok(), "{:?}", r.err());
    assert_eq!(st.fwd_fused, 0);
    assert_eq!(st.fwd_eager.len(), 1);
    assert_eq!(st.fwd_eager.get("backend_query_false"), Some(&1));
}

/// 問い合わせが `false` でも、値は eager 合成と bit 一致する。
#[test]
fn query_false_matches_eager_value() {
    let (r, st) = fused_call(FusedFwdMode::QueryFalse);
    assert_eq!(r.unwrap(), eager_value(&base()));
    assert_eq!(st.fwd_eager.get("backend_query_false"), Some(&1));
}

#[test]
fn backend_other_error_is_propagated_without_eager() {
    let (r, st) = fused_call(FusedFwdMode::OtherErr);
    assert!(matches!(r, Err(AutodiffError::Backend(_))));
    assert_eq!(st, Default::default());
}

#[test]
fn backend_contract_violations_are_typed_errors() {
    for mode in [FusedFwdMode::BadShape, FusedFwdMode::BadArg] {
        let (r, st) = fused_call(mode);
        assert!(
            matches!(
                r,
                Err(AutodiffError::Backend(
                    fandhe_ai_tensor_core::BackendError::KernelLaunchFailed(_)
                ))
            ),
            "{mode:?}"
        );
        assert_eq!(st, Default::default());
    }
}

#[test]
fn cross_tape_is_rejected_before_any_node() {
    let cs = base();
    let (a, b) = (
        Tape::new_with_ops(test_ops()),
        Tape::new_with_ops(test_ops()),
    );
    let (x, w, m) = (a.var(&cs.x()), b.var(&cs.w()), a.var_no_grad(&cs.mask()));
    let n = a.len();
    assert!(matches!(
        __conv1d_relu_add_max(&x, &w, None, &m, cs.pad),
        Err(AutodiffError::TapeMismatch)
    ));
    assert_eq!(a.len(), n);
}

fn backward_with(bwd: FusedBwdMode) -> Result<(), AutodiffError> {
    let cs = base();
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, bwd));
    let (x, w, b, m) = (
        tape.var(&cs.x()),
        tape.var(&cs.w()),
        tape.var(&cs.b()),
        tape.var_no_grad(&cs.mask()),
    );
    let p = __conv1d_relu_add_max(&x, &w, Some(&b), &m, cs.pad)?;
    let loss = p.mul(&tape.var_no_grad(&cs.weights()))?.sum(None)?;
    tape.backward(&loss).map(|_| ())
}

#[test]
fn backward_backend_errors_and_missing_grads() {
    assert!(matches!(
        backward_with(FusedBwdMode::OtherErr),
        Err(AutodiffError::Backend(_))
    ));
    assert!(matches!(
        backward_with(FusedBwdMode::MissingGrad),
        Err(AutodiffError::Backend(
            fandhe_ai_tensor_core::BackendError::KernelLaunchFailed(_)
        ))
    ));
}

fn dense_map(keys: &[(&'static str, u64)]) -> std::collections::BTreeMap<&'static str, u64> {
    keys.iter().copied().collect()
}

/// eager と融合（`bwd` モード）を同じ入力・同じ上流で走らせ、`to_bits` 一致とカウンタを返す。
fn compare(
    cs: &Case,
    fwd: FusedFwdMode,
    bwd: FusedBwdMode,
    c: &Tensor<f32>,
    x_grad: bool,
) -> crate::conv_pool_fused::ConvPoolFusedStats {
    let eager_tape = Tape::new_with_ops(test_ops());
    let want = run_with(&eager_tape, cs, false, x_grad, c).unwrap();
    let tape = Tape::new_with_ops(fused_pool_test_ops(fwd, bwd));
    let _ = __conv_pool_fused_stats_take();
    let got = run_with(&tape, cs, true, x_grad, c).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_same(
        &got,
        &want,
        &format!("{bwd:?} x_grad={x_grad} bias={}", cs.bias),
    );
    assert_eq!(st.fwd_fused, 1);
    st
}

fn upstream_with(cs: &Case, set: &[(usize, f32)]) -> Tensor<f32> {
    let mut v = cs.weights().host_slice().to_vec();
    for &(i, x) in set {
        v[i] = x;
    }
    Tensor::new(v, &[cs.n, cs.o]).unwrap()
}

#[test]
fn non_finite_upstream_uses_dense_vjp_and_matches_eager() {
    let cs = base();
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        // lane 0 と lane 3 と lane 5 に非有限を入れる（argmax が正の lane とゲートが閉じた lane を含みうる）。
        for set in [
            vec![(0, bad)],
            vec![(3, bad)],
            vec![(0, bad), (3, f32::NAN), (5, bad)],
        ] {
            let c = upstream_with(&cs, &set);
            for bias in [false, true] {
                for x_grad in [false, true] {
                    for bwd in [FusedBwdMode::Ref, FusedBwdMode::OtherErr] {
                        let cs = Case { bias, ..cs.clone() };
                        let st = compare(&cs, FusedFwdMode::Ok, bwd, &c, x_grad);
                        assert_eq!(st.bwd_dense, dense_map(&[("upstream_non_finite", 1)]));
                        assert_eq!((st.bwd_sparse_backend, st.bwd_sparse_ref), (0, 0));
                    }
                }
            }
        }
    }
}

/// 一部の lane だけ conv 出力が `+inf` になる入力（x=3e38・w=2）。
fn inf_case() -> (Case, Tensor<f32>, Tensor<f32>) {
    let cs = Case {
        n: 2,
        c: 1,
        t: 2,
        o: 1,
        k: 1,
        pad: 0,
        seed: 0,
        bias: false,
        full_mask: false,
    };
    let x = Tensor::new(vec![3.0e38, 3.0e38, 1.0, 0.5], &[2, 1, 2]).unwrap();
    let w = Tensor::new(vec![2.0], &[1, 1, 1]).unwrap();
    (cs, x, w)
}

#[test]
fn non_finite_pooled_uses_dense_vjp_and_matches_eager() {
    let (cs, x, w) = inf_case();
    let mask = Tensor::new(vec![0.0, 0.0, 0.0, PAD], &[2, 1, 2]).unwrap();
    let go = |tape: &Tape, fused: bool| {
        let (xv, wv) = (tape.var(&x), tape.var(&w));
        let m = tape.var_no_grad(&mask);
        let p = if fused {
            __conv1d_relu_add_max(&xv, &wv, None, &m, 0).unwrap()
        } else {
            xv.conv1d(&wv, None, 1, 0, 1, 1)
                .unwrap()
                .relu()
                .add(&m)
                .unwrap()
                .max(Some(2))
                .unwrap()
        };
        let c = tape.var_no_grad(&Tensor::new(vec![1.5, -2.0], &[2, 1]).unwrap());
        let loss = p.mul(&c).unwrap().sum(None).unwrap();
        let g = tape.backward(&loss).unwrap();
        (
            bits(&p.to_tensor()),
            bits(g.get(&xv).unwrap().unwrap()),
            bits(g.get(&wv).unwrap().unwrap()),
        )
    };
    let want = go(&Tape::new_with_ops(test_ops()), false);
    for bwd in [FusedBwdMode::Ref, FusedBwdMode::OtherErr] {
        let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, bwd));
        let _ = __conv_pool_fused_stats_take();
        let got = go(&tape, true);
        let st = __conv_pool_fused_stats_take();
        assert_eq!(got, want, "{bwd:?}");
        assert_eq!(st.bwd_dense, dense_map(&[("dense_bwd", 1)]));
        assert_eq!((st.bwd_sparse_backend, st.bwd_sparse_ref), (0, 0));
    }
    let _ = cs;
}

#[test]
fn dense_bwd_and_non_finite_upstream_count_once_as_dense_bwd() {
    let (cs, x, w) = inf_case();
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref));
    let (xv, wv) = (tape.var(&x), tape.var(&w));
    let m = tape.var_no_grad(&Tensor::new(vec![0.0; 4], &[2, 1, 2]).unwrap());
    let p = __conv1d_relu_add_max(&xv, &wv, None, &m, cs.pad).unwrap();
    let c = tape.var_no_grad(&Tensor::new(vec![f32::INFINITY, 1.0], &[2, 1]).unwrap());
    let loss = p.mul(&c).unwrap().sum(None).unwrap();
    let _ = __conv_pool_fused_stats_take();
    tape.backward(&loss).unwrap();
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.bwd_dense, dense_map(&[("dense_bwd", 1)]));
}

#[test]
fn backend_dense_flag_uses_dense_vjp_with_finite_values() {
    for bias in [false, true] {
        let cs = Case { bias, ..base() };
        let st = compare(
            &cs,
            FusedFwdMode::DenseFlag,
            FusedBwdMode::OtherErr,
            &cs.weights(),
            true,
        );
        assert_eq!(st.bwd_dense, dense_map(&[("dense_bwd", 1)]));
        assert_eq!((st.bwd_sparse_backend, st.bwd_sparse_ref), (0, 0));
    }
}

/// w=0 で conv 出力が bias 一定になる同点ケース（層 B へ送られず、疎な経路で eager と一致する）。
#[test]
fn ties_stay_on_sparse_path_and_match_eager() {
    // bias>0: 正の同点（first-match）。bias<=0: 0 の同点（ゲートが閉じて勾配 0）。
    for bias_val in [0.75f32, 0.0, -0.5] {
        for seed in 0..3 {
            for bwd in [FusedBwdMode::Ref, FusedBwdMode::Unsupported] {
                let cs = Case {
                    bias: true,
                    seed,
                    full_mask: seed == 1,
                    ..base()
                };
                let go = |tape: &Tape, fused: bool| {
                    let x = tape.var(&cs.x());
                    let w = tape.var(
                        &Tensor::new(vec![0.0; cs.o * cs.c * cs.k], &[cs.o, cs.c, cs.k]).unwrap(),
                    );
                    let b = tape.var(&Tensor::new(vec![bias_val; cs.o], &[cs.o]).unwrap());
                    let m = tape.var_no_grad(&cs.mask());
                    let p = if fused {
                        __conv1d_relu_add_max(&x, &w, Some(&b), &m, cs.pad).unwrap()
                    } else {
                        x.conv1d(&w, Some(&b), 1, cs.pad, 1, 1)
                            .unwrap()
                            .relu()
                            .add(&m)
                            .unwrap()
                            .max(Some(2))
                            .unwrap()
                    };
                    let c = tape.var_no_grad(&cs.weights());
                    let loss = p.mul(&c).unwrap().sum(None).unwrap();
                    let g = tape.backward(&loss).unwrap();
                    let get = |v: &Var<'_>| g.get(v).unwrap().map(bits);
                    (bits(&p.to_tensor()), get(&x), get(&w), get(&b))
                };
                let want = go(&Tape::new_with_ops(test_ops()), false);
                let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, bwd));
                let _ = __conv_pool_fused_stats_take();
                let got = go(&tape, true);
                let st = __conv_pool_fused_stats_take();
                let what = format!("bias={bias_val} seed={seed} {bwd:?}");
                assert_eq!(got, want, "{what}");
                assert!(st.bwd_dense.is_empty(), "{what}");
                assert_eq!(st.bwd_sparse_backend + st.bwd_sparse_ref, 1, "{what}");
            }
        }
    }
}

#[test]
fn create_graph_is_rejected() {
    let cs = base();
    let tape = Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref));
    let child = Tape::new_with_ops(test_ops());
    let (x, w, m) = (
        tape.var(&cs.x()),
        tape.var(&cs.w()),
        tape.var_no_grad(&cs.mask()),
    );
    let loss = __conv1d_relu_add_max(&x, &w, None, &m, cs.pad)
        .unwrap()
        .sum(None)
        .unwrap();
    let err = tape.backward_create_graph(&loss, &child).unwrap_err();
    assert!(matches!(err, AutodiffError::Backward(_)));
    assert!(child.is_empty());
}

#[test]
fn op_meta_properties() {
    use crate::tape::NodeId;
    let mk = |bias| Op::Conv1dReluAddMax {
        input: NodeId(0),
        weight: NodeId(1),
        bias,
        mask: NodeId(3),
        padding: 0,
        arg: Tensor::new(vec![0], &[1, 1]).unwrap(),
        dense_bwd: false,
        x_packed: Tensor::new(vec![0.0], &[1, 1, 1]).unwrap(),
    };
    assert!(!mk(None).is_checkpoint_eligible());
    assert!(!mk(None).supports_create_graph());
    let ids = |op: &Op| {
        let mut v = Vec::new();
        op.for_each_input(|i| v.push(i.0));
        v
    };
    assert_eq!(ids(&mk(Some(NodeId(2)))), vec![0, 1, 2, 3]);
    assert_eq!(ids(&mk(None)), vec![0, 1, 3]);
}

/// 入力と重みが同一の Var（N==O・T==K）でも、密な VJP が dx と dw を別々に返し eager と一致する。
#[test]
fn dense_vjp_same_var_as_input_and_weight_matches_eager() {
    let (n, c, k) = (2usize, 2usize, 3usize);
    let data = grid(n * c * k, 1);
    let run_same = |ops: Box<dyn fandhe_ai_tensor_core::BackendOps + Send>, fused: bool| {
        let tape = Tape::new_with_ops(ops);
        let x = tape.var(&Tensor::new(data.clone(), &[n, c, k]).unwrap());
        let mask = tape.var_no_grad(&Tensor::new(vec![0.0; n * 3], &[n, 1, 3]).unwrap());
        let pooled = if fused {
            __conv1d_relu_add_max(&x, &x, None, &mask, 1).unwrap()
        } else {
            x.conv1d(&x, None, 1, 1, 1, 1)
                .unwrap()
                .relu()
                .add(&mask)
                .unwrap()
                .max(Some(2))
                .unwrap()
        };
        let w = vec![1.0f32, 2.0, -1.0, 0.5];
        let cw = tape.var_no_grad(&Tensor::new(w, &[n, n]).unwrap());
        let loss = pooled.mul(&cw).unwrap().sum(None).unwrap();
        let g = tape.backward(&loss).unwrap();
        bits(g.get(&x).unwrap().unwrap())
    };
    let _ = __conv_pool_fused_stats_take();
    let want = run_same(test_ops(), false);
    let got = run_same(
        fused_pool_test_ops(FusedFwdMode::DenseFlag, FusedBwdMode::OtherErr),
        true,
    );
    let st = __conv_pool_fused_stats_take();
    assert_eq!(st.bwd_dense, dense_map(&[("dense_bwd", 1)]));
    assert_eq!(got, want);
}
