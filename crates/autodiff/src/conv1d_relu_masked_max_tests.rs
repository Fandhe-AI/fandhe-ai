//! `Var::conv1d_relu_masked_max` の単体テスト。合成 `BackendOps` で、通常の合成との `to_bits` 一致・
//! 診断カウンタ・エラー・二階微分の拒否を固定する。実カーネルでの一致は `backend-cpu` の統合テストが担う。

use fandhe_ai_tensor_core::Tensor;

use crate::conv_pool_fused::__conv_pool_fused_stats_take;
use crate::error::AutodiffError;
use crate::tape::Tape;
use crate::test_support::{FusedBwdMode, FusedFwdMode, fused_pool_test_ops};
use crate::var::Var;

const TABLE: [f32; 9] = [0.0, 0.5, -0.5, 1.0, 2.0, -1.0, -0.0, 1.5, 0.25];

fn grid(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| TABLE[(i * 7 + i / 3 + seed * 5) % TABLE.len()])
        .collect()
}

#[derive(Clone, Debug)]
struct Case {
    n: usize,
    c: usize,
    t: usize,
    o: usize,
    k: usize,
    pad: usize,
    bias: bool,
    mask: bool,
    nan: bool,
}

impl Case {
    fn t_out(&self) -> usize {
        self.t + 2 * self.pad + 1 - self.k
    }
    fn x(&self) -> Tensor<f32> {
        let mut v = grid(self.n * self.c * self.t, 0);
        if self.nan {
            v[0] = f32::NAN;
        }
        Tensor::new(v, &[self.n, self.c, self.t]).unwrap()
    }
    fn w(&self) -> Tensor<f32> {
        Tensor::new(grid(self.o * self.c * self.k, 1), &[self.o, self.c, self.k]).unwrap()
    }
    fn b(&self) -> Tensor<f32> {
        Tensor::new(grid(self.o, 2), &[self.o]).unwrap()
    }
    /// 各行の先頭列は有効にして、全無効の行を作らない。
    fn valid(&self) -> Vec<bool> {
        let to = self.t_out();
        (0..self.n * to)
            .map(|i| i % to == 0 || !(i * 5).is_multiple_of(3))
            .collect()
    }
    fn mask(&self) -> Tensor<bool> {
        Tensor::new(self.valid(), &[self.n, self.t_out()]).unwrap()
    }
    fn additive(&self) -> Tensor<f32> {
        let v = if self.mask {
            self.valid()
                .iter()
                .map(|&b| if b { 0.0 } else { -1e9 })
                .collect()
        } else {
            vec![0.0; self.n * self.t_out()]
        };
        Tensor::new(v, &[self.n, 1, self.t_out()]).unwrap()
    }
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.host_slice().iter().map(|v| v.to_bits()).collect()
}

type Out = (
    Vec<u32>,
    Option<Vec<u32>>,
    Option<Vec<u32>>,
    Option<Vec<u32>>,
);

fn run(cs: &Case, fwd: FusedFwdMode, public: bool) -> Out {
    let tape = Tape::new_with_ops(fused_pool_test_ops(fwd, FusedBwdMode::Ref));
    let x = tape.var(&cs.x());
    let w = tape.var(&cs.w());
    let b = cs.bias.then(|| tape.var(&cs.b()));
    let y = if public {
        let m = cs.mask.then(|| cs.mask());
        x.conv1d_relu_masked_max(&w, b.as_ref(), cs.pad, m.as_ref())
            .unwrap()
    } else {
        let m = tape.var_no_grad(&cs.additive());
        x.conv1d(&w, b.as_ref(), 1, cs.pad, 1, 1)
            .unwrap()
            .relu()
            .add(&m)
            .unwrap()
            .max(Some(2))
            .unwrap()
    };
    let up = Tensor::new(
        (0..cs.n * cs.o).map(|i| 1.0 + 0.37 * i as f32).collect(),
        &[cs.n, cs.o],
    )
    .unwrap();
    let c = tape.var_no_grad(&up);
    let loss = y.mul(&c).unwrap().sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    let get = |v: &Var<'_>| g.get(v).ok().flatten().map(bits);
    (
        bits(&y.to_tensor()),
        get(&x),
        get(&w),
        b.as_ref().and_then(get),
    )
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (n, pad) in [(1, 0), (2, 0), (2, 1), (3, 2)] {
        for bias in [false, true] {
            for mask in [false, true] {
                for nan in [false, true] {
                    v.push(Case {
                        n,
                        c: 2,
                        t: 6,
                        o: 3,
                        k: 3,
                        pad,
                        bias,
                        mask,
                        nan,
                    });
                }
            }
        }
    }
    v
}

#[test]
fn matches_composition_when_fused() {
    for cs in cases() {
        let want = run(&cs, FusedFwdMode::QueryFalse, false);
        let _ = __conv_pool_fused_stats_take();
        let got = run(&cs, FusedFwdMode::Ok, true);
        let st = __conv_pool_fused_stats_take();
        if cs.n == 1 || cs.nan {
            // N = 1 と非有限入力は入口の前提検査で合成へ戻る。
            assert_eq!(st.fwd_fused, 0, "{cs:?} {st:?}");
            assert_eq!(st.fwd_eager.values().sum::<u64>(), 1, "{cs:?} {st:?}");
        } else {
            assert_eq!(st.fwd_fused, 1, "融合されていない: {cs:?} {st:?}");
            assert!(st.fwd_eager.is_empty(), "{cs:?} {st:?}");
        }
        assert_eq!(got, want, "{cs:?}");
    }
}

#[test]
fn matches_composition_when_falling_back() {
    for cs in cases() {
        let want = run(&cs, FusedFwdMode::QueryFalse, false);
        let _ = __conv_pool_fused_stats_take();
        let got = run(&cs, FusedFwdMode::QueryFalse, true);
        let st = __conv_pool_fused_stats_take();
        assert_eq!(st.fwd_fused, 0, "{cs:?}");
        assert_eq!(st.fwd_eager.get("backend_query_false"), Some(&1), "{cs:?}");
        assert_eq!(got, want, "{cs:?}");
    }
}

fn base() -> Case {
    Case {
        n: 2,
        c: 2,
        t: 6,
        o: 3,
        k: 3,
        pad: 1,
        bias: true,
        mask: true,
        nan: false,
    }
}

fn tape() -> Tape {
    Tape::new_with_ops(fused_pool_test_ops(FusedFwdMode::Ok, FusedBwdMode::Ref))
}

fn invalid(r: Result<Var<'_>, AutodiffError>) -> String {
    match r {
        Err(AutodiffError::InvalidArgument(m)) => m,
        Err(e) => panic!("InvalidArgument ではない: {e:?}"),
        Ok(_) => panic!("成功した"),
    }
}

#[test]
fn non_contiguous_mask_is_read_logically() {
    let cs = base();
    let (n, to) = (cs.n, cs.t_out());
    let logical = cs.valid();
    // [T_out, N] を転置した view（連続でない）。
    let mut stored = vec![false; n * to];
    for r in 0..n {
        for c in 0..to {
            stored[c * n + r] = logical[r * to + c];
        }
    }
    let view = Tensor::new(stored, &[to, n])
        .unwrap()
        .transpose_2d()
        .unwrap();
    assert!(!view.is_contiguous());
    let run_with = |m: &Tensor<bool>| {
        let t = tape();
        let (x, w) = (t.var(&cs.x()), t.var(&cs.w()));
        bits(
            &x.conv1d_relu_masked_max(&w, None, cs.pad, Some(m))
                .unwrap()
                .to_tensor(),
        )
    };
    assert_eq!(run_with(&view), run_with(&cs.mask()));
}

#[test]
fn rejects_invalid_arguments_without_pushing_nodes() {
    let cs = base();
    let t = tape();
    let (x, w, b) = (t.var(&cs.x()), t.var(&cs.w()), t.var(&cs.b()));
    let to = cs.t_out();
    let mk = |shape: &[usize]| Tensor::new(vec![true; shape.iter().product()], shape).unwrap();
    let mut none_valid = cs.valid();
    none_valid[to..2 * to].fill(false);
    let none_valid = Tensor::new(none_valid, &[cs.n, to]).unwrap();
    let bad_b = t.var(&Tensor::new(vec![0.0; 2], &[2]).unwrap());
    let bad_w = t.var(&Tensor::new(vec![0.0; 3 * 3 * 3], &[3, 3, 3]).unwrap());
    let rank2 = t.var(&Tensor::new(vec![0.0; 6], &[2, 3]).unwrap());
    let long_k = t.var(&Tensor::new(vec![0.0; 2 * 3 * 9], &[3, 2, 9]).unwrap());
    let before = t.len();
    assert!(
        invalid(x.conv1d_relu_masked_max(&w, None, 1, Some(&mk(&[cs.n, to - 1])))).contains("mask")
    );
    assert!(
        invalid(x.conv1d_relu_masked_max(&w, None, 1, Some(&mk(&[to, cs.n])))).contains("mask")
    );
    assert!(
        invalid(x.conv1d_relu_masked_max(&w, None, 1, Some(&mk(&[cs.n, 1, to])))).contains("mask")
    );
    assert!(invalid(x.conv1d_relu_masked_max(&w, None, 1, Some(&none_valid))).contains("行 1"));
    invalid(x.conv1d_relu_masked_max(&w, Some(&bad_b), 1, None));
    invalid(x.conv1d_relu_masked_max(&bad_w, Some(&b), 1, None));
    invalid(rank2.conv1d_relu_masked_max(&w, None, 0, None));
    invalid(x.conv1d_relu_masked_max(&rank2, None, 0, None));
    // 窓が入力より長い（T_out が 0 以下）。
    invalid(x.conv1d_relu_masked_max(&long_k, None, 0, None));
    // T_out が桁あふれする padding。
    invalid(x.conv1d_relu_masked_max(&w, None, usize::MAX, None));
    invalid(x.conv1d_relu_masked_max(&w, None, usize::MAX / 2 + 1, None));
    // 要素数は usize に収まるが、確保できない大きさ（上限の超過と、確保そのものの失敗）。
    for shift in [60, 58] {
        invalid(x.conv1d_relu_masked_max(&w, None, 1usize << shift, None));
    }
    assert_eq!(t.len(), before, "ノードが積まれた");
}

#[test]
fn rejects_zero_sized_shapes() {
    let t = tape();
    let z = |shape: &[usize]| t.var(&Tensor::new(vec![], shape).unwrap());
    let (x, w) = (t.var(&base().x()), t.var(&base().w()));
    invalid(z(&[0, 2, 6]).conv1d_relu_masked_max(&w, None, 1, None));
    invalid(z(&[2, 0, 6]).conv1d_relu_masked_max(&z(&[3, 0, 3]), None, 1, None));
    invalid(x.conv1d_relu_masked_max(&z(&[0, 2, 3]), None, 1, None));
    invalid(x.conv1d_relu_masked_max(&z(&[3, 2, 0]), None, 1, None));
    // T = 0 は、padding で T_out が 1 以上になっても拒否する。
    let x0 = z(&[2, 2, 0]);
    let before = t.len();
    invalid(x0.conv1d_relu_masked_max(&w, None, 2, None));
    assert_eq!(t.len(), before);
}

#[test]
fn rejects_other_tape() {
    let cs = base();
    let (a, b) = (tape(), tape());
    let (x, w) = (a.var(&cs.x()), b.var(&cs.w()));
    assert!(matches!(
        x.conv1d_relu_masked_max(&w, None, 1, None),
        Err(AutodiffError::TapeMismatch)
    ));
    let w2 = a.var(&cs.w());
    let bias = b.var(&cs.b());
    assert!(matches!(
        x.conv1d_relu_masked_max(&w2, Some(&bias), 1, None),
        Err(AutodiffError::TapeMismatch)
    ));
}

fn loss_of<'t>(cs: &Case, tape: &'t Tape, grad: bool) -> Var<'t> {
    let mk = |t: Tensor<f32>| {
        if grad {
            tape.var(&t)
        } else {
            tape.var_no_grad(&t)
        }
    };
    let (x, w) = (mk(cs.x()), mk(cs.w()));
    let m = cs.mask();
    x.conv1d_relu_masked_max(&w, None, cs.pad, Some(&m))
        .unwrap()
        .sum(None)
        .unwrap()
}

#[test]
fn create_graph_is_rejected_for_fused_and_fallback() {
    for (fwd, n) in [
        (FusedFwdMode::Ok, 2),
        (FusedFwdMode::QueryFalse, 2),
        (FusedFwdMode::QueryFalse, 1),
    ] {
        let tape = Tape::new_with_ops(fused_pool_test_ops(fwd, FusedBwdMode::Ref));
        let child = Tape::new_with_ops(crate::test_support::test_ops());
        let cs = Case { n, ..base() };
        let loss = loss_of(&cs, &tape, true);
        let err = tape.backward_create_graph(&loss, &child).unwrap_err();
        assert!(
            matches!(&err, AutodiffError::Backward(m) if m.contains("conv1d_relu_masked_max")),
            "{fwd:?} n={n} {err:?}"
        );
        assert!(child.is_empty());
    }
}

/// 戻り値をそのまま起点にしても拒否する。
#[test]
fn create_graph_is_rejected_when_output_is_the_root() {
    let tape = tape();
    let child = Tape::new_with_ops(crate::test_support::test_ops());
    let x = tape.var(&Tensor::new(vec![1.0, 2.0, 3.0], &[1, 1, 3]).unwrap());
    let w = tape.var(&Tensor::new(vec![1.0], &[1, 1, 1]).unwrap());
    let y = x.conv1d_relu_masked_max(&w, None, 0, None).unwrap();
    let err = tape.backward_create_graph(&y, &child).unwrap_err();
    assert!(
        matches!(&err, AutodiffError::Backward(m) if m.contains("conv1d_relu_masked_max")),
        "{err:?}"
    );
}

#[test]
fn create_graph_is_not_rejected_without_grad_inputs() {
    for fwd in [FusedFwdMode::Ok, FusedFwdMode::QueryFalse] {
        let tape = Tape::new_with_ops(fused_pool_test_ops(fwd, FusedBwdMode::Ref));
        let child = Tape::new_with_ops(crate::test_support::test_ops());
        let loss = loss_of(&base(), &tape, false);
        let r = tape.backward_create_graph(&loss, &child);
        assert!(
            !matches!(r, Err(AutodiffError::Backward(ref m)) if m.contains("conv1d_relu_masked_max")),
            "{fwd:?} {r:?}"
        );
    }
}

#[test]
fn hidden_entry_create_graph_is_unchanged() {
    use crate::conv_pool_fused::__conv1d_relu_add_max;
    let cs = base();
    let tape = Tape::new_with_ops(fused_pool_test_ops(
        FusedFwdMode::QueryFalse,
        FusedBwdMode::Ref,
    ));
    let child = Tape::new_with_ops(crate::test_support::test_ops());
    let (x, w) = (tape.var(&cs.x()), tape.var(&cs.w()));
    let m = tape.var_no_grad(
        &Case {
            mask: false,
            ..cs.clone()
        }
        .additive(),
    );
    let loss = __conv1d_relu_add_max(&x, &w, None, &m, cs.pad)
        .unwrap()
        .sum(None)
        .unwrap();
    let r = tape.backward_create_graph(&loss, &child);
    assert!(r.is_ok(), "{:?}", r.err());
}
