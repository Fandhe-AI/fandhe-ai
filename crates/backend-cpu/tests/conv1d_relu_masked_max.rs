//! `Var::conv1d_relu_masked_max` が CPU 実カーネルで通常の合成（conv1d → relu → add → max）と
//! 出力・dX・dW・db を `to_bits` で一致させ、融合できる形では実際に融合することを確かめる。

use fandhe_ai_autodiff::conv_pool_fused::__conv_pool_fused_stats_take;
use fandhe_ai_autodiff::{AutodiffError, Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::Tensor;

const TABLE: [f32; 9] = [0.0, 0.5, -0.5, 1.0, 2.0, -1.0, -0.0, 1.5, 0.25];

fn grid(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| TABLE[(i * 7 + i / 3 + seed * 5) % TABLE.len()])
        .collect()
}

#[derive(Clone, Debug)]
struct Case {
    n: usize,
    pad: usize,
    bias: bool,
    mask: bool,
    nan: bool,
}

const C: usize = 3;
const T: usize = 12;
const O: usize = 4;
const K: usize = 3;

impl Case {
    fn t_out(&self) -> usize {
        T + 2 * self.pad + 1 - K
    }
    fn valid(&self) -> Vec<bool> {
        let to = self.t_out();
        (0..self.n * to)
            .map(|i| i % to == 0 || !(i * 5).is_multiple_of(3))
            .collect()
    }
    fn x(&self) -> Tensor<f32> {
        let mut v = grid(self.n * C * T, 0);
        if self.nan {
            v[0] = f32::NAN;
        }
        Tensor::new(v, &[self.n, C, T]).unwrap()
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

fn cpu_tape() -> Tape {
    Tape::new_with_ops(Box::new(CpuBackendOps::new()))
}

fn run(cs: &Case, public: bool) -> Out {
    let tape = cpu_tape();
    let x = tape.var(&cs.x());
    let w = tape.var(&Tensor::new(grid(O * C * K, 1), &[O, C, K]).unwrap());
    let b = cs
        .bias
        .then(|| tape.var(&Tensor::new(grid(O, 2), &[O]).unwrap()));
    let to = cs.t_out();
    let y = if public {
        let m = cs
            .mask
            .then(|| Tensor::new(cs.valid(), &[cs.n, to]).unwrap());
        x.conv1d_relu_masked_max(&w, b.as_ref(), cs.pad, m.as_ref())
            .unwrap()
    } else {
        let add: Vec<f32> = if cs.mask {
            cs.valid()
                .iter()
                .map(|&v| if v { 0.0 } else { -1e9 })
                .collect()
        } else {
            vec![0.0; cs.n * to]
        };
        let m = tape.var_no_grad(&Tensor::new(add, &[cs.n, 1, to]).unwrap());
        x.conv1d(&w, b.as_ref(), 1, cs.pad, 1, 1)
            .unwrap()
            .relu()
            .add(&m)
            .unwrap()
            .max(Some(2))
            .unwrap()
    };
    let up = Tensor::new(
        (0..cs.n * O).map(|i| 1.0 + 0.37 * i as f32).collect(),
        &[cs.n, O],
    )
    .unwrap();
    let loss = y.mul(&tape.var_no_grad(&up)).unwrap().sum(None).unwrap();
    let g = tape.backward(&loss).unwrap();
    let get = |v: &Var<'_>| g.get(v).ok().flatten().map(bits);
    (
        bits(&y.to_tensor()),
        get(&x),
        get(&w),
        b.as_ref().and_then(get),
    )
}

#[test]
fn matches_composition_and_fuses_on_cpu() {
    for n in [1, 2, 5] {
        for pad in [0, 1, 2] {
            for bias in [false, true] {
                for mask in [false, true] {
                    for nan in [false, true] {
                        let cs = Case {
                            n,
                            pad,
                            bias,
                            mask,
                            nan,
                        };
                        let want = run(&cs, false);
                        let _ = __conv_pool_fused_stats_take();
                        let got = run(&cs, true);
                        let st = __conv_pool_fused_stats_take();
                        assert_eq!(got, want, "{cs:?}");
                        if n >= 2 && !nan {
                            assert_eq!(st.fwd_fused, 1, "融合されていない: {cs:?} {st:?}");
                            assert!(st.fwd_eager.is_empty(), "{cs:?} {st:?}");
                        } else {
                            assert_eq!(st.fwd_fused, 0, "{cs:?} {st:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn create_graph_is_rejected_on_cpu() {
    for n in [1, 3] {
        let cs = Case {
            n,
            pad: 1,
            bias: false,
            mask: true,
            nan: false,
        };
        let tape = cpu_tape();
        let child = cpu_tape();
        let x = tape.var(&cs.x());
        let w = tape.var(&Tensor::new(grid(O * C * K, 1), &[O, C, K]).unwrap());
        let m = Tensor::new(cs.valid(), &[n, cs.t_out()]).unwrap();
        let loss = x
            .conv1d_relu_masked_max(&w, None, 1, Some(&m))
            .unwrap()
            .sum(None)
            .unwrap();
        let err = tape.backward_create_graph(&loss, &child).unwrap_err();
        assert!(
            matches!(&err, AutodiffError::Backward(m) if m.contains("conv1d_relu_masked_max")),
            "n={n} {err:?}"
        );
    }
}
