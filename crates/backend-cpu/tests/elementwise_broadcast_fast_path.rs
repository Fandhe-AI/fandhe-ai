//! broadcast 高速経路（`add`/`mul`）が素朴な `Tensor::get` 走査と bit 一致することを検査する。

use fandhe_ai_backend_cpu::{add, mul};
use fandhe_ai_tensor_core::{ShapeError, Tensor};

type Op = fn(&Tensor<f32>, &Tensor<f32>) -> Result<Tensor<f32>, ShapeError>;
type Scalar = fn(f32, f32) -> f32;

fn special(i: usize) -> f32 {
    match i % 11 {
        0 => -0.0,
        1 => 0.0,
        2 => f32::NAN,
        3 => f32::INFINITY,
        4 => f32::NEG_INFINITY,
        5 => f32::MAX,
        6 => f32::MIN_POSITIVE / 4.0,
        _ => ((i * 7919) % 1013) as f32 * 0.37 - 150.0,
    }
}

fn filled(shape: &[usize], special_vals: bool) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    let v = (0..n)
        .map(|i| {
            if special_vals {
                special(i * 3 + 1)
            } else {
                ((i * 31) % 97) as f32 * 0.01 - 0.4
            }
        })
        .collect();
    Tensor::new(v, shape).unwrap()
}

fn reference(a: &Tensor<f32>, b: &Tensor<f32>, out: &[usize], f: fn(f32, f32) -> f32) -> Vec<f32> {
    let ba = a.broadcast_to(out).unwrap();
    let bb = b.broadcast_to(out).unwrap();
    let n: usize = out.iter().product();
    let mut idx = vec![0usize; out.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(f(ba.get(&idx).unwrap(), bb.get(&idx).unwrap()));
        for ax in (0..out.len()).rev() {
            idx[ax] += 1;
            if idx[ax] < out[ax] {
                break;
            }
            idx[ax] = 0;
        }
    }
    v
}

fn same(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "i={i}: {g} vs {w}"
        );
    }
}

fn check(big: &[usize], small: &[usize], sp: bool) {
    let x = filled(big, sp);
    let s = filled(small, sp);
    let ops: [(Op, Scalar); 2] = [(add, |p, q| p + q), (mul, |p, q| p * q)];
    for (op, f) in ops {
        same(
            op(&x, &s).unwrap().as_slice().unwrap(),
            &reference(&x, &s, big, f),
        );
        same(
            op(&s, &x).unwrap().as_slice().unwrap(),
            &reference(&s, &x, big, f),
        );
    }
}

#[test]
fn channel_bias_shapes() {
    for l in [1usize, 15, 16, 17, 31, 33, 256] {
        for sp in [false, true] {
            check(&[3, 5, 1, l], &[1, 5, 1, 1], sp);
            check(&[2, 4, 3, l], &[1, 4, 1, 1], sp);
            check(&[4, l], &[1, l], sp);
            check(&[4, 3, l], &[l], sp);
            check(&[4, 3, l], &[3, 1], sp);
            check(&[2, 3, 4, l], &[3, 1, l], sp);
            check(&[l, 5], &[1], sp);
        }
    }
}

#[test]
fn parallel_threshold_edges() {
    check(&[64, 128, 1, 256], &[1, 128, 1, 1], true);
    check(&[127, 16, 16], &[16, 1], false);
    check(&[2047, 16], &[16], false);
    check(&[2048, 16], &[16], true);
    check(&[2049, 16], &[16], true);
}

#[test]
fn offset_small_operand() {
    let base = filled(&[8, 5], false);
    let small = base.narrow(0, 3, 1).unwrap().reshape(&[5, 1]).unwrap();
    let x = filled(&[3, 5, 40], true);
    let got = add(&x, &small).unwrap();
    same(
        got.as_slice().unwrap(),
        &reference(&x, &small, &[3, 5, 40], |p, q| p + q),
    );
}

#[test]
fn empty_and_unit_axes() {
    let x = Tensor::new(vec![], &[0, 4, 32]).unwrap();
    let s = filled(&[4, 1], false);
    assert_eq!(add(&x, &s).unwrap().shape(), &[0, 4, 32]);
    check(&[1, 1, 64], &[1, 1, 1], false);
}
