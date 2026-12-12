//! 疎な逆伝播（`sparse_backward_with`）が参照核と dX・dW・db で `to_bits` 一致することを確かめる。
//! 特殊値・当たりの偏り・padding 両端・`need` の全組み合わせ・スレッド数・分割幅を交差する。

use fandhe_ai_backend_cpu::conv_pool_fused::sparse_backward_with;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolGrads, ConvPoolNeed, sparse_backward_ref};

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// 値の種類: 0 通常、1 特殊値入り（NaN・±∞・±0・非正規化数・大値）、2 ±0 と非正規化数のみ、3 NaN を除く 1。
fn values(len: usize, seed: u64, mode: usize) -> Vec<f32> {
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-40,
        -1e-40,
        3e38,
        -3e38,
        1e-20,
    ];
    let mut r = Rng(seed);
    (0..len)
        .map(|_| {
            let v = r.next();
            match mode {
                1 | 3
                    if v.is_multiple_of(5)
                        && !(mode == 3 && ((v / 5) as usize).is_multiple_of(special.len())) =>
                {
                    special[(v / 5) as usize % special.len()]
                }
                2 => [0.0, -0.0, 1e-40, -1e-40, 1e-30, -1e-30][v as usize % 6],
                _ => {
                    ((v % 2001) as f32 / 1000.0 - 1.0)
                        * if v.is_multiple_of(7) { 100.0 } else { 1.0 }
                }
            }
        })
        .collect()
}

/// arg の配置: 0 散らす（-1 を混ぜる）、1 全 lane が同じ t'、2 すべて -1、3 両端のみ、4 一部の t' に集中。
fn args(n: usize, o: usize, t_out: usize, kind: usize, seed: u64) -> Vec<i32> {
    let mut r = Rng(seed);
    (0..n * o)
        .map(|i| match kind {
            1 => (t_out / 2) as i32,
            2 => -1,
            3 => {
                if r.next().is_multiple_of(2) {
                    0
                } else {
                    (t_out - 1) as i32
                }
            }
            4 => (r.next() as usize % t_out.min(2)) as i32,
            _ => {
                if i % 4 == 3 {
                    -1
                } else {
                    (r.next() as usize % t_out) as i32
                }
            }
        })
        .collect()
}

fn bits(g: &ConvPoolGrads) -> [Option<Vec<u32>>; 3] {
    [&g.dx, &g.dw, &g.db].map(|t| {
        t.as_ref()
            .map(|t| t.as_slice().unwrap().iter().map(|v| v.to_bits()).collect())
    })
}

fn needs() -> Vec<ConvPoolNeed> {
    (0..8)
        .map(|m| ConvPoolNeed {
            dx: m & 1 != 0,
            dw: m & 2 != 0,
            db: m & 4 != 0,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn check(n: usize, c: usize, o: usize, t: usize, k: usize, pad: usize, mode: usize, kind: usize) {
    let t_out = t + 2 * pad + 1 - k;
    let seed = (n * 31 + c * 7 + o * 3 + t + k + pad) as u64;
    let x = Tensor::new(values(n * c * t, seed, mode), &[n, c, t]).unwrap();
    let w = Tensor::new(values(o * c * k, seed + 1, mode), &[o, c, k]).unwrap();
    let g = Tensor::new(values(n * o, seed + 2, mode), &[n, o]).unwrap();
    let arg = Tensor::new(args(n, o, t_out, kind, seed + 3), &[n, o]).unwrap();
    for need in needs() {
        let want = bits(&sparse_backward_ref(&x, &w, &arg, &g, pad, need).unwrap());
        for threads in [1, 4] {
            let p = pool(threads);
            for og in [1, 3, 4, 1000] {
                let got =
                    p.install(|| sparse_backward_with(&x, &w, &arg, &g, pad, need, og, 0).unwrap());
                assert_eq!(
                    bits(&got),
                    want,
                    "n={n} c={c} o={o} t={t} k={k} pad={pad} mode={mode} kind={kind} \
                     threads={threads} og={og} need={need:?}"
                );
            }
        }
    }
}

#[test]
fn matches_reference_across_values_and_hit_layouts() {
    for (n, c, o, t, k, pad) in [
        (2, 1, 1, 5, 3, 1),
        (3, 5, 6, 9, 5, 2),
        (4, 8, 7, 20, 7, 3),
        (5, 3, 9, 4, 3, 0),
        (2, 6, 4, 3, 7, 3),
        (3, 17, 5, 11, 3, 1),
        (2, 33, 4, 19, 5, 2),
    ] {
        for mode in 0..4 {
            for kind in 0..5 {
                check(n, c, o, t, k, pad, mode, kind);
            }
        }
    }
}

#[test]
fn matches_reference_on_c3_like_shapes() {
    for k in [3, 5, 7] {
        for kind in [0, 4] {
            check(8, 64, 32, 135, k, k / 2, 0, kind);
        }
    }
    check(8, 64, 32, 135, 5, 2, 1, 0);
    check(8, 64, 32, 135, 5, 2, 3, 0);
}

/// 当たりのない t' が足す +0.0 を省いても、全 lane が当たりなしの dX は +0.0 のまま（-0.0 にならない）。
#[test]
fn no_hit_columns_stay_positive_zero() {
    let (n, c, o, t, k) = (3, 4, 5, 8, 3);
    let x = Tensor::new(values(n * c * t, 1, 0), &[n, c, t]).unwrap();
    let w = Tensor::new(vec![-0.0f32; o * c * k], &[o, c, k]).unwrap();
    let g = Tensor::new(vec![-0.0f32; n * o], &[n, o]).unwrap();
    let need = ConvPoolNeed {
        dx: true,
        dw: true,
        db: true,
    };
    for kind in [0, 2] {
        let arg = Tensor::new(args(n, o, t, kind, 9), &[n, o]).unwrap();
        let want = bits(&sparse_backward_ref(&x, &w, &arg, &g, 1, need).unwrap());
        let got =
            pool(4).install(|| sparse_backward_with(&x, &w, &arg, &g, 1, need, 2, 0).unwrap());
        assert_eq!(bits(&got), want);
        let dx = got.dx.unwrap();
        assert!(dx.as_slice().unwrap().iter().all(|v| v.to_bits() == 0));
    }
}
