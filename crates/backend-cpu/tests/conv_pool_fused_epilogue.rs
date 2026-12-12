//! 融合順伝播の窓詰め（`pack_window`）と後段の「全 z < m なら push を省く」経路が、
//! eager 合成と `to_bits` 一致（pooled・arg・dense_bwd）することを確かめる。
//! 同点・±0・NaN・±∞ の位置、padding の両端、全位置が詰め物の行を網羅する。

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::conv_pool_fused::{
    OnePassKernel, forward, forward_composed, forward_one_pass_with,
};
use fandhe_ai_tensor_core::Tensor;

const PAD: f32 = -1.0e9;

struct Cfg {
    n: usize,
    c: usize,
    o: usize,
    t: usize,
    k: usize,
    pad: usize,
    bias: bool,
    mask_o: usize,
    /// x の先頭チャネルへ入れる特殊値と時間位置（n=0 の行）。
    special: Vec<(usize, f32)>,
    /// mask の種別: 0 全 0、1 後ろ側 pad、2 全位置 pad、3 ±0 混在。
    mask_kind: usize,
    /// 0: 同点の多い格子、1: 一定値（全位置が同点）。
    grid: usize,
}

fn lcg(i: usize, seed: usize) -> usize {
    (i.wrapping_mul(2654435761).wrapping_add(seed * 40503)) >> 7
}

fn build(cf: &Cfg) -> (Tensor<f32>, Tensor<f32>, Option<Tensor<f32>>, Tensor<f32>) {
    let tb = [0.0f32, 0.5, -0.5, 1.0, -0.0, 0.25];
    let val = |i: usize, seed: usize| {
        if cf.grid == 1 {
            0.5
        } else {
            tb[lcg(i, seed) % tb.len()]
        }
    };
    let mut x: Vec<f32> = (0..cf.n * cf.c * cf.t).map(|i| val(i, 1)).collect();
    for &(pos, v) in &cf.special {
        x[pos] = v;
    }
    let w: Vec<f32> = (0..cf.o * cf.c * cf.k).map(|i| val(i, 2)).collect();
    let b: Vec<f32> = (0..cf.o).map(|i| val(i, 3)).collect();
    let to = cf.t + 2 * cf.pad + 1 - cf.k;
    let mut m = vec![0f32; cf.n * cf.mask_o * to];
    for (i, e) in m.iter_mut().enumerate() {
        let col = i % to;
        *e = match cf.mask_kind {
            1 if col >= to - to / 3 => PAD,
            2 => PAD,
            3 => [0.0, -0.0][lcg(i, 4) % 2],
            _ => 0.0,
        };
    }
    (
        Tensor::new(x, &[cf.n, cf.c, cf.t]).unwrap(),
        Tensor::new(w, &[cf.o, cf.c, cf.k]).unwrap(),
        cf.bias.then(|| Tensor::new(b, &[cf.o]).unwrap()),
        Tensor::new(m, &[cf.n, cf.mask_o, to]).unwrap(),
    )
}

fn fb(r: &fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward) -> (Vec<u32>, Vec<i32>, bool) {
    (
        r.pooled.host_slice().iter().map(|v| v.to_bits()).collect(),
        r.arg.host_slice().to_vec(),
        r.dense_bwd,
    )
}

fn kernels() -> Vec<OnePassKernel> {
    let mut v = vec![OnePassKernel::Auto, OnePassKernel::Scalar];
    #[cfg(target_arch = "x86_64")]
    v.push(OnePassKernel::Avx2);
    #[cfg(all(target_arch = "x86_64", avx512_stable))]
    v.push(OnePassKernel::Avx512);
    #[cfg(target_arch = "aarch64")]
    v.push(OnePassKernel::Neon);
    v
}

fn check(cf: &Cfg, kcs: &[usize]) {
    let ops = CpuBackendOps::new();
    let (x, w, b, m) = build(cf);
    let want = fb(&forward_composed(&ops, &x, &w, b.as_ref(), &m, cf.pad).unwrap());
    let prod = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fb(&forward(&ops, &x, &w, b.as_ref(), &m, cf.pad).unwrap()))
    };
    assert_eq!(prod(1), want, "forward 1 thread");
    assert_eq!(prod(4), want, "forward 4 threads");
    for kern in kernels() {
        for &kc in kcs {
            let Some(r) = forward_one_pass_with(&x, &w, b.as_ref(), &m, cf.pad, kern, kc).unwrap()
            else {
                continue;
            };
            assert_eq!(
                fb(&r),
                want,
                "{kern:?} kc={kc} t={} k={} pad={}",
                cf.t,
                cf.k,
                cf.pad
            );
        }
    }
}

fn base(c: usize, k: usize, pad: usize) -> Cfg {
    Cfg {
        n: 3,
        c,
        o: 9,
        t: 100,
        k,
        pad,
        bias: true,
        mask_o: 1,
        special: vec![],
        mask_kind: 0,
        grid: 0,
    }
}

/// 特殊値を入れる時間位置（タイルの先頭・途中・末尾・境界の前後・最終）。
const POS: [usize; 12] = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 99];

#[test]
fn special_values_at_tile_edges_match_composed() {
    let sp = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    for &v in &sp {
        for &p in &POS {
            for (k, pad) in [(3, 1), (5, 2), (7, 3), (3, 0)] {
                for bias in [true, false] {
                    for mask_o in [1, 9] {
                        let mut cf = base(2, k, pad);
                        cf.bias = bias;
                        cf.mask_o = mask_o;
                        cf.special = vec![(p, v), (cf.t + (p + 5) % cf.t, v)];
                        check(&cf, &[3, 256]);
                    }
                }
            }
        }
    }
}

#[test]
fn ties_across_tiles_and_signed_zeros_match_composed() {
    for grid in [0, 1] {
        for mask_kind in [0, 1, 3] {
            for (k, pad) in [(3, 1), (5, 2), (7, 3), (5, 0), (7, 6)] {
                for mask_o in [1, 9] {
                    let mut cf = base(3, k, pad);
                    cf.grid = grid;
                    cf.mask_kind = mask_kind;
                    cf.mask_o = mask_o;
                    check(&cf, &[2, 256]);
                }
            }
        }
    }
}

#[test]
fn all_padding_rows_match_composed() {
    for bias in [true, false] {
        for mask_o in [1, 9] {
            let mut cf = base(2, 5, 2);
            cf.mask_kind = 2;
            cf.bias = bias;
            cf.mask_o = mask_o;
            check(&cf, &[256]);
        }
    }
}

#[test]
fn padding_wider_than_input_matches_composed() {
    for (t, k, pad) in [(1, 3, 1), (2, 5, 4), (3, 7, 6), (5, 3, 8)] {
        let mut cf = base(2, k, pad);
        cf.t = t;
        check(&cf, &[2, 256]);
    }
}

#[test]
fn long_k_splits_match_composed() {
    for (c, k, pad) in [(64, 5, 2), (64, 7, 3)] {
        for mask_o in [1, 9] {
            let mut cf = base(c, k, pad);
            cf.n = 2;
            cf.mask_o = mask_o;
            cf.special = vec![(3, f32::NAN), (70, f32::INFINITY), (99, f32::NEG_INFINITY)];
            check(&cf, &[256, 100, c * k]);
            cf.special.clear();
            check(&cf, &[256]);
        }
    }
}
