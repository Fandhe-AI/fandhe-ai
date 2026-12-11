//! conv 逆伝播 dX の融合経路（`conv_bwd_dx_fused`）が、本番の合成経路
//! （`gemm_batched_fp32_strict` → col2im）と bit 一致することを確かめる。
//! 比較は `to_bits` の完全一致（NaN・±inf・-0.0・打ち消し値を含む）。db は両経路で同じ関数を使うため比較に含めるだけ。

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::conv_bwd_dx_fused::dx_fused;
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor, conv_out_len};

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    cin: usize,
    cout: usize,
    hw: [usize; 2],
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
}

/// 値の生成方式。`Wild` は振幅差と相殺列、`Special` は NaN・±inf・-0.0 を混ぜる。
#[derive(Clone, Copy, PartialEq)]
enum Fill {
    Plain,
    Wild,
    Special,
}

fn fill(seed: u64, n: usize, mode: Fill) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            match mode {
                Fill::Plain => v,
                Fill::Wild | Fill::Special => {
                    let v = if s & 3 == 0 { v * 4096.0 } else { v };
                    let cancel = [16_777_216.0f32, 1.0, -16_777_216.0, -0.5];
                    let v = if i % 11 == 0 { cancel[(i / 11) % 4] } else { v };
                    if mode == Fill::Special {
                        match i % 53 {
                            0 => f32::INFINITY,
                            7 => f32::NEG_INFINITY,
                            13 => f32::NAN,
                            21 => -0.0,
                            _ => v,
                        }
                    } else {
                        v
                    }
                }
            }
        })
        .collect()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn run_case(c: Case, mode: Fill, seed: u64) {
    let ops = CpuBackendOps::new();
    let params = Conv2dParams::new(c.k, c.stride, c.pad, c.dil, c.groups).unwrap();
    let h_out = conv_out_len(c.hw[0], c.k[0], c.stride[0], c.pad[0], c.dil[0]).unwrap();
    let w_out = conv_out_len(c.hw[1], c.k[1], c.stride[1], c.pad[1], c.dil[1]).unwrap();
    let p = h_out * w_out;
    let (cin_g, cout_g) = (c.cin / c.groups, c.cout / c.groups);
    let k_g = cin_g * c.k[0] * c.k[1];
    let x_shape = [c.n, c.cin, c.hw[0], c.hw[1]];
    let w_shape = [c.cout, cin_g, c.k[0], c.k[1]];
    let numel = |s: &[usize]| s.iter().product::<usize>();
    let w = Tensor::new(fill(seed + 1, numel(&w_shape), mode), &w_shape).unwrap();
    let g = fill(seed + 2, c.n * c.cout * p, mode);
    let g4 = Tensor::new(g, &[c.n, c.groups, cout_g, p]).unwrap();

    // dX: 本番の合成。
    let w_mat = w
        .contiguous()
        .reshape(&[c.groups, cout_g, k_g])
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let d_col = ops.gemm_batched_fp32_strict(&w_mat, &g4).unwrap();
    let dx_ref = ops.col2im(&d_col, &x_shape, &params).unwrap();
    let dx = dx_fused(&w, &g4, &x_shape, &params, false)
        .unwrap()
        .expect("dX 融合経路が適用される形");
    assert_eq!(bits(&dx), bits(&dx_ref), "dX が不一致");
}

fn conv1d(n: usize, cin: usize, cout: usize, t: usize, k: usize) -> Case {
    Case {
        n,
        cin,
        cout,
        hw: [1, t],
        k: [1, k],
        stride: [1, 1],
        pad: [0, k / 2],
        dil: [1, 1],
        groups: 1,
    }
}

const MODES: [Fill; 3] = [Fill::Plain, Fill::Wild, Fill::Special];

/// C3 と同じ T=135・same padding・k=3/5/7（チャネルは縮小）。B=53 は端のあるバッチ数。
#[test]
fn c3_like_conv1d_bit_exact() {
    for (i, mode) in MODES.into_iter().enumerate() {
        for k in [3usize, 5, 7] {
            for n in [64usize, 53] {
                run_case(
                    conv1d(n, 16, 24, 135, k),
                    mode,
                    100 + i as u64 * 10 + k as u64,
                );
            }
        }
    }
}

/// MR・NR・kc の端、m==1、K_g==1、padding が入力より大きい、stride・dilation・groups・2D 窓。
#[test]
fn edge_shapes_bit_exact() {
    let cases = [
        conv1d(3, 5, 1, 17, 3),
        conv1d(2, 1, 7, 9, 1),
        conv1d(2, 3, 5, 1, 3),
        conv1d(2, 7, 13, 300, 5),
        Case {
            n: 3,
            cin: 4,
            cout: 6,
            hw: [1, 11],
            k: [1, 3],
            stride: [1, 2],
            pad: [0, 4],
            dil: [1, 2],
            groups: 2,
        },
        Case {
            n: 4,
            cin: 6,
            cout: 9,
            hw: [7, 5],
            k: [3, 3],
            stride: [2, 1],
            pad: [1, 2],
            dil: [1, 1],
            groups: 3,
        },
        Case {
            n: 2,
            cin: 3,
            cout: 4,
            hw: [6, 6],
            k: [2, 3],
            stride: [1, 1],
            pad: [2, 1],
            dil: [2, 1],
            groups: 1,
        },
    ];
    for (i, c) in cases.into_iter().enumerate() {
        for mode in MODES {
            run_case(c, mode, 500 + i as u64);
        }
    }
}

/// スレッド数に依らず同じ bit になる。
#[test]
fn thread_count_independent() {
    for threads in [1usize, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            run_case(conv1d(13, 16, 24, 135, 5), Fill::Wild, 900);
        });
    }
}
