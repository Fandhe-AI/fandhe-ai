//! conv 逆伝播 dX のスクラッチ融合と本番の合成経路（d_col 全体 → col2im）を比べる `#[ignore]` 計測器。
//! 形は C3（B=64・Cin=64・Cout=128・T=135・k=3/5/7・same padding）。2 回 warmup のあと 9 回、腕を交互に回して中央値を出す。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test conv_bwd_dx_fused_perf -- --ignored --nocapture`

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_cpu::conv_bwd_dx_fused::dx_fused;
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor};
use std::time::Instant;

const WARMUP: usize = 2;
const ROUNDS: usize = 9;

fn filled(shape: &[usize], seed: u64) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(
        (0..n)
            .map(|i| (((i as u64 * 31 + seed) % 97) as f32) * 0.01 - 0.5)
            .collect(),
        shape,
    )
    .unwrap()
}

/// 各腕を交互に `ROUNDS` 回測り、腕ごとの中央値（ms）を返す。
fn medians(arms: &mut [&mut dyn FnMut()]) -> Vec<f64> {
    for _ in 0..WARMUP {
        for a in arms.iter_mut() {
            a();
        }
    }
    let mut samples = vec![Vec::new(); arms.len()];
    for _ in 0..ROUNDS {
        for (i, a) in arms.iter_mut().enumerate() {
            let t = Instant::now();
            a();
            samples[i].push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    samples
        .into_iter()
        .map(|mut v| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[ROUNDS / 2]
        })
        .collect()
}

#[test]
#[ignore = "計測器。--release --ignored で手動実行"]
fn conv_bwd_dx_fused_vs_current() {
    let ops = CpuBackendOps::new();
    let (n, cin, cout, t) = (64usize, 64usize, 128usize, 135usize);
    for k in [3usize, 5, 7] {
        let params = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
        let x = filled(&[n, cin, 1, t], 1);
        let w = filled(&[cout, cin, 1, k], 2);
        let g4 = filled(&[n, 1, cout, t], 3);
        let w_mat_t = w
            .contiguous()
            .reshape(&[1, cout, cin * k])
            .unwrap()
            .transpose(1, 2)
            .unwrap();

        let dx_cur = || {
            let d_col = ops.gemm_batched_fp32_strict(&w_mat_t, &g4).unwrap();
            ops.col2im(&d_col, x.shape(), &params).unwrap()
        };
        let dx_new = || {
            dx_fused(&w, &g4, x.shape(), &params, false)
                .unwrap()
                .unwrap()
        };

        // 計測前に bit 一致を確かめる。
        let bits = |t: Tensor<f32>| -> Vec<u32> {
            t.contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .map(|f| f.to_bits())
                .collect()
        };
        assert_eq!(bits(dx_cur()), bits(dx_new()));

        // dX: 本番（d_col 全体 → col2im）／スクラッチ融合。
        let m = medians(
            &mut [&mut || drop(std::hint::black_box(dx_cur())), &mut || {
                drop(std::hint::black_box(dx_new()))
            }],
        );
        println!("k={k} dX: current {:.3} ms / fused {:.3} ms", m[0], m[1]);
    }
}
