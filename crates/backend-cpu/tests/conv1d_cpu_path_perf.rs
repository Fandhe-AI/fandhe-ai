//! conv1d（H=1 の conv2d）の CPU 経路を段ごとに測る `#[ignore]` 計測器（#4825）。
//! 形は C3 モデルの conv1d（N=64・Cin=64・Cout=128・L=256）。各段 warmup 後 5 回の中央値を出力する。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test conv1d_cpu_path_perf -- --ignored --nocapture`

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor};
use std::time::Instant;

fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[2]
}

fn filled(shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(
        (0..n).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect(),
        shape,
    )
    .unwrap()
}

#[test]
#[ignore = "計測器。--release --ignored で手動実行"]
fn conv1d_cpu_path_stage_timings() {
    let ops = CpuBackendOps::new();
    let (n, cin, cout, l) = (64usize, 64usize, 128usize, 256usize);
    for k in [3usize, 5, 7] {
        let params = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
        let x = filled(&[n, cin, 1, l]);
        let w = filled(&[1, cout, cin * k]);
        let col = ops.im2col(&x, &params).unwrap();
        let g4 = filled(&[n, 1, cout, l]);
        let colt = col.transpose(2, 3).unwrap();
        let wt = w.transpose(1, 2).unwrap();
        let t_im2col = median_ms(|| drop(ops.im2col(&x, &params).unwrap()));
        let t_fwd = median_ms(|| drop(ops.gemm_batched(&w, &col).unwrap()));
        let t_dw = median_ms(|| drop(ops.gemm_batched_fp32_strict(&g4, &colt).unwrap()));
        let t_dcol = median_ms(|| drop(ops.gemm_batched_fp32_strict(&wt, &g4).unwrap()));
        let dcol = ops.gemm_batched_fp32_strict(&wt, &g4).unwrap();
        let t_col2im = median_ms(|| drop(ops.col2im(&dcol, x.shape(), &params).unwrap()));
        println!(
            "k={k} im2col={t_im2col:.2}ms fwd_gemm={t_fwd:.2}ms dw_gemm={t_dw:.2}ms dcol_gemm={t_dcol:.2}ms col2im={t_col2im:.2}ms total={:.2}ms",
            t_im2col + t_fwd + t_dw + t_dcol + t_col2im
        );
    }
}

/// 転置 view 入力（C3 の `emb.transpose(1, 2)` と同型）を、実体化してから im2col する場合と
/// strided のまま im2col する場合を比べる。
#[test]
#[ignore = "計測器。--release --ignored で手動実行"]
fn conv1d_cpu_path_strided_input_im2col() {
    let ops = CpuBackendOps::new();
    let (n, cin, l) = (64usize, 64usize, 256usize);
    let emb = filled(&[n, l, cin]);
    let view = emb
        .transpose(1, 2)
        .unwrap()
        .reshape_view(&[n, cin, 1, l])
        .unwrap();
    for k in [3usize, 5, 7] {
        let params = Conv2dParams::new([1, k], [1, 1], [0, k / 2], [1, 1], 1).unwrap();
        let t_copy = median_ms(|| drop(ops.im2col(&view.contiguous(), &params).unwrap()));
        let t_strided = median_ms(|| drop(ops.im2col(&view, &params).unwrap()));
        println!("k={k} contiguous+im2col={t_copy:.2}ms strided_im2col={t_strided:.2}ms");
    }
}
