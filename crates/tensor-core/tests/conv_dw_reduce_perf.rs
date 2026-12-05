//! conv の dw の N 軸縮約の計測（`#[ignore]`。`cargo test --release -p fandhe-ai-tensor-core
//! --test conv_dw_reduce_perf -- --ignored --nocapture`）。旧経路（複製＋`reduce_axes_to_target_f64`）と
//! 新核を C3 形で 5 回計測し中央値を出す。結果の bit 一致も検査する。

use fandhe_ai_tensor_core::grad_reduce_ref::{reduce_axes_to_target_f64, reduce_leading_axis_f64};
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[test]
#[ignore = "計測専用"]
fn c3_shape_old_vs_new() {
    let (n, cout_g) = (64usize, 128usize);
    for &(g, k) in &[(1usize, 3usize), (1, 7), (2, 3)] {
        let k_g = 64 * k;
        let inner = g * cout_g * k_g;
        let data: Vec<f32> = (0..n * inner).map(|i| ((i as f32) * 0.013).sin()).collect();
        let (mut old_t, mut new_t) = (vec![], vec![]);
        for _ in 0..5 {
            let t0 = Instant::now();
            let copy = data.to_vec();
            let old =
                reduce_axes_to_target_f64(&copy, &[n, g, cout_g, k_g], &[g, cout_g, k_g]).unwrap();
            old_t.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = Instant::now();
            let new = reduce_leading_axis_f64(&data, n, inner).unwrap();
            new_t.push(t1.elapsed().as_secs_f64() * 1e3);
            assert!(
                old.iter()
                    .zip(&new)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        println!(
            "G={g} k={k} numel={}: old(copy+reduce_axes) median {:.3} ms / new(leading_axis) median {:.3} ms",
            n * inner,
            median(old_t),
            median(new_t)
        );
    }
}
