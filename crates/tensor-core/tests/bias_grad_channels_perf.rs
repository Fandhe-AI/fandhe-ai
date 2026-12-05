//! conv の db 縮約の計測（`#[ignore]`。`cargo test --release -p fandhe-ai-tensor-core
//! --test bias_grad_channels_perf -- --ignored --nocapture`）。旧経路（転置コピー＋行縮約）と新核を
//! C3 形 `[64, 128, 256]` で 5 回計測し中央値を出す。結果の bit 一致も検査する。

use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::grad_reduce_ref::{bias_grad_channels_f64, bias_grad_rows_f64};
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[test]
#[ignore = "計測専用"]
fn c3_shape_old_vs_new() {
    let (n, c, p) = (64usize, 128usize, 256usize);
    let data: Vec<f32> = (0..n * c * p).map(|i| ((i as f32) * 0.013).sin()).collect();
    let g = Tensor::<f32>::new(data.clone(), &[n, c, 1, p]).unwrap();
    let (mut old_t, mut new_t) = (vec![], vec![]);
    for _ in 0..5 {
        let t0 = Instant::now();
        let rows = g
            .permute(&[0, 2, 3, 1])
            .unwrap()
            .contiguous()
            .reshape(&[n * p, c])
            .unwrap();
        let old = bias_grad_rows_f64(rows.as_slice().unwrap(), n * p, c).unwrap();
        old_t.push(t0.elapsed().as_secs_f64() * 1e3);
        let t1 = Instant::now();
        let new = bias_grad_channels_f64(&data, n, c, p).unwrap();
        new_t.push(t1.elapsed().as_secs_f64() * 1e3);
        assert!(
            old.iter()
                .zip(&new)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    println!(
        "old(permute+contiguous+rows) median {:.3} ms / new(channels) median {:.3} ms",
        median(old_t),
        median(new_t)
    );
}
