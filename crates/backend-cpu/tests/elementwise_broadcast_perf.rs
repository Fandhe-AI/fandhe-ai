//! broadcast 加算の高速経路と汎用経路（小オペランドを broadcast view 化して強制）を比べる `#[ignore]` 計測器（#4867）。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test elementwise_broadcast_perf -- --ignored --nocapture`

use fandhe_ai_backend_cpu::add;
use fandhe_ai_tensor_core::Tensor;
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

#[test]
#[ignore = "計測器。--release --ignored で手動実行"]
fn broadcast_add_fast_vs_generic() {
    let (n, c, l) = (64usize, 128usize, 256usize);
    let x = Tensor::new(vec![0.5f32; n * c * l], &[n, c, 1, l]).unwrap();
    let bias = Tensor::new((0..c).map(|i| i as f32 * 0.01).collect(), &[1, c, 1, 1]).unwrap();
    let view = bias.broadcast_to(&[n, c, 1, l]).unwrap();
    let fast = median_ms(|| {
        std::hint::black_box(add(&x, &bias).unwrap());
    });
    // 小オペランドが非 contiguous view のため高速経路に入らず汎用経路になる。
    let generic = median_ms(|| {
        std::hint::black_box(add(&x, &view).unwrap());
    });
    println!("[N={n} C={c} L={l}] 高速経路 {fast:.3} ms / 汎用経路 {generic:.3} ms");
}
