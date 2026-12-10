//! conv 逆伝播 dW・db の縮約の逐次版と並列版を比べる `#[ignore]` 計測器（#5050）。5 回計測の中央値。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test grad_reduce_par_perf -- --ignored --nocapture`

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::BackendOps;
use fandhe_ai_tensor_core::grad_reduce_ref as seq;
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
fn grad_reduce_seq_vs_par() {
    let ops = CpuBackendOps::new();
    let (n, cout, cin, t) = (64usize, 128usize, 64usize, 135usize);
    for k in [3usize, 5, 7] {
        let inner = cout * cin * k;
        let d = vec![0.25f32; n * inner];
        let s = median_ms(|| {
            std::hint::black_box(seq::reduce_leading_axis_f64(&d, n, inner).unwrap());
        });
        let p = median_ms(|| {
            std::hint::black_box(ops.reduce_leading_axis_f64(&d, n, inner).unwrap());
        });
        println!("dW k={k} inner={inner}: seq {s:.3} ms / par {p:.3} ms");
    }
    let d = vec![0.25f32; n * cout * t];
    let s = median_ms(|| {
        std::hint::black_box(seq::bias_grad_channels_f64(&d, n, cout, t).unwrap());
    });
    let p = median_ms(|| {
        std::hint::black_box(ops.bias_grad_channels_f64(&d, n, cout, t).unwrap());
    });
    println!("db n={n} c={cout} p={t}: seq {s:.3} ms / par {p:.3} ms");
}
