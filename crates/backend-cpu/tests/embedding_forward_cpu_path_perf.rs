//! Embedding 順伝播の CPU 経路（旧: `gather`／新: `embedding_forward`）を測る `#[ignore]` 計測器（#4897）。
//! 形は C3 の V=257・D=64・N=16384。warmup 後 5 回の中央値を出力し、両経路の bit 一致も確かめる。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test embedding_forward_cpu_path_perf -- --ignored --nocapture`

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendOps, Tensor};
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
fn embedding_forward_cpu_path_timings() {
    let ops = CpuBackendOps::new();
    let (v, d, n) = (257usize, 64usize, 16384usize);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let ids: Vec<i32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % v as u64) as i32
        })
        .collect();
    let w = Tensor::new(
        (0..v * d).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect(),
        &[v, d],
    )
    .unwrap();
    let ids_t = Tensor::new(ids.clone(), &[n]).unwrap();
    let index_nd = Tensor::new(
        ids.iter()
            .flat_map(|&i| std::iter::repeat_n(i, d))
            .collect::<Vec<i32>>(),
        &[n, d],
    )
    .unwrap();
    let old = || ops.gather(&w, 0, &index_nd).unwrap();
    let new = || ops.embedding_forward(&w, &ids_t).unwrap();
    let (a, b) = (old(), new());
    let (ha, hb) = (a.host_slice(), b.host_slice());
    assert!(
        ha.iter()
            .zip(hb.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    let t_old = median_ms(|| {
        std::hint::black_box(old());
    });
    let t_new = median_ms(|| {
        std::hint::black_box(new());
    });
    println!("backend gather (old): {t_old:.3} ms / embedding_forward (new): {t_new:.3} ms");

    // Var レベル（index 展開の費用を含む）。
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let wv = tape.var(&w);
    let t_var = median_ms(|| {
        std::hint::black_box(wv.embedding(&ids_t, Some(0)).unwrap());
    });
    println!("Var::embedding (new, index 展開込み): {t_var:.3} ms");
}
