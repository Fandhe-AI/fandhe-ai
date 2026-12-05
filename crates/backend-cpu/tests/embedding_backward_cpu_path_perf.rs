//! Embedding 逆伝播の CPU 経路（旧: zeros + scatter + 行 0 上書き／新: `embedding_backward`）を測る
//! `#[ignore]` 計測器（#4837）。形は C3 の V=257・D=64・N=16384・`padding_idx=Some(0)`。
//! warmup 後 5 回の中央値を出力し、両経路の bit 一致も確かめる。
//! 実行: `cargo test -p fandhe-ai-backend-cpu --release --test embedding_backward_cpu_path_perf -- --ignored --nocapture`

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{BackendOps, ScatterReduce, Tensor};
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
fn embedding_backward_cpu_path_timings() {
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
    let index = Tensor::new(
        ids.iter()
            .flat_map(|&i| std::iter::repeat_n(i, d))
            .collect::<Vec<i32>>(),
        &[n, d],
    )
    .unwrap();
    let g = Tensor::new(
        (0..n * d).map(|i| ((i % 97) as f32) * 0.01 - 0.5).collect(),
        &[n, d],
    )
    .unwrap();
    let old = || {
        let zeros = Tensor::<f32>::zeros(&[v, d]).unwrap();
        let s = ops
            .scatter(&zeros, 0, &index, &g, ScatterReduce::Add)
            .unwrap();
        let mut data = s.host_slice().into_owned();
        data[..d].fill(0.0);
        Tensor::new(data, &[v, d]).unwrap()
    };
    let new = || ops.embedding_backward(&index, &g, v, Some(0)).unwrap();
    let (a, b) = (old(), new());
    let (ha, hb) = (a.host_slice(), b.host_slice());
    assert!(
        ha.iter()
            .zip(hb.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    let t_old = median_ms(|| drop(old()));
    let t_new = median_ms(|| drop(new()));
    println!("embedding_backward V={v} D={d} N={n}: old={t_old:.2}ms new={t_new:.2}ms");
}
