// SME が選ばれる形で、従来経路（PerGemmParallel）とバッチ並列の出力が一致することを確かめる（イシュー #4919）。
// SME 非搭載機（x86・GB10）では両経路が同じカーネルになり必ず通るため、SME 対 NEON の一致の根拠にはならない。
// 根拠にするのは SME 実機（Apple M4）の実行結果で、`SMEBITEXACT ... sme_selected=true` 行で確認する。
use bench_harness::rng::Xorshift64Star;
use fandhe_ai_tensor_core::Tensor;

use super::*;

/// 特殊値（±0.0・非正規化数・大値・±inf・NaN）を周期的に差し込んだ入力。
fn values(len: usize, seed: u64, special: bool, with_nan: bool) -> Vec<f32> {
    let mut v = Xorshift64Star::new(seed).fill_vec(len);
    if special {
        let mut sp = vec![
            0.0,
            -0.0,
            1e-40,
            -1e-40,
            1e30,
            -1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        if with_nan {
            sp.push(f32::NAN);
        }
        for (i, x) in v.iter_mut().enumerate() {
            if i % 97 == 13 {
                *x = sp[(i / 97) % sp.len()];
            }
        }
    }
    v
}

fn run(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    batch: usize,
    (m, k, n): (usize, usize, usize),
    s: BatchGemmStrategy,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * m * n];
    gemm_batched_into_with_strategy(a, b, &[batch], (m, k, n), &mut out, Some(s)).unwrap();
    out
}

/// NaN 以外は bit 一致、NaN は両側 NaN（payload は比べない。SME 文書 R3(b)）。
fn assert_same(x: &[f32], y: &[f32], what: &str) {
    assert_eq!(x.len(), y.len());
    for (i, (p, q)) in x.iter().zip(y).enumerate() {
        if p.is_nan() || q.is_nan() {
            assert!(p.is_nan() && q.is_nan(), "{what} [{i}] NaN クラス不一致");
        } else {
            assert_eq!(p.to_bits(), q.to_bits(), "{what} [{i}] {p} vs {q}");
        }
    }
}

#[test]
fn sme_shapes_batch_parallel_matches_per_gemm() {
    let batch = 3usize;
    for (m, k, n) in [
        (256, 64, 256),
        (320, 128, 256),
        (448, 128, 256),
        (256, 256, 256),
    ] {
        let sme = crate::gemm_blis::production_sme_selected(m, n, k);
        println!("SMEBITEXACT m={m} k={k} n={n} sme_selected={sme}");
        for (ta, tb) in [(false, false), (true, false), (false, true)] {
            for (seed, special, nan) in [
                (1u64, false, false),
                (2, false, false),
                (3, false, false),
                (4, true, false),
                (5, true, true),
            ] {
                let a = if ta {
                    let t = Tensor::new(values(batch * k * m, seed, special, nan), &[batch, k, m]);
                    t.unwrap().transpose(1, 2).unwrap()
                } else {
                    Tensor::new(values(batch * m * k, seed, special, nan), &[batch, m, k]).unwrap()
                };
                let b = if tb {
                    let t = Tensor::new(
                        values(batch * n * k, seed + 100, special, nan),
                        &[batch, n, k],
                    );
                    t.unwrap().transpose(1, 2).unwrap()
                } else {
                    Tensor::new(
                        values(batch * k * n, seed + 100, special, nan),
                        &[batch, k, n],
                    )
                    .unwrap()
                };
                let x = run(&a, &b, batch, (m, k, n), BatchGemmStrategy::PerGemmParallel);
                let y = run(&a, &b, batch, (m, k, n), BatchGemmStrategy::BatchParallel);
                assert_same(
                    &x,
                    &y,
                    &format!("m={m} k={k} n={n} ta={ta} tb={tb} seed={seed}"),
                );
            }
        }
    }
}
