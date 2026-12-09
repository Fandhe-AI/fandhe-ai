//! Metal で conv 逆伝播 3 本の読み戻しを遅らせた走査（`backward_run` の保留・一括読み戻し）が、
//! 遅らせない従来の走査と全 Var の勾配で bit 一致することを固定する（イシュー #5006）。
//! CPU テープとは REQ-2 統一複合判定で突合する（参考）。
//!
//! ```sh
//! cargo test -p fandhe-ai --release --test metal_conv_backward_defer_real_device -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use fandhe_ai::{Device, Tensor};
use fandhe_ai_autodiff::conv_backward_resident::__conv_backward_defer_scope;

const N: usize = 4;
const L: usize = 24;
const E: usize = 8;
const COUT: usize = 6;
const KS: [usize; 3] = [3, 5, 7];

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 20001) as f32 - 10000.0) / 5000.0
        })
        .collect()
}

fn t(seed: u64, dims: &[usize]) -> Tensor<f32> {
    Tensor::new(fill(seed, dims.iter().product()), dims).unwrap()
}

/// 全葉・中間 Var の勾配（f32 値）を返す。`defer` が偽なら従来どおり conv ごとに読み戻す。
fn run(device: Device, defer: bool) -> Vec<Vec<f32>> {
    let tape = fandhe_ai::tape_for(device).unwrap();
    let emb = tape.var(&t(1, &[N, L, E]));
    let ws: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(10 + k as u64, &[COUT, E, k])))
        .collect();
    let bs: Vec<_> = KS
        .iter()
        .map(|&k| tape.var(&t(20 + k as u64, &[COUT])))
        .collect();
    let x = emb.transpose(1, 2).unwrap();
    let mut acc: Option<fandhe_ai::Var<'_>> = None;
    for (i, &k) in KS.iter().enumerate() {
        let y = x.conv1d(&ws[i], Some(&bs[i]), 1, k / 2, 1, 1).unwrap();
        let m = y.relu().max(Some(2)).unwrap();
        let s = m.sum(None).unwrap();
        acc = Some(match acc {
            Some(a) => a.add(&s).unwrap(),
            None => s,
        });
    }
    let loss = acc.unwrap();
    let _guard = __conv_backward_defer_scope(defer);
    let grads = tape.backward(&loss).unwrap();
    let mut vars = vec![emb, x];
    vars.extend(ws.iter().copied());
    vars.extend(bs.iter().copied());
    vars.iter()
        .map(|v| {
            grads
                .get(v)
                .unwrap()
                .unwrap()
                .contiguous()
                .as_slice()
                .unwrap()
                .to_vec()
        })
        .collect()
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|g| g.iter().map(|f| f.to_bits()).collect())
        .collect()
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn deferred_conv_backward_matches_immediate_bit_exact_metal() {
    let deferred = run(Device::Metal, true);
    let immediate = run(Device::Metal, false);
    assert_eq!(bits(&deferred), bits(&immediate), "全 Var の勾配");

    // 参考: CPU との REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）。
    let cpu = run(Device::Cpu, true);
    for (i, (m, c)) in deferred.iter().zip(&cpu).enumerate() {
        fandhe_ai_backend_cpu::assert_parity(&format!("勾配 #{i} vs CPU"), m, c);
    }
}
