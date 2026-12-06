//! Metal の `run_fused_then_max`（`relu → マスク加算 → 時間軸 max`。イシュー #4896）を
//! `Var` 経由で通した出力・x の勾配が、Add を先に実体化した従来経路と bit 一致することを固定する。
//! CPU テープとは REQ-2 統一複合判定で突合する（参考）。
//!
//! ```sh
//! cargo test -p fandhe-ai --release --test metal_relu_mask_max_fused_real_device -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use fandhe_ai::{Device, Tensor};

const N: usize = 8;
const C: usize = 16;
const T: usize = 33;
const PAD_NEG: f32 = -1.0e9;

fn fixture() -> (Tensor<f32>, Tensor<f32>) {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % 20001) as f32 - 10000.0) / 1000.0
    };
    let x: Vec<f32> = (0..N * C * T).map(|_| next()).collect();
    let mut mask = vec![0.0f32; N * T];
    for n in 0..N {
        for t in (T - n.min(T - 1))..T {
            mask[n * T + t] = PAD_NEG;
        }
    }
    (
        Tensor::new(x, &[N, C, T]).unwrap(),
        Tensor::new(mask, &[N, 1, T]).unwrap(),
    )
}

/// `materialize_first` が真なら Add を先に実体化して従来経路を通す。
fn run(device: Device, materialize_first: bool) -> (Vec<f32>, Vec<f32>) {
    let (x, mask) = fixture();
    let tape = fandhe_ai::tape_for(device).unwrap();
    let xv = tape.var(&x);
    let mv = tape.var(&mask);
    let y = xv.relu().add(&mv).unwrap();
    if materialize_first {
        let _ = y.to_tensor();
    }
    let m = y.max(Some(2)).unwrap();
    let loss = m.sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let gx = grads.get(&xv).unwrap().unwrap().contiguous();
    (
        m.to_tensor().contiguous().as_slice().unwrap().to_vec(),
        gx.as_slice().unwrap().to_vec(),
    )
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn fused_relu_mask_max_matches_materialized_path_bit_exact_metal() {
    let (m_fused, g_fused) = run(Device::Metal, false);
    let (m_base, g_base) = run(Device::Metal, true);
    assert_eq!(bits(&m_fused), bits(&m_base), "max 出力");
    assert_eq!(bits(&g_fused), bits(&g_base), "x の勾配");

    // 参考: CPU との REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）。
    let (m_cpu, g_cpu) = run(Device::Cpu, false);
    for (a, b) in m_fused.iter().zip(&m_cpu).chain(g_fused.iter().zip(&g_cpu)) {
        let diff = (a - b).abs();
        assert!(
            diff < 1e-5 || diff <= 1e-3 * b.abs(),
            "CPU と不一致: {a} vs {b}"
        );
    }
}
