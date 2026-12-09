//! `run_relu_masked_fill_max`（relu → masked_fill → 軸 max。イシュー #5009）の Metal 実機検証。
//!
//! per-op（`relu`→`masked_fill`→`max`）と出力が bit 一致し、1 回の呼び出しで
//! `waitUntilCompleted` が 1 回だけであることを確かめる。診断カウンタはプロセス共有のため、
//! 全ケースを 1 つのテストで直列に回す。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal --release --test relu_masked_fill_max_parity -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use fandhe_ai_backend_metal::{__diagnostic_batch_counters_snapshot, MetalBackendOps};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, Tensor};

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match i % 97 {
                0 => f32::NAN,
                1 => -0.0,
                2 => 0.0,
                3 => f32::NEG_INFINITY,
                4 => f32::INFINITY,
                _ => ((s % 20001) as f32 - 10000.0) / 1000.0,
            }
        })
        .collect()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .unwrap()
        .iter()
        .map(|f| f.to_bits())
        .collect()
}

fn waits() -> usize {
    __diagnostic_batch_counters_snapshot()
        .unwrap()
        .wait_until_completed
}

#[test]
#[ignore = "Metal 実機が必要"]
fn fuses_flag_is_true() {
    assert!(MetalBackendOps::new().fuses_relu_masked_fill_max());
}

#[test]
#[ignore = "Metal 実機が必要"]
fn run_relu_masked_fill_max_is_bit_identical_and_single_round_trip() {
    let ops = MetalBackendOps::new();
    // (x の shape, max 軸)。C3 形・端数・別軸・rank 2 を含む。
    let cases: [(&[usize], usize); 6] = [
        (&[64, 128, 256], 2),
        (&[3, 5, 7], 2),
        (&[4, 6, 33], 2),
        (&[4, 6, 33], 1),
        (&[4, 6, 33], 0),
        (&[5, 4], 0),
    ];
    for (ci, (xs, dim)) in cases.iter().enumerate() {
        let n: usize = xs.iter().product();
        let x = Tensor::new(data(n, 11 + ci as u64), xs).unwrap();
        // 値が 0/1 のマスク。[N,1,T] 形を stride 0 で広げた view と、全面が fill される行を含む。
        let dense: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        let mut masks = vec![Tensor::new(dense, xs).unwrap()];
        if xs.len() == 3 {
            let narrow = [xs[0], 1, xs[2]];
            let m: usize = narrow.iter().product();
            let base: Vec<f32> = (0..m).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
            masks.push(
                Tensor::new(base, &narrow)
                    .unwrap()
                    .broadcast_to(xs)
                    .unwrap(),
            );
        }
        masks.push(Tensor::new(vec![1.0; n], xs).unwrap());
        for (mi, mask) in masks.iter().enumerate() {
            for value in [-1.0e9f32, f32::NAN, f32::NEG_INFINITY] {
                let w0 = waits();
                let (y, m) = ops
                    .run_relu_masked_fill_max(&x, mask, value, Some(*dim))
                    .unwrap();
                assert_eq!(waits() - w0, 1, "case {ci}/{mi}: 往復が 1 回でない");

                let r = ops.relu(&x).unwrap();
                let ey = ops.masked_fill(&r, mask, value).unwrap();
                let em = ops.max(&ey, Some(*dim)).unwrap();
                assert_eq!(bits(&y), bits(&ey), "case {ci}/{mi} y value={value}");
                assert_eq!(bits(&m), bits(&em), "case {ci}/{mi} max value={value}");
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機が必要"]
fn rejects_unsupported_and_mismatched_inputs() {
    let ops = MetalBackendOps::new();
    let x = Tensor::new(vec![1.0; 12], &[3, 4]).unwrap();
    let mask = Tensor::new(vec![1.0; 12], &[3, 4]).unwrap();
    let r = ops.run_relu_masked_fill_max(&x, &mask, 0.0, None);
    assert!(matches!(r, Err(BackendError::Unsupported(_))));
    let r = ops.run_relu_masked_fill_max(&x, &mask, 0.0, Some(2));
    assert!(matches!(r, Err(BackendError::Unsupported(_))));
    let bad = Tensor::new(vec![1.0; 4], &[1, 4]).unwrap();
    let r = ops.run_relu_masked_fill_max(&x, &bad, 0.0, Some(1));
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));
    let xt = x.transpose(0, 1).unwrap();
    let mt = mask.transpose(0, 1).unwrap();
    let r = ops.run_relu_masked_fill_max(&xt, &mt, 0.0, Some(0));
    assert!(matches!(r, Err(BackendError::Unsupported(_))));
}
