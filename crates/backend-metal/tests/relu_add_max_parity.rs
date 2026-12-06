//! `run_fused_then_max`（relu → broadcast 加算 → 軸 max。イシュー #4896）の Metal 実機検証。
//!
//! per-op（`relu`→`add`→`max` の個別呼び出し）と出力が bit 一致し、1 回の呼び出しで
//! `waitUntilCompleted` が 1 回だけであることを確かめる。診断カウンタはプロセス共有のため、
//! 全ケースを 1 つのテストで直列に回す。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-metal --release --test relu_add_max_parity -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use fandhe_ai_backend_metal::{__diagnostic_batch_counters_snapshot, MetalBackendOps};
use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, DType, FusedOpKind, FusionPlan, Tensor};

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
                _ => ((s % 20001) as f32 - 10000.0) / 1000.0,
            }
        })
        .collect()
}

fn plan(x_first: bool, mask_lhs: bool, out: &[usize]) -> FusionPlan {
    let x = if x_first { 0 } else { 1 };
    let (lhs, rhs) = if mask_lhs { (1 - x, 2) } else { (2, 1 - x) };
    FusionPlan::from_ops(
        vec![
            FusedOpKind::Input { leaf_index: 0 },
            FusedOpKind::Input { leaf_index: 1 },
            FusedOpKind::Relu { input: x },
            FusedOpKind::Add { lhs, rhs },
        ],
        out.to_vec(),
        DType::F32,
        2,
    )
    .unwrap()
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
fn run_fused_then_max_is_bit_identical_and_single_round_trip() {
    let ops = MetalBackendOps::new();
    // (x の shape, mask の shape, max 軸)。C3 形・端数・別 broadcast 軸・先頭欠落 rank を含む。
    let cases: [(&[usize], &[usize], usize); 6] = [
        (&[64, 128, 256], &[64, 1, 256], 2),
        (&[3, 5, 7], &[3, 1, 7], 2),
        (&[4, 6, 33], &[1, 6, 33], 2),
        (&[4, 6, 33], &[33], 1),
        (&[2, 9, 17], &[2, 9, 1], 1),
        (&[5, 4], &[4], 0),
    ];
    for (ci, (xs, ms, dim)) in cases.iter().enumerate() {
        let xn: usize = xs.iter().product();
        let mn: usize = ms.iter().product();
        let mut xd = data(xn, 11 + ci as u64);
        let mut md = data(mn, 77 + ci as u64);
        // lane 全体がパディング（-1e9）になる行を入れる。
        for v in md.iter_mut().step_by(5) {
            *v = -1.0e9;
        }
        // 先頭 lane は NaN を含まない通常値にする（NaN 伝播は他 lane で確認）。
        xd[0] = 0.5;
        let x = Tensor::new(xd, xs).unwrap();
        let mask = Tensor::new(md, ms).unwrap();
        for x_first in [true, false] {
            for mask_lhs in [true, false] {
                let p = plan(x_first, mask_lhs, xs);
                let leaves: Vec<&Tensor<f32>> = if x_first {
                    vec![&x, &mask]
                } else {
                    vec![&mask, &x]
                };
                let w0 = waits();
                let (y, m) = ops.run_fused_then_max(&p, &leaves, Some(*dim)).unwrap();
                let w1 = waits();
                assert_eq!(w1 - w0, 1, "case {ci}: 往復が 1 回でない");

                let r = ops.relu(&x).unwrap();
                let ey = if mask_lhs {
                    ops.add(&mask, &r).unwrap()
                } else {
                    ops.add(&r, &mask).unwrap()
                };
                let em = ops.max(&ey, Some(*dim)).unwrap();
                assert_eq!(bits(&y), bits(&ey), "case {ci} y");
                assert_eq!(bits(&m), bits(&em), "case {ci} max");
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機が必要"]
fn non_matching_shape_is_unsupported() {
    let ops = MetalBackendOps::new();
    let x = Tensor::new(vec![1.0; 12], &[3, 4]).unwrap();
    let mask = Tensor::new(vec![1.0; 12], &[3, 4]).unwrap();
    let p = plan(true, false, &[3, 4]);
    let r = ops.run_fused_then_max(&p, &[&x, &mask], Some(1));
    assert!(matches!(r, Err(BackendError::Unsupported(_))));
}
