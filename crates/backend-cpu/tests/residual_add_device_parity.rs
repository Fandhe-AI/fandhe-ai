//! `CpuBackendOps::residual_add_device_*` の受け入れ基準対応テスト（イシュー #4496。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 判定
//! - 値: 同じバックエンドの `BackendOps::add`（Tape の `Var::add`・勾配合流 `accumulate` が呼ぶ加算）と
//!   bit 一致（NaN のみクラス一致）。`Transposed` の operand は手で転置した行優先の参照と比べる。
//! - `_into` と確保版の結果が bit 一致する。
//! - rank・論理形・`out` の shape の不一致では `out` が一切変わらない（REQ-8・OWASP A03）。

use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

const RM: DeviceMatrixLayout = DeviceMatrixLayout::RowMajor;
const TR: DeviceMatrixLayout = DeviceMatrixLayout::Transposed;

fn dev(mem: &CpuMemory, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    mem.upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(mem: &CpuMemory, b: &DeviceBuffer<f32>) -> Vec<f32> {
    mem.download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
    }
}

fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

/// 同じバックエンドの `add`（Tape 経路が呼ぶ加算）による参照。
fn reference(a: &[f32], b: &[f32], m: usize, n: usize) -> Vec<f32> {
    let ops = CpuBackendOps::new();
    let ta = Tensor::new(a.to_vec(), &[m, n]).unwrap();
    let tb = Tensor::new(b.to_vec(), &[m, n]).unwrap();
    ops.add(&ta, &tb)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

#[test]
fn all_layout_combinations_match_backend_add_bitwise() {
    let mem = CpuMemory::new();
    let ops = CpuBackendOps::new();
    let token = DispatchFailureCell::new();
    for (m, n) in [(1usize, 1usize), (3, 5), (7, 4), (16, 33)] {
        let a = fill(1 + m as u64, m * n);
        let b = fill(100 + n as u64, m * n);
        let want = reference(&a, &b, m, n);
        for (la, lb) in [(RM, RM), (RM, TR), (TR, RM), (TR, TR)] {
            let a_store = if la == TR {
                transpose(&a, m, n)
            } else {
                a.clone()
            };
            let b_store = if lb == TR {
                transpose(&b, m, n)
            } else {
                b.clone()
            };
            let a_shape = if la == TR { [n, m] } else { [m, n] };
            let b_shape = if lb == TR { [n, m] } else { [m, n] };
            let da = dev(&mem, &a_store, &a_shape);
            let db = dev(&mem, &b_store, &b_shape);
            let got = ops
                .residual_add_device_tracked(view(&da), la, view(&db), lb, &token)
                .unwrap();
            assert_eq!(got.shape(), [m, n]);
            assert_bits(&read(&mem, &got), &want, &format!("{m}x{n} {la:?}/{lb:?}"));
            // `_into` は確保版と bit 一致し、事前内容を読まない。
            let mut out = dev(&mem, &vec![f32::NAN; m * n], &[m, n]);
            ops.residual_add_device_into_tracked(view(&da), la, view(&db), lb, &mut out, &token)
                .unwrap();
            assert_bits(&read(&mem, &out), &want, &format!("{m}x{n} into"));
        }
    }
    assert!(!token.is_set());
}

#[test]
fn special_values_follow_ieee_addition() {
    let mem = CpuMemory::new();
    let ops = CpuBackendOps::new();
    let token = DispatchFailureCell::new();
    let a = [
        -0.0f32,
        0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
    ];
    let b = [
        -0.0f32,
        -0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        1.0,
        f32::NAN,
    ];
    let da = dev(&mem, &a, &[2, 3]);
    let db = dev(&mem, &b, &[2, 3]);
    let got = ops
        .residual_add_device_tracked(view(&da), RM, view(&db), RM, &token)
        .unwrap();
    assert_bits(&read(&mem, &got), &reference(&a, &b, 2, 3), "special");
}

#[test]
fn shape_errors_are_rejected_before_any_write() {
    let mem = CpuMemory::new();
    let ops = CpuBackendOps::new();
    let token = DispatchFailureCell::new();
    let a = dev(&mem, &fill(1, 6), &[2, 3]);
    let b_bad = dev(&mem, &fill(2, 6), &[3, 2]);
    let r1 = dev(&mem, &fill(3, 6), &[6]);
    let b_ok = dev(&mem, &fill(4, 6), &[2, 3]);

    // 論理形の不一致（RowMajor [2,3] と RowMajor [3,2]）。Transposed なら [2,3] で一致する。
    assert!(matches!(
        ops.residual_add_device_tracked(view(&a), RM, view(&b_bad), RM, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(
        ops.residual_add_device_tracked(view(&a), RM, view(&b_bad), TR, &token)
            .is_ok()
    );
    // rank の不一致。
    assert!(matches!(
        ops.residual_add_device_tracked(view(&a), RM, view(&r1), RM, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    // `out` の shape 違い: 書き込み前に拒否し、内容は不変。
    let sentinel = fill(9, 6);
    let mut out_bad = dev(&mem, &sentinel, &[3, 2]);
    assert!(matches!(
        ops.residual_add_device_into_tracked(view(&a), RM, view(&b_ok), RM, &mut out_bad, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert_bits(&read(&mem, &out_bad), &sentinel, "out untouched");
    // 論理形の不一致のとき `out` も不変。
    let mut out = dev(&mem, &sentinel, &[2, 3]);
    assert!(
        ops.residual_add_device_into_tracked(view(&a), RM, view(&b_bad), RM, &mut out, &token)
            .is_err()
    );
    assert_bits(
        &read(&mem, &out),
        &sentinel,
        "out untouched (logical mismatch)",
    );
    assert!(!token.is_set());
}
