//! `CpuBackendOps::mean_seq_{forward,backward}_device_tracked` の受け入れ基準対応テスト
//! （イシュー #4499。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§17）。
//!
//! # 判定
//! - forward: CPU Tape の `Var::mean_dims(&[1], false)` の値と bit 一致（NaN のみクラス一致）。
//! - backward: Tape の逆伝播（`mean_dims` → `backward`）が入力へ返す勾配と bit 一致。
//! - 検査エラー（rank・0 長・view 不足・デバイス不一致）は型付きエラーで、panic しない（REQ-8・A03）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{BackendError, BackendOps, DispatchFailureCell, Tensor};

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

/// 相殺・NaN・inf・非 2 のべきの L を含む入力。
fn tricky_x(b: usize, l: usize, d: usize) -> Vec<f32> {
    let mut x = fill(5, b * l * d);
    if l >= 3 && d >= 2 {
        x[0] = 1e30;
        x[d] = 1.0;
        x[2 * d] = -1e30;
    }
    if b >= 2 && l >= 2 && d >= 3 {
        x[l * d + 1] = f32::NAN;
        x[l * d + d + 2] = f32::INFINITY;
    }
    x
}

/// Tape の `mean_dims(&[1], false)` の forward 値と、上流勾配 `g` を与えたときの入力勾配。
fn tape_mean(x: &[f32], g: &[f32], b: usize, l: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &[b, l, d]).unwrap());
    let m = xv.mean_dims(&[1], false).unwrap();
    let fwd = m.to_tensor().contiguous().as_slice().unwrap().to_vec();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &[b, d]).unwrap());
    let loss = m.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads
        .get(&xv)
        .unwrap()
        .map(|t| t.contiguous().as_slice().unwrap().to_vec())
        .unwrap();
    (fwd, dx)
}

const SHAPES: [(usize, usize, usize); 7] = [
    (1, 1, 1),
    (1, 5, 4),
    (2, 3, 7),
    (3, 7, 5),
    (4, 8, 16),
    (2, 33, 9),
    (1, 130, 3),
];

#[test]
fn forward_and_backward_match_tape_bit_exact() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for &(b, l, d) in &SHAPES {
        let x = tricky_x(b, l, d);
        let g = fill(9, b * d);
        let (tape_fwd, tape_dx) = tape_mean(&x, &g, b, l, d);
        let xd = dev(&mem, &x, &[b, l, d]);
        let out = ops
            .mean_seq_forward_device_tracked(view(&xd), &token)
            .unwrap();
        assert_eq!(out.shape(), [b, d]);
        assert_bits(
            &read(&mem, &out),
            &tape_fwd,
            &format!("forward {b}x{l}x{d}"),
        );
        let gd = dev(&mem, &g, &[b, d]);
        let dx = ops
            .mean_seq_backward_device_tracked(view(&gd), l, &token)
            .unwrap();
        assert_eq!(dx.shape(), [b, l, d]);
        assert_bits(&read(&mem, &dx), &tape_dx, &format!("backward {b}x{l}x{d}"));
    }
    assert!(!token.is_set());
}

#[test]
fn backward_propagates_nan_and_inf_upstream() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let (b, l, d) = (2, 3, 2);
    let g = [f32::NAN, f32::INFINITY, -1.0, 0.0];
    let x = fill(3, b * l * d);
    let (_, tape_dx) = tape_mean(&x, &g, b, l, d);
    let gd = dev(&mem, &g, &[b, d]);
    let dx = ops
        .mean_seq_backward_device_tracked(view(&gd), l, &token)
        .unwrap();
    assert_bits(&read(&mem, &dx), &tape_dx, "backward nan/inf");
}

#[test]
fn invalid_inputs_are_typed_errors() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    // rank 違い。
    let r2 = dev(&mem, &[1.0, 2.0], &[1, 2]);
    assert!(matches!(
        ops.mean_seq_forward_device_tracked(view(&r2), &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    let r3 = dev(&mem, &[1.0, 2.0], &[1, 1, 2]);
    assert!(matches!(
        ops.mean_seq_backward_device_tracked(view(&r3), 1, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 0 長（forward の L・D、backward の seq_len）。
    let zl = dev(&mem, &[], &[2, 0, 3]);
    assert!(matches!(
        ops.mean_seq_forward_device_tracked(view(&zl), &token),
        Err(BackendError::InvalidArgument(_))
    ));
    let g = dev(&mem, &[1.0, 2.0], &[1, 2]);
    assert!(matches!(
        ops.mean_seq_backward_device_tracked(view(&g), 0, &token),
        Err(BackendError::InvalidArgument(_))
    ));
    // 要素数のオーバーフロー（実体は持たない view を作れないので backward の seq_len で確かめる）。
    assert!(matches!(
        ops.mean_seq_backward_device_tracked(view(&g), usize::MAX, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    // view が論理形より小さい（バッファは 4 要素・論理形は 2x3x2）。
    let small = dev(&mem, &[0.0; 4], &[4]);
    let v = DeviceBufferView::new(&small, 0, &[2, 3, 2]);
    if let Ok(v) = v {
        assert!(ops.mean_seq_forward_device_tracked(v, &token).is_err());
    }
}
