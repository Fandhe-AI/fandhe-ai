//! 常駐チェーンの CrossEntropy 4 フックが ROCm で既定の `Unsupported` を返す契約（イシュー #4366）。
//!
//! 役割: `RocmBackendOps` は `memory_ops()` を持たず常駐経路へ到達しないため、CE の常駐部品は
//! 実装しない（`docs/compat-gpu-fit-entry-decision.md` §10）。公開経路だけで、HIP に触れず
//! （`DeviceUnavailable` ではなく）型付きの `Unsupported` が確定すること、ホスト実行へ黙って
//! 変わる退行がないことを固定する。ROCm の有無に依存しない。ROCm の CE の parity は未実測。

use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_rocm::{GfxTarget, RocmBackendOps};
use fandhe_ai_tensor_core::{BackendError, BackendOps, DeviceBuffer, DispatchFailureCell, Tensor};

fn cpu_buffer(vals: Vec<f32>, shape: &[usize]) -> DeviceBuffer<f32> {
    let t = Tensor::new(vals, shape).unwrap();
    CpuBackendOps.memory_ops().unwrap().upload(&t).unwrap()
}

#[test]
fn memory_ops_is_none() {
    assert!(
        RocmBackendOps::new(GfxTarget::Gfx942)
            .memory_ops()
            .is_none()
    );
}

#[test]
fn four_hooks_are_unsupported_not_device_unavailable() {
    let ops = RocmBackendOps::new(GfxTarget::Gfx942);
    let logits = cpu_buffer(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[2, 3]);
    let targets = cpu_buffer(vec![0.0, 2.0], &[2]);
    let token = DispatchFailureCell::new();
    assert!(matches!(
        ops.cross_entropy_loss_device_tracked(&logits, &targets, &token),
        Err(BackendError::Unsupported(_))
    ));
    assert!(matches!(
        ops.cross_entropy_loss_backward_device_tracked(&logits, &targets, 0.5, &token),
        Err(BackendError::Unsupported(_))
    ));
    let mut out = cpu_buffer(vec![0.0], &[]);
    assert!(matches!(
        ops.cross_entropy_loss_device_into_tracked(&logits, &targets, &mut out, &token),
        Err(BackendError::Unsupported(_))
    ));
    let mut dl = cpu_buffer(vec![0.0; 6], &[2, 3]);
    assert!(matches!(
        ops.cross_entropy_loss_backward_device_into_tracked(
            &logits, &targets, 0.5, &mut dl, &token
        ),
        Err(BackendError::Unsupported(_))
    ));
    assert!(!token.is_set());
}

/// 対照: 同じ入力で CPU は成功する（入力の組み立てミスによる見かけの pass を防ぐ）。
#[test]
fn cpu_control_succeeds_with_same_inputs() {
    let logits = cpu_buffer(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[2, 3]);
    let targets = cpu_buffer(vec![0.0, 2.0], &[2]);
    let token = DispatchFailureCell::new();
    assert!(
        CpuBackendOps
            .cross_entropy_loss_device_tracked(&logits, &targets, &token)
            .is_ok()
    );
    // 書き込み版も契約形状 [] の出力で CPU では成功する（形状取り違えによる見かけの pass を防ぐ）。
    let mut out = cpu_buffer(vec![0.0], &[]);
    assert!(
        CpuBackendOps
            .cross_entropy_loss_device_into_tracked(&logits, &targets, &mut out, &token)
            .is_ok()
    );
    // 後方 2 フックも ROCm 側と同じ scale・出力形状で CPU は成功する。
    assert!(
        CpuBackendOps
            .cross_entropy_loss_backward_device_tracked(&logits, &targets, 0.5, &token)
            .is_ok()
    );
    let mut dl = cpu_buffer(vec![0.0; 6], &[2, 3]);
    assert!(
        CpuBackendOps
            .cross_entropy_loss_backward_device_into_tracked(
                &logits, &targets, 0.5, &mut dl, &token
            )
            .is_ok()
    );
}
