//! ROCm の Tape では常駐チェーンの store 構築の段階で `Unsupported` になる契約（イシュー #4366）。
//!
//! 役割: ROCm の `memory_ops()` は `None` なので、CE の HIP カーネルがあっても常駐チェーンからは
//! 呼ばれない。失敗が store 構築（`fit_on` では E1・#4375）で確定し、ホストへ黙って落ちないことを
//! HIP に触れずに固定する。チェーン本体の「書き込み前の Unsupported で poison しない」契約は
//! autodiff のモックテスト（`ce_unsupported_before_any_write_does_not_poison_or_change_state` ほか）が
//! 固定済み。ROCm の CE は未実測で、parity の結果ではない。

use fandhe_ai_autodiff::optim::DeviceParamStore;
use fandhe_ai_autodiff::optim::resident_train_chain::upload_class_targets;
use fandhe_ai_autodiff::{AutodiffError, Tape};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_backend_rocm::{GfxTarget, RocmBackendOps};
use fandhe_ai_tensor_core::{BackendError, Tensor};

fn rocm_tape() -> Tape {
    Tape::new_with_ops(Box::new(RocmBackendOps::new(GfxTarget::Gfx942)))
}

fn cpu_tape() -> Tape {
    Tape::new_with_ops(Box::new(CpuBackendOps::new()))
}

#[test]
fn store_construction_is_unsupported_on_rocm_tape() {
    let w = Tensor::new(vec![0.5f32; 6], &[2, 3]).unwrap();
    match DeviceParamStore::new(&rocm_tape(), &[&w]) {
        Err(BackendError::Unsupported(m)) => assert!(m.contains("MemoryOps"), "{m}"),
        other => panic!("Unsupported を期待: {:?}", other.map(|_| ())),
    }
    // 対照: CPU の Tape では同じ入力で成功する。
    assert!(DeviceParamStore::new(&cpu_tape(), &[&w]).is_ok());
}

#[test]
fn mismatched_tape_is_device_mismatch_not_silent_cpu() {
    let w = Tensor::new(vec![0.5f32; 6], &[2, 3]).unwrap();
    let cpu = cpu_tape();
    let store = DeviceParamStore::new(&cpu, &[&w]).unwrap();
    let targets = Tensor::new(vec![0i32, 2], &[2]).unwrap();
    assert!(upload_class_targets(&store, &cpu, &targets, 3, 2).is_ok());
    match upload_class_targets(&store, &rocm_tape(), &targets, 3, 2) {
        Err(AutodiffError::Backend(BackendError::DeviceMismatch)) => {}
        Err(e) => panic!("DeviceMismatch を期待: {e:?}"),
        Ok(_) => panic!("DeviceMismatch を期待"),
    }
}
