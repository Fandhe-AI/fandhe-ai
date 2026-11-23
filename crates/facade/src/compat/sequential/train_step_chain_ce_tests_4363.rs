//! イシュー #4363: 常駐チェーンの CrossEntropy（mean）を、同一デバイス（CPU）の Tape 参照
//! （`forward_resident` → `Var::cross_entropy_loss(.., 1, Mean)` → `backward_device_param_store`
//! → `step_device_param_store`）と突き合わせる facade 側テスト。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain`（facade の公開面ではない）を `cfg(test)` から直接呼び、
//! 生の Tape と `build_device_chain_steps` を使ってチェーンの CE の数値を固定する。
//! 判定は bit 一致（NaN のみクラス一致）。tolerance・REQ-2 の判定式は変えない。
//! 成否の記録は `docs/compat-gpu-fit-entry-decision.md` §10。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, train_step_device_chain_with_loss, upload_class_targets,
};
use fandhe_ai_tensor_core::Device;

fn xorshift_fill(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
        })
        .collect()
}

fn build_mlp(dims: &[usize]) -> Sequential {
    let mut model = Sequential::new();
    for (i, w) in dims.windows(2).enumerate() {
        if i > 0 {
            model = model.add_relu();
        }
        model = model.add_linear(w[0], w[1], 7100 + i as u64).unwrap();
    }
    model
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous() 直後は必ず as_slice() が Some を返す")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn assert_bits_or_nan_class(actual: &[u32], expected: &[u32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: len");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let (fa, fe) = (f32::from_bits(*a), f32::from_bits(*e));
        if fe.is_nan() {
            assert!(fa.is_nan(), "{what} idx {i}: expected NaN, got {fa}");
        } else {
            assert_eq!(a, e, "{what} idx {i}: {fa} vs {fe}");
        }
    }
}

fn class_indices(seed: u64, batch: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = xorshift_fill(seed, batch)
        .iter()
        .map(|f| (((f + 0.5) * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[batch]).unwrap()
}

/// 同じ初期値の store を 2 つ作り、A はチェーン（CE）・B は Tape 参照で `steps` 回学習し、
/// step ごとの loss と全パラメータの bit 一致を確かめる。
fn compare_ce_with_tape_path(dims: &[usize], batch: usize, config: &SgdConfig, steps: usize) {
    let model = build_mlp(dims);
    let d_in = dims[0];
    let classes = *dims.last().unwrap();
    let x = Tensor::new(xorshift_fill(21, batch * d_in), &[batch, d_in]).unwrap();
    let targets = class_indices(22, batch, classes);

    let tape = crate::tape_for(Device::Cpu).unwrap();
    let mut store_a = model.init_device_param_store(&tape).unwrap();
    let mut store_b = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store_a, &x).unwrap();
    let y_res = upload_class_targets(&store_a, &tape.0, &targets, classes, batch).unwrap();

    for step in 0..steps {
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let chain_steps = model.build_device_chain_steps(&leaves).unwrap();
        let handle = train_step_device_chain_with_loss(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &chain_steps,
            config,
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        drop(chain_steps);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();

        let tape_b = crate::tape_for(Device::Cpu).unwrap();
        let xv = tape_b.var_no_grad(&x);
        let pred = model.forward_resident(&tape_b, &xv, &mut store_b).unwrap();
        let loss = pred
            .cross_entropy_loss(&targets, 1, Reduction::Mean)
            .unwrap();
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        tape_b
            .step_device_param_store(&mut store_b, &grads, config)
            .unwrap();

        assert_bits_or_nan_class(
            &[loss_a.to_bits()],
            &[loss_b.to_bits()],
            &format!("{dims:?} step {step} loss"),
        );
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            assert_bits_or_nan_class(
                &bits(a),
                &bits(b),
                &format!("{dims:?} step {step} param {i}"),
            );
        }
    }
}

fn momentum_config() -> SgdConfig {
    SgdConfig {
        lr: 0.05,
        momentum: 0.9,
        dampening: 0.1,
        weight_decay: 1e-3,
        nesterov: false,
    }
}

fn nesterov_config() -> SgdConfig {
    SgdConfig {
        lr: 0.05,
        momentum: 0.9,
        dampening: 0.0,
        weight_decay: 1e-3,
        nesterov: true,
    }
}

#[test]
fn cpu_ce_chain_matches_tape_path_bit_exact_two_layers() {
    compare_ce_with_tape_path(&[6, 8, 5], 4, &SgdConfig::new(0.05), 4);
    compare_ce_with_tape_path(&[6, 8, 5], 4, &momentum_config(), 4);
}

#[test]
fn cpu_ce_chain_matches_tape_path_bit_exact_three_layers_nesterov() {
    compare_ce_with_tape_path(&[7, 9, 6, 4], 5, &nesterov_config(), 4);
}

#[test]
fn cpu_ce_chain_matches_tape_path_bit_exact_batch_one_and_odd_shapes() {
    compare_ce_with_tape_path(&[5, 7, 3], 1, &SgdConfig::new(0.05), 3);
    compare_ce_with_tape_path(&[3, 11, 7], 9, &momentum_config(), 3);
}

/// E5（添字 2^24 超）は範囲検証の後・H2D の前に返り、store は使い続けられて params は不変。
#[test]
fn e5_returns_unsupported_and_keeps_store_usable() {
    let model = build_mlp(&[4, 6, 3]);
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let store = model.init_device_param_store(&tape).unwrap();
    let snapshot = |store: &DeviceParamStore| -> Vec<Vec<u32>> {
        tape.sync_device_param_store_to_host(store)
            .unwrap()
            .iter()
            .map(bits)
            .collect()
    };
    let before = snapshot(&store);
    let t = Tensor::new(vec![(1 << 24) + 1], &[1]).unwrap();
    // C が小さければ範囲外（既存の InvalidArgument のまま。E5 で置き換えない）。
    let r = upload_class_targets(&store, &tape.0, &t, 3, 1);
    assert!(
        matches!(r, Err(AutodiffError::InvalidArgument(_))),
        "{:?}",
        r.err()
    );
    // C が 2^24 を超えるときだけ E5。
    let r = upload_class_targets(&store, &tape.0, &t, (1 << 24) + 2, 1);
    assert!(
        matches!(r, Err(AutodiffError::Backend(BackendError::Unsupported(_)))),
        "{:?}",
        r.err()
    );
    assert_eq!(before, snapshot(&store));
    // 続けて通常の upload が通る。
    let ok = Tensor::new(vec![0, 2], &[2]).unwrap();
    upload_class_targets(&store, &tape.0, &ok, 3, 2).unwrap();
}
