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

use super::train_step_chain_tests_3251::xorshift_fill;

/// CE チェーンの比較入力（モデル）。Metal 実機テスト（`train_step_chain_ce_metal_tests_4365`）と共有する
/// （バックエンドごとの比較入力が意図せず分かれないようにするため）。
pub(super) fn build_mlp(dims: &[usize]) -> Sequential {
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

/// CE チェーンの比較入力（クラス index）。`build_mlp` と同じく Metal 実機テストと共有する。
pub(super) fn class_indices(seed: u64, batch: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = xorshift_fill(seed, batch)
        .iter()
        .map(|f| (((f + 0.5) * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[batch]).unwrap()
}

/// 判定方式。CPU は従来どおり bit 一致（NaN のみクラス一致）。CUDA は同一デバイス Tape との
/// REQ-2 統一複合判定（`parity::compare` の `fail_count == 0`、非有限は fail）で、実測前に固定した
/// 判定（#4364）。bit 不一致の件数・最大差は出力するだけで、成立を前提にも要件にもしない。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Judge {
    Bits,
    /// CUDA 実機テスト（`cfg(all(unix, not(target_os = "macos")))` の `cuda_ce`）だけが使う。非 unix・macOS では未構築で dead_code になるため cfg で外す。
    #[cfg(all(unix, not(target_os = "macos")))]
    Req2,
}

/// CUDA 側の集計（bit 不一致件数・総数・最大絶対差・最大相対差）。CUDA 実機テストと同じ `cfg(all(unix, not(target_os = "macos")))`。
#[cfg(all(unix, not(target_os = "macos")))]
#[derive(Default)]
struct Req2Tally {
    bit_mismatch: usize,
    total: usize,
    max_abs: f64,
    max_rel: f64,
}

#[cfg(all(unix, not(target_os = "macos")))]
impl Req2Tally {
    /// `actual`（チェーン）と `expected`（Tape）を REQ-2 統一複合判定で比べ、集計へ足す。
    fn judge(&mut self, actual: &[f32], expected: &[f32], what: &str) {
        assert!(
            actual.iter().chain(expected).all(|v| v.is_finite()),
            "{what}: 非有限値を含む（REQ-2 判定では fail）"
        );
        let report = fandhe_ai_backend_cpu::parity::compare(actual, expected).expect("compare");
        assert!(
            report.passes(),
            "{what}: REQ-2 複合判定 FAIL（fail_count={}/{}, max_abs={:e}, max_rel={:e}）",
            report.fail_count,
            report.total,
            report.max_abs_diff,
            report.max_rel_err
        );
        self.bit_mismatch += actual
            .iter()
            .zip(expected)
            .filter(|(a, e)| a.to_bits() != e.to_bits())
            .count();
        self.total += actual.len();
        self.max_abs = self.max_abs.max(report.max_abs_diff);
        self.max_rel = self.max_rel.max(report.max_rel_err);
    }
}

/// `compare_ce_with_tape_path_on` の戻り値。集計を使うのは CUDA 実機テストだけ。
#[cfg(all(unix, not(target_os = "macos")))]
type CeTally = Req2Tally;
#[cfg(not(all(unix, not(target_os = "macos"))))]
type CeTally = ();

/// 同じ初期値の store を 2 つ作り、A はチェーン（CE）・B は Tape 参照で `steps` 回学習し、
/// step ごとの loss と全パラメータを `judge` に従って比べる（CPU は bit 一致）。
fn compare_ce_with_tape_path(dims: &[usize], batch: usize, config: &SgdConfig, steps: usize) {
    compare_ce_with_tape_path_on(Device::Cpu, Judge::Bits, dims, batch, config, steps);
}

fn compare_ce_with_tape_path_on(
    device: Device,
    judge: Judge,
    dims: &[usize],
    batch: usize,
    config: &SgdConfig,
    steps: usize,
) -> CeTally {
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut tally = CeTally::default();
    let model = build_mlp(dims);
    let d_in = dims[0];
    let classes = *dims.last().unwrap();
    let x = Tensor::new(xorshift_fill(21, batch * d_in), &[batch, d_in]).unwrap();
    let targets = class_indices(22, batch, classes);

    let tape = crate::tape_for(device).unwrap();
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

        let tape_b = crate::tape_for(device).unwrap();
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

        let what = format!("{dims:?} step {step}");
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        match judge {
            Judge::Bits => {
                assert_bits_or_nan_class(
                    &[loss_a.to_bits()],
                    &[loss_b.to_bits()],
                    &format!("{what} loss"),
                );
                for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
                    assert_bits_or_nan_class(&bits(a), &bits(b), &format!("{what} param {i}"));
                }
            }
            #[cfg(all(unix, not(target_os = "macos")))]
            Judge::Req2 => {
                tally.judge(&[loss_a], &[loss_b], &format!("{what} loss"));
                for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
                    let (a, b) = (a.contiguous(), b.contiguous());
                    tally.judge(
                        a.as_slice().expect("contiguous"),
                        b.as_slice().expect("contiguous"),
                        &format!("{what} param {i}"),
                    );
                }
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    tally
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

/// CUDA 実機（イシュー #4364）。同一デバイス（CUDA）の Tape 参照との REQ-2 統一複合判定（`Judge::Req2`）。
/// bit 不一致の件数・最大差を出力する（決定記録 `docs/compat-gpu-fit-entry-decision.md` §10 へ記録する）。
/// CUDA の CE カーネルは演算順を CPU 参照へ揃えるが、`expf`／`logf` とホスト libm の bit 一致は
/// 実機でしか決まらないため、bit 一致を要件にはしない。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda_ce {
    use super::*;

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない"]
    fn cuda_ce_chain_matches_tape_path_under_req2_judgement() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let mut all = Req2Tally::default();
        let cases: [(&[usize], usize, SgdConfig); 5] = [
            (&[784, 256, 10], 64, SgdConfig::new(0.05)),
            (&[784, 256, 10], 64, momentum_config()),
            (&[784, 256, 10], 64, nesterov_config()),
            (&[784, 256, 10], 1, SgdConfig::new(0.05)),
            (&[784, 128, 64, 10], 64, momentum_config()),
        ];
        for (dims, batch, config) in cases {
            let t =
                compare_ce_with_tape_path_on(Device::Cuda(0), Judge::Req2, dims, batch, &config, 4);
            println!(
                "[CE chain cuda] {dims:?} batch={batch} lr={} mom={}: bit_mismatch={}/{} max_abs={:e} max_rel={:e}",
                config.lr, config.momentum, t.bit_mismatch, t.total, t.max_abs, t.max_rel
            );
            all.bit_mismatch += t.bit_mismatch;
            all.total += t.total;
            all.max_abs = all.max_abs.max(t.max_abs);
            all.max_rel = all.max_rel.max(t.max_rel);
        }
        println!(
            "[CE chain cuda total] bit_mismatch={}/{} max_abs={:e} max_rel={:e}",
            all.bit_mismatch, all.total, all.max_abs, all.max_rel
        );
    }
}
