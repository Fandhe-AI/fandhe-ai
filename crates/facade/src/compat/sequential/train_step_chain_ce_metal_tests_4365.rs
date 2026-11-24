//! イシュー #4365: 常駐チェーンの CrossEntropy（mean）を Metal で動かし、**同一デバイス（Metal）の
//! Tape 参照**（`forward_resident` → `Var::cross_entropy_loss(.., 1, Mean)` →
//! `backward_device_param_store` → `step_device_param_store`）と step ごとに突き合わせる facade 側テスト。
//!
//! # 判定
//! - 合否は REQ-2 統一複合判定（`composite_close_f32`。非有限は fail）だけで決める。tolerance・
//!   baseline の数値は追加・変更しない（決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§13 判断 2）。
//! - Tape 参照の CE はホスト計算、チェーンの CE は GPU 計算のため、`exp`／`log` の実装差で bit 一致は
//!   保証されない。bit 不一致の件数・最大絶対差・最大相対差は構成別と合計で出力し、決定記録へ
//!   転記する（成否の記録であって判定ではない）。REQ-2 も外れたら判定を緩めず止めて所有者へ戻す。
//!
//! 実行: `cargo test -p fandhe-ai --release --lib train_step_chain -- --ignored --nocapture --test-threads=1`

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, train_step_device_chain_with_loss, upload_class_targets,
};
use fandhe_ai_tensor_core::Device;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

use super::train_step_chain_tests_3251::{metal::lock, xorshift_fill};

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

fn class_indices(seed: u64, batch: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = xorshift_fill(seed, batch)
        .iter()
        .map(|f| (((f + 0.5) * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[batch]).unwrap()
}

/// 比較の集計（REQ-2 の fail 件数と、記録用の bit 不一致・最大差）。
#[derive(Default, Clone, Copy)]
struct Tally {
    elements: usize,
    req2_fail: usize,
    bit_mismatch: usize,
    max_abs: f64,
    max_rel: f64,
}

impl Tally {
    fn add(&mut self, actual: f32, reference: f32) {
        self.elements += 1;
        if !(actual.is_finite() && reference.is_finite() && composite_close_f32(actual, reference))
        {
            self.req2_fail += 1;
        }
        if actual.to_bits() != reference.to_bits() {
            self.bit_mismatch += 1;
        }
        let diff = (f64::from(actual) - f64::from(reference)).abs();
        if diff.is_finite() {
            self.max_abs = self.max_abs.max(diff);
            let scale = f64::from(actual)
                .abs()
                .max(f64::from(reference).abs())
                .max(1e-12);
            self.max_rel = self.max_rel.max(diff / scale);
        }
    }

    fn merge(&mut self, o: &Tally) {
        self.elements += o.elements;
        self.req2_fail += o.req2_fail;
        self.bit_mismatch += o.bit_mismatch;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.max_rel = self.max_rel.max(o.max_rel);
    }

    fn report(&self, what: &str) {
        println!(
            "[ce-metal-chain] {what}: elements={} req2_fail={} bit_mismatch={} max_abs_diff={:e} max_rel_err={:e}",
            self.elements, self.req2_fail, self.bit_mismatch, self.max_abs, self.max_rel
        );
    }
}

/// 実測ログ・アサーション用の SGD 設定ラベル（lr・momentum・dampening・Nesterov・weight_decay）。
/// #4368 の `opts_label` は Adam 系向けで momentum・Nesterov を含まないため、SGD 専用に持つ。
fn sgd_label(c: &SgdConfig) -> String {
    format!(
        "Sgd lr={} momentum={} dampening={} nesterov={} wd={}",
        c.lr, c.momentum, c.dampening, c.nesterov, c.weight_decay
    )
}

/// 同じ初期値の store を 2 つ作り、A はチェーン（CE・Metal）・B は同一デバイス（Metal）の Tape 参照で
/// `steps` 回学習し、step ごとの loss と全パラメータを比べる。REQ-2 の fail が 1 件でもあれば失敗。
fn compare_ce_with_tape_path_on_metal(
    dims: &[usize],
    batch: usize,
    config: &SgdConfig,
    steps: usize,
) -> Tally {
    let model = build_mlp(dims);
    let d_in = dims[0];
    let classes = *dims.last().unwrap();
    let x = Tensor::new(xorshift_fill(21, batch * d_in), &[batch, d_in]).unwrap();
    let targets = class_indices(22, batch, classes);

    let tape = crate::tape_for(Device::Metal).expect("Metal 実機が必要");
    let mut store_a = model.init_device_param_store(&tape).unwrap();
    let mut store_b = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store_a, &x).unwrap();
    let y_res = upload_class_targets(&store_a, &tape.0, &targets, classes, batch).unwrap();

    let mut tally = Tally::default();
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

        let tape_b = crate::tape_for(Device::Metal).unwrap();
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

        let mut step_tally = Tally::default();
        let mut loss_tally = Tally::default();
        let mut param_tally = Tally::default();
        loss_tally.add(loss_a, loss_b);
        step_tally.add(loss_a, loss_b);
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (a, b) in pa.iter().zip(&pb) {
            let (a, b) = (a.contiguous(), b.contiguous());
            let (sa, sb) = (a.as_slice().unwrap(), b.as_slice().unwrap());
            assert_eq!(sa.len(), sb.len());
            for (x, y) in sa.iter().zip(sb) {
                param_tally.add(*x, *y);
                step_tally.add(*x, *y);
            }
        }
        // 合否条件は変えず、失敗する場合も判定より先に loss・パラメータ別の集計と構成を出力する。
        let label = format!("{dims:?} batch={batch} {} step {step}", sgd_label(config));
        loss_tally.report(&format!("{label} loss"));
        param_tally.report(&format!("{label} params"));
        assert_eq!(
            step_tally.req2_fail, 0,
            "{label}: REQ-2 外れ（loss {loss_a} vs {loss_b}）。判定は緩めず所有者へ戻す"
        );
        tally.merge(&step_tally);
    }
    tally.report(&format!(
        "{dims:?} batch={batch} {} steps={steps}",
        sgd_label(config)
    ));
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
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn metal_ce_chain_matches_metal_tape_path_under_req2() {
    let _g = lock();
    let mut total = Tally::default();
    for config in [SgdConfig::new(0.05), momentum_config(), nesterov_config()] {
        total.merge(&compare_ce_with_tape_path_on_metal(
            &[784, 256, 10],
            64,
            &config,
            4,
        ));
    }
    total.merge(&compare_ce_with_tape_path_on_metal(
        &[784, 256, 10],
        1,
        &SgdConfig::new(0.05),
        4,
    ));
    total.merge(&compare_ce_with_tape_path_on_metal(
        &[784, 128, 64, 10],
        64,
        &momentum_config(),
        4,
    ));
    total.report("合計");
    assert_eq!(total.req2_fail, 0);
}
