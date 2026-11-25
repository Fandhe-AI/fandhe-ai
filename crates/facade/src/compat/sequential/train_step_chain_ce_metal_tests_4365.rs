//! イシュー #4365: 常駐チェーンの CrossEntropy（mean）を Metal で動かし、**同一デバイス（Metal）の
//! Tape 参照**（`forward_resident` → `Var::cross_entropy_loss(.., 1, Mean)` →
//! `backward_device_param_store` → `step_device_param_store`）と step ごとに突き合わせる facade 側テスト。
//!
//! # 判定
//! - 合否は REQ-2 統一複合判定（`composite_close_f32`。非有限は fail。集計は #4368 の `Req2Tally` と共有し、
//!   非有限の不一致は件数を出力して最大誤差を無限大として数える）だけで決める。tolerance・
//!   baseline の数値は追加・変更しない（決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§13 判断 2）。
//! - Tape 参照の CE はホスト計算、チェーンの CE は GPU 計算のため、`exp`／`log` の実装差で bit 一致は
//!   保証されない。bit 不一致の件数・最大絶対差・最大相対差は構成別と合計で出力し、決定記録へ
//!   転記する（成否の記録であって判定ではない）。REQ-2 も外れたら判定を緩めず止めて所有者へ戻す。
//! - 全構成・全 step の集計を**出力し終えてから**合否を決める（最初の外れで打ち切らない）。
//!
//! 待機回数: 定常状態の CE チェーン 1 step はチェーン区間のホスト待ち 0 回、loss 読み出しまでで 1 回
//! （決定記録 §12。`metal_ce_chain_step_issues_exactly_one_wait`）。
//!
//! 実行: `cargo test -p fandhe-ai --release --lib train_step_chain_ce_metal_tests_4365 -- --ignored --nocapture --test-threads=1`
//! （隣の `train_step_chain_adam_tests_4368` の実機テストは別判定のため、このフィルターで SGD × CE だけを選ぶ）

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, train_step_device_chain_with_loss, upload_class_targets,
};
use fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot;
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_adam_tests_4368::Req2Tally;
// 比較入力（モデル・クラス index）は CPU／CUDA の CE テストと共有する。
use super::train_step_chain_ce_tests_4363::{build_mlp, class_indices};
use super::train_step_chain_tests_3251::{metal::lock, xorshift_fill};

/// 実測ログ・アサーション用の SGD 設定ラベル（lr・momentum・dampening・Nesterov・weight_decay）。
/// #4368 の `opts_label` は Adam 系向けで momentum・Nesterov を含まないため、SGD 専用に持つ。
fn sgd_label(c: &SgdConfig) -> String {
    format!(
        "Sgd lr={} momentum={} dampening={} nesterov={} wd={}",
        c.lr, c.momentum, c.dampening, c.nesterov, c.weight_decay
    )
}

/// 同じ初期値の store を 2 つ作り、A はチェーン（CE・Metal）・B は同一デバイス（Metal）の Tape 参照で
/// `steps` 回学習し、step ごとの loss と全パラメータを比べて集計を返す。**合否はここで決めない**
/// （呼び出し側が全構成の集計を出力し終えてから `fails` で判定する）。unwrap の失敗（実行エラー）だけは
/// その場で止まる。
fn compare_ce_with_tape_path_on_metal(
    dims: &[usize],
    batch: usize,
    config: &SgdConfig,
    steps: usize,
) -> Req2Tally {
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

    let mut tally = Req2Tally::default();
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

        let label = format!("{dims:?} batch={batch} {} step {step}", sgd_label(config));
        let mut loss_tally = Req2Tally::default();
        let mut param_tally = Req2Tally::default();
        loss_tally.add(&[loss_a], &[loss_b], &format!("{label} loss"));
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            let (a, b) = (a.contiguous(), b.contiguous());
            param_tally.add(
                a.as_slice().unwrap(),
                b.as_slice().unwrap(),
                &format!("{label} param {i}"),
            );
        }
        loss_tally.report("[ce-metal-chain]", &format!("{label} loss"));
        param_tally.report("[ce-metal-chain]", &format!("{label} params"));
        tally.merge(&loss_tally);
        tally.merge(&param_tally);
    }
    tally.report(
        "[ce-metal-chain]",
        &format!("{dims:?} batch={batch} {} steps={steps}", sgd_label(config)),
    );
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
    let mut total = Req2Tally::default();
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
    // 全構成の集計を出力してから判定する。
    total.report("[ce-metal-chain]", "合計");
    assert_eq!(
        total.fails, 0,
        "REQ-2 外れ {:?}。判定は緩めず所有者へ戻す",
        total.first_fail
    );
}

/// 定常状態の CE チェーン 1 step で、チェーン区間の `waitUntilCompleted` は 0、loss を読むまでで 1
/// （決定記録 §12 のホスト待ち <= 1。既存の Metal MSE チェーン `metal_chain_step_issues_exactly_one_wait`
/// と同じ形）。部品単体の wait 0 検査は CE フックを直接呼ぶため、常駐チェーンへの結線で余分な待機が
/// 入っていないことをここで確かめる。encode 数は出力するだけで期待値を作らない。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn metal_ce_chain_step_issues_exactly_one_wait() {
    let _g = lock();
    let (dims, batch) = ([784usize, 256, 10], 64usize);
    let classes = dims[2];
    let model = build_mlp(&dims);
    let x = Tensor::new(xorshift_fill(21, batch * dims[0]), &[batch, dims[0]]).unwrap();
    let targets = class_indices(22, batch, classes);
    let tape = crate::tape_for(Device::Metal).expect("Metal 実機が必要");
    let mut store = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store, &x).unwrap();
    let y_res = upload_class_targets(&store, &tape.0, &targets, classes, batch).unwrap();
    let config = momentum_config();
    let run = |store: &mut DeviceParamStore| {
        let leaves = store.snapshot_resident_params(&tape.0).unwrap();
        let chain_steps = model.build_device_chain_steps(&leaves).unwrap();
        train_step_device_chain_with_loss(
            store,
            &tape.0,
            &x_res.0,
            &y_res,
            &chain_steps,
            &config,
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap()
    };
    // パイプラインのコンパイルと pool を定常状態にする。
    for _ in 0..3 {
        let h = run(&mut store);
        store.read_train_step_loss(&tape.0, &h).unwrap();
    }
    let s0 = __diagnostic_batch_counters_snapshot().unwrap();
    let handle = run(&mut store);
    let s1 = __diagnostic_batch_counters_snapshot().unwrap();
    let loss = store.read_train_step_loss(&tape.0, &handle).unwrap();
    let s2 = __diagnostic_batch_counters_snapshot().unwrap();
    println!(
        "ce chain: encode={} command_buffers={} wait={} / read: wait={} loss={loss}",
        s1.encode_calls - s0.encode_calls,
        s1.command_buffers - s0.command_buffers,
        s1.wait_until_completed - s0.wait_until_completed,
        s2.wait_until_completed - s1.wait_until_completed,
    );
    assert!(loss.is_finite());
    assert_eq!(s1.wait_until_completed - s0.wait_until_completed, 0);
    assert_eq!(s2.wait_until_completed - s0.wait_until_completed, 1);
}
