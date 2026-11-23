//! イシュー #4368: 常駐チェーンの更新段に Adam／AdamW を選ばせる内部入口
//! （`optim::resident_train_chain::train_step_device_chain_with_optimizer`）の数値テスト
//! （親 #4367・ルート #4357。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9 段階 1・§10・
//! §13 判断 2・§17 項目 1／7／11）。
//!
//! # 役割
//! チェーンは autodiff 内部の入口で、生の `Tape`（`tape.0`）と `build_device_chain_steps` が
//! 要るため、#3251 のチェーンテストと同じ置き場（`sequential` の子モジュール）に置く。公開面は
//! 増やさない（`tests/api_surface.rs` が内部入口の宣言位置と facade 非再エクスポートを検査）。
//!
//! # 判定の原則（§13 判断 2・REQ-2）
//! - 同一デバイスの Tape 参照（`step_device_param_store_adam`／`_adamw`）とは **bit 一致**を
//!   まず求める（NaN のみクラス一致）。外れた場合は入力や許容誤差を選び直さず、統一複合判定へ
//!   切り替えた結果を記録し、それも外れたら実装を止めて所有者へ戻す。
//! - ホスト `optim::Adam`／`AdamW` による学習との比較は REQ-2 統一複合判定
//!   （`composite_close_f32`。tolerance は変更しない）。
//! - 比較関数は `Device` を引数に取る。CUDA／Metal／ROCm の実機比較は #4369 がこの関数を
//!   `#[ignore]` で再利用する（本ファイルは CPU・CI 実行分のみ）。

use super::*;
use fandhe_ai_autodiff::nn::optim::{Adam, AdamConfig, AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainOptimizer, export_adam_state, import_adam_state,
    train_step_device_chain_with_optimizer,
};
use fandhe_ai_tensor_core::Device;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

// テスト用ヘルパーは #3251 のチェーンテストと共有する（重複させない）。
use super::train_step_chain_tests_3251::{bits, build_mlp, host_tensor};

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

/// Adam（`decoupled == false`）／AdamW（`true`）の設定。`lr` 以外は固定。
fn adam_opt(decoupled: bool, lr: f32, weight_decay: f32) -> ResidentChainOptimizer {
    if decoupled {
        ResidentChainOptimizer::AdamW(AdamWConfig {
            lr,
            weight_decay,
            ..AdamWConfig::default()
        })
    } else {
        ResidentChainOptimizer::Adam(AdamConfig {
            lr,
            weight_decay,
            ..AdamConfig::default()
        })
    }
}

/// チェーンで 1 step 進め、loss を読む（学習区間の外の 1 回だけの D2H）。
fn chain_step(
    model: &Sequential,
    tape: &Tape,
    store: &mut DeviceParamStore,
    x: &ResidentTensor,
    y: &ResidentTensor,
    opt: &ResidentChainOptimizer,
) -> f32 {
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let steps = model.build_device_chain_steps(&leaves).unwrap();
    let handle =
        train_step_device_chain_with_optimizer(store, &tape.0, &x.0, &y.0, &steps, opt).unwrap();
    store.read_train_step_loss(&tape.0, &handle).unwrap()
}

/// 同一デバイスの Tape 参照で 1 step 進め、loss を返す。
fn tape_step(
    device: Device,
    model: &Sequential,
    store: &mut DeviceParamStore,
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    opt: &ResidentChainOptimizer,
) -> f32 {
    let tape = crate::tape_for(device).unwrap();
    let xv = tape.var_no_grad(x);
    let yv = tape.var_no_grad(y);
    let pred = model.forward_resident(&tape, &xv, store).unwrap();
    let loss = pred.mse_loss(&yv).unwrap();
    let value = loss.to_tensor().get(&[]).unwrap();
    let grads = tape.backward_device_param_store(&loss, store).unwrap();
    match opt {
        ResidentChainOptimizer::Adam(c) => tape.step_device_param_store_adam(store, &grads, c),
        ResidentChainOptimizer::AdamW(c) => tape.step_device_param_store_adamw(store, &grads, c),
        ResidentChainOptimizer::Sgd(c) => tape.step_device_param_store(store, &grads, c),
        _ => unreachable!("テストが使う optimizer は Sgd／Adam／AdamW のみ"),
    }
    .unwrap();
    value
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は同一デバイスの Tape 参照で、`opts`
/// （1 要素が 1 step。lr を epoch ごとに変える列を含む）どおりに学習して step ごとの loss と
/// 全パラメータの bit 一致を確かめる。#4369 が実機で再利用する。
pub(super) fn compare_chain_with_tape_adam(
    device: Device,
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
) {
    let model = build_mlp(dims);
    let x = host_tensor(11, &[batch, dims[0]]);
    let y = host_tensor(12, &[batch, *dims.last().unwrap()]);

    let tape_a = crate::tape_for(device).expect("実機が必要");
    let mut store_a = model.init_device_param_store(&tape_a).unwrap();
    let mut store_b = model.init_device_param_store(&tape_a).unwrap();
    let x_res = tape_a.upload_resident(&store_a, &x).unwrap();
    let y_res = tape_a.upload_resident(&store_a, &y).unwrap();

    for (step, opt) in opts.iter().enumerate() {
        let loss_a = chain_step(&model, &tape_a, &mut store_a, &x_res, &y_res, opt);
        let loss_b = tape_step(device, &model, &mut store_b, &x, &y, opt);
        assert_bits_or_nan_class(
            &[loss_a.to_bits()],
            &[loss_b.to_bits()],
            &format!("{dims:?} step {step} loss"),
        );
        let pa = tape_a.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape_a.sync_device_param_store_to_host(&store_b).unwrap();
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

fn constant_lr(decoupled: bool, lr: f32, wd: f32, steps: usize) -> Vec<ResidentChainOptimizer> {
    vec![adam_opt(decoupled, lr, wd); steps]
}

/// 2 層（L1 の d_input を計算しない契約）。wd = 0／> 0 × Adam／AdamW。2 step 目以降は
/// `_into` の再利用経路。
#[test]
fn cpu_adam_chain_matches_tape_path_bit_exact_two_layers() {
    for decoupled in [false, true] {
        for wd in [0.0f32, 1e-2] {
            compare_chain_with_tape_adam(
                Device::Cpu,
                &[96, 64, 10],
                64,
                &constant_lr(decoupled, 1e-2, wd, 4),
            );
        }
    }
}

/// 3 層（L2 の d_input・ReLU マスクを通る）。
#[test]
fn cpu_adam_chain_matches_tape_path_bit_exact_three_layers() {
    for decoupled in [false, true] {
        for wd in [0.0f32, 1e-2] {
            compare_chain_with_tape_adam(
                Device::Cpu,
                &[96, 64, 32, 10],
                64,
                &constant_lr(decoupled, 5e-3, wd, 3),
            );
        }
    }
}

/// batch 1・端数形状。
#[test]
fn cpu_adam_chain_matches_tape_path_bit_exact_odd_shapes() {
    for decoupled in [false, true] {
        compare_chain_with_tape_adam(
            Device::Cpu,
            &[7, 13, 5],
            1,
            &constant_lr(decoupled, 1e-2, 1e-2, 3),
        );
        compare_chain_with_tape_adam(
            Device::Cpu,
            &[7, 13, 3, 5],
            9,
            &constant_lr(decoupled, 1e-2, 0.0, 3),
        );
    }
}

/// lr を epoch ごとに変える列（epoch 開始時の値が step に使われること）。
#[test]
fn cpu_adam_chain_matches_tape_path_with_per_epoch_lr() {
    for decoupled in [false, true] {
        // 2 epoch × 2 step。epoch ごとに lr が 1/10 になる。
        let opts: Vec<_> = [1e-2f32, 1e-2, 1e-3, 1e-3]
            .iter()
            .map(|&lr| adam_opt(decoupled, lr, 1e-2))
            .collect();
        compare_chain_with_tape_adam(Device::Cpu, &[32, 16, 4], 8, &opts);
    }
}

/// 学習率が step の更新に使われる値であること: lr の列を変えた学習は、定数 lr の学習と
/// 異なる軌跡になり、同じ lr の列を使う別の store とは bit 一致する（lr を保持・遅延させない）。
#[test]
fn cpu_adam_chain_uses_the_lr_passed_at_each_call() {
    let dims = [16usize, 8, 3];
    let model = build_mlp(&dims);
    let x = host_tensor(21, &[8, 16]);
    let y = host_tensor(22, &[8, 3]);
    let tape = crate::tape();
    let run = |lrs: &[f32]| -> Vec<Vec<u32>> {
        let mut store = model.init_device_param_store(&tape).unwrap();
        let x_res = tape.upload_resident(&store, &x).unwrap();
        let y_res = tape.upload_resident(&store, &y).unwrap();
        for &lr in lrs {
            chain_step(
                &model,
                &tape,
                &mut store,
                &x_res,
                &y_res,
                &adam_opt(false, lr, 0.0),
            );
        }
        tape.sync_device_param_store_to_host(&store)
            .unwrap()
            .iter()
            .map(bits)
            .collect()
    };
    let varied = run(&[1e-2, 1e-2, 1e-3, 1e-3]);
    let same_again = run(&[1e-2, 1e-2, 1e-3, 1e-3]);
    let constant = run(&[1e-2, 1e-2, 1e-2, 1e-2]);
    assert_eq!(varied, same_again, "同じ lr 列は決定的に同じ結果");
    assert_ne!(varied, constant, "3 step 目以降の lr の違いが更新に効く");
}

/// ホスト `Adam`／`AdamW` を `Sequential` 経由で `opts` どおりに回した結果。
struct HostRun {
    losses: Vec<f32>,
    params: Vec<Tensor<f32>>,
    state: std::collections::HashMap<String, Tensor<f32>>,
}

fn host_train(
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
    seed: (u64, u64),
) -> HostRun {
    let mut model = build_mlp(dims);
    let x = host_tensor(seed.0, &[batch, dims[0]]);
    let y = host_tensor(seed.1, &[batch, *dims.last().unwrap()]);
    let mut adam: Option<Adam> = None;
    let mut adamw: Option<AdamW> = None;
    let mut losses = Vec::new();
    for opt in opts {
        let updated = {
            let tape = crate::tape();
            let bound = model.bind(&tape);
            let xv = tape.var(&x);
            let yv = tape.var(&y);
            let pred = bound.forward(&tape, &xv).unwrap();
            let loss = pred.mse_loss(&yv).unwrap();
            losses.push(loss.to_tensor().get(&[]).unwrap());
            let grads = tape.backward(&loss).unwrap();
            let grad_refs = bound.trainable_grads(&grads).unwrap();
            let pairs: Vec<(&Tensor<f32>, &Tensor<f32>)> = model
                .trainable_parameters()
                .into_iter()
                .zip(grad_refs.iter().copied())
                .collect();
            match opt {
                ResidentChainOptimizer::Adam(c) => {
                    let o = adam.get_or_insert_with(|| Adam::new(*c).unwrap());
                    o.set_lr(c.lr).unwrap();
                    o.step(&pairs).unwrap()
                }
                ResidentChainOptimizer::AdamW(c) => {
                    let o = adamw.get_or_insert_with(|| AdamW::new(*c).unwrap());
                    o.set_lr(c.lr).unwrap();
                    o.step(&pairs).unwrap()
                }
                _ => unreachable!("テストが使う optimizer は Adam／AdamW のみ"),
            }
        };
        model.apply_parameters(updated).unwrap();
    }
    let state = match (&adam, &adamw) {
        (Some(o), _) => o.state_dict().unwrap(),
        (_, Some(o)) => o.state_dict().unwrap(),
        _ => unreachable!(),
    };
    HostRun {
        losses,
        params: model.trainable_parameters().into_iter().cloned().collect(),
        state,
    }
}

fn assert_composite(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: len");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(composite_close_f32(*a, *e), "{what} idx {i}: {a} vs {e}");
    }
}

fn flat(t: &Tensor<f32>) -> Vec<f32> {
    t.contiguous().as_slice().unwrap().to_vec()
}

/// `chain_train` の結果（loss 列・全パラメータ・書き出した Adam 状態）。
type ChainRun = (
    Vec<f32>,
    Vec<Tensor<f32>>,
    std::collections::HashMap<String, Tensor<f32>>,
);

/// チェーンで `opts` を回し、loss 列・全パラメータ・書き出した Adam 状態を返す。
fn chain_train(
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
    seed: (u64, u64),
) -> ChainRun {
    let model = build_mlp(dims);
    let x = host_tensor(seed.0, &[batch, dims[0]]);
    let y = host_tensor(seed.1, &[batch, *dims.last().unwrap()]);
    let tape = crate::tape();
    let mut store = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store, &x).unwrap();
    let y_res = tape.upload_resident(&store, &y).unwrap();
    let losses: Vec<f32> = opts
        .iter()
        .map(|o| chain_step(&model, &tape, &mut store, &x_res, &y_res, o))
        .collect();
    let params = tape.sync_device_param_store_to_host(&store).unwrap();
    let state = export_adam_state(&store, &tape.0).unwrap().unwrap();
    (losses, params, state)
}

/// ホスト `Adam`／`AdamW` による学習との比較（REQ-2 統一複合判定）と、書き出した状態が
/// ホスト optimizer の `state_dict()` と同じキー・値であること（m・v は複合判定、
/// `step_count`・`beta*_pow_t` は bit 一致）。lr 列はホスト側で epoch 開始時に `set_lr`。
#[test]
fn cpu_adam_chain_matches_host_optimizer_and_exports_host_state() {
    let dims = [24usize, 16, 8, 4];
    for decoupled in [false, true] {
        let opts: Vec<_> = [1e-2f32, 1e-2, 2e-3, 2e-3]
            .iter()
            .map(|&lr| adam_opt(decoupled, lr, 1e-2))
            .collect();
        let host = host_train(&dims, 8, &opts, (31, 32));
        let (losses, params, state) = chain_train(&dims, 8, &opts, (31, 32));
        assert_composite(&losses, &host.losses, "loss");
        for (i, (a, e)) in params.iter().zip(&host.params).enumerate() {
            assert_composite(&flat(a), &flat(e), &format!("param {i}"));
        }

        let mut a_keys: Vec<_> = state.keys().collect();
        let mut h_keys: Vec<_> = host.state.keys().collect();
        a_keys.sort();
        h_keys.sort();
        assert_eq!(a_keys, h_keys, "state_dict のキー集合");
        for (k, h) in &host.state {
            let a = &state[k];
            assert_eq!(a.shape(), h.shape(), "{k}: shape");
            if k.ends_with(".m") || k.ends_with(".v") {
                assert_composite(&flat(a), &flat(h), k);
            } else {
                assert_bits_or_nan_class(&bits(a), &bits(h), k);
            }
        }

        // 書き出した状態はホスト optimizer がそのまま読める。再度の `state_dict()` と全 bit 一致。
        let cfg = if decoupled {
            adam_opt(true, 1e-2, 1e-2)
        } else {
            adam_opt(false, 1e-2, 1e-2)
        };
        let reloaded = match cfg {
            ResidentChainOptimizer::Adam(c) => {
                let mut o = Adam::new(c).unwrap();
                o.load_state_dict(state.clone()).unwrap();
                o.state_dict().unwrap()
            }
            ResidentChainOptimizer::AdamW(c) => {
                let mut o = AdamW::new(c).unwrap();
                o.load_state_dict(state.clone()).unwrap();
                o.state_dict().unwrap()
            }
            _ => unreachable!(),
        };
        for (k, v) in &state {
            assert_bits_or_nan_class(&bits(&reloaded[k]), &bits(v), k);
        }
    }
}

/// 持ち越し: N step → params 同期＋export → 新しい store に import → M step が、連続 N+M step と
/// bit 一致する（同じバッチ列。shuffle・callback なしの範囲に限る）。
#[test]
fn cpu_adam_state_carries_over_to_a_fresh_store_bit_exact() {
    let dims = [24usize, 16, 8, 4];
    let (n, m) = (3usize, 2usize);
    for decoupled in [false, true] {
        let opts: Vec<_> = (0..n + m)
            .map(|i| adam_opt(decoupled, if i < n { 1e-2 } else { 4e-3 }, 1e-2))
            .collect();
        let x = host_tensor(41, &[8, dims[0]]);
        let y = host_tensor(42, &[8, 4]);
        let model = build_mlp(&dims);
        let tape = crate::tape();

        // 連続 N+M。
        let mut store_c = model.init_device_param_store(&tape).unwrap();
        let xc = tape.upload_resident(&store_c, &x).unwrap();
        let yc = tape.upload_resident(&store_c, &y).unwrap();
        let loss_c: Vec<f32> = opts
            .iter()
            .map(|o| chain_step(&model, &tape, &mut store_c, &xc, &yc, o))
            .collect();
        let params_c = tape.sync_device_param_store_to_host(&store_c).unwrap();

        // 前半 N step → 書き出し → 新しい store へ取り込み → 後半 M step。
        let mut store_a = model.init_device_param_store(&tape).unwrap();
        let xa = tape.upload_resident(&store_a, &x).unwrap();
        let ya = tape.upload_resident(&store_a, &y).unwrap();
        let mut loss_a: Vec<f32> = opts[..n]
            .iter()
            .map(|o| chain_step(&model, &tape, &mut store_a, &xa, &ya, o))
            .collect();
        let mid_params = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let state = export_adam_state(&store_a, &tape.0).unwrap().unwrap();

        let mut model2 = build_mlp(&dims);
        model2.apply_parameters(mid_params).unwrap();
        let mut store_b = model2.init_device_param_store(&tape).unwrap();
        import_adam_state(&mut store_b, &tape.0, &opts[n], &state).unwrap();
        let xb = tape.upload_resident(&store_b, &x).unwrap();
        let yb = tape.upload_resident(&store_b, &y).unwrap();
        loss_a.extend(
            opts[n..]
                .iter()
                .map(|o| chain_step(&model2, &tape, &mut store_b, &xb, &yb, o)),
        );
        let params_b = tape.sync_device_param_store_to_host(&store_b).unwrap();

        let lb: Vec<u32> = loss_a.iter().map(|v| v.to_bits()).collect();
        let lc: Vec<u32> = loss_c.iter().map(|v| v.to_bits()).collect();
        assert_bits_or_nan_class(&lb, &lc, "carry-over loss");
        for (i, (a, b)) in params_b.iter().zip(&params_c).enumerate() {
            assert_bits_or_nan_class(&bits(a), &bits(b), &format!("carry-over param {i}"));
        }
    }
}

// ---- export／import の異常系（CPU 実体） ----

#[test]
fn export_returns_none_before_any_adam_step_and_import_of_fresh_state_is_a_noop() {
    let model = build_mlp(&[6, 4, 2]);
    let tape = crate::tape();
    let mut store = model.init_device_param_store(&tape).unwrap();
    assert!(export_adam_state(&store, &tape.0).unwrap().is_none());
    // 未 step のホスト Adam の state_dict（num_slots 0）は何もしない。
    let fresh = Adam::new(AdamConfig::default())
        .unwrap()
        .state_dict()
        .unwrap();
    import_adam_state(&mut store, &tape.0, &adam_opt(false, 1e-2, 0.0), &fresh).unwrap();
    assert!(export_adam_state(&store, &tape.0).unwrap().is_none());
}

#[test]
fn sgd_chain_after_adam_is_rejected_and_keeps_adam_state() {
    let model = build_mlp(&[6, 4, 2]);
    let tape = crate::tape();
    let mut store = model.init_device_param_store(&tape).unwrap();
    let x = tape
        .upload_resident(&store, &host_tensor(1, &[4, 6]))
        .unwrap();
    let y = tape
        .upload_resident(&store, &host_tensor(2, &[4, 2]))
        .unwrap();
    chain_step(
        &model,
        &tape,
        &mut store,
        &x,
        &y,
        &adam_opt(false, 1e-2, 0.0),
    );
    // Adam の後の SGD チェーンは precheck で拒否される（m・v が古いまま SGD が適用されない）。
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let steps = model.build_device_chain_steps(&leaves).unwrap();
    let r = train_step_device_chain_with_optimizer(
        &mut store,
        &tape.0,
        &x.0,
        &y.0,
        &steps,
        &ResidentChainOptimizer::Sgd(SgdConfig::new(0.01)),
    );
    assert!(r.is_err(), "Adam 履歴のある store への SGD チェーンは拒否");
    // 拒否は store を壊さず、Adam の state は export できる。
    assert!(export_adam_state(&store, &tape.0).unwrap().is_some());
}

/// 履歴・ハイパーパラメータ違反は文書化どおり `AutodiffError::InvalidArgument`（`Backend` に包まない）。
#[test]
fn import_maps_history_and_hyperparameter_violations_to_invalid_argument() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (_, _, state) = chain_train(&dims, 4, &[opt], (1, 2));
    // ハイパーパラメータ違反（beta1 が範囲外）。
    let mut s = model.init_device_param_store(&tape).unwrap();
    let bad = ResidentChainOptimizer::Adam(AdamConfig {
        beta1: 2.0,
        ..AdamConfig::default()
    });
    let r = import_adam_state(&mut s, &tape.0, &bad, &state);
    assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
    // 履歴違反（Adam の履歴がある store で kind を変える）。
    let x = tape.upload_resident(&s, &host_tensor(1, &[4, 6])).unwrap();
    let y = tape.upload_resident(&s, &host_tensor(2, &[4, 2])).unwrap();
    chain_step(&model, &tape, &mut s, &x, &y, &opt);
    let r = import_adam_state(&mut s, &tape.0, &adam_opt(true, 1e-2, 0.0), &state);
    assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
}

/// 正の `step_count` で `beta*_pow_t` が `beta` を超える（到達不能な）state は拒否し、store は不変。
#[test]
fn import_rejects_unreachable_beta_pow_t_for_positive_step_count() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (_, _, state) = chain_train(&dims, 4, &[opt], (1, 2));
    let encode = |v: f64| {
        let bits = v.to_bits();
        let limbs: Vec<f32> = (0..4)
            .map(|i| ((bits >> (16 * i)) & 0xFFFF) as u32 as f32)
            .collect();
        Tensor::new(limbs, &[4]).unwrap()
    };
    for key in ["beta1_pow_t.f64_u16x4", "beta2_pow_t.f64_u16x4"] {
        let mut bad = state.clone();
        bad.insert(key.to_string(), encode(1.0));
        let mut s = model.init_device_param_store(&tape).unwrap();
        let r = import_adam_state(&mut s, &tape.0, &opt, &bad);
        assert!(
            matches!(r, Err(AutodiffError::InvalidArgument(_))),
            "{key}: {r:?}"
        );
        assert!(export_adam_state(&s, &tape.0).unwrap().is_none());
    }
}

#[test]
fn import_rejects_mismatched_state_and_keeps_the_store_unchanged() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (_, _, state) = chain_train(&dims, 4, &[opt], (1, 2));

    let fresh_store = || model.init_device_param_store(&tape).unwrap();
    // kind 違い（AdamW を要求）。
    let mut s = fresh_store();
    let r = import_adam_state(&mut s, &tape.0, &adam_opt(true, 1e-2, 0.0), &state);
    assert!(r.is_err(), "kind 違いは拒否: {r:?}");
    assert!(export_adam_state(&s, &tape.0).unwrap().is_none());

    // スロット数違い（別構成のモデルの state）。
    let (_, _, other) = chain_train(&[6, 4, 3, 2], 4, &[opt], (1, 2));
    let r = import_adam_state(&mut s, &tape.0, &opt, &other);
    assert!(r.is_err(), "スロット数違いは拒否: {r:?}");

    // shape 違い。
    let (_, _, wide) = chain_train(&[6, 5, 2], 4, &[opt], (1, 2));
    let r = import_adam_state(&mut s, &tape.0, &opt, &wide);
    assert!(r.is_err(), "shape 違いは拒否: {r:?}");

    // 巨大な num_slots（DoS 上限）。
    let mut huge = state.clone();
    huge.insert(
        "num_slots.u64_u16x4".to_string(),
        Tensor::new(vec![65535.0, 65535.0, 65535.0, 65535.0], &[4]).unwrap(),
    );
    let r = import_adam_state(&mut s, &tape.0, &opt, &huge);
    assert!(r.is_err(), "巨大 num_slots は拒否: {r:?}");

    // Sgd は拒否。
    let r = import_adam_state(
        &mut s,
        &tape.0,
        &ResidentChainOptimizer::Sgd(SgdConfig::new(0.1)),
        &state,
    );
    assert!(r.is_err());

    // どの失敗後も store は未使用のままで、正しい state は取り込める。
    assert!(export_adam_state(&s, &tape.0).unwrap().is_none());
    import_adam_state(&mut s, &tape.0, &opt, &state).unwrap();
    assert!(export_adam_state(&s, &tape.0).unwrap().is_some());
    // 履歴のある store への再 import は拒否。
    let r = import_adam_state(&mut s, &tape.0, &opt, &state);
    assert!(matches!(r, Err(AutodiffError::InvalidArgument(_))), "{r:?}");
}
