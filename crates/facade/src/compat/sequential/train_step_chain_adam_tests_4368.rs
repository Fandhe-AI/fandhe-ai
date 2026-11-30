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
//! - **例外（CE × Adam／AdamW の実機テストだけ。所有者承認 2026-11-24・決定記録 §13 追加の決定 11。
//!   イシュー #4367）**: 合否は**全 step の loss と勾配**の REQ-2 統一複合判定（[`Judge::LossGrad`]。
//!   式・定数・非有限は fail は `Judge::Req2` と同じ）で決め、**更新後のパラメータは合否に使わず**
//!   観測として全件を集計して出力する（bit 不一致件数・最大の絶対誤差・相対誤差・REQ-2 外れ件数）。
//!   MSE × Adam／AdamW は `Judge::Bits` のまま、SGD × CE も変えない（`Judge::LossGrad` は
//!   MSE の比較関数と SGD を受け付けない）。
//! - **LossGrad の比較の定義**: 各 step で、チェーン側は `read_train_chain_grads`（optimizer 段が
//!   読んだ勾配ワークスペースそのもの）、Tape 側は `param_grads_to_host`（`step_device_param_store_adam`
//!   系へ渡す `Gradients` と同じもの）で、**その step で各経路が実際に更新に使った勾配**を読んで比べる。
//!   2 step 目以降は両経路のパラメータが既に少し違うため、勾配の差には前 step までのパラメータ差が
//!   含まれる（step ごとのパラメータ同期はしない。step 数・構成・入力・lr も選び直さない）。
//! - ホスト `optim::Adam`／`AdamW` による学習との比較は REQ-2 統一複合判定
//!   （`composite_close_f32`。tolerance は変更しない）。
//! - 比較関数は `Device` を引数に取る。CUDA／Metal／ROCm の実機比較は #4369 がこの関数を
//!   `#[ignore]` で再利用する（本ファイルは CPU・CI 実行分のみ）。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::nn::optim::{Adam, AdamConfig, AdamW, AdamWConfig, OptimizerStateDict};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainOptimizer, export_adam_state, import_adam_state,
    read_train_chain_grads, train_step_device_chain_with_optimizer, upload_class_targets,
    validate_train_step_device_chain_with_optimizer,
};
use fandhe_ai_tensor_core::Device;
use fandhe_ai_tensor_core::tolerance::composite_close_f32;

// テスト用ヘルパーは #3251 のチェーンテストと共有する（重複させない）。
use super::train_step_chain_tests_3251::{bits, build_mlp, host_tensor, xorshift_fill};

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

/// 比較の判定方式（#4369）。
/// - `Bits`: bit 一致（NaN のみクラス一致）。両経路が同じカーネルで更新する MSE 向け。
/// - `Req2`: REQ-2 統一複合判定（`composite_close_f32`。非有限値は不合格。tolerance は変えない）。
///   Tape 側の CrossEntropy がホスト計算の経路など、bit 一致が保証されない組み合わせ向け。
///   bit 不一致件数・最大の絶対誤差・相対誤差は**判定より先に**出力する。
/// - `LossGrad`: CE × Adam／AdamW の実機テスト専用（決定記録 §13 追加の決定 11）。合否は全 step の
///   loss と勾配の REQ-2 統一複合判定で決め、更新後のパラメータは観測として集計・出力するだけで
///   合否に使わない（[`LossGradTally`]）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Judge {
    Bits,
    Req2,
    LossGrad,
}

/// 実機の MSE × Adam／AdamW の判定（bit 一致のまま。変更しない）。
pub(super) const MSE_ADAM_DEVICE_JUDGE: Judge = Judge::Bits;
/// 実機の CE × Adam／AdamW の判定（所有者承認 2026-11-24。loss と勾配の REQ-2、パラメータは観測）。
pub(super) const CE_ADAM_DEVICE_JUDGE: Judge = Judge::LossGrad;

/// `Judge::Req2` の集計（比較した要素数・bit 不一致数・最大誤差・判定外れの最初の例）。
#[derive(Default, Debug)]
pub(super) struct Req2Tally {
    pub(super) compared: usize,
    pub(super) bit_mismatch: usize,
    pub(super) max_abs: f64,
    pub(super) max_rel: f64,
    pub(super) first_fail: Option<String>,
    pub(super) fails: usize,
    /// 非有限（NaN・inf）の不一致件数。最大誤差は無限大として集計する。
    pub(super) nonfinite_mismatch: usize,
    /// bit 不一致（NaN のクラス一致は除く）の最初の例。`Judge::Bits` の合否に使う。
    pub(super) first_bit_mismatch: Option<String>,
}

impl Req2Tally {
    pub(super) fn add(&mut self, actual: &[f32], expected: &[f32], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: len");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            self.compared += 1;
            if a.to_bits() != e.to_bits() && !(a.is_nan() && e.is_nan()) {
                self.bit_mismatch += 1;
                self.first_bit_mismatch
                    .get_or_insert_with(|| format!("{what} idx {i}: {a} vs {e}"));
            }
            let diff = (f64::from(a) - f64::from(e)).abs();
            let scale = f64::from(a).abs().max(f64::from(e).abs()).max(1e-12);
            if diff.is_finite() {
                self.max_abs = self.max_abs.max(diff);
                self.max_rel = self.max_rel.max(diff / scale);
            } else if a.to_bits() != e.to_bits() && !(a.is_nan() && e.is_nan()) {
                // 非有限の不一致（NaN と数、inf と有限など）は誤差を無限大として集計する。
                self.nonfinite_mismatch += 1;
                self.max_abs = f64::INFINITY;
                self.max_rel = f64::INFINITY;
            }
            // 非有限値（NaN・inf の不一致を含む）は不合格。
            if !(a.is_finite() && e.is_finite() && composite_close_f32(a, e)) {
                self.fails += 1;
                self.first_fail
                    .get_or_insert_with(|| format!("{what} idx {i}: {a} vs {e}"));
            }
        }
    }

    /// 別の集計を足し込む（構成別の集計から全体の集計を作る。イシュー #4365 の Metal SGD × CE テスト）。
    #[cfg(target_os = "macos")]
    pub(super) fn merge(&mut self, o: &Req2Tally) {
        self.compared += o.compared;
        self.bit_mismatch += o.bit_mismatch;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.max_rel = self.max_rel.max(o.max_rel);
        self.fails += o.fails;
        self.nonfinite_mismatch += o.nonfinite_mismatch;
        if self.first_fail.is_none() {
            self.first_fail.clone_from(&o.first_fail);
        }
        if self.first_bit_mismatch.is_none() {
            self.first_bit_mismatch.clone_from(&o.first_bit_mismatch);
        }
    }

    /// 集計を 1 行で出力する（合否は決めない。`what` は「何の集計か」の見出し）。
    pub(super) fn report(&self, label: &str, what: &str) {
        println!(
            "{label}: {what} compared={} bit_mismatch={} max_abs={:e} max_rel={:e} nonfinite_mismatch={} req2_fails={}",
            self.compared,
            self.bit_mismatch,
            self.max_abs,
            self.max_rel,
            self.nonfinite_mismatch,
            self.fails
        );
    }

    /// bit 一致と REQ-2 の両方の結果を**判定より先に**出力してから、`judge` で合否を決める
    /// （`Bits` は bit 不一致 0 が合格、`Req2` は統一複合判定の外れ 0 が合格）。`LossGrad` は
    /// 3 本の集計を持つ [`LossGradTally::finish`] の専用で、ここへ渡すのは誤用（panic）。
    fn finish(&self, label: &str, judge: Judge) {
        self.report(label, &format!("judge={judge:?}"));
        match judge {
            Judge::LossGrad => panic!("{label}: Judge::LossGrad は LossGradTally::finish 専用"),
            Judge::Bits => assert_eq!(
                self.bit_mismatch, 0,
                "{label}: bit 不一致 {:?}",
                self.first_bit_mismatch
            ),
            Judge::Req2 => assert_eq!(self.fails, 0, "{label}: REQ-2 外れ {:?}", self.first_fail),
        }
    }
}

/// `Judge::LossGrad` の集計（決定記録 §13 追加の決定 11）。loss と勾配が**合否に使う**集計、パラメータは
/// **観測だけ**の集計で、`finish` は 3 本すべてを出力してから loss と勾配の REQ-2 外れだけで合否を決める。
#[derive(Default, Debug)]
pub(super) struct LossGradTally {
    pub(super) loss: Req2Tally,
    pub(super) grad: Req2Tally,
    pub(super) params: Req2Tally,
}

impl LossGradTally {
    /// 3 本の集計を**判定より先にすべて出力**し、loss と勾配の外れ（非有限を含む）が 1 件でもあれば
    /// panic する。パラメータの外れは件数を出力するだけで合否に影響しない。
    pub(super) fn finish(&self, label: &str) {
        self.loss.report(label, "[judged] loss");
        self.grad.report(label, "[judged] grad");
        self.params.report(label, "[observed, not judged] params");
        if let Some(first) = &self.params.first_fail {
            println!("{label}: [observed] params first REQ-2 miss: {first}");
        }
        assert!(
            self.loss.fails == 0 && self.grad.fails == 0,
            "{label}: REQ-2 外れ loss={} grad={} (loss {:?} / grad {:?})",
            self.loss.fails,
            self.grad.fails,
            self.loss.first_fail,
            self.grad.first_fail
        );
    }
}

/// 2 つの列を集計へ積む（合否は `Req2Tally::finish` が `judge` に従って出力後に決める）。
fn judge_slices(
    _judge: Judge,
    tally: &mut Req2Tally,
    actual: &[f32],
    expected: &[f32],
    what: &str,
) {
    tally.add(actual, expected, what);
}

/// 実測ログ用の構成ラベル（optimizer の種類・weight_decay・学習率）。lr が step ごとに変わる列は
/// 最小〜最大を示す。
fn opts_label(opts: &[ResidentChainOptimizer]) -> String {
    let one = |o: &ResidentChainOptimizer| match o {
        ResidentChainOptimizer::Adam(c) => ("Adam", c.weight_decay, c.lr),
        ResidentChainOptimizer::AdamW(c) => ("AdamW", c.weight_decay, c.lr),
        ResidentChainOptimizer::Sgd(c) => ("Sgd", c.weight_decay, c.lr),
        _ => ("other", f32::NAN, f32::NAN),
    };
    let (name, wd, _) = one(&opts[0]);
    let lrs: Vec<f32> = opts.iter().map(|o| one(o).2).collect();
    let lo = lrs.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = lrs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    format!("{name} wd={wd} lr={lo}..{hi} steps={}", opts.len())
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
    chain_step_between(model, tape, store, x, y, opt, &mut || {})
}

/// [`chain_step`] の、チェーン区間の直後（loss の読み出し前）に `between` を挟める版（実機の
/// 待ち回数の計測用。`TrainStepLoss` を公開面へ出さないため、読み出しまでをここで完結させる）。
fn chain_step_between(
    model: &Sequential,
    tape: &Tape,
    store: &mut DeviceParamStore,
    x: &ResidentTensor,
    y: &ResidentTensor,
    opt: &ResidentChainOptimizer,
    between: &mut dyn FnMut(),
) -> f32 {
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let steps = model.build_device_chain_steps(&leaves).unwrap();
    let handle = train_step_device_chain_with_optimizer(
        store,
        &tape.0,
        &x.0,
        &y.0,
        &steps,
        opt,
        ResidentChainLoss::Mse,
    )
    .unwrap();
    between();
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
/// 全パラメータの一致（`judge`）を確かめる。実機テスト（#4369）が再利用する。
pub(super) fn compare_chain_with_tape_adam(
    device: Device,
    judge: Judge,
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
) {
    assert_ne!(
        judge,
        Judge::LossGrad,
        "Judge::LossGrad は CE × Adam／AdamW 専用（MSE は bit 一致のまま）"
    );
    let mut tally = Req2Tally::default();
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
        judge_slices(
            judge,
            &mut tally,
            &[loss_a],
            &[loss_b],
            &format!("{dims:?} step {step} loss"),
        );
        let pa = tape_a.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape_a.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            judge_slices(
                judge,
                &mut tally,
                &flat(a),
                &flat(b),
                &format!("{dims:?} step {step} param {i}"),
            );
        }
    }
    tally.finish(
        &format!("MSE {device:?} {dims:?} batch {batch} {}", opts_label(opts)),
        judge,
    );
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
                Judge::Bits,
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
                Judge::Bits,
                &[96, 64, 32, 10],
                64,
                &constant_lr(decoupled, 5e-3, wd, 3),
            );
        }
    }
}

/// 末尾活性化（ReLU／Sigmoid／Tanh。#4373）つきのモデルを Adam／AdamW で複数 step 学習し、同一デバイスの
/// Tape 参照と bit 一致することを確かめる（内部入口のみ。公開入口は末尾活性化を拒否する）。
#[test]
fn cpu_adam_chain_with_final_activation_matches_tape_path_bit_exact() {
    for decoupled in [false, true] {
        for kind in 0..3 {
            let dims = [24usize, 16, 6];
            let base = build_mlp(&dims);
            let (model, last_act) = match kind {
                0 => (base.add_relu(), Activation::Relu),
                1 => (base.add_sigmoid(), Activation::Sigmoid),
                _ => (base.add_tanh(), Activation::Tanh),
            };
            let (batch, opts) = (8usize, constant_lr(decoupled, 1e-2, 1e-2, 3));
            let x = host_tensor(21, &[batch, dims[0]]);
            let y = host_tensor(22, &[batch, dims[2]]);
            let tape = crate::tape_for(Device::Cpu).unwrap();
            let mut store_a = model.init_device_param_store(&tape).unwrap();
            let mut store_b = model.init_device_param_store(&tape).unwrap();
            let x_res = tape.upload_resident(&store_a, &x).unwrap();
            let y_res = tape.upload_resident(&store_a, &y).unwrap();
            for (step, opt) in opts.iter().enumerate() {
                // `build_device_chain_steps` は末尾活性化を扱わない（predict 系と共用）ため steps を直接組む。
                let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
                let acts = [Activation::Relu, last_act];
                let steps: Vec<_> = acts
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (&leaves[2 * i], Some(&leaves[2 * i + 1]), *a))
                    .collect();
                let handle = train_step_device_chain_with_optimizer(
                    &mut store_a,
                    &tape.0,
                    &x_res.0,
                    &y_res.0,
                    &steps,
                    opt,
                    ResidentChainLoss::Mse,
                )
                .unwrap();
                drop(steps);
                drop(leaves);
                let la = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
                let lb = tape_step(Device::Cpu, &model, &mut store_b, &x, &y, opt);
                assert_eq!(la.to_bits(), lb.to_bits(), "kind {kind} step {step} loss");
                let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
                let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
                assert_eq!(pa.len(), pb.len());
                for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
                    assert_bits_or_nan_class(
                        &bits(a),
                        &bits(b),
                        &format!("decoupled {decoupled} kind {kind} step {step} param {i}"),
                    );
                }
            }
        }
    }
}

/// 末尾活性化（ReLU／Sigmoid／Tanh。#4373）つきの CrossEntropy を Adam／AdamW で学習し、loss と更新に使った
/// 勾配を同一デバイスの Tape 参照と比べる。合否は `Judge::LossGrad`（全 step の loss と勾配が REQ-2 統一複合判定に
/// 収まること）で、bit 一致は合否に使わない（bit 不一致件数は観測として出力される）。
#[test]
fn cpu_ce_adam_chain_with_final_activation_matches_tape_path() {
    for decoupled in [false, true] {
        for last in [Activation::Relu, Activation::Sigmoid, Activation::Tanh] {
            let opts = constant_lr(decoupled, 1e-2, 1e-2, 3);
            compare_ce_chain_with_tape_final(
                Device::Cpu,
                Judge::LossGrad,
                &[24, 16, 5],
                8,
                &opts,
                Some(last),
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
            Judge::Bits,
            &[7, 13, 5],
            1,
            &constant_lr(decoupled, 1e-2, 1e-2, 3),
        );
        compare_chain_with_tape_adam(
            Device::Cpu,
            Judge::Bits,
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
        compare_chain_with_tape_adam(Device::Cpu, Judge::Bits, &[32, 16, 4], 8, &opts);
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
/// bit 一致する（同じバッチ列。shuffle・callback なしの範囲に限る）。`decoupled` は AdamW（true）／Adam（false）で、
/// 呼び出し側が optimizer ごとに独立したケースとして実行する（片方の panic でもう片方が比較されない事態を避ける）。
pub(super) fn carry_over_adam_bit_exact(device: Device, decoupled: bool) {
    let dims = [24usize, 16, 8, 4];
    let (n, m) = (3usize, 2usize);
    {
        let opts: Vec<_> = (0..n + m)
            .map(|i| adam_opt(decoupled, if i < n { 1e-2 } else { 4e-3 }, 1e-2))
            .collect();
        let x = host_tensor(41, &[8, dims[0]]);
        let y = host_tensor(42, &[8, 4]);
        let model = build_mlp(&dims);
        let tape = crate::tape_for(device).expect("実機が必要");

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

        let tally = tally_carry_over(&loss_a, &loss_c, &params_b, &params_c);
        tally.finish(
            &format!("carry-over {device:?} {}", opts_label(&opts)),
            Judge::Bits,
        );
    }
}

/// 持ち越し比較の損失（各 step）と全パラメータを 1 つの `Req2Tally` へ積む。最初の不一致で止めず全要素を集計し、
/// 合否は呼び出し側が `finish`（出力してから判定）で決める。要素列（損失列・各パラメータ）の長さの不一致は従来どおり即失敗にする。
/// パラメータ数の不一致も即失敗にする（以前は `zip` で短い方に合わせ、余分なテンソルを比較していなかった）。
fn tally_carry_over(
    loss_carry: &[f32],
    loss_cont: &[f32],
    params_carry: &[Tensor<f32>],
    params_cont: &[Tensor<f32>],
) -> Req2Tally {
    let mut tally = Req2Tally::default();
    tally.add(loss_carry, loss_cont, "carry-over loss");
    assert_eq!(
        params_carry.len(),
        params_cont.len(),
        "carry-over params: 個数"
    );
    for (i, (a, b)) in params_carry.iter().zip(params_cont).enumerate() {
        tally.add(&flat(a), &flat(b), &format!("carry-over param {i}"));
    }
    tally
}

/// 故意に不一致を作った入力でも全要素を集計し、`finish` が出力後に失敗する（最初の不一致で止まらない）。
#[test]
fn carry_over_tally_counts_every_mismatch_before_failing() {
    let t = |v: &[f32]| Tensor::from_slice(v, &[v.len()]).unwrap();
    let tally = tally_carry_over(
        &[1.0, 2.0, 3.0],
        &[1.0, 2.5, 3.5],
        &[t(&[1.0, 2.0]), t(&[4.0, 5.0])],
        &[t(&[1.5, 2.0]), t(&[4.0, 6.0])],
    );
    assert_eq!((tally.compared, tally.bit_mismatch), (7, 4));
    assert!(tally.max_abs >= 1.0);
    let r = std::panic::catch_unwind(|| tally.finish("self-test carry", Judge::Bits));
    assert!(r.is_err(), "bit 不一致があれば Judge::Bits は失敗する");
    // ビット表現の異なる NaN 同士でもクラス一致として不一致に数えず、`Judge::Bits` は通る。
    let (nan_a, nan_b) = (f32::from_bits(0x7fc0_0001), f32::from_bits(0xffc0_0002));
    assert!(nan_a.is_nan() && nan_b.is_nan() && nan_a.to_bits() != nan_b.to_bits());
    let ok = tally_carry_over(&[nan_a], &[nan_b], &[t(&[nan_a])], &[t(&[nan_b])]);
    assert_eq!((ok.compared, ok.bit_mismatch), (2, 0));
    ok.finish("self-test carry NaN", Judge::Bits);
    // 損失列の長さ・パラメータの要素数・パラメータ数の違いは即失敗。
    assert!(std::panic::catch_unwind(|| tally_carry_over(&[1.0], &[1.0, 2.0], &[], &[])).is_err());
    let one = [t(&[1.0])];
    let longer = [t(&[1.0, 2.0])];
    let two = [t(&[1.0]), t(&[2.0])];
    let fails = |a: &[Tensor<f32>], b: &[Tensor<f32>]| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tally_carry_over(&[], &[], a, b);
        }))
        .is_err()
    };
    assert!(fails(&one, &longer));
    assert!(fails(&one, &two) && fails(&two, &one));
}

#[test]
fn cpu_adam_state_carries_over_to_a_fresh_store_bit_exact() {
    carry_over_adam_bit_exact(Device::Cpu, false);
    carry_over_adam_bit_exact(Device::Cpu, true);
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
        ResidentChainLoss::Mse,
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

/// state 辞書の `u16x4` 符号化（下位から 16bit ずつ 4 語。ホストの `state_dict()` と同じ）。
fn encode_u16x4(bits: u64) -> Tensor<f32> {
    let limbs: Vec<f32> = (0..4)
        .map(|i| ((bits >> (16 * i)) & 0xFFFF) as u32 as f32)
        .collect();
    Tensor::new(limbs, &[4]).unwrap()
}

/// 1 step 進めた state の `step_count`・`beta*_pow_t` を差し替えた state を作る。
fn with_counters(
    base: &std::collections::HashMap<String, Tensor<f32>>,
    step_count: u64,
    beta1_pow_t: f64,
    beta2_pow_t: f64,
) -> std::collections::HashMap<String, Tensor<f32>> {
    let mut s = base.clone();
    s.insert("step_count.u64_u16x4".to_string(), encode_u16x4(step_count));
    s.insert(
        "beta1_pow_t.f64_u16x4".to_string(),
        encode_u16x4(beta1_pow_t.to_bits()),
    );
    s.insert(
        "beta2_pow_t.f64_u16x4".to_string(),
        encode_u16x4(beta2_pow_t.to_bits()),
    );
    s
}

/// ホストの更新（`pow_t *= beta as f64` の逐次丸め）を `n` 回再現した値。
fn replay_pow(beta: f32, n: u64) -> f64 {
    let mut p = 1.0f64;
    for _ in 0..n {
        let next = p * beta as f64;
        if next == p {
            break;
        }
        p = next;
    }
    p
}

/// 外部由来の二次モーメント `v` が負なら転送前に `InvalidArgument` で拒否する（`sqrt(v)` が NaN に
/// なり次回更新で重みを NaN に上書きしうるため。A03）。`-0.0`・NaN・`+inf` はホスト `Adam` の
/// `load_state_dict`（バッファ値を検証せず bit 単位で復元する契約）と同じく受理する。`m` は符号を問わない。
#[test]
fn import_rejects_negative_second_moment_and_follows_the_host_value_contract() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (_, _, state) = chain_train(&dims, 4, &[opt], (1, 2));
    let with_v = |slot: usize, idx: usize, value: f32| {
        let mut s = state.clone();
        let key = format!("state.{slot}.v");
        let t = s.get(&key).unwrap();
        let mut data = flat(t);
        data[idx] = value;
        s.insert(key, Tensor::new(data, t.shape()).unwrap());
        s
    };
    for (slot, bad) in [(0usize, -1.0f32), (2, -1e-30), (3, f32::NEG_INFINITY)] {
        let mut s = model.init_device_param_store(&tape).unwrap();
        let r = import_adam_state(&mut s, &tape.0, &opt, &with_v(slot, 0, bad));
        assert!(
            matches!(r, Err(AutodiffError::InvalidArgument(_))),
            "slot {slot} v={bad}: {r:?}"
        );
        // 拒否は転送前で、store は未使用のまま（正しい state は取り込める）。
        assert!(export_adam_state(&s, &tape.0).unwrap().is_none());
        import_adam_state(&mut s, &tape.0, &opt, &state).unwrap();
    }
    for ok in [-0.0f32, f32::NAN, f32::INFINITY] {
        let mut s = model.init_device_param_store(&tape).unwrap();
        import_adam_state(&mut s, &tape.0, &opt, &with_v(0, 0, ok)).unwrap();
    }
    // `m` は符号を問わない。
    let mut s = model.init_device_param_store(&tape).unwrap();
    let mut m_neg = state.clone();
    let t = m_neg.get("state.0.m").unwrap();
    let mut data = flat(t);
    data[0] = -3.0;
    m_neg.insert(
        "state.0.m".to_string(),
        Tensor::new(data, t.shape()).unwrap(),
    );
    import_adam_state(&mut s, &tape.0, &opt, &m_neg).unwrap();
}

/// `beta*_pow_t` は `step_count` 回の逐次積（`pow_t *= beta` の f64 丸め）と厳密一致しなければ
/// 拒否する（許容誤差なし）。`step_count == 1` では `beta` ちょうど。
#[test]
fn import_requires_beta_pow_t_to_match_the_step_count_exactly() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (b1, b2) = (0.9f32, 0.999f32);
    let (_, _, base) = chain_train(&dims, 4, &[opt], (1, 2));
    let try_import = |state: &std::collections::HashMap<String, Tensor<f32>>| {
        let mut s = model.init_device_param_store(&tape).unwrap();
        let r = import_adam_state(&mut s, &tape.0, &opt, state);
        let imported = export_adam_state(&s, &tape.0).unwrap().is_some();
        (r, imported)
    };
    // 一致（step_count 1・2・50・10000）は受理。
    for n in [1u64, 2, 50, 10_000] {
        let st = with_counters(&base, n, replay_pow(b1, n), replay_pow(b2, n));
        let (r, imported) = try_import(&st);
        assert!(r.is_ok() && imported, "n={n}: {r:?}");
    }
    // `step_count == 1` で pow_t == 0（beta より小さい）・1.0（超過）は拒否。
    for (p1, p2) in [(0.0, b2 as f64), (1.0, b2 as f64), (b1 as f64, 0.0)] {
        let (r, imported) = try_import(&with_counters(&base, 1, p1, p2));
        assert!(
            matches!(r, Err(AutodiffError::InvalidArgument(_))) && !imported,
            "{p1} {p2}: {r:?}"
        );
    }
    // 1 ulp ずれても拒否（許容誤差なし）。
    let exact = replay_pow(b1, 50);
    for bad in [
        f64::from_bits(exact.to_bits() + 1),
        f64::from_bits(exact.to_bits() - 1),
    ] {
        let (r, imported) = try_import(&with_counters(&base, 50, bad, replay_pow(b2, 50)));
        assert!(r.is_err() && !imported, "ulp ずれ {bad}: {r:?}");
    }
    // step_count と食い違う（ステップ数 3 の値を step_count 2 として渡す）。
    let (r, _) = try_import(&with_counters(
        &base,
        2,
        replay_pow(b1, 3),
        replay_pow(b2, 3),
    ));
    assert!(r.is_err(), "{r:?}");
    // アンダーフローで固定点（最小の非正規数。`next == cur`）に達した後は、step_count が再現の上限を
    // 超えても固定点の値と厳密一致する値だけを受理する（0.0 や別の小さい値は拒否）。
    let huge = 3_000_000u64;
    let fixed = replay_pow(b1, huge);
    assert!(fixed > 0.0 && fixed < 1e-300, "{fixed}");
    let (r, imported) = try_import(&with_counters(&base, huge, fixed, replay_pow(b2, huge)));
    assert!(r.is_ok() && imported, "{r:?}");
    for bad in [0.0, 1e-300] {
        let (r, _) = try_import(&with_counters(&base, huge, bad, replay_pow(b2, huge)));
        assert!(r.is_err(), "固定点と食い違う値 {bad} は拒否: {r:?}");
    }
}

/// `beta1 = -0.0`（beta の検証を通る）の `pow_t` は符号が交互に変わる。ホストを実際に N step 回した
/// `state_dict()` を奇数・偶数 step の両方で受理し、符号を反転した state も受理して書き出しを正規化する。
#[test]
fn import_follows_the_host_for_negative_zero_beta() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = ResidentChainOptimizer::Adam(AdamConfig {
        beta1: -0.0,
        lr: 1e-2,
        ..AdamConfig::default()
    });
    for n in [1usize, 2, 3, 4] {
        let opts = vec![opt; n];
        let run = host_train(&dims, 4, &opts, (1, 2));
        let mut s = model.init_device_param_store(&tape).unwrap();
        import_adam_state(&mut s, &tape.0, &opt, &run.state).unwrap();
        let back = export_adam_state(&s, &tape.0).unwrap().unwrap();
        let key = "beta1_pow_t.f64_u16x4";
        assert_eq!(bits(&back[key]), bits(&run.state[key]), "n={n}");
        // ゼロの符号を反転した state も受理され、書き出しは復元先の設定の符号へ正規化される。
        let host_pow = f64::from_bits(
            (0..4)
                .map(|i| (run.state[key].contiguous().as_slice().unwrap()[i] as u64) << (16 * i))
                .sum::<u64>(),
        );
        let flipped = f64::from_bits(host_pow.to_bits() ^ (1 << 63));
        let flipped_state =
            with_counters(&run.state, n as u64, flipped, replay_pow(0.999, n as u64));
        let mut s2 = model.init_device_param_store(&tape).unwrap();
        import_adam_state(&mut s2, &tape.0, &opt, &flipped_state).unwrap();
        let back2 = export_adam_state(&s2, &tape.0).unwrap().unwrap();
        assert_eq!(bits(&back2[key]), bits(&run.state[key]), "n={n} 正規化");
    }
}

/// ホスト `Adam`／`AdamW` を実際に N step 進めた `state_dict()` は（`pow_t` の逐次丸めを含め）
/// そのまま受理される（ホストに途中で beta を変える経路は無く、逐次積が `step_count` と一致する）。
#[test]
fn import_accepts_a_host_adam_state_after_many_steps() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    for decoupled in [false, true] {
        let opts: Vec<_> = (0..40).map(|_| adam_opt(decoupled, 1e-2, 1e-2)).collect();
        let run = host_train(&dims, 4, &opts, (1, 2));
        let mut s = model.init_device_param_store(&tape).unwrap();
        import_adam_state(&mut s, &tape.0, &opts[0], &run.state).unwrap();
        let back = export_adam_state(&s, &tape.0).unwrap().unwrap();
        for key in [
            "step_count.u64_u16x4",
            "beta1_pow_t.f64_u16x4",
            "beta2_pow_t.f64_u16x4",
        ] {
            assert_eq!(bits(&back[key]), bits(&run.state[key]), "{key}");
        }
    }
}

// ---- CrossEntropy × optimizer 選択入口（決定記録 §9 段階 1。#4363 × #4368） ----

fn ce_targets(seed: u64, batch: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = xorshift_fill(seed, batch)
        .iter()
        .map(|f| (((f + 0.5) * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[batch]).unwrap()
}

/// 新入口（損失 `CrossEntropyMean`）のチェーンと、同一デバイス（`device`）の Tape 参照
/// （`cross_entropy_loss` → `step_device_param_store_adam`／`_adamw`／SGD）
/// を `judge` で比べる。実機テスト（#4369）が再利用する。
///
/// `Judge::LossGrad`（Adam／AdamW 専用。SGD を含む `opts` は panic）では、各 step で両経路が**その step
/// で実際に更新に使った勾配**（チェーンは勾配ワークスペース、Tape は `step_device_param_store_adam` 系へ
/// 渡す `Gradients`）も読み戻して比べる。比べる勾配は 2 step 目以降、前 step までのパラメータ差を含む
/// （パラメータは同期しない）。合否は loss と勾配で決め、更新後のパラメータは観測の集計だけ。
pub(super) fn compare_ce_chain_with_tape(
    device: Device,
    judge: Judge,
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
) {
    compare_ce_chain_with_tape_final(device, judge, dims, batch, opts, None);
}

/// [`compare_ce_chain_with_tape`] の本体。`final_act` が `Some` なら最終層の後に末尾活性化（#4373）を足し、
/// チェーンの steps は `build_device_chain_steps`（末尾活性化を扱わない）ではなく明示した列で組む。
pub(super) fn compare_ce_chain_with_tape_final(
    device: Device,
    judge: Judge,
    dims: &[usize],
    batch: usize,
    opts: &[ResidentChainOptimizer],
    final_act: Option<Activation>,
) {
    let lg_mode = judge == Judge::LossGrad;
    assert!(
        !lg_mode
            || opts.iter().all(|o| matches!(
                o,
                ResidentChainOptimizer::Adam(_) | ResidentChainOptimizer::AdamW(_)
            )),
        "Judge::LossGrad は Adam／AdamW 専用（SGD × CE は判定を変えない）"
    );
    let mut tally = Req2Tally::default();
    let mut lg = LossGradTally::default();
    let model = match final_act {
        None => build_mlp(dims),
        Some(Activation::Relu) => build_mlp(dims).add_relu(),
        Some(Activation::Sigmoid) => build_mlp(dims).add_sigmoid(),
        Some(Activation::Tanh) => build_mlp(dims).add_tanh(),
        Some(other) => panic!("unsupported final activation {other:?}"),
    };
    let classes = *dims.last().unwrap();
    let x = host_tensor(31, &[batch, dims[0]]);
    let targets = ce_targets(32, batch, classes);
    let tape = crate::tape_for(device).expect("実機が必要");
    let mut store_a = model.init_device_param_store(&tape).unwrap();
    let mut store_b = model.init_device_param_store(&tape).unwrap();
    let x_res = tape.upload_resident(&store_a, &x).unwrap();
    let y_res = upload_class_targets(&store_a, &tape.0, &targets, classes, batch).unwrap();
    for (step, opt) in opts.iter().enumerate() {
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let chain_steps: Vec<_> = match final_act {
            None => model.build_device_chain_steps(&leaves).unwrap(),
            Some(last) => {
                let n = dims.len() - 1;
                (0..n)
                    .map(|i| {
                        let act = if i + 1 == n { last } else { Activation::Relu };
                        (&leaves[2 * i], Some(&leaves[2 * i + 1]), act)
                    })
                    .collect()
            }
        };
        let handle = train_step_device_chain_with_optimizer(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &chain_steps,
            opt,
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        drop(chain_steps);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        // LossGrad: optimizer 段が読んだ勾配ワークスペースを、この step の更新直後に読み戻す。
        let grads_a = if lg_mode {
            Some(
                read_train_chain_grads(&store_a, &tape.0)
                    .unwrap()
                    .expect("チェーンを 1 step 走らせた直後は勾配ワークスペースがある"),
            )
        } else {
            None
        };

        let tape_b = crate::tape_for(device).unwrap();
        let xv = tape_b.var_no_grad(&x);
        let pred = model.forward_resident(&tape_b, &xv, &mut store_b).unwrap();
        let loss = pred
            .cross_entropy_loss(&targets, 1, Reduction::Mean)
            .unwrap();
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        // LossGrad: 更新に渡す `Gradients` と同じ勾配を、更新の前に読み戻す（呼び出し窓は更新前）。
        let grads_b = if lg_mode {
            Some(tape_b.param_grads_to_host(&store_b, &grads).unwrap())
        } else {
            None
        };
        match opt {
            ResidentChainOptimizer::Adam(c) => {
                tape_b.step_device_param_store_adam(&mut store_b, &grads, c)
            }
            ResidentChainOptimizer::AdamW(c) => {
                tape_b.step_device_param_store_adamw(&mut store_b, &grads, c)
            }
            ResidentChainOptimizer::Sgd(c) => {
                tape_b.step_device_param_store(&mut store_b, &grads, c)
            }
            _ => unreachable!("テストが使う optimizer は Sgd／Adam／AdamW のみ"),
        }
        .unwrap();
        judge_slices(
            judge,
            if lg_mode { &mut lg.loss } else { &mut tally },
            &[loss_a],
            &[loss_b],
            &format!("CE {dims:?} step {step} loss"),
        );
        if let (Some(ga), Some(gb)) = (&grads_a, &grads_b) {
            assert_eq!(ga.len(), gb.len(), "勾配の slot 数");
            for (i, (a, b)) in ga.iter().zip(gb).enumerate() {
                judge_slices(
                    judge,
                    &mut lg.grad,
                    &flat(a),
                    &flat(b),
                    &format!("CE {dims:?} step {step} grad {i}"),
                );
            }
        }
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            judge_slices(
                judge,
                if lg_mode { &mut lg.params } else { &mut tally },
                &flat(a),
                &flat(b),
                &format!("CE {dims:?} step {step} param {i}"),
            );
        }
    }
    let label = format!("CE {device:?} {dims:?} batch {batch} {}", opts_label(opts));
    if lg_mode {
        lg.finish(&label);
    } else {
        tally.finish(&label, judge);
    }
}

#[test]
fn cpu_ce_chain_via_optimizer_entry_matches_tape_path_bit_exact() {
    let sgd = ResidentChainOptimizer::Sgd(SgdConfig {
        lr: 0.05,
        momentum: 0.9,
        dampening: 0.1,
        weight_decay: 1e-3,
        nesterov: false,
    });
    for opts in [
        constant_lr(false, 1e-2, 0.0, 4),
        constant_lr(false, 1e-2, 1e-2, 3),
        constant_lr(true, 1e-2, 1e-2, 4),
        vec![sgd; 3],
    ] {
        compare_ce_chain_with_tape(Device::Cpu, Judge::Bits, &[24, 16, 8, 5], 8, &opts);
        compare_ce_chain_with_tape(Device::Cpu, Judge::Bits, &[7, 13, 5], 1, &opts);
    }
}

/// CE 固有の検証（生の f32 入力・クラス数と最終層の幅の不一致・形状違い）は新入口の事前検証・
/// 実行の両方で働き、拒否は store を変えない。MSE 入力に CE 損失（またはその逆）も拒否する。
#[test]
fn ce_specific_validation_applies_to_the_optimizer_entry() {
    let dims = [6usize, 4, 3];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let mut store = model.init_device_param_store(&tape).unwrap();
    let x = tape
        .upload_resident(&store, &host_tensor(1, &[5, 6]))
        .unwrap();
    let raw = tape.upload_resident(&store, &host_tensor(2, &[5])).unwrap();
    let mse_y = tape
        .upload_resident(&store, &host_tensor(2, &[5, 3]))
        .unwrap();
    let wrong_c = upload_class_targets(&store, &tape.0, &ce_targets(3, 5, 2), 2, 5).unwrap();
    let ok_y = upload_class_targets(&store, &tape.0, &ce_targets(3, 5, 3), 3, 5).unwrap();
    let opt = adam_opt(false, 1e-2, 0.0);
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let steps = model.build_device_chain_steps(&leaves).unwrap();
    let ce = ResidentChainLoss::CrossEntropyMean;
    for (y, what) in [(&raw.0, "raw"), (&wrong_c, "wrong C"), (&mse_y.0, "mse y")] {
        let v = validate_train_step_device_chain_with_optimizer(
            &store, &tape.0, &x.0, y, &steps, &opt, ce,
        );
        assert!(v.is_err(), "{what}: validate");
        let r =
            train_step_device_chain_with_optimizer(&mut store, &tape.0, &x.0, y, &steps, &opt, ce);
        assert!(r.is_err(), "{what}: run");
        assert!(export_adam_state(&store, &tape.0).unwrap().is_none());
    }
    // 検証済みハンドルは MSE 損失では受理されない。
    let v = validate_train_step_device_chain_with_optimizer(
        &store,
        &tape.0,
        &x.0,
        &ok_y,
        &steps,
        &opt,
        ResidentChainLoss::Mse,
    );
    assert!(v.is_err(), "CE ハンドルを MSE で使えない");
    validate_train_step_device_chain_with_optimizer(&store, &tape.0, &x.0, &ok_y, &steps, &opt, ce)
        .unwrap();
}

/// 自経路（チェーン）で作った状態は、beta1／beta2 が個別に `±0.0` でも step 数によらず
/// export → import → 再 export で bit 一致する（Adam・AdamW）。
#[test]
fn self_generated_state_round_trips_for_signed_zero_betas() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    for (b1, b2) in [(0.0f32, 0.999f32), (-0.0, 0.999), (0.9, -0.0), (-0.0, 0.0)] {
        for decoupled in [false, true] {
            let opt = if decoupled {
                ResidentChainOptimizer::AdamW(AdamWConfig {
                    beta1: b1,
                    beta2: b2,
                    ..AdamWConfig::default()
                })
            } else {
                ResidentChainOptimizer::Adam(AdamConfig {
                    beta1: b1,
                    beta2: b2,
                    ..AdamConfig::default()
                })
            };
            for n in 1..=4usize {
                let (_, _, state) = chain_train(&dims, 4, &vec![opt; n], (1, 2));
                let mut s = model.init_device_param_store(&tape).unwrap();
                import_adam_state(&mut s, &tape.0, &opt, &state).unwrap();
                let back = export_adam_state(&s, &tape.0).unwrap().unwrap();
                for (k, v) in &state {
                    assert_eq!(bits(v), bits(&back[k]), "{k} b1={b1:?} b2={b2:?} n={n}");
                }
            }
        }
    }
}

/// 外部由来の state のキー集合は、キー名を複製する `decode_state_dict` の前に件数と存在で検証する
/// （余剰・長大キー・欠落・kind 違い）。いずれも `InvalidArgument`・store 不変で、エラーメッセージに
/// 外部のキー文字列を含めない。
#[test]
fn import_rejects_wrong_key_sets_before_decoding_without_echoing_keys() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    let opt = adam_opt(false, 1e-2, 0.0);
    let (_, _, base) = chain_train(&dims, 4, &[opt], (1, 2));
    let t0 = Tensor::new(vec![0.0f32], &[1]).unwrap();
    let extra = |s: &mut std::collections::HashMap<String, Tensor<f32>>, key: String| {
        s.insert(key, t0.clone());
    };
    type Case = (
        &'static str,
        std::collections::HashMap<String, Tensor<f32>>,
        ResidentChainOptimizer,
    );
    let mut cases: Vec<Case> = Vec::new();
    // num_slots == 0 + 余剰キー多数（旧: 5 + 2L 個まで通る穴）。
    let mut zero = base.clone();
    zero.retain(|k, _| !k.starts_with("state."));
    zero.insert("num_slots.u64_u16x4".to_string(), encode_u16x4(0));
    let mut many = zero.clone();
    for i in 0..9 {
        extra(&mut many, format!("EXTRA_KEY_{i}"));
    }
    cases.push(("zero slots + many extras", many, opt));
    // num_slots == 0 + 長大キー 1 個（1 MiB）。
    let mut long = zero.clone();
    extra(&mut long, format!("EXTRA_KEY_{}", "x".repeat(1 << 20)));
    cases.push(("zero slots + 1MiB key", long, opt));
    // n == layout + 余剰 1 個。
    let mut plus = base.clone();
    extra(&mut plus, "EXTRA_KEY_PLUS".to_string());
    cases.push(("n==layout + 1 extra", plus, opt));
    // n == layout + 欠落 1 個（余剰 1 個で件数だけ一致）。
    let mut swapped = base.clone();
    swapped.remove("state.3.v");
    extra(&mut swapped, "EXTRA_KEY_SWAP".to_string());
    cases.push(("n==layout, 1 missing + 1 extra", swapped, opt));
    // 欠落のみ。
    let mut missing = base.clone();
    missing.remove("state.0.m");
    cases.push(("missing", missing, opt));
    // kind 違い（Adam の state を AdamW へ）。
    cases.push(("kind mismatch", base.clone(), adam_opt(true, 1e-2, 0.0)));
    for (what, st, o) in cases {
        let mut s = model.init_device_param_store(&tape).unwrap();
        let err = import_adam_state(&mut s, &tape.0, &o, &st).unwrap_err();
        assert!(
            matches!(err, AutodiffError::InvalidArgument(_)),
            "{what}: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            !msg.contains("EXTRA_KEY"),
            "{what}: キー文字列を含む: {}",
            &msg[..msg.len().min(200)]
        );
        assert!(
            msg.len() < 1000,
            "{what}: メッセージが長い（{} 文字）",
            msg.len()
        );
        assert!(
            export_adam_state(&s, &tape.0).unwrap().is_none(),
            "{what}: store 不変"
        );
        import_adam_state(&mut s, &tape.0, &opt, &base).unwrap();
    }
}

/// beta の符号付きゼロの切り替えは、Tape 入口もチェーンも main と同じ `!=` の共有ガードだけを通り、
/// どちらでも成功する（beta・weight_decay とも。eps は `> 0` が要求されるため対象外）。
#[test]
fn signed_zero_switch_succeeds_on_both_tape_and_chain() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let x = host_tensor(1, &[4, 6]);
    let y = host_tensor(2, &[4, 2]);
    let cfg = |decoupled: bool, beta1: f32, wd: f32| {
        if decoupled {
            ResidentChainOptimizer::AdamW(AdamWConfig {
                beta1,
                weight_decay: wd,
                ..AdamWConfig::default()
            })
        } else {
            ResidentChainOptimizer::Adam(AdamConfig {
                beta1,
                weight_decay: wd,
                ..AdamConfig::default()
            })
        }
    };
    for decoupled in [false, true] {
        for (first, second) in [
            (cfg(decoupled, 0.0, 0.0), cfg(decoupled, -0.0, 0.0)),
            (cfg(decoupled, -0.0, 0.0), cfg(decoupled, 0.0, 0.0)),
            (cfg(decoupled, 0.9, 0.0), cfg(decoupled, 0.9, -0.0)),
        ] {
            let tape = crate::tape();
            let mut store = model.init_device_param_store(&tape).unwrap();
            let xr = tape.upload_resident(&store, &x).unwrap();
            let yr = tape.upload_resident(&store, &y).unwrap();
            chain_step(&model, &tape, &mut store, &xr, &yr, &first);
            chain_step(&model, &tape, &mut store, &xr, &yr, &second);

            let mut store = model.init_device_param_store(&tape).unwrap();
            let run = |store: &mut DeviceParamStore, opt: &ResidentChainOptimizer| {
                let t = crate::tape_for(Device::Cpu).unwrap();
                let xv = t.var_no_grad(&x);
                let yv = t.var_no_grad(&y);
                let pred = model.forward_resident(&t, &xv, store).unwrap();
                let loss = pred.mse_loss(&yv).unwrap();
                let grads = t.backward_device_param_store(&loss, store).unwrap();
                match opt {
                    ResidentChainOptimizer::Adam(c) => {
                        t.step_device_param_store_adam(store, &grads, c)
                    }
                    ResidentChainOptimizer::AdamW(c) => {
                        t.step_device_param_store_adamw(store, &grads, c)
                    }
                    _ => unreachable!(),
                }
            };
            run(&mut store, &first).unwrap();
            run(&mut store, &second).unwrap();
        }
    }
}

/// `beta == ±0.0` ではゼロの符号は更新値に影響しない（`1 - (±0.0) == 1.0`）ため、`beta*_pow_t` の符号は
/// 照合せず、復元先の beta と step 数から求めた符号へ正規化して取り込む。Tape で `+0.0, -0.0`（および
/// `+0.0, -0.0, -0.0`・`-0.0` 起点）と切り替えた store を、チェーンで続行 → export → `+0.0`／`-0.0` の
/// 設定の新しい store へ import すると成功し、(a) 次の step の params が import せず続けた store と bit 一致、
/// (b) import 後に export した `beta*_pow_t` が、その設定のホスト Adam／AdamW を同じ step 数回した
/// `state_dict()` と符号まで bit 一致する。
#[test]
fn zero_beta_state_is_normalized_on_import_and_continues_bit_exact() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let x = host_tensor(1, &[4, 6]);
    let y = host_tensor(2, &[4, 2]);
    let tape = crate::tape();
    let cfg = |decoupled: bool, beta1: f32| {
        if decoupled {
            ResidentChainOptimizer::AdamW(AdamWConfig {
                beta1,
                ..AdamWConfig::default()
            })
        } else {
            ResidentChainOptimizer::Adam(AdamConfig {
                beta1,
                ..AdamConfig::default()
            })
        }
    };
    let tape_step = |store: &mut DeviceParamStore, opt: &ResidentChainOptimizer| {
        let t = crate::tape_for(Device::Cpu).unwrap();
        let xv = t.var_no_grad(&x);
        let yv = t.var_no_grad(&y);
        let pred = model.forward_resident(&t, &xv, store).unwrap();
        let loss = pred.mse_loss(&yv).unwrap();
        let grads = t.backward_device_param_store(&loss, store).unwrap();
        match opt {
            ResidentChainOptimizer::Adam(c) => t.step_device_param_store_adam(store, &grads, c),
            ResidentChainOptimizer::AdamW(c) => t.step_device_param_store_adamw(store, &grads, c),
            _ => unreachable!(),
        }
        .unwrap();
    };
    for decoupled in [false, true] {
        // Tape で切り替える beta1 の列（最後にチェーンで 1 step 続行する）。
        for tape_betas in [
            vec![0.0f32, -0.0],
            vec![0.0, -0.0, -0.0],
            vec![-0.0, 0.0],
            vec![-0.0, -0.0, 0.0],
        ] {
            let chain_beta = -0.0f32;
            let mut store = model.init_device_param_store(&tape).unwrap();
            for &b in &tape_betas {
                tape_step(&mut store, &cfg(decoupled, b));
            }
            let xr = tape.upload_resident(&store, &x).unwrap();
            let yr = tape.upload_resident(&store, &y).unwrap();
            chain_step(
                &model,
                &tape,
                &mut store,
                &xr,
                &yr,
                &cfg(decoupled, chain_beta),
            );
            let n = tape_betas.len() + 1;
            let mid = tape.sync_device_param_store_to_host(&store).unwrap();
            let state = export_adam_state(&store, &tape.0).unwrap().unwrap();
            // import せず続けた store の次の step。
            chain_step(
                &model,
                &tape,
                &mut store,
                &xr,
                &yr,
                &cfg(decoupled, chain_beta),
            );
            let continued = tape.sync_device_param_store_to_host(&store).unwrap();

            for target in [0.0f32, -0.0] {
                let opt = cfg(decoupled, target);
                let mut model2 = build_mlp(&dims);
                model2.apply_parameters(mid.clone()).unwrap();
                let mut fresh = model2.init_device_param_store(&tape).unwrap();
                import_adam_state(&mut fresh, &tape.0, &opt, &state).unwrap();
                // (b) 書き出した pow_t は、その設定のホストを n step 回した state_dict と符号まで一致。
                let host = host_train(&dims, 4, &vec![opt; n], (1, 2)).state;
                let back = export_adam_state(&fresh, &tape.0).unwrap().unwrap();
                for key in ["beta1_pow_t.f64_u16x4", "beta2_pow_t.f64_u16x4"] {
                    assert_eq!(
                        bits(&back[key]),
                        bits(&host[key]),
                        "{key} {tape_betas:?} -> {target:?}"
                    );
                }
                // (a) 次の step の params が import せず続けた store と bit 一致（ゼロの符号は影響しない）。
                let xr2 = tape.upload_resident(&fresh, &x).unwrap();
                let yr2 = tape.upload_resident(&fresh, &y).unwrap();
                chain_step(&model2, &tape, &mut fresh, &xr2, &yr2, &opt);
                let got = tape.sync_device_param_store_to_host(&fresh).unwrap();
                for (i, (a, b)) in got.iter().zip(&continued).enumerate() {
                    assert_bits_or_nan_class(
                        &bits(a),
                        &bits(b),
                        &format!("param {i} {tape_betas:?} -> {target:?}"),
                    );
                }
            }
        }
    }
}

/// `beta == ±0.0` の復元先に、非ゼロの累乗（到達不能）を持つ state は拒否する（ゼロの符号だけを正規化し、
/// 値は照合する）。NaN も拒否する。
#[test]
fn zero_beta_import_rejects_a_nonzero_power() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    for beta in [0.0f32, -0.0] {
        let opt = ResidentChainOptimizer::Adam(AdamConfig {
            beta1: beta,
            ..AdamConfig::default()
        });
        let (_, _, base) = chain_train(&dims, 4, &[opt], (1, 2));
        for bad in [1e-300f64, 0.5, 1.0, f64::NAN] {
            let st = with_counters(&base, 1, bad, replay_pow(0.999, 1));
            let mut s = model.init_device_param_store(&tape).unwrap();
            let r = import_adam_state(&mut s, &tape.0, &opt, &st);
            assert!(r.is_err(), "beta {beta:?} bad {bad}: {r:?}");
            assert!(export_adam_state(&s, &tape.0).unwrap().is_none());
        }
    }
}

/// 往復: 更新に影響しない領域の state（区間の端 K・中間）を import → チェーン 1 step → export → import
/// が、`step_count` が `2^40 - 1`・`2^40`・`2^41` の境界でも成功する（受理集合が 1 step 進めても閉じている）。
/// beta は固定点に達する 0.9、再現の打ち切りに達する 0.99999（本番の定数）を使う。
#[test]
fn import_step_export_import_round_trips_in_the_negligible_region() {
    let dims = [6usize, 4, 2];
    let model = build_mlp(&dims);
    let tape = crate::tape();
    for beta1 in [0.9f32, 0.99999] {
        let opt = ResidentChainOptimizer::Adam(AdamConfig {
            beta1,
            ..AdamConfig::default()
        });
        let (_, _, base) = chain_train(&dims, 4, &[opt], (1, 2));
        // 受理される pow1: 固定点なら終着点 K（beta1 = 0.9 は K = 4）、打ち切りなら区間内の小さい値。
        let pow1s: Vec<f64> = if beta1 == 0.9 {
            vec![f64::from_bits(4)]
        } else {
            vec![f64::from_bits(1 << 20), 1e-300]
        };
        // beta2 = 0.999 の終着点は K = 500。
        let pow2 = f64::from_bits(500);
        for n in [(1u64 << 40) - 1, 1 << 40, 1 << 41] {
            for &pow1 in &pow1s {
                let st = with_counters(&base, n, pow1, pow2);
                let mut s = model.init_device_param_store(&tape).unwrap();
                import_adam_state(&mut s, &tape.0, &opt, &st).unwrap();
                let x = tape.upload_resident(&s, &host_tensor(1, &[4, 6])).unwrap();
                let y = tape.upload_resident(&s, &host_tensor(2, &[4, 2])).unwrap();
                chain_step(&model, &tape, &mut s, &x, &y, &opt);
                let state2 = export_adam_state(&s, &tape.0).unwrap().unwrap();
                let mid = tape.sync_device_param_store_to_host(&s).unwrap();
                let mut m2 = build_mlp(&dims);
                m2.apply_parameters(mid).unwrap();
                let mut s2 = m2.init_device_param_store(&tape).unwrap();
                import_adam_state(&mut s2, &tape.0, &opt, &state2)
                    .unwrap_or_else(|e| panic!("beta1 {beta1} n {n} pow1 {pow1:e}: {e:?}"));
            }
        }
    }
}

// ---- 判定器の自己テストと CPU での `Req2` 経路（CI 実行。実機テストが空振りしないことの担保） ----

/// `Req2` の集計は、外れ値・NaN・無限大を落とし、bit 不一致だが複合判定内の差は通す。
#[test]
fn req2_tally_rejects_outliers_and_non_finite_and_accepts_close_values() {
    let mut ok = Req2Tally::default();
    let a = [1.0f32, 2.0, 1e-9];
    // 1 ulp ずれ・絶対誤差が小さい差は合格だが、bit は不一致として数える。
    let b = [f32::from_bits(1.0f32.to_bits() + 1), 2.0, 3e-9];
    ok.add(&a, &b, "close");
    assert_eq!((ok.compared, ok.fails), (3, 0));
    assert_eq!(ok.bit_mismatch, 2);
    ok.finish("self-test ok", Judge::Req2);
    for bad in [
        ([1.0f32], [1.1f32]),
        ([f32::NAN], [1.0]),
        ([1.0], [f32::NAN]),
        ([f32::INFINITY], [f32::INFINITY]),
        ([f32::NAN], [f32::NAN]),
    ] {
        let mut t = Req2Tally::default();
        t.add(&bad.0, &bad.1, "bad");
        assert_eq!(t.fails, 1, "{bad:?}");
    }
}

/// 判定に外れると `finish` が panic する（出力は先に出る）。
#[test]
#[should_panic(expected = "REQ-2 外れ")]
fn req2_tally_finish_panics_after_printing_when_a_value_is_out() {
    let mut t = Req2Tally::default();
    t.add(&[1.0], &[2.0], "out");
    t.finish("self-test out", Judge::Req2);
}

/// loss と勾配の外れ・NaN・inf は `LossGrad` を落とし、パラメータだけの外れは落とさず観測に数える
/// （緩和が CE × Adam／AdamW の loss・勾配以外に及ばないことの固定）。
#[test]
fn loss_grad_tally_judges_loss_and_grad_but_only_observes_params() {
    fn tally(loss: (f32, f32), grad: (f32, f32), param: (f32, f32)) -> LossGradTally {
        let mut t = LossGradTally::default();
        t.loss.add(&[loss.0], &[loss.1], "loss");
        t.grad.add(&[grad.0], &[grad.1], "grad");
        t.params.add(&[param.0], &[param.1], "param");
        t
    }
    let panics = |t: &LossGradTally| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.finish("self-test"))).is_err()
    };
    // パラメータだけが REQ-2 外・bit 不一致・NaN でも合格し、観測に数える。
    for param in [(1.0f32, 2.0f32), (f32::NAN, 1.0), (1.0, f32::INFINITY)] {
        let t = tally((1.0, 1.0), (0.5, 0.5), param);
        assert!(
            !panics(&t),
            "params のみの外れで落ちてはならない: {param:?}"
        );
        assert_eq!((t.params.fails, t.params.bit_mismatch), (1, 1), "{param:?}");
        assert_eq!((t.loss.fails, t.grad.fails), (0, 0));
    }
    // loss・勾配の外れ（非有限を含む）は落とす。
    for bad in [
        (1.0f32, 1.1f32),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
    ] {
        assert!(panics(&tally(bad, (0.5, 0.5), (1.0, 1.0))), "loss {bad:?}");
        assert!(panics(&tally((1.0, 1.0), bad, (1.0, 1.0))), "grad {bad:?}");
    }
    // bit 不一致でも複合判定内の差（1 ulp）の loss・勾配は合格。
    let near = f32::from_bits(1.0f32.to_bits() + 1);
    let t = tally((1.0, near), (1.0, near), (1.0, 1.0));
    assert!(!panics(&t));
    assert_eq!((t.loss.bit_mismatch, t.grad.bit_mismatch), (1, 1));
}

/// 緩和は CE × Adam／AdamW の `LossGrad` に閉じる: `Bits`／`Req2` はパラメータの差で従来どおり落ち、
/// 実機の判定定数は MSE が `Bits`・CE × Adam が `LossGrad`、`LossGrad` は MSE の比較関数・SGD・
/// `Req2Tally::finish` に渡せない。
#[test]
fn loss_grad_relaxation_is_confined_to_ce_adam() {
    assert_eq!(MSE_ADAM_DEVICE_JUDGE, Judge::Bits);
    assert_eq!(CE_ADAM_DEVICE_JUDGE, Judge::LossGrad);
    let panics = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
    let one_ulp = f32::from_bits(1.0f32.to_bits() + 1);
    let mut near = Req2Tally::default();
    near.add(&[1.0], &[one_ulp], "param");
    assert!(panics(&|| near.finish("bits", Judge::Bits)));
    near.finish("req2", Judge::Req2);
    assert!(panics(&|| near.finish("misuse", Judge::LossGrad)));
    let mut out = Req2Tally::default();
    out.add(&[1.0], &[2.0], "param");
    assert!(panics(&|| out.finish("req2", Judge::Req2)));
    let opts = constant_lr(false, 1e-2, 0.0, 1);
    assert!(panics(&|| compare_chain_with_tape_adam(
        Device::Cpu,
        Judge::LossGrad,
        &[4, 3, 2],
        2,
        &opts
    )));
    let sgd = vec![ResidentChainOptimizer::Sgd(SgdConfig::new(0.05))];
    assert!(panics(&|| compare_ce_chain_with_tape(
        Device::Cpu,
        Judge::LossGrad,
        &[4, 3, 2],
        2,
        &sgd
    )));
}

/// 勾配の読み戻し（`read_train_chain_grads`）: チェーンを走らせる前は `None`、走らせた後は
/// 各パラメータと同じ形で、非ゼロの有限値を含む（比較が全ゼロ同士の自明な一致にならないことの担保）。
#[test]
fn cpu_chain_grad_readback_is_none_before_first_step_and_nonzero_after() {
    let model = build_mlp(&[6, 5, 3]);
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let mut store = model.init_device_param_store(&tape).unwrap();
    assert!(read_train_chain_grads(&store, &tape.0).unwrap().is_none());
    let x = tape
        .upload_resident(&store, &host_tensor(1, &[4, 6]))
        .unwrap();
    let y = tape
        .upload_resident(&store, &host_tensor(2, &[4, 3]))
        .unwrap();
    chain_step(
        &model,
        &tape,
        &mut store,
        &x,
        &y,
        &adam_opt(false, 1e-2, 0.0),
    );
    let grads = read_train_chain_grads(&store, &tape.0).unwrap().unwrap();
    let params = tape.sync_device_param_store_to_host(&store).unwrap();
    assert_eq!(grads.len(), params.len());
    for (g, p) in grads.iter().zip(&params) {
        assert_eq!(g.shape(), p.shape());
    }
    let all: Vec<f32> = grads.iter().flat_map(flat).collect();
    assert!(all.iter().all(|v| v.is_finite()));
    assert!(all.iter().any(|v| *v != 0.0));
}

/// CPU でも CE × Adam／AdamW の `LossGrad` 経路（勾配の読み戻しを含む）を通す。実機で使う比較経路が
/// CI で動くことの担保。CPU は両経路とも同じカーネルのため loss・勾配・パラメータとも bit 一致のはず。
#[test]
fn cpu_ce_adam_loss_grad_judge_path_runs_for_adam_and_adamw() {
    for decoupled in [false, true] {
        for wd in [0.0f32, 1e-2] {
            let opts = constant_lr(decoupled, 1e-2, wd, 3);
            compare_ce_chain_with_tape(Device::Cpu, Judge::LossGrad, &[24, 16, 8, 5], 8, &opts);
        }
        let per_epoch: Vec<_> = [1e-2f32, 5e-3, 1e-3]
            .iter()
            .map(|&lr| adam_opt(decoupled, lr, 1e-2))
            .collect();
        compare_ce_chain_with_tape(Device::Cpu, Judge::LossGrad, &[7, 13, 5], 1, &per_epoch);
    }
}

/// CPU でも `Req2` を通す（bit 不一致は 0 のはず）。実機で使う比較経路が CI で動くことの担保。
#[test]
fn cpu_req2_judge_path_runs_for_mse_and_ce() {
    let opts = constant_lr(true, 1e-2, 1e-2, 3);
    compare_chain_with_tape_adam(Device::Cpu, Judge::Req2, &[24, 16, 8, 4], 8, &opts);
    compare_ce_chain_with_tape(Device::Cpu, Judge::Req2, &[24, 16, 8, 5], 8, &opts);
}

// ---- 実機（#4369）。`#[ignore]`。CUDA／Metal のコンテキストは #3251 のテストと共有のため同じ lock を使う ----

/// 構成ごとの比較を実行し、厳密判定（`Judge::Bits`）の失敗を集めて最後にまとめて panic する。
/// 最初の bit 不一致で打ち切ると後続構成の実測が得られないため、各構成の出力を先に全部出してから失敗させる
/// （判定は緩めない。1 件でも外れれば試験は失敗）。
#[cfg(any(unix, target_os = "macos"))]
fn run_cases(cases: Vec<(String, Box<dyn FnOnce()>)>) {
    let mut failed = Vec::new();
    for (name, case) in cases {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(case)).is_err() {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "判定に外れた構成: {failed:?}");
}

/// 実機共通の本体（CUDA・Metal の両方が呼ぶ）。
#[cfg(any(unix, target_os = "macos"))]
fn device_adam_suite(device: Device) {
    // MSE × Adam／AdamW × weight_decay 0／>0。判定は bit 一致のまま（`MSE_ADAM_DEVICE_JUDGE`。決定記録
    // §10・§13 判断 2）。bit 不一致件数と REQ-2 統一複合判定の結果の両方を出力する。許容誤差定数は変えない。
    let mut cases: Vec<(String, Box<dyn FnOnce()>)> = Vec::new();
    let mut add =
        |name: String, dims: Vec<usize>, batch: usize, opts: Vec<ResidentChainOptimizer>| {
            cases.push((
                name,
                Box::new(move || {
                    compare_chain_with_tape_adam(device, MSE_ADAM_DEVICE_JUDGE, &dims, batch, &opts)
                }),
            ));
        };
    for decoupled in [false, true] {
        for wd in [0.0f32, 1e-2] {
            add(
                format!("mse decoupled={decoupled} wd={wd} 784-256-10"),
                vec![784, 256, 10],
                64,
                constant_lr(decoupled, 1e-2, wd, 4),
            );
            add(
                format!("mse decoupled={decoupled} wd={wd} 784-128-64-10"),
                vec![784, 128, 64, 10],
                64,
                constant_lr(decoupled, 5e-3, wd, 3),
            );
        }
        // 端数形状（batch 1・奇数幅）。
        add(
            format!("mse decoupled={decoupled} 7-13-5"),
            vec![7, 13, 5],
            1,
            constant_lr(decoupled, 1e-2, 1e-2, 3),
        );
        // epoch ごとの lr 変更。
        add(
            format!("mse decoupled={decoupled} per-epoch-lr"),
            vec![32, 16, 4],
            8,
            per_epoch_lr(decoupled),
        );
    }
    // 状態の書き出し → 取り込みの持ち越し。MSE 比較が外れても実行されるよう同じ run_cases に含める。
    for (name, decoupled) in [("carry-over adam", false), ("carry-over adamw", true)] {
        cases.push((
            name.to_string(),
            Box::new(move || carry_over_adam_bit_exact(device, decoupled)),
        ));
    }
    run_cases(cases);
}

/// epoch ごとに lr を変える構成（実機の MSE・CE 共通）。
#[cfg(any(unix, target_os = "macos"))]
fn per_epoch_lr(decoupled: bool) -> Vec<ResidentChainOptimizer> {
    [1e-2f32, 1e-2, 5e-3, 5e-3, 1e-3]
        .iter()
        .map(|&lr| adam_opt(decoupled, lr, 1e-2))
        .collect()
}

/// 実機共通の CE × Adam／AdamW 本体（CUDA・Metal の両方が呼ぶ）。判定は `CE_ADAM_DEVICE_JUDGE`
/// （`Judge::LossGrad`。所有者承認 2026-11-24・決定記録 §13 追加の決定 11）: **全 step の loss と勾配**の
/// REQ-2 統一複合判定で合否を決め、更新後のパラメータは合否に使わず観測（bit 不一致件数・最大の絶対誤差・
/// 相対誤差・REQ-2 外れ件数）として全構成ぶん出力する。比べる勾配は各経路が同じ step で実際に更新に使った
/// もので、2 step 目以降は前 step までのパラメータ差を含む（同期しない）。構成・入力・許容誤差は選び直さない。
/// 条件（決定 11 の 5）: loss・勾配のどちらかが REQ-2 を外れたら止めて所有者へ戻す。Metal は #4445 の実測が
/// 更新後のパラメータ込みの旧判定のため、loss と勾配だけの全構成の実測は本変更の実行で初めて得る。
/// CUDA は RTX 3060 で実測済み（2026-11-25。GB10 は未実測）。構成は決定記録 #4369 節の 3 層（784-128-64-10）と epoch ごとの学習率変更を含む。
#[cfg(any(unix, target_os = "macos"))]
fn device_adam_ce_suite(device: Device) {
    let mut cases: Vec<(String, Box<dyn FnOnce()>)> = Vec::new();
    let mut add =
        |name: String, dims: Vec<usize>, batch: usize, opts: Vec<ResidentChainOptimizer>| {
            cases.push((
                name,
                Box::new(move || {
                    compare_ce_chain_with_tape(device, CE_ADAM_DEVICE_JUDGE, &dims, batch, &opts)
                }),
            ));
        };
    for decoupled in [false, true] {
        for wd in [0.0f32, 1e-2] {
            add(
                format!("ce decoupled={decoupled} wd={wd} 784-256-10"),
                vec![784, 256, 10],
                64,
                constant_lr(decoupled, 1e-2, wd, 4),
            );
            add(
                format!("ce decoupled={decoupled} wd={wd} 784-128-64-10"),
                vec![784, 128, 64, 10],
                64,
                constant_lr(decoupled, 5e-3, wd, 3),
            );
        }
        add(
            format!("ce decoupled={decoupled} 7-13-5"),
            vec![7, 13, 5],
            1,
            constant_lr(decoupled, 1e-2, 1e-2, 3),
        );
        add(
            format!("ce decoupled={decoupled} per-epoch-lr"),
            vec![32, 16, 4],
            8,
            per_epoch_lr(decoupled),
        );
    }
    run_cases(cases);
}

/// CUDA 実機。既定設定（`set_cuda_gemm_precision`・`FANDHE_AI_CUDA_GRAPH_TRAIN` は使わない）。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda {
    use super::*;
    use crate::compat::sequential::train_step_chain_tests_3251::cuda::lock;

    #[test]
    #[ignore = "CUDA 実機依存。CI では実行しない"]
    fn cuda_adam_chain_matches_tape_path_and_carries_state_over() {
        let _g = lock();
        device_adam_suite(Device::Cuda(0));
    }

    #[test]
    #[ignore = "CUDA 実機依存（RTX 3060 で実測済み・2026-11-25、GB10 は未実測。判定は loss と勾配の REQ-2、パラメータは観測。決定記録 §13 追加の決定 11）。CI では実行しない"]
    fn cuda_adam_ce_chain_matches_tape_path() {
        let _g = lock();
        device_adam_ce_suite(Device::Cuda(0));
    }
}

/// Metal 実機。
#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use crate::compat::sequential::train_step_chain_tests_3251::metal::lock;
    use fandhe_ai_backend_metal::__diagnostic_batch_counters_snapshot;

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_adam_chain_matches_tape_path_and_carries_state_over() {
        let _g = lock();
        device_adam_suite(Device::Metal);
    }

    #[test]
    #[ignore = "Metal 実機依存（判定は loss と勾配の REQ-2、パラメータは観測。決定記録 §13 追加の決定 11・§17 の #4369 の節）。CI では実行しない"]
    fn metal_adam_ce_chain_matches_tape_path() {
        let _g = lock();
        device_adam_ce_suite(Device::Metal);
    }

    /// 定常状態の Adam／AdamW の 1 step で、チェーン区間の `waitUntilCompleted` は 0、loss を読むまでで 1
    /// （決定記録 §12 のホスト待ち <= 1）。encode 数は出力するだけで期待値を作らない。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_adam_chain_step_issues_exactly_one_wait() {
        let _g = lock();
        let dims = [784usize, 256, 10];
        for decoupled in [false, true] {
            let model = build_mlp(&dims);
            let tape = crate::tape_for(Device::Metal).expect("Metal 実機が必要");
            let mut store = model.init_device_param_store(&tape).unwrap();
            let x = tape
                .upload_resident(&store, &host_tensor(21, &[64, 784]))
                .unwrap();
            let y = tape
                .upload_resident(&store, &host_tensor(22, &[64, 10]))
                .unwrap();
            let opt = adam_opt(decoupled, 1e-2, 1e-2);
            // パイプラインのコンパイルと pool を定常状態にする。
            for _ in 0..3 {
                chain_step(&model, &tape, &mut store, &x, &y, &opt);
            }
            let s0 = __diagnostic_batch_counters_snapshot().unwrap();
            let mut s1 = s0;
            let loss = chain_step_between(&model, &tape, &mut store, &x, &y, &opt, &mut || {
                s1 = __diagnostic_batch_counters_snapshot().unwrap();
            });
            let s2 = __diagnostic_batch_counters_snapshot().unwrap();
            println!(
                "Adam(decoupled={decoupled}): chain encode={} wait={} / read: wait={} loss={loss}",
                s1.encode_calls - s0.encode_calls,
                s1.wait_until_completed - s0.wait_until_completed,
                s2.wait_until_completed - s1.wait_until_completed,
            );
            assert!(loss.is_finite());
            assert_eq!(s1.wait_until_completed - s0.wait_until_completed, 0);
            assert_eq!(s2.wait_until_completed - s0.wait_until_completed, 1);
            // 終了時の同期（重み + 状態）の wait 数は出力だけ（#4376 が縮約する対象。期待値を作らない）。
            let s3 = __diagnostic_batch_counters_snapshot().unwrap();
            let _ = tape.sync_device_param_store_to_host(&store).unwrap();
            let _ = export_adam_state(&store, &tape.0).unwrap();
            let s4 = __diagnostic_batch_counters_snapshot().unwrap();
            println!(
                "end-of-fit (sync_to_host + export): wait={}",
                s4.wait_until_completed - s3.wait_until_completed
            );
        }
    }
}
/// イシュー #4490: ノード列版の optimizer 選択入口
/// （`train_step_device_chain_nodes_with_optimizer`）の Adam／AdamW を、**同一デバイス上の独立した参照経路**
/// （非推奨の `register_resident_leaves` → Tape 側の演算を層ごとに組む → `backward_device_param_store` →
/// `step_device_param_store_adam`／`_adamw`）と step ごとの loss・全パラメータで比べる。
///
/// 判定は bit 一致（NaN のみクラス一致。[`Judge::Bits`]）。入力・step 数・tolerance は選び直さない。
/// 外れる構成が出た場合は [`Judge::Req2`] へその構成だけ切り替えて実測を出力する（定数は不変）。
/// 置き場が本ファイルなのは、`api_surface` が内部入口の名前に触れてよい facade ファイルを固定しているため。
#[allow(deprecated)] // 参照経路は `register_resident_leaves` を意図的に使う。
mod node_adam_4490 {
    use super::*;
    use fandhe_ai_autodiff::optim::resident_train_chain::{
        ResidentChainNode, train_step_device_chain_nodes_with_optimizer, upload_embedding_ids,
    };
    use fandhe_ai_tensor_core::{Conv2dParams, Pool2dParams};

    /// 1 ノードの構成（出力幅・形状は `init` が追跡する）。
    #[derive(Clone, Copy, Debug)]
    enum N {
        /// 先頭 Embedding（語彙数・埋め込み幅。ids は rank 1）。
        Emb(usize, usize),
        /// `Linear(out)` ＋ 直後の活性化。
        Lin(usize, Activation),
        /// 最終軸の LayerNorm。
        Ln,
        /// `Conv2d(cout, k=3)`（bias あり・ReLU）。
        Conv(usize),
        /// `MaxPool2d(2, stride 2)`。
        Pool,
        /// `Flatten(1, 3)`。
        Flat,
    }
    use N::{Conv, Emb, Flat, Lin, Ln, Pool};

    const EPS: f32 = 1e-5;

    /// 構成から初期パラメータ（決定的）と出力幅を作る。`in_dims` はバッチ軸を除く入力形状。
    fn init(in_dims: &[usize], nodes: &[N]) -> (Vec<Tensor<f32>>, usize) {
        let mut params = Vec::new();
        let mut seed = 500u64;
        let mut t = |shape: &[usize]| {
            seed += 1;
            Tensor::new(xorshift_fill(seed, shape.iter().product()), shape).unwrap()
        };
        let mut dims: Vec<usize> = in_dims.to_vec();
        for n in nodes {
            match *n {
                Emb(v, d) => {
                    params.push(t(&[v, d]));
                    dims = vec![d];
                }
                Lin(out, _) => {
                    let cur = *dims.last().unwrap();
                    params.push(t(&[cur, out]));
                    params.push(t(&[out]));
                    *dims.last_mut().unwrap() = out;
                }
                Ln => {
                    let cur = *dims.last().unwrap();
                    params.push(t(&[cur]));
                    params.push(t(&[cur]));
                }
                Conv(cout) => {
                    params.push(t(&[cout, dims[0], 3, 3]));
                    params.push(t(&[cout]));
                    dims = vec![cout, dims[1] - 2, dims[2] - 2];
                }
                Pool => dims = vec![dims[0], dims[1] / 2, dims[2] / 2],
                Flat => dims = vec![dims.iter().product()],
            }
        }
        (params, *dims.last().unwrap())
    }

    fn apply_act<'t>(h: Var<'t>, act: Activation) -> Var<'t> {
        match act {
            Activation::None => h,
            Activation::Relu => h.relu(),
            Activation::Tanh => h.tanh(),
            Activation::Sigmoid => h.sigmoid(),
            other => panic!("unsupported activation {other:?}"),
        }
    }

    /// A はチェーン（新入口）・B は Tape 参照で `opts`（1 要素が 1 step）どおり学習し、比較を集計して返す。
    /// `chain_lr_scale` は感度確認用に、チェーン側だけ lr を掛け直す（通常は 1.0）。
    fn compare(
        label: &str,
        in_dims: &[usize],
        batch: usize,
        nodes: &[N],
        ce: bool,
        opts: &[ResidentChainOptimizer],
        chain_lr_scale: f32,
    ) -> Req2Tally {
        let device = Device::Cpu;
        let (params, d_out) = init(in_dims, nodes);
        let tape = crate::tape_for(device).unwrap();
        let refs: Vec<&Tensor<f32>> = params.iter().collect();
        let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
        let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
        let emb = matches!(nodes.first(), Some(Emb(..)));
        let mut shape = vec![batch];
        shape.extend_from_slice(in_dims);
        let x = Tensor::new(xorshift_fill(31, shape.iter().product()), &shape).unwrap();
        let ids = Tensor::new(
            (0..batch)
                .map(|i| ((i * 5 + 1) % 7) as i32)
                .collect::<Vec<_>>(),
            &[batch],
        )
        .unwrap();
        let y = Tensor::new(xorshift_fill(32, batch * d_out), &[batch, d_out]).unwrap();
        let targets = ce_targets(33, batch, d_out);
        let x_res = if emb {
            upload_embedding_ids(&store_a, &tape.0, &ids, 7, batch).unwrap()
        } else {
            tape.upload_resident(&store_a, &x).unwrap().0
        };
        let (y_res, rloss) = if ce {
            (
                upload_class_targets(&store_a, &tape.0, &targets, d_out, batch).unwrap(),
                ResidentChainLoss::CrossEntropyMean,
            )
        } else {
            (
                tape.upload_resident(&store_a, &y).unwrap().0,
                ResidentChainLoss::Mse,
            )
        };
        let conv_p = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let pool_p = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();

        let mut tally = Req2Tally::default();
        for (step, opt) in opts.iter().enumerate() {
            let chain_opt = match opt {
                ResidentChainOptimizer::Adam(c) => ResidentChainOptimizer::Adam(AdamConfig {
                    lr: c.lr * chain_lr_scale,
                    ..*c
                }),
                ResidentChainOptimizer::AdamW(c) => ResidentChainOptimizer::AdamW(AdamWConfig {
                    lr: c.lr * chain_lr_scale,
                    ..*c
                }),
                other => *other,
            };
            // A: チェーン（新入口）。
            let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
            let mut chain: Vec<ResidentChainNode<'_, '_>> = Vec::new();
            let mut slot = 0;
            for n in nodes {
                match *n {
                    Emb(..) => {
                        chain.push(ResidentChainNode::Embedding {
                            weight: &leaves[slot],
                            padding_idx: None,
                        });
                        slot += 1;
                    }
                    Lin(_, act) => {
                        chain.push(ResidentChainNode::Linear {
                            weight: &leaves[slot],
                            bias: Some(&leaves[slot + 1]),
                            act,
                        });
                        slot += 2;
                    }
                    Ln => {
                        chain.push(ResidentChainNode::LayerNorm {
                            weight: Some(&leaves[slot]),
                            bias: Some(&leaves[slot + 1]),
                            eps: EPS,
                        });
                        slot += 2;
                    }
                    Conv(_) => {
                        chain.push(ResidentChainNode::Conv2d {
                            weight: &leaves[slot],
                            bias: Some(&leaves[slot + 1]),
                            params: &conv_p,
                            act: Activation::Relu,
                        });
                        slot += 2;
                    }
                    Pool => chain.push(ResidentChainNode::MaxPool2d { params: &pool_p }),
                    Flat => chain.push(ResidentChainNode::Flatten {
                        start_dim: 1,
                        end_dim: 3,
                    }),
                }
            }
            let handle = train_step_device_chain_nodes_with_optimizer(
                &mut store_a,
                &tape.0,
                &x_res,
                &y_res,
                &chain,
                &chain_opt,
                rloss,
            )
            .unwrap();
            drop(chain);
            drop(leaves);
            let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();

            // B: 独立した参照経路（Tape 側の演算だけ）。
            let tape_b = crate::tape_for(device).unwrap();
            let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
            let mut h = tape_b.var_no_grad(&x);
            let mut slot = 0;
            for n in nodes {
                h = match *n {
                    Emb(..) => {
                        slot += 1;
                        vars[0].embedding(&ids, None).unwrap()
                    }
                    Lin(_, act) => {
                        let z = h.matmul(&vars[slot]).unwrap().add(&vars[slot + 1]).unwrap();
                        slot += 2;
                        apply_act(z, act)
                    }
                    Ln => {
                        let r = h
                            .layer_norm(Some(&vars[slot]), Some(&vars[slot + 1]), EPS)
                            .unwrap();
                        slot += 2;
                        r
                    }
                    Conv(_) => {
                        let r = h
                            .conv2d(
                                &vars[slot],
                                Some(&vars[slot + 1]),
                                [1, 1],
                                [0, 0],
                                [1, 1],
                                1,
                            )
                            .unwrap()
                            .relu();
                        slot += 2;
                        r
                    }
                    Pool => {
                        h.max_pool2d([2, 2], Some([2, 2]), [0, 0], [1, 1], false)
                            .unwrap()
                            .0
                    }
                    Flat => h.flatten(1, 3).unwrap(),
                };
            }
            let loss = if ce {
                h.cross_entropy_loss(&targets, 1, Reduction::Mean).unwrap()
            } else {
                h.mse_loss(&tape_b.var_no_grad(&y)).unwrap()
            };
            let loss_b = loss.to_tensor().get(&[]).unwrap();
            let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
            match opt {
                ResidentChainOptimizer::Adam(c) => {
                    tape_b.step_device_param_store_adam(&mut store_b, &grads, c)
                }
                ResidentChainOptimizer::AdamW(c) => {
                    tape_b.step_device_param_store_adamw(&mut store_b, &grads, c)
                }
                _ => unreachable!("Adam／AdamW のみ"),
            }
            .unwrap();

            tally.add(&[loss_a], &[loss_b], &format!("{label} step {step} loss"));
            let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
            let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
            assert_eq!(pa.len(), pb.len());
            for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
                tally.add(
                    &flat(a),
                    &flat(b),
                    &format!("{label} step {step} param {i}"),
                );
            }
        }
        tally
    }

    fn run(label: &str, in_dims: &[usize], batch: usize, nodes: &[N], ce: bool, judge: Judge) {
        for decoupled in [false, true] {
            for wd in [0.0f32, 1e-2] {
                let opts = constant_lr(decoupled, 1e-2, wd, 3);
                let l = format!(
                    "{label} {} wd={wd} {}",
                    if decoupled { "AdamW" } else { "Adam" },
                    if ce { "CE" } else { "MSE" }
                );
                compare(&l, in_dims, batch, nodes, ce, &opts, 1.0).finish(&l, judge);
            }
        }
    }

    #[test]
    fn cpu_layer_norm_mlp_adam_matches_tape_path() {
        let nodes = [Lin(8, Activation::Relu), Ln, Lin(4, Activation::None)];
        for ce in [false, true] {
            run("LN-mid", &[6], 5, &nodes, ce, Judge::Bits);
        }
        // 末尾 LayerNorm。
        run(
            "LN-tail",
            &[6],
            5,
            &[Lin(8, Activation::Tanh), Ln],
            false,
            Judge::Bits,
        );
    }

    #[test]
    fn cpu_embedding_adam_matches_tape_path() {
        let nodes = [
            Emb(7, 6),
            Lin(8, Activation::Relu),
            Ln,
            Lin(4, Activation::None),
        ];
        for ce in [false, true] {
            run("Emb", &[], 6, &nodes, ce, Judge::Bits);
        }
    }

    #[test]
    fn cpu_conv_pool_flatten_linear_adam_matches_tape_path() {
        let nodes = [Conv(3), Conv(4), Pool, Flat, Lin(5, Activation::None)];
        for ce in [false, true] {
            run("CNN", &[2, 8, 8], 3, &nodes, ce, Judge::Bits);
        }
    }

    /// epoch ごとに lr が変わる列（呼び出しごとの `config.lr` を使う契約）。
    #[test]
    fn cpu_node_adam_uses_the_lr_passed_at_each_call() {
        let nodes = [Lin(8, Activation::Relu), Ln, Lin(4, Activation::None)];
        let opts: Vec<_> = [1e-2f32, 5e-3, 1e-3, 1e-3]
            .iter()
            .map(|&lr| adam_opt(true, lr, 1e-2))
            .collect();
        compare("per-epoch-lr", &[6], 5, &nodes, false, &opts, 1.0)
            .finish("per-epoch-lr", Judge::Bits);
    }

    /// 感度確認: チェーン側の lr だけ 1% ずらすと一致が崩れる（比較が「何を入れても通る」ものではない）。
    #[test]
    fn sensitivity_changed_chain_lr_is_detected() {
        let nodes = [Lin(8, Activation::Relu), Ln, Lin(4, Activation::None)];
        let opts = constant_lr(false, 1e-2, 0.0, 3);
        let tally = compare("sens", &[6], 5, &nodes, false, &opts, 1.01);
        assert!(tally.bit_mismatch > 0, "lr の差が検出されない: {tally:?}");
    }
}
