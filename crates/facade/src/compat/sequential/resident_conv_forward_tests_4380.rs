//! イシュー #4380: 常駐チェーンの Conv2d forward を、同一デバイス（CPU）の Tape 参照と bit 比較する
//! facade 側テスト。正は `docs/compat-gpu-fit-entry-decision.md` §17。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain`（facade の公開面ではない）を `cfg(test)` から直接呼び、
//! `evaluate_device_chain_layers` の loss と logits を、同じパラメータ値から作った Tape の
//! `Var::conv2d` → `Var::relu` → `Var::mse_loss`（Mean）と `to_bits()` で比べる。参照経路はテスト内だけで
//! 組む（実行時の経路にはしない）。判定は bit 一致（NaN のみクラス一致）。tolerance・REQ-2 の判定式は
//! 変えない。学習・backward は #4381、GPU 実機の比較は #4382。

use super::*;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentEvalWant, evaluate_device_chain_layers,
};
use fandhe_ai_tensor_core::{Conv2dParams, Device};

use super::train_step_chain_tests_3251::xorshift_fill;

fn tensor(seed: u64, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(xorshift_fill(seed, n), shape).unwrap()
}

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    t.contiguous()
        .as_slice()
        .expect("contiguous() 直後は必ず as_slice() が Some を返す")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// 1 層ぶんの構成（`Conv2dParams` の引数・活性化・bias の有無）。
struct Spec {
    cout: usize,
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
    relu: bool,
    bias: bool,
}

/// 常駐チェーン（`evaluate_device_chain_layers`）と Tape 参照の loss・logits を bit で比べる。
fn compare(input_shape: &[usize], specs: &[Spec]) {
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let x = tensor(1, input_shape);
    // パラメータ（weight・bias の順。bias なしの層は weight だけ）。
    let mut cin = input_shape[1];
    let mut params: Vec<Tensor<f32>> = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        params.push(tensor(
            100 + i as u64,
            &[s.cout, cin / s.groups, s.k[0], s.k[1]],
        ));
        if s.bias {
            params.push(tensor(200 + i as u64, &[s.cout]));
        }
        cin = s.cout;
    }

    // Tape 参照。
    let ref_x = tape.0.var_no_grad(&x);
    let leaves: Vec<_> = params.iter().map(|p| tape.0.var(p)).collect();
    let mut cur = ref_x;
    let mut li = 0;
    for s in specs {
        let w = &leaves[li];
        let b = if s.bias { Some(&leaves[li + 1]) } else { None };
        li += if s.bias { 2 } else { 1 };
        cur = cur
            .conv2d(w, b, s.stride, s.pad, s.dil, s.groups)
            .expect("Tape の Conv2d");
        if s.relu {
            cur = cur.relu();
        }
    }
    let logits_ref = cur.value().clone();
    let y = tensor(9, logits_ref.shape());
    let loss_ref = cur
        .mse_loss(&tape.0.var_no_grad(&y))
        .expect("Tape の MSE")
        .value()
        .clone();

    // 常駐チェーン。
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = store.upload_resident_input(&tape.0, &x).unwrap();
    let y_res = store.upload_resident_input(&tape.0, &y).unwrap();
    let snapshot = store.snapshot_resident_params(&tape.0).unwrap();
    let mut layers = Vec::new();
    let mut li = 0;
    for s in specs {
        let weight = &snapshot[li];
        let bias = if s.bias {
            Some(&snapshot[li + 1])
        } else {
            None
        };
        li += if s.bias { 2 } else { 1 };
        layers.push(ResidentChainLayer::Conv2d {
            weight,
            bias,
            params: Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap(),
            act: if s.relu {
                Activation::Relu
            } else {
                Activation::None
            },
        });
    }
    let (loss, classes, logits) = evaluate_device_chain_layers(
        &store,
        &tape.0,
        &x_res,
        &y_res,
        &layers,
        ResidentChainLoss::Mse,
        ResidentEvalWant {
            classes: false,
            logits: true,
        },
    )
    .unwrap();
    assert!(classes.is_none());
    let logits = logits.expect("want.logits");
    assert_eq!(logits.shape(), logits_ref.shape());
    assert_eq!(bits(&logits), bits(&logits_ref), "logits");
    assert_eq!(loss.to_bits(), bits(&loss_ref)[0], "loss");
}

#[test]
fn conv_relu_conv_matches_tape_bitwise() {
    compare(
        &[3, 2, 9, 8],
        &[
            Spec {
                cout: 4,
                k: [3, 3],
                stride: [1, 1],
                pad: [1, 1],
                dil: [1, 1],
                groups: 1,
                relu: true,
                bias: true,
            },
            Spec {
                cout: 5,
                k: [3, 2],
                stride: [2, 1],
                pad: [0, 1],
                dil: [1, 2],
                groups: 1,
                relu: false,
                bias: true,
            },
        ],
    );
}

#[test]
fn grouped_conv_without_bias_matches_tape_bitwise() {
    compare(
        &[2, 4, 7, 7],
        &[Spec {
            cout: 6,
            k: [3, 3],
            stride: [1, 2],
            pad: [2, 1],
            dil: [2, 1],
            groups: 2,
            relu: false,
            bias: false,
        }],
    );
}

#[test]
fn single_sample_relu_conv_matches_tape_bitwise() {
    compare(
        &[1, 1, 5, 5],
        &[Spec {
            cout: 3,
            k: [3, 3],
            stride: [1, 1],
            pad: [0, 0],
            dil: [1, 1],
            groups: 1,
            relu: true,
            bias: true,
        }],
    );
}

/// `fit_on` の E1 は Conv2d を含むモデルを CPU だけ通す（#4494 で CPU 分を解除。#4380 時点では拒否固定だった）。
/// CUDA・Metal などの GPU は、デバイス層フラグ（`cnn_layers`）で store 生成前に `Unsupported` となる
/// （Metal は Conv2d forward〈#4513〉・backward〈#4514〉を実装済みだが、MaxPool2d と実機 bit 比較が未了のため E1 は閉じたまま。解除は #4521。親 #4488）。
#[test]
fn fit_on_layer_plan_accepts_conv2d_and_only_cpu_passes_the_device_check() {
    let model = Sequential::new()
        .add_conv2d(1, 1, [1, 1], [1, 1], [0, 0], [1, 1], 1, 1)
        .unwrap();
    let plan = model
        .fit_on_layer_plan("Sequential::fit_on")
        .expect("Conv2d だけの列は計画を組める");
    plan.check_device_layers(Device::Cpu, "Sequential::fit_on")
        .expect("CPU は CNN 層に対応する");
    match plan.check_device_layers(Device::Cuda(0), "Sequential::fit_on") {
        Err(BackendError::Unsupported(msg)) => assert!(msg.contains("Conv2d"), "{msg}"),
        other => panic!("Unsupported を期待: {other:?}"),
    }
    #[cfg(target_os = "macos")]
    assert!(matches!(
        plan.check_device_layers(Device::Metal, "Sequential::fit_on"),
        Err(BackendError::Unsupported(_))
    ));
}

/// イシュー #4382 の網羅テストから呼ばれる、常駐チェーンの forward（loss と logits）の実行部。
/// 内部入口（`evaluate_device_chain_layers`・`ResidentChainLayer`）を参照できる facade ファイルは
/// `api_surface` の許可リストで固定されているため、#4382 のテストはここ経由で呼ぶ（許可リストは変えない）。
/// `device` 上に `DeviceParamStore` を作り、`params`（weight・bias の順）と `specs` の層列を評価する。
/// 拒否（`Unsupported` 等）はそのまま `Err` で返す。
pub(super) fn chain_forward(
    device: Device,
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    params: &[Tensor<f32>],
    specs: &[super::train_step_chain_conv_tests_4381::Spec],
) -> Result<(f32, Tensor<f32>), BackendError> {
    let tape = crate::tape_for(device).expect("device");
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let store = DeviceParamStore::new(&tape.0, &refs)?;
    let x_res = store.upload_resident_input(&tape.0, x)?;
    let y_res = store.upload_resident_input(&tape.0, y)?;
    let snapshot = store.snapshot_resident_params(&tape.0)?;
    let mut layers = Vec::new();
    let mut li = 0;
    for s in specs {
        layers.push(ResidentChainLayer::Conv2d {
            weight: &snapshot[li],
            bias: s.bias.then(|| &snapshot[li + 1]),
            params: Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups)?,
            act: if s.relu {
                Activation::Relu
            } else {
                Activation::None
            },
        });
        li += 1 + usize::from(s.bias);
    }
    let (loss, _, logits) = evaluate_device_chain_layers(
        &store,
        &tape.0,
        &x_res,
        &y_res,
        &layers,
        ResidentChainLoss::Mse,
        ResidentEvalWant {
            classes: false,
            logits: true,
        },
    )?;
    Ok((loss, logits.expect("want.logits")))
}

/// #4382 の GPU 拒否テストから呼ぶ、既存の `store`・`leaves` を使う forward 評価。
/// 内部入口の参照を許可済みファイルに閉じるため、ここへ置く（`api_surface` の許可リストは変えない）。
/// 別 store を作らず、呼び出し側が train 側と共有する `store`・`leaves` で評価する。
// 呼び出し側（#4382 の GPU 拒否テスト）が `cfg(any(unix, target_os = "macos"))` のため、Windows 等の
// 非 unix では未使用になり dead_code となる。同じ cfg で宣言する。
#[cfg(any(unix, target_os = "macos"))]
pub(super) fn chain_forward_with_leaves(
    store: &DeviceParamStore,
    tape: &fandhe_ai_autodiff::Tape,
    x: &fandhe_ai_autodiff::optim::resident_input::ResidentInput,
    y: &fandhe_ai_autodiff::optim::resident_input::ResidentInput,
    leaves: &[fandhe_ai_autodiff::optim::ResidentLeaf<'_>],
    specs: &[super::train_step_chain_conv_tests_4381::Spec],
) -> Result<(), BackendError> {
    let mut layers = Vec::new();
    let mut li = 0;
    for s in specs {
        layers.push(ResidentChainLayer::Conv2d {
            weight: &leaves[li],
            bias: s.bias.then(|| &leaves[li + 1]),
            params: Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups)?,
            act: if s.relu {
                Activation::Relu
            } else {
                Activation::None
            },
        });
        li += 1 + usize::from(s.bias);
    }
    evaluate_device_chain_layers(
        store,
        tape,
        x,
        y,
        &layers,
        ResidentChainLoss::Mse,
        ResidentEvalWant {
            classes: false,
            logits: true,
        },
    )
    .map(|_| ())
}
