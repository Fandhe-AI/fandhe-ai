//! イシュー #4381: 常駐チェーンの Conv2d 学習（forward・backward〈dX・dW・db〉・SGD 更新）を、**同一デバイス
//! （CPU）上の独立した参照経路**と bit 比較する facade 側テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md`
//! §9・§17 の #4381 の節。承認記録〈#4361 の所有者承認〉の決定 2・3）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（ノード列版）を
//! `cfg(test)` から直接呼ぶ。`Sequential::init_device_param_store` は Conv2d を含むモデルを拒否する
//! （`contains_resident_unsupported_layer`）ので、store は `DeviceParamStore::new` を直接呼んで作る
//! （2 つの store には同じ初期パラメータを入れる）。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves`（`Op::Leaf` の `Var`）→ Tape 側の演算（`Var::conv2d`・`Var::relu`・
//! `Var::mse_loss`）→ `backward_device_param_store` → `step_device_param_store`（SGD）。Conv2d の backward は
//! Tape の `Op::Conv2d` VJP（`grad::vjp`）で、チェーンの部品〈`conv2d_backward_*_device_tracked`〉は使わない。
//!
//! # 判定（承認記録 決定 2）
//! 既定は bit 一致（NaN のみクラス一致）。判定は緩めない。bit 一致しない構成が出たら、その構成だけ
//! REQ-2 統一複合判定（`Cmp::BitOrComposite`。定数は不変）へ切り替え、理由を決定記録に実測として書く。
//! REQ-2 でも外れる構成が出たら止めて所有者へ戻す。
//!
//! # 範囲外
//! CUDA・Metal・ROCm の Conv2d backward 部品は未実装（既定の `Unsupported`）。`fit_on` は Conv2d を引き続き
//! `Unsupported` で拒否する（`resident_conv_forward_tests_4380`・`fit_on_precheck_tests_4375`）。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（上記）。

use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, read_train_chain_grads,
    train_step_device_chain_nodes_with_loss,
};
use fandhe_ai_tensor_core::{Conv2dParams, Device};

use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_tests_3251::xorshift_fill;

/// 1 層ぶんの構成（`Conv2dParams` の引数・活性化・bias の有無）。
#[derive(Clone, Copy, Debug)]
pub(super) struct Spec {
    pub(super) cout: usize,
    pub(super) k: [usize; 2],
    pub(super) stride: [usize; 2],
    pub(super) pad: [usize; 2],
    pub(super) dil: [usize; 2],
    pub(super) groups: usize,
    pub(super) relu: bool,
    pub(super) bias: bool,
}

pub(super) const fn spec(cout: usize, k: usize, relu: bool, bias: bool) -> Spec {
    Spec {
        cout,
        k: [k, k],
        stride: [1, 1],
        pad: [0, 0],
        dil: [1, 1],
        groups: 1,
        relu,
        bias,
    }
}

pub(super) fn tensor(seed: u64, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(xorshift_fill(seed, n), shape).unwrap()
}

/// 初期パラメータ（weight・bias の順。bias は 0 初期値だと自明になるため決定的な擾乱を入れる）。
pub(super) fn init_params(in_channels: usize, specs: &[Spec]) -> Vec<Tensor<f32>> {
    let mut cin = in_channels;
    let mut params = Vec::new();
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
    params
}

/// `compare_on` へ渡す入力一式（x・y・初期パラメータ・層構成）。引数の数を抑え、#4382 の網羅テストが
/// 特殊値入りの入力を明示して渡せるようにする。
pub(super) struct ConvCase<'a> {
    pub(super) x: &'a Tensor<f32>,
    pub(super) y: &'a Tensor<f32>,
    pub(super) params: &'a [Tensor<f32>],
    pub(super) specs: &'a [Spec],
}

/// Tape で Conv チェーンの出力形状を求める（チェーンの検査とは独立）。
pub(super) fn out_shape_of(
    device: Device,
    x: &Tensor<f32>,
    params: &[Tensor<f32>],
    specs: &[Spec],
) -> Vec<usize> {
    let t = crate::tape_for(device).unwrap();
    let mut cur = t.0.var_no_grad(x);
    let vars: Vec<_> = params.iter().map(|p| t.0.var(p)).collect();
    let mut li = 0;
    for s in specs {
        let b = s.bias.then(|| &vars[li + 1]);
        cur = cur
            .conv2d(&vars[li], b, s.stride, s.pad, s.dil, s.groups)
            .unwrap();
        li += 1 + usize::from(s.bias);
    }
    cur.value().shape().to_vec()
}

/// seed から x・y・初期パラメータを作り、CPU で `compare_on` を呼ぶ（#4381 の代表構成の入口）。
fn compare(
    input_shape: &[usize],
    specs: &[Spec],
    opt: SgdConfig,
    steps: usize,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let params = init_params(input_shape[1], specs);
    let x = tensor(1, input_shape);
    let y = tensor(9, &out_shape_of(Device::Cpu, &x, &params, specs));
    let case = ConvCase {
        x: &x,
        y: &y,
        params: &params,
        specs,
    };
    compare_on(Device::Cpu, &case, opt, steps, cmp)
}

/// 同じ初期値の store を 2 つ作り、A はチェーン（ノード列版の内部入口）・B は Tape 参照で `steps` 回学習し、
/// step ごとの loss・勾配・全パラメータを比較する。戻り値は各 step の loss（A）と集計。
pub(super) fn compare_on(
    device: Device,
    case: &ConvCase<'_>,
    opt: SgdConfig,
    steps: usize,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let ConvCase {
        x,
        y,
        params,
        specs,
    } = *case;
    let input_shape = x.shape().to_vec();
    let tape = crate::tape_for(device).expect("device");
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store_a, x).unwrap();
    let y_res = tape.upload_resident(&store_a, y).unwrap().0;

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for step in 0..steps {
        // A: チェーン（ノード列）。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let conv_params: Vec<Conv2dParams> = specs
            .iter()
            .map(|s| Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap())
            .collect();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let mut li = 0;
        for (s, cp) in specs.iter().zip(&conv_params) {
            nodes.push(ResidentChainNode::Conv2d {
                weight: &leaves[li],
                bias: s.bias.then(|| &leaves[li + 1]),
                params: cp,
                act: if s.relu {
                    Activation::Relu
                } else {
                    Activation::None
                },
            });
            li += 1 + usize::from(s.bias);
        }
        let handle = train_step_device_chain_nodes_with_loss(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &nodes,
            &opt,
            ResidentChainLoss::Mse,
        )
        .unwrap();
        drop(nodes);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);
        let grads_a: Vec<u32> = read_train_chain_grads(&store_a, &tape.0)
            .unwrap()
            .expect("成功した step の勾配")
            .iter()
            .flat_map(bits)
            .collect();

        // B: 独立した参照経路（Tape 側の演算だけ）。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut h = tape_b.var_no_grad(x);
        let mut li = 0;
        for s in specs {
            h = h
                .conv2d(
                    &vars[li],
                    s.bias.then(|| &vars[li + 1]),
                    s.stride,
                    s.pad,
                    s.dil,
                    s.groups,
                )
                .unwrap();
            if s.relu {
                h = h.relu();
            }
            li += 1 + usize::from(s.bias);
        }
        let loss = h.mse_loss(&tape_b.var_no_grad(y)).unwrap();
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        // 勾配（更新に使われたもの）の比較: B 側はホストへ読んだ勾配、A 側は連結バッファ。
        let grads_b: Vec<u32> = tape_b
            .param_grads_to_host(&store_b, &grads)
            .unwrap()
            .iter()
            .flat_map(bits)
            .collect();
        tape_b
            .step_device_param_store(&mut store_b, &grads, &opt)
            .unwrap();

        let tag = format!("{input_shape:?} {specs:?} {opt:?} step {step}");
        check(
            &[loss_a.to_bits()],
            &[loss_b.to_bits()],
            &format!("{tag} loss"),
            cmp,
            &mut stats,
        );
        check(&grads_a, &grads_b, &format!("{tag} grads"), cmp, &mut stats);
        let pa = tape.sync_device_param_store_to_host(&store_a).unwrap();
        let pb = tape.sync_device_param_store_to_host(&store_b).unwrap();
        assert_eq!(pa.len(), pb.len());
        for (i, (a, b)) in pa.iter().zip(&pb).enumerate() {
            check(
                &bits(a),
                &bits(b),
                &format!("{tag} param {i}"),
                cmp,
                &mut stats,
            );
        }
    }
    (losses, stats)
}

/// 直近の成功 step で更新に使われた勾配連結バッファを bit 列で読む（#4384 のテストが
/// `api_surface` の許可リストを変えずに使う入口。内部入口 `read_train_chain_grads` の参照はこのファイルに閉じる）。
pub(super) fn chain_grad_bits(
    store: &DeviceParamStore,
    tape: &fandhe_ai_autodiff::Tape,
) -> Vec<u32> {
    read_train_chain_grads(store, tape)
        .unwrap()
        .expect("成功した step の勾配")
        .iter()
        .flat_map(bits)
        .collect()
}

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

/// `Conv2d → ReLU → Conv2d`（bias あり）。
#[test]
fn cpu_conv_relu_conv_matches_reference_path() {
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        compare(
            &[3, 2, 9, 8],
            &[spec(4, 3, true, true), spec(3, 2, false, true)],
            opt,
            4,
            Cmp::BitExact,
        );
    }
}
/// groups 2・bias なし・末尾 ReLU（dPred に ReLU マスクを掛ける経路）。
#[test]
fn cpu_grouped_no_bias_and_final_relu_match_reference_path() {
    let grouped = Spec {
        groups: 2,
        ..spec(6, 3, true, false)
    };
    compare(
        &[2, 4, 8, 8],
        &[grouped, spec(4, 2, true, false)],
        momentum_config(),
        4,
        Cmp::BitExact,
    );
}

/// stride・padding・dilation を含む 1 層（先頭層だけなので dX は計算されない）と 2 層。
#[test]
fn cpu_stride_padding_dilation_match_reference_path() {
    let strided = Spec {
        cout: 5,
        k: [3, 2],
        stride: [2, 1],
        pad: [1, 2],
        dil: [1, 2],
        groups: 1,
        relu: false,
        bias: true,
    };
    compare(
        &[3, 3, 9, 7],
        &[strided],
        nesterov_config(),
        4,
        Cmp::BitExact,
    );
    let second = Spec {
        cout: 3,
        k: [2, 2],
        stride: [1, 2],
        pad: [1, 0],
        dil: [2, 1],
        groups: 1,
        relu: true,
        bias: true,
    };
    compare(
        &[3, 3, 12, 11],
        &[spec(4, 3, true, true), second],
        sgd(),
        3,
        Cmp::BitExact,
    );
}

/// N = 1（dW の N 軸縮約なし）・出力が 1x1（db の `N·P == 1` 直接コピー分岐）・3 層。
#[test]
fn cpu_batch_one_and_single_output_pixel_match_reference_path() {
    compare(
        &[1, 2, 6, 6],
        &[spec(3, 3, true, true), spec(2, 2, true, true)],
        sgd(),
        3,
        Cmp::BitExact,
    );
    compare(
        &[1, 2, 3, 3],
        &[spec(3, 3, false, true)],
        momentum_config(),
        3,
        Cmp::BitExact,
    );
    compare(
        &[2, 1, 10, 10],
        &[
            spec(3, 3, true, true),
            spec(3, 3, true, false),
            spec(2, 2, false, true),
        ],
        sgd(),
        3,
        Cmp::BitExact,
    );
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_conv_chain_trains_and_loss_decreases() {
    let (losses, _) = compare(
        &[4, 2, 8, 8],
        &[spec(4, 3, true, true), spec(2, 3, false, true)],
        SgdConfig::new(0.2),
        10,
        Cmp::BitExact,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// 感度確認: A 側の入力を 1 要素だけ変えると loss の比較が不一致で落ちる（比較が空振りしていないことの確認）。
#[test]
#[should_panic(expected = "input differs")]
fn cpu_comparison_is_sensitive_to_a_single_element_change() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let specs = [spec(3, 3, true, true)];
    let params = init_params(2, &specs);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x = tensor(1, &[2, 2, 6, 6]);
    let mut x_a = x.contiguous().as_slice().unwrap().to_vec();
    x_a[5] += 1.0;
    let x_a = Tensor::new(x_a, &[2, 2, 6, 6]).unwrap();
    let y = tensor(9, &[2, 3, 4, 4]);
    let x_res = tape.upload_resident(&store_a, &x_a).unwrap();
    let y_res = tape.upload_resident(&store_a, &y).unwrap().0;
    let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
    let cp = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let nodes = [ResidentChainNode::Conv2d {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        params: &cp,
        act: Activation::Relu,
    }];
    let handle = train_step_device_chain_nodes_with_loss(
        &mut store_a,
        &tape.0,
        &x_res.0,
        &y_res,
        &nodes,
        &sgd(),
        ResidentChainLoss::Mse,
    )
    .unwrap();
    let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
    let tape_b = crate::tape_for(device).unwrap();
    let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
    let h = tape_b
        .var_no_grad(&x)
        .conv2d(&vars[0], Some(&vars[1]), [1, 1], [0, 0], [1, 1], 1)
        .unwrap()
        .relu();
    let loss_b = h
        .mse_loss(&tape_b.var_no_grad(&y))
        .unwrap()
        .to_tensor()
        .get(&[])
        .unwrap();
    assert_eq!(loss_a.to_bits(), loss_b.to_bits(), "input differs by 1.0");
}

/// Conv2d を含む列の拒否（部品の発行前）: Linear との混在・CrossEntropy・未対応の活性化・形の不一致。
#[test]
fn cpu_conv_chain_rejections_are_typed_and_leave_the_store_usable() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let specs = [spec(3, 3, true, true)];
    let params = init_params(2, &specs);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x = tensor(1, &[2, 2, 6, 6]);
    let y = tensor(9, &[2, 3, 4, 4]);
    let x_res = tape.upload_resident(&store, &x).unwrap();
    let y_res = tape.upload_resident(&store, &y).unwrap().0;
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let cp = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let conv = |act| ResidentChainNode::Conv2d {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        params: &cp,
        act,
    };
    let run = |store: &mut DeviceParamStore,
               nodes: &[ResidentChainNode<'_, '_>],
               y_in: &_,
               loss: ResidentChainLoss| {
        train_step_device_chain_nodes_with_loss(store, &tape.0, &x_res.0, y_in, nodes, &sgd(), loss)
    };
    // CrossEntropy。
    assert!(matches!(
        run(
            &mut store,
            &[conv(Activation::Relu)],
            &y_res,
            ResidentChainLoss::CrossEntropyMean
        ),
        Err(BackendError::InvalidArgument(_))
    ));
    // Sigmoid。
    assert!(matches!(
        run(
            &mut store,
            &[conv(Activation::Sigmoid)],
            &y_res,
            ResidentChainLoss::Mse
        ),
        Err(BackendError::Unsupported(_))
    ));
    // Linear との混在。
    let mixed = [
        conv(Activation::Relu),
        ResidentChainNode::Linear {
            weight: &leaves[0],
            bias: None,
            act: Activation::None,
        },
    ];
    assert!(matches!(
        run(&mut store, &mixed, &y_res, ResidentChainLoss::Mse),
        Err(BackendError::Unsupported(_))
    ));
    // y の shape 不一致。
    let bad_y = tape
        .upload_resident(&store, &tensor(9, &[2, 3, 4, 5]))
        .unwrap()
        .0;
    assert!(matches!(
        run(
            &mut store,
            &[conv(Activation::Relu)],
            &bad_y,
            ResidentChainLoss::Mse
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 別の DeviceParamStore の葉（同じ Tape・slot は被覆条件を満たす）は黙って受理せず InvalidArgument。
    let other_store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let other_leaves = other_store.snapshot_resident_params(&tape.0).unwrap();
    let foreign = [ResidentChainNode::Conv2d {
        weight: &other_leaves[0],
        bias: Some(&other_leaves[1]),
        params: &cp,
        act: Activation::Relu,
    }];
    assert!(matches!(
        run(&mut store, &foreign, &y_res, ResidentChainLoss::Mse),
        Err(BackendError::InvalidArgument(_))
    ));
    // 拒否のあとも store は poison されず、正しい step が通る。
    run(
        &mut store,
        &[conv(Activation::Relu)],
        &y_res,
        ResidentChainLoss::Mse,
    )
    .unwrap();
}

/// P5 の公開入口（`init_device_param_store`）は Conv2d を引き続き `Unsupported` で拒否する（#4494 が解除したのは
/// `fit_on` の E1 のうち CPU 分だけで、P5 の入口の挙動は変えない）。
#[test]
fn p5_init_device_param_store_still_rejects_conv2d() {
    let model = Sequential::new()
        .add_conv2d(2, 3, [3, 3], [1, 1], [0, 0], [1, 1], 1, 1)
        .unwrap();
    assert!(model.contains_resident_unsupported_layer());
    let tape = crate::tape_for(Device::Cpu).unwrap();
    assert!(matches!(
        model.init_device_param_store(&tape),
        Err(BackendError::Unsupported(_))
    ));
}
