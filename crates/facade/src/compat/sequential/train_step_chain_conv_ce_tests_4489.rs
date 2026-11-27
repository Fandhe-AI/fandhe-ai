//! イシュー #4489: 常駐チェーンの Conv2d 列（`Conv/Pool → Flatten → Linear` で終わる列）の CrossEntropy（mean）を、
//! 同一デバイス（CPU）の独立した参照経路（Tape）と bit 比較する facade 側テスト（決定記録
//! `docs/compat-gpu-fit-entry-decision.md` の #4489 の節。承認記録の決定 2・3）。
//!
//! # 役割と参照経路
//! 内部入口 `train_step_device_chain_nodes_with_loss`（`ResidentChainLoss::CrossEntropyMean`）を `cfg(test)` から
//! 直接呼ぶ。比較基盤（層の型・入力一式）は #4385 のテストと共有する。参照経路はチェーンの部品を一切共有しない
//! Tape 側の演算（`conv2d`・`max_pool2d`・`flatten`・`matmul`・`add`・`relu`・`cross_entropy_loss(.., 1, Mean)`）→
//! `backward_device_param_store` → `step_device_param_store`。
//!
//! # 判定
//! すべて `Cmp::BitExact`（NaN のみクラス一致）。tolerance 定数・判定式・baseline は変えない。勾配の読み出しは
//! #4381 の `chain_grad_bits` を経由する（facade の `api_surface` が内部読み出し関数への言及を限るため）。
//! 空振り防止に `Stats::finite` の下限を assert し、目標クラスを 1 つ変えると比較が落ちる感度テストを置く。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（#4381 と同じ理由）。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
    upload_class_targets,
};
use fandhe_ai_tensor_core::{Conv2dParams, Device, Pool2dParams};

use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_ce_tests_4363::class_indices;
use super::train_step_chain_conv_tests_4381::{Spec, chain_grad_bits, spec};
use super::train_step_chain_flatten_tests_4385::{Case, L, c, conv_specs, lin, pool, sgd};

/// 最終 Linear の出力幅（= クラス数 C）。
fn classes_of(case: &Case) -> usize {
    case.layers
        .iter()
        .rev()
        .find_map(|l| match l {
            L::Lin { n, .. } => Some(*n),
            _ => None,
        })
        .unwrap()
}

/// A はチェーン・B は Tape 参照で `steps` 回学習し、step ごとの loss・勾配・全パラメータを bit 比較する。
/// `perturb` は A 側の目標だけを 1 要素変える感度テスト用（B は元の目標）。
fn compare(case: &Case, opt: SgdConfig, steps: usize, perturb: bool) -> (Vec<f32>, Stats) {
    let device = Device::Cpu;
    let n = case.x.shape()[0];
    let classes = classes_of(case);
    let targets = class_indices(77, n, classes);
    let mut targets_a = targets.contiguous().as_slice().unwrap().to_vec();
    if perturb {
        targets_a[0] = (targets_a[0] + 1) % classes as i32;
    }
    let targets_a = Tensor::new(targets_a, &[n]).unwrap();

    let tape = crate::tape_for(device).expect("device");
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store_a, &case.x).unwrap();
    let y_res = upload_class_targets(&store_a, &tape.0, &targets_a, classes, n).unwrap();
    let conv_params: Vec<Conv2dParams> = conv_specs(&case.layers)
        .iter()
        .map(|s| Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap())
        .collect();
    let pool_params: Vec<Pool2dParams> = case
        .layers
        .iter()
        .filter_map(|l| match l {
            L::Pool(p) => Some(Pool2dParams::new(p.k, p.stride, [0, 0], [1, 1]).unwrap()),
            _ => None,
        })
        .collect();
    let act = |relu: bool| {
        if relu {
            Activation::Relu
        } else {
            Activation::None
        }
    };

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for step in 0..steps {
        // A: チェーン（ノード列）。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let (mut li, mut ci, mut pi) = (0, 0, 0);
        for l in &case.layers {
            match l {
                L::Conv(s) => {
                    nodes.push(ResidentChainNode::Conv2d {
                        weight: &leaves[li],
                        bias: s.bias.then(|| &leaves[li + 1]),
                        params: &conv_params[ci],
                        act: act(s.relu),
                    });
                    li += 1 + usize::from(s.bias);
                    ci += 1;
                }
                L::Pool(_) => {
                    nodes.push(ResidentChainNode::MaxPool2d {
                        params: &pool_params[pi],
                    });
                    pi += 1;
                }
                L::Flatten => nodes.push(ResidentChainNode::Flatten {
                    start_dim: 1,
                    end_dim: 3,
                }),
                L::Lin { relu, bias, .. } => {
                    nodes.push(ResidentChainNode::Linear {
                        weight: &leaves[li],
                        bias: bias.then(|| &leaves[li + 1]),
                        act: act(*relu),
                    });
                    li += 1 + usize::from(*bias);
                }
            }
        }
        let handle = train_step_device_chain_nodes_with_loss(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &nodes,
            &opt,
            ResidentChainLoss::CrossEntropyMean,
        )
        .unwrap();
        drop(nodes);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);
        let grads_a = chain_grad_bits(&store_a, &tape.0);

        // B: 独立した参照経路（Tape 側の演算だけ）。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut h = tape_b.var_no_grad(&case.x);
        let mut li = 0;
        for l in &case.layers {
            match l {
                L::Conv(s) => {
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
                L::Pool(p) => {
                    h = h
                        .max_pool2d(p.k, p.stride, [0, 0], [1, 1], false)
                        .unwrap()
                        .0;
                }
                L::Flatten => h = h.flatten(1, 3).unwrap(),
                L::Lin { relu, bias, .. } => {
                    h = h.matmul(&vars[li]).unwrap();
                    if *bias {
                        h = h.add(&vars[li + 1]).unwrap();
                    }
                    if *relu {
                        h = h.relu();
                    }
                    li += 1 + usize::from(*bias);
                }
            }
        }
        let loss = h.cross_entropy_loss(&targets, 1, Reduction::Mean).unwrap();
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        let grads_b: Vec<u32> = tape_b
            .param_grads_to_host(&store_b, &grads)
            .unwrap()
            .iter()
            .flat_map(bits)
            .collect();
        tape_b
            .step_device_param_store(&mut store_b, &grads, &opt)
            .unwrap();

        let tag = format!("{:?} {:?} {opt:?} step {step}", case.x.shape(), case.layers);
        let cmp = Cmp::BitExact;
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

fn run_all_optimizers(input_shape: &[usize], layers: Vec<L>) {
    let case = Case::build(input_shape, layers);
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        let (losses, stats) = compare(&case, opt, 3, false);
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert_eq!(stats.bit_mismatch, 0);
        assert!(
            stats.finite > 0 && stats.finite * 2 > stats.total,
            "{stats:?}"
        );
    }
}

#[test]
fn cpu_conv_flatten_linear_ce_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 6, 6],
        vec![c(4, 3, false, true), L::Flatten, lin(5, false, true)],
    );
}

#[test]
fn cpu_conv_pool_flatten_linear_ce_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 8, 8],
        vec![
            c(4, 3, true, true),
            pool(2),
            L::Flatten,
            lin(3, false, true),
        ],
    );
}

#[test]
fn cpu_cnn_with_two_linears_ce_matches_reference_path() {
    run_all_optimizers(
        &[4, 1, 12, 12],
        vec![
            c(3, 3, true, true),
            pool(2),
            c(4, 3, true, true),
            pool(2),
            L::Flatten,
            lin(8, true, true),
            lin(3, false, true),
        ],
    );
}

/// N = 1・C = 2・bias なし・groups あり。
#[test]
fn cpu_edge_shapes_ce_match_reference_path() {
    run_all_optimizers(
        &[1, 2, 6, 6],
        vec![
            c(3, 3, true, false),
            pool(2),
            L::Flatten,
            lin(2, false, false),
        ],
    );
    let grouped = Spec {
        groups: 2,
        ..spec(6, 3, true, false)
    };
    run_all_optimizers(
        &[2, 4, 8, 8],
        vec![L::Conv(grouped), pool(2), L::Flatten, lin(4, false, true)],
    );
}

/// 学習が進む（有限な loss が 10 step で下がる）。
#[test]
fn cpu_conv_ce_chain_trains_and_loss_decreases() {
    let case = Case::build(
        &[4, 2, 8, 8],
        vec![
            c(4, 3, true, true),
            pool(2),
            L::Flatten,
            lin(6, true, true),
            lin(3, false, true),
        ],
    );
    let (losses, _) = compare(&case, SgdConfig::new(0.2), 10, false);
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// 感度確認: A 側の目標を 1 要素だけ変えると比較が不一致で落ちる（比較が空振りしていないことの確認）。
#[test]
#[should_panic]
fn cpu_ce_comparison_is_sensitive_to_a_single_target_change() {
    let case = Case::build(
        &[4, 2, 8, 8],
        vec![
            c(4, 3, true, true),
            pool(2),
            L::Flatten,
            lin(3, false, true),
        ],
    );
    let _ = compare(&case, sgd(), 1, true);
}

/// 拒否（部品の発行前・型付きエラー）。拒否のあとも store は使え、params は bit 不変。
#[test]
fn cpu_conv_ce_rejections_are_typed_and_leave_the_store_usable() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let case = Case::build(
        &[2, 2, 8, 8],
        vec![
            c(3, 3, true, true),
            pool(2),
            L::Flatten,
            lin(4, false, true),
        ],
    );
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store, &case.x).unwrap();
    let raw_y = tape.upload_resident(&store, &case.y).unwrap().0;
    let targets = class_indices(5, 2, 4);
    let ok_y = upload_class_targets(&store, &tape.0, &targets, 4, 2).unwrap();
    let wrong_c_y = upload_class_targets(&store, &tape.0, &targets, 5, 2).unwrap();
    let before = tape.sync_device_param_store_to_host(&store).unwrap();
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let s = conv_specs(&case.layers)[0];
    let cp = Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    let conv = ResidentChainNode::Conv2d {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        params: &cp,
        act: Activation::Relu,
    };
    let pool_node = ResidentChainNode::MaxPool2d { params: &pp };
    let flat = ResidentChainNode::Flatten {
        start_dim: 1,
        end_dim: 3,
    };
    let l1 = ResidentChainNode::Linear {
        weight: &leaves[2],
        bias: Some(&leaves[3]),
        act: Activation::None,
    };
    let run = |store: &mut DeviceParamStore, nodes: &[ResidentChainNode<'_, '_>], y| {
        train_step_device_chain_nodes_with_loss(
            store,
            &tape.0,
            &x_res.0,
            y,
            nodes,
            &sgd(),
            ResidentChainLoss::CrossEntropyMean,
        )
    };
    // 最終出力が rank 4（Flatten なし）。被覆検査を通すため conv の weight・bias だけの store で試す。
    let conv_refs: Vec<&Tensor<f32>> = case.params[..2].iter().collect();
    let mut conv_store = DeviceParamStore::new(&tape.0, &conv_refs).unwrap();
    let conv_x = tape.upload_resident(&conv_store, &case.x).unwrap();
    let conv_y = upload_class_targets(&conv_store, &tape.0, &targets, 4, 2).unwrap();
    let conv_leaves = conv_store.snapshot_resident_params(&tape.0).unwrap();
    let conv_only = ResidentChainNode::Conv2d {
        weight: &conv_leaves[0],
        bias: Some(&conv_leaves[1]),
        params: &cp,
        act: Activation::Relu,
    };
    assert!(matches!(
        train_step_device_chain_nodes_with_loss(
            &mut conv_store,
            &tape.0,
            &conv_x.0,
            &conv_y,
            &[conv_only],
            &sgd(),
            ResidentChainLoss::CrossEntropyMean,
        ),
        Err(BackendError::InvalidArgument(_))
    ));
    // 生の f32 の目標（shape `[N, C]`）。
    assert!(matches!(
        run(&mut store, &[conv, pool_node, flat, l1], &raw_y),
        Err(BackendError::ShapeMismatch(_))
    ));
    // クラス数 C の不一致。
    assert!(matches!(
        run(&mut store, &[conv, pool_node, flat, l1], &wrong_c_y),
        Err(BackendError::InvalidArgument(_))
    ));
    // 拒否のあとも params は bit 不変で、正しい目標なら学習できる。
    let after = tape.sync_device_param_store_to_host(&store).unwrap();
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(bits(a), bits(b));
    }
    run(&mut store, &[conv, pool_node, flat, l1], &ok_y).unwrap();
}
