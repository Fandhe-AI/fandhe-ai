//! イシュー #4384: 常駐チェーンの `Conv2d → MaxPool2d` 学習（forward・backward・SGD 更新）を、**同一デバイス
//! （CPU）上の独立した参照経路（Tape）**と bit 比較する facade 側テスト（決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17 の #4384 の節。承認記録〈#4361 の所有者承認〉の決定 2・3）。
//!
//! # 役割
//! #4381 と同じ内部入口 `train_step_device_chain_nodes_with_loss`（ノード列版）を `cfg(test)` から直接呼ぶ
//! （`Sequential::init_device_param_store` は Conv2d・MaxPool2d を含むモデルを E1 で拒否するため、store は
//! `DeviceParamStore::new` を直接作る。2 つの store には同じ初期パラメータを入れる）。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves` → Tape 側の演算（`Var::conv2d`・`relu`・`max_pool2d`・`mse_loss`）→
//! `backward_device_param_store` → `step_device_param_store`（SGD）。MaxPool2d の backward は Tape の
//! `Op::MaxPool2d` VJP で、チェーンの部品〈`max_pool2d_*_device_tracked`〉は使わない。
//! `forward_resident` は MaxPool2d を持たないため参照経路にならない。
//!
//! # 判定（承認記録 決定 2）
//! すべて `Cmp::BitExact`（NaN のみクラス一致）。**bit 不一致が出ても `BitOrComposite` へ切り替えない構成を
//! 先に確かめ、切り替えが要る場合だけ決定記録に実測として書く**。判定は緩めない。
//!
//! # 空振り防止
//! `check` は NaN 同士を一致とみなすため、`Stats::finite` の下限を assert する。比較の感度は
//! `cpu_maxpool_comparison_is_sensitive_to_a_single_element_change` で確かめる。
//!
//! # GPU（`#[ignore]`）
//! CUDA の MaxPool2d 常駐部品は実装済み（#4504。bit 比較は `backend-cuda` の
//! `tests/max_pool2d_device_real_device.rs` が同一デバイスの Tape と行う）が、CUDA・Metal・ROCm の Conv2d 常駐部品
//! （CUDA は forward #4502・backward #4503）と Metal・ROCm の MaxPool2d 部品は未実装（既定の `Unsupported`）なので、
//! **チェーン全体の同一デバイス比較は GPU では成立していない**。GPU のテストは書き込み前の `Unsupported` と
//! パラメータの bit 不変だけを確かめる。Metal の Conv2d forward（#4513）・backward（#4514）は実装済みだが、MaxPool2d は
//! 未実装のためチェーンは MaxPool2d forward で止まる（パラメータ更新の前）。MaxPool2d の 2 部品は
//! バックエンドへ直接呼ぶ（Metal は `Unsupported` を固定。CUDA は `Ok` と出力 shape を確かめる）。
//! GPU のチェーン部品が揃ったら Tape 参照との比較へ置き換える。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（#4381 と同じ理由）。

use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
};
use fandhe_ai_tensor_core::{Conv2dParams, Device, Pool2dParams};

use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_conv_tests_4381::{Spec, chain_grad_bits, init_params, spec, tensor};

/// MaxPool2d 1 層ぶんの構成（`Var::max_pool2d` の引数。`ceil_mode` は常に false）。
#[derive(Clone, Copy, Debug)]
struct PoolSpec {
    k: [usize; 2],
    stride: Option<[usize; 2]>,
    pad: [usize; 2],
    dil: [usize; 2],
}

const fn pool(k: usize, stride: Option<usize>) -> PoolSpec {
    PoolSpec {
        k: [k, k],
        stride: match stride {
            Some(s) => Some([s, s]),
            None => None,
        },
        pad: [0, 0],
        dil: [1, 1],
    }
}

#[derive(Clone, Copy, Debug)]
enum L {
    Conv(Spec),
    Pool(PoolSpec),
}

fn conv_specs(layers: &[L]) -> Vec<Spec> {
    layers
        .iter()
        .filter_map(|l| match l {
            L::Conv(s) => Some(*s),
            L::Pool(_) => None,
        })
        .collect()
}

/// Tape で出力形状を求める（チェーンの検査とは独立）。
fn out_shape_of(x: &Tensor<f32>, params: &[Tensor<f32>], layers: &[L]) -> Vec<usize> {
    let t = crate::tape_for(Device::Cpu).unwrap();
    let mut cur = t.0.var_no_grad(x);
    let vars: Vec<_> = params.iter().map(|p| t.0.var(p)).collect();
    let mut li = 0;
    for l in layers {
        match l {
            L::Conv(s) => {
                let b = s.bias.then(|| &vars[li + 1]);
                cur = cur
                    .conv2d(&vars[li], b, s.stride, s.pad, s.dil, s.groups)
                    .unwrap();
                li += 1 + usize::from(s.bias);
            }
            L::Pool(p) => {
                cur = cur
                    .max_pool2d(p.k, p.stride, p.pad, p.dil, false)
                    .unwrap()
                    .0;
            }
        }
    }
    cur.value().shape().to_vec()
}

/// 比較の入力一式。
struct Case {
    x: Tensor<f32>,
    y: Tensor<f32>,
    params: Vec<Tensor<f32>>,
    layers: Vec<L>,
}

impl Case {
    fn build(input_shape: &[usize], layers: Vec<L>) -> Self {
        let params = init_params(input_shape[1], &conv_specs(&layers));
        let x = tensor(1, input_shape);
        let y = tensor(9, &out_shape_of(&x, &params, &layers));
        Self {
            x,
            y,
            params,
            layers,
        }
    }
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は Tape 参照で `steps` 回学習し、step ごとの loss・勾配・
/// 全パラメータを bit 比較する。戻り値は各 step の loss（A）と集計。
fn compare(case: &Case, opt: SgdConfig, steps: usize) -> (Vec<f32>, Stats) {
    let device = Device::Cpu;
    let Case {
        x,
        y,
        params,
        layers,
    } = case;
    let tape = crate::tape_for(device).expect("device");
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store_a, x).unwrap();
    let y_res = tape.upload_resident(&store_a, y).unwrap().0;
    let conv_params: Vec<Conv2dParams> = conv_specs(layers)
        .iter()
        .map(|s| Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap())
        .collect();
    let pool_params: Vec<Pool2dParams> = layers
        .iter()
        .filter_map(|l| match l {
            L::Pool(p) => Some(Pool2dParams::new(p.k, p.stride, p.pad, p.dil).unwrap()),
            L::Conv(_) => None,
        })
        .collect();

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for step in 0..steps {
        // A: チェーン（ノード列）。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let (mut li, mut ci, mut pi) = (0, 0, 0);
        for l in layers {
            match l {
                L::Conv(s) => {
                    nodes.push(ResidentChainNode::Conv2d {
                        weight: &leaves[li],
                        bias: s.bias.then(|| &leaves[li + 1]),
                        params: &conv_params[ci],
                        act: if s.relu {
                            Activation::Relu
                        } else {
                            Activation::None
                        },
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
            }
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
        let grads_a = chain_grad_bits(&store_a, &tape.0);

        // B: 独立した参照経路（Tape 側の演算だけ）。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut h = tape_b.var_no_grad(x);
        let mut li = 0;
        for l in layers {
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
                    h = h.max_pool2d(p.k, p.stride, p.pad, p.dil, false).unwrap().0;
                }
            }
        }
        let loss = h.mse_loss(&tape_b.var_no_grad(y)).unwrap();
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

        let tag = format!("{:?} {layers:?} {opt:?} step {step}", x.shape());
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

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

fn run_all_optimizers(input_shape: &[usize], layers: Vec<L>) {
    let case = Case::build(input_shape, layers);
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        let (losses, stats) = compare(&case, opt, 3);
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert_eq!(stats.bit_mismatch, 0);
        assert!(
            stats.finite > 0 && stats.finite * 2 > stats.total,
            "{stats:?}"
        );
    }
}

fn c(cout: usize, k: usize, relu: bool, bias: bool) -> L {
    L::Conv(spec(cout, k, relu, bias))
}

/// `Conv2d → MaxPool2d(k2 s2)`（非重なり）。
#[test]
fn cpu_conv_pool_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 8, 8],
        vec![c(4, 3, false, true), L::Pool(pool(2, Some(2)))],
    );
}

/// `Conv2d(ReLU) → MaxPool2d`: ReLU の 0 がタイを作る。
#[test]
fn cpu_conv_relu_pool_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 8, 8],
        vec![c(4, 3, true, true), L::Pool(pool(2, None))],
    );
}

/// `Conv2d → MaxPool2d → Conv2d → MaxPool2d`（Conv の dX が Pool の dX を受ける・Pool が Conv の dX を渡す）。
#[test]
fn cpu_conv_pool_conv_pool_matches_reference_path() {
    run_all_optimizers(
        &[2, 2, 12, 12],
        vec![
            c(3, 3, true, true),
            L::Pool(pool(2, Some(2))),
            c(2, 2, false, true),
            L::Pool(pool(2, Some(2))),
        ],
    );
}

/// 窓が重なる構成（stride < kernel）: scatter の加算順が結果に効く。
#[test]
fn cpu_overlapping_windows_match_reference_path() {
    run_all_optimizers(
        &[2, 2, 9, 9],
        vec![c(3, 3, true, true), L::Pool(pool(3, Some(1)))],
    );
    let padded = PoolSpec {
        k: [3, 3],
        stride: Some([2, 2]),
        pad: [1, 1],
        dil: [1, 1],
    };
    run_all_optimizers(&[2, 2, 9, 9], vec![c(3, 3, true, true), L::Pool(padded)]);
}

/// dilation 2・非対称 kernel／stride／padding。
#[test]
fn cpu_dilation_and_asymmetric_windows_match_reference_path() {
    let dilated = PoolSpec {
        k: [2, 2],
        stride: Some([1, 1]),
        pad: [0, 0],
        dil: [2, 2],
    };
    run_all_optimizers(&[2, 2, 9, 9], vec![c(3, 3, false, true), L::Pool(dilated)]);
    let asym = PoolSpec {
        k: [3, 2],
        stride: Some([2, 1]),
        pad: [1, 1],
        dil: [1, 2],
    };
    run_all_optimizers(&[2, 2, 10, 9], vec![c(3, 3, true, true), L::Pool(asym)]);
}

/// 連続する MaxPool2d。
#[test]
fn cpu_consecutive_pools_match_reference_path() {
    run_all_optimizers(
        &[2, 2, 16, 16],
        vec![
            c(3, 3, true, true),
            L::Pool(pool(2, Some(2))),
            L::Pool(pool(2, Some(2))),
        ],
    );
}

/// groups あり Conv2d → MaxPool2d。
#[test]
fn cpu_grouped_conv_pool_matches_reference_path() {
    let grouped = Spec {
        groups: 2,
        ..spec(6, 3, true, false)
    };
    run_all_optimizers(
        &[2, 4, 8, 8],
        vec![L::Conv(grouped), L::Pool(pool(2, Some(2)))],
    );
}

/// N = 1・Pool の出力が 1x1。
#[test]
fn cpu_batch_one_and_single_output_pixel_match_reference_path() {
    run_all_optimizers(
        &[1, 2, 6, 6],
        vec![c(3, 3, true, true), L::Pool(pool(2, Some(2)))],
    );
    run_all_optimizers(
        &[2, 2, 4, 4],
        vec![c(3, 3, true, true), L::Pool(pool(2, Some(2)))],
    );
}

/// y に NaN を含む（単層の `Conv2d → MaxPool2d`）: loss・勾配の NaN をクラス一致で比べる。
#[test]
fn cpu_nan_target_matches_reference_path() {
    let mut case = Case::build(
        &[2, 2, 8, 8],
        vec![c(3, 3, false, true), L::Pool(pool(2, Some(2)))],
    );
    let mut y = case.y.contiguous().as_slice().unwrap().to_vec();
    y[3] = f32::NAN;
    case.y = Tensor::new(y, case.y.shape()).unwrap();
    let (_losses, stats) = compare(&case, sgd(), 2);
    assert_eq!(stats.bit_mismatch, 0);
    assert!(stats.finite > 0, "{stats:?}");
}

/// 学習が進む（有限な loss が 10 step で下がる）ことの確認。
#[test]
fn cpu_conv_pool_chain_trains_and_loss_decreases() {
    let case = Case::build(
        &[4, 2, 8, 8],
        vec![
            c(4, 3, true, true),
            L::Pool(pool(2, Some(2))),
            c(2, 2, false, true),
        ],
    );
    let (losses, _) = compare(&case, SgdConfig::new(0.2), 10);
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// 感度確認: A 側の入力を 1 要素だけ変えると loss の比較が不一致で落ちる（比較が空振りしていないことの確認）。
#[test]
#[should_panic(expected = "input differs")]
fn cpu_maxpool_comparison_is_sensitive_to_a_single_element_change() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let case = Case::build(
        &[2, 2, 6, 6],
        vec![c(3, 3, true, true), L::Pool(pool(2, Some(2)))],
    );
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut x_a = case.x.contiguous().as_slice().unwrap().to_vec();
    x_a[14] += 100.0;
    let x_a = Tensor::new(x_a, case.x.shape()).unwrap();
    let x_res = tape.upload_resident(&store_a, &x_a).unwrap();
    let y_res = tape.upload_resident(&store_a, &case.y).unwrap().0;
    let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
    let cp = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    // 感度確認は pad 0 の Conv で組むため、y は Tape で求め直す。
    let y = {
        let t = crate::tape_for(device).unwrap();
        let w = t.0.var(&case.params[0]);
        let b = t.0.var(&case.params[1]);
        let h =
            t.0.var_no_grad(&case.x)
                .conv2d(&w, Some(&b), [1, 1], [0, 0], [1, 1], 1)
                .unwrap()
                .relu()
                .max_pool2d([2, 2], Some([2, 2]), [0, 0], [1, 1], false)
                .unwrap()
                .0;
        tensor(9, h.value().shape())
    };
    let y_res2 = tape.upload_resident(&store_a, &y).unwrap().0;
    let _ = y_res;
    let nodes = [
        ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act: Activation::Relu,
        },
        ResidentChainNode::MaxPool2d { params: &pp },
    ];
    let handle = train_step_device_chain_nodes_with_loss(
        &mut store_a,
        &tape.0,
        &x_res.0,
        &y_res2,
        &nodes,
        &sgd(),
        ResidentChainLoss::Mse,
    )
    .unwrap();
    let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
    let tape_b = crate::tape_for(device).unwrap();
    let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
    let h = tape_b
        .var_no_grad(&case.x)
        .conv2d(&vars[0], Some(&vars[1]), [1, 1], [0, 0], [1, 1], 1)
        .unwrap()
        .relu()
        .max_pool2d([2, 2], Some([2, 2]), [0, 0], [1, 1], false)
        .unwrap()
        .0;
    let loss_b = h
        .mse_loss(&tape_b.var_no_grad(&y))
        .unwrap()
        .to_tensor()
        .get(&[])
        .unwrap();
    assert_eq!(loss_a.to_bits(), loss_b.to_bits(), "input differs by 100.0");
}

/// P5 の公開入口（`init_device_param_store`）は Conv2d・MaxPool2d を引き続き `Unsupported` で拒否する（#4494 が解除したのは
/// `fit_on` の E1 のうち CPU 分だけ）。
#[test]
fn p5_init_device_param_store_still_rejects_conv2d_and_maxpool2d() {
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

/// Conv2d・MaxPool2d を含む列の拒否（部品の発行前）: 先頭の MaxPool2d・MaxPool2d だけの列・Linear との混在・
/// CrossEntropy・y の shape 不一致・空窓。拒否のあとも store は使える。
#[test]
fn cpu_maxpool_chain_rejections_are_typed_and_leave_the_store_usable() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let case = Case::build(
        &[2, 2, 8, 8],
        vec![c(3, 3, true, true), L::Pool(pool(2, Some(2)))],
    );
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store, &case.x).unwrap();
    let y_res = tape.upload_resident(&store, &case.y).unwrap().0;
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let cp = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    let big = Pool2dParams::new([9, 9], None, [0, 0], [1, 1]).unwrap();
    let conv = ResidentChainNode::Conv2d {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        params: &cp,
        act: Activation::Relu,
    };
    let pool_node = ResidentChainNode::MaxPool2d { params: &pp };
    let run = |store: &mut DeviceParamStore,
               nodes: &[ResidentChainNode<'_, '_>],
               y_in: &_,
               loss: ResidentChainLoss| {
        train_step_device_chain_nodes_with_loss(store, &tape.0, &x_res.0, y_in, nodes, &sgd(), loss)
    };
    // 先頭の MaxPool2d・MaxPool2d だけの列。
    for nodes in [
        vec![pool_node, conv],
        vec![pool_node],
        vec![pool_node, pool_node],
    ] {
        assert!(matches!(
            run(&mut store, &nodes, &y_res, ResidentChainLoss::Mse),
            Err(BackendError::Unsupported(_))
        ));
    }
    // Linear との混在。
    let lin = ResidentChainNode::Linear {
        weight: &leaves[0],
        bias: None,
        act: Activation::None,
    };
    for nodes in [vec![conv, pool_node, lin], vec![lin, pool_node]] {
        assert!(matches!(
            run(&mut store, &nodes, &y_res, ResidentChainLoss::Mse),
            Err(BackendError::Unsupported(_))
        ));
    }
    // CrossEntropy。
    assert!(matches!(
        run(
            &mut store,
            &[conv, pool_node],
            &y_res,
            ResidentChainLoss::CrossEntropyMean
        ),
        Err(BackendError::InvalidArgument(_))
    ));
    // y の shape 不一致。
    let bad_y = tape
        .upload_resident(&store, &tensor(9, &[2, 3, 4, 5]))
        .unwrap()
        .0;
    assert!(matches!(
        run(
            &mut store,
            &[conv, pool_node],
            &bad_y,
            ResidentChainLoss::Mse
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 窓が入力より大きい（空窓）。
    let big_node = ResidentChainNode::MaxPool2d { params: &big };
    assert!(matches!(
        run(
            &mut store,
            &[conv, big_node],
            &y_res,
            ResidentChainLoss::Mse
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 拒否のあとも store は poison されず、正しい step が通る。
    run(
        &mut store,
        &[conv, pool_node],
        &y_res,
        ResidentChainLoss::Mse,
    )
    .unwrap();
}

// ---- GPU（`#[ignore]`・実機）。Conv2d backward・MaxPool2d 部品が未実装のため、チェーンはパラメータ更新前の拒否だけを確かめる ----

/// MaxPool2d の 2 部品が既定の `Unsupported` であることを、バックエンドへ直接呼んで確かめる（Metal）。チェーンは
/// 先に止まる部品（CUDA は Conv2d、Metal は MaxPool2d forward）の手前で打ち切られうるため、部品単体の固定はここで補う。
#[cfg(target_os = "macos")]
fn gpu_pool_parts_are_unsupported(ops: &dyn fandhe_ai_tensor_core::BackendOps) {
    use fandhe_ai_tensor_core::DispatchFailureCell;
    use fandhe_ai_tensor_core::buffer::DeviceBufferView;
    let mem = ops.memory_ops().expect("GPU は MemoryOps を持つ");
    let x = mem
        .upload(&Tensor::new(vec![0.5f32; 16], &[1, 1, 4, 4]).unwrap())
        .unwrap();
    let g = mem
        .upload(&Tensor::new(vec![1.0f32; 4], &[1, 1, 2, 2]).unwrap())
        .unwrap();
    let pp = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    let token = DispatchFailureCell::new();
    assert!(matches!(
        ops.max_pool2d_forward_device_tracked(&x, &pp, &token),
        Err(BackendError::Unsupported(_))
    ));
    let xv = DeviceBufferView::new(&x, 0, x.shape()).unwrap();
    let gv = DeviceBufferView::new(&g, 0, g.shape()).unwrap();
    assert!(matches!(
        ops.max_pool2d_backward_device_tracked(xv, gv, &pp, &token),
        Err(BackendError::Unsupported(_))
    ));
}

/// CUDA の MaxPool2d の 2 部品（#4504）が `Ok` を返し、出力 shape が正しいことを確かめる。bit 一致の比較は
/// `backend-cuda` の `tests/max_pool2d_device_real_device.rs`（同一デバイスの Tape との比較）が担う。
#[cfg(unix)]
fn cuda_pool_parts_run(ops: &dyn fandhe_ai_tensor_core::BackendOps) {
    use fandhe_ai_tensor_core::DispatchFailureCell;
    use fandhe_ai_tensor_core::buffer::DeviceBufferView;
    let mem = ops.memory_ops().expect("GPU は MemoryOps を持つ");
    let x = mem
        .upload(&Tensor::new(vec![0.5f32; 16], &[1, 1, 4, 4]).unwrap())
        .unwrap();
    let g = mem
        .upload(&Tensor::new(vec![1.0f32; 4], &[1, 1, 2, 2]).unwrap())
        .unwrap();
    let pp = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
    // backward は形状を準備していないと InvalidArgument で拒否する（ステップ外で事前に準備する契約）。
    ops.prepare_max_pool2d_device(x.shape(), &pp).unwrap();
    let token = DispatchFailureCell::new();
    let y = ops
        .max_pool2d_forward_device_tracked(&x, &pp, &token)
        .unwrap();
    assert_eq!(y.shape(), &[1, 1, 2, 2]);
    let xv = DeviceBufferView::new(&x, 0, x.shape()).unwrap();
    let gv = DeviceBufferView::new(&g, 0, g.shape()).unwrap();
    let dx = ops
        .max_pool2d_backward_device_tracked(xv, gv, &pp, &token)
        .unwrap();
    assert_eq!(dx.shape(), &[1, 1, 4, 4]);
}

/// GPU のチェーンは最初の書き込み前に `Unsupported` で止まり、パラメータが bit 単位で不変であることを確かめる。
/// `Unsupported` 以外（`Ok` を含む）は失敗にする（スキップ・合格にはしない）。ROCm は `memory_ops()` が `None` で
/// `DeviceParamStore` を作れないため対象外。
#[cfg(any(unix, target_os = "macos"))]
fn gpu_conv_pool_chain_rejects_before_writing(device: Device) {
    let case = Case::build(
        &[2, 2, 8, 8],
        vec![c(3, 3, true, true), L::Pool(pool(2, Some(2)))],
    );
    let tape = crate::tape_for(device).expect("実機が必要");
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store, &case.x).unwrap();
    let y_res = tape.upload_resident(&store, &case.y).unwrap().0;
    let before: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let cp = Conv2dParams::new([3, 3], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    let nodes = [
        ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act: Activation::Relu,
        },
        ResidentChainNode::MaxPool2d { params: &pp },
    ];
    let train = train_step_device_chain_nodes_with_loss(
        &mut store,
        &tape.0,
        &x_res.0,
        &y_res,
        &nodes,
        &SgdConfig::new(0.05),
        ResidentChainLoss::Mse,
    );
    assert!(
        matches!(train, Err(BackendError::Unsupported(_))),
        "GPU の Conv2d／MaxPool2d 部品は未実装（CUDA は #4502・#4503。Metal は Conv2d forward #4513・backward #4514 で実装済みだが MaxPool2d は未実装）なので Unsupported のはず"
    );
    drop(leaves);
    let after: Vec<Vec<u32>> = tape
        .sync_device_param_store_to_host(&store)
        .unwrap()
        .iter()
        .map(bits)
        .collect();
    assert_eq!(before, after, "拒否時は params 不変");
}

#[cfg(unix)]
mod cuda {
    use super::*;

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_conv_pool_chain_rejects_before_writing() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        gpu_conv_pool_chain_rejects_before_writing(Device::Cuda(0));
        cuda_pool_parts_run(&fandhe_ai_backend_cuda::CudaBackendOps::new(0));
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_conv_pool_chain_rejects_before_writing() {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        gpu_conv_pool_chain_rejects_before_writing(Device::Metal);
        gpu_pool_parts_are_unsupported(&fandhe_ai_backend_metal::MetalBackendOps::new());
    }
}
