//! イシュー #4385: 常駐チェーンの `Conv2d → MaxPool2d → Flatten → Linear` 混在列の学習（forward・backward・
//! SGD 更新）を、**同一デバイス（CPU）上の独立した参照経路（Tape）**と bit 比較する facade 側テスト（決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §9・§17 の #4385 の節。承認記録〈#4361 の所有者承認〉の決定 2・3）。
//!
//! # 役割
//! #4381・#4384 と同じ内部入口 `train_step_device_chain_nodes_with_loss`（ノード列版）を `cfg(test)` から直接呼ぶ
//! （`Sequential::init_device_param_store` は Conv2d を含むモデルを E1 で拒否するため、store は
//! `DeviceParamStore::new` を直接作る。2 つの store には同じ初期パラメータを入れる）。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves` → Tape 側の演算（`Var::conv2d`・`max_pool2d`・`flatten(1, 3)`・`matmul`・
//! `add`・`relu`・`mse_loss`）→ `backward_device_param_store` → `step_device_param_store`（SGD）。
//! `forward_resident` は Conv2d・MaxPool2d を持たないため参照経路にならない。
//!
//! # 判定（承認記録 決定 2）
//! すべて `Cmp::BitExact`（NaN のみクラス一致）。参照経路は CPU 上の Tape 経路そのものなので、受け入れ条件の
//! 「CPU 参照実装との数値一致」と決定 2 の「同一デバイスの独立した参照経路との bit 一致」は同じ比較である。
//! bit 一致は REQ-2 統一複合判定（相対 1e-3 未満 または 絶対 1e-5 未満）より強い条件なので、bit 一致すれば
//! REQ-2 も満たす。tolerance 定数・判定式・baseline は変えない。bit 不一致が出ても `BitOrComposite` へは黙って
//! 切り替えず、切り替えが要る場合だけ決定記録に実測として書く。
//!
//! # 空振り防止
//! `check` は NaN 同士を一致とみなすため、`Stats::finite` の下限を assert する。比較の感度は
//! `cpu_flatten_comparison_is_sensitive_to_a_single_element_change` で確かめる。
//!
//! # GPU（`#[ignore]`）
//! ROCm の Conv2d 常駐部品と CUDA の Conv2d backward（#4503）は未実装（既定の `Unsupported`。Conv2d forward は
//! CUDA が #4502 で実装済み）なので、**CUDA ではこのチェーンの学習の同一デバイス比較は成立していない**。CUDA の
//! テストは書き込み前の `Unsupported`（Conv2d backward 等の未実装部品で止まる。パラメータ更新の前）と
//! パラメータの bit 不変だけを確かめる。Metal は Conv2d forward・backward（#4513・#4514）・MaxPool2d（#4515）・Flatten・
//! Linear・Mse・SGD が揃い、チェーンは拒否されないため、拒否検査は置かず、`mod metal` の `#[ignore]` テストが
//! 同一デバイスの Tape と BitExact で比べる（実機は #4520。判定は実測の前に緩めない）。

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

/// MaxPool2d 1 層ぶんの構成（`ceil_mode` は常に false）。
#[derive(Clone, Copy, Debug)]
pub(super) struct PoolSpec {
    pub(super) k: [usize; 2],
    pub(super) stride: Option<[usize; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum L {
    Conv(Spec),
    Pool(PoolSpec),
    Flatten,
    Lin { n: usize, relu: bool, bias: bool },
}

pub(super) fn c(cout: usize, k: usize, relu: bool, bias: bool) -> L {
    L::Conv(spec(cout, k, relu, bias))
}

pub(super) fn pool(k: usize) -> L {
    L::Pool(PoolSpec {
        k: [k, k],
        stride: Some([k, k]),
    })
}

pub(super) fn lin(n: usize, relu: bool, bias: bool) -> L {
    L::Lin { n, relu, bias }
}

pub(super) fn conv_specs(layers: &[L]) -> Vec<Spec> {
    layers
        .iter()
        .filter_map(|l| match l {
            L::Conv(s) => Some(*s),
            _ => None,
        })
        .collect()
}

/// Flatten 直前（Conv・Pool 領域）の出力形状を Tape で求める（チェーンの検査とは独立）。
fn conv_region_shape(x: &Tensor<f32>, params: &[Tensor<f32>], layers: &[L]) -> Vec<usize> {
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
                    .max_pool2d(p.k, p.stride, [0, 0], [1, 1], false)
                    .unwrap()
                    .0;
            }
            L::Flatten | L::Lin { .. } => break,
        }
    }
    cur.value().shape().to_vec()
}

/// 比較の入力一式。`params` は Conv の (weight, bias) → Linear の (weight, bias) の順（層の並び順）。
pub(super) struct Case {
    pub(super) x: Tensor<f32>,
    pub(super) y: Tensor<f32>,
    pub(super) params: Vec<Tensor<f32>>,
    pub(super) layers: Vec<L>,
}

impl Case {
    pub(super) fn build(input_shape: &[usize], layers: Vec<L>) -> Self {
        let mut params = init_params(input_shape[1], &conv_specs(&layers));
        let x = tensor(1, input_shape);
        let region = conv_region_shape(&x, &params, &layers);
        let mut k: usize = region[1..].iter().product();
        let mut n_last = k;
        for (i, l) in layers.iter().enumerate() {
            if let L::Lin { n, bias, .. } = l {
                params.push(tensor(300 + i as u64, &[k, *n]));
                if *bias {
                    params.push(tensor(400 + i as u64, &[*n]));
                }
                k = *n;
                n_last = *n;
            }
        }
        let y = tensor(9, &[input_shape[0], n_last]);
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
    compare_on(Device::Cpu, case, opt, steps)
}

/// [`compare`] の実行デバイス指定版。A（チェーン）・B（Tape 参照）・store を同じ `device` に置く（Metal 実機テストが使う）。
fn compare_on(device: Device, case: &Case, opt: SgdConfig, steps: usize) -> (Vec<f32>, Stats) {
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
            L::Pool(p) => Some(Pool2dParams::new(p.k, p.stride, [0, 0], [1, 1]).unwrap()),
            _ => None,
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
            let act = |relu: bool| {
                if relu {
                    Activation::Relu
                } else {
                    Activation::None
                }
            };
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
            ResidentChainLoss::Mse,
        )
        .unwrap();
        drop(nodes);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);
        let grads_a = chain_grad_bits(&store_a, &tape.0);

        // B: 独立した参照経路（Tape 側の演算だけ。層ごとに組む）。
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

pub(super) fn sgd() -> SgdConfig {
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

/// ReLU マスクで継ぎ目を吸収できない最小例: `Conv2d(None) → Flatten → Linear`。
#[test]
fn cpu_conv_flatten_linear_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 6, 6],
        vec![c(4, 3, false, true), L::Flatten, lin(5, false, true)],
    );
}

/// 受け入れ条件の列: `Conv2d → MaxPool2d → Flatten → Linear`。
#[test]
fn cpu_conv_pool_flatten_linear_matches_reference_path() {
    run_all_optimizers(
        &[3, 2, 8, 8],
        vec![
            c(4, 3, false, true),
            pool(2),
            L::Flatten,
            lin(6, false, true),
        ],
    );
}

/// ハンズオンに近い CNN: `Conv(ReLU) → Pool → Conv(ReLU) → Pool → Flatten → Linear(ReLU) → Linear`。
#[test]
fn cpu_cnn_with_two_linears_matches_reference_path() {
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

/// bias なし・出力幅 1・末尾 ReLU・N = 1・Pool の出力が 1×1（F = C）。
#[test]
fn cpu_edge_shapes_match_reference_path() {
    run_all_optimizers(
        &[2, 2, 6, 6],
        vec![
            c(3, 3, true, false),
            pool(2),
            L::Flatten,
            lin(4, true, false),
            lin(1, false, false),
        ],
    );
    run_all_optimizers(
        &[1, 2, 6, 6],
        vec![c(3, 3, true, true), pool(2), L::Flatten, lin(2, true, true)],
    );
    // Pool の出力が 1×1（F = C）。
    run_all_optimizers(
        &[2, 2, 6, 6],
        vec![
            c(3, 3, true, true),
            pool(4),
            L::Flatten,
            lin(2, false, true),
        ],
    );
}

/// groups あり Conv2d。
#[test]
fn cpu_grouped_conv_flatten_linear_matches_reference_path() {
    let grouped = Spec {
        groups: 2,
        ..spec(6, 3, true, false)
    };
    run_all_optimizers(
        &[2, 4, 8, 8],
        vec![L::Conv(grouped), pool(2), L::Flatten, lin(3, false, true)],
    );
}

/// y に NaN を含む: loss・勾配の NaN をクラス一致で比べる。
#[test]
fn cpu_nan_target_matches_reference_path() {
    let mut case = Case::build(
        &[2, 2, 8, 8],
        vec![
            c(3, 3, false, true),
            pool(2),
            L::Flatten,
            lin(4, false, true),
        ],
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
fn cpu_cnn_chain_trains_and_loss_decreases() {
    let case = Case::build(
        &[4, 2, 8, 8],
        vec![
            c(4, 3, true, true),
            pool(2),
            L::Flatten,
            lin(6, true, true),
            lin(2, false, true),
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
fn cpu_flatten_comparison_is_sensitive_to_a_single_element_change() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let case = Case::build(
        &[2, 2, 6, 6],
        vec![
            c(3, 3, true, true),
            pool(2),
            L::Flatten,
            lin(3, false, true),
        ],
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
    // Case の Conv は pad 1（`spec`）なので、同じ Conv2dParams を spec から作る。
    let s = conv_specs(&case.layers)[0];
    let cp = Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    let nodes = [
        ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act: Activation::Relu,
        },
        ResidentChainNode::MaxPool2d { params: &pp },
        ResidentChainNode::Flatten {
            start_dim: 1,
            end_dim: 3,
        },
        ResidentChainNode::Linear {
            weight: &leaves[2],
            bias: Some(&leaves[3]),
            act: Activation::None,
        },
    ];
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
        .var_no_grad(&case.x)
        .conv2d(&vars[0], Some(&vars[1]), s.stride, s.pad, s.dil, s.groups)
        .unwrap()
        .relu()
        .max_pool2d([2, 2], Some([2, 2]), [0, 0], [1, 1], false)
        .unwrap()
        .0
        .flatten(1, 3)
        .unwrap()
        .matmul(&vars[2])
        .unwrap()
        .add(&vars[3])
        .unwrap();
    let loss_b = h
        .mse_loss(&tape_b.var_no_grad(&case.y))
        .unwrap()
        .to_tensor()
        .get(&[])
        .unwrap();
    assert_eq!(loss_a.to_bits(), loss_b.to_bits(), "input differs by 100.0");
}

/// 拒否（部品の発行前・型付きエラー）。拒否のあとも store は使える。
#[test]
fn cpu_flatten_chain_rejections_are_typed_and_leave_the_store_usable() {
    let device = Device::Cpu;
    let tape = crate::tape_for(device).unwrap();
    let case = Case::build(
        &[2, 2, 8, 8],
        vec![
            c(3, 3, true, true),
            pool(2),
            L::Flatten,
            lin(4, true, true),
            lin(2, false, true),
        ],
    );
    let refs: Vec<&Tensor<f32>> = case.params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store, &case.x).unwrap();
    let y_res = tape.upload_resident(&store, &case.y).unwrap().0;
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
        act: Activation::Relu,
    };
    let l2 = ResidentChainNode::Linear {
        weight: &leaves[4],
        bias: Some(&leaves[5]),
        act: Activation::None,
    };
    let run = |store: &mut DeviceParamStore,
               nodes: &[ResidentChainNode<'_, '_>],
               loss: ResidentChainLoss| {
        train_step_device_chain_nodes_with_loss(
            store,
            &tape.0,
            &x_res.0,
            &y_res,
            nodes,
            &sgd(),
            loss,
        )
    };
    let unsupported = |r: Result<_, BackendError>, what: &str| {
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{what}");
    };
    // Flatten の次元違い。
    for (a, b) in [(0, 3), (2, 3), (1, 2), (0, 1)] {
        let bad = ResidentChainNode::Flatten {
            start_dim: a,
            end_dim: b,
        };
        unsupported(
            run(
                &mut store,
                &[conv, pool_node, bad, l1, l2],
                ResidentChainLoss::Mse,
            ),
            "flatten dims",
        );
    }
    // 位置の違い: 先頭 Flatten・Flatten 終わり・2 回目の Flatten・Flatten の後ろの Conv/Pool・Flatten なし。
    unsupported(
        run(&mut store, &[flat, l1, l2], ResidentChainLoss::Mse),
        "first flatten",
    );
    unsupported(
        run(&mut store, &[conv, pool_node, flat], ResidentChainLoss::Mse),
        "trailing flatten",
    );
    unsupported(
        run(
            &mut store,
            &[conv, flat, flat, l1, l2],
            ResidentChainLoss::Mse,
        ),
        "double flatten",
    );
    unsupported(
        run(
            &mut store,
            &[conv, flat, conv, l1, l2],
            ResidentChainLoss::Mse,
        ),
        "conv after flatten",
    );
    unsupported(
        run(
            &mut store,
            &[conv, flat, pool_node, l1, l2],
            ResidentChainLoss::Mse,
        ),
        "pool after flatten",
    );
    unsupported(
        run(
            &mut store,
            &[conv, pool_node, l1, l2],
            ResidentChainLoss::Mse,
        ),
        "linear without flatten",
    );
    unsupported(
        run(&mut store, &[l1, flat, l2], ResidentChainLoss::Mse),
        "linear before flatten",
    );
    // Flatten 後の Linear の活性化が Sigmoid。
    let sig = ResidentChainNode::Linear {
        weight: &leaves[4],
        bias: Some(&leaves[5]),
        act: Activation::Sigmoid,
    };
    unsupported(
        run(
            &mut store,
            &[conv, pool_node, flat, l1, sig],
            ResidentChainLoss::Mse,
        ),
        "sigmoid after flatten",
    );
    // CrossEntropy は生の f32 `y`（目標ハンドルでない）を shape `[N]` の検査で拒否する（#4489。成功系は 4489 のテスト）。
    assert!(matches!(
        run(
            &mut store,
            &[conv, pool_node, flat, l1, l2],
            ResidentChainLoss::CrossEntropyMean
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    // weight の行数 k が F と合わない（l2 の weight `[4, 2]` を Flatten 直後に置く。被覆検査は通るよう l1 も末尾に置く）。
    let wrong_k = ResidentChainNode::Linear {
        weight: &leaves[4],
        bias: Some(&leaves[5]),
        act: Activation::None,
    };
    assert!(matches!(
        run(
            &mut store,
            &[conv, pool_node, flat, wrong_k, l1],
            ResidentChainLoss::Mse
        ),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 被覆漏れ（l2 を抜く）。
    unsupported(
        run(
            &mut store,
            &[conv, pool_node, flat, l1],
            ResidentChainLoss::Mse,
        ),
        "uncovered params",
    );
    // weight tying（l1 を 2 回置く）。
    assert!(matches!(
        run(
            &mut store,
            &[conv, pool_node, flat, l1, l1],
            ResidentChainLoss::Mse
        ),
        Err(BackendError::InvalidArgument(_))
    ));
    // 拒否のあとも store は poison されず、正しい step が通る。
    run(
        &mut store,
        &[conv, pool_node, flat, l1, l2],
        ResidentChainLoss::Mse,
    )
    .unwrap();
}

// ---- GPU（`#[ignore]`・実機）。CUDA は Conv2d backward が未実装のため、パラメータ更新前の拒否だけを確かめる ----

/// CUDA のチェーンは書き込み前に `Unsupported`（Conv2d backward〈#4503〉の未実装で止まる。forward は #4502 で実装済み）で止まり、パラメータが bit 単位で不変で
/// あることを確かめる。`Unsupported` 以外（`Ok` を含む）は失敗にする。ROCm は `memory_ops()` が `None` で
/// `DeviceParamStore` を作れないため対象外。
#[cfg(any(unix, target_os = "macos"))]
fn gpu_conv_flatten_linear_chain_rejects_before_writing(device: Device) {
    let case = Case::build(
        &[2, 2, 8, 8],
        vec![
            c(3, 3, true, true),
            pool(2),
            L::Flatten,
            lin(4, false, true),
        ],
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
    let s = conv_specs(&case.layers)[0];
    let cp = Conv2dParams::new(s.k, s.stride, s.pad, s.dil, s.groups).unwrap();
    let pp = Pool2dParams::new([2, 2], Some([2, 2]), [0, 0], [1, 1]).unwrap();
    let nodes = [
        ResidentChainNode::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: &cp,
            act: Activation::Relu,
        },
        ResidentChainNode::MaxPool2d { params: &pp },
        ResidentChainNode::Flatten {
            start_dim: 1,
            end_dim: 3,
        },
        ResidentChainNode::Linear {
            weight: &leaves[2],
            bias: Some(&leaves[3]),
            act: Activation::None,
        },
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
        "CUDA の Conv2d backward（#4503）は未実装なので Unsupported のはず"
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
    fn cuda_conv_flatten_linear_chain_rejects_before_writing() {
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        gpu_conv_flatten_linear_chain_rejects_before_writing(Device::Cuda(0));
    }
}

/// Metal 実機: チェーン全体（Conv2d・MaxPool2d・Flatten・Linear・Mse・SGD 系）を同一デバイスの Tape 参照と
/// `Cmp::BitExact` で比べる。Pool・Flatten・Linear の間の shape の引き継ぎと勾配の接続を検証する。判定は実測の前に緩めない。
#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    fn run_on_metal(input_shape: &[usize], layers: Vec<L>) {
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let case = Case::build(input_shape, layers);
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            let (losses, stats) = compare_on(Device::Metal, &case, opt, 3);
            assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
            assert_eq!(stats.bit_mismatch, 0, "{stats:?}");
            assert!(
                stats.finite > 0 && stats.finite * 2 > stats.total,
                "{stats:?}"
            );
        }
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存・実機 bit 比較は #4520 で実施。CI では実行しない"]
    fn metal_conv_flatten_linear_matches_tape_bit_exact() {
        run_on_metal(
            &[3, 2, 6, 6],
            vec![c(4, 3, false, true), L::Flatten, lin(5, false, true)],
        );
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存・実機 bit 比較は #4520 で実施。CI では実行しない"]
    fn metal_conv_pool_flatten_linear_matches_tape_bit_exact() {
        run_on_metal(
            &[3, 2, 8, 8],
            vec![
                c(4, 3, false, true),
                pool(2),
                L::Flatten,
                lin(6, false, true),
            ],
        );
    }
}
