//! イシュー #4387: 常駐チェーンの LayerNorm を、**同一デバイス上の独立した参照経路**と突き合わせる
//! facade 側テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§17 の #4387 の節。承認記録
//! 〈#4361 の所有者承認〉の決定 1〜3）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（ノード列版）を
//! `cfg(test)` から直接呼ぶ。`Sequential::init_device_param_store` と `forward_resident` は LayerNorm を
//! 含むモデルを拒否する（`contains_resident_unsupported_layer`）ので、store は
//! `DeviceParamStore::new(&tape.0, &params)` を直接呼んで作る（2 つの store には同じ初期パラメータを入れる）。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves`（`Op::Leaf` の `Var`）→ Tape 側の演算で層ごとに組む
//! （Linear は `matmul` → `add`〈bias〉→ 活性化、LayerNorm は `Var::layer_norm`）→ 損失 →
//! `backward_device_param_store` → `step_device_param_store`（SGD）。LayerNorm の forward・backward は
//! Tape の `Op::LayerNorm`（forward は `BackendOps::layer_norm`、backward は `layer_norm_vjp_rows`）で、
//! チェーンの部品〈`layer_norm_*_device_*`〉は使わない。
//!
//! # 判定（承認記録 決定 2）
//! - 既定は bit 一致（NaN のみクラス一致）。
//! - 対照（LayerNorm なしの MLP）で、チェーンの Linear と参照の Linear が bit 一致するかを先に確かめる。
//! - 判定は緩めない。bit 一致しない構成が出たら、その構成だけ同一デバイスの参照との REQ-2 統一複合判定
//!   （`Cmp::BitOrComposite`。定数は不変）へ切り替え、理由を決定記録 §10 に実測として書く。REQ-2 でも外れる
//!   構成が出たら止めて所有者へ戻す。
//!
//! # 範囲外
//! CUDA の LayerNorm 部品は #4505、Metal は #4516 で実装済み（本ファイルの `cuda`・`metal` モジュールが実機で
//! 比較する。`#[ignore]`）。ROCm は未実装（既定の `Unsupported`。決定記録 §14）。`fit_on` の E1 は LayerNorm を
//! CPU だけで受理する（#4495。`fit_on_precheck_tests_4375`・`training/fit_on_seq_layers_tests_4495`）。
//! CUDA の `fit_on` 解放は #4510 で済み（`fit_on_precheck_tests_4375`）、Metal は #4521 で解除済み。P5 の公開入口（`init_device_param_store`）の拒否は不変。Adam／AdamW の optimizer 入口は
//! `api_surface` が参照を許す facade ファイルを固定しているため、ここでは SGD だけを使う。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（上記）。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
    upload_class_targets,
};
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_activation_tests_4371::{
    Cmp, Loss, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_ce_tests_4363::class_indices;
use super::train_step_chain_tests_3251::xorshift_fill;

const EPS: f32 = 1e-5;

/// モデル構成の 1 要素。
#[derive(Clone, Copy, Debug)]
enum Spec {
    /// `Linear(out)` ＋ 直後の活性化（`Activation::None` なら活性化なし）。
    Lin(usize, Activation),
    /// 最終軸の LayerNorm（幅は直前の出力幅）。
    Ln,
}
use Spec::{Lin, Ln};

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

fn build_model(in_dim: usize, specs: &[Spec]) -> Sequential {
    let mut model = Sequential::new();
    let mut cur = in_dim;
    for (i, s) in specs.iter().enumerate() {
        match *s {
            Lin(out, act) => {
                model = model.add_linear(cur, out, 8700 + i as u64).unwrap();
                model = match act {
                    Activation::None => model,
                    Activation::Relu => model.add_relu(),
                    Activation::Tanh => model.add_tanh(),
                    Activation::Sigmoid => model.add_sigmoid(),
                    other => panic!("unsupported activation {other:?}"),
                };
                cur = out;
            }
            Ln => model = model.add_layer_norm(cur, EPS).unwrap(),
        }
    }
    model
}

/// 初期パラメータ。rank 1（bias・γ・β）は既定の 0／1 のままだと LayerNorm の affine が自明になるため、
/// 決定的な擾乱を足す（2 つの store に同じ値を入れる）。
fn init_params(model: &Sequential) -> Vec<Tensor<f32>> {
    model
        .trainable_parameters()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let d: Vec<f32> = p
                .contiguous()
                .as_slice()
                .unwrap()
                .iter()
                .zip(xorshift_fill(900 + i as u64, p.numel()))
                .map(|(v, r)| if p.shape().len() == 1 { v + r } else { *v })
                .collect();
            Tensor::new(d, p.shape()).unwrap()
        })
        .collect()
}

fn out_width(in_dim: usize, specs: &[Spec]) -> usize {
    specs.iter().fold(in_dim, |cur, s| match s {
        Lin(out, _) => *out,
        Ln => cur,
    })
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

/// 同じ初期値の store を 2 つ作り、A はチェーン（ノード列版の内部入口）・B は Tape 参照で `steps` 回学習し、
/// step ごとの loss と全パラメータを比較する。戻り値は各 step の loss（A）と集計。
#[allow(clippy::too_many_arguments)]
fn compare(
    device: Device,
    in_dim: usize,
    specs: &[Spec],
    batch: usize,
    opt: SgdConfig,
    steps: usize,
    loss_kind: Loss,
    cmp: Cmp,
) -> (Vec<f32>, Stats) {
    let model = build_model(in_dim, specs);
    let d_out = out_width(in_dim, specs);
    let x = Tensor::new(xorshift_fill(31, batch * in_dim), &[batch, in_dim]).unwrap();
    let y = Tensor::new(xorshift_fill(32, batch * d_out), &[batch, d_out]).unwrap();
    let targets = class_indices(33, batch, d_out);
    let tape = crate::tape_for(device).expect("実機が必要");
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = tape.upload_resident(&store_a, &x).unwrap();
    let (y_res, resident_loss) = match loss_kind {
        Loss::Mse => (
            tape.upload_resident(&store_a, &y).unwrap().0,
            ResidentChainLoss::Mse,
        ),
        Loss::Ce => (
            upload_class_targets(&store_a, &tape.0, &targets, d_out, batch).unwrap(),
            ResidentChainLoss::CrossEntropyMean,
        ),
    };

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for step in 0..steps {
        // A: チェーン（ノード列）。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let mut slot = 0;
        for s in specs {
            match *s {
                Lin(_, act) => {
                    nodes.push(ResidentChainNode::Linear {
                        weight: &leaves[slot],
                        bias: Some(&leaves[slot + 1]),
                        act,
                    });
                }
                Ln => nodes.push(ResidentChainNode::LayerNorm {
                    weight: Some(&leaves[slot]),
                    bias: Some(&leaves[slot + 1]),
                    eps: EPS,
                }),
            }
            slot += 2;
        }
        let handle = train_step_device_chain_nodes_with_loss(
            &mut store_a,
            &tape.0,
            &x_res.0,
            &y_res,
            &nodes,
            &opt,
            resident_loss,
        )
        .unwrap();
        drop(nodes);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);

        // B: 独立した参照経路（Tape 側の演算だけ）。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut h = tape_b.var_no_grad(&x);
        let mut slot = 0;
        for s in specs {
            h = match *s {
                Lin(_, act) => {
                    let z = h.matmul(&vars[slot]).unwrap().add(&vars[slot + 1]).unwrap();
                    apply_act(z, act)
                }
                Ln => h
                    .layer_norm(Some(&vars[slot]), Some(&vars[slot + 1]), EPS)
                    .unwrap(),
            };
            slot += 2;
        }
        let loss = match loss_kind {
            Loss::Mse => h.mse_loss(&tape_b.var_no_grad(&y)).unwrap(),
            Loss::Ce => h.cross_entropy_loss(&targets, 1, Reduction::Mean).unwrap(),
        };
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        tape_b
            .step_device_param_store(&mut store_b, &grads, &opt)
            .unwrap();

        let tag = format!("{device:?} {in_dim} {specs:?} {loss_kind:?} {opt:?} step {step}");
        check(
            &[loss_a.to_bits()],
            &[loss_b.to_bits()],
            &format!("{tag} loss"),
            cmp,
            &mut stats,
        );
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

use Activation::{None as Nn, Relu, Tanh};

/// 対照: LayerNorm を含まない MLP で、チェーンの Linear と参照経路の Linear（`matmul` → `add`）が
/// bit 一致する。ここが外れると LayerNorm の比較結果を解釈できないため、先に固定する（計画 §5 ステップ 1）。
#[test]
fn cpu_control_mlp_without_layer_norm_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        for opt in [sgd(), momentum_config()] {
            compare(
                Device::Cpu,
                6,
                &[Lin(8, Relu), Lin(5, Nn)],
                4,
                opt,
                4,
                loss,
                Cmp::BitExact,
            );
        }
    }
}

/// LayerNorm 単体（Linear を含まないので bit 一致を必須とする。外れるなら核の共有に誤りがある）。
#[test]
fn cpu_layer_norm_only_matches_reference_path_bit_exact() {
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        compare(Device::Cpu, 7, &[Ln], 5, opt, 4, Loss::Mse, Cmp::BitExact);
    }
}

/// `Linear → ReLU → LN → Linear`（中間 LN）。
#[test]
fn cpu_middle_layer_norm_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            compare(
                Device::Cpu,
                6,
                &[Lin(8, Relu), Ln, Lin(5, Nn)],
                4,
                opt,
                4,
                loss,
                Cmp::BitExact,
            );
        }
    }
}

/// `LN → Linear → ReLU → Linear`（先頭 LN）。
#[test]
fn cpu_leading_layer_norm_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare(
            Device::Cpu,
            6,
            &[Ln, Lin(8, Relu), Lin(5, Nn)],
            4,
            momentum_config(),
            4,
            loss,
            Cmp::BitExact,
        );
    }
}

/// `Linear → ReLU → Linear → LN`（末尾 LN。dPred が LN backward へ直接入る）。
#[test]
fn cpu_trailing_layer_norm_matches_reference_path() {
    compare(
        Device::Cpu,
        6,
        &[Lin(8, Relu), Lin(5, Nn), Ln],
        4,
        sgd(),
        4,
        Loss::Mse,
        Cmp::BitExact,
    );
    compare(
        Device::Cpu,
        6,
        &[Lin(8, Tanh), Lin(5, Nn), Ln],
        3,
        nesterov_config(),
        4,
        Loss::Mse,
        Cmp::BitExact,
    );
}

/// `Linear(None) → LN → Linear`（直後が LN の活性化なし Linear。LN の dx がそのまま dW に渡る）。
#[test]
fn cpu_linear_without_activation_before_layer_norm_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare(
            Device::Cpu,
            6,
            &[Lin(8, Nn), Ln, Lin(5, Nn)],
            4,
            sgd(),
            4,
            loss,
            Cmp::BitExact,
        );
    }
}

/// LN が連続する・複数ある構成と、batch 1・端数形状（行内縮約の butterfly 順を端数の幅でも通す）。
#[test]
fn cpu_stacked_layer_norms_batch_one_and_odd_shapes_match_reference_path() {
    compare(
        Device::Cpu,
        5,
        &[Lin(7, Relu), Ln, Ln, Lin(3, Nn)],
        4,
        sgd(),
        3,
        Loss::Mse,
        Cmp::BitExact,
    );
    compare(
        Device::Cpu,
        5,
        &[Lin(37, Relu), Ln, Lin(3, Nn)],
        1,
        momentum_config(),
        3,
        Loss::Mse,
        Cmp::BitExact,
    );
    // hidden が 32 を超える（レーンストライドの端数を含む）。
    compare(
        Device::Cpu,
        9,
        &[Lin(70, Relu), Ln, Lin(11, Relu), Ln, Lin(4, Nn)],
        6,
        nesterov_config(),
        3,
        Loss::Mse,
        Cmp::BitExact,
    );
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_layer_norm_chain_trains_and_loss_decreases() {
    let (losses, _) = compare(
        Device::Cpu,
        6,
        &[Lin(12, Relu), Ln, Lin(4, Nn)],
        8,
        SgdConfig::new(0.2),
        10,
        Loss::Mse,
        Cmp::BitExact,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// P5 の公開入口（`init_device_param_store`）は LayerNorm を引き続き `Unsupported` で拒否する。`fit_on` の
/// E1 は #4495 で CPU、#4510 で CUDA、#4521 で Metal を受理し、ROCm は層フラグ false のまま拒否する。
#[test]
fn p5_entry_still_rejects_layer_norm_but_fit_on_plan_accepts_it_on_cpu() {
    let model = build_model(6, &[Lin(8, Relu), Ln, Lin(5, Nn)]);
    let plan = model.fit_on_layer_plan("Sequential::fit_on").unwrap();
    assert!(plan.check_device_layers(Device::Cpu, "ctx").is_ok());
    assert!(plan.check_device_layers(Device::Cuda(0), "ctx").is_ok());
    assert!(plan.check_device_layers(Device::Rocm(0), "ctx").is_err());
    // Metal は #4521 で解除（表は Linux CI でも `metal_fit_caps` で固定）。
    assert!(
        plan.check_device_layers_with_caps(
            crate::compat::sequential::fit_on_precheck::metal_fit_caps(),
            "ctx"
        )
        .is_ok()
    );
    assert!(model.contains_resident_unsupported_layer());
    let tape = crate::tape_for(Device::Cpu).unwrap();
    assert!(matches!(
        model.init_device_param_store(&tape),
        Err(BackendError::Unsupported(_))
    ));
}

/// CUDA 実機（イシュー #4505）。チェーンの LayerNorm 部品（`CudaBackendOps` の `layer_norm_*_device_*`）を、
/// 同一デバイスの独立した参照経路（Tape 側の演算）と比べる。判定は計画 §5 の方式: 先に LayerNorm を含まない
/// 対照 MLP の判定を確かめ、LN を含む構成は bit 一致で固定する。bit 不一致が実測で出た構成だけ
/// `Cmp::BitOrComposite`（定数は不変）へ切り替え、実測値を決定記録 §10 に書く。
/// ローカル GPU での実行は参考実行で、「実機検証済み」とは扱わない（正式な記録は #4509）。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda {
    use super::*;

    fn run(in_dim: usize, specs: &[Spec], batch: usize, opt: SgdConfig, loss: Loss, cmp: Cmp) {
        // CUDA コンテキストはプロセス共有のため、他の CUDA チェーンテストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let (_, stats) = compare(Device::Cuda(0), in_dim, specs, batch, opt, 4, loss, cmp);
        println!(
            "#4505 cuda {in_dim} {specs:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    /// 対照: LayerNorm を含まない MLP（既存の CUDA Linear チェーンテストと同じ判定を引き継ぐ）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_control_mlp_without_layer_norm() {
        // MSE は bit 一致、CE は LayerNorm を含まない対照でも不一致が出る（#4364 の実測と同じ。CE の損失
        // 勾配が Tape 側と最終桁で異なる）ため REQ-2 判定にする。
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            run(6, &[Lin(8, Relu), Lin(5, Nn)], 4, sgd(), loss, cmp);
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_layer_norm_only_matches_reference_path() {
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            run(7, &[Ln], 5, opt, Loss::Mse, Cmp::BitExact);
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_middle_layer_norm_matches_reference_path() {
        // MSE は bit 一致（LayerNorm の forward・backward は参照経路と同じカーネル）。CE は対照 MLP でも不一致が
        // 出るため（上記）、その構成だけ REQ-2 判定にする。
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            for opt in [sgd(), momentum_config(), nesterov_config()] {
                run(6, &[Lin(8, Relu), Ln, Lin(5, Nn)], 4, opt, loss, cmp);
            }
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_leading_and_trailing_layer_norm_match_reference_path() {
        run(
            6,
            &[Ln, Lin(8, Relu), Lin(5, Nn)],
            4,
            momentum_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            6,
            &[Lin(8, Relu), Lin(5, Nn), Ln],
            4,
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
    }

    /// LN が連続する・複数ある構成と、batch 1・端数形状（hidden が 32 を超える）。
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_stacked_layer_norms_and_odd_shapes_match_reference_path() {
        run(
            5,
            &[Lin(7, Relu), Ln, Ln, Lin(3, Nn)],
            4,
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            5,
            &[Lin(37, Relu), Ln, Lin(3, Nn)],
            1,
            momentum_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            9,
            &[Lin(70, Relu), Ln, Lin(11, Relu), Ln, Lin(4, Nn)],
            6,
            nesterov_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
    }
}

/// Metal 実機（イシュー #4516）。チェーンの LayerNorm 部品（`MetalBackendOps` の
/// `layer_norm_*_device_tracked`。`_into` は持たず確保版へ落ちる）を、同一デバイスの独立した参照経路
/// （Tape 側の演算）と比べる。判定は MSE が `Cmp::BitExact`、CE が `Cmp::BitOrComposite`（既存の Metal CE
/// チェーン `train_step_chain_ce_metal_tests_4365` が REQ-2 判定を使うのと同じ。CE の損失勾配が Tape 側と
/// 最終桁で異なるため）。実機で LayerNorm 起因の bit 不一致が出た構成の切り替えは、実測（#4520）の後に
/// 所有者の確認を経て行う（本ファイルでは先回りして緩めない）。
/// 本ファイルの作成時点では Metal 実機で実行していない（「実機検証済み」とは扱わない。正式な記録は #4520）。
#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    fn run(in_dim: usize, specs: &[Spec], batch: usize, opt: SgdConfig, loss: Loss, cmp: Cmp) {
        // Metal コンテキストはプロセス共有のため、他の Metal チェーンテストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let (_, stats) = compare(Device::Metal, in_dim, specs, batch, opt, 4, loss, cmp);
        println!(
            "#4516 metal {in_dim} {specs:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            stats.total, stats.bit_mismatch, stats.max_abs_diff
        );
    }

    /// 対照: LayerNorm を含まない MLP（Linear・活性化部品の判定を先に確かめる）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_control_mlp_without_layer_norm() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            run(6, &[Lin(8, Relu), Lin(5, Nn)], 4, sgd(), loss, cmp);
        }
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_layer_norm_only_matches_reference_path() {
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            run(7, &[Ln], 5, opt, Loss::Mse, Cmp::BitExact);
        }
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_middle_layer_norm_matches_reference_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            for opt in [sgd(), momentum_config(), nesterov_config()] {
                run(6, &[Lin(8, Relu), Ln, Lin(5, Nn)], 4, opt, loss, cmp);
            }
        }
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_leading_and_trailing_layer_norm_match_reference_path() {
        run(
            6,
            &[Ln, Lin(8, Relu), Lin(5, Nn)],
            4,
            momentum_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            6,
            &[Lin(8, Relu), Lin(5, Nn), Ln],
            4,
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
    }

    /// LN が連続する・複数ある構成と、batch 1・端数形状（hidden が 32 を超える）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_stacked_layer_norms_and_odd_shapes_match_reference_path() {
        run(
            5,
            &[Lin(7, Relu), Ln, Ln, Lin(3, Nn)],
            4,
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            5,
            &[Lin(37, Relu), Ln, Lin(3, Nn)],
            1,
            momentum_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            9,
            &[Lin(70, Relu), Ln, Lin(11, Relu), Ln, Lin(4, Nn)],
            6,
            nesterov_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
    }
}
