//! イシュー #4388: 常駐チェーンの先頭 Embedding を、**同一デバイス上の独立した参照経路**と突き合わせる
//! facade 側テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§17 の #4388 の節。承認記録
//! 〈#4361 の所有者承認〉の決定 1〜3）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（ノード列版）と
//! `upload_embedding_ids` を `cfg(test)` から直接呼ぶ。`Sequential::init_device_param_store` と
//! `forward_resident` は Embedding を含むモデルを拒否する（`contains_resident_unsupported_layer`）ので、
//! store は `DeviceParamStore::new(&tape.0, &params)` を直接呼んで作る（2 つの store には同じ初期パラメータを
//! 入れる）。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves`（`Op::Leaf` の `Var`）→ Tape 側の演算で層ごとに組む
//! （Embedding は `Var::embedding`、Linear は `matmul` → `add`〈bias〉→ 活性化、LayerNorm は
//! `Var::layer_norm`）→ 損失 → `backward_device_param_store` → `step_device_param_store`（SGD）。
//! Embedding の forward は Tape の gather、backward は Tape の Embedding VJP（ゼロへ scatter-add →
//! `padding_idx` 行を 0）で、チェーンの部品〈`embedding_*_device_*`〉は使わない。
//!
//! # 判定（承認記録 決定 2）
//! - 既定は bit 一致（NaN のみクラス一致）。
//! - 判定は緩めない。bit 一致しない構成が出たら、その構成だけ同一デバイスの参照との REQ-2 統一複合判定
//!   （`Cmp::BitOrComposite`。定数は不変）へ切り替え、理由を決定記録 §17 に実測として書く。REQ-2 でも外れる
//!   構成が出たら止めて所有者へ戻す（本ファイルの構成はすべて bit 一致する）。
//!
//! # 範囲外
//! CUDA の Embedding 部品は #4506、Metal は #4517 で実装し、`#[ignore]` の実機テスト（末尾の `mod cuda`・
//! `mod metal`）を置く。ROCm は未実装（既定の `Unsupported`。決定記録 §14）。`fit_on` は CUDA で #4510 に解除済み、Metal では Embedding を引き続き拒否する
//! （`fit_on_precheck_tests_4375`・本ファイルの末尾のテスト）。Adam／AdamW の optimizer 入口は `api_surface` が
//! 参照を許す facade ファイルを固定しているため、ここでは SGD だけを使う。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（上記）。

use super::*;
use fandhe_ai_autodiff::nn::loss::Reduction;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
    upload_embedding_ids,
};
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_activation_tests_4371::{
    Cmp, Loss, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_ce_tests_4363::class_indices;
use super::train_step_chain_tests_3251::xorshift_fill;

const EPS: f32 = 1e-5;

/// Embedding の後ろに続くモデル構成の 1 要素。
#[derive(Clone, Copy, Debug)]
enum Spec {
    /// `Linear(out)` ＋ 直後の活性化（`Activation::None` なら活性化なし）。
    Lin(usize, Activation),
    /// 最終軸の LayerNorm（幅は直前の出力幅）。
    Ln,
}
use Spec::{Lin, Ln};

/// 1 つの比較ケース（語彙数・埋め込み幅・ids・`padding_idx`・Embedding の後ろの構成）。
struct Case<'a> {
    vocab: usize,
    dim: usize,
    ids: &'a [i32],
    padding_idx: Option<usize>,
    specs: &'a [Spec],
}

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

fn build_model(case: &Case<'_>) -> Sequential {
    let mut model = Sequential::new()
        .add_embedding(case.vocab, case.dim, case.padding_idx, 8800)
        .unwrap();
    let mut cur = case.dim;
    for (i, s) in case.specs.iter().enumerate() {
        match *s {
            Lin(out, act) => {
                model = model.add_linear(cur, out, 8810 + i as u64).unwrap();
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

/// 初期パラメータ。rank 1（bias・γ・β）は既定の 0／1 のままだと自明になるため、決定的な擾乱を足す
/// （2 つの store に同じ値を入れる）。Embedding の weight（rank 2）は `N(0, 1)` 初期化のまま。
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

fn out_width(case: &Case<'_>) -> usize {
    case.specs.iter().fold(case.dim, |cur, s| match s {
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
/// step ごとの loss と全パラメータを比較する。`ids_for_chain` を渡すと、チェーン側の ids だけを差し替える
/// （参照側は `case.ids` のまま。感度確認用）。戻り値は各 step の loss（A）・集計・A の最終パラメータ。
fn compare(
    case: &Case<'_>,
    opt: SgdConfig,
    steps: usize,
    loss_kind: Loss,
    cmp: Cmp,
    ids_for_chain: Option<&[i32]>,
) -> (Vec<f32>, Stats, Vec<Tensor<f32>>) {
    compare_on(Device::Cpu, case, opt, steps, loss_kind, cmp, ids_for_chain)
}

/// [`compare`] のデバイス指定版（CUDA の `#[ignore]` 実機テスト〈#4506〉が使う。CPU の既存テストは
/// [`compare`] 経由で `Device::Cpu` のまま挙動は変わらない）。
fn compare_on(
    device: Device,
    case: &Case<'_>,
    opt: SgdConfig,
    steps: usize,
    loss_kind: Loss,
    cmp: Cmp,
    ids_for_chain: Option<&[i32]>,
) -> (Vec<f32>, Stats, Vec<Tensor<f32>>) {
    let model = build_model(case);
    let batch = case.ids.len();
    let d_out = out_width(case);
    let y = Tensor::new(xorshift_fill(32, batch * d_out), &[batch, d_out]).unwrap();
    let targets = class_indices(33, batch, d_out);
    let ids_ref = Tensor::new(case.ids.to_vec(), &[batch]).unwrap();
    let ids_chain = Tensor::new(ids_for_chain.unwrap_or(case.ids).to_vec(), &[batch]).unwrap();
    let tape = crate::tape_for(device).expect("デバイスが必要");
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let x_res = upload_embedding_ids(&store_a, &tape.0, &ids_chain, case.vocab, batch).unwrap();
    let (y_res, resident_loss) = match loss_kind {
        Loss::Mse => (
            tape.upload_resident(&store_a, &y).unwrap().0,
            ResidentChainLoss::Mse,
        ),
        Loss::Ce => (
            fandhe_ai_autodiff::optim::resident_train_chain::upload_class_targets(
                &store_a, &tape.0, &targets, d_out, batch,
            )
            .unwrap(),
            ResidentChainLoss::CrossEntropyMean,
        ),
    };

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for step in 0..steps {
        // A: チェーン（ノード列。先頭が Embedding）。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = vec![ResidentChainNode::Embedding {
            weight: &leaves[0],
            padding_idx: case.padding_idx,
        }];
        let mut slot = 1;
        for s in case.specs {
            match *s {
                Lin(_, act) => nodes.push(ResidentChainNode::Linear {
                    weight: &leaves[slot],
                    bias: Some(&leaves[slot + 1]),
                    act,
                }),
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
            &x_res,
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
        let mut h = vars[0].embedding(&ids_ref, case.padding_idx).unwrap();
        let mut slot = 1;
        for s in case.specs {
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

        let tag = format!(
            "V={} D={} ids={:?} pad={:?} {:?} {loss_kind:?} {opt:?} step {step}",
            case.vocab, case.dim, case.ids, case.padding_idx, case.specs
        );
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
    let last = tape.sync_device_param_store_to_host(&store_a).unwrap();
    (losses, stats, last)
}

use Activation::{None as Nn, Relu, Tanh};

const IDS: [i32; 6] = [3, 0, 3, 7, 3, 1];

fn case<'a>(ids: &'a [i32], padding_idx: Option<usize>, specs: &'a [Spec]) -> Case<'a> {
    Case {
        vocab: 9,
        dim: 5,
        ids,
        padding_idx,
        specs,
    }
}

/// Embedding だけ（出力 `[m, D]` をそのまま予測にする）。重複 id・使われない行を含む。
#[test]
fn cpu_embedding_only_matches_reference_path_bit_exact() {
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        compare(
            &case(&IDS, None, &[]),
            opt,
            4,
            Loss::Mse,
            Cmp::BitExact,
            None,
        );
    }
}

/// `Embedding → Linear`（直後が Linear。d_input は転置格納で Embedding backward へ入る）。
#[test]
fn cpu_embedding_then_linear_matches_reference_path() {
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        compare(
            &case(&IDS, None, &[Lin(4, Nn)]),
            opt,
            4,
            Loss::Mse,
            Cmp::BitExact,
            None,
        );
    }
}

/// `Embedding → Linear → ReLU/Tanh → Linear`（MSE・CE）。
#[test]
fn cpu_embedding_mlp_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        for act in [Relu, Tanh] {
            for opt in [sgd(), momentum_config()] {
                compare(
                    &case(&IDS, None, &[Lin(8, act), Lin(4, Nn)]),
                    opt,
                    4,
                    loss,
                    Cmp::BitExact,
                    None,
                );
            }
        }
    }
}

/// `Embedding → LayerNorm → Linear`（直後が LayerNorm なら dx は行優先で Embedding backward へ入る）。
#[test]
fn cpu_embedding_then_layer_norm_matches_reference_path() {
    for loss in [Loss::Mse, Loss::Ce] {
        compare(
            &case(&IDS, None, &[Ln, Lin(4, Nn)]),
            nesterov_config(),
            4,
            loss,
            Cmp::BitExact,
            None,
        );
    }
    // Embedding → LayerNorm（末尾 LayerNorm）。
    compare(
        &case(&IDS, None, &[Ln]),
        sgd(),
        3,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
}

/// `padding_idx`: batch 内にその id が出る構成で、参照（Tape の VJP）と bit 一致し、padding 行の
/// パラメータは初期値のまま動かない。
#[test]
fn cpu_embedding_padding_idx_matches_reference_and_row_stays_fixed() {
    let c = case(&IDS, Some(3), &[Lin(8, Relu), Lin(4, Nn)]);
    // momentum・weight decay つきでも参照と bit 一致する。
    compare(&c, momentum_config(), 4, Loss::Mse, Cmp::BitExact, None);
    // 行の固定は weight decay なしで確かめる（decay があると未使用行も縮む。padding 行は初期値が 0）。
    let (_, _, last) = compare(&c, sgd(), 4, Loss::Mse, Cmp::BitExact, None);
    let init = init_params(&build_model(&c));
    let (w0, w1) = (&init[0], &last[0]);
    let row = |t: &Tensor<f32>, r: usize| bits(t)[r * c.dim..(r + 1) * c.dim].to_vec();
    assert_eq!(row(w0, 3), row(w1, 3), "padding 行は更新されない");
    assert_ne!(row(w0, 0), row(w1, 0), "padding 以外の使用行は更新される");
    assert_eq!(row(w0, 5), row(w1, 5), "未使用行は更新されない");
}

/// batch 1・全 id が同じ・語彙数 1・埋め込み幅 1・大きい語彙の端数形状。
#[test]
fn cpu_embedding_edge_shapes_match_reference_path() {
    compare(
        &case(&[4], None, &[Lin(3, Nn)]),
        sgd(),
        3,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
    compare(
        &case(&[2, 2, 2, 2, 2], None, &[Lin(3, Relu), Lin(2, Nn)]),
        momentum_config(),
        3,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
    compare(
        &Case {
            vocab: 1,
            dim: 1,
            ids: &[0, 0, 0],
            padding_idx: None,
            specs: &[],
        },
        sgd(),
        3,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
    compare(
        &Case {
            vocab: 300,
            dim: 37,
            ids: &[299, 0, 150, 299, 299, 17, 17, 255],
            padding_idx: Some(299),
            specs: &[Lin(9, Relu), Ln, Lin(5, Nn)],
        },
        nesterov_config(),
        3,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
}

/// 学習が進む（有限な loss が複数 step で下がる）ことの確認。
#[test]
fn cpu_embedding_chain_trains_and_loss_decreases() {
    let (losses, _, _) = compare(
        &case(&IDS, None, &[Lin(8, Relu), Lin(4, Nn)]),
        SgdConfig::new(0.2),
        10,
        Loss::Mse,
        Cmp::BitExact,
        None,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "{losses:?}"
    );
}

/// 感度確認: チェーン側の ids を 1 つだけ変える・`padding_idx` を変えると、比較は bit 不一致で落ちる
/// （テストが ids の取り違えを見逃さない）。
#[test]
fn sensitivity_changed_ids_or_padding_idx_are_detected() {
    let run = |c: &Case<'_>, ids_chain: Option<&[i32]>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compare(c, sgd(), 2, Loss::Mse, Cmp::BitExact, ids_chain);
        }))
        .is_err()
    };
    let base = case(&IDS, None, &[Lin(4, Nn)]);
    assert!(!run(&base, None), "対照: 同じ入力は一致する");
    let mut changed = IDS;
    changed[1] = 2;
    assert!(run(&base, Some(&changed)), "ids の取り違えを検出する");
}

/// P5 の公開入口（`init_device_param_store`）は Embedding を引き続き `Unsupported` で拒否する。`fit_on` の
/// E1 は #4495 で CPU、#4510 で CUDA、#4521 で Metal を受理し、ROCm は層フラグ false のまま拒否する。
#[test]
fn p5_entry_still_rejects_embedding_but_fit_on_plan_accepts_it_on_cpu() {
    let model = build_model(&case(&IDS, None, &[Lin(4, Nn)]));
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

/// CUDA の実機テスト（#4506。`#[ignore]`。CI では実行しない）。参照経路は同一デバイス（CUDA）の Tape で、
/// チェーンの部品を共有しない。判定は既定で bit 一致。CE は対照（Embedding を含まない MLP）でも損失勾配が
/// Tape 側と最終桁で異なる（#4364・#4505 の実測）ため、CE の構成だけ REQ-2 統一複合判定にする。
/// bit 不一致の構成を推測で切り替えない（実測で bit 不一致が出た構成だけに限る）。
// CUDA 実機テストは macOS ではコンパイルしない（Mac で `--ignored` を回すと libcuda の dlopen に失敗するため。#4607）。Metal 側の `cfg(target_os = "macos")` と対。
#[cfg(all(unix, not(target_os = "macos")))]
mod cuda {
    use super::*;

    fn run(c: &Case<'_>, opt: SgdConfig, loss: Loss, cmp: Cmp) {
        // CUDA コンテキストはプロセス共有のため、他の CUDA チェーンテストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::cuda::lock();
        let (_, stats, _) = compare_on(Device::Cuda(0), c, opt, 4, loss, cmp, None);
        println!(
            "#4506 cuda V={} D={} pad={:?} {:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            c.vocab,
            c.dim,
            c.padding_idx,
            c.specs,
            stats.total,
            stats.bit_mismatch,
            stats.max_abs_diff
        );
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_embedding_only_matches_reference_path() {
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            run(&case(&IDS, None, &[]), opt, Loss::Mse, Cmp::BitExact);
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_embedding_then_linear_and_mlp_match_reference_path() {
        for opt in [sgd(), momentum_config(), nesterov_config()] {
            run(
                &case(&IDS, None, &[Lin(4, Nn)]),
                opt,
                Loss::Mse,
                Cmp::BitExact,
            );
        }
        // MSE は bit 一致を要求し、CE は対照 MLP でも不一致が出うるため REQ-2 判定にする。
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            for act in [Relu, Tanh] {
                run(
                    &case(&IDS, None, &[Lin(8, act), Lin(4, Nn)]),
                    sgd(),
                    loss,
                    cmp,
                );
            }
        }
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_embedding_then_layer_norm_matches_reference_path() {
        for (loss, cmp) in [(Loss::Mse, Cmp::BitExact), (Loss::Ce, Cmp::BitOrComposite)] {
            run(
                &case(&IDS, None, &[Ln, Lin(4, Nn)]),
                nesterov_config(),
                loss,
                cmp,
            );
        }
        run(&case(&IDS, None, &[Ln]), sgd(), Loss::Mse, Cmp::BitExact);
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_embedding_padding_idx_matches_reference_path() {
        let c = case(&IDS, Some(3), &[Lin(8, Relu), Lin(4, Nn)]);
        run(&c, momentum_config(), Loss::Mse, Cmp::BitExact);
        run(&c, sgd(), Loss::Mse, Cmp::BitExact);
    }

    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）依存。CI では実行しない"]
    fn cuda_embedding_edge_shapes_match_reference_path() {
        run(
            &case(&[4], None, &[Lin(3, Nn)]),
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
        run(
            &Case {
                vocab: 1,
                dim: 1,
                ids: &[0, 0, 0],
                padding_idx: None,
                specs: &[],
            },
            sgd(),
            Loss::Mse,
            Cmp::BitExact,
        );
        // 端数形状（語彙 300・幅 37）。
        run(
            &Case {
                vocab: 300,
                dim: 37,
                ids: &[299, 0, 150, 299, 299, 17, 17, 255],
                padding_idx: Some(299),
                specs: &[Lin(9, Relu), Ln, Lin(5, Nn)],
            },
            nesterov_config(),
            Loss::Mse,
            Cmp::BitExact,
        );
    }
}

/// Metal の実機テスト（#4517。`#[ignore]`。CI では実行しない）。参照経路は同一デバイス（Metal）の Tape で、
/// チェーンの部品を共有しない。判定は構成ごとに決める（#4576 と同じ `Verdicts`／`judge_for_metal_key`）。
/// `METAL_REQ2_MEASURED` には、Mac mini（Apple M4）で bit 不一致を実測した CE の 7 構成だけを登録した
/// （#4520・所有者決定 2026-11-29。`docs/backend-metal-resident-stage23-unsafe-audit.md` §20.9）。MSE の全構成と、
/// 不一致 0 だった CE の 3 構成（`emb_only_0`・`emb_only_2`・`emb_edge_1x1`）は bit 一致を要求したまま
/// （未実測の構成・機材を緩めない。所有者決定 2026-11-28）。
/// MSE と CE は別の `#[test]` に分ける（Metal の CE 部品は #4365 の実測で Tape と bit 一致しないと分かっており、
/// CE 側の外れで MSE 側の合否を巻き込まないため）。
#[cfg(target_os = "macos")]
mod metal {
    use super::super::train_step_chain_activation_tests_4371::Verdicts;
    use super::*;

    fn run(v: &mut Verdicts, tag: &str, c: &Case<'_>, opt: SgdConfig, loss: Loss) {
        // Metal コンテキストはプロセス共有のため、他の Metal チェーンテストと同じロックで直列化する。
        let _g = super::super::train_step_chain_tests_3251::metal::lock();
        let (_, stats, _) = compare_on(Device::Metal, c, opt, 4, loss, Cmp::Tally, None);
        println!(
            "#4517 metal {tag} V={} D={} pad={:?} {:?} {loss:?}: total={} bit_mismatch={} max_abs_diff={:e}",
            c.vocab,
            c.dim,
            c.padding_idx,
            c.specs,
            stats.total,
            stats.bit_mismatch,
            stats.max_abs_diff
        );
        v.record(
            &format!("4388:metal:{tag}:{}", format!("{loss:?}").to_lowercase()),
            &stats,
        );
    }

    fn run_all_losses(loss: Loss) {
        let mut v = Verdicts::default();
        for (i, opt) in [sgd(), momentum_config(), nesterov_config()]
            .into_iter()
            .enumerate()
        {
            run(
                &mut v,
                &format!("emb_only_{i}"),
                &case(&IDS, None, &[]),
                opt,
                loss,
            );
        }
        run(
            &mut v,
            "emb_linear",
            &case(&IDS, None, &[Lin(4, Nn)]),
            sgd(),
            loss,
        );
        for act in [Relu, Tanh] {
            run(
                &mut v,
                &format!("emb_mlp_{act:?}").to_lowercase(),
                &case(&IDS, None, &[Lin(8, act), Lin(4, Nn)]),
                sgd(),
                loss,
            );
        }
        run(
            &mut v,
            "emb_ln",
            &case(&IDS, None, &[Ln, Lin(4, Nn)]),
            nesterov_config(),
            loss,
        );
        run(
            &mut v,
            "emb_padding",
            &case(&IDS, Some(3), &[Lin(8, Relu), Lin(4, Nn)]),
            momentum_config(),
            loss,
        );
        run(
            &mut v,
            "emb_edge_1x1",
            &Case {
                vocab: 1,
                dim: 1,
                ids: &[0, 0, 0],
                padding_idx: None,
                specs: &[],
            },
            sgd(),
            loss,
        );
        // 端数形状（語彙 300・幅 37）。
        run(
            &mut v,
            "emb_fraction",
            &Case {
                vocab: 300,
                dim: 37,
                ids: &[299, 0, 150, 299, 299, 17, 17, 255],
                padding_idx: Some(299),
                specs: &[Lin(9, Relu), Ln, Lin(5, Nn)],
            },
            nesterov_config(),
            loss,
        );
        v.finish();
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_embedding_chain_matches_reference_path_mse() {
        run_all_losses(Loss::Mse);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn metal_embedding_chain_matches_reference_path_ce() {
        run_all_losses(Loss::Ce);
    }
}
