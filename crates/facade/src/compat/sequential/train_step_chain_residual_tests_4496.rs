//! イシュー #4496: 常駐チェーンの残差（skip 接続）ノード `ResidentChainNode::Residual` を、**同一デバイス上の
//! 独立した参照経路**と突き合わせる facade 側テスト（決定記録 `docs/compat-gpu-fit-entry-decision.md` §17 の
//! #4496 の節）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（ノード列版）を `cfg(test)`
//! から直接呼ぶ。`Sequential` の公開入口（`init_device_param_store`・`contains_resident_unsupported_layer`）は
//! 変えない（残差は `Sequential` に層がなく、`fit_on` へは #4498 以降）。store は `DeviceParamStore::new` を
//! 直接呼んで作る（2 つの store には同じ初期パラメータを入れる）。構成は #4491
//! （`train_step_chain_seq_tests_4491`）と同じ。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves` → Tape 側の演算で層ごとに組む。Linear は `[rows, d]` へ `reshape` して
//! から `matmul` → `add`（bias）→ 活性化、LayerNorm は `Var::layer_norm`、残差は `skip.add(&block)`（Tape の
//! `nn::TransformerEncoderLayer` と同じく skip が左辺）。続けて `mse_loss` → `backward_device_param_store` →
//! `step_device_param_store`（SGD）。skip 元での 2 経路の勾配の合流は Tape の `accumulate`
//! （`existing = g_R`・`contribution = g_prev` の順の `eval::add`）が行う。
//!
//! # 判定
//! 既定は bit 一致（NaN のみクラス一致）。判定は緩めない。bit 一致しない構成が出たらその構成だけ同一デバイスの
//! 参照との REQ-2 統一複合判定へ切り替え、決定記録 §17 に実測として書く（本ファイルの構成はすべて bit 一致する）。
//!
//! # 範囲外
//! CUDA・Metal・ROCm の残差加算部品は未実装（既定の `Unsupported`。決定記録 §14）なので `#[ignore]` の実機
//! テストも置かない。MHA を挟む残差・eval チェーンの残差・pre-norm 配置は対象外。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（上記）。

use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
    upload_embedding_ids_seq,
};
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_tests_3251::xorshift_fill;

const EPS: f32 = 1e-5;

/// 先頭ノード（`Emb` は含めて数える）以降の構成。`Res(start)` の `start` は**チェーン全体のノード添字**。
#[derive(Clone, Copy, Debug)]
enum Spec {
    Lin(usize, Activation),
    Ln,
    Res(usize),
}
use Spec::{Lin, Ln, Res};

#[derive(Clone, Copy, Debug)]
enum First {
    /// 先頭 Embedding（ids `[B, L]`。ノード 0）。
    Emb { vocab: usize, dim: usize },
    /// float の x。`seq == true` は `[B, L, d]`（先頭は LayerNorm）、`false` は `[B*L, d]`。
    X { d: usize, seq: bool },
}

/// 感度確認用: 参照側だけ残差を落とす（チェーンとの不一致を検出できることの確認）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Perturb {
    None,
    DropResidualInReference,
}

struct Case<'a> {
    first: First,
    schedule: &'a [(usize, usize)],
    specs: &'a [Spec],
}

fn in_width(first: First) -> usize {
    match first {
        First::Emb { dim, .. } => dim,
        First::X { d, .. } => d,
    }
}

fn build_model(case: &Case<'_>) -> Sequential {
    let mut model = Sequential::new();
    if let First::Emb { vocab, dim } = case.first {
        model = model.add_embedding(vocab, dim, None, 9400).unwrap();
    }
    let mut cur = in_width(case.first);
    for (i, s) in case.specs.iter().enumerate() {
        match *s {
            Lin(out, act) => {
                model = model.add_linear(cur, out, 9410 + i as u64).unwrap();
                model = match act {
                    Activation::None => model,
                    Activation::Relu => model.add_relu(),
                    other => panic!("unsupported activation {other:?}"),
                };
                cur = out;
            }
            Ln => model = model.add_layer_norm(cur, EPS).unwrap(),
            Res(_) => {}
        }
    }
    model
}

/// rank 1（bias・γ・β）へ決定的な擾乱を足した初期パラメータ（2 つの store に同じ値を入れる）。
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
                .zip(xorshift_fill(1950 + i as u64, p.numel()))
                .map(|(v, r)| if p.shape().len() == 1 { v + r } else { *v })
                .collect();
            Tensor::new(d, p.shape()).unwrap()
        })
        .collect()
}

fn out_width(case: &Case<'_>) -> usize {
    case.specs
        .iter()
        .fold(in_width(case.first), |cur, s| match s {
            Lin(out, _) => *out,
            Ln | Res(_) => cur,
        })
}

fn apply_act<'t>(h: Var<'t>, act: Activation) -> Var<'t> {
    match act {
        Activation::None => h,
        Activation::Relu => h.relu(),
        other => panic!("unsupported activation {other:?}"),
    }
}

/// 決定的な ids（重複が出やすい）。
fn make_ids(step: usize, n: usize, vocab: usize) -> Vec<i32> {
    xorshift_fill(170 + step as u64, n)
        .iter()
        .map(|r| (((r + 0.5) * vocab as f32) as usize).min(vocab - 1) as i32)
        .collect()
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は Tape 参照で `schedule` の各 step を学習し、step ごとの
/// loss と全パラメータを比較する。戻り値は各 step の loss（A）・集計。
fn compare(case: &Case<'_>, opt: SgdConfig, cmp: Cmp, perturb: Perturb) -> (Vec<f32>, Stats) {
    let device = Device::Cpu;
    let model = build_model(case);
    let d_out = out_width(case);
    let tape = crate::tape_for(device).expect("CPU");
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for (step, &(b, l)) in case.schedule.iter().enumerate() {
        let rows = b * l;
        let seq_out = matches!(case.first, First::Emb { .. } | First::X { seq: true, .. });
        let y_shape: Vec<usize> = if seq_out {
            vec![b, l, d_out]
        } else {
            vec![rows, d_out]
        };
        let y = Tensor::new(xorshift_fill(132 + step as u64, rows * d_out), &y_shape).unwrap();
        let (ids_ref, x_f) = match case.first {
            First::Emb { vocab, .. } => (
                Some(Tensor::new(make_ids(step, rows, vocab), &[b, l]).unwrap()),
                None,
            ),
            First::X { d, seq } => {
                let shape: Vec<usize> = if seq { vec![b, l, d] } else { vec![rows, d] };
                (
                    None,
                    Some(Tensor::new(xorshift_fill(111 + step as u64, rows * d), &shape).unwrap()),
                )
            }
        };
        let x_res = match (&ids_ref, &x_f, case.first) {
            (Some(ids), _, First::Emb { vocab, .. }) => {
                upload_embedding_ids_seq(&store_a, &tape.0, ids, vocab, b, l).unwrap()
            }
            (_, Some(x), _) => tape.upload_resident(&store_a, x).unwrap().0,
            _ => unreachable!(),
        };
        let y_res = tape.upload_resident(&store_a, &y).unwrap().0;

        // A: チェーン。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let mut slot = 0;
        if matches!(case.first, First::Emb { .. }) {
            nodes.push(ResidentChainNode::Embedding {
                weight: &leaves[0],
                padding_idx: None,
            });
            slot = 1;
        }
        for s in case.specs {
            match *s {
                Lin(_, act) => {
                    nodes.push(ResidentChainNode::Linear {
                        weight: &leaves[slot],
                        bias: Some(&leaves[slot + 1]),
                        act,
                    });
                    slot += 2;
                }
                Ln => {
                    nodes.push(ResidentChainNode::LayerNorm {
                        weight: Some(&leaves[slot]),
                        bias: Some(&leaves[slot + 1]),
                        eps: EPS,
                    });
                    slot += 2;
                }
                Res(start) => nodes.push(ResidentChainNode::Residual { start }),
            }
        }
        let handle = train_step_device_chain_nodes_with_loss(
            &mut store_a,
            &tape.0,
            &x_res,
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

        // B: 独立した参照経路。`outs[k]` はノード k の出力、`in(start)` は `start == 0` なら x・それ以外は
        // `outs[start - 1]`（Embedding は 1 ノード）。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut slot = 0;
        let mut cur = in_width(case.first);
        let mut flat = false;
        let x_var = match (&ids_ref, &x_f) {
            (_, Some(x)) => Some(tape_b.var_no_grad(x)),
            _ => None,
        };
        let mut outs: Vec<Var<'_>> = Vec::new();
        let mut h = match (&ids_ref, &x_var) {
            (Some(ids), _) => {
                slot = 1;
                let e = vars[0].embedding(ids, None).unwrap();
                outs.push(e);
                e
            }
            (_, Some(x)) => *x,
            _ => unreachable!(),
        };
        for s in case.specs {
            h = match *s {
                Lin(out, act) => {
                    if !flat {
                        h = h.reshape(&[rows, cur]).unwrap();
                        flat = true;
                    }
                    let z = h.matmul(&vars[slot]).unwrap().add(&vars[slot + 1]).unwrap();
                    slot += 2;
                    cur = out;
                    apply_act(z, act)
                }
                Ln => {
                    let o = h
                        .layer_norm(Some(&vars[slot]), Some(&vars[slot + 1]), EPS)
                        .unwrap();
                    slot += 2;
                    o
                }
                Res(start) => {
                    if perturb == Perturb::DropResidualInReference {
                        h
                    } else {
                        let skip = if start == 0 {
                            x_var.expect("start == 0 needs a float x")
                        } else {
                            outs[start - 1]
                        };
                        // 平坦化前（rank 3）の skip は、ブロック側の形（平坦化後なら `[rows, d]`）へ
                        // 演算なしの reshape で揃える。
                        let h_shape = h.to_tensor().shape().to_vec();
                        let skip = if skip.to_tensor().shape() == h_shape.as_slice() {
                            skip
                        } else {
                            skip.reshape(&h_shape).unwrap()
                        };
                        skip.add(&h).unwrap()
                    }
                }
            };
            outs.push(h);
        }
        if flat && seq_out {
            h = h.reshape(&[b, l, cur]).unwrap();
        }
        let loss = h.mse_loss(&tape_b.var_no_grad(&y)).unwrap();
        let loss_b = loss.to_tensor().get(&[]).unwrap();
        let grads = tape_b.backward_device_param_store(&loss, &store_b).unwrap();
        tape_b
            .step_device_param_store(&mut store_b, &grads, &opt)
            .unwrap();

        let tag = format!(
            "{:?} specs={:?} (b={b}, l={l}) {opt:?} step {step}",
            case.first, case.specs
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
        for (i, (a, bb)) in pa.iter().zip(&pb).enumerate() {
            check(
                &bits(a),
                &bits(bb),
                &format!("{tag} param {i}"),
                cmp,
                &mut stats,
            );
        }
    }
    assert!(stats.finite > 0, "比較が空振りしていない");
    (losses, stats)
}

use Activation::{None as Nn, Relu};

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

const SCHED: &[(usize, usize)] = &[(2, 3), (2, 3), (2, 3)];

fn run_all_opts(first: First, specs: &[Spec], schedule: &[(usize, usize)]) {
    for opt in [sgd(), momentum_config(), nesterov_config()] {
        compare(
            &Case {
                first,
                schedule,
                specs,
            },
            opt,
            Cmp::BitExact,
            Perturb::None,
        );
    }
}

/// (i) rank 3 の x。`Ln → Lin(Relu) → Lin(None) → Res{1} → Ln`（FFN の post-norm 形。skip 元は LayerNorm の出力で、
/// 合流の `b` は Linear の転置格納の d_input、`a` は直後 LayerNorm の dx）。
#[test]
fn cpu_residual_ffn_block_after_layer_norm_matches_reference_path() {
    run_all_opts(
        First::X { d: 6, seq: true },
        &[Ln, Lin(8, Relu), Lin(6, Nn), Res(1), Ln],
        SCHED,
    );
}

/// (ii) skip 元が活性化つき Linear（合流後に活性化 backward を行優先で掛ける）。rank 2 の x。
#[test]
fn cpu_residual_skip_from_activated_linear_matches_reference_path() {
    run_all_opts(
        First::X { d: 6, seq: false },
        &[
            Lin(6, Relu),
            Lin(6, Relu),
            Lin(6, Nn),
            Res(1),
            Ln,
            Lin(4, Nn),
        ],
        SCHED,
    );
}

/// (iii) skip 元がチェーン入力 x（`start = 0`）: x の勾配は作らないので合流なし。
#[test]
fn cpu_residual_from_chain_input_matches_reference_path() {
    run_all_opts(
        First::X { d: 6, seq: false },
        &[Lin(6, Relu), Lin(6, Nn), Res(0), Ln],
        SCHED,
    );
    run_all_opts(
        First::X { d: 6, seq: true },
        &[Ln, Lin(8, Relu), Lin(6, Nn), Res(0), Ln],
        SCHED,
    );
}

/// (iv) Embedding から始まる 2 段の残差（post-norm の encoder 2 ブロック相当）。1 段目の skip 元は Embedding の
/// 出力、2 段目の skip 元は 1 段目の LayerNorm の出力（`start = 6 > 4`）。
#[test]
fn cpu_residual_two_stage_after_embedding_matches_reference_path() {
    run_all_opts(
        First::Emb { vocab: 9, dim: 5 },
        &[
            Ln,
            Lin(8, Relu),
            Lin(5, Nn),
            Res(1),
            Ln,
            Lin(8, Relu),
            Lin(5, Nn),
            Res(6),
            Ln,
        ],
        SCHED,
    );
}

/// (v) 残差が列の最後のノード（上流勾配は dPred）。
#[test]
fn cpu_residual_at_chain_end_matches_reference_path() {
    run_all_opts(
        First::X { d: 6, seq: true },
        &[Ln, Lin(8, Relu), Lin(6, Nn), Res(1)],
        SCHED,
    );
}

/// (vi) skip 元が活性化なしの Linear（直後が LayerNorm。skip 元ノードの上流勾配が合流バッファになる）。
#[test]
fn cpu_residual_skip_from_plain_linear_matches_reference_path() {
    run_all_opts(
        First::X { d: 6, seq: false },
        &[Lin(6, Nn), Ln, Lin(8, Relu), Lin(6, Nn), Res(1), Ln],
        SCHED,
    );
}

/// step ごとに `[B, L]` を替える（rows の変更で再利用バッファの作り直しを通る）。
#[test]
fn cpu_residual_changing_rows_between_steps_matches_reference_path() {
    let sched = &[(2, 3), (3, 2), (2, 4), (1, 6), (2, 3)];
    run_all_opts(
        First::X { d: 6, seq: true },
        &[Ln, Lin(8, Relu), Lin(6, Nn), Res(1), Ln],
        sched,
    );
}

#[test]
fn cpu_residual_chain_trains_and_loss_decreases() {
    let (losses, _) = compare(
        &Case {
            first: First::X { d: 6, seq: true },
            schedule: &[(2, 3); 12],
            specs: &[Ln, Lin(8, Relu), Lin(6, Nn), Res(1), Ln],
        },
        SgdConfig::new(0.2),
        Cmp::BitExact,
        Perturb::None,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(losses.last() < losses.first(), "{losses:?}");
}

/// 感度確認: 参照側だけ残差を落とすと（合流の取りこぼしを含む）bit 不一致で落ちる。
#[test]
fn sensitivity_reference_without_residual_is_detected() {
    let run = |p: Perturb| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compare(
                &Case {
                    first: First::X { d: 6, seq: true },
                    schedule: &[(2, 3), (2, 3)],
                    specs: &[Ln, Lin(8, Relu), Lin(6, Nn), Res(1), Ln],
                },
                sgd(),
                Cmp::BitExact,
                p,
            );
        }))
        .is_err()
    };
    assert!(!run(Perturb::None), "対照: 同じ構成は一致する");
    assert!(
        run(Perturb::DropResidualInReference),
        "残差の有無の違いを検出する"
    );
}
