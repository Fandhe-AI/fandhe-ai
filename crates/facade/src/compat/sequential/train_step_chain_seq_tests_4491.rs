//! イシュー #4491: 常駐チェーンの系列入力（ids `[batch, seq]` の先頭 Embedding・先頭 LayerNorm の rank 3 入力
//! `[batch, seq, d]`）を、**同一デバイス上の独立した参照経路**と突き合わせる facade 側テスト
//! （決定記録 `docs/compat-gpu-fit-entry-decision.md` §17 の #4491 の節）。
//!
//! # 役割
//! 内部入口 `optim::resident_train_chain::train_step_device_chain_nodes_with_loss`（ノード列版）と
//! `upload_embedding_ids_seq` を `cfg(test)` から直接呼ぶ。`Sequential::init_device_param_store` は
//! Embedding を含むモデルを拒否するので（`contains_resident_unsupported_layer`）、store は
//! `DeviceParamStore::new` を直接呼んで作る（2 つの store には同じ初期パラメータを入れる）。
//! 構成は #4388（`train_step_chain_embedding_tests_4388`）と同じ。
//!
//! # 参照経路（チェーンの部品を一切共有しない）
//! 非推奨の `register_resident_leaves` → Tape 側の演算で層ごとに組む。Embedding は `Var::embedding`
//! （ids `[B, L]` → `[B, L, D]`）、Linear は `[B*L, d]` へ `reshape` してから `matmul` → `add`（bias）→ 活性化
//! （`nn::attention::project` と同じ flatten → forward の規約。bias 勾配が `[m, n] → [n]` の f64 縮約を
//! 通り、チェーンの bias 縮約と同じ算術になる）、LayerNorm は rank のまま `Var::layer_norm`、最後に
//! `[B, L, n]` へ戻して `mse_loss` → `backward_device_param_store` → `step_device_param_store`（SGD）。
//!
//! # 判定
//! 既定は bit 一致（NaN のみクラス一致）。判定は緩めない。bit 一致しない構成が出たらその構成だけ同一デバイスの
//! 参照との REQ-2 統一複合判定へ切り替え、決定記録 §17 に実測として書く（本ファイルの構成はすべて bit 一致する）。
//!
//! # 範囲外
//! ROCm の Embedding・LayerNorm 部品は未実装（既定の `Unsupported`。決定記録 §14）なので `#[ignore]` の実機テストも
//! 置かない。Embedding 部品は CUDA が #4506、Metal が #4517 で実装済みで、実機比較は
//! `train_step_chain_embedding_tests_4388` の `cuda`・`metal` モジュールが担う（系列入力は #4491 の CPU のみ）。CUDA の LayerNorm 部品は #4505、Metal は #4516 で実装済みで、実機比較は
//! `train_step_chain_layer_norm_tests_4387` の `cuda`・`metal` モジュールが担う。`fit_on` は Embedding を引き続き `Unsupported` で拒否する。

#![allow(deprecated)] // 参照経路は非推奨の `register_resident_leaves` を意図的に使う（上記）。

use super::*;
use fandhe_ai_autodiff::optim::SgdConfig;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, train_step_device_chain_nodes_with_loss,
    upload_class_targets, upload_embedding_ids, upload_embedding_ids_seq,
};
use fandhe_ai_tensor_core::Device;

use super::train_step_chain_activation_tests_4371::{
    Cmp, Stats, bits, check, momentum_config, nesterov_config,
};
use super::train_step_chain_tests_3251::xorshift_fill;

const EPS: f32 = 1e-5;

#[derive(Clone, Copy, Debug)]
enum Spec {
    Lin(usize, Activation),
    Ln,
}
use Spec::{Lin, Ln};

/// 先頭ノード。`Emb` は ids `[B, L]`、`LnX` は float の x `[B, L, d]` を先頭 LayerNorm へ渡す。
#[derive(Clone, Copy, Debug)]
enum First {
    Emb {
        vocab: usize,
        dim: usize,
        padding_idx: Option<usize>,
    },
    LnX {
        d: usize,
    },
}

/// チェーン側だけの入力の摂動（感度確認用。参照側は摂動しない）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Perturb {
    None,
    /// ids の 1 要素を別の値にする。
    ChangeOneId,
    /// `[B, L]` の格子を転置した順に並べ直す（同じ rows・同じ多重集合・別の配置）。
    TransposeIds,
}

struct Case<'a> {
    first: First,
    /// step ごとの `(batch, seq)`（同じ store で連続して流す。rows が同じ・違うの両方を試す）。
    schedule: &'a [(usize, usize)],
    specs: &'a [Spec],
}

fn sgd() -> SgdConfig {
    SgdConfig::new(0.05)
}

/// 先頭ノードも含めた構成（`LnX` は先頭に LayerNorm を足す）。
fn all_specs(case: &Case<'_>) -> Vec<Spec> {
    let mut v = Vec::new();
    if matches!(case.first, First::LnX { .. }) {
        v.push(Ln);
    }
    v.extend_from_slice(case.specs);
    v
}

fn in_width(case: &Case<'_>) -> usize {
    match case.first {
        First::Emb { dim, .. } => dim,
        First::LnX { d } => d,
    }
}

fn build_model(case: &Case<'_>) -> Sequential {
    let mut model = Sequential::new();
    if let First::Emb {
        vocab,
        dim,
        padding_idx,
    } = case.first
    {
        model = model.add_embedding(vocab, dim, padding_idx, 9100).unwrap();
    }
    let mut cur = in_width(case);
    for (i, s) in all_specs(case).iter().enumerate() {
        match *s {
            Lin(out, act) => {
                model = model.add_linear(cur, out, 9110 + i as u64).unwrap();
                model = match act {
                    Activation::None => model,
                    Activation::Relu => model.add_relu(),
                    Activation::Tanh => model.add_tanh(),
                    other => panic!("unsupported activation {other:?}"),
                };
                cur = out;
            }
            Ln => model = model.add_layer_norm(cur, EPS).unwrap(),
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
                .zip(xorshift_fill(950 + i as u64, p.numel()))
                .map(|(v, r)| if p.shape().len() == 1 { v + r } else { *v })
                .collect();
            Tensor::new(d, p.shape()).unwrap()
        })
        .collect()
}

fn out_width(case: &Case<'_>) -> usize {
    all_specs(case)
        .iter()
        .fold(in_width(case), |cur, s| match s {
            Lin(out, _) => *out,
            Ln => cur,
        })
}

fn apply_act<'t>(h: Var<'t>, act: Activation) -> Var<'t> {
    match act {
        Activation::None => h,
        Activation::Relu => h.relu(),
        Activation::Tanh => h.tanh(),
        other => panic!("unsupported activation {other:?}"),
    }
}

/// 決定的な ids（重複が出やすい）。padding があれば先頭へ必ず 1 つ入れる。
fn make_ids(step: usize, n: usize, vocab: usize, pad: Option<usize>) -> Vec<i32> {
    let mut ids: Vec<i32> = xorshift_fill(70 + step as u64, n)
        .iter()
        .map(|r| (((r + 0.5) * vocab as f32) as usize).min(vocab - 1) as i32)
        .collect();
    if let (Some(p), Some(first)) = (pad, ids.first_mut()) {
        *first = p as i32;
    }
    ids
}

fn perturb_ids(ids: &[i32], b: usize, l: usize, vocab: usize, p: Perturb) -> Vec<i32> {
    match p {
        Perturb::None => ids.to_vec(),
        Perturb::ChangeOneId => {
            let mut v = ids.to_vec();
            v[1] = ((v[1] as usize + 1) % vocab) as i32;
            v
        }
        Perturb::TransposeIds => {
            let mut v = vec![0; ids.len()];
            // `[B, L]` の格子を列優先で読み直した並び（rows は同じ）。
            for r in 0..b {
                for c in 0..l {
                    v[c * b + r] = ids[r * l + c];
                }
            }
            v
        }
    }
}

/// 同じ初期値の store を 2 つ作り、A はチェーン・B は Tape 参照で `schedule` の各 step を学習し、step ごとの
/// loss と全パラメータを比較する。戻り値は各 step の loss（A）・集計・A の最終パラメータ。
fn compare(
    case: &Case<'_>,
    opt: SgdConfig,
    cmp: Cmp,
    perturb: Perturb,
) -> (Vec<f32>, Stats, Vec<Tensor<f32>>) {
    let device = Device::Cpu;
    let model = build_model(case);
    let d_out = out_width(case);
    let tape = crate::tape_for(device).expect("CPU");
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store_a = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let mut store_b = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let specs = all_specs(case);

    let mut stats = Stats::default();
    let mut losses = Vec::new();
    for (step, &(b, l)) in case.schedule.iter().enumerate() {
        let rows = b * l;
        let y = Tensor::new(
            xorshift_fill(32 + step as u64, rows * d_out),
            &[b, l, d_out],
        )
        .unwrap();
        // 入力（ids または float の x）。
        let (ids_ref, x_f) = match case.first {
            First::Emb {
                vocab, padding_idx, ..
            } => (
                Some(Tensor::new(make_ids(step, rows, vocab, padding_idx), &[b, l]).unwrap()),
                None,
            ),
            First::LnX { d } => (
                None,
                Some(Tensor::new(xorshift_fill(11 + step as u64, rows * d), &[b, l, d]).unwrap()),
            ),
        };
        let x_res = match (&ids_ref, &x_f, case.first) {
            (Some(ids), _, First::Emb { vocab, .. }) => {
                let chain_ids = perturb_ids(ids.as_slice().unwrap(), b, l, vocab, perturb);
                let chain_ids = Tensor::new(chain_ids, &[b, l]).unwrap();
                upload_embedding_ids_seq(&store_a, &tape.0, &chain_ids, vocab, b, l).unwrap()
            }
            (_, Some(x), _) => tape.upload_resident(&store_a, x).unwrap().0,
            _ => unreachable!(),
        };
        let y_res = tape.upload_resident(&store_a, &y).unwrap().0;

        // A: チェーン。
        let leaves = store_a.snapshot_resident_params(&tape.0).unwrap();
        let mut nodes: Vec<ResidentChainNode<'_, '_>> = Vec::new();
        let mut slot = 0;
        if let First::Emb { padding_idx, .. } = case.first {
            nodes.push(ResidentChainNode::Embedding {
                weight: &leaves[0],
                padding_idx,
            });
            slot = 1;
        }
        for s in &specs {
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
            ResidentChainLoss::Mse,
        )
        .unwrap();
        drop(nodes);
        drop(leaves);
        let loss_a = store_a.read_train_step_loss(&tape.0, &handle).unwrap();
        losses.push(loss_a);

        // B: 独立した参照経路。
        let tape_b = crate::tape_for(device).unwrap();
        let vars = store_b.register_resident_leaves(&tape_b.0).unwrap();
        let mut slot = 0;
        let mut cur = in_width(case);
        let mut flat = false;
        let mut h = match (&ids_ref, &x_f, case.first) {
            (Some(ids), _, First::Emb { padding_idx, .. }) => {
                slot = 1;
                vars[0].embedding(ids, padding_idx).unwrap()
            }
            (_, Some(x), _) => tape_b.var_no_grad(x),
            _ => unreachable!(),
        };
        for s in &specs {
            h = match *s {
                Lin(out, act) => {
                    if !flat {
                        h = h.reshape(&[rows, cur]).unwrap();
                        flat = true;
                    }
                    let z = h.matmul(&vars[slot]).unwrap().add(&vars[slot + 1]).unwrap();
                    cur = out;
                    apply_act(z, act)
                }
                Ln => h
                    .layer_norm(Some(&vars[slot]), Some(&vars[slot + 1]), EPS)
                    .unwrap(),
            };
            slot += 2;
        }
        if flat {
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
            case.first, specs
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
    let last = tape.sync_device_param_store_to_host(&store_a).unwrap();
    (losses, stats, last)
}

use Activation::{None as Nn, Relu, Tanh};

fn emb(vocab: usize, dim: usize, padding_idx: Option<usize>) -> First {
    First::Emb {
        vocab,
        dim,
        padding_idx,
    }
}

const SCHED: &[(usize, usize)] = &[(2, 3), (2, 3), (2, 3), (2, 3)];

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

#[test]
fn cpu_seq_embedding_only_matches_reference_path() {
    run_all_opts(emb(9, 5, None), &[], SCHED);
}

#[test]
fn cpu_seq_embedding_then_linear_matches_reference_path() {
    run_all_opts(emb(9, 5, None), &[Lin(4, Nn)], SCHED);
}

#[test]
fn cpu_seq_embedding_mlp_matches_reference_path() {
    for act in [Relu, Tanh] {
        run_all_opts(emb(9, 5, None), &[Lin(8, act), Lin(4, Nn)], SCHED);
    }
}

#[test]
fn cpu_seq_embedding_layer_norm_combinations_match_reference_path() {
    run_all_opts(emb(9, 5, None), &[Ln, Lin(4, Nn)], SCHED);
    run_all_opts(emb(9, 5, None), &[Lin(6, Nn), Ln], SCHED);
    run_all_opts(emb(9, 5, None), &[Ln], SCHED);
    run_all_opts(emb(9, 5, None), &[Lin(6, Relu), Ln, Lin(3, Nn)], SCHED);
}

/// `padding_idx`: batch 内にその id が出る構成で参照と bit 一致し、padding 行は動かない。
#[test]
fn cpu_seq_embedding_padding_idx_matches_reference_and_row_stays_fixed() {
    let first = emb(9, 5, Some(3));
    let case = Case {
        first,
        schedule: SCHED,
        specs: &[Lin(8, Relu), Lin(4, Nn)],
    };
    compare(&case, momentum_config(), Cmp::BitExact, Perturb::None);
    let (_, _, last) = compare(&case, sgd(), Cmp::BitExact, Perturb::None);
    let init = init_params(&build_model(&case));
    let row = |t: &Tensor<f32>, r: usize| bits(t)[r * 5..(r + 1) * 5].to_vec();
    assert_eq!(
        row(&init[0], 3),
        row(&last[0], 3),
        "padding 行は更新されない"
    );
}

/// 先頭 LayerNorm（x `[B, L, D]`）。
#[test]
fn cpu_seq_first_layer_norm_matches_reference_path() {
    run_all_opts(First::LnX { d: 6 }, &[Lin(8, Relu), Lin(4, Nn)], SCHED);
    run_all_opts(First::LnX { d: 6 }, &[], SCHED);
    run_all_opts(First::LnX { d: 6 }, &[Lin(5, Nn), Ln], SCHED);
}

/// 端の形状（B=1・L=1・語彙 1・幅 1・端数形状）。
#[test]
fn cpu_seq_edge_shapes_match_reference_path() {
    let s1 = &[(1, 1), (1, 1)];
    run_all_opts(emb(1, 1, None), &[], s1);
    run_all_opts(emb(4, 3, None), &[Lin(2, Nn)], &[(1, 5), (1, 5)]);
    run_all_opts(emb(4, 3, None), &[Lin(2, Nn)], &[(5, 1), (5, 1)]);
    run_all_opts(
        emb(300, 37, Some(299)),
        &[Lin(9, Relu), Ln, Lin(5, Nn)],
        &[(3, 7), (3, 7)],
    );
    run_all_opts(First::LnX { d: 1 }, &[Lin(2, Nn)], s1);
}

/// step ごとに `[B, L]` を替える。rows が同じ（`[2, 3]` → `[3, 2]`）と違う（`[2, 3]` → `[2, 4]`）の両方で、
/// 再利用バッファ（rows 鍵）が正しく引き継がれる・作り直される。
#[test]
fn cpu_seq_changing_batch_and_seq_between_steps_matches_reference_path() {
    let sched = &[(2, 3), (3, 2), (2, 3), (2, 4), (4, 2), (1, 6)];
    run_all_opts(emb(9, 5, None), &[Lin(6, Relu), Ln, Lin(3, Nn)], sched);
    run_all_opts(First::LnX { d: 4 }, &[Lin(6, Tanh), Lin(3, Nn)], sched);
}

#[test]
fn cpu_seq_chain_trains_and_loss_decreases() {
    let (losses, _, _) = compare(
        &Case {
            first: emb(9, 5, None),
            schedule: &[(2, 3); 10],
            specs: &[Lin(8, Relu), Lin(4, Nn)],
        },
        SgdConfig::new(0.2),
        Cmp::BitExact,
        Perturb::None,
    );
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    assert!(losses.last() < losses.first(), "{losses:?}");
}

/// 感度確認: チェーン側の ids を 1 つだけ替える・転置した並びで渡すと bit 不一致で落ちる。
#[test]
fn sensitivity_changed_or_transposed_ids_are_detected() {
    let run = |p: Perturb| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compare(
                &Case {
                    first: emb(9, 5, None),
                    schedule: &[(2, 3), (2, 3)],
                    specs: &[Lin(4, Nn)],
                },
                sgd(),
                Cmp::BitExact,
                p,
            );
        }))
        .is_err()
    };
    assert!(!run(Perturb::None), "対照: 同じ入力は一致する");
    assert!(run(Perturb::ChangeOneId), "ids の取り違えを検出する");
    assert!(run(Perturb::TransposeIds), "ids の転置を検出する");
}

// ---- 拒否・不変の確認 --------------------------------------------------------------------------------

struct Fixture {
    tape: crate::Tape,
    store: DeviceParamStore,
    model: Sequential,
}

fn fixture(first: First, specs: &'static [Spec]) -> Fixture {
    let case = Case {
        first,
        schedule: &[],
        specs,
    };
    let model = build_model(&case);
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    Fixture { tape, store, model }
}

#[test]
fn upload_embedding_ids_seq_checks_shape_and_range_before_h2d() {
    let f = fixture(emb(9, 5, None), &[Lin(4, Nn)]);
    let ids = Tensor::new(vec![0, 1, 2, 3, 4, 5], &[2, 3]).unwrap();
    // 形状不一致（`[3, 2]` を期待しているのに `[2, 3]`、rank 1 の期待値）。
    assert!(upload_embedding_ids_seq(&f.store, &f.tape.0, &ids, 9, 3, 2).is_err());
    assert!(upload_embedding_ids(&f.store, &f.tape.0, &ids, 9, 6).is_err());
    // 範囲外。
    let bad = Tensor::new(vec![0, 1, 2, 3, 4, 9], &[2, 3]).unwrap();
    assert!(upload_embedding_ids_seq(&f.store, &f.tape.0, &bad, 9, 2, 3).is_err());
    let neg = Tensor::new(vec![0, 1, 2, 3, 4, -1], &[2, 3]).unwrap();
    assert!(upload_embedding_ids_seq(&f.store, &f.tape.0, &neg, 9, 2, 3).is_err());
    // 2^24 超（f32 で正確に表せない）は Unsupported（語彙が十分大きいとき）。
    let big = Tensor::new(vec![0, 1, 2, 3, 4, (1 << 24) + 1], &[2, 3]).unwrap();
    assert!(matches!(
        upload_embedding_ids_seq(&f.store, &f.tape.0, &big, (1 << 24) + 2, 2, 3),
        Err(fandhe_ai_autodiff::AutodiffError::Backend(
            BackendError::Unsupported(_)
        ))
    ));
    assert!(upload_embedding_ids_seq(&f.store, &f.tape.0, &ids, 9, 2, 3).is_ok());
}

/// 拒否はどれも encode 前で、store を poison せず params を変えない。
#[test]
fn rejections_keep_the_store_usable_and_unchanged() {
    let mut f = fixture(emb(9, 5, None), &[Lin(4, Nn)]);
    let before = f.tape.sync_device_param_store_to_host(&f.store).unwrap();
    let ids = Tensor::new(vec![0, 1, 2, 3, 4, 5], &[2, 3]).unwrap();
    let x_ids = upload_embedding_ids_seq(&f.store, &f.tape.0, &ids, 9, 2, 3).unwrap();
    let y_ok = f
        .tape
        .upload_resident(&f.store, &Tensor::new(vec![0.0; 24], &[2, 3, 4]).unwrap())
        .unwrap()
        .0;
    let y_flat = f
        .tape
        .upload_resident(&f.store, &Tensor::new(vec![0.0; 24], &[6, 4]).unwrap())
        .unwrap()
        .0;
    let y_wrong = f
        .tape
        .upload_resident(&f.store, &Tensor::new(vec![0.0; 24], &[3, 2, 4]).unwrap())
        .unwrap()
        .0;
    let targets = upload_class_targets(
        &f.store,
        &f.tape.0,
        &Tensor::new(vec![0; 6], &[6]).unwrap(),
        4,
        6,
    )
    .unwrap();
    let leaves = f.store.snapshot_resident_params(&f.tape.0).unwrap();
    let nodes = vec![
        ResidentChainNode::Embedding {
            weight: &leaves[0],
            padding_idx: None,
        },
        ResidentChainNode::Linear {
            weight: &leaves[1],
            bias: Some(&leaves[2]),
            act: Nn,
        },
    ];
    let opt = sgd();
    let mut run = |x, y, loss| {
        train_step_device_chain_nodes_with_loss(&mut f.store, &f.tape.0, x, y, &nodes, &opt, loss)
    };
    // y の形が `[B, L, n]` でない（平坦な `[B*L, n]`・`[L, B, n]`）→ ShapeMismatch。
    assert!(matches!(
        run(&x_ids, &y_flat, ResidentChainLoss::Mse),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run(&x_ids, &y_wrong, ResidentChainLoss::Mse),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 系列入力 × CrossEntropy → InvalidArgument。
    assert!(matches!(
        run(&x_ids, &targets, ResidentChainLoss::CrossEntropyMean),
        Err(BackendError::InvalidArgument(_))
    ));
    // 通る入力は引き続き学習できる（store は poison していない）。
    assert!(run(&x_ids, &y_ok, ResidentChainLoss::Mse).is_ok());
    drop(run);
    drop(nodes);
    drop(leaves);
    let after = f.tape.sync_device_param_store_to_host(&f.store).unwrap();
    assert_ne!(bits(&before[0]), bits(&after[0]), "成功 step で更新される");
}

#[test]
fn rejected_inputs_do_not_change_params_or_poison() {
    let mut f = fixture(First::LnX { d: 4 }, &[Lin(3, Nn)]);
    let before = f.tape.sync_device_param_store_to_host(&f.store).unwrap();
    let leaves = f.store.snapshot_resident_params(&f.tape.0).unwrap();
    let ln_nodes = vec![
        ResidentChainNode::LayerNorm {
            weight: Some(&leaves[0]),
            bias: Some(&leaves[1]),
            eps: EPS,
        },
        ResidentChainNode::Linear {
            weight: &leaves[2],
            bias: Some(&leaves[3]),
            act: Nn,
        },
    ];
    let up = |store: &DeviceParamStore, shape: &[usize]| {
        let n: usize = shape.iter().product();
        f.tape
            .upload_resident(store, &Tensor::new(vec![0.5; n], shape).unwrap())
            .unwrap()
            .0
    };
    let opt = sgd();
    let x3 = up(&f.store, &[2, 3, 4]);
    let x4 = up(&f.store, &[1, 2, 3, 4]);
    let y3 = up(&f.store, &[2, 3, 3]);
    let x_empty = up(&f.store, &[0, 3, 4]);
    let y_empty = up(&f.store, &[0, 3, 3]);
    let x_empty_l = up(&f.store, &[2, 0, 4]);
    let y_empty_l = up(&f.store, &[2, 0, 3]);
    let x_bad_d = up(&f.store, &[2, 3, 5]);
    let y2 = up(&f.store, &[6, 3]);
    let tape = &f.tape.0;
    let store = &mut f.store;
    let mut run = |nodes: &[ResidentChainNode<'_, '_>], x, y| {
        train_step_device_chain_nodes_with_loss(
            store,
            tape,
            x,
            y,
            nodes,
            &opt,
            ResidentChainLoss::Mse,
        )
    };
    // rank 4 の x・最終軸の幅の不一致。
    assert!(matches!(
        run(&ln_nodes, &x4, &y3),
        Err(BackendError::InvalidArgument(_))
    ));
    assert!(matches!(
        run(&ln_nodes, &x_bad_d, &y3),
        Err(BackendError::ShapeMismatch(_))
    ));
    // B == 0・L == 0 は書き込み前の Unsupported。
    assert!(matches!(
        run(&ln_nodes, &x_empty, &y_empty),
        Err(BackendError::Unsupported(_))
    ));
    assert!(matches!(
        run(&ln_nodes, &x_empty_l, &y_empty_l),
        Err(BackendError::Unsupported(_))
    ));
    // y が平坦（`[B*L, n]`）は系列入力では受けない。
    assert!(matches!(
        run(&ln_nodes, &x3, &y2),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(run(&ln_nodes, &x3, &y3).is_ok(), "poison していない");
    drop(run);
    let after = f.tape.sync_device_param_store_to_host(&f.store).unwrap();
    assert_ne!(bits(&before[2]), bits(&after[2]));
}

/// P5 の公開入口の判定は変わらない: Embedding を含むモデルは引き続き `init_device_param_store` で
/// `Unsupported`。`fit_on` の E1 は #4495 で CPU に限り受理する。
#[test]
fn p5_entry_still_rejects_embedding_but_fit_on_plan_accepts_it_on_cpu() {
    let f = fixture(emb(9, 5, None), &[Lin(4, Nn)]);
    let plan = f.model.fit_on_layer_plan("Sequential::fit_on").unwrap();
    assert!(plan.check_device_layers(Device::Cpu, "ctx").is_ok());
    assert!(f.model.contains_resident_unsupported_layer());
    assert!(matches!(
        f.model.init_device_param_store(&f.tape),
        Err(BackendError::Unsupported(_))
    ));
}

/// 先頭 Linear に rank 3 の x は従来どおり `InvalidArgument("x must be rank 2, ...")`（P5 の公開入口と同じ検査）。
#[test]
fn first_linear_rejects_rank_3_x_with_the_legacy_error() {
    let model = Sequential::new().add_linear(4, 3, 9200).unwrap();
    let tape = crate::tape_for(Device::Cpu).unwrap();
    let params = init_params(&model);
    let refs: Vec<&Tensor<f32>> = params.iter().collect();
    let mut store = DeviceParamStore::new(&tape.0, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape.0).unwrap();
    let nodes = vec![ResidentChainNode::Linear {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        act: Nn,
    }];
    let x3 = tape
        .upload_resident(&store, &Tensor::new(vec![0.5; 24], &[2, 3, 4]).unwrap())
        .unwrap()
        .0;
    let y3 = tape
        .upload_resident(&store, &Tensor::new(vec![0.5; 18], &[2, 3, 3]).unwrap())
        .unwrap()
        .0;
    match train_step_device_chain_nodes_with_loss(
        &mut store,
        &tape.0,
        &x3,
        &y3,
        &nodes,
        &sgd(),
        ResidentChainLoss::Mse,
    ) {
        Err(BackendError::InvalidArgument(m)) => assert!(m.contains("x must be rank 2"), "{m}"),
        other => panic!("{:?}", other.map(|_| ())),
    }
}
