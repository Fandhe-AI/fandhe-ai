//! 常駐 eval チェーンの LayerNorm・Embedding・MultiheadAttention・Linear の混在列
//! （`evaluate_device_chain_layers`）の受け入れ基準対応テスト（イシュー #4492。決定記録
//! `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape 経路。参照経路はこのテストの中だけで組み、チェーンの部品を一切共有しない独立経路
//! である（Embedding は `Var::embedding`、Linear は `[rows, k]` へ `reshape` → `matmul` → `add` → 活性化、
//! LayerNorm は rank のまま `Var::layer_norm`、MHA は `MultiheadAttentionVars::forward`）。数式が同一のため
//! REQ-2 統一複合判定ではなく `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。tolerance・
//! `RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD` は変えない。予測クラスはホストの argmax と直接比べる。
//!
//! # 範囲
//! CrossEntropy と予測クラスは最終出力が rank 2（系列でない列）に限る。系列列（Embedding ids `[B, L]`・
//! rank 3 の x・MHA を含む列）での CE・予測クラスはデバイス演算の発行前に `InvalidArgument` で拒否する。
//!
//! # 置き場
//! facade の `src/` にテストを置くと `api_surface` の承認済みファイル一覧を広げることになるため、
//! `src/` を走査しない本ファイル（backend-cpu の統合テスト）に置く。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentEvalWant, evaluate_device_chain_layers,
    snapshot_params_to_host, upload_class_targets, upload_embedding_ids, upload_embedding_ids_seq,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_autodiff::{Reduction, Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{Activation, BackendError, Tensor};

const EPS: f32 = 1e-5;

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

fn tensor(seed: u64, shape: &[usize]) -> Tensor<f32> {
    let n: usize = shape.iter().product();
    Tensor::new(rand_vec(seed, n), shape).unwrap()
}

fn same_bits(x: f32, y: f32) -> bool {
    if x.is_nan() || y.is_nan() {
        x.is_nan() && y.is_nan()
    } else {
        x.to_bits() == y.to_bits()
    }
}

fn bits_eq(a: &Tensor<f32>, b: &Tensor<f32>, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}");
    let (a, b) = (a.contiguous(), b.contiguous());
    for (i, (x, y)) in a
        .as_slice()
        .unwrap()
        .iter()
        .zip(b.as_slice().unwrap())
        .enumerate()
    {
        assert!(same_bits(*x, *y), "{ctx}: index {i}: {x} vs {y}");
    }
}

/// 層の仕様（幅は直前の出力幅から決まる）。
#[derive(Clone, Copy, Debug)]
enum S {
    /// `Lin(出力幅, 活性化, bias の有無)`。
    Lin(usize, Activation, bool),
    /// `Ln(γ の有無, β の有無)`。
    Ln(bool, bool),
    /// `Mha(head 数, bias の有無)`。
    Mha(usize, bool),
}
use S::{Ln, Mha};

fn lin(n: usize, act: Activation) -> S {
    S::Lin(n, act, true)
}

/// 先頭の入力。`Emb` は ids の shape（`[m]` か `[B, L]`）、`X` は float の x の shape。
#[derive(Clone, Copy, Debug)]
enum Head {
    Emb {
        vocab: usize,
        dim: usize,
        pad: Option<usize>,
        ids: &'static [usize],
    },
    X(&'static [usize]),
}

/// store の葉の添字で表した層の記述。
#[derive(Clone, Copy, Debug)]
enum D {
    Emb(usize, Option<usize>),
    Lin(usize, Option<usize>, Activation),
    Ln(Option<usize>, Option<usize>),
    Mha([usize; 4], [Option<usize>; 4], usize),
}

/// 仕様からホスト側のパラメータ（store へ入れる順）と層の記述・最終幅・先頭の行 shape を作る。
fn build(head: Head, layers: &[S], seed: u64) -> (Vec<Tensor<f32>>, Vec<D>, usize, Vec<usize>) {
    let mut ps: Vec<Tensor<f32>> = Vec::new();
    let mut ds: Vec<D> = Vec::new();
    let mut sd = seed;
    let mut push = |ps: &mut Vec<Tensor<f32>>, shape: &[usize]| {
        sd += 1;
        ps.push(tensor(sd * 7919, shape));
        ps.len() - 1
    };
    let (mut width, lead): (usize, Vec<usize>) = match head {
        Head::Emb {
            vocab,
            dim,
            pad,
            ids,
        } => {
            let w = push(&mut ps, &[vocab, dim]);
            ds.push(D::Emb(w, pad));
            (dim, ids.to_vec())
        }
        Head::X(shape) => (shape[shape.len() - 1], shape[..shape.len() - 1].to_vec()),
    };
    for s in layers {
        match *s {
            S::Lin(n, act, bias) => {
                let w = push(&mut ps, &[width, n]);
                let b = bias.then(|| push(&mut ps, &[n]));
                ds.push(D::Lin(w, b, act));
                width = n;
            }
            Ln(g, b) => {
                let g = g.then(|| push(&mut ps, &[width]));
                let b = b.then(|| push(&mut ps, &[width]));
                ds.push(D::Ln(g, b));
            }
            Mha(h, bias) => {
                let w: [usize; 4] = std::array::from_fn(|_| push(&mut ps, &[width, width]));
                let b: [Option<usize>; 4] =
                    std::array::from_fn(|_| bias.then(|| push(&mut ps, &[width])));
                ds.push(D::Mha(w, b, h));
            }
        }
    }
    (ps, ds, width, lead)
}

fn chain_layers<'a, 't>(
    ds: &[D],
    leaves: &'a [ResidentLeaf<'t>],
) -> Vec<ResidentChainLayer<'a, 't>> {
    ds.iter()
        .map(|d| match *d {
            D::Emb(w, padding_idx) => ResidentChainLayer::Embedding {
                weight: &leaves[w],
                padding_idx,
            },
            D::Lin(w, b, act) => ResidentChainLayer::Linear {
                weight: &leaves[w],
                bias: b.map(|b| &leaves[b]),
                act,
            },
            D::Ln(g, b) => ResidentChainLayer::LayerNorm {
                weight: g.map(|g| &leaves[g]),
                bias: b.map(|b| &leaves[b]),
                eps: EPS,
            },
            D::Mha(w, b, h) => ResidentChainLayer::MultiheadAttention {
                q_weight: &leaves[w[0]],
                q_bias: b[0].map(|i| &leaves[i]),
                k_weight: &leaves[w[1]],
                k_bias: b[1].map(|i| &leaves[i]),
                v_weight: &leaves[w[2]],
                v_bias: b[2].map(|i| &leaves[i]),
                out_weight: &leaves[w[3]],
                out_bias: b[3].map(|i| &leaves[i]),
                num_heads: h,
            },
        })
        .collect()
}

fn ids_tensor(seed: u64, shape: &[usize], vocab: usize) -> Tensor<i32> {
    let n: usize = shape.iter().product();
    let v: Vec<i32> = Xorshift64Star::new(seed)
        .fill_vec(n)
        .iter()
        .map(|r| ((r * vocab as f32) as usize).min(vocab - 1) as i32)
        .collect();
    Tensor::new(v, shape).unwrap()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Loss {
    Mse,
    Ce,
}

struct Reference {
    loss: f32,
    logits: Tensor<f32>,
    classes: Option<Vec<i32>>,
}

fn act_var<'t>(v: &Var<'t>, act: Activation) -> Var<'t> {
    match act {
        Activation::None => *v,
        Activation::Relu => v.relu(),
        Activation::Tanh => v.tanh(),
        Activation::Sigmoid => v.sigmoid(),
        Activation::Gelu => v.gelu().unwrap(),
        other => panic!("unexpected activation {other:?}"),
    }
}

/// Tape 参照: 層ごとに独立の演算で組む。
#[allow(clippy::too_many_arguments)]
fn reference(
    ps: &[Tensor<f32>],
    ds: &[D],
    head: Head,
    ids: Option<&Tensor<i32>>,
    x: Option<&Tensor<f32>>,
    loss: Loss,
    y: Option<&Tensor<f32>>,
    targets: Option<&Tensor<i32>>,
    want_classes: bool,
) -> Reference {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let vs: Vec<Var<'_>> = ps.iter().map(|p| tape.var_no_grad(p)).collect();
    let mut cur: Var<'_> = match head {
        Head::Emb { .. } => {
            let D::Emb(w, pad) = ds[0] else {
                unreachable!()
            };
            vs[w].embedding(ids.unwrap(), pad).unwrap()
        }
        Head::X(_) => tape.var_no_grad(x.unwrap()),
    };
    for d in ds {
        match *d {
            D::Emb(..) => {}
            D::Lin(w, b, act) => {
                let shape = cur.to_tensor().shape().to_vec();
                let (k, n) = (shape[shape.len() - 1], ps[w].shape()[1]);
                let rows: usize = shape[..shape.len() - 1].iter().product();
                let mut o = cur.reshape(&[rows, k]).unwrap().matmul(&vs[w]).unwrap();
                if let Some(b) = b {
                    o = o.add(&vs[b]).unwrap();
                }
                let mut back = shape[..shape.len() - 1].to_vec();
                back.push(n);
                cur = act_var(&o, act).reshape(&back).unwrap();
            }
            D::Ln(g, b) => {
                cur = cur
                    .layer_norm(g.map(|i| &vs[i]), b.map(|i| &vs[i]), EPS)
                    .unwrap();
            }
            D::Mha(w, b, h) => {
                let lv = |i: usize| LinearVars {
                    weight: vs[w[i]],
                    bias: b[i].map(|j| vs[j]),
                };
                let mha = MultiheadAttentionVars::new(h, lv(0), lv(1), lv(2), lv(3)).unwrap();
                cur = mha.forward(&cur, &cur, &cur, None, false).unwrap();
            }
        }
    }
    let l = match loss {
        Loss::Mse => cur.mse_loss(&tape.var_no_grad(y.unwrap())).unwrap(),
        Loss::Ce => cur
            .cross_entropy_loss(targets.unwrap(), 1, Reduction::Mean)
            .unwrap(),
    };
    let loss_v = l.to_tensor().as_slice().unwrap()[0];
    let classes = want_classes.then(|| cur.argmax(Some(1)).unwrap().as_slice().unwrap().to_vec());
    Reference {
        loss: loss_v,
        logits: cur.to_tensor(),
        classes,
    }
}

struct Case {
    name: &'static str,
    head: Head,
    layers: Vec<S>,
    loss: Loss,
}

fn run_case(c: &Case) -> (usize, usize) {
    let (ps, ds, n_last, lead) = build(c.head, &c.layers, 11);
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let layers = chain_layers(&ds, &leaves);
    let seq = match c.head {
        Head::Emb { ids, .. } => ids.len() == 2,
        Head::X(shape) => shape.len() == 3,
    } || c.layers.iter().any(|s| matches!(s, Mha(..)));
    let rows: usize = lead.iter().product();

    // 入力。
    let (ids_t, x_t) = match c.head {
        Head::Emb { vocab, ids, .. } => (Some(ids_tensor(31, ids, vocab)), None),
        Head::X(shape) => (None, Some(tensor(31, shape))),
    };
    let x_res = match (c.head, ids_t.as_ref(), x_t.as_ref()) {
        (Head::Emb { vocab, ids, .. }, Some(t), _) => match ids {
            [m] => upload_embedding_ids(&store, &tape, t, vocab, *m).unwrap(),
            [b, l] => upload_embedding_ids_seq(&store, &tape, t, vocab, *b, *l).unwrap(),
            _ => unreachable!(),
        },
        (_, _, Some(x)) => store.upload_resident_input(&tape, x).unwrap(),
        _ => unreachable!(),
    };
    // 目標。
    let mut y_shape = lead.clone();
    y_shape.push(n_last);
    let y_t = (c.loss == Loss::Mse).then(|| tensor(77, &y_shape));
    let targets_t = (c.loss == Loss::Ce).then(|| ids_tensor(55, &[rows], n_last));
    let y_res = match c.loss {
        Loss::Mse => store
            .upload_resident_input(&tape, y_t.as_ref().unwrap())
            .unwrap(),
        Loss::Ce => {
            upload_class_targets(&store, &tape, targets_t.as_ref().unwrap(), n_last, rows).unwrap()
        }
    };
    let want_classes = c.loss == Loss::Ce && !seq;
    let want = ResidentEvalWant {
        classes: want_classes,
        logits: true,
    };
    let loss_kind = match c.loss {
        Loss::Mse => ResidentChainLoss::Mse,
        Loss::Ce => ResidentChainLoss::CrossEntropyMean,
    };
    let before = snapshot_params_to_host(&store, &tape).unwrap();
    let (loss, classes, logits) =
        evaluate_device_chain_layers(&store, &tape, &x_res, &y_res, &layers, loss_kind, want)
            .unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
    let want_ref = reference(
        &ps,
        &ds,
        c.head,
        ids_t.as_ref(),
        x_t.as_ref(),
        c.loss,
        y_t.as_ref(),
        targets_t.as_ref(),
        want_classes,
    );
    assert!(
        same_bits(loss, want_ref.loss),
        "{}: loss {loss} vs {}",
        c.name,
        want_ref.loss
    );
    bits_eq(&logits.unwrap(), &want_ref.logits, c.name);
    if want_classes {
        let got: Vec<i32> = classes.unwrap().as_slice().unwrap().to_vec();
        assert_eq!(Some(got), want_ref.classes, "{}: classes", c.name);
    } else {
        assert!(classes.is_none());
    }
    // 読み取り専用: params が前後で bit 一致する。
    let after = snapshot_params_to_host(&store, &tape).unwrap();
    for (a, b) in before.iter().zip(&after) {
        bits_eq(a, b, &format!("{}: params unchanged", c.name));
    }
    (1, usize::from(want_classes))
}

use Activation as A;

fn cases() -> Vec<Case> {
    let emb = |vocab, dim, pad, ids: &'static [usize]| Head::Emb {
        vocab,
        dim,
        pad,
        ids,
    };
    vec![
        // 系列でない列（CE・予測クラスを含む）。
        Case {
            name: "emb[m]-ln-lin ce",
            head: emb(11, 8, None, &[6]),
            layers: vec![Ln(true, true), lin(5, A::None)],
            loss: Loss::Ce,
        },
        Case {
            name: "emb[m]-lin(relu)-ln-lin ce",
            head: emb(9, 6, Some(2), &[7]),
            layers: vec![lin(10, A::Relu), Ln(true, true), lin(4, A::None)],
            loss: Loss::Ce,
        },
        Case {
            name: "emb[m]-lin(relu)-ln-lin mse",
            head: emb(9, 6, None, &[7]),
            layers: vec![lin(10, A::Relu), Ln(true, true), lin(4, A::None)],
            loss: Loss::Mse,
        },
        Case {
            name: "x[m,d]-ln-lin(tanh)-lin ce",
            head: Head::X(&[8, 12]),
            layers: vec![Ln(true, true), lin(9, A::Tanh), lin(6, A::None)],
            loss: Loss::Ce,
        },
        Case {
            name: "x[m,d]-ln(no gamma/beta)-lin(sigmoid) mse",
            head: Head::X(&[5, 37]),
            layers: vec![Ln(false, false), lin(7, A::Sigmoid)],
            loss: Loss::Mse,
        },
        Case {
            name: "x[m,d]-ln(beta only)-lin(gelu) ce",
            head: Head::X(&[5, 16]),
            layers: vec![Ln(false, true), lin(7, A::Gelu)],
            loss: Loss::Ce,
        },
        // 系列列（MSE）。
        Case {
            name: "emb[B,L]-mha-lin",
            head: emb(13, 8, None, &[2, 5]),
            layers: vec![Mha(2, true), lin(6, A::None)],
            loss: Loss::Mse,
        },
        Case {
            name: "emb[B,L]-ln-mha-ln-lin(gelu)-lin",
            head: emb(13, 8, Some(0), &[3, 4]),
            layers: vec![
                Ln(true, true),
                Mha(4, true),
                Ln(true, true),
                lin(12, A::Gelu),
                lin(5, A::None),
            ],
            loss: Loss::Mse,
        },
        Case {
            name: "x[B,L,E]-mha-ln-lin",
            head: Head::X(&[2, 6, 8]),
            layers: vec![Mha(2, true), Ln(true, true), lin(7, A::None)],
            loss: Loss::Mse,
        },
        Case {
            name: "x[B,L,D]-ln-lin-mha (Linear -> MHA)",
            head: Head::X(&[2, 5, 8]),
            layers: vec![Ln(true, true), lin(12, A::Tanh), Mha(3, false)],
            loss: Loss::Mse,
        },
        Case {
            name: "emb[B,L]-mha-mha-lin (consecutive)",
            head: emb(7, 8, None, &[2, 3]),
            layers: vec![Mha(2, true), Mha(1, false), lin(4, A::Relu)],
            loss: Loss::Mse,
        },
        Case {
            name: "emb[B,L] only / padding_idx",
            head: emb(6, 5, Some(1), &[3, 4]),
            layers: vec![],
            loss: Loss::Mse,
        },
        Case {
            name: "emb[m] only",
            head: emb(6, 5, None, &[4]),
            layers: vec![],
            loss: Loss::Mse,
        },
        // 端の形状。
        Case {
            name: "edge B=1 L=1 H=1",
            head: emb(1, 4, None, &[1, 1]),
            layers: vec![Mha(1, true), lin(3, A::None)],
            loss: Loss::Mse,
        },
        Case {
            name: "edge E=H",
            head: Head::X(&[2, 3, 6]),
            layers: vec![Mha(6, true), Ln(true, false)],
            loss: Loss::Mse,
        },
        Case {
            name: "edge odd width 37 / vocab 1",
            head: emb(1, 37, None, &[5]),
            layers: vec![Ln(true, true), lin(3, A::None)],
            loss: Loss::Ce,
        },
    ]
}

#[test]
fn mixed_chains_match_the_tape_reference_bitwise() {
    let mut runs = 0;
    let mut with_classes = 0;
    for c in cases() {
        let (r, k) = run_case(&c);
        runs += r;
        with_classes += k;
    }
    // 構成数・予測クラスまで比べた構成数が実際に走ったことを固定する（比較の空振り防止）。
    assert_eq!(runs, 16);
    assert!(with_classes >= 5, "{with_classes}");
}

/// 感度確認: チェーン側の ids を 1 つだけ替えると、同じ比較が bit 不一致になる。
#[test]
fn comparison_is_sensitive_to_a_single_changed_id() {
    let head = Head::Emb {
        vocab: 11,
        dim: 8,
        pad: None,
        ids: &[6],
    };
    let layers = [Ln(true, true), lin(5, A::None)];
    let (ps, ds, n_last, _) = build(head, &layers, 11);
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let chain = chain_layers(&ds, &leaves);
    let ids = ids_tensor(31, &[6], 11);
    let mut other = ids.as_slice().unwrap().to_vec();
    other[2] = (other[2] + 1) % 11;
    let other = Tensor::new(other, &[6]).unwrap();
    let y = tensor(77, &[6, n_last]);
    let y_res = store.upload_resident_input(&tape, &y).unwrap();
    let x_res = upload_embedding_ids(&store, &tape, &other, 11, 6).unwrap();
    let want = ResidentEvalWant {
        classes: false,
        logits: true,
    };
    let (_, _, logits) = evaluate_device_chain_layers(
        &store,
        &tape,
        &x_res,
        &y_res,
        &chain,
        ResidentChainLoss::Mse,
        want,
    )
    .unwrap();
    let r = reference(
        &ps,
        &ds,
        head,
        Some(&ids),
        None,
        Loss::Mse,
        Some(&y),
        None,
        false,
    );
    let (a, b) = (logits.unwrap().contiguous(), r.logits.contiguous());
    let differ = a
        .as_slice()
        .unwrap()
        .iter()
        .zip(b.as_slice().unwrap())
        .any(|(x, y)| !same_bits(*x, *y));
    assert!(differ, "a changed id must change the logits");
}

/// 拒否は型付きエラーで、デバイス演算の前に済み、params を変えず store を poison しない。
#[test]
fn rejections_are_typed_and_read_only() {
    let head_seq = Head::Emb {
        vocab: 9,
        dim: 8,
        pad: None,
        ids: &[2, 3],
    };
    let (ps, ds, n_last, _) = build(head_seq, &[Mha(2, true), lin(4, A::None)], 3);
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let chain = chain_layers(&ds, &leaves);
    let ids_seq =
        upload_embedding_ids_seq(&store, &tape, &ids_tensor(1, &[2, 3], 9), 9, 2, 3).unwrap();
    let y_seq = store
        .upload_resident_input(&tape, &tensor(2, &[2, 3, n_last]))
        .unwrap();
    let before = snapshot_params_to_host(&store, &tape).unwrap();
    let run = |x: &_, y: &_, layers: &[ResidentChainLayer<'_, '_>], loss, classes| {
        evaluate_device_chain_layers(
            &store,
            &tape,
            x,
            y,
            layers,
            loss,
            ResidentEvalWant {
                classes,
                logits: false,
            },
        )
    };
    assert!(run(&ids_seq, &y_seq, &chain, ResidentChainLoss::Mse, false).is_ok());
    // 系列 × CE・系列 × 予測クラス。
    let ce_y =
        upload_class_targets(&store, &tape, &ids_tensor(3, &[6], n_last), n_last, 6).unwrap();
    let r = run(
        &ids_seq,
        &ce_y,
        &chain,
        ResidentChainLoss::CrossEntropyMean,
        false,
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let r = run(&ids_seq, &y_seq, &chain, ResidentChainLoss::Mse, true);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // MSE に生の y ではなくクラス目標、CE に生の y。
    let r = run(&ids_seq, &ce_y, &chain, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // y の形状の不一致。
    let y_bad = store
        .upload_resident_input(&tape, &tensor(4, &[2, 4, n_last]))
        .unwrap();
    let r = run(&ids_seq, &y_bad, &chain, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    // Embedding に生の f32 の x。
    let raw_x = store
        .upload_resident_input(&tape, &tensor(5, &[2, 3]))
        .unwrap();
    let r = run(&raw_x, &y_seq, &chain, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // 別の語彙数で検証した ids ハンドル。
    let other_vocab =
        upload_embedding_ids_seq(&store, &tape, &ids_tensor(1, &[2, 3], 20), 20, 2, 3).unwrap();
    let r = run(&other_vocab, &y_seq, &chain, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // index 1 以降の Embedding。
    let two_emb = [chain[0].clone(), chain[0].clone()];
    let r = run(&ids_seq, &y_seq, &two_emb, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");

    // 先頭 Linear に rank 3 の x・系列でない列の後の MHA・LayerNorm の eps。
    let (ps2, ds2, n2, _) = build(Head::X(&[4, 8]), &[lin(8, A::None), Mha(2, true)], 5);
    let refs2: Vec<&Tensor<f32>> = ps2.iter().collect();
    let store2 = DeviceParamStore::new(&tape, &refs2).unwrap();
    let leaves2 = store2.snapshot_resident_params(&tape).unwrap();
    let chain2 = chain_layers(&ds2, &leaves2);
    let x2 = store2
        .upload_resident_input(&tape, &tensor(6, &[4, 8]))
        .unwrap();
    let y2 = store2
        .upload_resident_input(&tape, &tensor(7, &[4, n2]))
        .unwrap();
    let r = evaluate_device_chain_layers(
        &store2,
        &tape,
        &x2,
        &y2,
        &chain2,
        ResidentChainLoss::Mse,
        ResidentEvalWant::default(),
    );
    assert!(
        matches!(r, Err(BackendError::ShapeMismatch(_))),
        "MHA after a non-sequence chain: {r:?}"
    );
    let x3 = store2
        .upload_resident_input(&tape, &tensor(8, &[2, 2, 8]))
        .unwrap();
    let r = evaluate_device_chain_layers(
        &store2,
        &tape,
        &x3,
        &y2,
        &chain2[..1],
        ResidentChainLoss::Mse,
        ResidentEvalWant::default(),
    );
    assert!(
        matches!(r, Err(BackendError::InvalidArgument(_))),
        "rank-3 x to a leading Linear: {r:?}"
    );
    for eps in [-1.0_f32, f32::NAN] {
        let bad_ln = [ResidentChainLayer::LayerNorm {
            weight: None,
            bias: None,
            eps,
        }];
        let xl = store2
            .upload_resident_input(&tape, &tensor(9, &[4, 8]))
            .unwrap();
        let yl = store2
            .upload_resident_input(&tape, &tensor(10, &[4, 8]))
            .unwrap();
        let r = evaluate_device_chain_layers(
            &store2,
            &tape,
            &xl,
            &yl,
            &bad_ln,
            ResidentChainLoss::Mse,
            ResidentEvalWant::default(),
        );
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "eps {eps}: {r:?}"
        );
    }

    // B=0 は Unsupported。
    let (ps3, ds3, n3, _) = build(Head::X(&[0, 3, 8]), &[Ln(true, true)], 9);
    let refs3: Vec<&Tensor<f32>> = ps3.iter().collect();
    let store3 = DeviceParamStore::new(&tape, &refs3).unwrap();
    let leaves3 = store3.snapshot_resident_params(&tape).unwrap();
    let chain3 = chain_layers(&ds3, &leaves3);
    let x0 = store3.upload_resident_input(&tape, &Tensor::new(vec![], &[0, 3, 8]).unwrap());
    if let Ok(x0) = x0 {
        let y0 = store3
            .upload_resident_input(&tape, &Tensor::new(vec![], &[0, 3, n3]).unwrap())
            .unwrap();
        let r = evaluate_device_chain_layers(
            &store3,
            &tape,
            &x0,
            &y0,
            &chain3,
            ResidentChainLoss::Mse,
            ResidentEvalWant::default(),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    }

    // 拒否の後も params が不変で、store は poison していない（評価が成功する）。
    let after = snapshot_params_to_host(&store, &tape).unwrap();
    for (a, b) in before.iter().zip(&after) {
        bits_eq(a, b, "params unchanged after rejections");
    }
    assert!(run(&ids_seq, &y_seq, &chain, ResidentChainLoss::Mse, false).is_ok());
}
