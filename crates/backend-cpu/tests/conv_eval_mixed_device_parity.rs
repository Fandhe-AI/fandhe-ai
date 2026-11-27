//! 常駐 eval チェーンの Conv2d・MaxPool2d・Flatten・Linear の混在列（`evaluate_device_chain_layers`）の
//! 受け入れ基準対応テスト（イシュー #4493。決定記録 `docs/compat-gpu-fit-entry-decision.md` §17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape 経路。参照経路はこのテストの中だけで組み、チェーンの部品を一切共有しない独立経路
//! である（`Var::conv2d` → 活性化 → `Var::max_pool2d` → `Var::flatten(1, 3)` → `matmul` → `add` → 活性化）。
//! 数式が同一のため REQ-2 統一複合判定ではなく `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。
//! tolerance・`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD` は変えない。予測クラスはホストの argmax と
//! 直接比べる。
//!
//! # 範囲
//! CrossEntropy と予測クラスは最終出力が rank 2（Flatten→Linear 終わり）の列に限る。rank 4 で終わる列は
//! デバイス演算の発行前に `InvalidArgument` で拒否する。CUDA・Metal・ROCm の Conv・Pool 部品は未実装で、
//! 同一デバイス比較は未検証。
//!
//! # 置き場
//! facade の `src/` にテストを置くと `api_surface` の承認済みファイル一覧を広げることになるため、
//! `src/` を走査しない本ファイル（backend-cpu の統合テスト）に置く。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentEvalWant, evaluate_device_chain_layers,
    snapshot_params_to_host, upload_class_targets,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, ResidentLeaf};
use fandhe_ai_autodiff::{Reduction, Tape, Var};
use fandhe_ai_backend_cpu::CpuBackendOps;
use fandhe_ai_tensor_core::{Activation, BackendError, Conv2dParams, Pool2dParams, Tensor};

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    // `fill_vec` は `[-1, 1)` の一様分布（零平均）。ReLU が全滅しないよう中心はずらさない。
    Xorshift64Star::new(seed).fill_vec(len)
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

use Activation as A;

/// 層の仕様（チャネル数・幅は直前の出力から決まる）。
#[derive(Clone, Copy, Debug)]
enum S {
    /// `Conv { cout, k, pad, groups, act, bias }`（stride 1・dilation 1）。
    Conv(usize, usize, usize, usize, Activation, bool),
    /// `Pool { k, stride, pad }`。
    Pool(usize, Option<usize>, usize),
    Flat,
    /// `Lin { n, act, bias }`。
    Lin(usize, Activation, bool),
}
use S::{Conv, Flat, Lin, Pool};

/// store の葉の添字で表した層の記述。
#[derive(Clone, Debug)]
enum D {
    Conv(
        usize,
        Option<usize>,
        [usize; 2],
        [usize; 2],
        usize,
        Activation,
    ),
    Pool([usize; 2], Option<[usize; 2]>, [usize; 2]),
    Flat,
    Lin(usize, Option<usize>, Activation),
}

fn conv_params(k: [usize; 2], pad: [usize; 2], groups: usize) -> Conv2dParams {
    Conv2dParams::new(k, [1, 1], pad, [1, 1], groups).unwrap()
}

/// 仕様からホスト側のパラメータ（store へ入れる順）・層の記述・最終 shape を作る。
fn build(x_shape: &[usize], layers: &[S], seed: u64) -> (Vec<Tensor<f32>>, Vec<D>, Vec<usize>) {
    let mut ps: Vec<Tensor<f32>> = Vec::new();
    let mut ds: Vec<D> = Vec::new();
    let mut sd = seed;
    let mut push = |ps: &mut Vec<Tensor<f32>>, shape: &[usize]| {
        sd += 1;
        ps.push(tensor(sd.wrapping_mul(0x9E37_79B9_7F4A_7C15), shape));
        ps.len() - 1
    };
    let mut shape = x_shape.to_vec();
    for s in layers {
        match *s {
            Conv(cout, k, pad, groups, act, bias) => {
                let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
                let wi = push(&mut ps, &[cout, c / groups, k, k]);
                let bi = bias.then(|| push(&mut ps, &[cout]));
                ds.push(D::Conv(wi, bi, [k, k], [pad, pad], groups, act));
                shape = vec![n, cout, h + 2 * pad - k + 1, w + 2 * pad - k + 1];
            }
            Pool(k, stride, pad) => {
                let st = stride.unwrap_or(k);
                let out = |d: usize| (d + 2 * pad - k) / st + 1;
                ds.push(D::Pool([k, k], stride.map(|s| [s, s]), [pad, pad]));
                shape = vec![shape[0], shape[1], out(shape[2]), out(shape[3])];
            }
            Flat => {
                ds.push(D::Flat);
                shape = vec![shape[0], shape[1..].iter().product()];
            }
            Lin(n, act, bias) => {
                let wi = push(&mut ps, &[shape[1], n]);
                let bi = bias.then(|| push(&mut ps, &[n]));
                ds.push(D::Lin(wi, bi, act));
                shape = vec![shape[0], n];
            }
        }
    }
    (ps, ds, shape)
}

fn chain_layers<'a, 't>(
    ds: &[D],
    leaves: &'a [ResidentLeaf<'t>],
) -> Vec<ResidentChainLayer<'a, 't>> {
    ds.iter()
        .map(|d| match d {
            D::Conv(w, b, k, pad, groups, act) => ResidentChainLayer::Conv2d {
                weight: &leaves[*w],
                bias: b.map(|b| &leaves[b]),
                params: Conv2dParams::new(*k, [1, 1], *pad, [1, 1], *groups).unwrap(),
                act: *act,
            },
            D::Pool(k, stride, pad) => ResidentChainLayer::MaxPool2d {
                params: Pool2dParams::new(*k, *stride, *pad, [1, 1]).unwrap(),
            },
            D::Flat => ResidentChainLayer::Flatten {
                start_dim: 1,
                end_dim: 3,
            },
            D::Lin(w, b, act) => ResidentChainLayer::Linear {
                weight: &leaves[*w],
                bias: b.map(|b| &leaves[b]),
                act: *act,
            },
        })
        .collect()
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
        other => panic!("unexpected activation {other:?}"),
    }
}

/// Tape 参照: 層ごとに独立の演算で組む。
fn reference(
    ps: &[Tensor<f32>],
    ds: &[D],
    x: &Tensor<f32>,
    loss: Loss,
    y: Option<&Tensor<f32>>,
    targets: Option<&Tensor<i32>>,
    want_classes: bool,
) -> Reference {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let vs: Vec<Var<'_>> = ps.iter().map(|p| tape.var_no_grad(p)).collect();
    let mut cur = tape.var_no_grad(x);
    for d in ds {
        match d {
            D::Conv(w, b, k, pad, groups, act) => {
                let _ = k;
                let o = cur
                    .conv2d(
                        &vs[*w],
                        b.map(|i| &vs[i]).as_ref().copied(),
                        [1, 1],
                        *pad,
                        [1, 1],
                        *groups,
                    )
                    .unwrap();
                cur = act_var(&o, *act);
            }
            D::Pool(k, stride, pad) => {
                cur = cur.max_pool2d(*k, *stride, *pad, [1, 1], false).unwrap().0;
            }
            D::Flat => cur = cur.flatten(1, 3).unwrap(),
            D::Lin(w, b, act) => {
                let mut o = cur.matmul(&vs[*w]).unwrap();
                if let Some(b) = b {
                    o = o.add(&vs[*b]).unwrap();
                }
                cur = act_var(&o, *act);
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

fn class_targets(seed: u64, rows: usize, classes: usize) -> Tensor<i32> {
    let v: Vec<i32> = Xorshift64Star::new(seed)
        .fill_vec(rows)
        .iter()
        .map(|r| ((r * classes as f32) as usize).min(classes - 1) as i32)
        .collect();
    Tensor::new(v, &[rows]).unwrap()
}

struct Case {
    name: &'static str,
    x: &'static [usize],
    layers: Vec<S>,
    loss: Loss,
    /// y の先頭要素を NaN にする。
    nan_y: bool,
}

fn case(name: &'static str, x: &'static [usize], layers: Vec<S>, loss: Loss) -> Case {
    Case {
        name,
        x,
        layers,
        loss,
        nan_y: false,
    }
}

fn run_case(c: &Case) {
    let (ps, ds, out_shape) = build(c.x, &c.layers, 11);
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let layers = chain_layers(&ds, &leaves);
    let rows = c.x[0];
    let rank2 = out_shape.len() == 2;

    let x_t = tensor(31, c.x);
    let x_res = store.upload_resident_input(&tape, &x_t).unwrap();
    let mut y_t = (c.loss == Loss::Mse).then(|| tensor(77, &out_shape));
    if c.nan_y {
        let mut v = y_t
            .as_ref()
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .to_vec();
        v[0] = f32::NAN;
        y_t = Some(Tensor::new(v, &out_shape).unwrap());
    }
    let targets_t = (c.loss == Loss::Ce).then(|| class_targets(55, rows, out_shape[1]));
    let y_res = match c.loss {
        Loss::Mse => store
            .upload_resident_input(&tape, y_t.as_ref().unwrap())
            .unwrap(),
        Loss::Ce => upload_class_targets(
            &store,
            &tape,
            targets_t.as_ref().unwrap(),
            out_shape[1],
            rows,
        )
        .unwrap(),
    };
    let want = ResidentEvalWant {
        classes: rank2,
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
        &x_t,
        c.loss,
        y_t.as_ref(),
        targets_t.as_ref(),
        rank2,
    );
    assert!(
        same_bits(loss, want_ref.loss),
        "{}: loss {loss} vs {}",
        c.name,
        want_ref.loss
    );
    let logits = logits.unwrap();
    bits_eq(&logits, &want_ref.logits, c.name);
    // 空振り防止: 有限値の割合。
    let lv = logits.contiguous();
    let finite = lv
        .as_slice()
        .unwrap()
        .iter()
        .filter(|v| v.is_finite())
        .count();
    assert!(
        finite * 2 >= lv.as_slice().unwrap().len(),
        "{}: finite ratio",
        c.name
    );
    if rank2 {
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
    // 別の x では loss が変わる（比較が空振りでない）。
    if !c.nan_y {
        let x2 = tensor(99, c.x);
        let x2_res = store.upload_resident_input(&tape, &x2).unwrap();
        let (loss2, _, _) = evaluate_device_chain_layers(
            &store,
            &tape,
            &x2_res,
            &y_res,
            &layers,
            loss_kind,
            ResidentEvalWant::default(),
        )
        .unwrap();
        assert_ne!(loss.to_bits(), loss2.to_bits(), "{}: x sensitivity", c.name);
    }
}

fn cases() -> Vec<Case> {
    let mut v = vec![
        case(
            "conv(relu)-pool mse rank4",
            &[2, 2, 8, 8],
            vec![Conv(3, 3, 1, 1, A::Relu, true), Pool(2, None, 0)],
            Loss::Mse,
        ),
        case(
            "conv-pool-pool mse rank4",
            &[2, 2, 12, 12],
            vec![
                Conv(3, 3, 1, 1, A::None, true),
                Pool(2, None, 0),
                Pool(2, None, 0),
            ],
            Loss::Mse,
        ),
        case(
            "conv-flatten-lin mse",
            &[3, 2, 6, 6],
            vec![Conv(2, 3, 1, 1, A::None, true), Flat, Lin(5, A::None, true)],
            Loss::Mse,
        ),
        case(
            "conv(relu)-pool-flatten-lin(relu)-lin mse",
            &[3, 2, 8, 8],
            vec![
                Conv(4, 3, 1, 1, A::Relu, true),
                Pool(2, None, 0),
                Flat,
                Lin(7, A::Relu, true),
                Lin(3, A::None, true),
            ],
            Loss::Mse,
        ),
        case(
            "conv-pool-conv-pool-flatten-lin ce",
            &[4, 1, 12, 12],
            vec![
                Conv(3, 3, 1, 1, A::Relu, true),
                Pool(2, None, 0),
                Conv(4, 3, 0, 1, A::Relu, true),
                Pool(2, None, 0),
                Flat,
                Lin(6, A::None, true),
            ],
            Loss::Ce,
        ),
        // 境界条件。
        case(
            "no bias, width 1, final relu",
            &[2, 2, 6, 6],
            vec![
                Conv(2, 3, 1, 1, A::Relu, false),
                Pool(2, None, 0),
                Flat,
                Lin(1, A::Relu, false),
            ],
            Loss::Mse,
        ),
        case(
            "N=1",
            &[1, 2, 6, 6],
            vec![Conv(2, 3, 1, 1, A::None, true), Flat, Lin(4, A::None, true)],
            Loss::Mse,
        ),
        case(
            "pool output 1x1",
            &[2, 2, 4, 4],
            vec![
                Conv(2, 3, 1, 1, A::None, true),
                Pool(4, None, 0),
                Flat,
                Lin(3, A::None, true),
            ],
            Loss::Ce,
        ),
        case(
            "groups 2",
            &[2, 4, 6, 6],
            vec![
                Conv(4, 3, 1, 2, A::Relu, true),
                Pool(2, None, 0),
                Flat,
                Lin(3, A::None, true),
            ],
            Loss::Mse,
        ),
        case(
            "pool stride != kernel with padding",
            &[2, 2, 7, 7],
            vec![
                Conv(2, 3, 1, 1, A::None, true),
                Pool(3, Some(2), 1),
                Flat,
                Lin(3, A::None, true),
            ],
            Loss::Mse,
        ),
    ];
    let mut nan = case(
        "nan target",
        &[2, 2, 6, 6],
        vec![Conv(2, 3, 1, 1, A::None, true), Flat, Lin(3, A::None, true)],
        Loss::Mse,
    );
    nan.nan_y = true;
    v.push(nan);
    v
}

#[test]
fn eval_conv_pool_flatten_linear_chains_match_tape_bitwise() {
    for c in cases() {
        run_case(&c);
    }
}

// ---- 拒否（演算の発行前に型付きエラー）--------------------------------------------------------

struct Fixture {
    tape: Tape,
    store: DeviceParamStore,
}

/// leaves: 0 conv w `[3, 2, 3, 3]`、1 conv b `[3]`、2 lin w `[48, 4]`（3·4·4）、3 lin b `[4]`、
/// 4 lin w `[7, 4]`（k 不一致用）。
fn fixture() -> Fixture {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let ps = [
        tensor(1, &[3, 2, 3, 3]),
        tensor(2, &[3]),
        tensor(3, &[48, 4]),
        tensor(4, &[4]),
        tensor(5, &[7, 4]),
    ];
    let refs: Vec<&Tensor<f32>> = ps.iter().collect();
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    Fixture { tape, store }
}

#[test]
fn eval_rejects_unsupported_sequences_and_targets_without_side_effects() {
    let f = fixture();
    let (tape, store) = (&f.tape, &f.store);
    let leaves = store.snapshot_resident_params(tape).unwrap();
    let x = store
        .upload_resident_input(tape, &tensor(9, &[2, 2, 8, 8]))
        .unwrap();
    let y4 = store
        .upload_resident_input(tape, &tensor(8, &[2, 3, 8, 8]))
        .unwrap();
    let y2 = store
        .upload_resident_input(tape, &tensor(8, &[2, 4]))
        .unwrap();
    let conv = |act| ResidentChainLayer::Conv2d {
        weight: &leaves[0],
        bias: Some(&leaves[1]),
        params: conv_params([3, 3], [1, 1], 1),
        act,
    };
    let pool = || ResidentChainLayer::MaxPool2d {
        params: Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap(),
    };
    let flat = |a, b| ResidentChainLayer::Flatten {
        start_dim: a,
        end_dim: b,
    };
    let lin = |w: usize, act| ResidentChainLayer::Linear {
        weight: &leaves[w],
        bias: None,
        act,
    };
    let mse = ResidentChainLoss::Mse;
    let want = ResidentEvalWant::default();
    let before = snapshot_params_to_host(store, tape).unwrap();
    let run = |layers: &[ResidentChainLayer<'_, '_>], y, loss, want| {
        evaluate_device_chain_layers(store, tape, &x, y, layers, loss, want)
    };

    // Unsupported。
    let unsupported: Vec<(&str, Vec<ResidentChainLayer<'_, '_>>)> = vec![
        ("flatten first", vec![flat(1, 3), lin(2, A::None)]),
        ("pool only", vec![pool()]),
        ("pool first", vec![pool(), lin(2, A::None)]),
        (
            "conv->lin without flatten",
            vec![conv(A::None), lin(2, A::None)],
        ),
        ("ends with flatten", vec![conv(A::None), flat(1, 3)]),
        (
            "double flatten",
            vec![conv(A::None), flat(1, 3), flat(1, 3), lin(2, A::None)],
        ),
        ("flatten -> pool", vec![conv(A::None), flat(1, 3), pool()]),
        (
            "flatten dims",
            vec![conv(A::None), flat(0, 3), lin(2, A::None)],
        ),
        (
            "sigmoid after flatten",
            vec![conv(A::None), flat(1, 3), lin(2, A::Sigmoid)],
        ),
    ];
    for (name, layers) in &unsupported {
        let r = run(layers, &y2, mse, want);
        assert!(
            matches!(r, Err(BackendError::Unsupported(_))),
            "{name}: {r:?}"
        );
    }
    // ShapeMismatch: Linear の k と F の不一致、y の shape 違い。
    let k_bad = [conv(A::None), pool(), flat(1, 3), lin(4, A::None)];
    let r = run(&k_bad, &y2, mse, want);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    let ok = [conv(A::None), pool(), flat(1, 3), lin(2, A::None)];
    let y_bad = store
        .upload_resident_input(tape, &tensor(8, &[2, 5]))
        .unwrap();
    let r = run(&ok, &y_bad, mse, want);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    // InvalidArgument: rank 4 の出力に対する CE・classes。
    let rank4 = [conv(A::None), pool()];
    let r = run(&rank4, &y4, ResidentChainLoss::CrossEntropyMean, want);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let r = run(
        &rank4,
        &y4,
        mse,
        ResidentEvalWant {
            classes: true,
            logits: false,
        },
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // InvalidArgument: CE に生の f32 目標・クラス数違いのハンドル・MSE にクラス目標ハンドル。
    let big = ok_lin4(&leaves);
    let y_raw = store.upload_resident_input(tape, &tensor(8, &[2])).unwrap();
    let r = run(&big, &y_raw, ResidentChainLoss::CrossEntropyMean, want);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let t = class_targets(3, 2, 7);
    let wrong_classes = upload_class_targets(store, tape, &t, 7, 2).unwrap();
    let r = run(
        &big,
        &wrong_classes,
        ResidentChainLoss::CrossEntropyMean,
        want,
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let r = run(&big, &wrong_classes, mse, want);
    assert!(
        matches!(
            r,
            Err(BackendError::InvalidArgument(_) | BackendError::ShapeMismatch(_))
        ),
        "{r:?}"
    );
    // 副作用なし: params が bit 不変で、拒否の後も正常な列が評価できる（poison されていない）。
    let after = snapshot_params_to_host(store, tape).unwrap();
    for (a, b) in before.iter().zip(&after) {
        bits_eq(a, b, "params unchanged after rejections");
    }
    let r = run(&ok_lin4(&leaves), &y2, mse, want);
    assert!(r.is_ok(), "{r:?}");
}

/// `[conv, pool, flatten, lin(w2)]`。
fn ok_lin4<'a, 't>(leaves: &'a [ResidentLeaf<'t>]) -> Vec<ResidentChainLayer<'a, 't>> {
    vec![
        ResidentChainLayer::Conv2d {
            weight: &leaves[0],
            bias: Some(&leaves[1]),
            params: conv_params([3, 3], [1, 1], 1),
            act: A::None,
        },
        ResidentChainLayer::MaxPool2d {
            params: Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap(),
        },
        ResidentChainLayer::Flatten {
            start_dim: 1,
            end_dim: 3,
        },
        ResidentChainLayer::Linear {
            weight: &leaves[2],
            bias: Some(&leaves[3]),
            act: A::None,
        },
    ]
}
