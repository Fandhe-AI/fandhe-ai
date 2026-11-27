//! `CpuBackendOps::multihead_attention_backward_device_tracked` と、常駐学習チェーンの
//! MultiheadAttention ノード（`ResidentChainNode::MultiheadAttention`）の受け入れ基準対応テスト
//! （イシュー #4390。決定記録 `docs/compat-gpu-fit-entry-decision.md` §9・§10・§17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape 経路（`MultiheadAttentionVars::forward` を `mse_loss`〈mean〉まで繋ぎ
//! `DeviceParamStore::backward` で逆伝播したもの。`Sequential` の Tape 経路と同じ関数）。参照経路は
//! このテストの中だけで組み、チェーンの部品を一切共有しない独立経路である。数式が同一のため
//! REQ-2 統一複合判定ではなく `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。tolerance・
//! `RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD` は変えない。
//!
//! # 置き場
//! facade の `src/` にテストを置くと `api_surface` の承認済みファイル一覧を広げることになるため、
//! `src/` を走査しない本ファイル（backend-cpu の統合テスト）に置く。実機（CUDA・Metal・ROCm）の
//! 部品は実装しないので、実機依存のテスト（`#[ignore]`）はない。

#![allow(deprecated)]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLoss, ResidentChainNode, read_train_chain_grads, snapshot_params_to_host,
    train_step_device_chain_nodes_with_loss,
};
use fandhe_ai_autodiff::optim::{DeviceParamStore, SgdConfig};
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, MhaBackwardGradOffsets, MhaForwardDeviceParams,
    Tensor,
};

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

fn slice_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(*x, *y), "{ctx}: index {i}: {x} vs {y}");
    }
}

/// 1 層ぶんのパラメータ（q・k・v・out の weight と、あれば bias）。
#[derive(Clone)]
struct LayerParams {
    w: [Tensor<f32>; 4],
    b: Option<[Tensor<f32>; 4]>,
}

fn layer_params(seed: u64, e: usize, bias: bool) -> LayerParams {
    // 学習テストが発散して NaN 同士の比較（クラス一致）に潜らないよう、weight は小さめにする。
    let small = |t: Tensor<f32>| {
        let d: Vec<f32> = t
            .contiguous()
            .as_slice()
            .unwrap()
            .iter()
            .map(|v| v / (e as f32).sqrt())
            .collect();
        Tensor::new(d, t.shape()).unwrap()
    };
    LayerParams {
        w: std::array::from_fn(|i| small(tensor(seed + i as u64, &[e, e]))),
        b: bias.then(|| std::array::from_fn(|i| small(tensor(seed + 50 + i as u64, &[e])))),
    }
}

/// 層ごとに `[qw, (qb), kw, (kb), vw, (vb), ow, (ob)]` の順に並べたパラメータ列。
fn flatten(layers: &[LayerParams]) -> Vec<Tensor<f32>> {
    let mut flat = Vec::new();
    for p in layers {
        for i in 0..4 {
            flat.push(p.w[i].clone());
            if let Some(bb) = &p.b {
                flat.push(bb[i].clone());
            }
        }
    }
    flat
}

/// Tape 参照の結果（step ごとの loss・全パラメータ勾配〈`flatten` と同じ順〉・更新後パラメータ）。
struct TapeRun {
    losses: Vec<f32>,
    grads: Vec<Vec<f32>>,
    params: Vec<Tensor<f32>>,
}

/// Tape 参照: `MultiheadAttentionVars::forward` を層数ぶん通し、`mse_loss`（mean）→
/// `DeviceParamStore::backward` → `step`（SGD）を `steps` 回繰り返す。
fn tape_run(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    layers: &[LayerParams],
    heads: &[usize],
    sgd: &SgdConfig,
    steps: usize,
) -> TapeRun {
    let tape0 = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let flat = flatten(layers);
    let refs: Vec<&Tensor<f32>> = flat.iter().collect();
    let mut store = DeviceParamStore::new(&tape0, &refs).unwrap();
    let mut run = TapeRun {
        losses: Vec::new(),
        grads: Vec::new(),
        params: Vec::new(),
    };
    for _ in 0..steps {
        let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
        let leaves = store.register_resident_leaves(&tape).unwrap();
        let xv = tape.var_no_grad(x);
        let yv = tape.var_no_grad(y);
        let mut cur = xv;
        let mut at = 0;
        for (p, &h) in layers.iter().zip(heads) {
            let per = if p.b.is_some() { 2 } else { 1 };
            let lv = |i: usize| LinearVars {
                weight: leaves[at + i * per],
                bias: p.b.as_ref().map(|_| leaves[at + i * per + 1]),
            };
            let mha = MultiheadAttentionVars::new(h, lv(0), lv(1), lv(2), lv(3)).unwrap();
            cur = mha.forward(&cur, &cur, &cur, None, false).unwrap();
            at += 4 * per;
        }
        let loss = cur.mse_loss(&yv).unwrap();
        run.losses
            .push(loss.to_tensor().contiguous().as_slice().unwrap()[0]);
        let grads = store.backward(&tape, &loss).unwrap();
        run.grads = leaves
            .iter()
            .map(|leaf| {
                grads
                    .get(leaf)
                    .unwrap()
                    .expect("パラメータの勾配がある")
                    .contiguous()
                    .as_slice()
                    .unwrap()
                    .to_vec()
            })
            .collect();
        store.step(&tape, &grads, sgd).unwrap();
    }
    run.params = snapshot_params_to_host(&store, &tape0).unwrap();
    run
}

fn dev(mem: &CpuMemory, t: &Tensor<f32>) -> DeviceBuffer<f32> {
    mem.upload(t).unwrap()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

#[rustfmt::skip]
const CASES: &[(usize, usize, usize, usize)] = &[
    (2, 5, 8, 2), (1, 1, 4, 1), (3, 7, 12, 3), (2, 4, 6, 6), (2, 9, 16, 1), (4, 16, 32, 4),
];

/// 部品が参照 Tape の勾配と一致することを確かめるための 1 回分。
/// 戻り値は `(dx, 勾配バッファ全体)`。勾配バッファは `[qw, qb, kw, kb, vw, vb, ow, ob]` を連結した並び
/// （bias なしなら weight だけ）で、offset は `grad_offsets` が決める。
struct PartOut {
    dx: Tensor<f32>,
    grads: Vec<f32>,
}

fn grad_offsets(e: usize, bias: bool) -> (MhaBackwardGradOffsets, usize) {
    let ee = e * e;
    if bias {
        // [qw qb kw kb vw vb ow ob]
        let o = |i: usize| i * (ee + e);
        (
            MhaBackwardGradOffsets {
                q_weight: o(0),
                q_bias: Some(o(0) + ee),
                k_weight: o(1),
                k_bias: Some(o(1) + ee),
                v_weight: o(2),
                v_bias: Some(o(2) + ee),
                out_weight: o(3),
                out_bias: Some(o(3) + ee),
            },
            4 * (ee + e),
        )
    } else {
        (
            MhaBackwardGradOffsets {
                q_weight: 0,
                q_bias: None,
                k_weight: ee,
                k_bias: None,
                v_weight: 2 * ee,
                v_bias: None,
                out_weight: 3 * ee,
                out_bias: None,
            },
            4 * ee,
        )
    }
}

fn part_backward(
    x: &Tensor<f32>,
    g: &Tensor<f32>,
    p: &LayerParams,
    h: usize,
) -> Result<PartOut, BackendError> {
    let mem = CpuMemory::new();
    let e = x.shape()[2];
    let xd = dev(&mem, x);
    let gd = dev(&mem, g);
    let ws: Vec<_> = p.w.iter().map(|t| dev(&mem, t)).collect();
    let bs: Option<Vec<_>> =
        p.b.as_ref()
            .map(|b| b.iter().map(|t| dev(&mem, t)).collect());
    let b = |i: usize| bs.as_ref().map(|b| view(&b[i]));
    let params = MhaForwardDeviceParams {
        q_weight: view(&ws[0]),
        q_bias: b(0),
        k_weight: view(&ws[1]),
        k_bias: b(1),
        v_weight: view(&ws[2]),
        v_bias: b(2),
        out_weight: view(&ws[3]),
        out_bias: b(3),
        num_heads: h,
    };
    let (offsets, total) = grad_offsets(e, p.b.is_some());
    let mut grads = mem.alloc_zeroed(&[total]).unwrap();
    let dx = CpuBackendOps::new().multihead_attention_backward_device_tracked(
        &xd,
        &gd,
        &params,
        &mut grads,
        &offsets,
        &DispatchFailureCell::new(),
    )?;
    Ok(PartOut {
        dx: mem.download(&dx).unwrap(),
        grads: mem
            .download(&grads)
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .to_vec(),
    })
}

/// Tape 参照: 1 層の MHA に上流勾配 `g` を流したときの `(dx, 8 本のパラメータ勾配を連結した並び)`。
/// 上流勾配を直接注入するため、`out * g` の和ではなく `mse_loss` を使い、`g` はその dPred から逆算した
/// 目標 `target = out - g * n / 2` で作る代わりに、部品へ渡す `g` を Tape の dPred（`2/n · (out − target)`）
/// そのものにして比べる。
fn tape_part(
    x: &Tensor<f32>,
    target: &Tensor<f32>,
    p: &LayerParams,
    h: usize,
) -> (Tensor<f32>, Tensor<f32>, Vec<f32>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let ws: Vec<_> = p.w.iter().map(|t| tape.var(t)).collect();
    let bs: Option<Vec<_>> =
        p.b.as_ref()
            .map(|b| b.iter().map(|t| tape.var(t)).collect());
    let lv = |i: usize| LinearVars {
        weight: ws[i],
        bias: bs.as_ref().map(|b| b[i]),
    };
    let mha = MultiheadAttentionVars::new(h, lv(0), lv(1), lv(2), lv(3)).unwrap();
    let xv = tape.var(x);
    let out = mha.forward(&xv, &xv, &xv, None, false).unwrap();
    let out_t = out.to_tensor();
    let loss = out.mse_loss(&tape.var_no_grad(target)).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads.get(&xv).unwrap().unwrap().clone();
    let mut flat = Vec::new();
    for i in 0..4 {
        flat.extend_from_slice(
            grads
                .get(&ws[i])
                .unwrap()
                .unwrap()
                .contiguous()
                .as_slice()
                .unwrap(),
        );
        if let Some(b) = &bs {
            flat.extend_from_slice(
                grads
                    .get(&b[i])
                    .unwrap()
                    .unwrap()
                    .contiguous()
                    .as_slice()
                    .unwrap(),
            );
        }
    }
    (out_t, dx, flat)
}

/// MSE（mean）の dPred（`scale · (pred − target)`。`scale = 2/n`）。チェーンと同じ部品で作る。
fn dpred(pred: &Tensor<f32>, target: &Tensor<f32>) -> Tensor<f32> {
    let mem = CpuMemory::new();
    let n: usize = pred.shape().iter().product();
    let scale = 1.0f32 * 2.0 / n as f32;
    let d = CpuBackendOps::new()
        .mse_loss_backward_device_tracked(
            &dev(&mem, pred),
            &dev(&mem, target),
            scale,
            &DispatchFailureCell::new(),
        )
        .unwrap();
    mem.download(&d).unwrap()
}

fn check_part(x: &Tensor<f32>, target: &Tensor<f32>, p: &LayerParams, h: usize, ctx: &str) {
    let (out, dx_ref, grads_ref) = tape_part(x, target, p, h);
    let g = dpred(&out, target);
    let got = part_backward(x, &g, p, h).unwrap();
    bits_eq(&got.dx, &dx_ref, &format!("{ctx}: dx"));
    slice_bits_eq(&got.grads, &grads_ref, &format!("{ctx}: grads"));
}

#[test]
fn part_matches_tape_bitwise() {
    for &(b, l, e, h) in CASES {
        for bias in [true, false] {
            let x = tensor(7 + l as u64, &[b, l, e]);
            let target = tensor(11 + e as u64, &[b, l, e]);
            let p = layer_params(100 + e as u64, e, bias);
            check_part(
                &x,
                &target,
                &p,
                h,
                &format!("B{b} L{l} E{e} H{h} bias={bias}"),
            );
        }
    }
}

#[test]
fn part_special_values_match_tape() {
    let (b, l, e, h) = (2, 5, 8, 2);
    let mut xs = rand_vec(3, b * l * e);
    xs[0] = f32::NAN;
    xs[3] = f32::INFINITY;
    xs[9] = f32::NEG_INFINITY;
    xs[11] = 0.0;
    xs[12] = -0.0;
    xs[13] = f32::MIN_POSITIVE / 4.0; // 非正規化数
    xs[20] = 3.0e18; // scores が overflow する大きさ
    xs[25] = -2.5e5; // softmax の max シフト
    let x = Tensor::new(xs, &[b, l, e]).unwrap();
    let target = tensor(5, &[b, l, e]);
    for bias in [true, false] {
        let p = layer_params(500, e, bias);
        check_part(&x, &target, &p, h, &format!("special bias={bias}"));
    }
    // 有限だが大きい値（softmax・勾配の f64 縮約の境界）と非正規化数だけの入力。
    let big: Vec<f32> = (0..b * l * e)
        .map(|i| {
            if i % 7 == 0 {
                1.0e19
            } else {
                -3.0 + i as f32 * 0.01
            }
        })
        .collect();
    let x = Tensor::new(big, &[b, l, e]).unwrap();
    check_part(&x, &target, &layer_params(600, e, true), h, "large");
    let tiny: Vec<f32> = (0..b * l * e)
        .map(|i| f32::MIN_POSITIVE / (1 + i % 5) as f32)
        .collect();
    let x = Tensor::new(tiny, &[b, l, e]).unwrap();
    check_part(&x, &target, &layer_params(700, e, true), h, "denormal");
}

#[test]
fn part_rejects_bad_inputs_without_writing() {
    let mem = CpuMemory::new();
    let (b, l, e, h) = (2, 3, 8, 2);
    let p = layer_params(1, e, true);
    let x = tensor(2, &[b, l, e]);
    let g = tensor(3, &[b, l, e]);
    assert!(part_backward(&x, &g, &p, h).is_ok());

    let xd = dev(&mem, &x);
    let gd = dev(&mem, &g);
    let ws: Vec<_> = p.w.iter().map(|t| dev(&mem, t)).collect();
    let bs: Vec<_> = p.b.as_ref().unwrap().iter().map(|t| dev(&mem, t)).collect();
    let params = |num_heads: usize, with_q_bias: bool| MhaForwardDeviceParams {
        q_weight: view(&ws[0]),
        q_bias: with_q_bias.then(|| view(&bs[0])),
        k_weight: view(&ws[1]),
        k_bias: Some(view(&bs[1])),
        v_weight: view(&ws[2]),
        v_bias: Some(view(&bs[2])),
        out_weight: view(&ws[3]),
        out_bias: Some(view(&bs[3])),
        num_heads,
    };
    let (good, total) = grad_offsets(e, true);
    let sentinel = vec![7.0f32; total];
    let run = |p: &MhaForwardDeviceParams<'_>,
               up: &DeviceBuffer<f32>,
               offsets: &MhaBackwardGradOffsets,
               len: usize| {
        let mut grads = mem
            .upload(&Tensor::new(vec![7.0f32; len], &[len]).unwrap())
            .unwrap();
        let r = CpuBackendOps::new().multihead_attention_backward_device_tracked(
            &xd,
            up,
            p,
            &mut grads,
            offsets,
            &DispatchFailureCell::new(),
        );
        let after = mem
            .download(&grads)
            .unwrap()
            .contiguous()
            .as_slice()
            .unwrap()
            .to_vec();
        (r, after)
    };
    let untouched = |after: &[f32], len: usize| {
        assert_eq!(
            after,
            &sentinel[..len.min(sentinel.len())].to_vec()[..],
            "勾配バッファは未変更"
        );
    };

    // upstream の形状。
    let g_bad = dev(&mem, &tensor(3, &[b, l + 1, e]));
    let (r, after) = run(&params(h, true), &g_bad, &good, total);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    untouched(&after, total);
    // E % H != 0・H == 0。
    for bad_h in [3usize, 0] {
        let (r, after) = run(&params(bad_h, true), &gd, &good, total);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        untouched(&after, total);
    }
    // params の bias の混在（q だけ無し）。
    let (r, after) = run(&params(h, false), &gd, &good, total);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total);
    // offset の bias の有無が params と食い違う。
    let mut no_b = good;
    no_b.q_bias = None;
    let (r, after) = run(&params(h, true), &gd, &no_b, total);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total);
    // offset の範囲外（末尾の 1 要素あふれ）・usize overflow。
    let mut oob = good;
    oob.out_bias = Some(total - e + 1);
    let (r, after) = run(&params(h, true), &gd, &oob, total);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total);
    let mut ovf = good;
    ovf.k_weight = usize::MAX - 3;
    let (r, after) = run(&params(h, true), &gd, &ovf, total);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total);
    // 区間の重なり。
    let mut overlap = good;
    overlap.v_bias = good.q_bias;
    let (r, after) = run(&params(h, true), &gd, &overlap, total);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total);
    // 勾配バッファが短い。
    let (r, after) = run(&params(h, true), &gd, &good, total - 1);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    untouched(&after, total - 1);
    // 空の B・L は割り当て経路へ委ねる（Unsupported）。
    for shape in [[0usize, l, e], [b, 0, e]] {
        let xe = dev(&mem, &Tensor::new(vec![], &shape).unwrap());
        let ge = dev(&mem, &Tensor::new(vec![], &shape).unwrap());
        let mut grads = mem.alloc_zeroed(&[total]).unwrap();
        let r = CpuBackendOps::new().multihead_attention_backward_device_tracked(
            &xe,
            &ge,
            &params(h, true),
            &mut grads,
            &good,
            &DispatchFailureCell::new(),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    }
}

// ---- 学習チェーン（ResidentChainNode::MultiheadAttention） ----

/// チェーン側: `train_step_device_chain_nodes_with_loss` を `steps` 回回し、Tape 参照と bit で比べる。
fn compare_chain(
    ctx: &str,
    (b, l, e): (usize, usize, usize),
    layers_cfg: &[(bool, usize)],
    sgd: &SgdConfig,
    steps: usize,
) {
    let x = tensor(1, &[b, l, e]);
    let y = tensor(9, &[b, l, e]);
    let layers: Vec<LayerParams> = layers_cfg
        .iter()
        .enumerate()
        .map(|(i, (bias, _))| layer_params(1000 + 100 * i as u64, e, *bias))
        .collect();
    let heads: Vec<usize> = layers_cfg.iter().map(|(_, h)| *h).collect();
    let want = tape_run(&x, &y, &layers, &heads, sgd, steps);

    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let flat = flatten(&layers);
    let refs: Vec<&Tensor<f32>> = flat.iter().collect();
    let mut store = DeviceParamStore::new(&tape, &refs).unwrap();
    let x_res = store.upload_resident_input(&tape, &x).unwrap();
    let y_res = store.upload_resident_input(&tape, &y).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let mut nodes = Vec::new();
    let mut at = 0;
    for (bias, h) in layers_cfg {
        let per = if *bias { 2 } else { 1 };
        let w = |i: usize| &leaves[at + i * per];
        let bb = |i: usize| bias.then(|| &leaves[at + i * per + 1]);
        nodes.push(ResidentChainNode::MultiheadAttention {
            q_weight: w(0),
            q_bias: bb(0),
            k_weight: w(1),
            k_bias: bb(1),
            v_weight: w(2),
            v_bias: bb(2),
            out_weight: w(3),
            out_bias: bb(3),
            num_heads: *h,
        });
        at += 4 * per;
    }
    let mut losses = Vec::new();
    for step in 0..steps {
        let loss = train_step_device_chain_nodes_with_loss(
            &mut store,
            &tape,
            &x_res,
            &y_res,
            &nodes,
            sgd,
            ResidentChainLoss::Mse,
        )
        .unwrap();
        losses.push(store.read_train_step_loss(&tape, &loss).unwrap());
        if step + 1 == steps {
            // 最後の step の勾配（更新に使われたもの）。パラメータごとのテンソルで返る。
            let g = read_train_chain_grads(&store, &tape)
                .unwrap()
                .expect("成功した step の直後は勾配が読める");
            assert_eq!(g.len(), flat.len(), "{ctx}: grad count");
            for (i, t) in g.iter().enumerate() {
                slice_bits_eq(
                    t.contiguous().as_slice().unwrap(),
                    &want.grads[i],
                    &format!("{ctx}: grad[{i}]"),
                );
            }
        }
    }
    for (i, (a, w)) in losses.iter().zip(&want.losses).enumerate() {
        assert!(same_bits(*a, *w), "{ctx}: loss[{i}] {a} vs {w}");
        // 発散して NaN 同士の比較（クラス一致）に潜っていないこと。
        assert!(w.is_finite(), "{ctx}: reference loss[{i}] diverged: {w}");
    }
    assert!(
        want.grads.iter().flatten().all(|v| v.is_finite()),
        "{ctx}: reference gradients diverged"
    );
    assert!(
        want.losses.last() < want.losses.first() || steps == 1,
        "{ctx}: loss did not decrease: {:?}",
        want.losses
    );
    let params = snapshot_params_to_host(&store, &tape).unwrap();
    for (i, (a, w)) in params.iter().zip(&want.params).enumerate() {
        bits_eq(a, w, &format!("{ctx}: param[{i}]"));
    }
}

fn plain_sgd() -> SgdConfig {
    SgdConfig::new(1e-3)
}

#[test]
fn chain_single_layer_matches_tape_bitwise() {
    for &(b, l, e, h) in CASES.iter().take(5) {
        for bias in [true, false] {
            compare_chain(
                &format!("B{b} L{l} E{e} H{h} bias={bias}"),
                (b, l, e),
                &[(bias, h)],
                &plain_sgd(),
                3,
            );
        }
    }
}

#[test]
fn chain_two_layers_fix_dx_accumulation_order() {
    // MHA → MHA: 第 2 層の dx（`((dv + dk) + dq)` の累積順）が第 1 層の勾配へ効く。
    compare_chain(
        "mha-mha",
        (3, 6, 12),
        &[(true, 3), (true, 2)],
        &plain_sgd(),
        3,
    );
    compare_chain(
        "mha-mha nobias",
        (1, 4, 8),
        &[(false, 2), (false, 1)],
        &plain_sgd(),
        3,
    );
    compare_chain(
        "mha-mha batch1 len1",
        (1, 1, 4),
        &[(true, 1), (true, 2)],
        &plain_sgd(),
        2,
    );
    // 累積順（`((dv + dk) + dq)`）が実際に効く大きさ。順を入れ替えると部品単体の dx が 1 ulp ずれる。
    compare_chain(
        "mha-mha large",
        (4, 16, 32),
        &[(true, 4), (true, 4)],
        &SgdConfig::new(1e-3),
        3,
    );
    compare_chain(
        "mha-mha x3",
        (2, 9, 16),
        &[(true, 2), (false, 1), (true, 4)],
        &plain_sgd(),
        3,
    );
}

#[test]
fn chain_sgd_momentum_variants_match_tape() {
    for (momentum, nesterov, dampening) in
        [(0.9f32, false, 0.0f32), (0.9, true, 0.0), (0.5, false, 0.1)]
    {
        let mut sgd = SgdConfig::new(2e-3)
            .with_momentum(momentum)
            .with_dampening(dampening)
            .with_weight_decay(0.001);
        if nesterov {
            sgd = sgd.with_nesterov(true);
        }
        compare_chain(
            &format!("momentum={momentum} nesterov={nesterov} dampening={dampening}"),
            (2, 5, 8),
            &[(true, 2)],
            &sgd,
            3,
        );
    }
}
