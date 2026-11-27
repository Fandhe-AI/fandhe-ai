//! `CpuBackendOps::multihead_attention_forward_device_tracked` と、常駐チェーンの MultiheadAttention
//! forward（`evaluate_device_chain_layers`）の受け入れ基準対応テスト
//! （イシュー #4389。決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§17）。
//!
//! # 判定
//! 比較先は同じ CPU の Tape 経路（`MultiheadAttentionVars::forward`。Sequential の Tape 経路と同じ関数）。
//! 参照経路はこのテストの中だけで組み、チェーンの部品を一切共有しない独立経路である。数式が同一のため
//! REQ-2 統一複合判定ではなく `to_bits()` の bit 完全一致で比べる（NaN はクラス一致）。tolerance・
//! `RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD` は変えない。
//!
//! # 置き場
//! facade の `src/` にテストを置くと `api_surface` の承認済みファイル一覧を広げることになるため、
//! `src/` を走査しない本ファイル（backend-cpu の統合テスト）に置く。

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_autodiff::optim::DeviceParamStore;
use fandhe_ai_autodiff::optim::resident_train_chain::{
    ResidentChainLayer, ResidentChainLoss, ResidentEvalWant, evaluate_device_chain_layers,
};
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, MhaForwardDeviceParams, Tensor,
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
        let same = if x.is_nan() || y.is_nan() {
            x.is_nan() && y.is_nan()
        } else {
            x.to_bits() == y.to_bits()
        };
        assert!(same, "{ctx}: index {i}: {x} vs {y}");
    }
}

/// 1 層ぶんのパラメータ（q・k・v・out の weight と、あれば bias）。
struct LayerParams {
    w: [Tensor<f32>; 4],
    b: Option<[Tensor<f32>; 4]>,
}

fn layer_params(seed: u64, e: usize, bias: bool) -> LayerParams {
    LayerParams {
        w: std::array::from_fn(|i| tensor(seed + i as u64, &[e, e])),
        b: bias.then(|| std::array::from_fn(|i| tensor(seed + 50 + i as u64, &[e]))),
    }
}

/// Tape 参照: `MultiheadAttentionVars::forward`（self-attention）を 1 層ぶん通す。
fn tape_mha(x: &Tensor<f32>, p: &LayerParams, h: usize) -> Tensor<f32> {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let lv = |i: usize| LinearVars {
        weight: tape.var(&p.w[i]),
        bias: p.b.as_ref().map(|b| tape.var(&b[i])),
    };
    let mha = MultiheadAttentionVars::new(h, lv(0), lv(1), lv(2), lv(3)).unwrap();
    let xv = tape.var_no_grad(x);
    mha.forward(&xv, &xv, &xv, None, false).unwrap().to_tensor()
}

fn dev(mem: &CpuMemory, t: &Tensor<f32>) -> DeviceBuffer<f32> {
    mem.upload(t).unwrap()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

/// 部品を直接呼ぶ。`p` の buffers は呼び出し側が保持する。
fn call_part(
    x: &DeviceBuffer<f32>,
    ws: &[DeviceBuffer<f32>],
    bs: Option<&[DeviceBuffer<f32>]>,
    h: usize,
) -> Result<DeviceBuffer<f32>, BackendError> {
    let b = |i: usize| bs.map(|b| view(&b[i]));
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
    CpuBackendOps::new().multihead_attention_forward_device_tracked(
        x,
        &params,
        &DispatchFailureCell::new(),
    )
}

fn part_forward(x: &Tensor<f32>, p: &LayerParams, h: usize) -> Tensor<f32> {
    let mem = CpuMemory::new();
    let xd = dev(&mem, x);
    let ws: Vec<_> = p.w.iter().map(|t| dev(&mem, t)).collect();
    let bs: Option<Vec<_>> =
        p.b.as_ref()
            .map(|b| b.iter().map(|t| dev(&mem, t)).collect());
    let out = call_part(&xd, &ws, bs.as_deref(), h).unwrap();
    mem.download(&out).unwrap()
}

#[rustfmt::skip]
const CASES: &[(usize, usize, usize, usize)] = &[
    (2, 5, 8, 2), (1, 1, 4, 1), (3, 7, 12, 3), (2, 4, 6, 6), (2, 9, 16, 1), (4, 16, 32, 4),
];

#[test]
fn part_matches_tape_bitwise() {
    for &(b, l, e, h) in CASES {
        for bias in [true, false] {
            let x = tensor(7 + l as u64, &[b, l, e]);
            let p = layer_params(100 + e as u64, e, bias);
            let got = part_forward(&x, &p, h);
            let want = tape_mha(&x, &p, h);
            bits_eq(&got, &want, &format!("B{b} L{l} E{e} H{h} bias={bias}"));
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
    for bias in [true, false] {
        let p = layer_params(500, e, bias);
        bits_eq(
            &part_forward(&x, &p, h),
            &tape_mha(&x, &p, h),
            &format!("special bias={bias}"),
        );
    }
}

#[test]
fn part_rejects_bad_inputs_with_typed_errors() {
    let mem = CpuMemory::new();
    let (b, l, e, h) = (2, 3, 8, 2);
    let p = layer_params(1, e, true);
    let xd = dev(&mem, &tensor(2, &[b, l, e]));
    let ws: Vec<_> = p.w.iter().map(|t| dev(&mem, t)).collect();
    let bs: Vec<_> = p.b.as_ref().unwrap().iter().map(|t| dev(&mem, t)).collect();
    assert!(call_part(&xd, &ws, Some(&bs), h).is_ok());

    // rank が 3 でない。
    let x2 = dev(&mem, &tensor(2, &[b * l, e]));
    assert!(matches!(
        call_part(&x2, &ws, Some(&bs), h),
        Err(BackendError::ShapeMismatch(_))
    ));
    // E の不一致（入力 E=6 に対して weight は [8, 8]）。
    let x6 = dev(&mem, &tensor(2, &[b, l, 6]));
    assert!(matches!(
        call_part(&x6, &ws, Some(&bs), 2),
        Err(BackendError::ShapeMismatch(_))
    ));
    // weight が [E, E] でない。
    let mut bad_ws: Vec<_> = p.w.iter().map(|t| dev(&mem, t)).collect();
    bad_ws[2] = dev(&mem, &tensor(3, &[e, e + 1]));
    assert!(matches!(
        call_part(&xd, &bad_ws, Some(&bs), h),
        Err(BackendError::ShapeMismatch(_))
    ));
    // bias の形状。
    let mut bad_bs: Vec<_> = p.b.as_ref().unwrap().iter().map(|t| dev(&mem, t)).collect();
    bad_bs[1] = dev(&mem, &tensor(3, &[e + 1]));
    assert!(matches!(
        call_part(&xd, &ws, Some(&bad_bs), h),
        Err(BackendError::ShapeMismatch(_))
    ));
    // bias の混在（q だけ無し）。
    let params = MhaForwardDeviceParams {
        q_weight: view(&ws[0]),
        q_bias: None,
        k_weight: view(&ws[1]),
        k_bias: Some(view(&bs[1])),
        v_weight: view(&ws[2]),
        v_bias: Some(view(&bs[2])),
        out_weight: view(&ws[3]),
        out_bias: Some(view(&bs[3])),
        num_heads: h,
    };
    let r = CpuBackendOps::new().multihead_attention_forward_device_tracked(
        &xd,
        &params,
        &DispatchFailureCell::new(),
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // E % H != 0・H == 0。
    for bad_h in [3usize, 0] {
        assert!(matches!(
            call_part(&xd, &ws, Some(&bs), bad_h),
            Err(BackendError::InvalidArgument(_))
        ));
    }
    // 空の B・L。
    for shape in [[0usize, l, e], [b, 0, e]] {
        let xe = dev(&mem, &Tensor::new(vec![], &shape).unwrap());
        assert!(matches!(
            call_part(&xe, &ws, Some(&bs), h),
            Err(BackendError::Unsupported(_))
        ));
    }
}

/// 1 層ぶんのチェーンの比較（loss と logits を bit で）。`layers_cfg[i]` = (bias の有無, head 数)。
fn compare_chain(b: usize, l: usize, e: usize, layers_cfg: &[(bool, usize)]) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let x = tensor(1, &[b, l, e]);
    let y = tensor(9, &[b, l, e]);
    let params_per_layer: Vec<LayerParams> = layers_cfg
        .iter()
        .enumerate()
        .map(|(i, (bias, _))| layer_params(1000 + 100 * i as u64, e, *bias))
        .collect();

    // 参照: 同じ値から組んだ Tape の MHA を順に通し、mse_loss(Mean)。
    let ref_tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let mut cur = ref_tape.var_no_grad(&x);
    for (p, (_, h)) in params_per_layer.iter().zip(layers_cfg) {
        let lv = |i: usize| LinearVars {
            weight: ref_tape.var(&p.w[i]),
            bias: p.b.as_ref().map(|bb| ref_tape.var(&bb[i])),
        };
        let mha = MultiheadAttentionVars::new(*h, lv(0), lv(1), lv(2), lv(3)).unwrap();
        cur = mha.forward(&cur, &cur, &cur, None, false).unwrap();
    }
    let logits_ref = cur.to_tensor();
    let loss_ref = cur.mse_loss(&ref_tape.var_no_grad(&y)).unwrap().to_tensor();

    // チェーン側。パラメータは層ごとに [qw, (qb), kw, (kb), vw, (vb), ow, (ob)] の順。
    let mut flat: Vec<Tensor<f32>> = Vec::new();
    for p in &params_per_layer {
        for i in 0..4 {
            flat.push(p.w[i].clone());
            if let Some(bb) = &p.b {
                flat.push(bb[i].clone());
            }
        }
    }
    let refs: Vec<&Tensor<f32>> = flat.iter().collect();
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let x_res = store.upload_resident_input(&tape, &x).unwrap();
    let y_res = store.upload_resident_input(&tape, &y).unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let mut layers = Vec::new();
    let mut at = 0;
    for (bias, h) in layers_cfg {
        let per = if *bias { 2 } else { 1 };
        let w = |i: usize| &leaves[at + i * per];
        let bb = |i: usize| bias.then(|| &leaves[at + i * per + 1]);
        layers.push(ResidentChainLayer::MultiheadAttention {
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
    let (loss, classes, logits) = evaluate_device_chain_layers(
        &store,
        &tape,
        &x_res,
        &y_res,
        &layers,
        ResidentChainLoss::Mse,
        ResidentEvalWant {
            classes: false,
            logits: true,
        },
    )
    .unwrap();
    assert!(classes.is_none());
    bits_eq(&logits.unwrap(), &logits_ref, "logits");
    assert_eq!(
        loss.to_bits(),
        loss_ref.contiguous().as_slice().unwrap()[0].to_bits(),
        "loss"
    );
}

#[test]
fn chain_matches_tape_bitwise() {
    compare_chain(2, 5, 8, &[(true, 2)]);
    compare_chain(2, 5, 8, &[(false, 4)]);
    compare_chain(3, 6, 12, &[(true, 3), (true, 2)]);
    compare_chain(1, 4, 8, &[(false, 2), (true, 1)]);
    compare_chain(1, 1, 4, &[(true, 1)]);
}

#[test]
fn chain_rejects_before_any_op_with_typed_errors() {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let (b, l, e) = (2, 3, 8);
    let p = layer_params(1, e, true);
    let mut flat = Vec::new();
    for i in 0..4 {
        flat.push(p.w[i].clone());
        flat.push(p.b.as_ref().unwrap()[i].clone());
    }
    // 混在用の Linear（weight [8, 8]）。
    flat.push(tensor(77, &[e, e]));
    let refs: Vec<&Tensor<f32>> = flat.iter().collect();
    let store = DeviceParamStore::new(&tape, &refs).unwrap();
    let x = store
        .upload_resident_input(&tape, &tensor(1, &[b, l, e]))
        .unwrap();
    let y = store
        .upload_resident_input(&tape, &tensor(2, &[b, l, e]))
        .unwrap();
    let leaves = store.snapshot_resident_params(&tape).unwrap();
    let mha = |h: usize| ResidentChainLayer::MultiheadAttention {
        q_weight: &leaves[0],
        q_bias: Some(&leaves[1]),
        k_weight: &leaves[2],
        k_bias: Some(&leaves[3]),
        v_weight: &leaves[4],
        v_bias: Some(&leaves[5]),
        out_weight: &leaves[6],
        out_bias: Some(&leaves[7]),
        num_heads: h,
    };
    let run = |layers: &[ResidentChainLayer<'_, '_>], y: &_, loss, classes: bool| {
        evaluate_device_chain_layers(
            &store,
            &tape,
            &x,
            y,
            layers,
            loss,
            ResidentEvalWant {
                classes,
                logits: false,
            },
        )
    };
    assert!(run(&[mha(2)], &y, ResidentChainLoss::Mse, false).is_ok());
    // CE・予測クラス。
    let r = run(&[mha(2)], &y, ResidentChainLoss::CrossEntropyMean, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    let r = run(&[mha(2)], &y, ResidentChainLoss::Mse, true);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // Linear との混在（#4492 で dense_seq_eval が受理する。MHA → Linear は rank 3 を行空間へ付け替えて通り、
    // 先頭 Linear に rank 3 の x を渡すのは学習側と同じく `x must be rank 2` の InvalidArgument）。
    let lin = ResidentChainLayer::Linear {
        weight: &leaves[8],
        bias: None,
        act: fandhe_ai_tensor_core::Activation::None,
    };
    let r = run(&[mha(2), lin.clone()], &y, ResidentChainLoss::Mse, false);
    assert!(r.is_ok(), "{r:?}");
    let r = run(&[lin, mha(2)], &y, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // E % H != 0。
    let r = run(&[mha(3)], &y, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // y の形状の不一致。
    let y_bad = store
        .upload_resident_input(&tape, &tensor(3, &[b, l + 1, e]))
        .unwrap();
    let r = run(&[mha(2)], &y_bad, ResidentChainLoss::Mse, false);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
}
