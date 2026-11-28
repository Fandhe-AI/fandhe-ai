//! `CudaBackendOps::multihead_attention_forward_device_tracked` の実機必須テスト（イシュー #4507。
//! 親 #4487。承認済み移設 CU-8。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §20）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test mha_forward_device_real_device -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # 判定
//! 比較先は同じ `CudaBackendOps` を使う Tape（`MultiheadAttentionVars::forward`）の値。チェーンの部品は
//! 共有しない（Tape は `gemm`・`add`・`mul`・`gemm_batched`・`softmax` の host 入力版を呼ぶ）。部品へは同じ
//! 入力・同じ重みを渡し、`to_bits()` の完全一致（NaN はクラス一致）で比べる。tolerance・baseline は変えない。
//! ローカル GPU での参考実行は「実機検証済み」とは扱わない（正式な記録は #4509。GB10 は未実測）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_autodiff::nn::{LinearVars, MultiheadAttentionVars};
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DispatchFailureCell, MhaForwardDeviceParams, Tensor,
};

fn ops() -> CudaBackendOps {
    CudaBackendOps::new(0)
}

fn dev(o: &CudaBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    o.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(o: &CudaBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    o.memory_ops()
        .unwrap()
        .download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn same(x: &f32, y: &f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

/// 不一致の数と最初の位置を返す。
fn mismatches(a: &[f32], b: &[f32]) -> (usize, Option<usize>) {
    assert_eq!(a.len(), b.len(), "len");
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if !same(x, y) {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n, first)
}

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    let (n, first) = mismatches(a, b);
    assert_eq!(n, 0, "{what}: {n} mismatches, first at {first:?}");
}

/// 決定的な擬似乱数列（xorshift。`[-0.5, 0.5)`）。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// 4 本の射影の重み（`[E, E]`）と bias（`[E]`）の生データ。
struct Weights {
    w: [Vec<f32>; 4],
    b: Option<[Vec<f32>; 4]>,
}

fn weights(e: usize, bias: bool, seed: u64) -> Weights {
    Weights {
        w: [0, 1, 2, 3].map(|i| fill(seed + i, e * e)),
        b: bias.then(|| [0, 1, 2, 3].map(|i| fill(seed + 10 + i, e))),
    }
}

/// 同一デバイスの Tape の forward 値（`MultiheadAttentionVars::forward`。self-attention）。
fn tape_forward(x: &[f32], wt: &Weights, b: usize, l: usize, e: usize, h: usize) -> Vec<f32> {
    let tape = Tape::new_with_ops(Box::new(ops()));
    let lin = |i: usize| LinearVars {
        weight: tape.var(&Tensor::new(wt.w[i].clone(), &[e, e]).unwrap()),
        bias: wt
            .b
            .as_ref()
            .map(|bs| tape.var(&Tensor::new(bs[i].clone(), &[e]).unwrap())),
    };
    let mha = MultiheadAttentionVars::new(h, lin(0), lin(1), lin(2), lin(3)).unwrap();
    let xv = tape.var(&Tensor::new(x.to_vec(), &[b, l, e]).unwrap());
    let y = mha.forward(&xv, &xv, &xv, None, false).unwrap();
    y.value().contiguous().as_slice().unwrap().to_vec()
}

/// 4 本の重み・bias を 1 本の連結バッファへ詰める（先頭に `pad` 要素の余白を置く。offset が 4 の倍数でない
/// ビューを作るため）。戻り値は連結バッファと、各重み・bias の offset。
fn packed(
    o: &CudaBackendOps,
    wt: &Weights,
    e: usize,
    pad: usize,
) -> (DeviceBuffer<f32>, [usize; 4], Option<[usize; 4]>) {
    let mut flat = vec![0.25f32; pad];
    let mut w_off = [0; 4];
    for (i, w) in wt.w.iter().enumerate() {
        w_off[i] = flat.len();
        flat.extend_from_slice(w);
    }
    let b_off = wt.b.as_ref().map(|bs| {
        let mut off = [0; 4];
        for (i, b) in bs.iter().enumerate() {
            off[i] = flat.len();
            flat.extend_from_slice(b);
        }
        off
    });
    let n = flat.len();
    let _ = e;
    (dev(o, &flat, &[n]), w_off, b_off)
}

fn params_of<'a>(
    buf: &'a DeviceBuffer<f32>,
    w_off: [usize; 4],
    b_off: Option<[usize; 4]>,
    shapes: &'a ([usize; 2], [usize; 1]),
    h: usize,
) -> MhaForwardDeviceParams<'a> {
    let w = |i: usize| DeviceBufferView::new(buf, w_off[i], &shapes.0).unwrap();
    let b = |i: usize| b_off.map(|o| DeviceBufferView::new(buf, o[i], &shapes.1).unwrap());
    MhaForwardDeviceParams {
        q_weight: w(0),
        q_bias: b(0),
        k_weight: w(1),
        k_bias: b(1),
        v_weight: w(2),
        v_bias: b(2),
        out_weight: w(3),
        out_bias: b(3),
        num_heads: h,
    }
}

/// 部品の出力（`prepare` → forward → download）。
fn device_forward(
    o: &CudaBackendOps,
    x: &[f32],
    wt: &Weights,
    (b, l, e, h): (usize, usize, usize, usize),
    pad: usize,
) -> Vec<f32> {
    let (buf, w_off, b_off) = packed(o, wt, e, pad);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    let xb = dev(o, x, &[b, l, e]);
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let token = DispatchFailureCell::new();
    let out = o
        .multihead_attention_forward_device_tracked(&xb, &params, &token)
        .unwrap();
    assert_eq!(out.shape(), &[b, l, e]);
    read(o, &out)
}

fn check_case(b: usize, l: usize, e: usize, h: usize, bias: bool, pad: usize, tricky: bool) {
    let o = ops();
    let mut x = fill(1 + (b * 31 + l * 7 + e) as u64, b * l * e);
    if tricky {
        // NaN・±inf・±0・非正規化数・大きな値。
        let n = x.len();
        x[0] = f32::NAN;
        if n > 3 {
            x[1] = f32::INFINITY;
            x[2] = -0.0;
            x[3] = 1e-40;
        }
        x[n - 1] = 3e19;
    }
    let wt = weights(e, bias, 100 + (e + h) as u64);
    let want = tape_forward(&x, &wt, b, l, e, h);
    let got = device_forward(&o, &x, &wt, (b, l, e, h), pad);
    assert_bits(
        &got,
        &want,
        &format!("(b={b},l={l},e={e},h={h},bias={bias},pad={pad})"),
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn matches_tape_bit_for_bit_over_shapes_and_bias() {
    for (b, l, e, h) in [
        (2, 5, 8, 2),
        (1, 1, 4, 1),
        (3, 7, 12, 3),
        (2, 4, 6, 6), // Dh = 1
        (2, 9, 16, 1),
        (4, 16, 32, 4),
        (2, 5, 10, 2), // E が 4 で割り切れない
        (1, 6, 9, 3),  // E・Dh とも奇数
    ] {
        for bias in [true, false] {
            check_case(b, l, e, h, bias, 0, false);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn matches_tape_with_unaligned_weight_and_bias_offsets() {
    // 連結バッファ内の offset が 4 の倍数でないビュー（pad = 1・3）。
    for pad in [1usize, 3] {
        check_case(2, 5, 8, 2, true, pad, false);
        check_case(2, 6, 12, 3, false, pad, false);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn matches_tape_with_special_values() {
    check_case(2, 5, 8, 2, true, 0, true);
    check_case(2, 4, 6, 3, false, 0, true);
}

#[test]
#[ignore = "requires a CUDA device"]
fn repeated_calls_with_changing_shapes_reuse_and_grow_the_workspace() {
    // 小 → 大（拡張）→ 小（短いバッチが先頭のビューを使う）を同じプロセス・同じストリームで繰り返す。
    for (b, l, e, h) in [
        (1, 3, 8, 2),
        (3, 9, 8, 2),
        (1, 3, 8, 2),
        (2, 5, 8, 2),
        (3, 9, 8, 2),
    ] {
        check_case(b, l, e, h, true, 0, false);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn comparison_is_sensitive_to_the_weights() {
    // 比較が空振りでないこと: 重みを 1 要素変えた Tape とは一致しない。
    let o = ops();
    let (b, l, e, h) = (2, 5, 8, 2);
    let x = fill(7, b * l * e);
    let wt = weights(e, true, 5);
    let mut other = weights(e, true, 5);
    other.w[2][3] += 0.125;
    let want = tape_forward(&x, &other, b, l, e, h);
    let got = device_forward(&o, &x, &wt, (b, l, e, h), 0);
    let (n, _) = mismatches(&got, &want);
    assert!(n > 0, "a perturbed weight must change the output");
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejects_unprepared_scale_without_changing_anything() {
    // Dh = 7 の `1/sqrt(7)` は本ファイルのほかのケースでは準備しない。
    let o = ops();
    let (b, l, e, h) = (1, 2, 14, 2);
    let wt = weights(e, true, 9);
    let (buf, w_off, b_off) = packed(&o, &wt, e, 0);
    let sh = ([e, e], [e]);
    let params = params_of(&buf, w_off, b_off, &sh, h);
    let xb = dev(&o, &fill(3, b * l * e), &[b, l, e]);
    let token = DispatchFailureCell::new();
    let r = o.multihead_attention_forward_device_tracked(&xb, &params, &token);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    // 準備したあとは通る。
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap(); // 冪等
    let out = o
        .multihead_attention_forward_device_tracked(&xb, &params, &token)
        .unwrap();
    assert_eq!(out.shape(), &[b, l, e]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejects_invalid_inputs_with_typed_errors() {
    let o = ops();
    let (b, l, e, h) = (2, 3, 8, 2);
    let wt = weights(e, true, 11);
    let (buf, w_off, b_off) = packed(&o, &wt, e, 0);
    let sh = ([e, e], [e]);
    o.prepare_multihead_attention_device(&[b, l, e], h).unwrap();
    let token = DispatchFailureCell::new();
    let x = dev(&o, &fill(1, b * l * e), &[b, l, e]);

    // rank 2 の入力。
    let x2 = dev(&o, &fill(1, b * l * e), &[b * l, e]);
    let p = params_of(&buf, w_off, b_off, &sh, h);
    let r = o.multihead_attention_forward_device_tracked(&x2, &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");

    // head 数が割り切れない・0。
    for bad_h in [0usize, 3] {
        let p = params_of(&buf, w_off, b_off, &sh, bad_h);
        let r = o.multihead_attention_forward_device_tracked(&x, &p, &token);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    // bias が混在。
    let mut p = params_of(&buf, w_off, b_off, &sh, h);
    p.k_bias = None;
    let r = o.multihead_attention_forward_device_tracked(&x, &p, &token);
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");

    // weight の shape が違う。
    let flat_shape = [e * e];
    let mut p = params_of(&buf, w_off, b_off, &sh, h);
    p.q_weight = DeviceBufferView::new(&buf, w_off[0], &flat_shape).unwrap();
    let r = o.multihead_attention_forward_device_tracked(&x, &p, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");

    // 空の系列は確保版へ任せる `Unsupported`。
    let empty = dev(&o, &[], &[b, 0, e]);
    let p = params_of(&buf, w_off, b_off, &sh, h);
    let r = o.multihead_attention_forward_device_tracked(&empty, &p, &token);
    assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
}
