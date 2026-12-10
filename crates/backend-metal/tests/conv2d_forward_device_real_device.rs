//! イシュー #4513（親 #4488）: `MetalBackendOps::conv2d_forward_device_tracked`（常駐チェーンの
//! Conv2d forward）の実機テスト。macOS 実機（Apple Silicon）でのみコンパイル・実行する
//! （`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は**同一デバイス（Metal）の Tape 経路**と同じ合成（`conv2d_with_fallback`:
//! `im2col` → `gemm_batched` → `[1, Cout, 1, 1]` へ reshape した bias の `add` →（Relu）`relu`。
//! いずれも `MetalBackendOps` の関数そのもの）。`to_bits()` の bit 完全一致で比べ、NaN のみ
//! クラス一致とする。**bit 不一致が出ても本ファイルでは REQ-2 の統一複合判定へ切り替えない**
//! （実機で測った結果を所有者へ戻す。tolerance・baseline は不変）。
//!
//! # 未検証
//! 本ファイルの作成時点で Metal 実機では実行していない（Mac mini で別途実行する）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv2d_forward_device_real_device -- --ignored --nocapture --test-threads=1`
//!
//! # 統合 GEMM 経路（#5040）
//! Cout と K_g が 8 の倍数・groups 1・weight の offset が 4 の倍数の形は、従来の SIMT の経路ではなく k-major
//! im2col → 本番 simdgroup GEMM → 並べ替えの経路を通る（`MetalBackendOps` の切り替えは既定 ON）。この経路との
//! bit 一致は M4・macOS 27.0.1 での観測で、構成からの保証ではない。不一致の機種では判定を緩めず、新経路を
//! その機種から外すか所有者へ戻す。新旧の比較・ルートカウンタ・特殊値は crate 内の
//! `conv_simdgroup_real_device_tests_5040` が担う。

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::buffer::DeviceBufferView;
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, Conv2dParams, DeviceBuffer, DispatchFailureCell, Tensor,
    conv2d_out_shape, im2col_out_shape,
};

/// 共有 context を使うため、ファイル内のテストを直列化する。
fn serialize() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn rand_vec(seed: u64, len: usize) -> Vec<f32> {
    Xorshift64Star::new(seed)
        .fill_vec(len)
        .iter()
        .map(|v| v - 0.5)
        .collect()
}

fn upload(ops: &MetalBackendOps, data: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .expect("memory_ops")
        .upload(&Tensor::new(data.to_vec(), shape).unwrap())
        .expect("upload")
}

fn download(ops: &MetalBackendOps, buf: &DeviceBuffer<f32>) -> Tensor<f32> {
    ops.synchronize_device().expect("synchronize_device");
    ops.memory_ops().unwrap().download(buf).unwrap()
}

/// 同一デバイスの Tape 経路の合成を `MetalBackendOps` の関数で再現する。
fn reference(
    ops: &MetalBackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    bias: Option<&Tensor<f32>>,
    p: &Conv2dParams,
    act: Activation,
) -> Tensor<f32> {
    let out_shape = conv2d_out_shape(x.shape(), w.shape(), p).unwrap();
    let ims = im2col_out_shape(x.shape(), p).unwrap();
    let col = ops.im2col(x, p).unwrap();
    let (g, kg, cout) = (ims[1], ims[2], w.shape()[0]);
    let w_mat = w.contiguous().reshape(&[g, cout / g, kg]).unwrap();
    let mut y = ops
        .gemm_batched(&w_mat, &col)
        .unwrap()
        .reshape(&out_shape)
        .unwrap();
    if let Some(b) = bias {
        let br = b.contiguous().reshape(&[1, cout, 1, 1]).unwrap();
        y = ops.add(&y, &br).unwrap();
    }
    if act == Activation::Relu {
        y = ops.relu(&y).unwrap();
    }
    y
}

/// bit 完全一致（NaN のみクラス一致）。不一致の件数と最初の要素を報告して失敗する。
fn assert_bits_eq(a: &Tensor<f32>, b: &Tensor<f32>, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}");
    let (a, b) = (a.contiguous(), b.contiguous());
    let mut bad = Vec::new();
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
        if !same {
            bad.push((i, *x, *y));
        }
    }
    assert!(
        bad.is_empty(),
        "{ctx}: {} 要素が bit 不一致（最初の 3 件 index/chain/tape: {:?}）",
        bad.len(),
        &bad[..bad.len().min(3)]
    );
}

#[derive(Clone, Copy)]
struct Case {
    n: usize,
    cin: usize,
    h: usize,
    w: usize,
    cout: usize,
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    // 代表（groups = 1・3x3・padding）。
    Case { n: 2, cin: 2, h: 6, w: 6, cout: 3, k: [3, 3], stride: [1, 1], pad: [1, 1], dil: [1, 1], groups: 1 },
    Case { n: 1, cin: 1, h: 5, w: 5, cout: 1, k: [3, 3], stride: [1, 1], pad: [0, 0], dil: [1, 1], groups: 1 },
    // 非対称 kernel・stride・padding・dilation。
    Case { n: 2, cin: 3, h: 9, w: 7, cout: 5, k: [3, 2], stride: [2, 1], pad: [1, 2], dil: [1, 2], groups: 1 },
    // 中間 groups。
    Case { n: 3, cin: 4, h: 8, w: 11, cout: 6, k: [2, 3], stride: [1, 3], pad: [2, 0], dil: [2, 1], groups: 2 },
    // depthwise。
    Case { n: 1, cin: 4, h: 6, w: 6, cout: 4, k: [3, 3], stride: [1, 1], pad: [1, 1], dil: [1, 1], groups: 4 },
    // 1x1。
    Case { n: 2, cin: 5, h: 4, w: 4, cout: 7, k: [1, 1], stride: [1, 1], pad: [0, 0], dil: [1, 1], groups: 1 },
    // stride > kernel。
    Case { n: 2, cin: 2, h: 13, w: 10, cout: 7, k: [2, 2], stride: [3, 4], pad: [1, 1], dil: [1, 1], groups: 1 },
    // tile（8）を跨ぐ大きめの K_g・P。
    Case { n: 2, cin: 6, h: 18, w: 17, cout: 9, k: [5, 4], stride: [1, 1], pad: [2, 1], dil: [1, 1], groups: 1 },
];

fn build(c: &Case) -> (Tensor<f32>, Tensor<f32>, Tensor<f32>, Conv2dParams) {
    let p = Conv2dParams::new(c.k, c.stride, c.pad, c.dil, c.groups).unwrap();
    let x = Tensor::new(
        rand_vec(11 + c.h as u64, c.n * c.cin * c.h * c.w),
        &[c.n, c.cin, c.h, c.w],
    )
    .unwrap();
    let wl = c.cout * (c.cin / c.groups) * c.k[0] * c.k[1];
    let w = Tensor::new(
        rand_vec(23 + c.cout as u64, wl),
        &[c.cout, c.cin / c.groups, c.k[0], c.k[1]],
    )
    .unwrap();
    let b = Tensor::new(rand_vec(37 + c.cout as u64, c.cout), &[c.cout]).unwrap();
    (x, w, b, p)
}

/// `data` を `pad` 要素の前置きつきの 1 次元バッファへ置き、その `[pad, pad + len)` を view にする
/// （連結バッファ内の非整列 offset を通す）。
fn upload_at_offset(ops: &MetalBackendOps, data: &Tensor<f32>, pad: usize) -> DeviceBuffer<f32> {
    let mut v = vec![f32::NAN; pad];
    v.extend_from_slice(data.contiguous().as_slice().unwrap());
    v.extend_from_slice(&[f32::NAN; 2]);
    let len = v.len();
    upload(ops, &v, &[len])
}

/// 代表構成と変種を、bias あり・なし × Relu・None × weight／bias の offset（0・3）で比べる。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_forward_device_matches_same_device_tape_bitwise() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    for (ci, c) in CASES.iter().enumerate() {
        let (x, w, b, p) = build(c);
        for has_bias in [false, true] {
            for act in [Activation::None, Activation::Relu] {
                for off in [0usize, 3] {
                    let ctx = format!("case={ci} bias={has_bias} act={act:?} offset={off}");
                    let bias = has_bias.then_some(&b);
                    let expected = reference(&ops, &x, &w, bias, &p, act);
                    let xd = upload(&ops, x.contiguous().as_slice().unwrap(), x.shape());
                    let wd = upload_at_offset(&ops, &w, off);
                    let bd = upload_at_offset(&ops, &b, off);
                    let wv = DeviceBufferView::new(&wd, off, w.shape()).unwrap();
                    let bv = has_bias.then(|| DeviceBufferView::new(&bd, off, b.shape()).unwrap());
                    let y = ops
                        .conv2d_forward_device_tracked(&xd, wv, bv, &p, act, &token)
                        .unwrap_or_else(|e| panic!("{ctx}: {e:?}"));
                    assert_bits_eq(&download(&ops, &y), &expected, &ctx);
                    assert!(token.take().is_none(), "{ctx}: token が set された");
                }
            }
        }
    }
}

/// NaN・inf・±0・非正規化数と padding 位置の取り違えを bit で検出する。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_forward_device_special_values_match_same_device_tape() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[2];
    let (x, w, b, p) = build(c);
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e-40];
    let mut xs = x.contiguous().as_slice().unwrap().to_vec();
    let mut ws = w.contiguous().as_slice().unwrap().to_vec();
    for (i, s) in specials.iter().enumerate() {
        xs[i * 7] = *s;
        ws[i * 5 + 1] = *s;
    }
    // 先頭の weight を inf にして padding タップとの積（0 × inf）の扱いも通す。
    ws[0] = f32::INFINITY;
    let x = Tensor::new(xs, x.shape()).unwrap();
    let w = Tensor::new(ws, w.shape()).unwrap();
    for has_bias in [false, true] {
        for act in [Activation::None, Activation::Relu] {
            let ctx = format!("special bias={has_bias} act={act:?}");
            let bias = has_bias.then_some(&b);
            let expected = reference(&ops, &x, &w, bias, &p, act);
            let xd = upload(&ops, x.contiguous().as_slice().unwrap(), x.shape());
            let wd = upload(&ops, w.contiguous().as_slice().unwrap(), w.shape());
            let bd = upload(&ops, b.contiguous().as_slice().unwrap(), b.shape());
            let y = ops
                .conv2d_forward_device_tracked(
                    &xd,
                    DeviceBufferView::new(&wd, 0, w.shape()).unwrap(),
                    has_bias.then(|| DeviceBufferView::new(&bd, 0, b.shape()).unwrap()),
                    &p,
                    act,
                    &token,
                )
                .unwrap();
            assert_bits_eq(&download(&ops, &y), &expected, &ctx);
        }
    }
}

/// 拒否はすべて書き込み前で、型付きエラーを返し、token は未 set のまま。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_forward_device_rejects_bad_inputs_before_writing() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    let c = &CASES[0];
    let (x, w, _b, p) = build(c);
    let xd = upload(&ops, x.contiguous().as_slice().unwrap(), x.shape());
    let wd = upload(&ops, w.contiguous().as_slice().unwrap(), w.shape());
    let wv = || DeviceBufferView::new(&wd, 0, w.shape()).unwrap();

    // 未対応 act は Unsupported。
    let r = ops.conv2d_forward_device_tracked(&xd, wv(), None, &p, Activation::Sigmoid, &token);
    assert!(matches!(r, Err(BackendError::Unsupported(_))));

    // kernel_size と weight の形状の不一致。
    let p2 = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let r = ops.conv2d_forward_device_tracked(&xd, wv(), None, &p2, Activation::None, &token);
    assert!(r.is_err());

    // rank 3 の入力。
    let x3 = upload(&ops, &[0.0; 25], &[1, 5, 5]);
    let r = ops.conv2d_forward_device_tracked(&x3, wv(), None, &p, Activation::None, &token);
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));

    // bias の形状違い。
    let b2 = upload(&ops, &[0.0; 2], &[2]);
    let r = ops.conv2d_forward_device_tracked(
        &xd,
        wv(),
        Some(DeviceBufferView::new(&b2, 0, &[2]).unwrap()),
        &p,
        Activation::None,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))));

    ops.synchronize_device().unwrap();
    assert!(token.take().is_none(), "拒否のみで token は未 set のまま");
}
