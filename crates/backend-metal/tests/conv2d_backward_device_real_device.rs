//! イシュー #4514（親 #4488）: `MetalBackendOps::conv2d_backward_weight_device_tracked`・
//! `conv2d_backward_input_device_tracked`（常駐チェーンの Conv2d backward）の実機テスト。macOS 実機
//! （Apple Silicon）でのみコンパイル・実行する（`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は**同一デバイス（Metal）の Tape 経路**（`autodiff::grad` の `Op::Conv2d` VJP）と同じ合成を
//! `MetalBackendOps` の関数そのもので再現したもの:
//! - dW: `im2col` → `gemm_batched_fp32_strict(g4, colᵀ)` → N 軸の `f64` 縮約
//!   （`grad_reduce_ref::reduce_axes_to_target_f64`）
//! - db: `permute([0,2,3,1])` → `[N·P, Cout]` → `grad_reduce_ref::bias_grad_rows_f64`
//! - dX: `gemm_batched_fp32_strict(w_matᵀ, g4)` → `col2im`
//!
//! `to_bits()` の bit 完全一致で比べ、NaN のみクラス一致とする。**bit 不一致が出ても本ファイルでは
//! REQ-2 の統一複合判定へ切り替えない**（実機で測った結果を所有者へ戻す。tolerance・baseline は不変）。
//!
//! # 未検証
//! 本ファイルの作成時点で Metal 実機では実行していない（Mac mini で別途実行する）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv2d_backward_device_real_device -- --ignored --nocapture --test-threads=1`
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
use fandhe_ai_tensor_core::grad_reduce_ref::{bias_grad_rows_f64, reduce_axes_to_target_f64};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Conv2dParams, DeviceBuffer, DispatchFailureCell, Tensor,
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

fn bits_same(x: f32, y: f32) -> bool {
    if x.is_nan() || y.is_nan() {
        x.is_nan() && y.is_nan()
    } else {
        x.to_bits() == y.to_bits()
    }
}

/// bit 完全一致（NaN のみクラス一致）。不一致の件数と最初の要素を報告して失敗する。
fn assert_slice_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
    let bad: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| !bits_same(**x, **y))
        .map(|(i, (x, y))| (i, *x, *y))
        .collect();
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
    // N = 1（dW の N 軸縮約が恒等）・N·P が大きい db。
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
    // tile（8）を跨ぐ大きめの K_g・P・N。
    Case { n: 4, cin: 6, h: 18, w: 17, cout: 9, k: [5, 4], stride: [1, 1], pad: [2, 1], dil: [1, 1], groups: 1 },
];

struct Built {
    x: Tensor<f32>,
    w: Tensor<f32>,
    g: Tensor<f32>,
    p: Conv2dParams,
}

fn build(c: &Case) -> Built {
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
    let os = conv2d_out_shape(x.shape(), w.shape(), &p).unwrap();
    let g = Tensor::new(rand_vec(41 + c.n as u64, os.iter().product()), &os).unwrap();
    Built { x, w, g, p }
}

/// 同一デバイスの Tape 経路の dW・db・dX を `MetalBackendOps` の関数で再現する。
fn reference(ops: &MetalBackendOps, b: &Built) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ims = im2col_out_shape(b.x.shape(), &b.p).unwrap();
    let (groups, k_g, p_len) = (ims[1], ims[2], ims[3]);
    let (n, cout) = (b.x.shape()[0], b.w.shape()[0]);
    let cout_g = cout / groups;
    let g4 =
        b.g.contiguous()
            .reshape(&[n, groups, cout_g, p_len])
            .unwrap();

    let col = ops.im2col(&b.x, &b.p).unwrap();
    let col_t = col.transpose(2, 3).unwrap();
    let dw_full = ops
        .gemm_batched_fp32_strict(&g4, &col_t)
        .unwrap()
        .contiguous();
    let dw = reduce_axes_to_target_f64(
        dw_full.as_slice().unwrap(),
        dw_full.shape(),
        &[groups, cout_g, k_g],
    )
    .unwrap();

    let rows =
        b.g.permute(&[0, 2, 3, 1])
            .unwrap()
            .contiguous()
            .reshape(&[n * p_len, cout])
            .unwrap();
    let db = bias_grad_rows_f64(rows.as_slice().unwrap(), n * p_len, cout).unwrap();

    let w_mat = b.w.contiguous().reshape(&[groups, cout_g, k_g]).unwrap();
    let w_mat_t = w_mat.transpose(1, 2).unwrap();
    let d_col = ops.gemm_batched_fp32_strict(&w_mat_t, &g4).unwrap();
    let dx = ops
        .col2im(&d_col, b.x.shape(), &b.p)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec();
    (dw, db, dx)
}

/// 勾配連結バッファの配置（先頭の別パラメータ・dW・隙間・db・末尾の別パラメータ）。
struct GradLayout {
    dw_offset: usize,
    db_offset: usize,
    total: usize,
}

const SENTINEL: f32 = 12345.5;

fn grad_layout(w_numel: usize, cout: usize) -> GradLayout {
    let dw_offset = 5;
    let db_offset = dw_offset + w_numel + 4;
    GradLayout {
        dw_offset,
        db_offset,
        total: db_offset + cout + 3,
    }
}

/// dW・db・dX を同一デバイスの Tape 合成と比べる。`has_db = false` は第 1 層相当（bias なし）。
fn check_case(ops: &MetalBackendOps, token: &DispatchFailureCell, b: &Built, ctx: &str) {
    let (ref_dw, ref_db, ref_dx) = reference(ops, b);
    let w_numel = b.w.numel();
    let cout = b.w.shape()[0];
    for has_db in [true, false] {
        let ctx = format!("{ctx} db={has_db}");
        let lay = grad_layout(w_numel, cout);
        let xd = upload(ops, b.x.contiguous().as_slice().unwrap(), b.x.shape());
        let gd = upload(ops, b.g.contiguous().as_slice().unwrap(), b.g.shape());
        let mut grad = upload(ops, &vec![SENTINEL; lay.total], &[lay.total]);
        ops.conv2d_backward_weight_device_tracked(
            DeviceBufferView::new(&xd, 0, b.x.shape()).unwrap(),
            DeviceBufferView::new(&gd, 0, b.g.shape()).unwrap(),
            &b.p,
            &mut grad,
            (lay.dw_offset, has_db.then_some(lay.db_offset)),
            token,
        )
        .unwrap_or_else(|e| panic!("{ctx}: dW {e:?}"));
        let got = download(ops, &grad);
        let got = got.as_slice().unwrap();
        assert_slice_bits_eq(
            &got[lay.dw_offset..lay.dw_offset + w_numel],
            &ref_dw,
            &format!("{ctx} dW"),
        );
        if has_db {
            assert_slice_bits_eq(
                &got[lay.db_offset..lay.db_offset + cout],
                &ref_db,
                &format!("{ctx} db"),
            );
        }
        // 範囲外・db なし時の db 領域・隙間は触れない（番兵のまま）。
        for (i, v) in got.iter().enumerate() {
            let in_dw = (lay.dw_offset..lay.dw_offset + w_numel).contains(&i);
            let in_db = has_db && (lay.db_offset..lay.db_offset + cout).contains(&i);
            if !in_dw && !in_db {
                assert_eq!(
                    v.to_bits(),
                    SENTINEL.to_bits(),
                    "{ctx}: 範囲外 {i} を書いた"
                );
            }
        }
        assert!(token.take().is_none(), "{ctx}: token が set された");
    }

    let wd = upload(ops, b.w.contiguous().as_slice().unwrap(), b.w.shape());
    let gd = upload(ops, b.g.contiguous().as_slice().unwrap(), b.g.shape());
    let dx = ops
        .conv2d_backward_input_device_tracked(
            DeviceBufferView::new(&wd, 0, b.w.shape()).unwrap(),
            DeviceBufferView::new(&gd, 0, b.g.shape()).unwrap(),
            b.x.shape(),
            &b.p,
            token,
        )
        .unwrap_or_else(|e| panic!("{ctx}: dX {e:?}"));
    let got = download(ops, &dx);
    assert_eq!(got.shape(), b.x.shape(), "{ctx}: dX shape");
    assert_slice_bits_eq(got.as_slice().unwrap(), &ref_dx, &format!("{ctx} dX"));
    assert!(token.take().is_none(), "{ctx}: token が set された");
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_backward_device_matches_same_device_tape_bitwise() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    for (ci, c) in CASES.iter().enumerate() {
        check_case(&ops, &token, &build(c), &format!("case={ci}"));
    }
}

/// NaN・inf・±0・非正規化数が dW・db・dX の縮約で bit 一致する（有限要素が残ることも確かめる）。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_backward_device_special_values_match_same_device_tape() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e-40,
        -1e-40,
    ];
    for ci in [0usize, 2, 3] {
        let mut b = build(&CASES[ci]);
        let mut xs = b.x.contiguous().as_slice().unwrap().to_vec();
        let mut ws = b.w.contiguous().as_slice().unwrap().to_vec();
        let mut gs = b.g.contiguous().as_slice().unwrap().to_vec();
        let (xl, wl, gl) = (xs.len(), ws.len(), gs.len());
        for (i, s) in specials.iter().enumerate() {
            xs[(i * 7) % xl] = *s;
            ws[(i * 5 + 1) % wl] = *s;
            gs[(i * 11 + 2) % gl] = *s;
        }
        let finite = gs.iter().filter(|v| v.is_finite()).count();
        assert!(finite * 2 > gs.len(), "特殊値が多すぎて比較が空振りする");
        b.x = Tensor::new(xs, b.x.shape()).unwrap();
        b.w = Tensor::new(ws, b.w.shape()).unwrap();
        b.g = Tensor::new(gs, b.g.shape()).unwrap();
        check_case(&ops, &token, &b, &format!("special case={ci}"));
    }
}

/// 相殺列（`[2^48, 2^24, 1, -2^48, -2^24]` 型）を g に流し込み、`f64` 逐次和の bit 一致を通す。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_backward_device_cancelling_columns_match_same_device_tape() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    let mut b = build(&CASES[0]);
    let pat = [
        2f32.powi(48),
        2f32.powi(24),
        1.0,
        -(2f32.powi(48)),
        -(2f32.powi(24)),
    ];
    let mut gs = b.g.contiguous().as_slice().unwrap().to_vec();
    for (i, v) in gs.iter_mut().enumerate() {
        *v = pat[i % pat.len()];
    }
    b.g = Tensor::new(gs, b.g.shape()).unwrap();
    check_case(&ops, &token, &b, "cancelling");
}

/// 拒否はすべて書き込み前で、型付きエラーを返し、grad は変わらず token は未 set のまま。
#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn conv2d_backward_device_rejects_bad_inputs_before_writing() {
    let _g = serialize();
    let ops = MetalBackendOps::new();
    let token = DispatchFailureCell::new();
    let b = build(&CASES[0]);
    let (w_numel, cout) = (b.w.numel(), b.w.shape()[0]);
    let lay = grad_layout(w_numel, cout);
    let xd = upload(&ops, b.x.contiguous().as_slice().unwrap(), b.x.shape());
    let gd = upload(&ops, b.g.contiguous().as_slice().unwrap(), b.g.shape());
    let mut grad = upload(&ops, &vec![SENTINEL; lay.total], &[lay.total]);
    let xv = || DeviceBufferView::new(&xd, 0, b.x.shape()).unwrap();
    let gv = || DeviceBufferView::new(&gd, 0, b.g.shape()).unwrap();

    // dW と db の重なり。
    let r = ops.conv2d_backward_weight_device_tracked(
        xv(),
        gv(),
        &b.p,
        &mut grad,
        (lay.dw_offset, Some(lay.dw_offset + 1)),
        &token,
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))));
    // grad の範囲外・overflow。
    for off in [lay.total - w_numel + 1, usize::MAX] {
        let r = ops.conv2d_backward_weight_device_tracked(
            xv(),
            gv(),
            &b.p,
            &mut grad,
            (off, None),
            &token,
        );
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))));
    }
    // g の形状違い（Cout 違い）。
    let bad = [
        b.g.shape()[0],
        b.g.shape()[1] + 1,
        b.g.shape()[2],
        b.g.shape()[3],
    ];
    let bad_n: usize = bad.iter().product();
    let bad_d = upload(&ops, &vec![0.0; bad_n], &bad);
    let r = ops.conv2d_backward_weight_device_tracked(
        xv(),
        DeviceBufferView::new(&bad_d, 0, &bad).unwrap(),
        &b.p,
        &mut grad,
        (lay.dw_offset, None),
        &token,
    );
    assert!(r.is_err());
    // input の view が offset ≠ 0（MT-4 の結線は offset 0 固定）は Unsupported。
    let mut padded = vec![f32::NAN; 3];
    padded.extend_from_slice(b.x.contiguous().as_slice().unwrap());
    let padded_len = padded.len();
    let pd = upload(&ops, &padded, &[padded_len]);
    let r = ops.conv2d_backward_weight_device_tracked(
        DeviceBufferView::new(&pd, 3, b.x.shape()).unwrap(),
        gv(),
        &b.p,
        &mut grad,
        (lay.dw_offset, None),
        &token,
    );
    assert!(matches!(r, Err(BackendError::Unsupported(_))));
    // dX: weight の kernel が params と不一致。
    let wd = upload(&ops, b.w.contiguous().as_slice().unwrap(), b.w.shape());
    let p2 = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
    let r = ops.conv2d_backward_input_device_tracked(
        DeviceBufferView::new(&wd, 0, b.w.shape()).unwrap(),
        gv(),
        b.x.shape(),
        &p2,
        &token,
    );
    assert!(r.is_err());
    // dX: rank 3 の input_shape。
    let r = ops.conv2d_backward_input_device_tracked(
        DeviceBufferView::new(&wd, 0, b.w.shape()).unwrap(),
        gv(),
        &[1, 5, 5],
        &b.p,
        &token,
    );
    assert!(r.is_err());

    let got = download(&ops, &grad);
    assert!(
        got.as_slice()
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == SENTINEL.to_bits()),
        "拒否のみで grad は変わらない"
    );
    assert!(token.take().is_none(), "拒否のみで token は未 set のまま");
}
