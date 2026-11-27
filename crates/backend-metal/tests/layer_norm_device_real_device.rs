//! `MetalBackendOps::layer_norm_forward_device_tracked`・`layer_norm_backward_device_tracked` の実機必須
//! テスト（イシュー #4516。親 #4488。承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md`
//! §12 の MT-3・MT-8〜MT-10・§16）。macOS 実機（Apple Silicon）でのみコンパイル・実行する
//! （`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は同じ `MetalBackendOps` の Tape 側独立エントリ `layer_norm`・`layer_norm_backward`
//! （`Var::layer_norm` の forward／VJP が呼ぶ。同じカーネル・ホスト経路）。部品の出力・dx・dγ・dβ を
//! `to_bits()` の完全一致（NaN はクラス一致）で比べる。**bit 不一致が出ても本ファイルでは REQ-2 の
//! 統一複合判定へ切り替えない**（実機で測った結果を所有者へ戻す。tolerance・baseline は不変）。
//!
//! # 未検証
//! 本ファイルの作成時点で Metal 実機では実行していない（Mac mini で別途実行する。#4520）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test layer_norm_device_real_device -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

const EPS: f32 = 1e-5;

fn ops() -> MetalBackendOps {
    MetalBackendOps::new()
}

fn dev(o: &MetalBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    o.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(o: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    o.synchronize_device().expect("synchronize_device");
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

fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(same(x, y), "{what} idx {i}: {x} vs {y}");
    }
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

const ROWS: &[usize] = &[1, 4, 6];
const HIDDENS: &[usize] = &[1, 7, 33, 70];

fn tensor(v: &[f32], shape: &[usize]) -> Tensor<f32> {
    Tensor::new(v.to_vec(), shape).unwrap()
}

/// forward: 部品（x・w・b が連結バッファ内の非ゼロ offset の view）と Tape 側 `layer_norm` の bit 比較。
fn forward_case(rows: usize, hidden: usize, with_w: bool, with_b: bool, x_pad: usize) {
    let o = ops();
    let token = DispatchFailureCell::new();
    let x = fill(1 + (rows * 131 + hidden) as u64, rows * hidden);
    let w = fill(7 + hidden as u64, hidden);
    let b = fill(11 + hidden as u64, hidden);

    // 連結バッファ: [x の前の余白 | x]、[余白 | w | b]。
    let mut xcat = vec![0.25f32; x_pad];
    xcat.extend_from_slice(&x);
    let mut pcat = vec![0.5f32; 3];
    pcat.extend_from_slice(&w);
    pcat.extend_from_slice(&b);
    let xd = dev(&o, &xcat, &[xcat.len()]);
    let pd = dev(&o, &pcat, &[pcat.len()]);
    let (sh_x, sh_h) = ([rows, hidden], [hidden]);
    let xv = DeviceBufferView::new(&xd, x_pad, &sh_x).unwrap();
    let wv = DeviceBufferView::new(&pd, 3, &sh_h).unwrap();
    let bv = DeviceBufferView::new(&pd, 3 + hidden, &sh_h).unwrap();
    let y = o
        .layer_norm_forward_device_tracked(
            xv,
            with_w.then_some(wv),
            with_b.then_some(bv),
            EPS,
            &token,
        )
        .unwrap();
    let got = read(&o, &y);
    assert!(token.take().is_none(), "dispatch failure");

    let want = o
        .layer_norm(
            &tensor(&x, &[rows, hidden]),
            with_w.then(|| tensor(&w, &[hidden])).as_ref(),
            with_b.then(|| tensor(&b, &[hidden])).as_ref(),
            EPS,
        )
        .unwrap();
    let want = want.contiguous().as_slice().unwrap().to_vec();
    assert_bits(
        &got,
        &want,
        &format!("fwd rows={rows} hidden={hidden} w={with_w} b={with_b} pad={x_pad}"),
    );
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn forward_matches_tape_layer_norm_bitwise() {
    for &rows in ROWS {
        for &hidden in HIDDENS {
            for (w, b) in [(true, true), (true, false), (false, true), (false, false)] {
                forward_case(rows, hidden, w, b, 0);
                forward_case(rows, hidden, w, b, 5);
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn forward_nan_inf_and_large_values_match_tape() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (3usize, 33usize);
    let mut x = fill(3, rows * hidden);
    x[2] = f32::NAN;
    x[hidden + 4] = f32::INFINITY;
    x[2 * hidden + 1] = 3.0e19;
    x[2 * hidden + 2] = -3.0e19;
    let xd = dev(&o, &x, &[rows, hidden]);
    let sh_x = [rows, hidden];
    let xv = DeviceBufferView::new(&xd, 0, &sh_x).unwrap();
    let y = o
        .layer_norm_forward_device_tracked(xv, None, None, EPS, &token)
        .unwrap();
    let got = read(&o, &y);
    let want = o
        .layer_norm(&tensor(&x, &[rows, hidden]), None, None, EPS)
        .unwrap();
    assert_bits(&got, want.contiguous().as_slice().unwrap(), "fwd nan/inf");
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn forward_empty_and_invalid_inputs_are_rejected_without_output() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let xd = dev(&o, &[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let xv = DeviceBufferView::new(&xd, 0, &[2, 2]).unwrap();
    // eps 不正
    let e = o
        .layer_norm_forward_device_tracked(xv, None, None, f32::NAN, &token)
        .unwrap_err();
    assert!(matches!(e, BackendError::InvalidArgument(_)));
    // weight の shape 不一致
    let wd = dev(&o, &[1.0, 2.0, 3.0], &[3]);
    let wv = DeviceBufferView::new(&wd, 0, &[3]).unwrap();
    let xv = DeviceBufferView::new(&xd, 0, &[2, 2]).unwrap();
    assert!(
        o.layer_norm_forward_device_tracked(xv, Some(wv), None, EPS, &token)
            .is_err()
    );
    // 空（rows == 0）はゼロ確保だけ返す
    let ed = o
        .memory_ops()
        .unwrap()
        .alloc_zeroed(&[0, 5])
        .expect("alloc empty");
    let ev = DeviceBufferView::new(&ed, 0, &[0, 5]).unwrap();
    let y = o
        .layer_norm_forward_device_tracked(ev, None, None, EPS, &token)
        .unwrap();
    assert_eq!(y.shape(), &[0, 5]);
}

/// backward: 部品と Tape 側 `layer_norm_backward` の dx・dγ・dβ を bit 比較する。dγ・dβ は grad 内の
/// 離れた offset へ書かせ、周辺要素が不変であることも確かめる。
fn backward_case(
    rows: usize,
    hidden: usize,
    with_w: bool,
    with_b: bool,
    layout: DeviceMatrixLayout,
    x_pad: usize,
) {
    let o = ops();
    let token = DispatchFailureCell::new();
    let x = fill(21 + (rows * 17 + hidden) as u64, rows * hidden);
    let w = fill(5 + hidden as u64, hidden);
    // 論理 dy（行優先 [rows, hidden]）。Transposed では格納 [hidden, rows] に転置して渡す。
    let dy = fill(31 + (rows * 3 + hidden) as u64, rows * hidden);
    let (g_stored, g_shape): (Vec<f32>, [usize; 2]) = match layout {
        DeviceMatrixLayout::Transposed => {
            let mut st = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for h in 0..hidden {
                    st[h * rows + r] = dy[r * hidden + h];
                }
            }
            (st, [hidden, rows])
        }
        _ => (dy.clone(), [rows, hidden]),
    };

    let mut xcat = vec![0.25f32; x_pad];
    xcat.extend_from_slice(&x);
    let xd = dev(&o, &xcat, &[xcat.len()]);
    let mut pcat = vec![0.5f32; 2];
    pcat.extend_from_slice(&w);
    let pd = dev(&o, &pcat, &[pcat.len()]);
    // RowMajor の g は offset 付き view も試す。Transposed はバッファ全体（オフセット 0）が要件。
    let g_pad = if layout == DeviceMatrixLayout::Transposed {
        0
    } else {
        x_pad
    };
    let mut gcat = vec![0.75f32; g_pad];
    gcat.extend_from_slice(&g_stored);
    let gd = dev(&o, &gcat, &[gcat.len()]);

    let (sh_x, sh_h) = ([rows, hidden], [hidden]);
    let xv = DeviceBufferView::new(&xd, x_pad, &sh_x).unwrap();
    let wv = DeviceBufferView::new(&pd, 2, &sh_h).unwrap();
    let gv = DeviceBufferView::new(&gd, g_pad, &g_shape).unwrap();

    // grad: [余白 | dw | 余白 | db | 余白]。
    let (dw_off, db_off) = (4usize, 4 + hidden + 3);
    let grad_len = db_off + hidden + 4;
    let sentinel = 0.125f32;
    let mut grad = dev(&o, &vec![sentinel; grad_len], &[grad_len]);
    let dx = o
        .layer_norm_backward_device_tracked(
            xv,
            with_w.then_some(wv),
            gv,
            layout,
            EPS,
            &mut grad,
            with_w.then_some(dw_off),
            with_b.then_some(db_off),
            &token,
        )
        .unwrap();
    let got_dx = read(&o, &dx);
    let got_grad = read(&o, &grad);
    assert!(token.take().is_none(), "dispatch failure");

    let (want_dx, want_dw, want_db) = o
        .layer_norm_backward(
            &tensor(&x, &[rows, hidden]),
            with_w.then(|| tensor(&w, &[hidden])).as_ref(),
            with_b,
            &tensor(&dy, &[rows, hidden]),
            EPS,
        )
        .unwrap();
    let to_vec = |t: &Tensor<f32>| t.contiguous().as_slice().unwrap().to_vec();
    let (want_dx, want_dw, want_db) = (
        to_vec(&want_dx),
        want_dw.as_ref().map(to_vec),
        want_db.as_ref().map(to_vec),
    );
    let tag =
        format!("bwd rows={rows} hidden={hidden} w={with_w} b={with_b} {layout:?} pad={x_pad}");
    assert_bits(&got_dx, &want_dx, &format!("{tag} dx"));
    let mut expect_grad = vec![sentinel; grad_len];
    if let (true, Some(dw)) = (with_w, want_dw.as_ref()) {
        expect_grad[dw_off..dw_off + hidden].copy_from_slice(dw);
    }
    if let (true, Some(db)) = (with_b, want_db.as_ref()) {
        expect_grad[db_off..db_off + hidden].copy_from_slice(db);
    }
    assert_bits(&got_grad, &expect_grad, &format!("{tag} grad"));
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn backward_matches_tape_layer_norm_backward_bitwise() {
    for &rows in ROWS {
        for &hidden in HIDDENS {
            for (w, b) in [(true, true), (true, false), (false, true), (false, false)] {
                for layout in [DeviceMatrixLayout::RowMajor, DeviceMatrixLayout::Transposed] {
                    backward_case(rows, hidden, w, b, layout, 0);
                    backward_case(rows, hidden, w, b, layout, 6);
                }
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn backward_rows_zero_overwrites_dw_db_with_positive_zero() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let hidden = 5usize;
    let xd = o.memory_ops().unwrap().alloc_zeroed(&[0, hidden]).unwrap();
    let gd = o.memory_ops().unwrap().alloc_zeroed(&[0, hidden]).unwrap();
    let wd = dev(&o, &fill(2, hidden), &[hidden]);
    let mut grad = dev(&o, &vec![9.0f32; 2 * hidden + 2], &[2 * hidden + 2]);
    let (sh_e, sh_h) = ([0, hidden], [hidden]);
    let xv = DeviceBufferView::new(&xd, 0, &sh_e).unwrap();
    let gv = DeviceBufferView::new(&gd, 0, &sh_e).unwrap();
    let wv = DeviceBufferView::new(&wd, 0, &sh_h).unwrap();
    let dx = o
        .layer_norm_backward_device_tracked(
            xv,
            Some(wv),
            gv,
            DeviceMatrixLayout::RowMajor,
            EPS,
            &mut grad,
            Some(1),
            Some(1 + hidden),
            &token,
        )
        .unwrap();
    assert_eq!(dx.shape(), &[0, hidden]);
    let got = read(&o, &grad);
    let mut expect = vec![9.0f32; 2 * hidden + 2];
    for v in &mut expect[1..1 + 2 * hidden] {
        *v = 0.0;
    }
    assert_bits(&got, &expect, "rows==0 grad");
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn backward_rejections_leave_grad_untouched() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (3usize, 4usize);
    let x = fill(1, rows * hidden);
    let xd = dev(&o, &x, &[rows, hidden]);
    let gd = dev(&o, &fill(2, rows * hidden), &[rows, hidden]);
    let wd = dev(&o, &fill(3, hidden), &[hidden]);
    let before = vec![0.5f32; 16];
    let run = |dw: Option<usize>, db: Option<usize>, grad_len_override: Option<usize>| {
        let mut grad = dev(
            &o,
            &before[..grad_len_override.unwrap_or(16)],
            &[grad_len_override.unwrap_or(16)],
        );
        let r = o.layer_norm_backward_device_tracked(
            DeviceBufferView::new(&xd, 0, &[rows, hidden]).unwrap(),
            Some(DeviceBufferView::new(&wd, 0, &[hidden]).unwrap()),
            DeviceBufferView::new(&gd, 0, &[rows, hidden]).unwrap(),
            DeviceMatrixLayout::RowMajor,
            EPS,
            &mut grad,
            dw,
            db,
            &token,
        );
        (r.is_err(), read(&o, &grad))
    };
    // dw と db の重なり
    let (err, g) = run(Some(0), Some(2), None);
    assert!(err);
    assert_bits(&g, &before, "overlap");
    // 範囲外
    let (err, g) = run(Some(14), Some(0), None);
    assert!(err);
    assert_bits(&g, &before, "out of range");
    // overflow
    let (err, g) = run(Some(usize::MAX), Some(0), None);
    assert!(err);
    assert_bits(&g, &before, "overflow");
    // weight があるのに dw_offset なし
    let (err, g) = run(None, Some(0), None);
    assert!(err);
    assert_bits(&g, &before, "dw_offset missing");
}

#[test]
#[ignore = "Metal 実機依存（#4516。実測は #4520）"]
fn backward_transposed_with_nonzero_g_offset_is_rejected() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (2usize, 3usize);
    let xd = dev(&o, &fill(1, rows * hidden), &[rows, hidden]);
    let gd = dev(&o, &fill(2, rows * hidden + 4), &[rows * hidden + 4]);
    let mut grad = dev(&o, &[0.5; 4], &[4]);
    let e = o
        .layer_norm_backward_device_tracked(
            DeviceBufferView::new(&xd, 0, &[rows, hidden]).unwrap(),
            None,
            DeviceBufferView::new(&gd, 4, &[hidden, rows]).unwrap(),
            DeviceMatrixLayout::Transposed,
            EPS,
            &mut grad,
            None,
            None,
            &token,
        )
        .unwrap_err();
    assert!(matches!(e, BackendError::InvalidArgument(_)));
    assert_bits(&read(&o, &grad), &[0.5; 4], "grad untouched");
}
