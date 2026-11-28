//! `MetalBackendOps::activation_forward_device_tracked`・`activation_backward_device_tracked`
//! （Sigmoid・Tanh・GELU 誤差関数版）の実機必須テスト（イシュー #4522。親 #4488。承認記録
//! `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15）。macOS 実機（Apple Silicon）でのみ
//! コンパイル・実行する（`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は同じ `MetalBackendOps` を使う Tape（`Var::sigmoid`／`tanh`／`gelu`）の forward 値と dX。
//! `loss = sum(act(x) * G)` で上流勾配がちょうど `G` になるので、部品へ同じ `G` を渡し `to_bits()` の
//! 完全一致（NaN はクラス一致）で比べる。不一致数と最大絶対差は標準出力へ出す（`--nocapture`）。
//!
//! **bit 不一致が出ても本ファイルでは REQ-2 の統一複合判定へ切り替えない**（実測値を記録してから
//! 所有者判断・別 PR で切り替える。tolerance・baseline は不変）。構造上の予測（**未検証**）:
//! Sigmoid forward（Tape はホスト `expf`、部品は `metal::precise::exp`）と GELU backward（Tape はホストの
//! f64、部品は f32）は bit 一致しない可能性が高い。Tanh forward・GELU forward は同じ式・同じ
//! `compile_options()` のため一致する見込み。
//!
//! # 未検証
//! 本ファイルの作成時点で Metal 実機では実行していない（Mac mini で別途実行する。#4520）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test activation_device_real_device -- --ignored --nocapture --test-threads=1`

#![cfg(target_os = "macos")]

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    Activation, BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

fn ops() -> MetalBackendOps {
    MetalBackendOps::new()
}

fn dev(ops: &MetalBackendOps, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    ops.memory_ops()
        .unwrap()
        .upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(ops: &MetalBackendOps, b: &DeviceBuffer<f32>) -> Vec<f32> {
    ops.synchronize_device().expect("synchronize_device");
    ops.memory_ops()
        .unwrap()
        .download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

fn same(x: &f32, y: &f32) -> bool {
    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
}

/// 不一致数と最大絶対差を出力し、1 要素でも bit が違えば落とす（`Cmp::BitExact`）。
fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    let mut mismatches = 0usize;
    let mut max_abs = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        if !same(x, y) {
            mismatches += 1;
            let d = (x - y).abs();
            if d.is_finite() && d > max_abs {
                max_abs = d;
            }
        }
    }
    println!(
        "[{what}] n={} mismatches={mismatches} max_abs_diff={max_abs:e}",
        a.len()
    );
    assert_eq!(mismatches, 0, "{what}: bit mismatch");
}

/// 決定的な擬似乱数列（xorshift）。`[-4, 4)`。
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 8.0
        })
        .collect()
}

const ACTS: [(Activation, &str); 3] = [
    (Activation::Sigmoid, "sigmoid"),
    (Activation::Tanh, "tanh"),
    (Activation::Gelu, "gelu"),
];

const SHAPES: [(usize, usize); 4] = [(1, 1), (3, 5), (16, 33), (64, 70)];

/// 同一デバイスの Tape の forward 値と dX（上流勾配は `g`。論理形 `[rows, cols]` 行優先）。
fn tape_run(act: Activation, x: &[f32], g: &[f32], shape: (usize, usize)) -> (Vec<f32>, Vec<f32>) {
    let dims = [shape.0, shape.1];
    let tape = Tape::new_with_ops(Box::new(ops()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &dims).unwrap());
    let y = match act {
        Activation::Sigmoid => xv.sigmoid(),
        Activation::Tanh => xv.tanh(),
        Activation::Gelu => xv.gelu().unwrap(),
        _ => unreachable!(),
    };
    let yv = y.value().contiguous().as_slice().unwrap().to_vec();
    let gv = tape.var_no_grad(&Tensor::new(g.to_vec(), &dims).unwrap());
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let dx = grads
        .get(&xv)
        .unwrap()
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec();
    (yv, dx)
}

/// `g`（論理 `[rows, cols]` 行優先）を転置して格納形 `[cols, rows]` にする。
fn transpose_store(g: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; g.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = g[r * cols + c];
        }
    }
    t
}

/// backward の `src`: Sigmoid・Tanh は forward 出力、GELU は前活性値。
fn bwd_src<'a>(act: Activation, x: &'a [f32], y: &'a [f32]) -> &'a [f32] {
    if matches!(act, Activation::Gelu) {
        x
    } else {
        y
    }
}

/// 部品の forward 値と dX（`g_transposed` なら `g` を転置格納して `Transposed` で渡す）。
fn part_run(
    act: Activation,
    x: &[f32],
    g: &[f32],
    shape: (usize, usize),
    g_transposed: bool,
) -> (Vec<f32>, Vec<f32>) {
    let o = ops();
    let token = DispatchFailureCell::new();
    let dims = [shape.0, shape.1];
    let xd = dev(&o, x, &dims);
    let y = o
        .activation_forward_device_tracked(act, view(&xd), &token)
        .unwrap();
    assert_eq!(y.shape(), &dims);
    let yv = read(&o, &y);
    let src = if matches!(act, Activation::Gelu) {
        xd
    } else {
        y
    };
    let (gd, layout) = if g_transposed {
        (
            dev(
                &o,
                &transpose_store(g, shape.0, shape.1),
                &[shape.1, shape.0],
            ),
            DeviceMatrixLayout::Transposed,
        )
    } else {
        (dev(&o, g, &dims), DeviceMatrixLayout::RowMajor)
    };
    let dx = o
        .activation_backward_device_tracked(act, view(&gd), layout, view(&src), &token)
        .unwrap();
    assert_eq!(dx.shape(), &dims);
    (yv, read(&o, &dx))
}

fn check(act: Activation, name: &str, x: &[f32], g: &[f32], shape: (usize, usize), what: &str) {
    let (ty, tdx) = tape_run(act, x, g, shape);
    for g_transposed in [false, true] {
        let (py, pdx) = part_run(act, x, g, shape, g_transposed);
        let tag = format!("{name} {what} {shape:?} gT={g_transposed}");
        assert_bits(&py, &ty, &format!("{tag} forward"));
        assert_bits(&pdx, &tdx, &format!("{tag} dX"));
    }
}

#[test]
#[ignore = "Metal 実機必須"]
fn random_cases_match_tape_bits() {
    for (act, name) in ACTS {
        for (i, &shape) in SHAPES.iter().enumerate() {
            let n = shape.0 * shape.1;
            check(
                act,
                name,
                &fill(10 + i as u64, n),
                &fill(50 + i as u64, n),
                shape,
                "random",
            );
        }
    }
}

/// 飽和域（Sigmoid の符号分岐）・0・NaN・±inf を含む入力。
#[test]
#[ignore = "Metal 実機必須"]
fn special_values_match_tape_bits() {
    let specials = [
        0.0f32,
        -0.0,
        20.0,
        -20.0,
        90.0,
        -90.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-3,
    ];
    for (act, name) in ACTS {
        let shape = (4, 5);
        let n = shape.0 * shape.1;
        let x: Vec<f32> = (0..n).map(|i| specials[i % specials.len()]).collect();
        check(act, name, &x, &fill(77, n), shape, "special");
    }
}

/// forward・backward の入力を offset ≠ 0 の部分ビュー（大きいバッファの中）で渡す。
#[test]
#[ignore = "Metal 実機必須"]
fn offset_views_match_tape_bits() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for (act, name) in ACTS {
        let shape = (3, 5);
        let dims = [shape.0, shape.1];
        let n = shape.0 * shape.1;
        let x = fill(200, n);
        let g = fill(300, n);
        let (ty, tdx) = tape_run(act, &x, &g, shape);

        let (x_pad, g_pad, s_pad) = (13usize, 7usize, 5usize);
        let mut xb = vec![9.0f32; x_pad];
        xb.extend_from_slice(&x);
        xb.extend(std::iter::repeat_n(9.0, 5));
        let xd = dev(&o, &xb, &[xb.len()]);
        let xv = DeviceBufferView::new(&xd, x_pad, &dims).unwrap();
        let y = o
            .activation_forward_device_tracked(act, xv, &token)
            .unwrap();
        let yv = read(&o, &y);
        assert_bits(&yv, &ty, &format!("{name} offset forward"));

        let src_host = bwd_src(act, &x, &yv);
        let mut sb = vec![-2.0f32; s_pad];
        sb.extend_from_slice(src_host);
        sb.extend(std::iter::repeat_n(-2.0, 3));
        let mut gb = vec![-3.0f32; g_pad];
        gb.extend_from_slice(&g);
        gb.extend(std::iter::repeat_n(-3.0, 3));
        let sd = dev(&o, &sb, &[sb.len()]);
        let gd = dev(&o, &gb, &[gb.len()]);
        let sv = DeviceBufferView::new(&sd, s_pad, &dims).unwrap();
        let gv = DeviceBufferView::new(&gd, g_pad, &dims).unwrap();
        let dx = o
            .activation_backward_device_tracked(act, gv, DeviceMatrixLayout::RowMajor, sv, &token)
            .unwrap();
        assert_bits(&read(&o, &dx), &tdx, &format!("{name} offset dX"));
    }
}

/// 同期前に複数回積んでから読む（encode のみ・待たない契約）。
#[test]
#[ignore = "Metal 実機必須"]
fn many_calls_before_synchronize_match_tape_bits() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let mut prepared = Vec::new();
    for (step, &shape) in SHAPES.iter().enumerate() {
        let n = shape.0 * shape.1;
        let x = fill(400 + step as u64, n);
        let g = fill(500 + step as u64, n);
        let (ty, _) = tape_run(Activation::Tanh, &x, &g, shape);
        prepared.push((dev(&o, &x, &[shape.0, shape.1]), shape, ty));
    }
    let mut pending = Vec::new();
    for (xd, shape, ty) in prepared {
        let y = o
            .activation_forward_device_tracked(Activation::Tanh, view(&xd), &token)
            .unwrap();
        pending.push((y, xd, shape, ty));
    }
    for (y, _xd, shape, ty) in pending {
        assert_bits(&read(&o, &y), &ty, &format!("batched tanh {shape:?}"));
    }
}

/// 感度テスト（空振り防止）: 結果の 1 要素を変えると比較が必ず落ちる。
#[test]
#[ignore = "Metal 実機必須"]
fn comparison_detects_single_element_change() {
    let shape = (3, 5);
    let x = fill(1, 15);
    let g = fill(2, 15);
    let (ty, _) = tape_run(Activation::Tanh, &x, &g, shape);
    let (py, _) = part_run(Activation::Tanh, &x, &g, shape, false);
    assert!(ty.iter().zip(&py).all(|(a, b)| same(a, b)));
    let mut bad = py.clone();
    bad[3] = f32::from_bits(bad[3].to_bits() ^ 1);
    assert!(!ty.iter().zip(&bad).all(|(a, b)| same(a, b)));
}

/// 対応外の種別は書き込み前に `Unsupported`、`_into_tracked` は既定の `Unsupported`（フォールバックの合図）、
/// 空形状は空の出力を返す。
#[test]
#[ignore = "Metal 実機必須"]
fn rejects_unsupported_kinds_and_handles_empty() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let x = dev(&o, &[0.5; 6], &[2, 3]);
    for act in [Activation::None, Activation::Relu] {
        assert!(matches!(
            o.activation_forward_device_tracked(act, view(&x), &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            o.activation_backward_device_tracked(
                act,
                view(&x),
                DeviceMatrixLayout::RowMajor,
                view(&x),
                &token
            ),
            Err(BackendError::Unsupported(_))
        ));
    }
    let mut out = dev(&o, &[0.0; 6], &[2, 3]);
    assert!(matches!(
        o.activation_forward_device_into_tracked(Activation::Tanh, view(&x), &mut out, &token),
        Err(BackendError::Unsupported(_))
    ));
    // 形状不一致（src の論理形が g と違う）は型付きエラー。
    let bad = dev(&o, &[0.5; 6], &[3, 2]);
    assert!(
        o.activation_backward_device_tracked(
            Activation::Tanh,
            view(&x),
            DeviceMatrixLayout::RowMajor,
            view(&bad),
            &token
        )
        .is_err()
    );
    let empty = dev(&o, &[], &[0, 4]);
    let y = o
        .activation_forward_device_tracked(Activation::Gelu, view(&empty), &token)
        .unwrap();
    assert_eq!(y.shape(), &[0, 4]);
}
