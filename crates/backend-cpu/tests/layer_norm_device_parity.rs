//! `CpuBackendOps::layer_norm_forward_device_*`・`layer_norm_backward_device_*` の受け入れ基準対応テスト
//! （イシュー #4387。決定記録 `docs/compat-gpu-fit-entry-decision.md` §10・§17）。
//!
//! # 判定
//! - forward: ホスト版 `CpuBackendOps::layer_norm`（Tape の forward が使う）と bit 一致（NaN のみクラス一致）。
//! - backward: CPU Tape の LayerNorm 逆伝播（`Var::layer_norm` → `backward`。`CpuBackendOps` は
//!   `layer_norm_backward` を上書きせず、autodiff のホスト参照 `layer_norm_vjp_rows` へ落ちる）の
//!   dx・dγ・dβ と bit 一致する。部品は同じ核 `tensor_core::row_norm_ref::layer_norm_vjp_rows` を共有する。
//! - 検査エラーでは `out`・`grad` が一切変わらない（panic しない。REQ-8・OWASP A03）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cpu::{CpuBackendOps, CpuMemory};
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
};

fn dev(mem: &CpuMemory, v: &[f32], shape: &[usize]) -> DeviceBuffer<f32> {
    mem.upload(&Tensor::new(v.to_vec(), shape).unwrap())
        .unwrap()
}

fn read(mem: &CpuMemory, b: &DeviceBuffer<f32>) -> Vec<f32> {
    mem.download(b)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec()
}

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
}

/// NaN のみクラス一致の bit 比較。
fn assert_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
            "{what} idx {i}: {x} vs {y}"
        );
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

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

/// 相殺・NaN・inf を含む行つきの入力。
fn tricky_x(rows: usize, hidden: usize) -> Vec<f32> {
    let mut x = fill(5, rows * hidden);
    if hidden >= 4 && rows >= 3 {
        x[..4].copy_from_slice(&[1e30, 1.0, -1e30, 0.0]);
        x[hidden] = f32::NAN;
        x[2 * hidden + 1] = f32::INFINITY;
    }
    x
}

/// Tape の LayerNorm 逆伝播（dx・dγ・dβ）。上流勾配は `dy`（`sum(y * dy)` の勾配）。
fn tape_backward(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    dy: &[f32],
    rows: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let tape = Tape::new_with_ops(Box::new(CpuBackendOps::new()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &[rows, hidden]).unwrap());
    let wv = w.map(|w| tape.var(&Tensor::new(w.to_vec(), &[hidden]).unwrap()));
    let bv = b.map(|b| tape.var(&Tensor::new(b.to_vec(), &[hidden]).unwrap()));
    let y = xv.layer_norm(wv.as_ref(), bv.as_ref(), eps).unwrap();
    let dyv = tape.var_no_grad(&Tensor::new(dy.to_vec(), &[rows, hidden]).unwrap());
    let loss = y.mul(&dyv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| {
        grads
            .get(v)
            .unwrap()
            .map(|t| t.contiguous().as_slice().unwrap().to_vec())
    };
    (
        get(&xv).unwrap(),
        wv.as_ref().and_then(get),
        bv.as_ref().and_then(get),
    )
}

const SHAPES: [(usize, usize); 6] = [(1, 1), (1, 4), (3, 8), (5, 33), (4, 70), (9, 5)];

#[test]
fn forward_matches_host_layer_norm_bit_exact() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for &(rows, hidden) in &SHAPES {
        for (has_w, has_b) in [(true, true), (true, false), (false, true), (false, false)] {
            let x = tricky_x(rows, hidden);
            let w = fill(11, hidden);
            let b = fill(12, hidden);
            let host = ops
                .layer_norm(
                    &Tensor::new(x.clone(), &[rows, hidden]).unwrap(),
                    has_w
                        .then(|| Tensor::new(w.clone(), &[hidden]).unwrap())
                        .as_ref(),
                    has_b
                        .then(|| Tensor::new(b.clone(), &[hidden]).unwrap())
                        .as_ref(),
                    1e-5,
                )
                .unwrap();
            let host = host.contiguous().as_slice().unwrap().to_vec();
            let (xd, wd, bd) = (
                dev(&mem, &x, &[rows, hidden]),
                dev(&mem, &w, &[hidden]),
                dev(&mem, &b, &[hidden]),
            );
            let wv = has_w.then(|| view(&wd));
            let bv = has_b.then(|| view(&bd));
            let alloc = ops
                .layer_norm_forward_device_tracked(view(&xd), wv, bv, 1e-5, &token)
                .unwrap();
            assert_eq!(alloc.shape(), [rows, hidden]);
            assert_bits(&read(&mem, &alloc), &host, "forward alloc");
            // `_into` 版: 既存の内容を読まず全要素を上書きする（NaN で埋めた出力先でも結果が同じ）。
            let mut out = dev(&mem, &vec![f32::NAN; rows * hidden], &[rows, hidden]);
            ops.layer_norm_forward_device_into_tracked(view(&xd), wv, bv, 1e-5, &mut out, &token)
                .unwrap();
            assert_bits(&read(&mem, &out), &host, "forward into");
        }
    }
    assert!(!token.is_set());
}

#[test]
fn backward_matches_tape_layer_norm_vjp_bit_exact() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    for &(rows, hidden) in &SHAPES {
        for (has_w, has_b) in [(true, true), (true, false), (false, true), (false, false)] {
            for layout in [DeviceMatrixLayout::RowMajor, DeviceMatrixLayout::Transposed] {
                let x = tricky_x(rows, hidden);
                let w = fill(11, hidden);
                let b = fill(12, hidden);
                let dy = fill(13, rows * hidden);
                let (rdx, rdw, rdb) = tape_backward(
                    &x,
                    has_w.then_some(w.as_slice()),
                    has_b.then_some(b.as_slice()),
                    &dy,
                    rows,
                    hidden,
                    1e-5,
                );
                let xd = dev(&mem, &x, &[rows, hidden]);
                let wd = dev(&mem, &w, &[hidden]);
                // g は格納形。Transposed は格納 [hidden, rows] の転置を論理 [rows, hidden] として読む。
                let gd = match layout {
                    DeviceMatrixLayout::Transposed => {
                        dev(&mem, &transpose(&dy, rows, hidden), &[hidden, rows])
                    }
                    _ => dev(&mem, &dy, &[rows, hidden]),
                };
                // grad の前後に番兵を置き、offset 範囲の外が変わらないことを見る。
                let (dw_off, db_off) = (3usize, 3 + hidden + 2);
                let total = db_off + hidden + 3;
                let sentinel = f32::from_bits(0x7fc0_dead);
                let mut grad = dev(&mem, &vec![sentinel; total], &[total]);
                let dx = ops
                    .layer_norm_backward_device_tracked(
                        view(&xd),
                        has_w.then(|| view(&wd)),
                        view(&gd),
                        layout,
                        1e-5,
                        &mut grad,
                        has_w.then_some(dw_off),
                        has_b.then_some(db_off),
                        &token,
                    )
                    .unwrap();
                let tag = format!("{rows}x{hidden} w={has_w} b={has_b} {layout:?}");
                assert_bits(&read(&mem, &dx), &rdx, &format!("{tag} dx"));
                let g = read(&mem, &grad);
                let untouched = |range: std::ops::Range<usize>| {
                    g[range].iter().all(|v| v.to_bits() == sentinel.to_bits())
                };
                assert!(untouched(0..dw_off), "{tag}: before dw");
                if has_w {
                    assert_bits(
                        &g[dw_off..dw_off + hidden],
                        &rdw.unwrap(),
                        &format!("{tag} dw"),
                    );
                } else {
                    assert!(untouched(dw_off..dw_off + hidden), "{tag}: dw untouched");
                }
                assert!(untouched(dw_off + hidden..db_off), "{tag}: between");
                if has_b {
                    assert_bits(
                        &g[db_off..db_off + hidden],
                        &rdb.unwrap(),
                        &format!("{tag} db"),
                    );
                } else {
                    assert!(untouched(db_off..db_off + hidden), "{tag}: db untouched");
                }
                assert!(untouched(db_off + hidden..total), "{tag}: after db");

                // `_into` 版（dx の出力先を NaN で埋めても同じ結果）と、grad の上書き（加算ではない）。
                let mut out = dev(&mem, &vec![f32::NAN; rows * hidden], &[rows, hidden]);
                ops.layer_norm_backward_device_into_tracked(
                    view(&xd),
                    has_w.then(|| view(&wd)),
                    view(&gd),
                    layout,
                    1e-5,
                    &mut grad,
                    has_w.then_some(dw_off),
                    has_b.then_some(db_off),
                    &mut out,
                    &token,
                )
                .unwrap();
                assert_bits(&read(&mem, &out), &rdx, &format!("{tag} dx into"));
                let g2 = read(&mem, &grad);
                assert_bits(
                    &g2,
                    &g,
                    &format!("{tag} grad overwritten (not accumulated)"),
                );
            }
        }
    }
    assert!(!token.is_set());
}

#[test]
fn invalid_arguments_are_rejected_before_any_write() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (3usize, 4usize);
    let x = dev(&mem, &fill(1, rows * hidden), &[rows, hidden]);
    let w = dev(&mem, &fill(2, hidden), &[hidden]);
    let g = dev(&mem, &fill(3, rows * hidden), &[rows, hidden]);
    let sentinel = 7.0f32;
    let total = 3 * hidden;
    let mk_grad = || dev(&mem, &vec![sentinel; total], &[total]);
    let mut out = dev(&mem, &vec![sentinel; rows * hidden], &[rows, hidden]);
    let rm = DeviceMatrixLayout::RowMajor;

    // forward: rank 違い・eps・weight の長さ。
    let rank1 = dev(&mem, &[0.0; 4], &[4]);
    assert!(matches!(
        ops.layer_norm_forward_device_tracked(view(&rank1), None, None, 1e-5, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    for eps in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            ops.layer_norm_forward_device_into_tracked(view(&x), None, None, eps, &mut out, &token),
            Err(BackendError::InvalidArgument(_))
        ));
    }
    let bad_w = dev(&mem, &[1.0; 3], &[3]);
    assert!(matches!(
        ops.layer_norm_forward_device_tracked(view(&x), Some(view(&bad_w)), None, 1e-5, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(read(&mem, &out).iter().all(|v| *v == sentinel));

    // backward: offset の不一致・範囲外・overflow・重なり・形状違い。いずれも grad・out は不変。
    let cases: Vec<(&str, Option<usize>, Option<usize>, bool)> = vec![
        ("dw_offset missing though weight is Some", None, None, true),
        (
            "dw_offset given though weight is None",
            Some(0),
            None,
            false,
        ),
        ("dw out of range", Some(total - hidden + 1), None, true),
        ("db out of range", Some(0), Some(total), true),
        ("offset overflow", Some(usize::MAX), None, true),
        ("db overflow", Some(0), Some(usize::MAX - 1), true),
        ("dw/db overlap", Some(0), Some(hidden - 1), true),
    ];
    for (name, dw, db, with_w) in cases {
        let mut grad = mk_grad();
        let r = ops.layer_norm_backward_device_into_tracked(
            view(&x),
            with_w.then(|| view(&w)),
            view(&g),
            rm,
            1e-5,
            &mut grad,
            dw,
            db,
            &mut out,
            &token,
        );
        assert!(
            matches!(r, Err(BackendError::InvalidArgument(_))),
            "{name}: {r:?}"
        );
        assert!(
            read(&mem, &grad).iter().all(|v| *v == sentinel),
            "{name}: grad"
        );
        assert!(
            read(&mem, &out).iter().all(|v| *v == sentinel),
            "{name}: out"
        );
    }
    // g の論理形が x と合わない（Transposed なのに行優先の形）。
    let mut grad = mk_grad();
    let r = ops.layer_norm_backward_device_tracked(
        view(&x),
        Some(view(&w)),
        view(&g),
        DeviceMatrixLayout::Transposed,
        1e-5,
        &mut grad,
        Some(0),
        None,
        &token,
    );
    assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    assert!(read(&mem, &grad).iter().all(|v| *v == sentinel));
    // eps。
    let r = ops.layer_norm_backward_device_tracked(
        view(&x),
        None,
        view(&g),
        rm,
        f32::NAN,
        &mut grad,
        None,
        None,
        &token,
    );
    assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    assert!(!token.is_set());
}

/// 空形状（`rows == 0`）: 確保版は空の dx を返し dγ・dβ をゼロで上書きする。`_into` 版は確保版へ任せる
/// 合図の `Unsupported`（grad は触らない）。
#[test]
fn empty_rows_follow_the_empty_shape_contract() {
    let ops = CpuBackendOps::new();
    let mem = CpuMemory::new();
    let token = DispatchFailureCell::new();
    let hidden = 4usize;
    let x = dev(&mem, &[], &[0, hidden]);
    let g = dev(&mem, &[], &[0, hidden]);
    let w = dev(&mem, &fill(2, hidden), &[hidden]);
    let mut grad = dev(&mem, &vec![9.0; hidden], &[hidden]);
    let mut out = dev(&mem, &[], &[0, hidden]);
    let r = ops.layer_norm_backward_device_into_tracked(
        view(&x),
        Some(view(&w)),
        view(&g),
        DeviceMatrixLayout::RowMajor,
        1e-5,
        &mut grad,
        Some(0),
        None,
        &mut out,
        &token,
    );
    assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    assert!(read(&mem, &grad).iter().all(|v| *v == 9.0));
    let dx = ops
        .layer_norm_backward_device_tracked(
            view(&x),
            Some(view(&w)),
            view(&g),
            DeviceMatrixLayout::RowMajor,
            1e-5,
            &mut grad,
            Some(0),
            None,
            &token,
        )
        .unwrap();
    assert_eq!(dx.shape(), [0, hidden]);
    assert!(read(&mem, &grad).iter().all(|v| *v == 0.0));
}
