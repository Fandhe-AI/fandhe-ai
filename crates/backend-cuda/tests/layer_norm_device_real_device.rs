//! `CudaBackendOps::layer_norm_forward_device_*`・`layer_norm_backward_device_*` の実機必須テスト
//! （イシュー #4505。親 #4487。承認済み移設 CU-3・CU-4・CU-5。
//! `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §18）。
//!
//! ```sh
//! cargo test -p fandhe-ai-backend-cuda --release --test layer_norm_device_real_device -- --ignored --nocapture
//! ```
//!
//! # 判定
//! 比較先は同じ `CudaBackendOps` を使う Tape（`Var::layer_norm` → `backward`。forward は
//! `BackendOps::layer_norm`、backward は `BackendOps::layer_norm_backward` 経由で、部品と同じ
//! カーネルへ到達する）の値・dx・dγ・dβ。`loss = sum(y * DY)` で上流勾配がちょうど `DY` になるので、
//! 部品へ同じ `DY` を渡し `to_bits()` の完全一致（NaN はクラス一致）で比べる。tolerance・baseline は
//! 変えない。本テストは部品単体の同一デバイス比較で、チェーン全体の比較は
//! `facade` の `train_step_chain_layer_norm_tests_4387`（`cuda` モジュール）に置く。
//! ローカル GPU での参考実行は「実機検証済み」とは扱わない（正式な記録は #4509）。

use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_cuda::CudaBackendOps;
use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView};
use fandhe_ai_tensor_core::{
    BackendError, BackendOps, DeviceMatrixLayout, DispatchFailureCell, Tensor,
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

fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
    DeviceBufferView::new(b, 0, b.shape()).unwrap()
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

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

/// 相殺・NaN・inf・-0.0・大きい値を含む行つきの入力。
fn tricky_x(rows: usize, hidden: usize) -> Vec<f32> {
    let mut x = fill(5, rows * hidden);
    if hidden >= 4 && rows >= 3 {
        x[..4].copy_from_slice(&[1e30, 1.0, -1e30, 0.0]);
        x[hidden] = f32::NAN;
        x[2 * hidden + 1] = f32::INFINITY;
    }
    if hidden >= 2 && rows >= 1 {
        x[rows * hidden - 1] = -0.0;
        x[rows * hidden - 2] = 2e20;
    }
    x
}

/// 同一デバイスの Tape の forward 値。
fn tape_forward(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Vec<f32> {
    let tape = Tape::new_with_ops(Box::new(ops()));
    let xv = tape.var(&Tensor::new(x.to_vec(), &[rows, hidden]).unwrap());
    let wv = w.map(|w| tape.var(&Tensor::new(w.to_vec(), &[hidden]).unwrap()));
    let bv = b.map(|b| tape.var(&Tensor::new(b.to_vec(), &[hidden]).unwrap()));
    let y = xv.layer_norm(wv.as_ref(), bv.as_ref(), eps).unwrap();
    y.value().contiguous().as_slice().unwrap().to_vec()
}

/// 同一デバイスの Tape の LayerNorm 逆伝播（dx・dγ・dβ）。上流勾配は `dy`。
fn tape_backward(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    dy: &[f32],
    rows: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let tape = Tape::new_with_ops(Box::new(ops()));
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

/// hidden が 32 未満・32・32 超・奇数、rows が 1 と複数。
const SHAPES: [(usize, usize); 8] = [
    (1, 1),
    (1, 4),
    (3, 8),
    (5, 33),
    (4, 70),
    (9, 5),
    (2, 32),
    (1, 257),
];

#[test]
#[ignore = "CUDA 実機必須"]
fn forward_matches_tape_bit_exact() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for &(rows, hidden) in &SHAPES {
        for (has_w, has_b) in [(true, true), (true, false), (false, true), (false, false)] {
            let x = tricky_x(rows, hidden);
            let w = fill(11, hidden);
            let b = fill(12, hidden);
            let reference = tape_forward(
                &x,
                has_w.then_some(w.as_slice()),
                has_b.then_some(b.as_slice()),
                rows,
                hidden,
                1e-5,
            );
            let (xd, wd, bd) = (
                dev(&o, &x, &[rows, hidden]),
                dev(&o, &w, &[hidden]),
                dev(&o, &b, &[hidden]),
            );
            let wv = has_w.then(|| view(&wd));
            let bv = has_b.then(|| view(&bd));
            let tag = format!("{rows}x{hidden} w={has_w} b={has_b}");
            let alloc = o
                .layer_norm_forward_device_tracked(view(&xd), wv, bv, 1e-5, &token)
                .unwrap();
            assert_eq!(alloc.shape(), [rows, hidden]);
            let alloc_v = read(&o, &alloc);
            assert_bits(&alloc_v, &reference, &format!("{tag} alloc"));
            // `_into` 版: 既存の内容を読まず全要素を上書きする（NaN で埋めた出力先でも結果が同じ）。
            let mut out = dev(&o, &vec![f32::NAN; rows * hidden], &[rows, hidden]);
            o.layer_norm_forward_device_into_tracked(view(&xd), wv, bv, 1e-5, &mut out, &token)
                .unwrap();
            assert_bits(&read(&o, &out), &alloc_v, &format!("{tag} into == alloc"));
            assert_bits(&read(&o, &out), &reference, &format!("{tag} into"));
        }
    }
    assert!(!token.is_set());
}

/// 比較の感度: 参照を 1 要素変えると不一致が検出される（bit 比較が空振りしていないことの確認）。
#[test]
#[ignore = "CUDA 実機必須"]
fn comparison_detects_a_single_element_change() {
    let (rows, hidden) = (3usize, 8usize);
    let x = fill(5, rows * hidden);
    let mut reference = tape_forward(&x, None, None, rows, hidden, 1e-5);
    let o = ops();
    let token = DispatchFailureCell::new();
    let xd = dev(&o, &x, &[rows, hidden]);
    let part = read(
        &o,
        &o.layer_norm_forward_device_tracked(view(&xd), None, None, 1e-5, &token)
            .unwrap(),
    );
    assert!(part.iter().zip(&reference).all(|(a, b)| same(a, b)));
    reference[7] = f32::from_bits(reference[7].to_bits() ^ 1);
    assert!(!part.iter().zip(&reference).all(|(a, b)| same(a, b)));
}

/// weight・bias が連結バッファの非 0 offset にある view でも、同じ結果になる。
#[test]
#[ignore = "CUDA 実機必須"]
fn forward_accepts_offset_views_for_weight_and_bias() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (5usize, 33usize);
    let x = tricky_x(rows, hidden);
    let w = fill(11, hidden);
    let b = fill(12, hidden);
    let reference = tape_forward(&x, Some(&w), Some(&b), rows, hidden, 1e-5);
    // 連結バッファ `[pad(3), w, pad(5), b, pad(2)]`。
    let mut cat = vec![9.0f32; 3];
    cat.extend_from_slice(&w);
    cat.extend(vec![9.0f32; 5]);
    cat.extend_from_slice(&b);
    cat.extend(vec![9.0f32; 2]);
    let cat_d = dev(&o, &cat, &[cat.len()]);
    let hshape = [hidden];
    let wv = DeviceBufferView::new(&cat_d, 3, &hshape).unwrap();
    let bv = DeviceBufferView::new(&cat_d, 3 + hidden + 5, &hshape).unwrap();
    let xd = dev(&o, &x, &[rows, hidden]);
    let y = o
        .layer_norm_forward_device_tracked(view(&xd), Some(wv), Some(bv), 1e-5, &token)
        .unwrap();
    assert_bits(&read(&o, &y), &reference, "offset views");
}

fn layouts() -> [DeviceMatrixLayout; 2] {
    [DeviceMatrixLayout::RowMajor, DeviceMatrixLayout::Transposed]
}

/// dγ・dβ を勾配連結バッファのどこへ置くか（前・後・逆順）。
fn placements(hidden: usize) -> [(usize, usize); 2] {
    // (dw_off, db_off)。2 つ目は db が dw より前の逆順。
    [(3, 3 + hidden + 2), (3 + hidden + 2, 3)]
}

#[test]
#[ignore = "CUDA 実機必須"]
fn backward_matches_tape_bit_exact() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for &(rows, hidden) in &SHAPES {
        for (has_w, has_b) in [(true, true), (true, false), (false, true), (false, false)] {
            for layout in layouts() {
                for (dw_off, db_off) in placements(hidden) {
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
                    let xd = dev(&o, &x, &[rows, hidden]);
                    let wd = dev(&o, &w, &[hidden]);
                    // g は格納形。Transposed は格納 [hidden, rows] の転置を論理 [rows, hidden] として読む。
                    let gd = match layout {
                        DeviceMatrixLayout::Transposed => {
                            dev(&o, &transpose(&dy, rows, hidden), &[hidden, rows])
                        }
                        _ => dev(&o, &dy, &[rows, hidden]),
                    };
                    // grad の前後・間に番兵を置き、offset 範囲の外が変わらないことを見る。
                    let lo = dw_off.min(db_off);
                    let hi = dw_off.max(db_off);
                    let total = hi + hidden + 3;
                    let sentinel = f32::from_bits(0x7fc0_dead);
                    let mut grad = dev(&o, &vec![sentinel; total], &[total]);
                    let dx = o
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
                    let tag = format!("{rows}x{hidden} w={has_w} b={has_b} {layout:?} dw@{dw_off}");
                    assert_bits(&read(&o, &dx), &rdx, &format!("{tag} dx"));
                    let g = read(&o, &grad);
                    let untouched = |r: std::ops::Range<usize>| {
                        g[r].iter().all(|v| v.to_bits() == sentinel.to_bits())
                    };
                    assert!(untouched(0..lo), "{tag}: before");
                    assert!(untouched(lo + hidden..hi), "{tag}: between");
                    assert!(untouched(hi + hidden..total), "{tag}: after");
                    if has_w {
                        assert_bits(
                            &g[dw_off..dw_off + hidden],
                            &rdw.clone().unwrap(),
                            &format!("{tag} dw"),
                        );
                    } else {
                        assert!(untouched(dw_off..dw_off + hidden), "{tag}: dw untouched");
                    }
                    if has_b {
                        assert_bits(
                            &g[db_off..db_off + hidden],
                            &rdb.clone().unwrap(),
                            &format!("{tag} db"),
                        );
                    } else {
                        assert!(untouched(db_off..db_off + hidden), "{tag}: db untouched");
                    }

                    // `_into` 版（dx の出力先を NaN で埋めても同じ結果）と、grad の上書き（加算ではない）。
                    let mut out = dev(&o, &vec![f32::NAN; rows * hidden], &[rows, hidden]);
                    o.layer_norm_backward_device_into_tracked(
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
                    assert_bits(&read(&o, &out), &rdx, &format!("{tag} dx into"));
                    assert_bits(
                        &read(&o, &grad),
                        &g,
                        &format!("{tag} grad overwritten (not accumulated)"),
                    );
                }
            }
        }
    }
    assert!(!token.is_set());
}

/// 検査エラーでは `out`・`grad` が一切変わらず、panic せず型付きエラーになる（REQ-8・A03）。
#[test]
#[ignore = "CUDA 実機必須"]
fn invalid_arguments_are_rejected_before_any_write() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let (rows, hidden) = (3usize, 4usize);
    let x = dev(&o, &fill(1, rows * hidden), &[rows, hidden]);
    let w = dev(&o, &fill(2, hidden), &[hidden]);
    let g = dev(&o, &fill(3, rows * hidden), &[rows, hidden]);
    let sentinel = 7.0f32;
    let total = 3 * hidden;
    let mk_grad = || dev(&o, &vec![sentinel; total], &[total]);
    let mut out = dev(&o, &vec![sentinel; rows * hidden], &[rows, hidden]);
    let rm = DeviceMatrixLayout::RowMajor;

    // forward: rank 違い・eps・weight の長さ。
    let rank1 = dev(&o, &[0.0; 4], &[4]);
    assert!(matches!(
        o.layer_norm_forward_device_tracked(view(&rank1), None, None, 1e-5, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    for eps in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            o.layer_norm_forward_device_into_tracked(view(&x), None, None, eps, &mut out, &token),
            Err(BackendError::InvalidArgument(_))
        ));
    }
    let bad_w = dev(&o, &[1.0; 3], &[3]);
    assert!(matches!(
        o.layer_norm_forward_device_tracked(view(&x), Some(view(&bad_w)), None, 1e-5, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    // 出力先の shape 違い。
    let mut bad_out = dev(&o, &[sentinel; 6], &[2, 3]);
    assert!(matches!(
        o.layer_norm_forward_device_into_tracked(view(&x), None, None, 1e-5, &mut bad_out, &token),
        Err(BackendError::ShapeMismatch(_))
    ));
    assert!(read(&o, &out).iter().all(|v| *v == sentinel));
    assert!(read(&o, &bad_out).iter().all(|v| *v == sentinel));
    // CPU 常駐バッファ（device 不一致）。
    let cpu_mem = fandhe_ai_backend_cpu::CpuMemory::new();
    let cpu_x = fandhe_ai_tensor_core::buffer::MemoryOps::upload(
        &cpu_mem,
        &Tensor::new(vec![1.0; rows * hidden], &[rows, hidden]).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        o.layer_norm_forward_device_tracked(view(&cpu_x), None, None, 1e-5, &token),
        Err(BackendError::DeviceMismatch)
    ));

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
        let r = o.layer_norm_backward_device_into_tracked(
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
            read(&o, &grad).iter().all(|v| *v == sentinel),
            "{name}: grad"
        );
        assert!(read(&o, &out).iter().all(|v| *v == sentinel), "{name}: out");
    }
    // g の論理形が x と合わない（Transposed なのに行優先の形）。
    let mut grad = mk_grad();
    let r = o.layer_norm_backward_device_tracked(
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
    assert!(read(&o, &grad).iter().all(|v| *v == sentinel));
    // eps。
    let r = o.layer_norm_backward_device_tracked(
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
    assert!(read(&o, &grad).iter().all(|v| *v == sentinel));
    assert!(!token.is_set());
}

/// 空形状（`rows == 0`）: 確保版は空の dx を返し dγ・dβ をゼロで上書きする。`_into` 版は確保版へ任せる
/// 合図の `Unsupported`（grad は触らない）。
#[test]
#[ignore = "CUDA 実機必須"]
fn empty_rows_follow_the_empty_shape_contract() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let hidden = 4usize;
    let x = dev(&o, &[], &[0, hidden]);
    let g = dev(&o, &[], &[0, hidden]);
    let w = dev(&o, &fill(2, hidden), &[hidden]);
    let mut grad = dev(&o, &vec![9.0; 2 * hidden], &[2 * hidden]);
    let mut out = dev(&o, &[], &[0, hidden]);
    let r = o.layer_norm_backward_device_into_tracked(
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
    assert!(read(&o, &grad).iter().all(|v| *v == 9.0));
    let dx = o
        .layer_norm_backward_device_tracked(
            view(&x),
            Some(view(&w)),
            view(&g),
            DeviceMatrixLayout::RowMajor,
            1e-5,
            &mut grad,
            Some(0),
            Some(hidden),
            &token,
        )
        .unwrap();
    assert_eq!(dx.shape(), [0, hidden]);
    assert!(read(&o, &grad).iter().all(|v| *v == 0.0));
    // forward の空形状: 確保版は空バッファ、`_into` 版は `Unsupported`。
    let y = o
        .layer_norm_forward_device_tracked(view(&x), None, None, 1e-5, &token)
        .unwrap();
    assert_eq!(y.shape(), [0, hidden]);
    let mut yo = dev(&o, &[], &[0, hidden]);
    assert!(matches!(
        o.layer_norm_forward_device_into_tracked(view(&x), None, None, 1e-5, &mut yo, &token),
        Err(BackendError::Unsupported(_))
    ));
}

/// 同じ部品を異なる形状で繰り返し呼ぶ（scratch の grow-only 拡張と退避を通る）。結果は毎回 Tape と一致する。
#[test]
#[ignore = "CUDA 実機必須"]
fn repeated_calls_with_growing_shapes_stay_bit_exact() {
    let o = ops();
    let token = DispatchFailureCell::new();
    for &(rows, hidden) in &[(2usize, 4usize), (8, 40), (3, 8), (16, 130), (2, 4)] {
        let x = tricky_x(rows, hidden);
        let w = fill(11, hidden);
        let dy = fill(13, rows * hidden);
        let (rdx, rdw, _) = tape_backward(&x, Some(&w), None, &dy, rows, hidden, 1e-5);
        let xd = dev(&o, &x, &[rows, hidden]);
        let wd = dev(&o, &w, &[hidden]);
        let gd = dev(&o, &transpose(&dy, rows, hidden), &[hidden, rows]);
        let mut grad = dev(&o, &vec![0.0; hidden], &[hidden]);
        let dx = o
            .layer_norm_backward_device_tracked(
                view(&xd),
                Some(view(&wd)),
                view(&gd),
                DeviceMatrixLayout::Transposed,
                1e-5,
                &mut grad,
                Some(0),
                None,
                &token,
            )
            .unwrap();
        assert_bits(&read(&o, &dx), &rdx, &format!("{rows}x{hidden} dx"));
        assert_bits(
            &read(&o, &grad),
            &rdw.unwrap(),
            &format!("{rows}x{hidden} dw"),
        );
    }
}

/// affine なし（weight・dw・db ともなし）では grad を使わないので、空の grad ハンドル（`storage: None`）でも
/// 成功する（PR #4543 レビュー指摘）。rows == 0 の経路と非空の経路の両方を確かめる。
#[test]
#[ignore = "CUDA 実機必須"]
fn no_affine_backward_accepts_an_empty_grad_buffer() {
    let o = ops();
    let token = DispatchFailureCell::new();
    let hidden = 4usize;
    let x = dev(&o, &[], &[0, hidden]);
    let g = dev(&o, &[], &[0, hidden]);
    let mut grad = dev(&o, &[], &[0]);
    let dx = o
        .layer_norm_backward_device_tracked(
            view(&x),
            None,
            view(&g),
            DeviceMatrixLayout::RowMajor,
            1e-5,
            &mut grad,
            None,
            None,
            &token,
        )
        .unwrap();
    assert_eq!(dx.shape(), [0, hidden]);
    // 非空: Tape（affine なし）と dx が bit 一致する。
    let rows = 3usize;
    let xv = tricky_x(rows, hidden);
    let dy = fill(5, rows * hidden);
    let (rdx, _, _) = tape_backward(&xv, None, None, &dy, rows, hidden, 1e-5);
    let xd = dev(&o, &xv, &[rows, hidden]);
    let gd = dev(&o, &dy, &[rows, hidden]);
    let dx = o
        .layer_norm_backward_device_tracked(
            view(&xd),
            None,
            view(&gd),
            DeviceMatrixLayout::RowMajor,
            1e-5,
            &mut grad,
            None,
            None,
            &token,
        )
        .unwrap();
    assert_bits(&read(&o, &dx), &rdx, "no-affine dx");
}
