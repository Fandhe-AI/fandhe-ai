//! tape の `Op::Conv2d` VJP の常駐 backward 経路（`MetalBackendOps::conv2d_backward_prefers_resident` が
//! `true`。設計 `docs/metal-conv-backward-tape-resident-design.md` §4）の実機テスト。macOS 実機でのみ
//! コンパイル・実行する（`#![cfg(target_os = "macos")]` + 全テスト `#[ignore]`）。
//!
//! # 判定
//! 比較先は同一デバイスの従来合成（`conv2d_backward_device_real_device.rs` の `reference()` と同じ
//! im2col → `gemm_batched_fp32_strict` → f64 縮約 → col2im）。dX・dW・db を `to_bits()` で比べる（NaN はクラス一致）。
//! bit 不一致でも tolerance は緩めない。その構成を常駐から外すか所有者へ戻す。
//!
//! # 未検証
//! 作成時点で Metal 実機では実行していない（Mac mini で別途実行する）。
//!
//! 実行: `cargo test -p fandhe-ai-backend-metal --release --test conv2d_backward_resident_real_device -- --ignored --nocapture --test-threads=1`
//!
//! # 統合 GEMM 経路（#5040）
//! Cout と K_g が 8 の倍数・groups 1・weight の offset が 4 の倍数の形は、従来の SIMT の経路ではなく k-major
//! im2col → 本番 simdgroup GEMM → 並べ替えの経路を通る（`MetalBackendOps` の切り替えは既定 ON）。この経路との
//! bit 一致は M4・macOS 27.0.1 での観測で、構成からの保証ではない。不一致の機種では判定を緩めず、新経路を
//! その機種から外すか所有者へ戻す。新旧の比較・ルートカウンタ・特殊値は crate 内の
//! `conv_simdgroup_real_device_tests_5040` が担う。

#![cfg(target_os = "macos")]

use bench_harness::rng::Xorshift64Star;
use fandhe_ai_autodiff::Tape;
use fandhe_ai_backend_metal::MetalBackendOps;
use fandhe_ai_tensor_core::grad_reduce_ref::{bias_grad_rows_f64, reduce_axes_to_target_f64};
use fandhe_ai_tensor_core::{BackendOps, Conv2dParams, Tensor, conv2d_out_shape, im2col_out_shape};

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

fn assert_bits(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
    let bad: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| !(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())))
        .map(|(i, (x, y))| (i, *x, *y))
        .collect();
    assert!(
        bad.is_empty(),
        "{ctx}: {} 要素が bit 不一致（最初の 3 件: {:?}）",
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
    groups: usize,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { n: 1, cin: 2, h: 6, w: 6, cout: 3, k: [3, 3], stride: [1, 1], pad: [1, 1], groups: 1 },
    Case { n: 4, cin: 3, h: 9, w: 7, cout: 5, k: [3, 2], stride: [2, 1], pad: [1, 2], groups: 1 },
    Case { n: 3, cin: 4, h: 8, w: 11, cout: 6, k: [2, 3], stride: [1, 3], pad: [2, 0], groups: 2 },
    // conv1d 形（C3 相当）k = 3 / 5 / 7。
    Case { n: 1, cin: 2, h: 1, w: 64, cout: 4, k: [1, 3], stride: [1, 1], pad: [0, 1], groups: 1 },
    Case { n: 8, cin: 4, h: 1, w: 64, cout: 8, k: [1, 5], stride: [1, 1], pad: [0, 2], groups: 1 },
    Case { n: 8, cin: 4, h: 1, w: 64, cout: 8, k: [1, 7], stride: [1, 2], pad: [0, 3], groups: 1 },
];

/// 従来合成の dX・dW・db。
fn reference(
    ops: &MetalBackendOps,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    g: &Tensor<f32>,
    p: &Conv2dParams,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ims = im2col_out_shape(x.shape(), p).unwrap();
    let (groups, k_g, p_len) = (ims[1], ims[2], ims[3]);
    let (n, cout) = (x.shape()[0], w.shape()[0]);
    let cout_g = cout / groups;
    let g4 = g.contiguous().reshape(&[n, groups, cout_g, p_len]).unwrap();
    let col_t = ops.im2col(x, p).unwrap().transpose(2, 3).unwrap();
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
    let rows = g
        .permute(&[0, 2, 3, 1])
        .unwrap()
        .contiguous()
        .reshape(&[n * p_len, cout])
        .unwrap();
    let db = bias_grad_rows_f64(rows.as_slice().unwrap(), n * p_len, cout).unwrap();
    let w_mat_t = w
        .contiguous()
        .reshape(&[groups, cout_g, k_g])
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let d_col = ops.gemm_batched_fp32_strict(&w_mat_t, &g4).unwrap();
    let dx = ops
        .col2im(&d_col, x.shape(), p)
        .unwrap()
        .contiguous()
        .as_slice()
        .unwrap()
        .to_vec();
    (dx, dw, db)
}

/// `Tape::backward`（Metal。能力ゲート `true` で常駐経路）の dX・dW・db。上流勾配は `g`。
fn tape_backward(
    c: &Case,
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    g: &Tensor<f32>,
    bias: &[f32],
    with_bias: bool,
) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
    let tape = Tape::new_with_ops(Box::new(MetalBackendOps::new()));
    let xv = tape.var(x);
    let wv = tape.var(w);
    let bv = with_bias.then(|| tape.var(&Tensor::new(bias.to_vec(), &[c.cout]).unwrap()));
    let y = xv
        .conv2d(&wv, bv.as_ref(), c.stride, c.pad, [1, 1], c.groups)
        .unwrap();
    let gv = tape.var_no_grad(g);
    let loss = y.mul(&gv).unwrap().sum(None).unwrap();
    let grads = tape.backward(&loss).unwrap();
    let get = |v: &fandhe_ai_autodiff::Var<'_>| {
        grads
            .get(v)
            .unwrap()
            .map(|t| t.contiguous().as_slice().unwrap().to_vec())
    };
    (
        get(&xv).unwrap(),
        get(&wv).unwrap(),
        bv.as_ref().and_then(get),
    )
}

fn run(special: bool) {
    let _guard = serialize();
    let ops = MetalBackendOps::new();
    assert!(ops.conv2d_backward_prefers_resident());
    for (ci, c) in CASES.iter().enumerate() {
        let p = Conv2dParams::new(c.k, c.stride, c.pad, [1, 1], c.groups).unwrap();
        let x = Tensor::new(
            rand_vec(11 + ci as u64, c.n * c.cin * c.h * c.w),
            &[c.n, c.cin, c.h, c.w],
        )
        .unwrap();
        let w_shape = [c.cout, c.cin / c.groups, c.k[0], c.k[1]];
        let mut wd = rand_vec(23 + ci as u64, w_shape.iter().product());
        let os = conv2d_out_shape(x.shape(), &w_shape, &p).unwrap();
        let mut gd = rand_vec(41 + ci as u64, os.iter().product());
        if special {
            wd[0] = -0.0;
            wd[1] = f32::NAN;
            gd[2] = -0.0;
            gd[3] = f32::NAN;
        }
        let w = Tensor::new(wd, &w_shape).unwrap();
        let g = Tensor::new(gd, &os).unwrap();
        let (rdx, rdw, rdb) = reference(&ops, &x, &w, &g, &p);
        let bias = rand_vec(7, c.cout);
        for with_bias in [false, true] {
            let ctx = format!("case={ci} bias={with_bias} special={special}");
            let (dx, dw, db) = tape_backward(c, &x, &w, &g, &bias, with_bias);
            assert_bits(&dx, &rdx, &format!("{ctx} dX"));
            assert_bits(&dw, &rdw, &format!("{ctx} dW"));
            if let Some(db) = db {
                assert_bits(&db, &rdb, &format!("{ctx} db"));
            }
        }
    }
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tape_conv2d_backward_resident_matches_composition_bitwise() {
    run(false);
}

#[test]
#[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
fn tape_conv2d_backward_resident_special_values_match_composition() {
    run(true);
}
