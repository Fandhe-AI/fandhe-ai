//! `fandhe_ai_backend_cpu::{softmax, rmsnorm}` と `onnx-interop` 素朴実装の数値一致検証。
//!
//! - 素朴実装（`ops::softmax`・`ops::layer_normalization`）側のコードは変更しない。
//! - 判定式・許容誤差は `fandhe_ai_backend_cpu::parity`（REQ-2 統一複合判定）を唯一の
//!   参照とし再定義しない（`.claude/rules/coding-rust.md`）。
//!
//! ## softmax
//! `run_softmax_f32`（行方向 2 次元入口）と `ops::softmax`（`axis = -1`）を突き合わせる。
//!
//! ## RMSNorm と LayerNorm の等価条件
//! `layer_normalization` は平均減算を含むため、一般入力では RMSNorm と数学的に一致しない。
//! 行平均 0 に正規化した入力なら `var = mean(X^2)` となり、`bias = None`・`scale = w`・
//! 同一 `eps` の条件でだけ両実装が一致する。この条件でのみ一致を検証する。

// 決定的シード PRNG は `support::Xorshift64Star` を使う（理由は `tests/support/mod.rs` 冒頭）。
mod support;

use fandhe_ai_backend_cpu::parity::assert_parity;
use fandhe_ai_backend_cpu::rmsnorm::run_rmsnorm_f32;
use fandhe_ai_backend_cpu::softmax::run_softmax_f32;
use fandhe_ai_onnx_interop::ops::{LayerNormAttrs, layer_normalization, softmax};
use fandhe_ai_tensor_core::Tensor;
use support::Xorshift64Star;

#[test]
fn cpu_softmax_matches_onnx_naive_softmax_2d() {
    let rows = 5usize;
    let cols = 37usize; // NEON 4 要素幅の非倍数を含める。
    let x_data = Xorshift64Star::new(1234).fill_vec(rows * cols);

    let actual = run_softmax_f32(&x_data, rows, cols).unwrap();

    let x_tensor = Tensor::new(x_data, &[rows, cols]).unwrap();
    let expected_tensor = softmax(&x_tensor, -1).unwrap();
    let expected = expected_tensor.contiguous();
    let expected_slice = expected.as_slice().unwrap();

    assert_parity(
        "fandhe_ai_backend_cpu::softmax vs fandhe_ai_onnx_interop::ops::softmax (2D, axis=-1)",
        &actual,
        expected_slice,
    );
}

#[test]
fn cpu_softmax_matches_onnx_naive_softmax_3d() {
    let dims = [2usize, 3, 17];
    let numel: usize = dims.iter().product();
    let x_data = Xorshift64Star::new(4321).fill_vec(numel);

    let rows = dims[0] * dims[1];
    let cols = dims[2];
    let actual = run_softmax_f32(&x_data, rows, cols).unwrap();

    let x_tensor = Tensor::new(x_data, &dims).unwrap();
    let expected_tensor = softmax(&x_tensor, -1).unwrap();
    let expected = expected_tensor.contiguous();
    let expected_slice = expected.as_slice().unwrap();

    assert_parity(
        "fandhe_ai_backend_cpu::softmax vs fandhe_ai_onnx_interop::ops::softmax (3D, axis=-1)",
        &actual,
        expected_slice,
    );
}

/// 行平均 0 へ正規化した入力を生成する（RMSNorm-LayerNorm 等価条件。
/// モジュール冒頭コメント参照）。
fn zero_mean_rows(seed: u64, rows: usize, cols: usize) -> Vec<f32> {
    let raw = Xorshift64Star::new(seed).fill_vec(rows * cols);
    let mut out = vec![0.0f32; raw.len()];
    for (out_row, in_row) in out.chunks_mut(cols).zip(raw.chunks(cols)) {
        let mean: f32 = in_row.iter().sum::<f32>() / cols as f32;
        for (o, &v) in out_row.iter_mut().zip(in_row.iter()) {
            *o = v - mean;
        }
    }
    out
}

#[test]
fn cpu_rmsnorm_matches_onnx_layer_norm_under_zero_mean_equivalence() {
    let rows = 4usize;
    let cols = 33usize; // NEON 端要素を含む。
    let eps = 1e-5f32;

    let x_data = zero_mean_rows(9999, rows, cols);
    let w_data = Xorshift64Star::new(5555).fill_vec(cols);

    let actual = run_rmsnorm_f32(&x_data, Some(&w_data), eps, rows, cols).unwrap();

    let x_tensor = Tensor::new(x_data, &[rows, cols]).unwrap();
    let scale_tensor = Tensor::new(w_data, &[cols]).unwrap();
    let attrs = LayerNormAttrs {
        axis: -1,
        epsilon: eps,
    };
    let expected_tensor = layer_normalization(&x_tensor, &scale_tensor, None, &attrs).unwrap();
    let expected = expected_tensor.contiguous();
    let expected_slice = expected.as_slice().unwrap();

    assert_parity(
        "fandhe_ai_backend_cpu::rmsnorm vs fandhe_ai_onnx_interop::ops::layer_normalization (zero-mean equivalence)",
        &actual,
        expected_slice,
    );
}
