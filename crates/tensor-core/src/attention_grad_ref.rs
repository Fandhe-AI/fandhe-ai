//! MultiheadAttention の逆伝播が使うホスト参照核（イシュー #4390 で `autodiff` から純移設）。
//!
//! # 役割
//! `softmax_vjp_rows`（`Op::Softmax` の VJP 本体）と `bias_grad_rows_f64`（bias 勾配の行方向 `f64` 縮約）
//! の 2 関数を 1 か所に置く。呼び出し元は 2 系統で、同じ核を共有して CPU の bit 一致を構造で保つ
//! （新しい縮約の核を別に書かない。`row_norm_ref` と同じ方針）:
//! - `fandhe_ai_autodiff`: `grad::softmax_vjp_along`・`eval::reduce_bias_grad_rows`（Tape の逆伝播。
//!   テンソルのホスト実体化と形状検査はそちらに残り、数値部分だけをここへ委譲する）
//! - `fandhe_ai_backend_cpu`: 常駐チェーンの MultiheadAttention backward 部品
//!   （`BackendOps::multihead_attention_backward_device_tracked`）
//!
//! # 契約
//! 関数本体は移設前と逐語で同一（数値は不変）。縮約は `.claude/rules/coding-rust.md` の f64 契約に従う
//! （softmax の内積は要素積を `f32` で確定してから `f64` へ昇格、bias 勾配は要素を直接 `f64` へ昇格し、
//! 最終書き出しは 1 回だけ `f32` へ丸める）。`autodiff` へ依存できない `backend-cpu` が呼べるよう
//! `tensor-core` に置く。

/// `Op::Softmax` の VJP 本体: `dx = y ⊙ (g − Σ_axis(g ⊙ y))`（`y`＝softmax の出力）。
///
/// `y`・`g` は `shape` の行優先連続データ。縮約は f64 アキュムレータで、要素積 `g * y` は `f32` で確定
/// してから昇格し、`g` からの減算・`y` との最終乗算まで `f64` で保持して最後に 1 回だけ `f32` へ丸める
/// （有限入力でも中間が overflow しない）。`shape` に 0 が含まれる場合は部分積の overflow を避けるため
/// 空の結果を返す。`axis` が範囲外・データ長が `shape` と合わない場合も panic せず空を返す。
pub fn softmax_vjp_rows(y: &[f32], g: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
    if shape.contains(&0) || axis >= shape.len() {
        return Vec::new();
    }
    let outer: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let expected = outer
        .checked_mul(axis_len)
        .and_then(|v| v.checked_mul(inner));
    if expected != Some(y.len()) || y.len() != g.len() {
        return Vec::new();
    }
    let mut out = vec![0f32; y.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut dot_acc: f64 = 0.0;
            for a in 0..axis_len {
                let idx = (o * axis_len + a) * inner + i;
                let term = g[idx] * y[idx];
                dot_acc += term as f64;
            }
            for a in 0..axis_len {
                let idx = (o * axis_len + a) * inner + i;
                let d = (y[idx] as f64) * (g[idx] as f64 - dot_acc);
                out[idx] = d as f32;
            }
        }
    }
    out
}

/// bias 勾配の行方向縮約: 行優先 `[m, n]` の `data` を行 `0..m` で `f64` 逐次和し、列ごとに 1 回だけ
/// `f32` へ丸めて返す（`eval::reduce_bias_grad_rows` の数値核。`Op::Add` の bias パターンの VJP が使う）。
///
/// `m == 1` は縮約せず直接コピーして `-0.0` 等の符号付きゼロを保つ（`0.0 + (-0.0) == +0.0` になるのを
/// 避ける）。`data.len() != m * n` のときは panic せず空を返す。
pub fn bias_grad_rows_f64(data: &[f32], m: usize, n: usize) -> Vec<f32> {
    if m.checked_mul(n) != Some(data.len()) {
        return Vec::new();
    }
    if m == 1 {
        return data[0..n].to_vec();
    }
    let mut acc = vec![0f64; n];
    for row in 0..m {
        for (col, a) in acc.iter_mut().enumerate() {
            *a += f64::from(data[row * n + col]);
        }
    }
    acc.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_vjp_large_upstream_does_not_overflow() {
        let out = softmax_vjp_rows(&[0.25, 0.75], &[3e38, -3e38], &[1, 2], 1);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((out[0] - 1.125e38).abs() < 1e33);
    }

    #[test]
    fn softmax_vjp_rejects_degenerate_inputs_without_panic() {
        assert!(softmax_vjp_rows(&[], &[], &[0, 3], 1).is_empty());
        assert!(softmax_vjp_rows(&[1.0], &[1.0], &[1], 5).is_empty());
        assert!(softmax_vjp_rows(&[1.0, 2.0], &[1.0], &[2], 0).is_empty());
    }

    #[test]
    fn bias_grad_rows_keeps_signed_zero_for_single_row_and_sums_in_f64() {
        let one = bias_grad_rows_f64(&[-0.0, 1.0], 1, 2);
        assert_eq!(one[0].to_bits(), (-0.0f32).to_bits());
        // 相殺列: f32 逐次和なら 0 になる並びでも f64 では 1 が残る。
        let col = bias_grad_rows_f64(&[1e8, 1.0, -1e8], 3, 1);
        assert_eq!(col, vec![1.0]);
        assert!(bias_grad_rows_f64(&[1.0], 2, 2).is_empty());
    }
}
