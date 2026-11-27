//! 行方向正規化（LayerNorm）の統計・逆伝播のホスト参照核（イシュー #4387 で `autodiff` から純移設）。
//!
//! # 役割
//! `row_ln_stats`・`warp_reduce_f64`・`layer_norm_vjp_rows` の 3 関数を 1 か所に置く。
//! 呼び出し元は 2 系統で、同じ核を共有することで CPU の bit 一致を構造で保証する（新しい縮約の
//! 核を別に書かない。`backend-cpu::ops_train_chain_parts` の方針と同じ）:
//! - `fandhe_ai_autodiff`: `Var::layer_norm` の forward フォールバックと `grad::vjp` の
//!   `Op::LayerNorm` 逆伝播（`pub(crate) use` で従来の名前を残す。呼び出し元・テストは不変）
//! - `fandhe_ai_backend_cpu`: 常駐学習チェーンの LayerNorm backward 部品
//!   （`BackendOps::layer_norm_backward_device_tracked`）
//!
//! # 契約
//! 関数本体は移設前と逐語で同一（数値は不変）。縮約は `.claude/rules/coding-rust.md` の f64 契約に従い、
//! 行内の符号付き総和は butterfly 順の `warp_reduce_f64`（GPU の warp／simdgroup 縮約と同一順序）で求める。

use crate::error::ShapeError;

/// LayerNorm（`(x − mean(x)) · rsqrt(var(x) + eps) · w + b`。分散は
/// biased ÷N）の行内統計（`mean`・`rstd`）を `f64` で計算する
/// （イシュー #1596）。`Var::layer_norm` のホスト参照実装
/// （`Unsupported` フォールバック）・`grad::vjp` の `Op::LayerNorm`
/// 逆伝播（統計再計算）の双方から呼ばれる。
///
/// 平均・分散とも [`warp_reduce_f64`] により GPU（CUDA／Metal）の
/// warp／simdgroup butterfly 縮約と同一の加算順序で蓄積する（単純な
/// 先頭からの逐次和ではない。PR #1671 codex-review P1 是正:
/// 相殺を含む入力で加算順序により結果が乖離するため。
/// `backend-cpu::layer_norm::warp_reduce_f64` doc comment 参照）。
/// `row_rms_stats` とは異なり二乗和ではなく「二パス分散」
/// （`Σ(x−μ)²`。`E[x²]−μ²` は使わない。実装計画 §3-3）のため専用
/// 関数とする。`hidden >= 1` を前提とする。
///
/// **`mean`／`var` は `sum`／`sq_acc` を `hidden` で直接除算して求める
/// （事前丸めした逆数 `1/hidden` との積ではない。codex-review 指摘:
/// `x=[1e30f32;49]` のような一様行で `sum * (1/hidden)` は 2 回の
/// 丸め〈逆数の丸め・乗算の丸め〉が複合し、本来 0 であるべき偏差
/// `x−mean` が巨大な非ゼロ値になり出力を歪める。IEEE 754 の
/// 除算は単一の正しく丸められた演算のため、`sum` が `hidden` 個の
/// 同一値の和である場合に丸め誤差を持ち込まない）。
///
/// **`rstd` も `f64` のまま返す**（`row_rms_stats` は `f32` downcast
/// 済みだが、LayerNorm は呼び出し元が `(x − mean)` を `f64` のまま
/// 減算する必要があり、早期に `mean`／`rstd` いずれかを `f32` へ丸める
/// と偏差計算の精度が損なわれる。codex-review 指摘: `x` の値域が
/// `f32` 仮数精度限界〈`2^24` 付近〉に達する入力で `mean` の
/// 早期丸めが出力を大きく歪める）。呼び出し元は `x̂` を書き出す
/// 直前の 1 回だけ `f32` へ downcast する。
pub fn row_ln_stats(x_row: &[f32], eps: f32, hidden: usize) -> (f64, f64) {
    // 公開入口の防御（panic 禁止）: 行長が `hidden` に満たなければ範囲外参照せず `NaN` を返す
    // （内部の呼び出し元は常に `hidden` 要素の行を渡す）。
    if x_row.len() < hidden {
        return (f64::NAN, f64::NAN);
    }
    let n = hidden as f64;
    let sum = warp_reduce_f64(hidden, |idx, acc| acc + x_row[idx] as f64);
    let mean = sum / n;
    let sq_acc = warp_reduce_f64(hidden, |idx, acc| {
        let d = x_row[idx] as f64 - mean;
        d.mul_add(d, acc)
    });
    let var = sq_acc / n;
    let rstd = 1.0f64 / (var + eps as f64).sqrt();
    (mean, rstd)
}

/// GPU（CUDA `kernels_layer_norm.rs`::`__shfl_xor_sync`／Metal
/// `layer_norm.metal`::`simd_shuffle_xor`）の warp／simdgroup 縮約と
/// **同一の演算順序**を再現する（`backend-cpu::layer_norm::
/// warp_reduce_f64` のホスト参照実装ミラー。PR #1671 codex-review P1
/// 指摘・イシュー #1596 是正）。詳細な背景（なぜ単純な逐次和ではなく
/// この順序へ揃えるか）は `backend-cpu::layer_norm` モジュール doc
/// comment・同名関数の doc comment を正本とし、ここでは二重管理しない。
///
/// [`row_ln_stats`] に加え、`crate::grad::rmsnorm_vjp_rows`／
/// `crate::grad::layer_norm_vjp_rows` の `dot`／`sum_dxhat`（VJP の
/// 行内縮約。符号付き項の相殺が起こりうる）からも使う（イシュー
/// #1950・PR #1995 codex-review P1 是正: `kernels_norm_backward.rs`
/// の CUDA backward カーネルは同じレーンストライド＋butterfly 順序で
/// これらを縮約するため、ホスト参照実装側をこの縮約順序へ揃えないと
/// 極端な相殺入力〈例: `dy = [1e20, 1, -1e20, 0, ...]`〉で単純逐次和
/// との差が REQ-2 統一複合判定〈相対誤差 1e-3 未満 または絶対誤差
/// 1e-5 未満〉を外れる。`row_rms_stats` の二乗和〈符号なし項のみで
/// 相殺が生じない〉は対象外のまま単純逐次和を維持する）。
pub fn warp_reduce_f64(hidden: usize, mut contribute: impl FnMut(usize, f64) -> f64) -> f64 {
    const LANES: usize = 32;
    let mut lanes = [0.0f64; LANES];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        let mut idx = lane;
        while idx < hidden {
            *slot = contribute(idx, *slot);
            idx += LANES;
        }
    }
    let mut offset = 16usize;
    while offset > 0 {
        let snapshot = lanes;
        for (lane, slot) in lanes.iter_mut().enumerate() {
            *slot = snapshot[lane] + snapshot[lane ^ offset];
        }
        offset >>= 1;
    }
    lanes[0]
}

/// [`layer_norm_vjp_rows`] の戻り値 `(dx, dw, db)`。
pub type LayerNormVjp = (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>);

/// `Op::LayerNorm` の VJP 本体（イシュー #1596）:
/// `x̂ = (x−μ)·r`・`dx̂ = dy·w`・`dx = r·(dx̂ − mean(dx̂) − x̂·mean(dx̂·x̂))`・
/// `dw = Σ_rows dy·x̂`・`db = Σ_rows dy`。`rmsnorm_vjp_rows` と同じ
/// f64 縮約方針（行内 `mean(dx̂)`／`mean(dx̂·x̂)` は要素を `f32` で確定
/// してから `f64` 蓄積・`dw`／`db` の行方向蓄積も同型）。`has_bias` は
/// forward で `bias` が `Some` だったか（`weight` の有無とは独立）を
/// 表し、`db` を計算するかどうかを決める。
///
/// `rows * hidden` のオーバーフロー、`x`・`dy` の長さ不一致、`w` の長さ ≠ `hidden` は
/// 確保・添字アクセスの前に `ShapeError` で返す（panic しない）。
pub fn layer_norm_vjp_rows(
    x: &[f32],
    w: Option<&[f32]>,
    has_bias: bool,
    eps: f32,
    rows: usize,
    hidden: usize,
    dy: &[f32],
) -> Result<LayerNormVjp, ShapeError> {
    // 公開入口の防御（panic 禁止）: 確保・添字アクセスの前に長さを検証し、不一致は型付きエラーで返す。
    let expected = rows
        .checked_mul(hidden)
        .ok_or(ShapeError::ElementCountOverflow)?;
    if x.len() != expected {
        return Err(ShapeError::ElementCountMismatch {
            expected,
            actual: x.len(),
        });
    }
    if dy.len() != expected {
        return Err(ShapeError::ElementCountMismatch {
            expected,
            actual: dy.len(),
        });
    }
    if let Some(w) = w
        && w.len() != hidden
    {
        return Err(ShapeError::ElementCountMismatch {
            expected: hidden,
            actual: w.len(),
        });
    }
    let mut dx = vec![0.0f32; x.len()];
    let mut dw_acc: Option<Vec<f64>> = w.map(|_| vec![0.0f64; hidden]);
    let mut db_acc: Option<Vec<f64>> = if has_bias {
        Some(vec![0.0f64; hidden])
    } else {
        None
    };
    if rows == 0 || hidden == 0 {
        let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
        let db = db_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
        return Ok((dx, dw, db));
    }
    let n = hidden as f64;
    for r in 0..rows {
        let row = &x[r * hidden..(r + 1) * hidden];
        let dy_row = &dy[r * hidden..(r + 1) * hidden];
        let (mean, rstd) = row_ln_stats(row, eps, hidden);
        // `mean`／`rstd` を `f64` のまま偏差計算に使い、`x̂` を確定する
        // 直前の 1 回だけ `f32` へ downcast する（forward `eval::
        // layer_norm_rows` と同じ理由。codex-review 指摘: `mean` の
        // 早期丸めは forward・backward 双方の `x̂` を歪める）。
        let xhat_at = |i: usize| -> f32 { ((row[i] as f64 - mean) * rstd) as f32 };
        let dxhat_at = |i: usize| -> f32 {
            match w {
                Some(w) => dy_row[i] * w[i],
                None => dy_row[i],
            }
        };
        // イシュー #1950・PR #1995 codex-review P1 是正: `sum_dxhat`／
        // `dot`（ともに符号付き項の行内総和）は CUDA
        // `kernels_norm_backward.rs::layer_norm_bwd_dx_f32` の
        // レーンストライド＋butterfly 縮約と同一順序（`warp_reduce_f64`）で計算する（`mean`／`rstd`〈上の
        // `row_ln_stats` 呼び出し〉と同じ理由。`warp_reduce_f64`
        // doc comment 参照）。
        let sum_dxhat = warp_reduce_f64(hidden, |i, acc| acc + dxhat_at(i) as f64);
        let dot_acc = warp_reduce_f64(hidden, |i, acc| {
            let xhat = xhat_at(i);
            let dxhat = dxhat_at(i);
            let term = dxhat * xhat;
            acc + term as f64
        });
        // `mean` と同じ理由（`row_ln_stats` doc 参照）で、事前丸めした
        // 逆数との積ではなく `hidden` による直接除算で求める。
        let mean_dxhat = sum_dxhat / n;
        let mean_dot = dot_acc / n;
        let dx_row = &mut dx[r * hidden..(r + 1) * hidden];
        for (i, dxv) in dx_row.iter_mut().enumerate() {
            let xhat = xhat_at(i);
            let dxhat = dxhat_at(i);
            let d = rstd * (dxhat as f64 - mean_dxhat - (xhat as f64) * mean_dot);
            *dxv = d as f32;
        }
        if let Some(dw_acc) = dw_acc.as_mut() {
            for (i, &dyv) in dy_row.iter().enumerate() {
                let xhat = xhat_at(i);
                let term = dyv * xhat;
                dw_acc[i] += term as f64;
            }
        }
        if let Some(db_acc) = db_acc.as_mut() {
            for (acc, &dyv) in db_acc.iter_mut().zip(dy_row.iter()) {
                *acc += dyv as f64;
            }
        }
    }
    let dw = dw_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
    let db = db_acc.map(|v| v.into_iter().map(|a| a as f32).collect());
    Ok((dx, dw, db))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 公開入口は長さ不一致・オーバーフローを panic でなく型付きエラーで返す（#4387 レビュー指摘）。
    #[test]
    fn layer_norm_vjp_rows_rejects_bad_lengths_without_panic() {
        let r = layer_norm_vjp_rows(&[], None, false, 1e-5, 1, 1, &[]);
        assert!(matches!(r, Err(ShapeError::ElementCountMismatch { .. })));
        let r = layer_norm_vjp_rows(&[0.0], None, false, 1e-5, 1, 1, &[]);
        assert!(r.is_err());
        let r = layer_norm_vjp_rows(&[0.0], Some(&[1.0, 2.0]), false, 1e-5, 1, 1, &[0.0]);
        assert!(r.is_err());
        let r = layer_norm_vjp_rows(&[], None, false, 1e-5, usize::MAX, 2, &[]);
        assert_eq!(r.unwrap_err(), ShapeError::ElementCountOverflow);
        assert!(layer_norm_vjp_rows(&[0.0, 1.0], None, false, 1e-5, 1, 2, &[1.0, 1.0]).is_ok());
        assert!(row_ln_stats(&[], 1e-5, 1).0.is_nan());
    }
}
