//! 二値交差エントロピー損失（BCE）の融合カーネル（イシュー #1737）。
//!
//! [`mse`](crate::mse) と同じく、カーネル本体を独立モジュールへ切り出し、`ops.rs` の
//! `CpuBackendOps` からは薄く委譲する。`fandhe_ai_tensor_core::BackendOps::bce_loss`／
//! `bce_loss_backward` の CPU 実装で、`fandhe_ai_autodiff::var::Var::bce_loss`／
//! `bce_with_logits_loss`／`grad::vjp` の `Op::BceLoss` 分岐から呼ばれる。
//!
//! 要素式の意味論の正は `fandhe_ai_autodiff::eval::bce_elem_loss`／`bce_elem_grad_input` で、
//! 本モジュールは同じ数式を意図的に複製する（`autodiff` → `backend-cpu` の逆依存を作れないため。
//! `mse.rs` と同型）。`bce_parity.rs`（integration test）が両者の一致を突き合わせる。
//!
//! # 決定性契約
//!
//! forward の要素損失和は [`mse::CHUNK`](crate::mse) 相当の固定チャンク（[`CHUNK`]）で分割し、
//! チャンク内は逐次 `f32` 加算、チャンク間は rayon `par_chunks`（順序保持契約）で並列化したのち
//! チャンク番号順に逐次結合する（`mse.rs::mse_sum_sq_f32` と同型）。
//! `ln`／`ln_1p`／`exp` を含む合成式のため `f32::mul_add` は使わない
//! （`.claude/rules/coding-rust.md` の FMA 契約は積和演算〈GEMM〉限定）。
//! backward（`dInput`）は要素独立の map 演算で、`par_iter_mut` 並列化は数値へ影響しない。

use fandhe_ai_tensor_core::{BackendError, BceKind, ShapeError};
use rayon::prelude::*;

/// [`mse::CHUNK`](crate::mse) と同値の固定チャンクサイズ（forward の
/// 決定的縮約に使う。由来は同モジュール参照）。
const CHUNK: usize = 4096;

/// `bce.rs`／`mse.rs` 共通の要素式（`fandhe_ai_autodiff::eval::
/// bce_elem_loss` と意図的に複製。モジュール doc 参照）。
fn bce_elem_loss(input: f32, target: f32, kind: BceKind) -> f32 {
    match kind {
        BceKind::Probabilities => {
            let log_p = input.ln().max(-100.0);
            let log_1mp = (1.0 - input).ln().max(-100.0);
            -(target * log_p + (1.0 - target) * log_1mp)
        }
        // `Logits`、および `BceKind`（`#[non_exhaustive]`）の未知
        // variant は同じ `Logits` 意味論へ安全側フォールバックする
        // （`fandhe_ai_autodiff::eval::bce_elem_loss` と同型の規律。
        // 本関数は infallible 契約のため `Result` を返せない）。
        kind => {
            debug_assert!(
                matches!(kind, BceKind::Logits),
                "bce::bce_elem_loss: 未知の BceKind variant へフォールバックした（契約違反）"
            );
            // `max(x,0) - x*t + log1p(exp(-|x|))` は数式として等価だが、`x` が大きく `t` が 1 に
            // 近いとき `x - x*t` が桁落ちし、FMA 契約が異なる CUDA／Metal と乖離しうる。
            // `(1-t)*x` の形にして乗算のみで打ち消し量を先に求める（PyTorch の
            // `binary_cross_entropy_with_logits` の内部式と同型）。x>=0: (1-t)*x + log1p(exp(-x))、
            // x<0: -t*x + log1p(exp(x))（`exp` の引数が常に非正で overflow しない）。
            if input >= 0.0 {
                (1.0 - target) * input + (-input).exp().ln_1p()
            } else {
                -target * input + input.exp().ln_1p()
            }
        }
    }
}

/// [`bce_elem_loss`] の `dInput`（`scale` を乗じる前。`fandhe_ai_autodiff::
/// eval::bce_elem_grad_input` と意図的に複製）。
fn bce_elem_grad_input(input: f32, target: f32, kind: BceKind) -> f32 {
    match kind {
        BceKind::Probabilities => {
            let denom = (input * (1.0 - input)).max(1e-12);
            (input - target) / denom
        }
        kind => {
            debug_assert!(
                matches!(kind, BceKind::Logits),
                "bce::bce_elem_grad_input: 未知の BceKind variant へフォールバックした（契約違反）"
            );
            let sigmoid = if input >= 0.0 {
                1.0 / (1.0 + (-input).exp())
            } else {
                let e = input.exp();
                e / (1.0 + e)
            };
            sigmoid - target
        }
    }
}

/// 2 つの長さの一致を検証する（`mse.rs::validate_mse_len` と同じ構成）。
fn validate_bce_len(expected: usize, actual: usize) -> Result<(), BackendError> {
    if expected != actual {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch { expected, actual },
        ));
    }
    Ok(())
}

/// forward: `Σ bce_elem_loss(input[i], target[i], kind)`（縮約前の和の
/// み。`Mean`/`Sum` への変換は呼び出し元 [`crate::ops::CpuBackendOps::
/// bce_loss`] が行う。`mse_sum_sq_f32` と同型）。
///
/// `input`/`target` は呼び出し元が長さ一致を検証済みの contiguous
/// スライスである契約だが、[`validate_bce_len`] で改めて検証する
/// （`mse.rs` と同じ理由。`numel == 0` は `0.0`）。
pub(crate) fn bce_sum_f32(
    input: &[f32],
    target: &[f32],
    kind: BceKind,
) -> Result<f32, BackendError> {
    validate_bce_len(input.len(), target.len())?;
    if input.is_empty() {
        return Ok(0.0);
    }
    let sum = input
        .par_chunks(CHUNK)
        .zip(target.par_chunks(CHUNK))
        .map(|(i_chunk, t_chunk)| {
            i_chunk
                .iter()
                .zip(t_chunk.iter())
                .fold(0.0f32, |acc, (&p, &y)| acc + bce_elem_loss(p, y, kind))
        })
        .collect::<Vec<f32>>()
        .into_iter()
        .fold(0.0f32, |acc, v| acc + v);
    Ok(sum)
}

/// backward: `dInput[i] = scale·bce_elem_grad_input(input[i], target[i],
/// kind)`。`scale` は呼び出し元（`fandhe_ai_autodiff::grad::vjp`）が
/// 上流勾配・`reduction` から事前計算済み（`backend_ops.rs::
/// BackendOps::bce_loss_backward` doc 参照）。`dTarget` は呼び出し元が
/// ホスト側で別途計算する契約（本関数は `dInput` のみを計算する）。
pub(crate) fn bce_loss_backward_f32(
    input: &[f32],
    target: &[f32],
    kind: BceKind,
    scale: f32,
    dinput: &mut [f32],
) -> Result<(), BackendError> {
    validate_bce_len(input.len(), target.len())?;
    validate_bce_len(input.len(), dinput.len())?;
    dinput
        .par_iter_mut()
        .zip(input.par_iter())
        .zip(target.par_iter())
        .for_each(|((o, &p), &y)| *o = scale * bce_elem_grad_input(p, y, kind));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_sum(input: &[f32], target: &[f32], kind: BceKind) -> f32 {
        input
            .iter()
            .zip(target.iter())
            .map(|(&p, &y)| bce_elem_loss(p, y, kind))
            .sum()
    }

    #[test]
    fn bce_sum_f32_probabilities_matches_naive() {
        let input = vec![0.2, 0.8, 0.5, 0.9];
        let target = vec![0.0, 1.0, 1.0, 0.0];
        let got = bce_sum_f32(&input, &target, BceKind::Probabilities).unwrap();
        let want = naive_sum(&input, &target, BceKind::Probabilities);
        assert!((got - want).abs() < 1e-6, "got={got} want={want}");
    }

    #[test]
    fn bce_sum_f32_logits_matches_naive() {
        let input = vec![-3.0, 2.0, 0.0, 5.5];
        let target = vec![0.0, 1.0, 1.0, 0.0];
        let got = bce_sum_f32(&input, &target, BceKind::Logits).unwrap();
        let want = naive_sum(&input, &target, BceKind::Logits);
        assert!((got - want).abs() < 1e-4, "got={got} want={want}");
    }

    #[test]
    fn bce_sum_f32_empty_is_zero() {
        assert_eq!(bce_sum_f32(&[], &[], BceKind::Probabilities).unwrap(), 0.0);
    }

    #[test]
    fn bce_sum_f32_length_mismatch_is_typed_error() {
        let err = bce_sum_f32(&[1.0, 2.0], &[1.0], BceKind::Logits).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn bce_sum_f32_chunk_boundary_is_deterministic() {
        for n in [CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK + 1] {
            let input: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) / 100.0 + 0.001).collect();
            let target: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
            let a = bce_sum_f32(&input, &target, BceKind::Probabilities).unwrap();
            let b = bce_sum_f32(&input, &target, BceKind::Probabilities).unwrap();
            assert_eq!(a.to_bits(), b.to_bits(), "n={n}");
        }
    }

    #[test]
    fn bce_loss_backward_f32_matches_naive() {
        let input = vec![0.2, 0.8, 0.5];
        let target = vec![0.0, 1.0, 1.0];
        let mut dinput = vec![0.0; 3];
        bce_loss_backward_f32(&input, &target, BceKind::Probabilities, 2.0, &mut dinput).unwrap();
        for i in 0..3 {
            let want = 2.0 * bce_elem_grad_input(input[i], target[i], BceKind::Probabilities);
            assert!((dinput[i] - want).abs() < 1e-6, "i={i}");
        }
    }

    #[test]
    fn bce_loss_backward_f32_length_mismatch_is_typed_error() {
        let input = vec![1.0, 2.0];
        let target = vec![0.0];
        let mut dinput = vec![0.0; 2];
        let err =
            bce_loss_backward_f32(&input, &target, BceKind::Logits, 1.0, &mut dinput).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    /// 桁落ち回避の回帰: 式 `max(x,0) - x*t` は `x=1e8`／`t=1-2^-24`（f32 で厳密表現可能）の
    /// とき `x*t` の丸めで桁落ちし `8.0` を返す（真値は `(1-t)*x ≈ 5.9604645`）。
    /// 現行式（乗算のみで打ち消し量を求める形）がこの桁落ちを回避することを固定する。
    #[test]
    fn bce_elem_loss_logits_avoids_cancellation_for_large_input_near_one_target() {
        let input = 1.0e8_f32;
        let target = 1.0 - 2.0_f32.powi(-24); // f32 で厳密表現可能な 1 直前の値
        let got = bce_elem_loss(input, target, BceKind::Logits);
        // 真値 (1-target)*input + log1p(exp(-input)) ≈ 5.9604645（log1p 項は
        // exp(-1e8) が underflow するため 0）。旧式は 8.0 を返していた。
        let want = 5.960_464_5_f32;
        assert!(
            (got - want).abs() < 1e-3,
            "got={got} want={want}（桁落ちにより 8.0 付近になっていないか確認）"
        );
        assert!(
            (got - 8.0).abs() > 1.0,
            "got={got} は旧式の桁落ち値 8.0 に近すぎる"
        );
    }
}
