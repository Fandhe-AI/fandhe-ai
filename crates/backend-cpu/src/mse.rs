//! 平均二乗誤差（MSE）の融合カーネル。
//!
//! `fandhe_ai_tensor_core::BackendOps::mse_loss`／`mse_loss_backward` の CPU 実装
//! （forward の `(pred−target)²` と全要素 reduction、backward の解析形勾配）。
//! `ops.rs::CpuBackendOps` の薄い委譲層から呼ばれる。
//!
//! # 決定性契約
//!
//! - forward: [`reduction`](crate::reduction) と同じ [`CHUNK`] 固定チャンクで分割し、
//!   チャンク内は逐次 `f32::mul_add`（FMA 契約統一。`.claude/rules/coding-rust.md`）、
//!   チャンク間は rayon `par_chunks`（順序保持契約によりスレッド数に依らず bit 決定的）で
//!   並列化し、チャンク番号順に逐次結合する。
//! - backward: 要素独立の map 演算で、`par_iter_mut` 並列化が数値へ影響しない
//!   （`elementwise` モジュールと同じ理由）。
//!   fork-join 固定費が支配的な小規模では、要素数しきい値
//!   [`MSE_BACKWARD_PARALLEL_MIN_ELEMS`] 未満を逐次にする
//!   （[`elementwise::PARALLEL_THRESHOLD`] と同型。根拠は
//!   `docs/perf/cpu-mse-backward-sequential-threshold.md`）。

use fandhe_ai_tensor_core::{BackendError, ShapeError};
use rayon::prelude::*;

/// [`reduction::CHUNK`](crate::reduction) と同値の固定チャンクサイズ
/// （由来は同モジュール参照。forward の 2 乗和も同じ決定性契約に従う
/// ため、別の値を使う理由がない）。
const CHUNK: usize = 4096;

/// [`mse_loss_backward_f32`] が逐次ループへフォールバックする要素数のしきい値（この値**未満**は逐次）。
///
/// `crate::elementwise::PARALLEL_THRESHOLD` と同じ「rayon fork-join 固定費 対 実作業」の
/// トレードオフだが、MSE backward 特有の実測で個別に決めた値のため別定数として持つ。
/// - 値の根拠: framework-compare train（64×10 = 640 要素）が逐次分岐に入る境界の実測で、
///   Mac mini・GB10 とも ratio <= 1.00・checksum 完全一致。
/// - 契約: 逐次・並列・素朴ループの 3 者で bit 同一。
/// - 実測記録: `docs/perf/cpu-mse-backward-sequential-threshold.md`。
pub(crate) const MSE_BACKWARD_PARALLEL_MIN_ELEMS: usize = 4096;

/// 2 つの長さの一致を検証する（`backend-cuda::mse::validate_mse_binary_len` と同じ構成）。
///
/// `ops.rs` の事前検証が変わっても、`assert_eq!`（release でも消えない panic）ではなく
/// 型付きエラーで長さ不一致を伝播する契約（AGENTS.md「本番経路の panic 禁止」）。
fn validate_mse_len(expected: usize, actual: usize) -> Result<(), BackendError> {
    if expected != actual {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch { expected, actual },
        ));
    }
    Ok(())
}

/// forward: `Σ(pred[i]−target[i])²`（2 乗和のみ。`Mean`/`Sum` への変換は
/// 呼び出し元 [`crate::ops::CpuBackendOps::mse_loss`] が行う）。
///
/// - `reduction` 分岐を置かない理由: `MseReduction` は `#[non_exhaustive]` で、`f32` を返す
///   本関数に未知 variant の安全な既定値がない。`ops.rs` 側で型付きエラーとして拒否する。
/// - 前提: `pred`/`target` は長さ一致の contiguous スライス。[`validate_mse_len`] で改めて検証し
///   不一致は `BackendError::ShapeMismatch`（`zip` が短い方へ黙って切り詰めるのを避ける）。
/// - 戻り値: `numel == 0` は `0.0`（`fandhe_ai_autodiff::eval::mse_loss` と同じ契約）。
pub(crate) fn mse_sum_sq_f32(pred: &[f32], target: &[f32]) -> Result<f32, BackendError> {
    validate_mse_len(pred.len(), target.len())?;
    if pred.is_empty() {
        return Ok(0.0);
    }
    let sum_sq = pred
        .par_chunks(CHUNK)
        .zip(target.par_chunks(CHUNK))
        .map(|(p_chunk, t_chunk)| {
            p_chunk
                .iter()
                .zip(t_chunk.iter())
                .fold(0.0f32, |acc, (&p, &t)| {
                    let diff = p - t;
                    // FMA 契約統一（`.claude/rules/coding-rust.md`）:
                    // `diff * diff + acc` を 1 回の丸めで計算する。
                    diff.mul_add(diff, acc)
                })
        })
        .collect::<Vec<f32>>()
        .into_iter()
        .fold(0.0f32, |acc, v| acc + v);
    Ok(sum_sq)
}

/// backward: `dPred[i] = scale·(pred[i]−target[i])`。
///
/// `scale` は呼び出し元（`fandhe_ai_autodiff::grad::vjp`）が上流勾配・
/// `reduction` から事前計算済み（`backend_ops.rs::BackendOps::
/// mse_loss_backward` doc 参照）。要素独立のため `elementwise` モジュール
/// と同じ `par_iter_mut` 並列化（順序に依存しない map 演算）でよい。
/// `dTarget = −dPred` は呼び出し元がホスト側で符号反転して得る契約
/// （本関数は `dPred` のみを計算する）。
///
/// 長さ不一致は [`validate_mse_len`]（[`mse_sum_sq_f32`] と同じ理由。
/// `BackendError::ShapeMismatch` として返し、release ビルドでも消えない
/// panic を境界外へ漏らさない。rayon `zip` の黙示切り詰めも同時に防ぐ）
/// で検出する。
///
/// 本番経路は [`MSE_BACKWARD_PARALLEL_MIN_ELEMS`] を既定しきい値として
/// 使う薄いラッパー（[`mse_loss_backward_f32`]）。計測・テストからは
/// [`mse_loss_backward_f32_with_threshold`] を直接呼び、しきい値を差し
/// 替えて逐次／並列の両腕を比較できるようにする。
pub(crate) fn mse_loss_backward_f32(
    pred: &[f32],
    target: &[f32],
    scale: f32,
    dpred: &mut [f32],
) -> Result<(), BackendError> {
    mse_loss_backward_f32_with_threshold(
        pred,
        target,
        scale,
        dpred,
        MSE_BACKWARD_PARALLEL_MIN_ELEMS,
    )
}

/// [`mse_loss_backward_f32`] の本体。`min_elems` を明示的に受け取り、
/// `pred.len() < min_elems` なら逐次ループへフォールバックする
/// （rayon の fork-join 固定費が実作業を上回る小規模入力向け。
/// イシュー #1578）。
///
/// # bit 同一契約
///
/// 逐次分岐は並列分岐と**同一の式**（`scale * (p - t)`）を使う。両分岐
/// とも要素独立（アキュムレータなし）の map 演算のため丸めの発生源が
/// 存在せず、構成上 bit 同一になる（`.claude/rules/coding-rust.md` の
/// FMA 契約は積和演算〈GEMM〉限定で本関数の elementwise 差分には
/// 適用外。`elementwise.rs` モジュール doc と同じ判断）。
/// `#[cfg(test)]` の `mse_loss_backward_threshold_bit_exact` で
/// forced-seq／forced-par／素朴ループの 3 者一致を検証する。
pub(crate) fn mse_loss_backward_f32_with_threshold(
    pred: &[f32],
    target: &[f32],
    scale: f32,
    dpred: &mut [f32],
    min_elems: usize,
) -> Result<(), BackendError> {
    validate_mse_len(pred.len(), target.len())?;
    validate_mse_len(pred.len(), dpred.len())?;
    if pred.len() < min_elems {
        for ((o, &p), &t) in dpred.iter_mut().zip(pred.iter()).zip(target.iter()) {
            *o = scale * (p - t);
        }
    } else {
        dpred
            .par_iter_mut()
            .zip(pred.par_iter())
            .zip(target.par_iter())
            .for_each(|((o, &p), &t)| *o = scale * (p - t));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mse_sum_sq_f32_matches_naive() {
        let pred = vec![1.0, 2.0, 3.0, 4.0];
        let target = vec![0.0, 0.0, 0.0, 0.0];
        // Σ p² = 1+4+9+16 = 30
        let got = mse_sum_sq_f32(&pred, &target).unwrap();
        assert!((got - 30.0).abs() < 1e-6, "got={got}");
    }

    #[test]
    fn mse_sum_sq_f32_empty_is_zero() {
        assert_eq!(mse_sum_sq_f32(&[], &[]).unwrap(), 0.0);
    }

    #[test]
    fn mse_sum_sq_f32_length_mismatch_is_typed_error() {
        // 契約違反（長さ不一致）は panic ではなく `BackendError` として返る
        // （AGENTS.md「本番経路の panic 禁止」）。
        let err = mse_sum_sq_f32(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn mse_sum_sq_f32_chunk_boundary_is_deterministic() {
        // CHUNK 境界を跨ぐサイズ（4096±1・8193）で複数回計算しても
        // 決定的（bit 一致）であることを固定する（reduction.rs と同じ
        // 決定性契約の再確認）。
        for n in [CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK + 1] {
            let pred: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001).collect();
            let target: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0005).collect();
            let a = mse_sum_sq_f32(&pred, &target).unwrap();
            let b = mse_sum_sq_f32(&pred, &target).unwrap();
            assert_eq!(a.to_bits(), b.to_bits(), "n={n}");
        }
    }

    #[test]
    fn mse_loss_backward_f32_matches_naive() {
        let pred = vec![1.0, 2.0, 3.0];
        let target = vec![0.0, 1.0, 1.0];
        let mut dpred = vec![0.0; 3];
        mse_loss_backward_f32(&pred, &target, 2.0, &mut dpred).unwrap();
        // scale=2.0 * (pred - target) = [2.0, 2.0, 4.0]
        assert_eq!(dpred, vec![2.0, 2.0, 4.0]);
    }

    #[test]
    fn mse_loss_backward_f32_length_mismatch_is_typed_error() {
        let pred = vec![1.0, 2.0];
        let target = vec![0.0];
        let mut dpred = vec![0.0; 2];
        let err = mse_loss_backward_f32(&pred, &target, 1.0, &mut dpred).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn mse_loss_backward_with_threshold_length_mismatch_both_arms() {
        // 長さ不一致検証は逐次・並列いずれの分岐に入る前でも行われる
        // ことを固定する（forced-seq / forced-par 双方）。
        let pred = vec![1.0, 2.0];
        let target = vec![0.0];
        let mut dpred = vec![0.0; 2];
        for min_elems in [0usize, usize::MAX] {
            let err =
                mse_loss_backward_f32_with_threshold(&pred, &target, 1.0, &mut dpred, min_elems)
                    .unwrap_err();
            assert!(
                matches!(err, BackendError::ShapeMismatch(_)),
                "min_elems={min_elems}"
            );
        }
    }

    /// 素朴な逐次リファレンス実装（rayon 非使用）。forced-seq / forced-par
    /// と bit 単位で突き合わせる正の根拠とする。
    fn naive_backward(pred: &[f32], target: &[f32], scale: f32) -> Vec<f32> {
        pred.iter()
            .zip(target.iter())
            .map(|(&p, &t)| scale * (p - t))
            .collect()
    }

    #[test]
    fn mse_loss_backward_threshold_bit_exact() {
        // forced-seq（min_elems = usize::MAX）・forced-par（min_elems = 0）・素朴ループの
        // 3 者が bit 単位で完全一致することを、NaN・-0.0・subnormal・±inf・scale 負値/0 を
        // 含む入力で検証する。4095・4096・4097 は既定しきい値 T = 4096 の境界前後。
        let sizes = [
            0usize, 1, 2, 639, 640, 641, 4095, 4096, 4097, 32767, 32768, 32769,
        ];
        for &n in &sizes {
            let pred: Vec<f32> = (0..n)
                .map(|i| match i % 7 {
                    0 => f32::NAN,
                    1 => -0.0,
                    2 => f32::MIN_POSITIVE * 0.5, // subnormal
                    3 => f32::INFINITY,
                    4 => f32::NEG_INFINITY,
                    _ => (i as f32) * 0.0001 - 3.0,
                })
                .collect();
            let target: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0002 - 1.5).collect();

            for &scale in &[1.0f32, -2.5, 0.0] {
                let mut seq = vec![0.0f32; n];
                let mut par = vec![0.0f32; n];
                mse_loss_backward_f32_with_threshold(&pred, &target, scale, &mut seq, usize::MAX)
                    .unwrap();
                mse_loss_backward_f32_with_threshold(&pred, &target, scale, &mut par, 0).unwrap();
                let naive = naive_backward(&pred, &target, scale);

                for i in 0..n {
                    assert_eq!(
                        seq[i].to_bits(),
                        par[i].to_bits(),
                        "n={n} scale={scale} i={i} seq vs par mismatch (NaN 込みのため to_bits 比較)"
                    );
                    assert_eq!(
                        seq[i].to_bits(),
                        naive[i].to_bits(),
                        "n={n} scale={scale} i={i} seq vs naive mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn mse_backward_default_threshold_value_is_pinned() {
        // #3195 の ADOPT 値（T = 4096）を固定する。MLP 学習 1 step の
        // MSE backward（64×10 = 640 要素）が逐次分岐（`len < T`）に入ることも示す。
        // black_box は clippy::assertions_on_constants を allow で黙らせず避けるため。
        let min_elems = std::hint::black_box(MSE_BACKWARD_PARALLEL_MIN_ELEMS);
        assert_eq!(min_elems, 4096);
        assert!(640 < min_elems);
    }

    #[test]
    fn mse_loss_backward_default_threshold_is_expected() {
        // 既定ラッパー（mse_loss_backward_f32）が MSE_BACKWARD_PARALLEL_MIN_ELEMS
        // を使う `_with_threshold` 呼び出しと bit 一致することを固定し、
        // ラッパー結線のドリフトを検出する。n = 4096 は既定しきい値ちょうど
        // （`4096 < 4096` は偽なので並列側）で、境界の並列側を通る。
        let n = 4096;
        let pred: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001).collect();
        let target: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0005).collect();
        let mut via_wrapper = vec![0.0f32; n];
        let mut via_explicit = vec![0.0f32; n];
        mse_loss_backward_f32(&pred, &target, 3.0, &mut via_wrapper).unwrap();
        mse_loss_backward_f32_with_threshold(
            &pred,
            &target,
            3.0,
            &mut via_explicit,
            MSE_BACKWARD_PARALLEL_MIN_ELEMS,
        )
        .unwrap();
        for i in 0..n {
            assert_eq!(via_wrapper[i].to_bits(), via_explicit[i].to_bits(), "i={i}");
        }
    }

    /// Phase 0 マイクロベンチ（イシュー #1578・事前登録規則。
    /// `docs/perf/cpu-mse-backward-sequential-threshold.md` §5 参照）。
    /// forced-seq / forced-par の中央値（ns）をサイズごとに出力する。
    /// 実機（CI 非対象）での手動計測用のため `#[ignore]`。
    #[test]
    #[ignore]
    fn mse_backward_threshold_sweep() {
        use std::time::Instant;

        const SIZES: &[usize] = &[640, 2560, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
        const WARMUP: usize = 50;
        const ITERS: usize = 1000;

        eprintln!("threads={}", rayon::current_num_threads());

        for &n in SIZES {
            let pred: Vec<f32> = (0..n).map(|i| (i as f32) * 0.0001).collect();
            let target: Vec<f32> = (0..n).map(|i| (i as f32) * 0.00005).collect();
            let mut dpred = vec![0.0f32; n];

            for (arm, min_elems) in [("seq", usize::MAX), ("par", 0usize)] {
                for _ in 0..WARMUP {
                    mse_loss_backward_f32_with_threshold(
                        &pred, &target, 1.0, &mut dpred, min_elems,
                    )
                    .unwrap();
                }
                let mut samples = Vec::with_capacity(ITERS);
                let first_start = Instant::now();
                mse_loss_backward_f32_with_threshold(&pred, &target, 1.0, &mut dpred, min_elems)
                    .unwrap();
                let first_call_ns = first_start.elapsed().as_nanos();
                for _ in 0..ITERS {
                    let start = Instant::now();
                    mse_loss_backward_f32_with_threshold(
                        &pred, &target, 1.0, &mut dpred, min_elems,
                    )
                    .unwrap();
                    samples.push(start.elapsed().as_nanos());
                }
                samples.sort_unstable();
                let median_ns = samples[samples.len() / 2];
                let checksum: u64 = dpred.iter().map(|v| v.to_bits() as u64).sum();
                eprintln!(
                    "n={n} arm={arm} median_ns={median_ns} first_call_ns={first_call_ns} threads={} checksum={checksum:#x}",
                    rayon::current_num_threads()
                );
            }
        }
    }
}
