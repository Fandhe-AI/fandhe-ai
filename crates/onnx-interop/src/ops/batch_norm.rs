//! ONNX `BatchNormalization`（推論モードのみ）オペ。
//!
//! 必須 5 入力 `(X, scale, B, input_mean, input_var)` を固定統計で計算する（学習モードの
//! バッチ統計再計算・running stats 更新は対象外）。`training_mode` 属性（opset 14 以降）は
//! `0` のみ受理し、それ以外は [`OpError::InvalidBatchNormAttribute`] で拒否する。
//!
//! 数値契約（backend-cpu `run_batch_norm_infer_f32`・autodiff `BatchNormCore` の eval forward
//! と同じ逐語式。チャネル統計は確定値として受け取るため `f64` 縮約は伴わない）:
//! ```text
//! mean_c = mean[ch] as f64
//! rstd   = 1.0f64 / (var[ch] as f64 + eps as f64).sqrt()
//! xhat   = ((x[idx] as f64 - mean_c) * rstd) as f32
//! out    = xhat.mul_add(scale[ch], bias[ch])
//! ```
//! `idx` は `(n*C + ch)*spatial + sp`（`spatial = shape[2..]` の要素数積。
//! rank 2 なら `spatial = 1`）。本関数は `tensor_core::batch_norm_layout`
//! （rank 5 まで）に依存せず、ONNX BN が許す rank 2 以上を自前でレイアウト
//! 計算する。
//!
//! `ops::conv`・`ops::layer_normalization` と同じ「入力テンソル＋属性 →
//! 出力テンソル」の純粋関数方針に従い、ONNX proto デコード層・グラフ実行
//! エンジンには関与しない（`ops/mod.rs` モジュール doc 参照）。

use fandhe_ai_tensor_core::Tensor;

use super::error::OpError;

/// `BatchNormalization` の属性。ONNX 仕様の既定値（`epsilon = 1e-5`）を
/// [`Default`] に反映する。`momentum` は推論では使わないため保持しない
/// （型だけ検証して値を捨てる呼び出し側〈`onnx::interp::compute_batch_
/// normalization`〉の責務）。
#[derive(Debug, Clone, Copy)]
pub struct BatchNormAttrs {
    pub epsilon: f32,
}

impl Default for BatchNormAttrs {
    fn default() -> Self {
        BatchNormAttrs { epsilon: 1e-5 }
    }
}

/// `BatchNormalization(X, scale, B, input_mean, input_var)` を推論モードで計算する。
///
/// 検証順序（1 つでも失敗すれば以降の計算を行わない。`.claude/rules/security.md` A08 の
/// 部分実行禁止と同じ規律）:
/// 1. `epsilon` が非有限なら [`OpError::InvalidEpsilon`]
/// 2. `epsilon < 0` なら [`OpError::InvalidBatchNormAttribute`]（backend-cpu の
///    `validate_batch_norm_launch` と同じ条件。`LayerNormalization` と異なり分散安定化定数は
///    非負前提）
/// 3. `x.rank() < 2` なら [`OpError::RankMismatch`]
/// 4. `scale`／`B`／`input_mean`／`input_var` の rank が 1 以外なら [`OpError::RankMismatch`]、
///    要素数が `C`（`x.shape()[1]`）と不一致なら [`OpError::LengthMismatch`]（ブロードキャスト
///    しない）
/// 5. `input_var[ch] + epsilon` が正かつ有限でなければ [`OpError::InvalidBatchNormAttribute`]。
///    計算式が `sqrt(var + epsilon)` のため `var` 単体ではなく和で判定する（`var` 単体だと、
///    誤差でわずかに負だが `epsilon` で非負になる有効なモデルまで拒否する）。`== 0.0` は
///    `rstd = inf` で `x == mean` の要素が `NaN` になり、`+inf` は `rstd = 0.0` で無意味な
///    ため拒否する。`input_var` は外部入力由来のため、属性値として事前に fail-closed で検証する
///    （OWASP A03。`.claude/rules/security.md`）
pub fn batch_normalization(
    x: &Tensor<f32>,
    scale: &Tensor<f32>,
    bias: &Tensor<f32>,
    mean: &Tensor<f32>,
    var: &Tensor<f32>,
    attrs: &BatchNormAttrs,
) -> Result<Tensor<f32>, OpError> {
    if !attrs.epsilon.is_finite() {
        return Err(OpError::InvalidEpsilon {
            op: "BatchNormalization",
            epsilon: attrs.epsilon,
        });
    }
    if attrs.epsilon < 0.0 {
        return Err(OpError::InvalidBatchNormAttribute {
            reason: format!("epsilon は非負でなければならない（実際 {}）", attrs.epsilon),
        });
    }

    if x.rank() < 2 {
        return Err(OpError::RankMismatch {
            op: "BatchNormalization(X)",
            expected: 2,
            actual: x.rank(),
        });
    }
    let c = x.shape()[1];

    for (name, t) in [
        ("scale", scale),
        ("B", bias),
        ("input_mean", mean),
        ("input_var", var),
    ] {
        if t.rank() != 1 {
            return Err(OpError::RankMismatch {
                op: "BatchNormalization",
                expected: 1,
                actual: t.rank(),
            });
        }
        if t.shape()[0] != c {
            return Err(OpError::LengthMismatch {
                op: "BatchNormalization",
                name,
                expected: c,
                actual: t.shape()[0],
            });
        }
    }

    let n = x.shape()[0];

    // `n == 0 || c == 0` は `spatial` の `checked_mul` より先に判定する。先に計算すると、
    // 空バッチで残りの空間次元が巨大なモデルが空テンソルの代わりに
    // `ElementCountOverflow` を返してしまう。
    if n == 0 || c == 0 {
        return Tensor::new(Vec::new(), x.shape()).map_err(OpError::from);
    }

    // `spatial` = shape[2..] の要素数積（rank 2 なら空スライスの積 = 1）。
    // 非信頼な shape 由来のオーバーフローを避けるため `checked_mul` で
    // 計算する（`Conv`／`GlobalAveragePool` と同じ方針。OWASP A03）。
    let spatial = x.shape()[2..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(OpError::Shape(
            fandhe_ai_tensor_core::ShapeError::ElementCountOverflow,
        ))?;

    if spatial == 0 {
        // 空間次元のいずれかが 0 の場合は空テンソルを返す
        // （`tensor_core::batch_norm_layout` doc が警告する部分積
        // オーバーフローの罠を避ける。`ops::conv`／`global_average_pool`
        // と同じ早期 return 方針）。
        return Tensor::new(Vec::new(), x.shape()).map_err(OpError::from);
    }

    let xc = x.contiguous();
    let x_slice = xc
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("BatchNormalization(X)"))?;

    let scale_c = scale.contiguous();
    let scale_slice = scale_c
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("BatchNormalization(scale)"))?;
    let bias_c = bias.contiguous();
    let bias_slice = bias_c
        .as_slice()
        .ok_or(OpError::NonContiguousInternal("BatchNormalization(B)"))?;
    let mean_c = mean.contiguous();
    let mean_slice = mean_c.as_slice().ok_or(OpError::NonContiguousInternal(
        "BatchNormalization(input_mean)",
    ))?;
    let var_c = var.contiguous();
    let var_slice = var_c.as_slice().ok_or(OpError::NonContiguousInternal(
        "BatchNormalization(input_var)",
    ))?;

    // `input_var` は外部入力由来。計算式が `sqrt(var + epsilon)` のため、`var` 単体ではなく
    // `var + epsilon` が正かつ有限であることを検証する（`var` 単体だと、浮動小数点誤差で
    // わずかに負だが epsilon で非負になる有効なモデルまで拒否する）。`== 0.0` を許すと
    // `rstd = inf` で `x == mean` の要素が `NaN` になり、`+inf` は `rstd = 0.0` で無意味な
    // ため、`sqrt` へ渡す前に全チャネルを検証して出力全体の汚染を防ぐ（OWASP A03）。
    // `epsilon` は冒頭で検証済みのため、拒否要因は `var` 側の値のみ。
    let eps_f64 = attrs.epsilon as f64;
    for (ch, &v) in var_slice.iter().enumerate() {
        let sum = v as f64 + eps_f64;
        // `!sum.is_finite() || sum <= 0.0` は「正かつ有限」の否定。
        // `is_finite()` が `NaN`／`±inf` をまとめて弾き、`sum <= 0.0` が
        // 負値とゼロ相殺（`var + epsilon == 0.0`）をまとめて弾く。
        if !sum.is_finite() || sum <= 0.0 {
            return Err(OpError::InvalidBatchNormAttribute {
                reason: format!(
                    "input_var[{ch}] + epsilon は正の有限値でなければならない（実際 var={v}, epsilon={}）",
                    attrs.epsilon
                ),
            });
        }
    }

    let numel = n * c * spatial;
    let mut out = vec![0f32; numel];
    for ch in 0..c {
        let mean_ch = mean_slice[ch] as f64;
        let rstd = 1.0f64 / (var_slice[ch] as f64 + attrs.epsilon as f64).sqrt();
        let sv = scale_slice[ch];
        let bv = bias_slice[ch];
        for ni in 0..n {
            let base = (ni * c + ch) * spatial;
            for sp in 0..spatial {
                let idx = base + sp;
                let xhat = ((x_slice[idx] as f64 - mean_ch) * rstd) as f32;
                out[idx] = xhat.mul_add(sv, bv);
            }
        }
    }

    Tensor::new(out, xc.shape()).map_err(OpError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 独立した素朴なループの参照実装（本体実装の `mean_ch`/`rstd` の
    /// チャネル外ループ切り出しとは異なる走査順で再計算し、実装バグの
    /// 見落としを防ぐ）。テスト専用のプレーンな引数列のため `ops/conv.rs`
    /// と同じ理由で `too_many_arguments` を許容する。
    #[allow(clippy::too_many_arguments)]
    fn reference_bn(
        x: &[f32],
        n: usize,
        c: usize,
        spatial: usize,
        scale: &[f32],
        bias: &[f32],
        mean: &[f32],
        var: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0f32; n * c * spatial];
        for ni in 0..n {
            for ch in 0..c {
                let rstd = 1.0f64 / (var[ch] as f64 + eps as f64).sqrt();
                for sp in 0..spatial {
                    let idx = (ni * c + ch) * spatial + sp;
                    let xhat = ((x[idx] as f64 - mean[ch] as f64) * rstd) as f32;
                    out[idx] = xhat * scale[ch] + bias[ch];
                }
            }
        }
        out
    }

    #[test]
    fn rank4_matches_reference() {
        // N=1, C=2, H=2, W=2
        let x: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let xt = Tensor::<f32>::new(x.clone(), &[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 2.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 1.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![1.5, 5.5], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.25, 1.25], &[2]).unwrap();
        let attrs = BatchNormAttrs { epsilon: 1e-5 };
        let y = batch_normalization(&xt, &scale, &bias, &mean, &var, &attrs).unwrap();
        assert_eq!(y.shape(), &[1, 2, 2, 2]);

        let reference = reference_bn(
            &x,
            1,
            2,
            4,
            &[1.0, 2.0],
            &[0.0, 1.0],
            &[1.5, 5.5],
            &[1.25, 1.25],
            1e-5,
        );
        let yc = y.contiguous();
        assert_eq!(yc.as_slice().unwrap(), reference.as_slice());
    }

    #[test]
    fn rank3_and_rank2_supported() {
        // rank 3: [N=1, C=2, L=3]
        let x3: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let xt3 = Tensor::<f32>::new(x3, &[1, 2, 3]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let attrs = BatchNormAttrs::default();
        let y3 = batch_normalization(&xt3, &scale, &bias, &mean, &var, &attrs).unwrap();
        assert_eq!(y3.shape(), &[1, 2, 3]);

        // rank 2: [N=2, C=2]
        let xt2 = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let y2 = batch_normalization(&xt2, &scale, &bias, &mean, &var, &attrs).unwrap();
        assert_eq!(y2.shape(), &[2, 2]);
    }

    #[test]
    fn empty_dim_yields_empty_output() {
        let xt = Tensor::<f32>::new(Vec::new(), &[0, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let y = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap();
        assert_eq!(y.shape(), &[0, 2, 2, 2]);
        assert!(y.contiguous().as_slice().unwrap().is_empty());
    }

    #[test]
    fn negative_eps_rejected() {
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::zeros(&[2]).unwrap();
        let bias = Tensor::<f32>::zeros(&[2]).unwrap();
        let mean = Tensor::<f32>::zeros(&[2]).unwrap();
        let var = Tensor::<f32>::zeros(&[2]).unwrap();
        let attrs = BatchNormAttrs { epsilon: -1.0 };
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn non_finite_eps_rejected() {
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::zeros(&[2]).unwrap();
        let bias = Tensor::<f32>::zeros(&[2]).unwrap();
        let mean = Tensor::<f32>::zeros(&[2]).unwrap();
        let var = Tensor::<f32>::zeros(&[2]).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let attrs = BatchNormAttrs { epsilon: bad };
            let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &attrs).unwrap_err();
            assert!(matches!(err, OpError::InvalidEpsilon { .. }));
        }
    }

    #[test]
    fn rank_mismatch_rejected() {
        let xt = Tensor::<f32>::zeros(&[2]).unwrap();
        let scale = Tensor::<f32>::zeros(&[2]).unwrap();
        let bias = Tensor::<f32>::zeros(&[2]).unwrap();
        let mean = Tensor::<f32>::zeros(&[2]).unwrap();
        let var = Tensor::<f32>::zeros(&[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "BatchNormalization(X)",
                expected: 2,
                actual: 1,
            }
        ));
    }

    #[test]
    fn param_rank_mismatch_rejected() {
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::zeros(&[1, 2]).unwrap();
        let bias = Tensor::<f32>::zeros(&[2]).unwrap();
        let mean = Tensor::<f32>::zeros(&[2]).unwrap();
        let var = Tensor::<f32>::zeros(&[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(
            err,
            OpError::RankMismatch {
                op: "BatchNormalization",
                expected: 1,
                actual: 2,
            }
        ));
    }

    #[test]
    fn param_length_mismatch_rejected() {
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::zeros(&[3]).unwrap();
        let bias = Tensor::<f32>::zeros(&[2]).unwrap();
        let mean = Tensor::<f32>::zeros(&[2]).unwrap();
        let var = Tensor::<f32>::zeros(&[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(
            err,
            OpError::LengthMismatch {
                op: "BatchNormalization",
                name: "scale",
                expected: 2,
                actual: 3,
            }
        ));
    }

    #[test]
    fn negative_variance_rejected() {
        // `input_var` に負値を含むモデルは `sqrt` へ渡すと `NaN` が静かに伝播するため、
        // 計算前に fail-closed で拒否する（検証順序 5.）。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, -0.5], &[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn variance_rescued_by_epsilon_accepted() {
        // `var` 単体はわずかに負でも `var + epsilon` は非負になる、PyTorch
        // エクスポートモデルで一般的な有効ケースを受理することを確認する。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        // epsilon = 1e-5 に対し var = -1e-8 は `var + epsilon > 0` となる。
        let var = Tensor::<f32>::new(vec![1.0, -1e-8], &[2]).unwrap();
        let out = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap();
        assert!(out.as_slice().unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn variance_still_negative_after_epsilon_rejected() {
        // `var + epsilon` が依然として負の場合は引き続き fail-closed で
        // 拒否することを確認する（epsilon 加算で無条件に受理してしまう
        // 退行の防止）。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, -0.5], &[2]).unwrap();
        let attrs = BatchNormAttrs { epsilon: 1e-5 };
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn nan_variance_rejected() {
        // `NaN` は `v >= 0.0` が常に偽になるため負値と同じ経路で拒否される
        // ことを確認する（比較演算子の落とし穴〈`NaN < 0.0` も偽〉を突いた
        // 迂回を防ぐ）。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, f32::NAN], &[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn zero_sum_variance_plus_epsilon_rejected() {
        // `var + epsilon == 0.0` は `sqrt(0) == 0` から `rstd = 1/0 == inf` となり
        // `x == mean` の要素で `0 * inf == NaN` を生む。`sum < 0.0` のみの判定では
        // 通ってしまうため、`sum <= 0.0` で拒否することを確認する。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, 0.0], &[2]).unwrap();
        let attrs = BatchNormAttrs { epsilon: 0.0 };
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &attrs).unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn infinite_variance_rejected() {
        // `var == +inf` は `sum == +inf` となり `sqrt` は素通りするが
        // `rstd == 0.0` は数値的に無意味なため、有限性の検証で拒否される
        // ことを確認する（`is_nan()` のみでは `+inf` を検出できない）。
        let xt = Tensor::<f32>::zeros(&[1, 2, 2, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, f32::INFINITY], &[2]).unwrap();
        let err = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap_err();
        assert!(matches!(err, OpError::InvalidBatchNormAttribute { .. }));
    }

    #[test]
    fn zero_batch_with_large_spatial_dims_returns_empty_without_overflow() {
        // N=0 かつ空間次元の積が usize をオーバーフローする形状でも、spatial の
        // 積計算より前に N==0 を判定して空テンソルを返す（先に計算すると
        // 誤って `ElementCountOverflow` になる）。
        let xt = Tensor::<f32>::new(Vec::new(), &[0, 2, usize::MAX / 2, 4]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let y = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap();
        assert_eq!(y.shape(), &[0, 2, usize::MAX / 2, 4]);
    }

    #[test]
    fn nan_propagates() {
        let xt = Tensor::<f32>::new(vec![f32::NAN, 1.0], &[1, 2]).unwrap();
        let scale = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let bias = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let mean = Tensor::<f32>::new(vec![0.0, 0.0], &[2]).unwrap();
        let var = Tensor::<f32>::new(vec![1.0, 1.0], &[2]).unwrap();
        let y = batch_normalization(&xt, &scale, &bias, &mean, &var, &BatchNormAttrs::default())
            .unwrap();
        assert!(y.get(&[0, 0]).unwrap().is_nan());
    }
}
