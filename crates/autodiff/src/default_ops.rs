//! `Tape::new()`／`Tape::default()`（無引数 `ops` 版）が使う naive CPU 参照実装。
//!
//! `Tape::new(ops: Box<dyn BackendOps + Send>)` は必須所有値化されたため（`docs/public-api-design.md`
//! §4.1「破壊的変更」節）、無引数 `Tape::new()`／`impl Default for Tape` は本モジュールの
//! `NaiveOps` を結線する compat 入口として残す（`crates/autodiff/src/tape.rs` 参照。ops 必須版は
//! `Tape::new_with_ops`）。`autodiff` は `tests/architecture_boundaries.rs` により具体
//! バックエンドクレート（`backend-cpu`／`backend-cuda`／`backend-metal`）への依存を禁止されているため、
//! `eval.rs`（クレート非公開の naive 参照実装。forward 値計算と数式を共有し、
//! `test_support::TestOps` と同一の委譲先）へそのまま委譲する `BackendOps` 実装を、
//! `#[cfg(test)]` 限定ではなく本番ビルドに含める。`autodiff` クレート単体でも「デフォルト値で動く」
//! ことを保証するための経路で、`Sequential::predict` の既定結線先は本モジュールではない
//! （[`fandhe_ai::tape`]＝`CpuBackendOps`・融合有効。`crates/facade/src/compat/sequential.rs` 参照）。
//!
//! **性能特性**: 融合実行（`FusionPlan::from_ops` 等）を経ない逐次 naive 実装で、`backend-cpu` の
//! 最適化カーネル（`rayon` 並列・BLIS ブロッキング等）と同等の性能を持たない。性能が必要な
//! 呼び出し元は `Tape::new_with_ops(ops)` へ最適化済み `BackendOps` を明示的に渡すか、`facade` の
//! compat 公開面（`fandhe_ai::compat::Sequential::predict`。`docs/public-api-design.md` §4.1
//! 「承認済み内容と結線の実装場所」）を使う。

use fandhe_ai_tensor_core::{
    BackendError, BackendOps, Device, Tensor, broadcast_shape, gemm_out_shape,
};

/// `eval.rs` の naive 参照実装へ委譲する compat 用 `BackendOps`。
/// `gemm`/`add`/`mul`/`relu`/`exp`/`tanh`/`sum`/`max` はいずれも構造的に
/// 失敗しない（`eval.rs` 側が非 fallible なため）が、`BackendOps` の
/// 契約に合わせ `Result` で包む（`test_support::TestOps` と同型）。
pub(crate) struct NaiveOps;

impl BackendOps for NaiveOps {
    fn device(&self) -> Device {
        Device::Cpu
    }

    // `gemm`/`add`/`mul` は `eval.rs` の naive 実装（呼び出し元が shape を事前検証済みという契約）へ
    // 委譲する。`Var` 経由ではグラフ構築時に検証済みだが、`BackendOps` trait は shape 不一致で
    // `ShapeMismatch` を返す契約（`backend_ops.rs`。`CpuBackendOps` も同じ）なので、trait 経由で
    // 直接呼ぶ呼び出し元とも揃えるため同じ検証を行ってから委譲する。`gemm` は 2 次元カーネル入口
    // のため `gemm_out_shape`（2 次元厳密版）で検証する。rank≥3 のバッチ入力は
    // `BackendOps::gemm_batched` の既定合成実装がバッチをほどいて 2 次元ずつ本メソッドを呼ぶため、
    // `NaiveOps` は自動的にバッチ対応になる（facade parity の参照側）。
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        gemm_out_shape(a.shape(), b.shape()).map_err(BackendError::ShapeMismatch)?;
        Ok(crate::eval::matmul(a, b))
    }

    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        broadcast_shape(a.shape(), b.shape()).map_err(BackendError::ShapeMismatch)?;
        Ok(crate::eval::add(a, b))
    }

    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        broadcast_shape(a.shape(), b.shape()).map_err(BackendError::ShapeMismatch)?;
        Ok(crate::eval::mul(a, b))
    }

    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Ok(crate::eval::relu(a))
    }

    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Ok(crate::eval::exp(a))
    }

    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        Ok(crate::eval::tanh(a))
    }

    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        let shape = a.shape().to_vec();
        let out_shape = fandhe_ai_tensor_core::reduce_out_shape(&shape, dim)
            .map_err(BackendError::ShapeMismatch)?;
        Ok(crate::eval::sum(a, dim, &out_shape))
    }

    /// `max` は単位元を持たないため、縮約対象の要素数が 0 の場合は
    /// エラーを返す（`eval::max` 自身は `f32::NEG_INFINITY` を返す
    /// テスト向けの寛容な挙動だが、`backend-cpu::CpuBackendOps::max`
    /// （`reduction::ReduceError::EmptyReduction` → `KernelLaunchFailed`）
    /// と挙動を揃えるための追加検査。`Tape::default()` の compat 経路と
    /// 最適化バックエンド経路とで同一入力に対する挙動を分岐させない。
    /// `sum` は単位元 0 を持つため本検査は不要）。
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        let shape = a.shape().to_vec();
        let out_shape = fandhe_ai_tensor_core::reduce_out_shape(&shape, dim)
            .map_err(BackendError::ShapeMismatch)?;
        // `backend-cpu::reduction::max`（`crates/backend-cpu/src/
        // reduction.rs`）と同じ条件式: 縮約軸の長さが 0 かつ出力要素数が
        // 1 個以上（＝各出力位置の縮約グループが空）の場合のみエラーと
        // する。出力自体が空（他軸も 0）の場合は縮約グループが存在しない
        // ため vacuous に成功とする。
        let is_empty_reduction = match dim {
            None => a.numel() == 0,
            Some(axis) => {
                let axis_len = shape.get(axis).copied().unwrap_or(0);
                let outer: usize = shape[..axis].iter().product();
                let inner: usize = shape[axis + 1..].iter().product();
                axis_len == 0 && outer.saturating_mul(inner) > 0
            }
        };
        if is_empty_reduction {
            return Err(BackendError::KernelLaunchFailed(
                "max: empty reduction has no maximum element".to_string(),
            ));
        }
        Ok(crate::eval::max(a, dim, &out_shape))
    }
}

/// `Tape::default()`（無引数 `ops` 版）が使う既定 `ops`（[`NaiveOps`]）
/// を組み立てる。
pub(crate) fn naive_ops() -> Box<dyn BackendOps + Send> {
    Box::new(NaiveOps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_rejects_shape_mismatch_like_cpu_backend() {
        let a = Tensor::new(vec![1.0_f32; 6], &[2, 3]).unwrap();
        let b = Tensor::new(vec![1.0_f32; 6], &[2, 3]).unwrap();
        let err = NaiveOps.gemm(&a, &b).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn add_rejects_non_broadcastable_shape_mismatch() {
        let a = Tensor::new(vec![1.0_f32; 6], &[2, 3]).unwrap();
        let b = Tensor::new(vec![1.0_f32; 4], &[2, 2]).unwrap();
        let err = NaiveOps.add(&a, &b).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn max_full_reduction_of_empty_tensor_errors_like_cpu_backend() {
        let empty = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let err = NaiveOps.max(&empty, None).unwrap_err();
        assert!(matches!(err, BackendError::KernelLaunchFailed(_)));
    }

    #[test]
    fn max_axis_reduction_over_zero_length_axis_errors_like_cpu_backend() {
        // shape [0, 3] を axis=0 で縮約: 出力は [3]（3 要素）だが各出力
        // 位置の縮約グループは 0 要素（`backend-cpu::reduction::max` と
        // 同じ「出力要素数 > 0 かつ軸長 0」の空縮約ケース）。
        let empty = Tensor::new(Vec::<f32>::new(), &[0, 3]).unwrap();
        let err = NaiveOps.max(&empty, Some(0)).unwrap_err();
        assert!(matches!(err, BackendError::KernelLaunchFailed(_)));
    }

    #[test]
    fn max_axis_reduction_with_vacuous_empty_output_succeeds() {
        // shape [0, 0] を axis=0 で縮約: 出力自体が 0 要素（vacuous）
        // なので縮約グループは実在せず、エラーにならない。
        let empty = Tensor::new(Vec::<f32>::new(), &[0, 0]).unwrap();
        let result = NaiveOps.max(&empty, Some(0)).unwrap();
        assert_eq!(result.numel(), 0);
    }

    #[test]
    fn sum_of_empty_tensor_returns_identity_zero() {
        // `sum` は単位元 0 を持つため `max` と異なりエラーにならない。
        let empty = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let result = NaiveOps.sum(&empty, None).unwrap();
        assert_eq!(result.get(&[]), Some(0.0));
    }
}
