//! `TypedOps<half::bf16>` の Metal 実装（イシュー #1706・親 #1651・
//! `docs/backend-dtype-dispatch-design.md` §5「bf16 × Metal」・§13）。
//!
//! # 実装方式: ホスト側 bf16⇔f32 変換＋既存 f32 `BackendOps` への委譲
//!
//! CUDA（#1704）・CPU（#1699）と同型の 3 段構成: 昇格 [`crate::typed_bf16_convert::upcast_bf16`] → 既存
//! `BackendOps` の演算（8 演算とも既存 Metal f32 経路。専用 MSL カーネルは追加しない）→ 丸め
//! [`crate::typed_bf16_convert::downcast_f32`]。各メソッドは構造的に `bf16::from_f32(BackendOps::op(upcast(x)))`
//! を満たす（`tests/typed_ops_bf16_parity.rs` の層 1）。この実装可否は MSL `bfloat`／`simdgroup_bfloat8x8` の
//! 実機可用性（`crate::typed_bf16_probe_diag_tests` のコンパイルプローブ。未実測。設計 §13.1）に依存しない。
//!
//! - `gemm` は `BackendOps::gemm` ではなく `gemm_fp32_strict` へ委譲する: `gemm` は split-K opt-in 経路
//!   （`dispatch_auto`）へ委譲するが、Metal の `gemm_fp32_strict` は既定実装のままで現時点は実質同一経路。
//!   CUDA 版（TF32 opt-in を避ける）との対称性と「opt-in 精度モードを参照しない」意図のため選ぶ。
//! - `sum`／`max` は `reduce::MetalReduce` 結線済みの `BackendOps::sum`／`max` を呼び 1 回丸める
//!   （範囲外 `dim` はデバイス非接触で `ShapeMismatch`）。
//! - accessor `typed_ops_bf16` は無条件に `Some(self)`（実体は ZST でデバイス初期化に触れない。実機不在・演算失敗は
//!   各演算が型付きエラーで返す）。丸めは最近接偶数丸め、ブロードキャストは f32 版と同一、非 contiguous view は
//!   `host_slice()` で実体化する。新規 MSL カーネルが無いため REQ-8（カーネル境界検査）の新規対象は生じない。
//!
//! # スコープ外
//!
//! デバイス常駐ネイティブ bf16 経路（プローブ結果が可の場合の後続候補。設計文書 §8「段階 B」）・Metal
//! `TypedOps<f64>`（恒久 `Unsupported`）／`TypedOps<f16>`（#1705）・`Var`／`Tape`／VJP・facade 公開面への昇格・
//! M4 Max 実機での `#[ignore]` テスト実測（未実測。設計文書 §13.6 記入欄）。

use half::bf16;

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, Tensor, TypedOps};

use crate::ops::MetalBackendOps;
use crate::typed_bf16_convert::{downcast_f32, upcast_bf16};

impl TypedOps<bf16> for MetalBackendOps {
    /// bf16 入力を f32 へ昇格し、`BackendOps::gemm_fp32_strict`
    /// （モジュール doc「`gemm` は `gemm_fp32_strict` へ委譲する」参照）
    /// へ委譲してから bf16 へ 1 回丸める。
    fn gemm(&self, a: &Tensor<bf16>, b: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let b32 = upcast_bf16(b)?;
        let out32 = BackendOps::gemm_fp32_strict(self, &a32, &b32)?;
        downcast_f32(&out32)
    }

    /// bf16 入力を f32 へ昇格し、既存 `BackendOps::add`（ブロードキャスト
    /// 規則は f32 版と同一）へ委譲してから bf16 へ丸める。
    fn add(&self, a: &Tensor<bf16>, b: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let b32 = upcast_bf16(b)?;
        let out32 = BackendOps::add(self, &a32, &b32)?;
        downcast_f32(&out32)
    }

    /// `add` と同型。既存 `BackendOps::mul` へ委譲する。
    fn mul(&self, a: &Tensor<bf16>, b: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let b32 = upcast_bf16(b)?;
        let out32 = BackendOps::mul(self, &a32, &b32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::relu` へ委譲する。
    fn relu(&self, a: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let out32 = BackendOps::relu(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::exp` へ委譲する。bf16 表現範囲を超える結果は
    /// `bf16::from_f32` により `bf16::INFINITY`／`bf16::NEG_INFINITY`
    /// へ丸められる（IEEE 754 挙動。モジュール doc「数値・意味論上の
    /// 明文化事項」参照）。
    fn exp(&self, a: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let out32 = BackendOps::exp(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::tanh` へ委譲する。
    fn tanh(&self, a: &Tensor<bf16>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let out32 = BackendOps::tanh(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::sum` へ委譲する（イシュー #1896 で
    /// `reduce::MetalReduce` へ結線済み。モジュール doc「`sum` は
    /// 結線済み」参照。bf16 側は f32 より高機能にせず、実デバイスの
    /// CPU 参照実装 bit 一致値を `bf16::from_f32` で 1 回丸める）。
    fn sum(&self, a: &Tensor<bf16>, dim: Option<usize>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let out32 = BackendOps::sum(self, &a32, dim)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::max`（イシュー #3475 で結線済み）へ委譲する。
    fn max(&self, a: &Tensor<bf16>, dim: Option<usize>) -> Result<Tensor<bf16>, BackendError> {
        let a32 = upcast_bf16(a)?;
        let out32 = BackendOps::max(self, &a32, dim)?;
        downcast_f32(&out32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// accessor 経由の到達性（デバイス初期化不要）。`MetalBackendOps`
    /// は ZST・`new()` は常時成功するため実機なしでも検証できる。
    #[test]
    fn typed_ops_bf16_accessor_returns_some_without_device_init() {
        let metal = MetalBackendOps::new();
        let ops: &dyn BackendOps = &metal;
        assert!(
            ops.typed_ops_bf16().is_some(),
            "typed_ops_bf16 accessor must always return Some for MetalBackendOps"
        );
    }

    /// `max` の範囲外 `dim` がデバイス初期化なしで `ShapeMismatch` を
    /// 返すことを確認する（実機不要）。
    #[test]
    fn max_rejects_out_of_range_dim_without_device_init() {
        let metal = MetalBackendOps::new();
        let a = Tensor::new(vec![bf16::from_f32(1.0), bf16::from_f32(-2.0)], &[1, 2]).unwrap();

        assert!(matches!(
            TypedOps::<bf16>::max(&metal, &a, Some(5)),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// `max` が `bf16::from_f32(BackendOps::max(f32))` と一致することを
    /// Metal 実機で検証する（イシュー #3475）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn max_matches_f32_backend_ops_rounded_bit_exact() {
        let _gpu = crate::test_gpu_lock::shared();
        let metal = MetalBackendOps::new();
        let a = Tensor::new(vec![bf16::from_f32(1.0), bf16::from_f32(-2.0)], &[1, 2]).unwrap();
        let a32 = upcast_bf16(&a).unwrap();

        let v16 = TypedOps::<bf16>::max(&metal, &a, None).unwrap();
        let v32 = BackendOps::max(&metal, &a32, None).unwrap();
        let rounded32: Vec<f32> = v32
            .host_slice()
            .iter()
            .map(|&x| bf16::from_f32(x).to_f32())
            .collect();
        let got: Vec<f32> = v16.host_slice().iter().map(|x| x.to_f32()).collect();
        assert_eq!(got, rounded32);
    }

    /// `sum`（イシュー #1896 で `reduce::MetalReduce` へ結線済み）が
    /// `bf16::from_f32(BackendOps::sum(f32))` と一致することを Metal
    /// 実機で検証する（実デバイスへ到達するため `#[ignore]`）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn sum_matches_f32_backend_ops_rounded_bit_exact() {
        let _gpu = crate::test_gpu_lock::shared();
        let metal = MetalBackendOps::new();
        let a = Tensor::new(vec![bf16::from_f32(1.0), bf16::from_f32(-2.0)], &[1, 2]).unwrap();
        let a32 = upcast_bf16(&a).unwrap();

        let v16 = TypedOps::<bf16>::sum(&metal, &a, None).unwrap();
        let v32 = BackendOps::sum(&metal, &a32, None).unwrap();
        let rounded32: Vec<f32> = v32
            .host_slice()
            .iter()
            .map(|&x| bf16::from_f32(x).to_f32())
            .collect();
        assert_eq!(
            v16.host_slice()
                .iter()
                .map(|v| v.to_f32())
                .collect::<Vec<_>>(),
            rounded32
        );
    }
}
