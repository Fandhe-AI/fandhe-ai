//! `TypedOps<half::f16>` の Metal 実装（イシュー #1705・親 #1651・
//! `docs/backend-dtype-dispatch-design.md` §4.2「最小集合 8 演算」）。
//!
//! # `gemm`: `dispatch_f16_auto_unverified`（動的タイル選択）への内部結線
//!
//! `MetalGemm::dispatch_f16_auto_unverified`（`tile::select_for_device` による動的選択）は `tests/gemm_f16_auto_parity.rs`
//! （`#[ignore]`。M4 Max 実機 8/8 PASS）を持つが、`_unverified` suffix・`#[doc(hidden)]` は「精度未検証カーネルを検証済み
//! production 入口へ直接結線しない」安全境界で、イシュー #1651 の承認事項 §7-4 が未承認のため維持する。本ファイルの
//! `gemm` は `cached_context`／`cached_gemm` 経由で `MetalGemm` を取得して委譲する薄いパススルーで、タイル選択は複製しない。
//! 到達できるのは `Tensor<f16>` 型の `TypedOps<f16>::gemm` だけで、f32 側 `BackendOps::gemm` からの暗黙の迂回や
//! `f32` への暗黙フォールバックは存在しない（fail-closed。`.claude/rules/security.md` A08）。
//!
//! # 残り 7 演算: f32 昇格 → 既存 Metal `BackendOps` カーネル → 1 回丸め
//!
//! `add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` は `backend-cpu::typed_f16`（#1698）・`backend-cuda::typed_f16`（#1703）
//! と同じ合成方式: [`Tensor::host_slice`] で読み出して `f16::to_f32` で昇格 → 既存 `<MetalBackendOps as BackendOps>`
//! の演算へ委譲（f32 カーネル・ブロードキャスト規則・エラー変換を継承）→ `f16::from_f32`（最近接偶数丸め）で 1 回だけ丸める。
//! 各メソッドは構造的に `f16::from_f32(BackendOps::op(upcast(x)))` を満たす。`sum`／`max` は `reduce::MetalReduce`
//! 結線済みで、範囲外 `dim`（デバイス非接触で `ShapeMismatch`）を除き実際にデバイスへ到達し、ホスト側 silent fallback は持たない。
//!
//! # スコープ外
//!
//! Metal `half` 専用 elementwise／reduction カーネル・f16 NT/TN strided 入口（いずれも性能最適化）・`_unverified`／
//! `#[doc(hidden)]` の解除（§7-4 の別途承認事項）・bf16（#1706）・`Var`／`Tape`／VJP・facade 公開面への昇格・
//! `MemoryOps`／`DeviceBuffer<f16>` 常駐経路（段階 B）は対象外（`docs/backend-dtype-dispatch-design.md` §7〜§8）。

use half::f16;

use fandhe_ai_tensor_core::device::BackendError;
use fandhe_ai_tensor_core::{BackendOps, Tensor, TypedOps, gemm_out_shape};

use crate::context_cache;
use crate::error::MetalError;
use crate::memory::map_metal_error;
use crate::ops::MetalBackendOps;

/// `Tensor<f16>` を `Tensor<f32>` へソフトウェア変換で昇格する
/// （`crates/backend-cpu/src/typed_f16.rs::upcast_f16` と同型）。
///
/// [`Tensor::host_slice`] で読み出す（contiguous なら借用・非
/// contiguous な view は 1 回だけ実体化）ため、呼び出し元の非
/// contiguous view（`transpose_2d`／`narrow`／`broadcast_to` 等）を
/// そのまま渡してよい。shape 自体は `f16`→`f32` で変わらないため
/// `Tensor::new` の失敗は契約上到達しないはずだが、`Tensor` 実装の
/// 不変条件違反に対する fail-safe として型付きエラーで受ける。
fn upcast_f16(t: &Tensor<f16>) -> Result<Tensor<f32>, BackendError> {
    let promoted: Vec<f32> = t.host_slice().iter().map(|v| v.to_f32()).collect();
    Tensor::new(promoted, t.shape()).map_err(|e| {
        BackendError::KernelLaunchFailed(format!(
            "typed_f16::upcast_f16: shape 不変のはずの Tensor::new が失敗した: {e}"
        ))
    })
}

/// `Tensor<f32>` を `Tensor<f16>` へ最近接偶数丸めで降格する
/// （[`upcast_f16`] と対になるヘルパー）。
fn downcast_f32(t: &Tensor<f32>) -> Result<Tensor<f16>, BackendError> {
    let rounded: Vec<f16> = t.host_slice().iter().map(|&v| f16::from_f32(v)).collect();
    Tensor::new(rounded, t.shape()).map_err(|e| {
        BackendError::KernelLaunchFailed(format!(
            "typed_f16::downcast_f32: shape 不変のはずの Tensor::new が失敗した: {e}"
        ))
    })
}

impl TypedOps<f16> for MetalBackendOps {
    /// `MetalGemm::dispatch_f16_auto_unverified`（動的タイル選択の
    /// f16 自動経路）への薄いパススルー（モジュール doc 参照）。
    ///
    /// デバイスに触れる前に shape 検証を行い、失敗は
    /// `ShapeMismatch` として即座に返す（`ops::MetalBackendOps::gemm`
    /// と同じ「デバイス呼び出し前に事前検証」契約）。
    fn gemm(&self, a: &Tensor<f16>, b: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let out_shape =
            gemm_out_shape(a.shape(), b.shape()).map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];

        let a_owned = a.host_slice();
        let b_owned = b.host_slice();

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = gemm
            .dispatch_f16_auto_unverified(&ctx, &a_owned, &b_owned, m, n, k)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// f16 入力を f32 へ昇格し、既存 `BackendOps::add`（ブロードキャスト
    /// 規則は f32 版と同一）へ委譲してから f16 へ丸める。
    fn add(&self, a: &Tensor<f16>, b: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let b32 = upcast_f16(b)?;
        let out32 = BackendOps::add(self, &a32, &b32)?;
        downcast_f32(&out32)
    }

    /// `add` と同型。既存 `BackendOps::mul` へ委譲する。
    fn mul(&self, a: &Tensor<f16>, b: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let b32 = upcast_f16(b)?;
        let out32 = BackendOps::mul(self, &a32, &b32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::relu` へ委譲する。
    fn relu(&self, a: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let out32 = BackendOps::relu(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::exp` へ委譲する。f16 表現範囲
    /// （`|x| <= 65504`）を超える結果は `f16::from_f32` により
    /// `f16::INFINITY`／`f16::NEG_INFINITY` へ丸められる（IEEE 754
    /// 挙動。CPU／CUDA 版と同じ既知事項）。
    fn exp(&self, a: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let out32 = BackendOps::exp(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::tanh` へ委譲する。
    fn tanh(&self, a: &Tensor<f16>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let out32 = BackendOps::tanh(self, &a32)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::sum`（f32。イシュー #1896 で `reduce::
    /// MetalReduce` へ結線済み）へ委譲する。モジュール doc「`sum` は
    /// 結線済み」参照。
    fn sum(&self, a: &Tensor<f16>, dim: Option<usize>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let out32 = BackendOps::sum(self, &a32, dim)?;
        downcast_f32(&out32)
    }

    /// 既存 `BackendOps::max`（f32。同上）へ委譲する。
    fn max(&self, a: &Tensor<f16>, dim: Option<usize>) -> Result<Tensor<f16>, BackendError> {
        let a32 = upcast_f16(a)?;
        let out32 = BackendOps::max(self, &a32, dim)?;
        downcast_f32(&out32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: &[f32], shape: &[usize]) -> Tensor<f16> {
        let d: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
        Tensor::new(d, shape).unwrap()
    }

    /// `typed_ops_f16()` accessor が `Some` を返し、`typed_ops_f64()`
    /// は既定 `None`（本ファイルが `impl TypedOps<f64>` を追加しない
    /// ため）のままであることを確認する（イシュー #1705 の中核契約。
    /// デバイス非接触）。
    #[test]
    fn typed_ops_f16_is_some_and_typed_ops_f64_is_none() {
        let ops = MetalBackendOps::new();
        assert!(BackendOps::typed_ops_f16(&ops).is_some());
        assert!(BackendOps::typed_ops_f64(&ops).is_none());
    }

    /// shape 不一致は `cached_context`（デバイス取得）に一切触れる前に
    /// `ShapeMismatch` を返す。
    #[test]
    fn gemm_rejects_shape_mismatch_before_touching_device() {
        let ops = MetalBackendOps::new();
        let a = t(&[1.0, 2.0, 3.0], &[1, 3]);
        let b = t(&[1.0, 2.0], &[2, 1]);
        let err = TypedOps::<f16>::gemm(&ops, &a, &b).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    /// `add`／`mul` はブロードキャスト不能な shape 不一致を、デバイスに
    /// 触れる前に `elementwise_binary`（`ops.rs`）の
    /// `broadcast_with` が `ShapeMismatch` として返す
    /// （`crates/backend-cuda/src/typed_f16.rs` と同型の是正——戻り値の
    /// `Result` を実際に検査し、shape 検証欠落や常時エラー化を検出
    /// できるようにする）。
    #[test]
    fn add_mul_reject_shape_mismatch_before_touching_device() {
        let ops = MetalBackendOps::new();
        let a = t(&[1.0, -2.0, 3.0], &[3]);
        let b = t(&[3.0, 4.0], &[2]);
        let add_err = TypedOps::<f16>::add(&ops, &a, &b).unwrap_err();
        assert!(matches!(add_err, BackendError::ShapeMismatch(_)));
        let mul_err = TypedOps::<f16>::mul(&ops, &a, &b).unwrap_err();
        assert!(matches!(mul_err, BackendError::ShapeMismatch(_)));
    }

    /// `max` の範囲外 `dim` は f16／f32 とも `ShapeMismatch` で、デバイス
    /// 初期化より前に決まる（イシュー #3475 で結線済み）。
    #[test]
    fn max_rejects_out_of_range_dim_before_touching_device() {
        let ops = MetalBackendOps::new();
        let a16 = t(&[1.0, 5.0, 3.0, 2.0], &[2, 2]);
        let a32 = upcast_f16(&a16).unwrap();
        assert!(matches!(
            TypedOps::<f16>::max(&ops, &a16, Some(5)),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            BackendOps::max(&ops, &a32, Some(5)),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// `sum` は範囲外 `dim` を [`fandhe_ai_tensor_core::ops_shape::
    /// reduce_out_shape`] がデバイス取得（`context_cache::
    /// cached_context`）より前に `ShapeMismatch` として拒否する
    /// （`ops.rs::MetalBackendOps::sum` 実装コメント「検査順序」参照。
    /// デバイス非接触のため非 `#[ignore]`。有効な `dim`〈`None`／
    /// `Some(0)`〉での実デバイス委譲は `sum_matches_f32_backend_ops_
    /// rounded_bit_exact`〈`#[ignore]`〉が担う）。
    #[test]
    fn sum_rejects_out_of_range_dim_before_touching_device() {
        let ops = MetalBackendOps::new();
        let a16 = t(&[1.0, 5.0, 3.0, 2.0], &[2, 2]);
        let a32 = upcast_f16(&a16).unwrap();

        let sum16 = TypedOps::<f16>::sum(&ops, &a16, Some(5));
        let sum32 = BackendOps::sum(&ops, &a32, Some(5));
        assert!(matches!(sum16, Err(BackendError::ShapeMismatch(_))));
        assert!(matches!(sum32, Err(BackendError::ShapeMismatch(_))));
    }

    /// `sum`（イシュー #1896 で `reduce::MetalReduce` へ結線済み）が
    /// `f16::from_f32(BackendOps::sum(f32))` と要素ごと bit 一致する
    /// ことを Metal 実機で検証する（モジュール doc「`sum` は結線済み」
    /// の直接検証。`None`／`Some(0)` はいずれも実デバイスへ到達する
    /// ため `#[ignore]`）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn sum_matches_f32_backend_ops_rounded_bit_exact() {
        let _gpu = crate::test_gpu_lock::shared();
        let ops = MetalBackendOps::new();
        let a16 = t(&[1.0, 5.0, 3.0, 2.0], &[2, 2]);
        let a32 = upcast_f16(&a16).unwrap();

        for dim in [None, Some(0)] {
            let v16 = TypedOps::<f16>::sum(&ops, &a16, dim).unwrap();
            let v32 = BackendOps::sum(&ops, &a32, dim).unwrap();
            let rounded32: Vec<f32> = v32
                .host_slice()
                .iter()
                .map(|&x| f16::from_f32(x).to_f32())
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

    /// [`upcast_f16`]／[`downcast_f32`] の往復が f16 表現可能な既知値で
    /// bit 一致することを確認する（デバイス不要）。
    #[test]
    fn upcast_downcast_roundtrip_matches_known_values() {
        let a = t(&[1.0, -2.5, 0.0, 4.0], &[4]);
        let a32 = upcast_f16(&a).unwrap();
        assert_eq!(a32.host_slice().to_vec(), vec![1.0, -2.5, 0.0, 4.0]);
        let back = downcast_f32(&a32).unwrap();
        assert_eq!(
            back.host_slice()
                .iter()
                .map(|v| v.to_f32())
                .collect::<Vec<_>>(),
            vec![1.0, -2.5, 0.0, 4.0]
        );
    }
}
