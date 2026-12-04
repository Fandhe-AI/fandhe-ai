//! ONNX オペを「入力テンソル＋属性 → 出力テンソル」の単体演算として提供する。
//!
//! - 算術・活性化・正規化系（`arith`／`activation`／`gemm`／`matmul`／`softmax`／
//!   `layer_norm`／`batch_norm`／`global_average_pool`）と `conv`・`pool` は
//!   `tensor-core::Tensor<f32>` 専用の純粋関数。
//! - 形状系（`shape_ops`／`shape_transform`／`gather`／`concat`／`slice`）は要素コピーのみで
//!   算術を伴わないため `T: Element` でジェネリック。`Cast`（`cast`）は dtype ごとに
//!   型安全な変換関数を個別に持つ。
//! - `MaxPool`／`AveragePool`（`pool.rs`）は import 専用で、export allowlist
//!   （`export_ops::SUPPORTED_OP_TYPES`）には含まれない（`docs/onnx-model-zoo-parity.md` §5）。
//!
//! ONNX proto のデコードやグラフ実行順序の解決には関与しない。属性は proto 由来の型に
//! 依存しないプレーンな構造体・スライスで受け取る。op 名 → 関数の解決は
//! [`crate::onnx::interp`] が担う。`Clip`／`Tanh`／`Gelu`／`Where`／`Expand`／`ReduceMean`／
//! `Pad`／`Resize` は本モジュールを経由せず `fandhe_ai_autodiff::Var` の同名演算へ委譲され、
//! `interp` から到達可能（`crate::onnx::interp_ext` 参照）。対応 op は絶対数を書かず、
//! ディスパッチ表（`interp::run_impl`）を正とする。

mod activation;
mod arith;
mod auto_pad;
mod batch_norm;
mod cast;
mod concat;
mod constant;
mod conv;
mod error;
mod gather;
mod gemm;
mod global_average_pool;
mod layer_norm;
mod matmul;
mod pool;
mod shape_ops;
mod shape_transform;
mod slice;
mod softmax;

pub use activation::{erf, relu, sigmoid};
pub use arith::{add, add_i64, div, div_i64, mod_i64, modulo, mul, mul_i64, sqrt};
pub use batch_norm::{BatchNormAttrs, batch_normalization};
pub use cast::{
    cast_bool_to_float, cast_f16_to_float, cast_to_bool, cast_to_f16, cast_to_float, cast_to_int64,
    check_supported_cast_target,
};
pub use concat::concat;
pub use constant::{ConstantValue, constant};
pub use conv::{ConvAttrs, conv};
pub use error::OpError;
pub use gather::gather;
pub use gemm::{GemmAttrs, gemm};
pub use global_average_pool::global_average_pool;
pub use layer_norm::{LayerNormAttrs, layer_normalization};
pub use matmul::matmul;
pub use pool::{PoolAttrs, average_pool, max_pool};
pub use shape_ops::{shape, unsqueeze};
pub use shape_transform::{flatten, reshape, squeeze, transpose};
pub use slice::{SliceParams, slice};
pub use softmax::softmax;

/// 非信頼な ONNX 属性（`pads`／`kernel_shape` 等、実データテンソルによる自然な上限を
/// 持たない整数属性）に由来する出力バッファの総要素数の実用上限。
///
/// 確保対象の**全軸の積**（`n * c * h_out * w_out` 等）を検査する。`h_out * w_out` だけだと
/// `[1, 64, 1, 1]` のような小さい入力でも `n * c` 倍のメモリを要求できる。`MaxPool`／
/// `AveragePool`（`pool.rs`）と、`Conv2dParams::new` が `padding` の上限を課さない `Conv`
/// （`conv.rs`）が共有する（`.claude/rules/security.md` A03）。閾値の変更はユーザー承認事項。
pub(crate) const MAX_UNTRUSTED_OUTPUT_ELEMENTS: usize = 1 << 26;

/// `dims` の積（出力バッファの総要素数）を `checked_mul` の連鎖で求め、
/// [`MAX_UNTRUSTED_OUTPUT_ELEMENTS`] 以下かどうかを判定する。オーバー
/// フロー（各軸の積が `usize` の範囲を超える）も上限超過として扱う
/// （fail-closed。`pool.rs::ensure_pool_out_bound`／`conv.rs` から呼ばれる）。
pub(crate) fn output_elements_within_bound(dims: &[usize]) -> bool {
    match dims.iter().copied().try_fold(1usize, usize::checked_mul) {
        Some(total) => total <= MAX_UNTRUSTED_OUTPUT_ELEMENTS,
        None => false,
    }
}

/// ONNX の負軸表記（`axis < 0` の場合 `axis + rank`）を正規化し、`[0, rank)` の範囲を
/// 検査する。範囲外の場合は `None`（呼び出し元が `op` 名を添えて `OpError::AxisOutOfRange`
/// を構築する）。全オペ（`Gather`／`Unsqueeze`／`Concat`／`Slice`）が共有する規則
/// （ONNX Operators スキーマの axis 属性の共通仕様）。
pub(crate) fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let rank_i = rank as i64;
    let normalized = if axis < 0 { axis + rank_i } else { axis };
    if normalized < 0 || normalized >= rank_i {
        None
    } else {
        Some(normalized as usize)
    }
}

#[cfg(test)]
mod output_elements_within_bound_tests {
    use super::{MAX_UNTRUSTED_OUTPUT_ELEMENTS, output_elements_within_bound};

    #[test]
    fn accepts_at_cap_and_rejects_over_cap() {
        assert!(output_elements_within_bound(&[
            1,
            MAX_UNTRUSTED_OUTPUT_ELEMENTS
        ]));
        assert!(!output_elements_within_bound(&[
            1,
            MAX_UNTRUSTED_OUTPUT_ELEMENTS + 1
        ]));
    }

    #[test]
    fn checks_the_product_of_all_axes_not_just_a_subset() {
        // `n * c` を含めた全軸の積を検査する（単一軸のみ・部分軸のみの
        // 検査では見逃す組み合わせ）。
        let n = 1;
        let c = 64;
        let h_out = 1;
        let w_out = MAX_UNTRUSTED_OUTPUT_ELEMENTS / 32; // h_out*w_out 単体は上限未満
        assert!(output_elements_within_bound(&[n, 1, h_out, w_out]));
        assert!(!output_elements_within_bound(&[n, c, h_out, w_out]));
    }

    #[test]
    fn overflow_is_rejected() {
        assert!(!output_elements_within_bound(&[usize::MAX, 2]));
    }
}

#[cfg(test)]
mod normalize_axis_tests {
    use super::normalize_axis;

    #[test]
    fn positive_within_range() {
        assert_eq!(normalize_axis(1, 3), Some(1));
    }

    #[test]
    fn negative_wraps_from_end() {
        assert_eq!(normalize_axis(-1, 3), Some(2));
        assert_eq!(normalize_axis(-3, 3), Some(0));
    }

    #[test]
    fn out_of_range_returns_none() {
        assert_eq!(normalize_axis(3, 3), None);
        assert_eq!(normalize_axis(-4, 3), None);
    }
}
