//! `ScalarUnaryOp`／`ScalarBinaryOp`（`tensor-core::scalar_op`）の CPU 参照実装。
//!
//! `elementwise.rs` の 2 層構成（スライスカーネル層／Tensor 入口層）・並列化方針
//! （[`crate::elementwise::PARALLEL_THRESHOLD`] 未満は逐次）・非 contiguous 入力の読み出し経路
//! （[`crate::elementwise::ElementwiseReadOperand`]・`Tensor::get` への二段フォールバック）を
//! 踏襲し、演算本体を `fn` ポインタではなく `ScalarUnaryOp`／`ScalarBinaryOp`（`Copy` な enum）で
//! 受け取る汎用ループにする（演算追加ごとに専用スライス関数を増やさないため。
//! `crate::scalar_op` モジュール doc「動機」参照）。
//!
//! # 既存演算（`add`／`mul`／`exp`／`tanh`）との bit 同一性
//!
//! 縮約を持たない map 演算で、逐次／`rayon` 並列のどちらでも結果は変わらない。`apply` は既存の
//! `add_slice`/`mul_slice`/`exp_slice`/`tanh_slice` と同一の 1 回の IEEE 754 演算を行うため、
//! 汎用ループは既存カーネルと **bit 同一**（`tests/scalar_op_parity.rs` で確認）。
//!
//! **`ScalarUnaryOp::Relu` のみ例外**: 既存 `BackendOps::relu`（`f32::max` で `NaN` を伝播しない）と
//! 異なり `NaN` を明示的に伝播する。非 `NaN` 入力では `x.max(0.0)` と同値で bit 同一
//! （意図的な差異。`docs/scalar-op-dispatch-design.md` §3.6 参照）。

use fandhe_ai_tensor_core::{
    Element, ScalarBinaryOp, ScalarUnaryOp, ShapeError, Tensor, elementwise_out_shape,
};
use rayon::prelude::*;

use crate::elementwise::{ElementwiseReadOperand, PARALLEL_THRESHOLD, increment_index};

// --- スライスカーネル層 ---

/// 単項スカラー演算のスライスカーネル（`out[i] = op.apply(a[i])`）。
/// `a`/`out` の長さ不一致は `assert_eq!`（release ビルドでも有効。
/// `elementwise.rs` の `*_slice` 関数群と同じ契約）で検査する。
fn scalar_unary_slice(a: &[f32], op: ScalarUnaryOp, out: &mut [f32]) {
    assert_eq!(a.len(), out.len(), "scalar_unary_slice: length mismatch");
    if a.len() >= PARALLEL_THRESHOLD {
        out.par_iter_mut()
            .zip(a.par_iter())
            .for_each(|(o, &x)| *o = op.apply(x));
    } else {
        for (o, &x) in out.iter_mut().zip(a) {
            *o = op.apply(x);
        }
    }
}

/// 2 項スカラー演算のスライスカーネル（`out[i] = op.apply(a[i], b[i])`）。
fn scalar_binary_slice(a: &[f32], b: &[f32], op: ScalarBinaryOp, out: &mut [f32]) {
    assert_eq!(
        a.len(),
        b.len(),
        "scalar_binary_slice: length mismatch (a vs b)"
    );
    assert_eq!(
        a.len(),
        out.len(),
        "scalar_binary_slice: length mismatch (a vs out)"
    );
    if a.len() >= PARALLEL_THRESHOLD {
        out.par_iter_mut()
            .zip(a.par_iter())
            .zip(b.par_iter())
            .for_each(|((o, &x), &y)| *o = op.apply(x, y));
    } else {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = op.apply(x, y);
        }
    }
}

// --- Tensor 入口層 ---

/// 単項スカラー演算の Tensor 入口（shape 不変。`elementwise::
/// unary_elementwise` と同型の fast path／general path 分岐）。
pub fn scalar_unary(a: &Tensor<f32>, op: ScalarUnaryOp) -> Result<Tensor<f32>, ShapeError> {
    if let Some(sa) = a.as_slice() {
        let mut out = vec![0.0f32; sa.len()];
        scalar_unary_slice(sa, op, &mut out);
        return Tensor::new(out, a.shape());
    }

    let shape = a.shape();
    let numel = a.numel();
    let mut out = Vec::with_capacity(numel);
    let mut index = vec![0usize; shape.len()];
    for _ in 0..numel {
        let x = a.get(&index);
        debug_assert!(
            x.is_some(),
            "scalar_unary: shape 走査ロジックのバグにより index {index:?} が範囲外になった"
        );
        out.push(op.apply(x.unwrap_or_else(Element::zero)));
        increment_index(&mut index, shape);
    }
    Tensor::new(out, shape)
}

/// 2 項スカラー演算の Tensor 入口（ブロードキャスト対応。`elementwise::
/// binary_elementwise` と同型の 3 段フォールバック: fast path
/// （両 view が contiguous）→ stride 読み（[`ElementwiseReadOperand`]。
/// 両オペランドとも非負 stride）→ `Tensor::get` 経由の走査）。
pub fn scalar_binary(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    op: ScalarBinaryOp,
) -> Result<Tensor<f32>, ShapeError> {
    let out_shape = elementwise_out_shape(a.shape(), b.shape())?;
    let ba = a.broadcast_to(&out_shape)?;
    let bb = b.broadcast_to(&out_shape)?;

    if let (Some(sa), Some(sb)) = (ba.as_slice(), bb.as_slice()) {
        let mut out = vec![0.0f32; sa.len()];
        scalar_binary_slice(sa, sb, op, &mut out);
        return Tensor::new(out, &out_shape);
    }

    let numel = out_shape.iter().product::<usize>();
    let mut index = vec![0usize; out_shape.len()];

    if let (Some(a_op), Some(b_op)) = (
        ElementwiseReadOperand::classify(&ba),
        ElementwiseReadOperand::classify(&bb),
    ) {
        let mut out = Vec::with_capacity(numel);
        for flat in 0..numel {
            let x = a_op.read(&index, flat);
            let y = b_op.read(&index, flat);
            debug_assert!(
                x.is_some() && y.is_some(),
                "scalar_binary: as_view_slice の span 保証が破れ、境界外アクセスを検知した (index {index:?})"
            );
            out.push(op.apply(
                x.unwrap_or_else(Element::zero),
                y.unwrap_or_else(Element::zero),
            ));
            increment_index(&mut index, &out_shape);
        }
        return Tensor::new(out, &out_shape);
    }

    let mut out = Vec::with_capacity(numel);
    for _ in 0..numel {
        let x = ba.get(&index);
        let y = bb.get(&index);
        debug_assert!(
            x.is_some() && y.is_some(),
            "scalar_binary: shape 走査ロジックのバグにより index {index:?} が範囲外になった"
        );
        out.push(op.apply(
            x.unwrap_or_else(Element::zero),
            y.unwrap_or_else(Element::zero),
        ));
        increment_index(&mut index, &out_shape);
    }
    Tensor::new(out, &out_shape)
}

#[cfg(test)]
mod tests {
    //! `PARALLEL_THRESHOLD`（逐次／`rayon` 並列の切り替え境界）をまたぐ入力サイズで bit 同一に
    //! なることの検証。しきい値は `super::PARALLEL_THRESHOLD`
    //! （`crate::elementwise::PARALLEL_THRESHOLD` の re-export）を使い、値を複製しない。
    //! 判定式・許容誤差の独自定義は行わない（`tests/scalar_op_parity.rs` と同じ bit 同一判定）。

    use bench_harness::rng::Xorshift64Star;
    use fandhe_ai_tensor_core::{ScalarBinaryOp, ScalarUnaryOp, Tensor};

    use super::{PARALLEL_THRESHOLD, scalar_binary, scalar_unary};

    fn bits_eq(a: &Tensor<f32>, b: &[f32]) -> bool {
        let av = a.contiguous();
        let av = av.as_slice().expect("contiguous() は常に as_slice() 可能");
        av.len() == b.len() && av.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn scalar_unary_parallel_threshold_boundary_matches_sequential_reference() {
        let mut rng = Xorshift64Star::new(0x1634_1003);
        for &len in &[
            PARALLEL_THRESHOLD - 1,
            PARALLEL_THRESHOLD,
            PARALLEL_THRESHOLD + 1,
        ] {
            let data = rng.fill_vec(len);
            let a = Tensor::new(data.clone(), &[len]).unwrap();
            let expected: Vec<f32> = data.iter().map(|&x| ScalarUnaryOp::Relu.apply(x)).collect();
            let out = scalar_unary(&a, ScalarUnaryOp::Relu).unwrap();
            assert!(
                bits_eq(&out, &expected),
                "scalar_unary(Relu) at len={len}: 境界越え不一致"
            );
        }
    }

    #[test]
    fn scalar_binary_parallel_threshold_boundary_matches_sequential_reference() {
        let mut rng = Xorshift64Star::new(0x1634_1004);
        for &len in &[
            PARALLEL_THRESHOLD - 1,
            PARALLEL_THRESHOLD,
            PARALLEL_THRESHOLD + 1,
        ] {
            let a_data = rng.fill_vec(len);
            let b_data = rng.fill_vec(len);
            let a = Tensor::new(a_data.clone(), &[len]).unwrap();
            let b = Tensor::new(b_data.clone(), &[len]).unwrap();
            let expected: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(&x, &y)| ScalarBinaryOp::Add.apply(x, y))
                .collect();
            let out = scalar_binary(&a, &b, ScalarBinaryOp::Add).unwrap();
            assert!(
                bits_eq(&out, &expected),
                "scalar_binary(Add) at len={len}: 境界越え不一致"
            );
        }
    }
}
