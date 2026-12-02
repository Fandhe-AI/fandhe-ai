//! gather／scatter カーネル（`torch.gather`／`torch.scatter`／`torch.scatter_add` 相当。イシュー #1776）。
//!
//! [`fandhe_ai_tensor_core::BackendOps::gather`]／[`fandhe_ai_tensor_core::BackendOps::scatter`]
//! （`ops.rs`）の CPU 実装本体。呼び出し元（`ops.rs`）が `input`／`index`／`src` の shape を
//! [`fandhe_ai_tensor_core::gather_out_shape`]／[`fandhe_ai_tensor_core::scatter_out_shape`] で
//! 再検査してから委譲する契約のため、本モジュールは渡された `out_shape`（検査・確定済み）を
//! 信頼し shape の再検査は行わない（`ops.rs` 側の二重検査が fail-closed 境界。
//! `.claude/rules/security.md` A08）。
//! `index` の値の範囲（`[0, input.shape()[dim])`）は `Var` 側でも forward 時点で検査済みだが、
//! `Var` を経由しない直接呼び出しでの誤書き込み・panic（release では `debug_assert!` が無効）を
//! 防ぐため、`gather`／`scatter` も自身で `index` の値を検査し、範囲外は
//! `ShapeError::IndexOutOfRange` を返す（判定迂回経路を作らないための独立検査）。
//!
//! **決定的集約順序・精度契約**（[`fandhe_ai_tensor_core::ScatterReduce`] doc を正とする）:
//! `scatter` は `index`（`Add` は `src` も同 shape）を行優先で走査し、`Add` は出力位置ごとの
//! `f64` アキュムレータへ逐次加算して **1 回だけ** `f32` へ downcast する。`Overwrite` は同じ
//! 走査順で最後に処理された値が残る。本実装は単一スレッド逐次ループで、並列化する場合は
//! 出力位置ごとの排他アキュムレータと決定的な reduce 木が要る（`.claude/rules/out-of-scope-tracking.md`）。
//!
//! 読み出しは境界チェック付きの `Tensor::get`（REQ-8）のみで、`unsafe`／`unwrap`／`expect` は使わない
//! （`.claude/rules/coding-rust.md`）。非 contiguous な入力（strided view）も正しく読める。

use fandhe_ai_tensor_core::{ScatterReduce, ShapeError, Tensor};

/// 線形添字（行優先）を `shape` の多次元添字へ展開する
/// （`reduction.rs::unravel` と同じ方針の独立実装。gather／scatter
/// 専用にこのモジュール内で完結させる——`reduction.rs` 側の
/// `unravel` は private のためモジュール間で共有しない）。
fn unravel(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; shape.len()];
    for (axis, &d) in shape.iter().enumerate().rev() {
        if d == 0 {
            out[axis] = 0;
            continue;
        }
        out[axis] = idx % d;
        idx /= d;
    }
    out
}

/// 行優先（C-order）ストライドを計算する（`unravel` と対）。
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// 多次元添字（行優先）を線形添字へ畳み込む（`unravel` の逆演算）。
fn ravel(coords: &[usize], strides: &[usize]) -> usize {
    coords
        .iter()
        .zip(strides.iter())
        .map(|(&c, &s)| c * s)
        .sum()
}

/// shape の要素数積を `checked_mul` の畳み込みで検査する
/// （`tensor-core::tensor::checked_numel` と同型だが `pub(crate)` で
/// クレートを跨いで共有できないため、このモジュール専用に複製する）。
///
/// 空 shape チェック（`out_shape.contains(&0)` 等）より前に無検査の
/// `.iter().product()` を計算すると、末尾軸が 0 でも先行する軸同士の
/// 積が `usize` の範囲でオーバーフローし、overflow-checks 有効時
/// （debug ビルド等）に panic しうる（本番経路の panic 禁止・
/// `.claude/rules/coding-rust.md`。例: `[usize::MAX, 2, 0]` は積が
/// 0 だが `usize::MAX * 2` の時点で既にオーバーフローする）。
/// `gather`／`scatter` の要素数計算はすべて本関数を経由し、
/// オーバーフロー時は `ShapeError::ElementCountOverflow` を返す。
fn checked_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(ShapeError::ElementCountOverflow)
}

/// [`fandhe_ai_tensor_core::BackendOps::gather`] の CPU 実装本体（イシュー #1776）。
/// `out_shape`（＝`index.shape()`）は呼び出し元（`ops.rs`）が検査済みで渡す。各出力位置は
/// 独立読み出しのため決定的集約順序の契約は不要。`index` の値は `[0, dim_size)` を独立検査し、
/// 範囲外は `ShapeError::IndexOutOfRange` を返す（`Var` を経由しない直接呼び出しからの
/// 誤書き込み・panic を防ぐ。モジュール doc 参照）。
pub fn gather(
    input: &Tensor<f32>,
    dim: usize,
    index: &Tensor<i32>,
    out_shape: &[usize],
) -> Result<Tensor<f32>, ShapeError> {
    let dim_size = input.shape()[dim];
    let numel = checked_numel(out_shape)?;
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let coords = unravel(flat, out_shape);
        let dim_idx_raw = index.get(&coords);
        debug_assert!(
            dim_idx_raw.is_some(),
            "gather: index の走査ロジックにバグがあり範囲外になった（契約違反）"
        );
        let dim_idx_raw = dim_idx_raw.unwrap_or(0);
        if dim_idx_raw < 0 || (dim_idx_raw as usize) >= dim_size {
            return Err(ShapeError::IndexOutOfRange {
                dim,
                index: dim_idx_raw as i64,
                dim_size,
            });
        }
        let dim_idx = dim_idx_raw as usize;
        let mut src_coords = coords;
        src_coords[dim] = dim_idx;
        let value = input.get(&src_coords);
        debug_assert!(
            value.is_some(),
            "gather: input の走査ロジックにバグがあり範囲外になった（契約違反。dim_idx は直上で \
             [0, dim_size) を検査済み）"
        );
        out.push(value.unwrap_or(0.0));
    }
    Tensor::new(out, out_shape)
}

/// [`fandhe_ai_tensor_core::BackendOps::scatter`] の CPU 実装本体（イシュー #1776）。
/// 出力 shape は `input.shape()` と恒等。`reduce` で `Overwrite`／`Add` を分岐する
/// （決定的集約順序・精度契約はモジュール doc・[`fandhe_ai_tensor_core::ScatterReduce`] doc を正とする）。
/// `index` の値は `[0, dim_size)` を独立検査し、範囲外は `ShapeError::IndexOutOfRange` を返す
/// （`gather` と同じ方針）。
///
/// **空テンソルの早期リターン**: `out_shape` がいずれかの軸で 0 を含む場合（`numel == 0`）、
/// `row_major_strides` の乗算がオーバーフローしうる（例: `shape=[0, usize::MAX, 2]`）ため、
/// ストライド計算前に空出力を返す。ただし「`input` が空なら `index`／`src` も空」は `dim` 軸では成立しない
/// （`scatter_out_shape` が `idx_s <= in_s` を課すのは非 `dim` 軸のみ。例: `input` shape=[0]・
/// `dim`=0・`index`=[0] は通過し `index_numel == 1`）。`Var` を経由しない直接呼び出しでも、
/// 空出力を返す前に非空 `index` の値範囲を独立に検査し、範囲外は `ShapeError::IndexOutOfRange` を返す。
pub fn scatter(
    input: &Tensor<f32>,
    dim: usize,
    index: &Tensor<i32>,
    src: &Tensor<f32>,
    reduce: ScatterReduce,
) -> Result<Tensor<f32>, ShapeError> {
    let out_shape = input.shape().to_vec();
    let dim_size = out_shape[dim];
    let index_shape = index.shape().to_vec();
    let index_numel = checked_numel(&index_shape)?;
    if out_shape.contains(&0) {
        // 空出力早期リターン（doc の「空テンソルの早期リターン」参照）。`dim` 軸の
        // `input.shape()[dim] == 0` でも非空 `index` は `scatter_out_shape` を通過しうるため、
        // `Var` を経由しない直接呼び出しでも、ストライド計算より前に `index` の値範囲を独立に検査し
        // 範囲外は `ShapeError::IndexOutOfRange` を返す（`gather`／`resolve_pos` と同じ検査）。
        for flat in 0..index_numel {
            let coords = unravel(flat, &index_shape);
            let dim_idx_raw = index.get(&coords);
            debug_assert!(
                dim_idx_raw.is_some(),
                "scatter: index の走査ロジックにバグがあり範囲外になった（契約違反）"
            );
            let dim_idx_raw = dim_idx_raw.unwrap_or(0);
            if dim_idx_raw < 0 || (dim_idx_raw as usize) >= dim_size {
                return Err(ShapeError::IndexOutOfRange {
                    dim,
                    index: dim_idx_raw as i64,
                    dim_size,
                });
            }
        }
        return Tensor::new(Vec::new(), &out_shape);
    }
    let numel = checked_numel(&out_shape)?;
    let out_strides = row_major_strides(&out_shape);

    // `dim` 軸を `dim_idx` へ差し替えた `out_shape` 上の多次元添字を
    // 導出し、`out_strides` で行優先の線形添字へ畳み込む（`Overwrite`・
    // `Add` 両分岐・未知 variant フォールバックで共有する）。`dim_idx`
    // が `[0, dim_size)` を外れる場合は `ShapeError::IndexOutOfRange`
    // を返す。
    let resolve_pos = |flat: usize| -> Result<usize, ShapeError> {
        let coords = unravel(flat, &index_shape);
        let dim_idx_raw = index.get(&coords);
        debug_assert!(
            dim_idx_raw.is_some(),
            "scatter: index の走査ロジックにバグがあり範囲外になった（契約違反）"
        );
        let dim_idx_raw = dim_idx_raw.unwrap_or(0);
        if dim_idx_raw < 0 || (dim_idx_raw as usize) >= dim_size {
            return Err(ShapeError::IndexOutOfRange {
                dim,
                index: dim_idx_raw as i64,
                dim_size,
            });
        }
        let dim_idx = dim_idx_raw as usize;
        let mut dst_coords = coords;
        dst_coords[dim] = dim_idx;
        Ok(ravel(&dst_coords, &out_strides))
    };
    let read_src = |flat: usize| -> f32 {
        let coords = unravel(flat, &index_shape);
        let value = src.get(&coords);
        debug_assert!(
            value.is_some(),
            "scatter: src の走査ロジックにバグがあり範囲外になった（契約違反）"
        );
        value.unwrap_or(0.0)
    };

    match reduce {
        ScatterReduce::Add => {
            let mut acc = Vec::with_capacity(numel);
            for flat in 0..numel {
                let coords = unravel(flat, &out_shape);
                let value = input.get(&coords);
                debug_assert!(
                    value.is_some(),
                    "scatter: input の走査ロジックにバグがあり範囲外になった（契約違反）"
                );
                acc.push(value.unwrap_or(0.0) as f64);
            }
            for flat in 0..index_numel {
                let pos = resolve_pos(flat)?;
                acc[pos] += read_src(flat) as f64;
            }
            let out: Vec<f32> = acc.iter().map(|&v| v as f32).collect();
            Tensor::new(out, &out_shape)
        }
        // `Overwrite`、および `ScatterReduce`（`#[non_exhaustive]`）の
        // 未知 variant は同じ「上書き」意味論へフォールバックする
        // （`autodiff::eval::scatter` と同じ安全側の割り切り方針）。
        reduce => {
            debug_assert!(
                matches!(reduce, ScatterReduce::Overwrite),
                "scatter: 未知の ScatterReduce variant へフォールバックした（契約違反）"
            );
            let mut out = Vec::with_capacity(numel);
            for flat in 0..numel {
                let coords = unravel(flat, &out_shape);
                let value = input.get(&coords);
                debug_assert!(
                    value.is_some(),
                    "scatter: input の走査ロジックにバグがあり範囲外になった（契約違反）"
                );
                out.push(value.unwrap_or(0.0));
            }
            for flat in 0..index_numel {
                let pos = resolve_pos(flat)?;
                out[pos] = read_src(flat);
            }
            Tensor::new(out, &out_shape)
        }
    }
}

/// [`fandhe_ai_tensor_core::BackendOps::one_hot`] の CPU 実装本体
/// （イシュー #1755）。`out_shape`（＝`index.shape() ++ [num_classes]`）
/// は呼び出し元（`ops.rs`）が
/// [`fandhe_ai_tensor_core::one_hot_out_shape`] で検査済みで渡す。
/// `index` の値は `[0, num_classes)` を独立検査し、範囲外は
/// `ShapeError::IndexOutOfRange`（`dim` は末尾軸の位置。呼び出し元
/// `Var::one_hot` の検査と重複するが `gather`／`scatter` と同じ
/// 「`Var` を経由しない直接呼び出しからの誤書き込み・panic を防ぐ」
/// 独立検査の方針。モジュール doc・`.claude/rules/security.md` A08）。
///
/// 各出力位置は `out[row, c] = (index[row] == c) ? 1.0 : 0.0`
/// で独立に決まるため（`gather` と同様）決定的集約順序の契約は不要。
/// `num_classes == 0` は呼び出し元の `one_hot_out_shape` が構造的に
/// `Err` を返すため本関数へは到達しない前提だが、直接呼び出しからの
/// 縦深防御として空出力を返す（`0..0` のループが自然に空になるため
/// 特別扱い不要）。
pub fn one_hot(
    index: &Tensor<i32>,
    num_classes: usize,
    out_shape: &[usize],
) -> Result<Tensor<f32>, ShapeError> {
    let index_shape = if out_shape.is_empty() {
        &[][..]
    } else {
        &out_shape[..out_shape.len() - 1]
    };
    let row_numel = checked_numel(index_shape)?;
    let numel = checked_numel(out_shape)?;
    let mut out = Vec::with_capacity(numel);
    for row in 0..row_numel {
        let coords = unravel(row, index_shape);
        let dim_idx_raw = index.get(&coords);
        debug_assert!(
            dim_idx_raw.is_some(),
            "one_hot: index の走査ロジックにバグがあり範囲外になった（契約違反）"
        );
        let dim_idx_raw = dim_idx_raw.unwrap_or(0);
        if dim_idx_raw < 0 || (dim_idx_raw as usize) >= num_classes {
            return Err(ShapeError::IndexOutOfRange {
                dim: index_shape.len(),
                index: dim_idx_raw as i64,
                dim_size: num_classes,
            });
        }
        let dim_idx = dim_idx_raw as usize;
        for c in 0..num_classes {
            out.push(if c == dim_idx { 1.0 } else { 0.0 });
        }
    }
    Tensor::new(out, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_basic_2d_dim1() {
        // input = [[1,2,3],[4,5,6]], index = [[0,2],[2,1]] along dim=1
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 2, 2, 1], &[2, 2]).unwrap();
        let out = gather(&input, 1, &index, &[2, 2]).unwrap();
        assert_eq!(out.as_slice().unwrap(), &[1.0, 3.0, 6.0, 5.0]);
    }

    #[test]
    fn scatter_overwrite_basic() {
        let input = Tensor::new(vec![0.0; 6], &[2, 3]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 2, 2, 1], &[2, 2]).unwrap();
        let src = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let out = scatter(&input, 1, &index, &src, ScatterReduce::Overwrite).unwrap();
        assert_eq!(out.as_slice().unwrap(), &[1.0, 0.0, 2.0, 0.0, 4.0, 3.0]);
    }

    #[test]
    fn scatter_add_accumulates_duplicates() {
        // 全 index が同一位置 (row 0, col 0) を指す: 加算されるはず。
        let input = Tensor::new(vec![10.0, 0.0, 0.0], &[1, 3]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 0, 0], &[1, 3]).unwrap();
        let src = Tensor::new(vec![1.0, 2.0, 3.0], &[1, 3]).unwrap();
        let out = scatter(&input, 1, &index, &src, ScatterReduce::Add).unwrap();
        assert_eq!(out.as_slice().unwrap(), &[16.0, 0.0, 0.0]);
    }

    #[test]
    fn scatter_add_row_major_order_matches_manual_accumulation() {
        // dim=0 の 2 つの index がともに row=0 を指し、列 0 だけへ
        // 行優先順（`src[0]` → `src[1]`）で逐次加算されることを確認
        // する。
        let input = Tensor::new(vec![0.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 0], &[2, 1]).unwrap();
        let src = Tensor::new(vec![1.5, 2.5], &[2, 1]).unwrap();
        let out = scatter(&input, 0, &index, &src, ScatterReduce::Add).unwrap();
        assert_eq!(out.as_slice().unwrap(), &[4.0, 0.0, 0.0, 0.0]);
    }

    /// `Var` を経由しない直接呼び出しでも `gather` は範囲外添字を型付きエラーで拒否する
    /// （`unwrap_or(0)` による黙った誤り書き込みではなく `ShapeError::IndexOutOfRange`）。
    #[test]
    fn gather_rejects_out_of_range_index() {
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        // dim=1 の dim_size は 3。添字 5 は範囲外。
        let index = Tensor::<i32>::new(vec![0, 5, 2, 1], &[2, 2]).unwrap();
        let err = gather(&input, 1, &index, &[2, 2]).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 1,
                index: 5,
                dim_size: 3,
            }
        );
    }

    /// 負の添字も同様に拒否する。
    #[test]
    fn gather_rejects_negative_index() {
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let index = Tensor::<i32>::new(vec![0, -1, 2, 1], &[2, 2]).unwrap();
        let err = gather(&input, 1, &index, &[2, 2]).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 1,
                index: -1,
                dim_size: 3,
            }
        );
    }

    /// `scatter` も同様に範囲外添字を型付きエラーで拒否する。
    #[test]
    fn scatter_rejects_out_of_range_index() {
        let input = Tensor::new(vec![0.0; 6], &[2, 3]).unwrap();
        let index = Tensor::<i32>::new(vec![0, 9, 2, 1], &[2, 2]).unwrap();
        let src = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let err = scatter(&input, 1, &index, &src, ScatterReduce::Overwrite).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 1,
                index: 9,
                dim_size: 3,
            }
        );
    }

    /// `out_shape`（＝`input.shape()`）がいずれかの軸で 0 を含む場合（`shape=[0, usize::MAX, 2]` 等）でも
    /// `row_major_strides` の乗算オーバーフローに到達せず、空テンソルを返す。
    #[test]
    fn scatter_with_zero_sized_axis_does_not_overflow() {
        let out_shape = [0usize, usize::MAX, 2usize];
        let input = Tensor::new(Vec::<f32>::new(), &out_shape).unwrap();
        let index = Tensor::<i32>::new(Vec::new(), &[0usize, usize::MAX, 2usize]).unwrap();
        let src = Tensor::new(Vec::<f32>::new(), &[0usize, usize::MAX, 2usize]).unwrap();
        let out = scatter(&input, 1, &index, &src, ScatterReduce::Overwrite).unwrap();
        assert_eq!(out.shape(), &out_shape);
        assert_eq!(out.as_slice().unwrap().len(), 0);
    }

    /// 回帰: `input` shape=[0]・`dim`=0 のとき `scatter_out_shape` は `dim` 軸自体に
    /// `index_shape[dim] <= input_shape[dim]` を課さないため、非空 `index` が素通りしうる。
    /// `CpuBackendOps::scatter` の直接呼び出しでも、空出力の早期リターンより前に
    /// 非空 `index` の値範囲を検査し `IndexOutOfRange` で拒否する（`dim_size == 0` のため任意の添字が範囲外）。
    #[test]
    fn scatter_rejects_out_of_range_index_on_zero_sized_dim_axis() {
        let input = Tensor::new(Vec::<f32>::new(), &[0usize]).unwrap();
        let index = Tensor::<i32>::new(vec![0], &[1usize]).unwrap();
        let src = Tensor::new(vec![1.0], &[1usize]).unwrap();
        let err = scatter(&input, 0, &index, &src, ScatterReduce::Overwrite).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 0,
                index: 0,
                dim_size: 0,
            }
        );
    }

    /// 回帰: `gather` は空軸の確認前に要素数積を計算するため、`[0, 2, usize::MAX]` を
    /// `transpose(0, 2)` した shape `[usize::MAX, 2, 0]`（積は 0 だが先頭 2 軸の積が先に
    /// オーバーフローする）で panic しうる。`checked_numel` により `Err(ElementCountOverflow)`
    /// を返すことを確認する。
    #[test]
    fn gather_out_shape_leading_large_dims_trailing_zero_does_not_overflow() {
        // `[usize::MAX, 2, 0]` は `Tensor::new` へ直接渡すと `usize::MAX * 2` の検査で構築できない。
        // `[0, 2, usize::MAX]` で構築してから `transpose` で軸順を入れ替えると、
        // 要素数積を再計算せずに問題の軸順を持つ有効なテンソルを再現できる。
        let base_f32 = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = base_f32.transpose(0, 2).unwrap();
        let out_shape = input.shape().to_vec();
        assert_eq!(out_shape, vec![usize::MAX, 2, 0]);

        let base_i32 = Tensor::<i32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let index = base_i32.transpose(0, 2).unwrap();
        assert_eq!(index.shape(), out_shape.as_slice());

        let err = gather(&input, 2, &index, &out_shape).unwrap_err();
        assert_eq!(err, ShapeError::ElementCountOverflow);
    }

    /// 回帰: `scatter` は空出力の早期リターン（`out_shape.contains(&0)`）より前に `index_numel` を
    /// 計算する。`index_shape` が `gather` と同じ「末尾軸が 0・先頭 2 軸の積がオーバーフローする」
    /// 形状でも panic せず、`checked_numel` により `Err(ElementCountOverflow)` を返すことを確認する。
    #[test]
    fn scatter_index_shape_leading_large_dims_trailing_zero_does_not_overflow() {
        // `gather` の回帰テストと同じ理由で、`index`／`src` は
        // `[0, 2, usize::MAX]` として構築してから `transpose` で
        // `[usize::MAX, 2, 0]` へ入れ替える（`Tensor::new` へ
        // `[usize::MAX, 2, 0]` を直接渡すと `checked_numel` の
        // 左結合畳み込みが `usize::MAX * 2` でオーバーフロー検出して
        // しまい構築できないため）。
        let index_base = Tensor::<i32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let index = index_base.transpose(0, 2).unwrap();
        let index_shape = index.shape().to_vec();
        assert_eq!(index_shape, vec![usize::MAX, 2, 0]);
        let src_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let src = src_base.transpose(0, 2).unwrap();

        // `input`（out_shape）は非空軸のみで dim_size を持たせる
        // （`out_shape.contains(&0)` を発火させないため）。本テストの
        // 目的は `index_numel` 計算のオーバーフロー検査のみであり、
        // 空出力早期リターン経路（既存の
        // `scatter_with_zero_sized_axis_does_not_overflow` が対象）とは
        // 独立に検査する。
        let input = Tensor::<f32>::new(vec![0.0; 6], &[3usize, 2usize]).unwrap();
        let err = scatter(&input, 0, &index, &src, ScatterReduce::Overwrite).unwrap_err();
        assert_eq!(err, ShapeError::ElementCountOverflow);
    }

    // --- one_hot ---

    #[test]
    fn one_hot_basic_2d() {
        let index = Tensor::<i32>::new(vec![0, 2, 1, 1], &[2, 2]).unwrap();
        let out_shape = vec![2, 2, 3];
        let out = one_hot(&index, 3, &out_shape).unwrap();
        assert_eq!(
            out.contiguous().as_slice().unwrap(),
            &[
                1.0, 0.0, 0.0, // index=0
                0.0, 0.0, 1.0, // index=2
                0.0, 1.0, 0.0, // index=1
                0.0, 1.0, 0.0, // index=1
            ]
        );
    }

    #[test]
    fn one_hot_1d_index() {
        let index = Tensor::<i32>::new(vec![1, 0], &[2]).unwrap();
        let out_shape = vec![2, 2];
        let out = one_hot(&index, 2, &out_shape).unwrap();
        assert_eq!(out.contiguous().as_slice().unwrap(), &[0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn one_hot_strided_index() {
        // 転置済み（非 contiguous）の index からも `Tensor::get`
        // 経由で正しく読めることを確認する（モジュール doc の
        // strided 入力対応方針）。
        let base = Tensor::<i32>::new(vec![0, 1, 2, 1], &[2, 2]).unwrap();
        let index = base.transpose(0, 1).unwrap();
        assert_eq!(index.shape(), &[2, 2]);
        // transpose 後の論理値: [[0, 2], [1, 1]]
        let out_shape = vec![2, 2, 3];
        let out = one_hot(&index, 3, &out_shape).unwrap();
        assert_eq!(
            out.contiguous().as_slice().unwrap(),
            &[
                1.0, 0.0, 0.0, // index=0
                0.0, 0.0, 1.0, // index=2
                0.0, 1.0, 0.0, // index=1
                0.0, 1.0, 0.0, // index=1
            ]
        );
    }

    #[test]
    fn one_hot_index_out_of_range() {
        let index = Tensor::<i32>::new(vec![0, 3], &[2]).unwrap();
        let out_shape = vec![2, 3];
        let err = one_hot(&index, 3, &out_shape).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 1,
                index: 3,
                dim_size: 3,
            }
        );
    }

    #[test]
    fn one_hot_negative_index_out_of_range() {
        let index = Tensor::<i32>::new(vec![-1], &[1]).unwrap();
        let out_shape = vec![1, 3];
        let err = one_hot(&index, 3, &out_shape).unwrap_err();
        assert_eq!(
            err,
            ShapeError::IndexOutOfRange {
                dim: 1,
                index: -1,
                dim_size: 3,
            }
        );
    }

    #[test]
    fn one_hot_empty_index() {
        let index = Tensor::<i32>::new(Vec::new(), &[0]).unwrap();
        let out_shape = vec![0, 3];
        let out = one_hot(&index, 3, &out_shape).unwrap();
        assert_eq!(out.numel(), 0);
    }
}
