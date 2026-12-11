//! `relu → マスク → 最終軸 max` の融合カーネル（`ew_relu_mask_max_f32`。イシュー #5059）の照合。
//!
//! GPU 非依存の純関数。mask の形が「x と同形」か「先頭側の軸だけ x と同じで、残りの軸（最終軸を除く）が 1」の
//! ときだけ `mask_div` を返し、外れたら `None` を返して呼び出し元を従来の 3 dispatch 経路へ戻す（fail-closed）。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

/// 融合カーネルの threadgroup 幅（simdgroup 幅 32 の 8 倍）。
pub(crate) const FUSED_THREADGROUP_WIDTH: usize = 256;
/// 融合カーネルが前提にする simdgroup 幅。
pub(crate) const FUSED_SIMD_WIDTH: usize = 32;

/// 1 行 1 simdgroup の grid（`lanes * 32` スレッド）が、シェーダの `uint` の位置属性に収まるか。
pub(crate) fn fused_grid_fits(lanes: usize) -> bool {
    lanes
        .checked_mul(FUSED_SIMD_WIDTH)
        .is_some_and(|t| u32::try_from(t).is_ok())
}

/// mask の添字 `(row / mask_div) * axis_len + a` に使う `mask_div`（add 用。mask は連続）。
/// - `x_shape`: `[.., axis_len]`（縮約軸は最終軸）。`mask_shape` は左を 1 で埋めて rank を揃えて比較する
/// - 戻り値: 受理できる形のときだけ `Some`（x と同形なら 1）
pub(crate) fn mask_div_for_shapes(x_shape: &[usize], mask_shape: &[usize]) -> Option<u32> {
    let n = x_shape.len();
    if n == 0 || mask_shape.len() > n || mask_shape.contains(&0) || x_shape.contains(&0) {
        return None;
    }
    let mut m = vec![1usize; n - mask_shape.len()];
    m.extend_from_slice(mask_shape);
    if m[n - 1] != x_shape[n - 1] {
        return None;
    }
    // 末尾側（最終軸を除く）で mask が 1 の連続区間を j まで広げる。
    let mut j = n - 1;
    while j > 0 && m[j - 1] == 1 {
        j -= 1;
    }
    if m[..j] != x_shape[..j] {
        return None;
    }
    let div = x_shape[j..n - 1]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    u32::try_from(div).ok()
}

/// stride 付き view の mask から「x の末尾側（最終軸を除く）が stride 0 または大きさ 1 の区間」の
/// 開始軸 `j` を返す（fill 用。`j < rank - 1` のときだけ `Some`）。
/// - 戻り値 `Some(j)`: 軸 `j..rank-1` を長さ 1 に絞って `contiguous()` した mask が `mask_div = prod(shape[j..rank-1])`
/// - `None`: 展開すべき軸が無い（呼び出し元は mask をそのまま／`contiguous()` で扱う）
pub(crate) fn broadcast_prefix_split(shape: &[usize], strides: &[isize]) -> Option<usize> {
    let n = shape.len();
    if n < 2 || strides.len() != n {
        return None;
    }
    let mut j = n - 1;
    while j > 0 && (strides[j - 1] == 0 || shape[j - 1] == 1) {
        j -= 1;
    }
    (j < n - 1).then_some(j)
}

/// 軸 `j..rank-1` の x 側の大きさの積（`mask_div`）。
pub(crate) fn split_mask_div(shape: &[usize], j: usize) -> Option<u32> {
    let n = shape.len();
    let div = shape[j..n - 1]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    u32::try_from(div).ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn fused_grid_fits_bounds_threads_to_u32() {
        assert!(super::fused_grid_fits(64 * 128));
        assert!(super::fused_grid_fits((u32::MAX as usize) / 32));
        assert!(!super::fused_grid_fits((u32::MAX as usize) / 32 + 1));
    }

    use super::*;

    const X: [usize; 3] = [64, 128, 135];

    #[test]
    fn mask_div_accepts_c3_forms() {
        assert_eq!(mask_div_for_shapes(&X, &[64, 1, 135]), Some(128));
        assert_eq!(mask_div_for_shapes(&X, &[64, 128, 135]), Some(1));
        assert_eq!(mask_div_for_shapes(&X, &[1, 1, 135]), Some(64 * 128));
        assert_eq!(mask_div_for_shapes(&X, &[135]), Some(64 * 128));
        assert_eq!(mask_div_for_shapes(&X, &[1, 135]), Some(64 * 128));
        assert_eq!(mask_div_for_shapes(&[7, 9], &[7, 9]), Some(1));
        assert_eq!(mask_div_for_shapes(&[7, 9], &[1, 9]), Some(7));
    }

    #[test]
    fn mask_div_rejects_other_forms() {
        // 中間軸だけ x と同じ（先頭が 1）、最終軸が 1、最終軸が x と異なる、rank 超過、0 要素。
        assert_eq!(mask_div_for_shapes(&X, &[1, 128, 135]), None);
        assert_eq!(mask_div_for_shapes(&X, &[64, 128, 1]), None);
        assert_eq!(mask_div_for_shapes(&X, &[64, 1, 1]), None);
        assert_eq!(mask_div_for_shapes(&X, &[2, 64, 1, 135]), None);
        assert_eq!(mask_div_for_shapes(&X, &[32, 1, 135]), None);
        assert_eq!(mask_div_for_shapes(&[], &[]), None);
        assert_eq!(mask_div_for_shapes(&[0, 3], &[1, 3]), None);
    }

    #[test]
    fn split_finds_broadcast_suffix() {
        // [64,1,135] を [64,128,135] へ broadcast した view の stride。
        assert_eq!(broadcast_prefix_split(&X, &[135, 0, 1]), Some(1));
        assert_eq!(broadcast_prefix_split(&X, &[0, 0, 1]), Some(0));
        assert_eq!(split_mask_div(&X, 1), Some(128));
        assert_eq!(split_mask_div(&X, 0), Some(64 * 128));
        // 展開済み（連続）や中間軸だけが非 0 stride の形は分割しない。
        assert_eq!(broadcast_prefix_split(&X, &[128 * 135, 135, 1]), None);
        assert_eq!(broadcast_prefix_split(&X, &[0, 135, 1]), None);
        assert_eq!(broadcast_prefix_split(&[5], &[1]), None);
    }
}
