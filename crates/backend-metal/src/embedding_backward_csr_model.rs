//! tape の Embedding 逆伝播（`BackendOps::embedding_backward` の Metal 実装。#4838）の検査・区間（CSR）構築と、
//! `shaders/embedding_backward_csr.metal` の逐語ホストモデル。
//!
//! # 役割と呼び出し文脈
//! `ops.rs::MetalBackendOps::embedding_backward`（macOS 限定）が、確保・起動より前に
//! [`plan_embedding_backward_csr`] を呼ぶ。検査の順序とエラー型は CPU 本体
//! （`backend-cpu::ops_train_chain_parts::embedding_backward_host`）に揃える。`objc2` に触れないため
//! cfg なし（Linux CI で単体テストが回る）。
//!
//! # 区間をホストで作る理由
//! `index` は tape 上のホストテンソルで、一様性・範囲の検査でどのみち全要素を読む。同じ走査で安定な
//! counting sort（O(N+V)）を作れば転送は `perm`（N 個の u32）と `offsets`（V+1 個）だけで済み、
//! GPU 側でソートする追加カーネル・同期・`[N, D]` の i32 index 転送が要らない。安定ソートなので
//! 加算順は `scatter(Add)` の行優先順（`i` の昇順）と同じで、bit 一致の根拠がそのまま成り立つ。

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

use crate::soft_f64;

/// 起動計画（検査済み）。`offsets.len() == vocab + 1`・`perm.len() == n`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrLaunch {
    pub vocab: usize,
    pub dim: usize,
    pub n: usize,
    /// 行 `r` の添字は `perm[offsets[r]..offsets[r + 1]]`（`i` の昇順）。
    pub offsets: Vec<u32>,
    pub perm: Vec<u32>,
    pub padding_idx: Option<usize>,
}

/// 検査・構築の結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CsrPlan {
    /// 起動不要（`D == 0`・`V == 0`・`N == 0`）。結果は `[vocab, dim]` のゼロ。
    Zeros {
        vocab: usize,
        dim: usize,
    },
    Launch(CsrLaunch),
}

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

/// CPU 本体と同じ検査（順序・エラー型）を行い、Metal 固有の u32 上限を最後に判定して区間を作る。
/// 一様でない行は `Unsupported`（autodiff が汎用 scatter へ落とす）。書き込み・確保は行わない。
pub fn plan_embedding_backward_csr(
    index_shape: &[usize],
    index: &[i32],
    upstream_shape: &[usize],
    vocab: usize,
    padding_idx: Option<usize>,
) -> Result<CsrPlan, BackendError> {
    if index_shape.len() != 2 {
        return Err(shape_err(ShapeError::RankMismatch {
            expected: 2,
            actual: index_shape.len(),
        }));
    }
    if upstream_shape != index_shape {
        return Err(shape_err(ShapeError::ShapeMismatch {
            lhs: upstream_shape.to_vec(),
            rhs: index_shape.to_vec(),
        }));
    }
    let (n, dim) = (index_shape[0], index_shape[1]);
    if let Some(p) = padding_idx
        && p >= vocab
    {
        return Err(BackendError::InvalidArgument(format!(
            "embedding_backward: padding_idx {p} is outside [0, {vocab})"
        )));
    }
    let total = vocab
        .checked_mul(dim)
        .ok_or(shape_err(ShapeError::ElementCountOverflow))?;
    let bytes_ok = total
        .checked_mul(std::mem::size_of::<f64>())
        .is_some_and(|b| b <= isize::MAX as usize);
    if !bytes_ok {
        return Err(shape_err(ShapeError::ElementCountOverflow));
    }
    // dim == 0 では n が任意に大きくなりうるため、行バッファは dim > 0 のときだけ確保する。
    let mut rows: Vec<usize> = Vec::new();
    if dim > 0 {
        if index.len() != n.saturating_mul(dim) {
            return Err(BackendError::InvalidArgument(
                "embedding_backward: index length does not match shape".to_string(),
            ));
        }
        rows.reserve(n);
        for row in index.chunks_exact(dim) {
            let first = row[0];
            if first < 0 || (first as usize) >= vocab {
                return Err(shape_err(ShapeError::IndexOutOfRange {
                    dim: 0,
                    index: i64::from(first),
                    dim_size: vocab,
                }));
            }
            if row.iter().any(|&v| v != first) {
                return Err(BackendError::Unsupported(
                    "embedding_backward: non-uniform index row".to_string(),
                ));
            }
            rows.push(first as usize);
        }
    }
    if dim == 0 || total == 0 || n == 0 {
        return Ok(CsrPlan::Zeros { vocab, dim });
    }
    // Metal 固有の上限（カーネルの添字・終端引数は u32）。超過は汎用経路へ落とす。
    let fits = |x: usize| u32::try_from(x).is_ok();
    let g_len_fits = n.checked_mul(dim).is_some_and(fits);
    if !(fits(vocab + 1) && fits(dim) && fits(n) && fits(total) && g_len_fits) {
        return Err(BackendError::Unsupported(
            "embedding_backward: shape exceeds the Metal kernel u32 limit".to_string(),
        ));
    }
    // 安定な counting sort。
    let mut offsets = vec![0u32; vocab + 1];
    for &r in &rows {
        offsets[r + 1] += 1;
    }
    for r in 0..vocab {
        offsets[r + 1] += offsets[r];
    }
    let mut cursor: Vec<u32> = offsets[..vocab].to_vec();
    let mut perm = vec![0u32; n];
    for (i, &r) in rows.iter().enumerate() {
        perm[cursor[r] as usize] = i as u32;
        cursor[r] += 1;
    }
    Ok(CsrPlan::Launch(CsrLaunch {
        vocab,
        dim,
        n,
        offsets,
        perm,
        padding_idx,
    }))
}

/// ホストで計算する `n * dim` の上限。これ以下は GPU の起動と完了待ちの方が高くつく。
pub const HOST_MAX_ELEMS: usize = 1 << 21;

/// 重み勾配 `[vocab, dim]` のホスト計算。行ごとに `perm` の順で `f64` へ加え、最後に 1 回 `f32` へ丸める。
///
/// - 前提: `plan` は検査済みで、`g` は `[n, dim]` の行優先。
/// - 数値: カーネル・CPU 本体と bit 一致（NaN はクラス一致）。`padding_idx` の行は `+0.0`。
pub fn backward_csr_host(plan: &CsrLaunch, g: &[f32]) -> Vec<f32> {
    let dim = plan.dim;
    let mut out = vec![0.0f32; plan.vocab * dim];
    let mut acc = vec![0.0f64; dim];
    for (r, row) in out.chunks_exact_mut(dim).enumerate() {
        if plan.padding_idx == Some(r) {
            continue;
        }
        acc.fill(0.0);
        for &i in &plan.perm[plan.offsets[r] as usize..plan.offsets[r + 1] as usize] {
            let i = i as usize;
            for (a, &v) in acc.iter_mut().zip(&g[i * dim..(i + 1) * dim]) {
                *a += f64::from(v);
            }
        }
        for (o, &a) in row.iter_mut().zip(&acc) {
            *o = a as f32;
        }
    }
    out
}

/// `embedding_bwd_csr_f32` の逐語ホストモデル（検査済みプランを前提に終端検査を省く）。
/// `g` は `[n, dim]` の行優先。
pub fn backward_csr_model(plan: &CsrLaunch, g: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; plan.vocab * plan.dim];
    for (gid, o) in out.iter_mut().enumerate() {
        let (r, col) = (gid / plan.dim, gid % plan.dim);
        // padding 行は出力が +0 固定のため加算を省く（カーネルは範囲検査だけ回す）。
        if plan.padding_idx == Some(r) {
            continue;
        }
        let mut acc = soft_f64::widen_f32_bits(0);
        let (s, e) = (plan.offsets[r] as usize, plan.offsets[r + 1] as usize);
        for &i in &plan.perm[s..e] {
            let v = g[i as usize * plan.dim + col].to_bits();
            acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(v));
        }
        *o = f32::from_bits(soft_f64::narrow_f64_bits(acc));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_backend_cpu::CpuBackendOps;
    use fandhe_ai_tensor_core::{BackendOps, Tensor};

    fn expand(ids: &[i32], dim: usize) -> Vec<i32> {
        ids.iter()
            .flat_map(|&i| std::iter::repeat_n(i, dim))
            .collect()
    }

    /// CPU 本体との bit 一致（NaN はクラス一致）を確かめる。
    fn check(ids: &[i32], dim: usize, g: Vec<f32>, vocab: usize, pad: Option<usize>) {
        let n = ids.len();
        let idx = expand(ids, dim);
        let plan = plan_embedding_backward_csr(&[n, dim], &idx, &[n, dim], vocab, pad).unwrap();
        let got = match &plan {
            CsrPlan::Zeros { vocab, dim } => vec![0.0; vocab * dim],
            CsrPlan::Launch(l) => {
                let host = backward_csr_host(l, &g);
                let model = backward_csr_model(l, &g);
                assert!(
                    host.iter()
                        .zip(&model)
                        .all(|(a, b)| soft_f64::f32_bits_match(*a, *b)),
                    "ホスト計算とカーネルのモデルが不一致"
                );
                host
            }
        };
        let it = Tensor::new(idx, &[n, dim]).unwrap();
        let gt = Tensor::new(g, &[n, dim]).unwrap();
        let want = CpuBackendOps
            .embedding_backward(&it, &gt, vocab, pad)
            .unwrap();
        let want = want.host_slice();
        assert_eq!(got.len(), want.len());
        for (k, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert!(soft_f64::f32_bits_match(*a, *b), "k={k}: {a:?} vs {b:?}");
        }
    }

    fn lcg_data(len: usize) -> Vec<f32> {
        let mut s = 0x1234_5678u32;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 65536.0 - 128.0
            })
            .collect()
    }

    #[test]
    fn duplicates_with_and_without_padding() {
        let ids: Vec<i32> = (0..300).map(|i| i * 7 % 13).collect();
        let g = lcg_data(300 * 5);
        check(&ids, 5, g.clone(), 20, None);
        check(&ids, 5, g, 20, Some(3));
    }

    #[test]
    fn c3_shape_like() {
        let ids: Vec<i32> = (0..2048).map(|i| i * 31 % 257).collect();
        check(&ids, 64, lcg_data(2048 * 64), 257, Some(0));
    }

    #[test]
    fn special_values() {
        let ids = [0, 0, 1, 1, 2, 2, 3];
        let g = vec![
            -0.0,
            -0.0,
            f32::NAN,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE / 4.0,
        ];
        check(&ids, 1, g.clone(), 6, None);
        check(&ids, 1, g, 6, Some(1));
    }

    #[test]
    fn padding_row_ignores_nan_inf_and_stays_positive_zero() {
        let ids = [0, 1, 1, 2];
        let g = vec![1.0, f32::NAN, f32::INFINITY, -0.0];
        check(&ids, 1, g.clone(), 3, Some(1));
        let plan = plan_embedding_backward_csr(&[4, 1], &ids, &[4, 1], 3, Some(1)).unwrap();
        let CsrPlan::Launch(l) = plan else {
            panic!("launch expected");
        };
        let out = backward_csr_model(&l, &g);
        assert_eq!(out[1].to_bits(), 0);
    }

    #[test]
    fn edge_shapes() {
        check(&[], 3, vec![], 4, None);
        check(&[0, 0, 0], 2, lcg_data(6), 1, None);
        check(&[1, 2], 0, vec![], 4, None);
    }

    #[test]
    fn csr_is_monotone_and_stable() {
        let ids = [2, 0, 2, 1, 0, 2];
        let idx = expand(&ids, 2);
        let CsrPlan::Launch(l) =
            plan_embedding_backward_csr(&[6, 2], &idx, &[6, 2], 4, None).unwrap()
        else {
            panic!("launch expected");
        };
        assert_eq!(l.offsets, vec![0, 2, 3, 6, 6]);
        assert_eq!(l.perm, vec![1, 4, 3, 0, 2, 5]);
    }

    #[test]
    fn errors_match_cpu_classes() {
        let r = |ish: &[usize], idx: &[i32], ush: &[usize], v, p| {
            plan_embedding_backward_csr(ish, idx, ush, v, p)
        };
        assert!(matches!(
            r(&[4], &[0; 4], &[4], 2, None),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        assert!(matches!(
            r(&[2, 2], &[0; 4], &[2, 3], 2, None),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        assert!(matches!(
            r(&[2, 2], &[0; 4], &[2, 2], 2, Some(2)),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            r(&[2, 2], &[0, 0, 5, 5], &[2, 2], 2, None),
            Err(BackendError::ShapeMismatch(
                ShapeError::IndexOutOfRange { .. }
            ))
        ));
        assert!(matches!(
            r(&[1, 2], &[-1, -1], &[1, 2], 2, None),
            Err(BackendError::ShapeMismatch(
                ShapeError::IndexOutOfRange { .. }
            ))
        ));
        assert!(matches!(
            r(&[1, 2], &[0, 1], &[1, 2], 2, None),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            r(&[1, 2], &[0, 0], &[1, 2], usize::MAX, None),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
    }
}
