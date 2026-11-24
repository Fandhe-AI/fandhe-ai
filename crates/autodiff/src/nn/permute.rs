//! 軸入れ替え層 [`Permute`]／[`Transpose`]（イシュー #4403・親 #4402・Phase 親 #4399。
//! 設計 #4400・承認 #4401 コメント 7080885474。公開形の正は
//! `docs/compat-permute-mean-pool-fit-verbose-decision.md` §10）。
//!
//! `compat::Sequential::add_permute`／`add_transpose` の実体で、既存の
//! [`Var::permute`]／[`Var::transpose`]（`Op::Permute`／`Op::Transpose` の VJP）と
//! `Tensor::permute`／`transpose` への委譲だけで構成する（新規 `Op`／`BackendOps`／
//! カーネル／VJP／`unsafe`／依存は追加しない）。facade からは層型を再エクスポートしない。
//!
//! 契約:
//! - 添字は 0 始まりでバッチ軸（軸 0）を含む。バッチ軸は動かせない
//!   （`fit`／`predict_batches` でサンプルが混ざる経路を作らないため。構築時に拒否）。
//! - 出力は入力の **view**（非 contiguous になりうる）。層内で `contiguous()` しない
//!   （承認記録どおり）。そのため、実際に非 contiguous な
//!   出力（長さ 1 の軸の stride は `is_contiguous` が無視するため、例えば `[2,1,4]` への
//!   `Transpose(1,2)` は連続のまま）を直後の `Flatten`（reshape）へ渡すときに限り
//!   `ShapeError::NonContiguousReshape` になる。その場合は活性化自体が必要なら間に ReLU を挟む（負の要素は 0 になり値が変わる）。値を保ったまま平坦化したいなら、モデルを分けて出力を `contiguous()` で連続化してから reshape する（対応する形状で畳み込みが必要なら Conv1d も使えるが、ランク 3 入力が必要で値と形状も変わる）。
//! - 入力ランクとの照合は forward まで遅延し、`Var`／`Tensor` の `ShapeError` に委ねる
//!   （tape 経路と host 経路で同じ判定。検査は tape へ push する前に終わる）。

use fandhe_ai_tensor_core::{BackendOps, Tensor};

use crate::error::AutodiffError;
use crate::var::Var;

/// 軸を `dims` の順に並べ替える層（PyTorch `x.permute(dims)`／Keras `Permute` 相当。
/// ただし `dims` はバッチ軸込みで `dims[0] == 0` 固定）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Permute {
    dims: Vec<usize>,
}

impl Permute {
    /// 検査付きで構築する。検査順は ①空 → ②範囲外（`dim >= dims.len()`）→ ③重複 →
    /// ④`dims[0] != 0`（バッチ軸固定）で、いずれも [`AutodiffError::InvalidArgument`]。
    pub fn new(dims: Vec<usize>) -> Result<Self, AutodiffError> {
        if dims.is_empty() {
            return Err(AutodiffError::InvalidArgument(
                "Permute::new: dims must not be empty".to_string(),
            ));
        }
        let rank = dims.len();
        if let Some(&bad) = dims.iter().find(|&&d| d >= rank) {
            return Err(AutodiffError::InvalidArgument(format!(
                "Permute::new: dim {bad} is out of range for {rank} dims"
            )));
        }
        let mut seen = vec![false; rank];
        for &d in &dims {
            if std::mem::replace(&mut seen[d], true) {
                return Err(AutodiffError::InvalidArgument(format!(
                    "Permute::new: dim {d} is repeated"
                )));
            }
        }
        if dims[0] != 0 {
            return Err(AutodiffError::InvalidArgument(
                "Permute::new: dims[0] must be 0 (the batch axis cannot be moved)".to_string(),
            ));
        }
        Ok(Self { dims })
    }

    /// 並べ替えの順列（バッチ軸込み）。
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// `Var::permute` への委譲（入力ランク不一致は `Shape(RankMismatch)`）。
    pub fn forward<'t>(&self, input: &Var<'t>) -> Result<Var<'t>, AutodiffError> {
        input.permute(&self.dims)
    }

    /// `Module::forward_host` の本体。tape 不要で [`Self::forward`] と同じ判定・値を返す。
    pub fn forward_host(
        &self,
        _ops: &dyn BackendOps,
        input: &Tensor<f32>,
    ) -> Result<Tensor<f32>, AutodiffError> {
        input.permute(&self.dims).map_err(AutodiffError::Shape)
    }
}

/// 2 軸を入れ替える層（PyTorch `x.transpose(dim0, dim1)` 相当。軸 0 はバッチ軸のため不可）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transpose {
    dim0: usize,
    dim1: usize,
}

impl Transpose {
    /// `dim0`／`dim1` のどちらかが 0（バッチ軸）なら [`AutodiffError::InvalidArgument`]。
    /// `dim0 == dim1` は恒等として受理する。範囲はランク依存のため forward 時に検査する。
    pub fn new(dim0: usize, dim1: usize) -> Result<Self, AutodiffError> {
        if dim0 == 0 || dim1 == 0 {
            return Err(AutodiffError::InvalidArgument(
                "Transpose::new: dim0 and dim1 must not be 0 (the batch axis cannot be moved)"
                    .to_string(),
            ));
        }
        Ok(Self { dim0, dim1 })
    }

    /// 入れ替える軸の 1 つ目。
    pub fn dim0(&self) -> usize {
        self.dim0
    }

    /// 入れ替える軸の 2 つ目。
    pub fn dim1(&self) -> usize {
        self.dim1
    }

    /// `Var::transpose` への委譲（軸範囲外は `Shape(AxisOutOfRange)`）。
    pub fn forward<'t>(&self, input: &Var<'t>) -> Result<Var<'t>, AutodiffError> {
        input.transpose(self.dim0, self.dim1)
    }

    /// `Module::forward_host` の本体。tape 不要で [`Self::forward`] と同じ判定・値を返す。
    pub fn forward_host(
        &self,
        _ops: &dyn BackendOps,
        input: &Tensor<f32>,
    ) -> Result<Tensor<f32>, AutodiffError> {
        input
            .transpose(self.dim0, self.dim1)
            .map_err(AutodiffError::Shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(r: Result<impl std::fmt::Debug, AutodiffError>) -> String {
        match r {
            Err(AutodiffError::InvalidArgument(m)) => m,
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
    }

    #[test]
    fn permute_new_check_order() {
        assert!(msg(Permute::new(vec![])).contains("empty"));
        // 範囲外は重複・バッチ軸より先
        assert!(msg(Permute::new(vec![1, 1, 9])).contains("out of range"));
        // 重複はバッチ軸より先
        assert!(msg(Permute::new(vec![1, 1])).contains("repeated"));
        assert!(msg(Permute::new(vec![1, 0])).contains("batch"));
        assert!(Permute::new(vec![0]).is_ok());
        assert_eq!(Permute::new(vec![0, 2, 1]).unwrap().dims(), &[0, 2, 1]);
    }

    #[test]
    fn transpose_new_rejects_batch_axis_only() {
        assert!(Transpose::new(0, 1).is_err());
        assert!(Transpose::new(1, 0).is_err());
        assert!(Transpose::new(0, 0).is_err());
        let t = Transpose::new(1, 1).unwrap();
        assert_eq!((t.dim0(), t.dim1()), (1, 1));
    }
}
