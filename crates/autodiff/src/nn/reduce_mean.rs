//! 系列方向などの任意 1 軸の平均層 `Mean`（イシュー #4406・親 #4405。公開形は
//! 設計 #4400・承認 #4401 で確定。正は `docs/compat-permute-mean-pool-fit-verbose-decision.md`
//! §11・§5）。
//!
//! Transformer 出力 `[B, T, D]` を `[B, D]` へ集約する用途のために、軸を明示して
//! 平均する。`GlobalPool`（rank 3 は最後の 1 軸、rank 4 は H・W の 2 軸）と
//! `AdaptiveAvgPool1d`（rank 3 の `[N, C, L]` の L 軸のみ）は channels-first 前提で
//! 空間軸を潰すため代用できない。呼び出し元は `compat::Sequential::add_mean`（facade）。
//!
//! - 新しい `Op`／`BackendOps`／VJP／カーネルは追加しない。forward は
//!   `Var::mean_dims(&[dim], keepdim)`、backward は既存 `Op::Mean` の VJP（上流勾配を
//!   縮約軸長 `n` で割ってブロードキャスト）をそのまま使う。
//! - `forward_host` は `crate::reduce_dims` の共有関数（`mean_reduced_len`／`mean_value`）
//!   を `Var::mean` と同じ順序で呼ぶため、tape 経路と bit 一致し、エラー variant と
//!   判定順も一致する。
//! - **制約**: padding マスクには対応しない（padding トークンも平均に入る）。
//!   系列方向の最大値も対象外。

use fandhe_ai_tensor_core::{BackendOps, Tensor};

use crate::error::AutodiffError;
use crate::reduce_dims::{mean_reduced_len, mean_value, plan_reduce_dims};
use crate::var::Var;

/// 軸 `dim` を平均で縮約する層（パラメータなし）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mean {
    dim: usize,
    keepdim: bool,
}

impl Mean {
    /// `dim`・`keepdim` を指定して構築する。`dim == 0`（バッチ軸）は、サンプル間が
    /// 混ざるため [`AutodiffError::InvalidArgument`] で拒否する。軸の範囲検査は入力の
    /// rank に依存するため forward 時に遅延させる（`Flatten::new` と同じ契約）。
    pub fn new(dim: usize, keepdim: bool) -> Result<Self, AutodiffError> {
        if dim == 0 {
            return Err(AutodiffError::InvalidArgument(
                "Mean::new: dim 0（バッチ軸）の平均はサンプルが混ざるため指定できません"
                    .to_string(),
            ));
        }
        Ok(Self { dim, keepdim })
    }

    /// 縮約する軸番号。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 縮約軸を長さ 1 で残すか。
    pub fn keepdim(&self) -> bool {
        self.keepdim
    }

    /// `Var::mean_dims(&[dim], keepdim)` への委譲。
    pub fn forward<'t>(&self, input: &Var<'t>) -> Result<Var<'t>, AutodiffError> {
        input.mean_dims(&[self.dim], self.keepdim)
    }

    /// tape 不要経路。[`Self::forward`] と同じ検査順（軸範囲外 → 縮約長 0）で、
    /// `Var::mean` と同じ共有関数により値が bit 一致する。
    pub fn forward_host(
        &self,
        ops: &dyn BackendOps,
        input: &Tensor<f32>,
    ) -> Result<Tensor<f32>, AutodiffError> {
        let plan = plan_reduce_dims(input.shape(), &[self.dim])?;
        let n = mean_reduced_len(input.shape(), Some(self.dim))?;
        let out = mean_value(ops, input, Some(self.dim), n)?;
        if self.keepdim {
            Ok(out
                .reshape(&plan.keepdim_shape)
                .map_err(AutodiffError::Shape)?)
        } else {
            Ok(out)
        }
    }
}
