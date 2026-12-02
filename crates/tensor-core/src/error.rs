//! `tensor-core` の shape 検査エラー型。
//!
//! `ShapeError` はテンソル生成・view 操作・reshape・演算時 shape 検査（`ops_shape`）の
//! shape 不整合を表す、`tensor-core` の全公開 API が共通して返す型付きエラー
//! （`docs/public-api-design.md` §2.1.1）。`autodiff` の `AutodiffError::Shape`・backend 入口の
//! `BackendError::ShapeMismatch` からラップされる。

use std::fmt;

/// テンソル生成・view 操作・reshape の shape 不整合を表す。
///
/// `#[non_exhaustive]` を付す理由: 公開 API 非破壊はガードレール条件
/// （`.claude/rules/security.md`）であり、後続タスクで検査項目が増えても
/// 呼び出し側の網羅的 match を破壊しないため。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// 要求される次元数（rank）と実際の次元数が一致しない。
    ///
    /// `ops_shape::gemm_out_shape`（2 次元カーネル入口用）が rank ≠ 2 の入力を、
    /// `ops_shape::matmul_out_shape`（バッチ次元対応。`docs/public-api-design.md` §3.2・
    /// `docs/compat-api-scope.md` §1.2）が rank < 2 の入力を検出した際に構築する。
    RankMismatch { expected: usize, actual: usize },

    /// shape の要素数積とデータ長が一致しない
    /// （`Tensor::new`/`from_slice` が `data.len()` と shape の要素数積を
    /// 突き合わせる際に返す）。
    ElementCountMismatch { expected: usize, actual: usize },

    /// 軸番号（`dim`）がテンソルの rank 範囲外
    /// （`transpose`/`narrow`/`permute` の軸引数）。
    AxisOutOfRange { axis: usize, rank: usize },

    /// `permute` の `perm` に同一軸が複数回指定された（順列として不正）。
    /// `permute`（イシュー #274）専用の検査で構築する。
    DuplicateAxis { axis: usize },

    /// `narrow` の `[start, start+len)` が対象軸のサイズを超える。
    NarrowOutOfBounds {
        dim: usize,
        start: usize,
        len: usize,
        dim_size: usize,
    },

    /// shape の要素数積が `usize` でオーバーフローする、または要素型込みのバイトサイズが
    /// `Vec` の allocation 上限（`isize::MAX` バイト）を超えて確保できない shape。
    /// `zeros`/`ones`/`full`/`Tensor::new`/`from_slice` は確保前に検査し、`rng.rs` の
    /// `randn`/`rand`/`randint` と `creation.rs` の生成 API は `checked_numel_for` 経由で
    /// バイトサイズ側も検査する。
    ElementCountOverflow,

    /// 非 contiguous なテンソルに対して `reshape` が呼ばれた。
    ///
    /// `docs/public-api-design.md` §2.2.1 は非 contiguous な reshape の扱いを「案 A（エラー）」
    /// 「案 B（暗黙コピー）」の未決事項としており、安全側の案 A を採って本 variant で通知する。
    /// 案 B へ変える場合は `Tensor::reshape` 内の分岐 1 箇所の差し替えで足りる。
    NonContiguousReshape,

    /// 2 つの shape が NumPy 互換のブロードキャスト規則で両立しない
    /// （末尾軸から比較し「両者同一」または「片方が 1」を満たせない）。
    ///
    /// `broadcast_shape`・`Tensor::broadcast_to`／`broadcast_with` が構築する
    /// （`docs/public-api-design.md` §2.1 の stride 0 ブロードキャスト方針）。
    /// `broadcast_to` では `lhs` = 自身の shape・`rhs` = target shape とする。
    BroadcastIncompatible { lhs: Vec<usize>, rhs: Vec<usize> },

    /// matmul（`ops_shape::matmul_out_shape`）の内部次元（lhs の最終軸と
    /// rhs の先頭軸）が一致しない。rank 検査（`RankMismatch`）を通過した
    /// 2 次元 shape 同士でのみ構築される（`docs/public-api-design.md` §3.2）。
    MatmulDimMismatch { lhs: Vec<usize>, rhs: Vec<usize> },

    /// 厳密一致を要求する演算（`ops_shape::require_same_shape`。
    /// 例: `mse_loss` の予測値と target）で shape が一致しない
    /// （`docs/public-api-design.md` §3.2）。
    ShapeMismatch { lhs: Vec<usize>, rhs: Vec<usize> },

    /// `gather`／`scatter`／`scatter_add` の `index` 添字値が対象軸の範囲 `[0, dim_size)` を外れている。
    ///
    /// `Var` 層は forward 時点で同じ検査を行うが、`BackendOps::gather`／`scatter`
    /// （CPU 実装 `backend-cpu::gather_scatter`）を直接呼ぶ経路でも誤書き込みを防ぐため、
    /// 実装側でも独立に検査する（`.claude/rules/security.md` A08: 判定迂回経路を作らない）。
    IndexOutOfRange {
        dim: usize,
        index: i64,
        dim_size: usize,
    },

    /// `sort`／`topk` が出力添字（`Tensor<i32>`）へ書き戻す元の `usize` 添字が
    /// `i32::MAX` を超える。
    ///
    /// `backend-cpu::sort_topk` と autodiff のホスト参照実装 `eval::sort`／`eval::topk` は、
    /// `as i32` の無検査キャストではなく `i32::try_from` で検査し、失敗時に本 variant を返す
    /// （`.claude/rules/security.md` A08: 判定迂回経路を作らない）。`dim` 軸のサイズが
    /// `i32::MAX` を超える巨大テンソルでのみ構築されうる。
    ///
    /// `backend-cpu::unique::unique_ext` も同じ契約を使う。`inverse` へ書き戻す要素数が
    /// `i32` の範囲を超えるとき、確保前に検査して本 variant を返す（autodiff 層の事前検査を
    /// 経由しない直接呼び出しでも過大確保・無検査切り詰めを防ぐ）。
    IndexRangeOverflow { index: usize },
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeError::RankMismatch { expected, actual } => {
                write!(f, "rank mismatch: expected {expected}, actual {actual}")
            }
            ShapeError::ElementCountMismatch { expected, actual } => write!(
                f,
                "element count mismatch: expected {expected}, actual {actual}"
            ),
            ShapeError::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} out of range for rank {rank}")
            }
            ShapeError::DuplicateAxis { axis } => {
                write!(f, "axis {axis} specified more than once in perm")
            }
            ShapeError::NarrowOutOfBounds {
                dim,
                start,
                len,
                dim_size,
            } => write!(
                f,
                "narrow out of bounds: dim {dim} range [{start}, {}) exceeds size {dim_size}",
                // `start.checked_add(len)` が `None`（オーバーフロー）の
                // 場合でも `Tensor::narrow`（tensor.rs）はこの variant を
                // そのまま構築しうるため、表示側でも非 checked 加算で
                // panic しないよう `saturating_add` を用いる
                // （debug ビルドは overflow-checks=true が既定）。
                start.saturating_add(*len)
            ),
            ShapeError::ElementCountOverflow => {
                write!(f, "element count overflow while computing tensor size")
            }
            ShapeError::NonContiguousReshape => write!(
                f,
                "reshape requires a contiguous tensor; call `.contiguous()` first"
            ),
            ShapeError::BroadcastIncompatible { lhs, rhs } => {
                write!(f, "cannot broadcast shapes {lhs:?} and {rhs:?}")
            }
            ShapeError::MatmulDimMismatch { lhs, rhs } => {
                write!(f, "matmul dimension mismatch: lhs {lhs:?} rhs {rhs:?}")
            }
            ShapeError::ShapeMismatch { lhs, rhs } => {
                write!(f, "shape mismatch: lhs {lhs:?} rhs {rhs:?}")
            }
            ShapeError::IndexOutOfRange {
                dim,
                index,
                dim_size,
            } => write!(
                f,
                "index {index} out of range [0, {dim_size}) for dim {dim}"
            ),
            ShapeError::IndexRangeOverflow { index } => write!(
                f,
                "index {index} exceeds i32::MAX and cannot be represented in an i32 index tensor"
            ),
        }
    }
}

impl std::error::Error for ShapeError {}
