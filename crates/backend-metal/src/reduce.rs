//! f32 `sum` reduction（全要素・単一軸。`torch.sum` 相当）に加え、argmax／argmin・`min` の
//! 起動 API（実行時コンパイル・パイプライン保持・実行）。
//!
//! `crate::scan::MetalScan` と同じ構成: [`MetalReduce::new`] が `shaders/reduce.metal`
//! （`reduce_sum_all_chunk_f32`／`reduce_sum_all_finalize_f32`／`reduce_sum_axis_f32`）を
//! 実行時コンパイルしてパイプラインを保持し、[`MetalReduce::run_sum_all_f32`]／
//! [`MetalReduce::run_sum_axis_f32`] へホスト側スライスを渡すだけでバッファ確保・
//! ディスパッチ・readback を内部で完結できる。
//!
//! **数値契約**: `fandhe_ai_backend_cpu::reduction::sum` の 2 段構成（全要素: チャンク内逐次 →
//! チャンク間逐次）／単一 lane 逐次（単一軸）を binary64 ソフトウェアエミュレーションで逐語再現し、
//! CPU 参照実装と bit 完全一致する。正は `shaders/reduce.metal` 冒頭コメントと `crate::reduce_model`。
//!
//! **結線**: `MetalBackendOps::sum`（`ops.rs`）から `context_cache::cached_reduce` 経由で呼ばれる
//! （`Var::sum`／`Var::mean`／`sum_dims`／`Op::Mean` 再計算・`TypedOps<f16|bf16>::sum` が到達する）。
//!
//! `ops.rs` 側も起動前に `reduce_model::plan_reduce_all`／`plan_reduce_axis` で検査するが、
//! 本モジュールは「呼び出し元の検査結果を信頼しない」二重検査として自身でも検査する
//! （`crate::scan::MetalScan` と同じ）。`run_sum_all_f32` は `plan_reduce_all` を呼び、
//! `run_sum_axis_f32` は `outer`／`axis_len`／`inner` へ分解済みの引数を受けるため
//! `checked_mul`・`u32::try_from`（`REDUCE_KERNEL_ARG_LIMIT` 相当）の同等検査をインラインで行う
//! （`plan_reduce_axis` はテストからのみ参照）。

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pipeline::{self, MtlPipeline};
use crate::reduce_model::{self, ReducePrepareError};

/// `shaders/reduce.metal` のソース。
const REDUCE_MSL_SRC: &str = include_str!("shaders/reduce.metal");

/// 1 スレッドグループあたりのスレッド数（`scan.rs::
/// SCAN_THREADGROUP_WIDTH` と同じ値・同じ判断根拠）。
const REDUCE_THREADGROUP_WIDTH: usize = 256;

/// [`ReducePrepareError`] を [`MetalError::InvalidReduceShape`] へ
/// 写像する（`crate::scan::MetalScan` が現時点では `plan_scan` の
/// 呼び出し元〈`ops.rs`〉に検証を委ねているのに対し、本モジュールは
/// 呼び出し元が存在しないため自ら検証しここで写像する）。
fn map_prepare_error(err: ReducePrepareError) -> MetalError {
    MetalError::InvalidReduceShape {
        detail: err.to_string(),
    }
}

/// argmax／argmin の走査対象（イシュー #1951）。`reduce.metal` の
/// `constant uint& mode`（0=Max・1=Min）と 1 対 1 対応する
/// （`crate::reduce_model::ArgExtKind` と同じ値）。
pub use crate::reduce_model::ArgExtKind;

/// f32 `sum` reduction 3 カーネル（全要素 2 段・単一軸 1 段）・
/// argmax／argmin 3 カーネル（全要素 2 段・単一軸 1 段。イシュー
/// #1951）に加え、`min` 3 カーネル（全要素 2 段・単一軸 1 段。
/// イシュー #2155）のコンパイル済みパイプラインを保持するハンドル。
pub struct MetalReduce {
    sum_all_chunk_f32: objc2::rc::Retained<MtlPipeline>,
    sum_all_finalize_f32: objc2::rc::Retained<MtlPipeline>,
    sum_axis_f32: objc2::rc::Retained<MtlPipeline>,
    arg_all_chunk_f32: objc2::rc::Retained<MtlPipeline>,
    arg_all_finalize_f32: objc2::rc::Retained<MtlPipeline>,
    arg_axis_f32: objc2::rc::Retained<MtlPipeline>,
    min_all_chunk_f32: objc2::rc::Retained<MtlPipeline>,
    min_all_finalize_f32: objc2::rc::Retained<MtlPipeline>,
    min_axis_f32: objc2::rc::Retained<MtlPipeline>,
    max_all_chunk_f32: objc2::rc::Retained<MtlPipeline>,
    max_all_finalize_f32: objc2::rc::Retained<MtlPipeline>,
    max_axis_f32: objc2::rc::Retained<MtlPipeline>,
}

impl MetalReduce {
    /// `ctx` のデバイス上で 3 カーネルを実行時コンパイルしパイプライン
    /// を構築する（`scan.rs::MetalScan::new` と同一手順）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(REDUCE_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;

        let sum_all_chunk_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_sum_all_chunk_f32")?;
        let sum_all_finalize_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_sum_all_finalize_f32")?;
        let sum_axis_f32 = pipeline::make_pipeline(ctx.device(), &library, "reduce_sum_axis_f32")?;
        let arg_all_chunk_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_arg_all_chunk_f32")?;
        let arg_all_finalize_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_arg_all_finalize_f32")?;
        let arg_axis_f32 = pipeline::make_pipeline(ctx.device(), &library, "reduce_arg_axis_f32")?;
        let min_all_chunk_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_min_all_chunk_f32")?;
        let min_all_finalize_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_min_all_finalize_f32")?;
        let min_axis_f32 = pipeline::make_pipeline(ctx.device(), &library, "reduce_min_axis_f32")?;
        let max_all_chunk_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_max_all_chunk_f32")?;
        let max_all_finalize_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "reduce_max_all_finalize_f32")?;
        let max_axis_f32 = pipeline::make_pipeline(ctx.device(), &library, "reduce_max_axis_f32")?;

        Ok(Self {
            sum_all_chunk_f32,
            sum_all_finalize_f32,
            sum_axis_f32,
            arg_all_chunk_f32,
            arg_all_finalize_f32,
            arg_axis_f32,
            min_all_chunk_f32,
            min_all_finalize_f32,
            min_axis_f32,
            max_all_chunk_f32,
            max_all_finalize_f32,
            max_axis_f32,
        })
    }

    /// `torch.sum(x)`（全要素・単一スカラー出力）相当。`x` が空の場合
    /// はディスパッチを回避し `0.0` を返す（`fandhe_ai_backend_cpu::
    /// reduction::sum(a, None)` の空縮約契約と同じ。`shaders/
    /// reduce.metal` 冒頭コメント「数値方式」参照）。
    ///
    /// **encode-only dispatch は使わない**: `scan.rs::MetalScan::
    /// run_scan` と同じ理由（戻り値を同期的に消費するため
    /// `ctx.dispatch_sync` で足りる。`*_tracked`／`DispatchFailureCell`
    /// が必要になるのは呼び出し元へ制御を返す前に GPU 完了を待たない
    /// encode-only 経路のみ）。2 段のディスパッチ（チャンク内縮約 →
    /// チャンク間縮約）は単一の `dispatch_sync` クロージャ内で同一
    /// エンコーダへ順にエンコードする（`mse.rs` の 2 回 `ctx.encode`
    /// 方式とは異なり、本関数は完了を待つ必要があるディスパッチが 1
    /// 回のみで済むため `dispatch_sync` の単一クロージャで完結できる）。
    pub fn run_sum_all_f32(&self, ctx: &MetalContext, x: &[f32]) -> Result<f32, MetalError> {
        // `plan_reduce_all(x.len())` は渡した `x.len()` をそのまま
        // `ReduceAllPlan::numel` へ格納する（`crate::reduce_model::
        // plan_reduce_all` 参照）ため、直後の `x.len() != plan.numel`
        // という再比較は構造的に常に false であり冗長だった（is-dead
        // code。呼び出し引数と戻り値が同一フィールドを指すだけで
        // 実際の検証にはならない）。よってここでは削除し、`plan.numel`
        // をそのまま `x.len()` の検証済み値として扱う。
        let plan = reduce_model::plan_reduce_all(x.len()).map_err(map_prepare_error)?;
        if plan.numel == 0 {
            return Ok(0.0);
        }
        let numel_u = u32::try_from(plan.numel).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_sum_all_f32: numel={} exceeds u32 range (kernel argument type)",
                plan.numel
            ),
        })?;
        let num_chunks_u =
            u32::try_from(plan.num_chunks).map_err(|_| MetalError::InvalidReduceShape {
                detail: format!(
                    "run_sum_all_f32: num_chunks={} exceeds u32 range (kernel argument type)",
                    plan.num_chunks
                ),
            })?;

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        // `partial` は `reduce_sum_all_chunk_f32` が `gid < num_chunks`
        // の各スレッドで必ず 1 回書く（`shaders/reduce.metal` 参照）
        // ため未初期化確保でよいが、`u64` 要素バッファは
        // `MetalIndexBuffer::new_zeroed_u64`（ゼロ初期化のみ。`sort.rs`
        // が合成キー配列で使う型）しか用意されていないためそれを流用
        // する（`f64` bit 表現の中間値・GPU 上でのみ消費されホストへは
        // 読み戻さない。`crate::sort::MetalSort` の合成キー配列と同じ
        // 使い方）。
        let partial_buf = MetalIndexBuffer::new_zeroed_u64(ctx, plan.num_chunks)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, 1)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_all_chunk_dispatch(
                encoder,
                &self.sum_all_chunk_f32,
                &x_buf,
                &partial_buf,
                numel_u,
                num_chunks_u,
            );
            encode_sum_all_finalize_dispatch(
                encoder,
                &self.sum_all_finalize_f32,
                &partial_buf,
                &out_buf,
                num_chunks_u,
            );
        })?;

        Ok(out_buf.read_to_vec().first().copied().unwrap_or(0.0))
    }

    /// `torch.sum(x, dim=dim)` 相当。`x` は `outer * axis_len * inner`
    /// 要素の稠密（contiguous）スライス。`lanes == outer * inner == 0`
    /// （空出力）の場合はディスパッチを回避し空 `Vec` を返す。
    /// `axis_len == 0 && lanes > 0`（空縮約）の場合もディスパッチを
    /// 回避し `vec![0.0; lanes]` を返す（`fandhe_ai_backend_cpu::
    /// reduction::axis_reduce_sum` の `k in 0..0` が何も加算せず
    /// `0.0` を返す契約と同じ。`shaders/reduce.metal` を起動しても
    /// 同じ結果になるが、`numel == 0` は `MetalBuffer::new_with_data`
    /// が 0 バイト確保を拒否するため早期 return が必要——`scan.rs::
    /// run_scan` の `numel == 0` 早期リターンと同じ理由）。
    pub fn run_sum_axis_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> Result<Vec<f32>, MetalError> {
        let lanes = outer
            .checked_mul(inner)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_sum_axis_f32: outer * inner overflowed usize".to_string(),
            })?;
        let numel = lanes
            .checked_mul(axis_len)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_sum_axis_f32: lanes * axis_len overflowed usize".to_string(),
            })?;
        if x.len() != numel {
            return Err(MetalError::InvalidReduceShape {
                detail: format!(
                    "run_sum_axis_f32: x.len()={} does not match numel={numel}",
                    x.len()
                ),
            });
        }
        if lanes == 0 {
            return Ok(Vec::new());
        }
        let lanes_u = u32::try_from(lanes).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_sum_axis_f32: lanes={lanes} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let axis_len_u = u32::try_from(axis_len).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_sum_axis_f32: axis_len={axis_len} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let inner_u = u32::try_from(inner).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_sum_axis_f32: inner={inner} exceeds u32 range (kernel argument type)"
            ),
        })?;

        if axis_len == 0 {
            return Ok(vec![0.0; lanes]);
        }

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        // `reduce_sum_axis_f32` は `gid < lanes` の各スレッドで必ず
        // `out[gid]` を 1 回書く（`shaders/reduce.metal` 参照）ため
        // `alloc_uninit_pooled` を使える（`scan.rs::run_scan` と同じ
        // 適用条件）。
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, lanes)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_axis_dispatch(
                encoder,
                &self.sum_axis_f32,
                &x_buf,
                &out_buf,
                lanes_u,
                axis_len_u,
                inner_u,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// `torch.argmax(x)`／`torch.argmin(x)`（全要素・単一スカラー出力。
    /// イシュー #1951）相当。呼び出し元（`ops.rs::metal_argext`）が
    /// `numel == 0` を GPU 起動なしで別処理する契約のため、本関数は
    /// `x` が非空であることを前提とする（空の場合は `plan_argext_all`
    /// 経由の検査で弾かれず `MetalBuffer::new_with_data` がゼロ長
    /// 確保拒否エラーを返す。呼び出し元契約は `ops.rs` doc 参照）。
    ///
    /// `sum` の 2 段構成（`run_sum_all_f32`）と同じ理由で
    /// `dispatch_sync` の単一クロージャ内に 2 段をエンコードする。
    pub fn run_arg_all_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        kind: ArgExtKind,
    ) -> Result<i32, MetalError> {
        let plan = reduce_model::plan_argext_all(x.len()).map_err(map_prepare_error)?;
        let numel_u = u32::try_from(plan.numel).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_arg_all_f32: numel={} exceeds u32 range (kernel argument type)",
                plan.numel
            ),
        })?;
        let num_chunks_u =
            u32::try_from(plan.num_chunks).map_err(|_| MetalError::InvalidReduceShape {
                detail: format!(
                    "run_arg_all_f32: num_chunks={} exceeds u32 range (kernel argument type)",
                    plan.num_chunks
                ),
            })?;
        let mode: u32 = match kind {
            ArgExtKind::Max => 0,
            ArgExtKind::Min => 1,
        };

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        // `partial_key`／`partial_idx` は `reduce_arg_all_chunk_f32` が
        // `gid < num_chunks` の各スレッドで必ず 1 回書く
        // （`shaders/reduce.metal` 参照）ため未初期化確保でよいが、
        // `u32` 要素バッファは既存の `MetalIndexBuffer::new_with_u32`
        // （アップロード用）しか用意されていない。GPU 上でのみ書かれ
        // 読まれる中間バッファのため、ホスト側でゼロ埋め `Vec` を
        // 経由してアップロードする（`MetalBuffer::alloc_uninit_pooled`
        // 相当の未初期化確保 API を `MetalIndexBuffer` 向けに新設する
        // までの暫定策。GPU が全要素を上書きするため初期値自体に意味は
        // ない）。
        let zeros = vec![0u32; plan.num_chunks];
        let partial_key_buf = MetalIndexBuffer::new_with_u32(ctx, &zeros)?;
        let partial_idx_buf = MetalIndexBuffer::new_with_u32(ctx, &zeros)?;
        let out_buf = MetalIndexBuffer::new_zeroed_i32(ctx, 1)?;

        ctx.dispatch_sync(|encoder| {
            encode_arg_all_chunk_dispatch(
                encoder,
                &self.arg_all_chunk_f32,
                &x_buf,
                &partial_key_buf,
                &partial_idx_buf,
                numel_u,
                num_chunks_u,
                mode,
            );
            encode_arg_all_finalize_dispatch(
                encoder,
                &self.arg_all_finalize_f32,
                &partial_key_buf,
                &partial_idx_buf,
                &out_buf,
                num_chunks_u,
                mode,
            );
        })?;

        Ok(out_buf.read_to_vec_i32()[0])
    }

    /// `torch.argmax(x, dim=dim)`／`torch.argmin(x, dim=dim)` 相当
    /// （イシュー #1951）。`x` は `outer * axis_len * inner` 要素の
    /// 稠密（contiguous）スライス。呼び出し元が `lanes == 0`
    /// （空出力）・`axis_len == 0`（空縮約）を事前に処理する契約
    /// （`ops.rs::metal_argext` 参照。`run_sum_axis_f32` と異なり
    /// `sum` の単位元 `0.0` に相当する値が存在しないため、本関数自体は
    /// 空縮約を扱わない）。
    pub fn run_arg_axis_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        outer: usize,
        axis_len: usize,
        inner: usize,
        kind: ArgExtKind,
    ) -> Result<Vec<i32>, MetalError> {
        let lanes = outer
            .checked_mul(inner)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_arg_axis_f32: outer * inner overflowed usize".to_string(),
            })?;
        let numel = lanes
            .checked_mul(axis_len)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_arg_axis_f32: lanes * axis_len overflowed usize".to_string(),
            })?;
        if x.len() != numel {
            return Err(MetalError::InvalidReduceShape {
                detail: format!(
                    "run_arg_axis_f32: x.len()={} does not match numel={numel}",
                    x.len()
                ),
            });
        }
        if lanes == 0 || axis_len == 0 {
            return Err(MetalError::InvalidReduceShape {
                detail: "run_arg_axis_f32: lanes==0 or axis_len==0 must be handled by the caller"
                    .to_string(),
            });
        }
        let lanes_u = u32::try_from(lanes).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_arg_axis_f32: lanes={lanes} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let axis_len_u = u32::try_from(axis_len).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_arg_axis_f32: axis_len={axis_len} exceeds u32 range (kernel argument type)"
            ),
        })?;
        if axis_len > i32::MAX as usize {
            return Err(MetalError::InvalidReduceShape {
                detail: format!("run_arg_axis_f32: axis_len={axis_len} exceeds i32 index range"),
            });
        }
        let inner_u = u32::try_from(inner).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_arg_axis_f32: inner={inner} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let mode: u32 = match kind {
            ArgExtKind::Max => 0,
            ArgExtKind::Min => 1,
        };

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let out_buf = MetalIndexBuffer::new_zeroed_i32(ctx, lanes)?;

        ctx.dispatch_sync(|encoder| {
            encode_arg_axis_dispatch(
                encoder,
                &self.arg_axis_f32,
                &x_buf,
                &out_buf,
                lanes_u,
                axis_len_u,
                inner_u,
                mode,
            );
        })?;

        Ok(out_buf.read_to_vec_i32())
    }

    /// `torch.min(x)`（全要素・単一スカラー出力。イシュー #2155）相当。
    /// 呼び出し元（`ops.rs::MetalBackendOps::min`）が `numel == 0` を
    /// GPU 起動なしで別処理する契約のため、`run_arg_all_f32` と同じく
    /// `x` が非空であることを前提とする。
    ///
    /// `sum`／argmax・argmin と同じ理由で `dispatch_sync` の単一
    /// クロージャ内に 2 段をエンコードする。`partial` バッファは `sum`
    /// と同じ `ulong`（`MetalIndexBuffer::new_zeroed_u64`）型のため、
    /// `encode_sum_all_chunk_dispatch`／`encode_sum_all_finalize_dispatch`
    /// をパイプラインだけ差し替えてそのまま流用する（`shaders/
    /// reduce.metal` 冒頭コメント「min（イシュー #2155）」・実装計画
    /// §3.1 参照。新規 unsafe を追加しない）。
    pub fn run_min_all_f32(&self, ctx: &MetalContext, x: &[f32]) -> Result<f32, MetalError> {
        let plan = reduce_model::plan_reduce_all(x.len()).map_err(map_prepare_error)?;
        let numel_u = u32::try_from(plan.numel).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_min_all_f32: numel={} exceeds u32 range (kernel argument type)",
                plan.numel
            ),
        })?;
        let num_chunks_u =
            u32::try_from(plan.num_chunks).map_err(|_| MetalError::InvalidReduceShape {
                detail: format!(
                    "run_min_all_f32: num_chunks={} exceeds u32 range (kernel argument type)",
                    plan.num_chunks
                ),
            })?;

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let partial_buf = MetalIndexBuffer::new_zeroed_u64(ctx, plan.num_chunks)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, 1)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_all_chunk_dispatch(
                encoder,
                &self.min_all_chunk_f32,
                &x_buf,
                &partial_buf,
                numel_u,
                num_chunks_u,
            );
            encode_sum_all_finalize_dispatch(
                encoder,
                &self.min_all_finalize_f32,
                &partial_buf,
                &out_buf,
                num_chunks_u,
            );
        })?;

        // `reduce_min_all_finalize_f32` は `gid == 0` のスレッドが必ず
        // `out[0]` を書く（`x` が非空である本関数の前提のもと、
        // `plan.num_chunks >= 1` が成立するため。`shaders/reduce.metal`
        // 参照）ため `unwrap_or` の既定値は構造的に到達しない。
        Ok(out_buf
            .read_to_vec()
            .first()
            .copied()
            .unwrap_or(f32::INFINITY))
    }

    /// `torch.min(x, dim=dim).values` 相当（イシュー #2155）。`x` は
    /// `outer * axis_len * inner` 要素の稠密（contiguous）スライス。
    /// 呼び出し元が `lanes == 0`・`axis_len == 0` を事前に処理する契約
    /// （`run_arg_axis_f32` と同じ理由。`sum` の単位元 `0.0` に相当する
    /// 値は存在するが `ops.rs::MetalBackendOps::min` は sum とは異なり
    /// 空縮約を独自の `KernelLaunchFailed` へ写像するため、本関数自体は
    /// 空縮約を扱わない）。`out_buf` は `x_buf` と同じ `MetalBuffer`
    /// （f32）のため `encode_sum_axis_dispatch` をパイプラインだけ
    /// 差し替えて流用する。
    pub fn run_min_axis_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> Result<Vec<f32>, MetalError> {
        let lanes = outer
            .checked_mul(inner)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_min_axis_f32: outer * inner overflowed usize".to_string(),
            })?;
        let numel = lanes
            .checked_mul(axis_len)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_min_axis_f32: lanes * axis_len overflowed usize".to_string(),
            })?;
        if x.len() != numel {
            return Err(MetalError::InvalidReduceShape {
                detail: format!(
                    "run_min_axis_f32: x.len()={} does not match numel={numel}",
                    x.len()
                ),
            });
        }
        if lanes == 0 || axis_len == 0 {
            return Err(MetalError::InvalidReduceShape {
                detail: "run_min_axis_f32: lanes==0 or axis_len==0 must be handled by the caller"
                    .to_string(),
            });
        }
        let lanes_u = u32::try_from(lanes).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_min_axis_f32: lanes={lanes} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let axis_len_u = u32::try_from(axis_len).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_min_axis_f32: axis_len={axis_len} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let inner_u = u32::try_from(inner).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_min_axis_f32: inner={inner} exceeds u32 range (kernel argument type)"
            ),
        })?;

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, lanes)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_axis_dispatch(
                encoder,
                &self.min_axis_f32,
                &x_buf,
                &out_buf,
                lanes_u,
                axis_len_u,
                inner_u,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// `torch.max(x)`（全要素・単一スカラー出力。イシュー #3475）相当。
    /// 呼び出し元（`ops.rs::MetalBackendOps::max`）が `numel == 0` を
    /// GPU 起動なしで別処理する契約のため、`run_arg_all_f32` と同じく
    /// `x` が非空であることを前提とする。
    ///
    /// `sum`／argmax・argmin と同じ理由で `dispatch_sync` の単一
    /// クロージャ内に 2 段をエンコードする。`partial` バッファは `sum`
    /// と同じ `ulong`（`MetalIndexBuffer::new_zeroed_u64`）型のため、
    /// `encode_sum_all_chunk_dispatch`／`encode_sum_all_finalize_dispatch`
    /// をパイプラインだけ差し替えてそのまま流用する（`shaders/
    /// reduce.metal` 冒頭コメント「max（イシュー #3475）」・実装計画
    /// §3.1 参照。新規 unsafe を追加しない）。
    pub fn run_max_all_f32(&self, ctx: &MetalContext, x: &[f32]) -> Result<f32, MetalError> {
        let plan = reduce_model::plan_reduce_all(x.len()).map_err(map_prepare_error)?;
        let numel_u = u32::try_from(plan.numel).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_max_all_f32: numel={} exceeds u32 range (kernel argument type)",
                plan.numel
            ),
        })?;
        let num_chunks_u =
            u32::try_from(plan.num_chunks).map_err(|_| MetalError::InvalidReduceShape {
                detail: format!(
                    "run_max_all_f32: num_chunks={} exceeds u32 range (kernel argument type)",
                    plan.num_chunks
                ),
            })?;

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let partial_buf = MetalIndexBuffer::new_zeroed_u64(ctx, plan.num_chunks)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, 1)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_all_chunk_dispatch(
                encoder,
                &self.max_all_chunk_f32,
                &x_buf,
                &partial_buf,
                numel_u,
                num_chunks_u,
            );
            encode_sum_all_finalize_dispatch(
                encoder,
                &self.max_all_finalize_f32,
                &partial_buf,
                &out_buf,
                num_chunks_u,
            );
        })?;

        // `reduce_max_all_finalize_f32` は `gid == 0` のスレッドが必ず
        // `out[0]` を書く（`x` が非空である本関数の前提のもと、
        // `plan.num_chunks >= 1` が成立するため。`shaders/reduce.metal`
        // 参照）ため `unwrap_or` の既定値は構造的に到達しない。
        Ok(out_buf
            .read_to_vec()
            .first()
            .copied()
            .unwrap_or(f32::NEG_INFINITY))
    }

    /// 呼び出し元の encoder へ軸 max を積む（`relu_add_max` 専用。同期・転送は呼び出し元が担う）。
    /// - 前提: `lanes = outer * inner`・`axis_len`・`inner` は `plan_reduce_axis` 済み（u32 内・非 0）
    pub(crate) fn encode_max_axis(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MetalBuffer,
        out_buf: &MetalBuffer,
        lanes: u32,
        axis_len: u32,
        inner: u32,
    ) {
        encode_sum_axis_dispatch(
            encoder,
            &self.max_axis_f32,
            x_buf,
            out_buf,
            lanes,
            axis_len,
            inner,
        );
    }

    /// `torch.max(x, dim=dim).values` 相当（イシュー #3475）。`x` は
    /// `outer * axis_len * inner` 要素の稠密（contiguous）スライス。
    /// 呼び出し元が `lanes == 0`・`axis_len == 0` を事前に処理する契約
    /// （`run_arg_axis_f32` と同じ理由。`sum` の単位元 `0.0` に相当する
    /// 値は存在するが `ops.rs::MetalBackendOps::max` は sum とは異なり
    /// 空縮約を独自の `KernelLaunchFailed` へ写像するため、本関数自体は
    /// 空縮約を扱わない）。`out_buf` は `x_buf` と同じ `MetalBuffer`
    /// （f32）のため `encode_sum_axis_dispatch` をパイプラインだけ
    /// 差し替えて流用する。
    pub fn run_max_axis_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> Result<Vec<f32>, MetalError> {
        let lanes = outer
            .checked_mul(inner)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_max_axis_f32: outer * inner overflowed usize".to_string(),
            })?;
        let numel = lanes
            .checked_mul(axis_len)
            .ok_or_else(|| MetalError::InvalidReduceShape {
                detail: "run_max_axis_f32: lanes * axis_len overflowed usize".to_string(),
            })?;
        if x.len() != numel {
            return Err(MetalError::InvalidReduceShape {
                detail: format!(
                    "run_max_axis_f32: x.len()={} does not match numel={numel}",
                    x.len()
                ),
            });
        }
        if lanes == 0 || axis_len == 0 {
            return Err(MetalError::InvalidReduceShape {
                detail: "run_max_axis_f32: lanes==0 or axis_len==0 must be handled by the caller"
                    .to_string(),
            });
        }
        let lanes_u = u32::try_from(lanes).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_max_axis_f32: lanes={lanes} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let axis_len_u = u32::try_from(axis_len).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_max_axis_f32: axis_len={axis_len} exceeds u32 range (kernel argument type)"
            ),
        })?;
        let inner_u = u32::try_from(inner).map_err(|_| MetalError::InvalidReduceShape {
            detail: format!(
                "run_max_axis_f32: inner={inner} exceeds u32 range (kernel argument type)"
            ),
        })?;

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, lanes)?;

        ctx.dispatch_sync(|encoder| {
            encode_sum_axis_dispatch(
                encoder,
                &self.max_axis_f32,
                &x_buf,
                &out_buf,
                lanes_u,
                axis_len_u,
                inner_u,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }
}

/// `reduce_sum_all_chunk_f32` のエンコード（バッファ index 0〜1・
/// スカラー index 2〜3・ディスパッチ）。`shaders/reduce.metal::
/// reduce_sum_all_chunk_f32` のバッファ宣言と一致させる。
fn encode_sum_all_chunk_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    x_buf: &MetalBuffer,
    partial_buf: &MetalIndexBuffer,
    numel: u32,
    num_chunks: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: FFI 境界 1/2（`scan.rs::encode_scan_dispatch` と同じ
    // 契約）。`setBuffer_offset_atIndex` は生存中の `MTLBuffer` への
    // 参照を保持するのみで即座に読み書きしない。各バッファは呼び出し元
    // `ctx.dispatch_sync` が完了するまで生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(partial_buf.raw()), 0, 1);
    }

    // SAFETY: FFI 境界 2/2。`setBytes_length_atIndex` は指定ポインタ
    // から指定バイト数を即座に複製する。各ローカル変数は本呼び出し中
    // 生存し、型・バイト数は `shaders/reduce.metal::
    // reduce_sum_all_chunk_f32` の `constant uint&` 宣言と一致させて
    // いる。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            2,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&num_chunks).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
    }

    let threads_per_tg = MTLSize {
        width: REDUCE_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (num_chunks as usize).div_ceil(REDUCE_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `reduce_sum_all_finalize_f32` のエンコード（バッファ index 0〜1・
/// `num_chunks` index 2・単一スレッド起動）。
fn encode_sum_all_finalize_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    partial_buf: &MetalIndexBuffer,
    out_buf: &MetalBuffer,
    num_chunks: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_sum_all_chunk_dispatch` と同じ根拠。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(partial_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: `setBytes_length_atIndex` はポインタが指すバイト列を
    // 呼び出し中に即座に複製するため、`num_chunks`（ローカル変数）の
    // 生存期間は本呼び出し内で閉じており呼び出し後に破棄されても
    // 問題ない。バイト数 `size_of::<u32>()` と型は `shaders/reduce.
    // metal::reduce_sum_all_finalize_f32` の `constant uint& num_chunks`
    // 宣言（index 2）と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&num_chunks).cast(),
            std::mem::size_of::<u32>(),
            2,
        );
    }

    // 単一スレッド（`shaders/reduce.metal::reduce_sum_all_finalize_f32`
    // の契約。`gid != 0` は早期 return）。
    let threads_per_tg = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `reduce_sum_axis_f32` のエンコード（バッファ index 0〜1・スカラー
/// index 2〜4・ディスパッチ）。`shaders/reduce.metal::
/// reduce_sum_axis_f32` のバッファ宣言と一致させる（`scan.rs::
/// encode_scan_dispatch` と同型）。
fn encode_sum_axis_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    x_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    lanes: u32,
    axis_len: u32,
    inner: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_sum_all_chunk_dispatch` と同じ根拠。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: `setBytes_length_atIndex` はポインタが指すバイト列を
    // 呼び出し中に即座に複製するため、`lanes`／`axis_len`／`inner`
    // （いずれもローカル変数）の生存期間は本呼び出し内で閉じており
    // 呼び出し後に破棄されても問題ない。各バイト数 `size_of::<u32>()`
    // と型は `shaders/reduce.metal::reduce_sum_axis_f32` の
    // `constant uint& lanes`（index 2）／`axis_len`（index 3）／
    // `inner`（index 4）宣言と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&lanes).cast(),
            std::mem::size_of::<u32>(),
            2,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&axis_len).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&inner).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
    }

    let threads_per_tg = MTLSize {
        width: REDUCE_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (lanes as usize).div_ceil(REDUCE_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `reduce_arg_all_chunk_f32` のエンコード（バッファ index 0〜2・
/// スカラー index 3〜5・ディスパッチ）。`shaders/reduce.metal::
/// reduce_arg_all_chunk_f32` のバッファ宣言と一致させる
/// （`encode_sum_all_chunk_dispatch` と同型・イシュー #1951）。
#[allow(clippy::too_many_arguments)]
fn encode_arg_all_chunk_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    x_buf: &MetalBuffer,
    partial_key_buf: &MetalIndexBuffer,
    partial_idx_buf: &MetalIndexBuffer,
    numel: u32,
    num_chunks: u32,
    mode: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_sum_all_chunk_dispatch` と同じ契約（各バッファは
    // `ctx.dispatch_sync` が完了するまで生存する）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(partial_key_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(partial_idx_buf.raw()), 0, 2);
    }

    // SAFETY: `setBytes_length_atIndex` はポインタが指すバイト列を
    // 呼び出し中に即座に複製する（`encode_sum_all_chunk_dispatch` と
    // 同じ契約）。型・バイト数・index は `shaders/reduce.metal::
    // reduce_arg_all_chunk_f32` の `constant uint&` 宣言（index 3〜5）
    // と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&num_chunks).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&mode).cast(),
            std::mem::size_of::<u32>(),
            5,
        );
    }

    let threads_per_tg = MTLSize {
        width: REDUCE_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (num_chunks as usize).div_ceil(REDUCE_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `reduce_arg_all_finalize_f32` のエンコード（バッファ index 0〜2・
/// スカラー index 3〜4・単一スレッド起動）。
fn encode_arg_all_finalize_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    partial_key_buf: &MetalIndexBuffer,
    partial_idx_buf: &MetalIndexBuffer,
    out_buf: &MetalIndexBuffer,
    num_chunks: u32,
    mode: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_sum_all_finalize_dispatch` と同じ契約。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(partial_key_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(partial_idx_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 2);
    }

    // SAFETY: `encode_sum_all_finalize_dispatch` と同じ契約。型・
    // バイト数・index は `shaders/reduce.metal::
    // reduce_arg_all_finalize_f32` の `constant uint&` 宣言
    // （index 3〜4）と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&num_chunks).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&mode).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
    }

    // 単一スレッド（`shaders/reduce.metal::reduce_arg_all_finalize_f32`
    // の契約。`gid != 0` は早期 return）。
    let threads_per_tg = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `reduce_arg_axis_f32` のエンコード（バッファ index 0〜1・スカラー
/// index 2〜5・ディスパッチ）。`shaders/reduce.metal::
/// reduce_arg_axis_f32` のバッファ宣言と一致させる
/// （`encode_sum_axis_dispatch` と同型）。
#[allow(clippy::too_many_arguments)]
fn encode_arg_axis_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    x_buf: &MetalBuffer,
    out_buf: &MetalIndexBuffer,
    lanes: u32,
    axis_len: u32,
    inner: u32,
    mode: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_sum_axis_dispatch` と同じ契約。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: `encode_sum_axis_dispatch` と同じ契約。型・バイト数・
    // index は `shaders/reduce.metal::reduce_arg_axis_f32` の
    // `constant uint&` 宣言（index 2〜5）と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&lanes).cast(),
            std::mem::size_of::<u32>(),
            2,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&axis_len).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&inner).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&mode).cast(),
            std::mem::size_of::<u32>(),
            5,
        );
    }

    let threads_per_tg = MTLSize {
        width: REDUCE_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (lanes as usize).div_ceil(REDUCE_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_msl_source_declares_all_kernels() {
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_sum_all_chunk_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_sum_all_finalize_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_sum_axis_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_arg_all_chunk_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_arg_all_finalize_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_arg_axis_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_min_all_chunk_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_min_all_finalize_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_min_axis_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_max_all_chunk_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_max_all_finalize_f32("));
        assert!(REDUCE_MSL_SRC.contains("kernel void reduce_max_axis_f32("));
    }
}
