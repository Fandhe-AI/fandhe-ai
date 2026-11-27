//! RMSNorm／LayerNorm backward カーネルの起動 API（イシュー #1953・親
//! #1947。`layer_norm.rs`〈#1596〉・CUDA 側 `norm_backward.rs`〈#1950〉と
//! 同じ構成方針を踏襲する）。
//!
//! [`MetalNormBackward::new`] が `shaders/norm_backward.metal`（4 カーネル:
//! `rmsnorm_bwd_dx_f32`／`rmsnorm_bwd_dw_f32`／`layer_norm_bwd_dx_f32`／
//! `layer_norm_bwd_dwdb_f32`）を実行時コンパイルしてパイプラインを保持し、
//! [`MetalNormBackward::run_rmsnorm_backward_f32`]／[`MetalNormBackward::
//! run_layer_norm_backward_f32`] へホスト側スライスを渡すだけでバッファ
//! 確保・ディスパッチ・readback を内部で完結できる。
//!
//! `ops.rs::MetalBackendOps::rmsnorm_backward`／`layer_norm_backward`
//! （`BackendOps` の独立エントリ）から直接呼ばれる。forward カーネル
//! （`rmsnorm.metal`／`layer_norm.metal`）・tape 記録は一切変更しない
//! （recompute-in-backward 方式。`shaders/norm_backward.metal` 冒頭
//! コメント参照）。
//!
//! # 数値契約
//!
//! `dx`／`dw`／`db` いずれも CPU ホスト参照実装（`fandhe_ai_autodiff::
//! grad::rmsnorm_vjp_rows`／`layer_norm_vjp_rows`）と REQ-2 統一複合
//! 判定で一致させる（bit 完全一致は主張しない。`shaders/norm_backward.metal`
//! 冒頭コメント「数値契約」参照）。

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::buffer_arg_model::BufferArgError;
use crate::context::MetalContext;
use crate::encoder_args::{self, BufferArg, CheckedBufferArg};
use crate::error::MetalError;
use crate::layer_norm::LnBuf;
use crate::norm_backward_model::NORM_BACKWARD_MAX_HIDDEN_EXACT_F32;
use crate::pipeline::{self, MtlPipeline};
use crate::row_kernel::{self, RowKernelValidationError};
use fandhe_ai_tensor_core::DispatchFailureCell;

/// [`MetalNormBackward::run_layer_norm_backward_f32`] の戻り値 `(dx, dw, db)`。
/// `dw` は `w` 指定時のみ・`db` は `has_bias` 時のみ `Some`（clippy::type_complexity 回避のための別名で意味は不変）。
pub type LayerNormBackwardOutput = (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>);

/// `shaders/norm_backward.metal` のソース（4 カーネル共通の単一
/// ライブラリ）。
const NORM_BACKWARD_MSL_SRC: &str = include_str!("shaders/norm_backward.metal");

/// dx カーネルの threadgroup 幅（32 スレッド = 1 simdgroup 固定。
/// `layer_norm.rs::LAYER_NORM_THREADGROUP_WIDTH` と同じ理由）。
const NORM_BACKWARD_DX_THREADGROUP_WIDTH: usize = 32;

/// dw／db カーネル（1 スレッド = 1 列）の threadgroup 幅。
/// `gemm.rs::encode_bias_grad_reduce_dispatch` の `REDUCE_TG` と同じ
/// 経験的な値（列方向 grid-stride ではなく `n=hidden` 個の出力列を
/// 単純に `div_ceil` した threadgroup 数で覆う設計）。
const NORM_BACKWARD_REDUCE_TG: usize = 64;

// `hidden` の `(float)hidden` 厳密表現上限（`2^24`）は
// `crate::norm_backward_model::NORM_BACKWARD_MAX_HIDDEN_EXACT_F32`
// （ホスト側逐語モデル。Linux 実行可能な単体テスト対象）で定義し
// 本ファイルはそれを `use` する（`layer_norm.rs::
// LAYER_NORM_MAX_HIDDEN_EXACT_F32` と同じ理由・同じ値だが二重定義は
// しない）。本ファイルのカーネルも `nb_f64_widen(as_type<uint>
// ((float)hidden))` で `hidden` を `f32` 経由で widen するため
// 同じ境界検査が必要（PR #2001 codex-review P2 指摘: ホストモデルが
// 同じ上限検査を欠いていたため導入。GPU 起動側の振る舞いは不変）。

fn map_validation_error(err: RowKernelValidationError) -> MetalError {
    MetalError::InvalidRowKernelShape {
        detail: err.to_string(),
    }
}

fn validate_hidden_exact_f32(hidden: usize) -> Result<(), MetalError> {
    if hidden > NORM_BACKWARD_MAX_HIDDEN_EXACT_F32 {
        return Err(MetalError::InvalidRowKernelShape {
            detail: format!(
                "norm_backward hidden exceeds exact f32 integer range: hidden={hidden} > {NORM_BACKWARD_MAX_HIDDEN_EXACT_F32} (2^24)"
            ),
        });
    }
    Ok(())
}

/// `dy.len() == x.len()` を検査する（`row_kernel::validate_row_kernel_launch`
/// は `x` 自身の shape のみを検査するため、`dy` の長さ一致は本ファイル側で
/// 追加検査する。OWASP A03）。
fn validate_dy_len(x_len: usize, dy_len: usize) -> Result<(), MetalError> {
    if dy_len != x_len {
        return Err(MetalError::InvalidRowKernelShape {
            detail: format!("norm_backward dy length mismatch: x.len()={x_len}, dy.len()={dy_len}"),
        });
    }
    Ok(())
}

/// RMSNorm／LayerNorm backward の 4 カーネルのコンパイル済みパイプライン
/// を保持するハンドル。
pub struct MetalNormBackward {
    rmsnorm_dx: objc2::rc::Retained<MtlPipeline>,
    rmsnorm_dw: objc2::rc::Retained<MtlPipeline>,
    layer_norm_dx: objc2::rc::Retained<MtlPipeline>,
    layer_norm_dwdb: objc2::rc::Retained<MtlPipeline>,
}

impl MetalNormBackward {
    /// `ctx` のデバイス上で 4 カーネルを実行時コンパイルしパイプラインを
    /// 構築する。dx 系 2 カーネルの `threadExecutionWidth` が 32 と
    /// 一致することを検証する（fail-closed。`MetalLayerNorm::new` と
    /// 同じ理由。dw／db カーネルは simdgroup 幅に依存しないため検証しない）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(NORM_BACKWARD_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;

        let rmsnorm_dx = pipeline::make_pipeline(ctx.device(), &library, "rmsnorm_bwd_dx_f32")?;
        let width = rmsnorm_dx.threadExecutionWidth();
        if width != NORM_BACKWARD_DX_THREADGROUP_WIDTH {
            return Err(MetalError::UnexpectedThreadExecutionWidth {
                expected: NORM_BACKWARD_DX_THREADGROUP_WIDTH,
                actual: width,
            });
        }
        let rmsnorm_dw = pipeline::make_pipeline(ctx.device(), &library, "rmsnorm_bwd_dw_f32")?;
        let layer_norm_dx =
            pipeline::make_pipeline(ctx.device(), &library, "layer_norm_bwd_dx_f32")?;
        let width2 = layer_norm_dx.threadExecutionWidth();
        if width2 != NORM_BACKWARD_DX_THREADGROUP_WIDTH {
            return Err(MetalError::UnexpectedThreadExecutionWidth {
                expected: NORM_BACKWARD_DX_THREADGROUP_WIDTH,
                actual: width2,
            });
        }
        let layer_norm_dwdb =
            pipeline::make_pipeline(ctx.device(), &library, "layer_norm_bwd_dwdb_f32")?;

        Ok(Self {
            rmsnorm_dx,
            rmsnorm_dw,
            layer_norm_dx,
            layer_norm_dwdb,
        })
    }

    /// RMSNorm backward（`dx`・`dw`）を実行する。`w` を渡す場合のみ
    /// `dw`（shape `[hidden]`）を返す。`rows == 0 || hidden == 0` は
    /// 空 `dx`・（`w` ありなら）ゼロ埋め `dw` を返す（`BackendOps::
    /// rmsnorm_backward` の 0 要素契約）。
    #[allow(clippy::too_many_arguments)]
    pub fn run_rmsnorm_backward_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        w: Option<&[f32]>,
        dy: &[f32],
        eps: f32,
        rows: usize,
        hidden: usize,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), MetalError> {
        row_kernel::validate_row_kernel_launch(
            rows,
            hidden,
            x.len(),
            w.map(|s| s.len()),
            Some(eps),
        )
        .map_err(map_validation_error)?;
        validate_dy_len(x.len(), dy.len())?;
        validate_hidden_exact_f32(hidden)?;

        if rows == 0 || hidden == 0 {
            let dw = w.map(|_| vec![0.0f32; hidden]);
            return Ok((Vec::new(), dw));
        }

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let (w_buf, has_weight) = match w {
            Some(w_slice) => (MetalBuffer::new_with_data(ctx, w_slice)?, 1i32),
            None => (MetalBuffer::alloc_zeroed_pooled(ctx, hidden)?, 0i32),
        };
        let dy_buf = MetalBuffer::new_with_data(ctx, dy)?;
        let dx_buf = MetalBuffer::alloc_uninit_pooled(ctx, x.len())?;
        let rstd_buf = MetalBuffer::alloc_uninit_pooled(ctx, rows)?;

        let rows_u = rows as u32;
        let hidden_u = hidden as u32;
        let grid_size = ctx.occupancy_params().map_or_else(
            || row_kernel::derive_persistent_grid_fallback(rows_u),
            |p| {
                row_kernel::derive_persistent_grid(
                    p.gpu_core_count,
                    p.max_threadgroup_memory_bytes,
                    0,
                    rows_u,
                )
            },
        );

        ctx.dispatch_sync(|encoder| {
            encoder.setComputePipelineState(&self.rmsnorm_dx);
            // SAFETY: FFI 境界（`setBuffer_offset_atIndex`）。`x_buf`／
            // `w_buf`／`dy_buf`／`dx_buf`／`rstd_buf` は本 `dispatch_sync`
            // 呼び出しが完了するまで生存する（`layer_norm.rs::
            // encode_layer_norm_dispatch` と同じ契約）。
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(w_buf.raw()), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(dy_buf.raw()), 0, 2);
                encoder.setBuffer_offset_atIndex(Some(dx_buf.raw()), 0, 3);
                encoder.setBuffer_offset_atIndex(Some(rstd_buf.raw()), 0, 4);
            }
            // SAFETY: FFI 境界（`setBytes_length_atIndex`。即時複製契約。
            // `layer_norm.rs::encode_layer_norm_dispatch` と同型）。
            unsafe {
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&rows_u).cast(),
                    std::mem::size_of::<u32>(),
                    5,
                );
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&hidden_u).cast(),
                    std::mem::size_of::<u32>(),
                    6,
                );
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&eps).cast(),
                    std::mem::size_of::<f32>(),
                    7,
                );
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&has_weight).cast(),
                    std::mem::size_of::<i32>(),
                    8,
                );
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&grid_size).cast(),
                    std::mem::size_of::<u32>(),
                    9,
                );
            }
            let threads_per_tg = MTLSize {
                width: NORM_BACKWARD_DX_THREADGROUP_WIDTH,
                height: 1,
                depth: 1,
            };
            let threadgroups = MTLSize {
                width: grid_size as usize,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
        })?;

        let dw_buf = MetalBuffer::alloc_uninit_pooled(ctx, hidden)?;
        ctx.dispatch_sync(|encoder| {
            encode_reduce_dispatch(
                encoder,
                &self.rmsnorm_dw,
                &[&x_buf, &dy_buf, &rstd_buf],
                &dw_buf,
                rows_u,
                hidden_u,
            );
        })?;

        let dx = dx_buf.read_to_vec();
        let dw = w.map(|_| dw_buf.read_to_vec());
        Ok((dx, dw))
    }

    /// LayerNorm backward（`dx`・`dw`・`db`）を実行する。
    /// [`Self::run_rmsnorm_backward_f32`] と同じ 0 要素契約。
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_norm_backward_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        w: Option<&[f32]>,
        has_bias: bool,
        dy: &[f32],
        eps: f32,
        rows: usize,
        hidden: usize,
    ) -> Result<LayerNormBackwardOutput, MetalError> {
        row_kernel::validate_row_kernel_launch(
            rows,
            hidden,
            x.len(),
            w.map(|s| s.len()),
            Some(eps),
        )
        .map_err(map_validation_error)?;
        validate_dy_len(x.len(), dy.len())?;
        validate_hidden_exact_f32(hidden)?;

        if rows == 0 || hidden == 0 {
            let dw = w.map(|_| vec![0.0f32; hidden]);
            let db = has_bias.then(|| vec![0.0f32; hidden]);
            return Ok((Vec::new(), dw, db));
        }

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let (w_buf, has_weight) = match w {
            Some(w_slice) => (MetalBuffer::new_with_data(ctx, w_slice)?, 1i32),
            None => (MetalBuffer::alloc_zeroed_pooled(ctx, hidden)?, 0i32),
        };
        let dy_buf = MetalBuffer::new_with_data(ctx, dy)?;
        let dx_buf = MetalBuffer::alloc_uninit_pooled(ctx, x.len())?;
        // `mean`／`rstd` scratch は `f64` bit パターン（`ulong`。8 バイト
        // = `f32` 2 要素分）で書き出すため `rows * 2` 要素確保する
        // （`shaders/norm_backward.metal::layer_norm_bwd_dx_f32` の
        // `device ulong* mean_out`／`rstd_out` 宣言とバイト単位で一致）。
        let mean_buf = MetalBuffer::alloc_uninit_pooled(ctx, rows * 2)?;
        let rstd_buf = MetalBuffer::alloc_uninit_pooled(ctx, rows * 2)?;

        let rows_u = rows as u32;
        let hidden_u = hidden as u32;
        let grid_size = ctx.occupancy_params().map_or_else(
            || row_kernel::derive_persistent_grid_fallback(rows_u),
            |p| {
                row_kernel::derive_persistent_grid(
                    p.gpu_core_count,
                    p.max_threadgroup_memory_bytes,
                    0,
                    rows_u,
                )
            },
        );

        let to_err = |e: BufferArgError| MetalError::InvalidRowKernelShape {
            detail: e.to_string(),
        };
        fn at0(buf: &MetalBuffer) -> LnBuf<'_> {
            LnBuf { buf, offset: 0 }
        }
        let dx_args = check_layer_norm_bwd_dx_args(
            at0(&x_buf),
            at0(&w_buf),
            at0(&dy_buf),
            &dx_buf,
            &mean_buf,
            &rstd_buf,
            rows,
            hidden,
        )
        .map_err(to_err)?;
        ctx.dispatch_sync(|encoder| {
            encode_layer_norm_bwd_dx_dispatch(
                encoder,
                &self.layer_norm_dx,
                &dx_args,
                rows_u,
                hidden_u,
                eps,
                has_weight,
                grid_size,
            );
        })?;

        let dw_buf = MetalBuffer::alloc_uninit_pooled(ctx, hidden)?;
        let db_buf = MetalBuffer::alloc_uninit_pooled(ctx, hidden)?;
        let dwdb_args = check_layer_norm_bwd_dwdb_args(
            at0(&x_buf),
            at0(&dy_buf),
            &mean_buf,
            &rstd_buf,
            at0(&dw_buf),
            at0(&db_buf),
            rows,
            hidden,
        )
        .map_err(to_err)?;
        ctx.dispatch_sync(|encoder| {
            encode_layer_norm_bwd_dwdb_dispatch(
                encoder,
                &self.layer_norm_dwdb,
                &dwdb_args,
                rows_u,
                hidden_u,
            );
        })?;

        let dx = dx_buf.read_to_vec();
        let dw = w.map(|_| dw_buf.read_to_vec());
        let db = has_bias.then(|| db_buf.read_to_vec());
        Ok((dx, dw, db))
    }
}

/// 常駐チェーンの LayerNorm backward 1 回ぶんのバッファ結線（イシュー #4516）。
///
/// `ops.rs::layer_norm_backward_device_impl` が組み立てる。`dy` は行優先 `[rows, hidden]` の読み出し
/// 元（`RowMajor` の g の view、または `Transposed` を転置した作業バッファ）。`mean`／`rstd` は
/// f32 長 `rows * 2` のスクラッチ（カーネル側の宣言は `device ulong*`＝要素 8 バイト・`rows` 要素）。
/// `dwdb` は `Some((dw, db))` のとき dγ・dβ カーネルを起動する。カーネルは dw・db の**両方を無条件に
/// 書く**ので、不要な側は呼び出し側が scratch を渡す（`grad` へ誤書き込みしないため。A04）。
pub(crate) struct LnBwdResident<'a> {
    pub(crate) x: LnBuf<'a>,
    pub(crate) w: LnBuf<'a>,
    pub(crate) has_weight: bool,
    pub(crate) dy: LnBuf<'a>,
    pub(crate) dx: &'a MetalBuffer,
    pub(crate) mean: &'a MetalBuffer,
    pub(crate) rstd: &'a MetalBuffer,
    pub(crate) dwdb: Option<(LnBuf<'a>, LnBuf<'a>)>,
}

impl MetalNormBackward {
    /// [`Self::encode_layer_norm_backward_resident_tracked`] が最初の encode より前に行う検査だけを実行する
    /// （検査結果は捨てる）。呼び出し側（`ops.rs`）が、Transposed の転置 encode など**この入口の外にある
    /// encode より前**にも MT-3 の検査を済ませるために使う（監査 §10 A04。`Err` なら何も書かない）。
    pub(crate) fn precheck_layer_norm_backward_resident(
        &self,
        p: &LnBwdResident<'_>,
        eps: f32,
        rows: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        if hidden == 0 {
            return Ok(());
        }
        check_layer_norm_backward_resident(p, eps, rows, hidden).map(|_| ())
    }

    /// 常駐チェーンの LayerNorm backward 用の encode-only 入口（イシュー #4516・承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-9〔dx〕・MT-10〔dγ・dβ〕）。
    /// [`Self::run_layer_norm_backward_f32`] と**同じ 2 カーネル・同じスカラー**を、**待たず**に
    /// `ctx.encode` で積む（`ops.rs` からのみ呼ばれる）。
    ///
    /// - 検査: 2 起動ぶんの MT-3 検査（O1・O2・O3'・O6・O7）を**最初の encode より前に**すべて済ませる。
    ///   `rows == 0`（`hidden > 0`）では dx を積まず、dγ・dβ だけを `rows = 0` で起動する（各列が
    ///   `+0.0` を書く。ホスト・CPU 部品の「0 行の勾配は +0.0 で上書き」と同じ。読まれない
    ///   x／dy／mean／rstd は呼び出し側が 1 要素以上のダミーを渡し、numel 0 として結線する）
    /// - 生存前提（L1）: 各起動で使うバッファを `resources` へ漏れなく渡す。`mean`／`rstd` は 2 起動に
    ///   またがるので両方の `resources` に入れる（監査 MT-9 の条件）。L3: 両 encode へ `token` を渡す。
    ///   2 つの encode は同一エンコーダへ順に積まれ、dx が書いた mean／rstd を dγ・dβ が読む順序は
    ///   既存の常駐チェーン（im2col → GEMM）と同じシリアル dispatch の前提に依る
    /// - 境界: `rows`・`hidden` の上限は `layer_norm_device_model` が確定済みだが、ここでも独立に
    ///   再検査する（多層防御）
    pub(crate) fn encode_layer_norm_backward_resident_tracked(
        &self,
        ctx: &MetalContext,
        p: &LnBwdResident<'_>,
        eps: f32,
        rows: usize,
        hidden: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        if hidden == 0 {
            return Ok(());
        }
        let (dx_args, dwdb_args) = check_layer_norm_backward_resident(p, eps, rows, hidden)?;
        let rows_u = rows as u32;
        let hidden_u = hidden as u32;
        if let Some(args) = dx_args {
            let grid_size = ctx.occupancy_params().map_or_else(
                || row_kernel::derive_persistent_grid_fallback(rows_u),
                |o| {
                    row_kernel::derive_persistent_grid(
                        o.gpu_core_count,
                        o.max_threadgroup_memory_bytes,
                        0,
                        rows_u,
                    )
                },
            );
            ctx.encode(
                "layer_norm_bwd_dx_resident",
                &[
                    p.x.buf.raw(),
                    p.w.buf.raw(),
                    p.dy.buf.raw(),
                    p.dx.raw(),
                    p.mean.raw(),
                    p.rstd.raw(),
                ],
                Some(token),
                |encoder| {
                    encode_layer_norm_bwd_dx_dispatch(
                        encoder,
                        &self.layer_norm_dx,
                        &args,
                        rows_u,
                        hidden_u,
                        eps,
                        i32::from(p.has_weight),
                        grid_size,
                    );
                },
            )?;
        }
        if let Some((args, dw, db)) = dwdb_args {
            ctx.encode(
                "layer_norm_bwd_dwdb_resident",
                &[
                    p.x.buf.raw(),
                    p.dy.buf.raw(),
                    p.mean.raw(),
                    p.rstd.raw(),
                    dw.buf.raw(),
                    db.buf.raw(),
                ],
                Some(token),
                |encoder| {
                    encode_layer_norm_bwd_dwdb_dispatch(
                        encoder,
                        &self.layer_norm_dwdb,
                        &args,
                        rows_u,
                        hidden_u,
                    );
                },
            )?;
        }
        Ok(())
    }
}

/// 検査済みの dx 起動・dwdb 起動の結線（dwdb は `dw`・`db` の宛先も持つ）。
type DwdbChecked<'a> = (Vec<CheckedBufferArg<'a>>, LnBuf<'a>, LnBuf<'a>);

/// 常駐 backward の事前検査: 行カーネルの上限（`rows`・`hidden`・`numel`・`eps`・`hidden <= 2^24`）と、
/// 2 起動ぶんの MT-3 検査（O1・O2・O3'・O6・O7）。`rows == 0` では dx を検査しない（起動しない）。
/// `hidden == 0` は呼び出し側が先に除外する。
#[allow(clippy::type_complexity)] // dx と dwdb の検査結果の組。呼び出し側 2 か所だけが使う。
fn check_layer_norm_backward_resident<'a>(
    p: &LnBwdResident<'a>,
    eps: f32,
    rows: usize,
    hidden: usize,
) -> Result<(Option<Vec<CheckedBufferArg<'a>>>, Option<DwdbChecked<'a>>), MetalError> {
    let numel = rows
        .checked_mul(hidden)
        .ok_or(MetalError::DimProductOverflow)?;
    row_kernel::validate_row_kernel_launch(rows, hidden, numel, None, Some(eps))
        .map_err(map_validation_error)?;
    validate_hidden_exact_f32(hidden)?;
    let to_err = |e: BufferArgError| MetalError::InvalidRowKernelShape {
        detail: e.to_string(),
    };
    let dx_args = if rows > 0 {
        Some(
            check_layer_norm_bwd_dx_args(p.x, p.w, p.dy, p.dx, p.mean, p.rstd, rows, hidden)
                .map_err(to_err)?,
        )
    } else {
        None
    };
    let dwdb_args = match p.dwdb {
        Some((dw, db)) => Some((
            check_layer_norm_bwd_dwdb_args(p.x, p.dy, p.mean, p.rstd, dw, db, rows, hidden)
                .map_err(to_err)?,
            dw,
            db,
        )),
        None => None,
    };
    Ok((dx_args, dwdb_args))
}

/// `layer_norm_bwd_dx_f32` のバッファ結線 6 本（index 0〜5）を MT-3 で検査する。x・dy は `numel`・
/// w は `hidden` の読み出し、dx は `numel`（offset 0）、mean／rstd は `rows` 要素（`ulong`＝8 バイト）の
/// 書き込み。
#[allow(clippy::too_many_arguments)] // カーネルの引数 6 本＋形状 2 つ。
fn check_layer_norm_bwd_dx_args<'a>(
    x: LnBuf<'a>,
    w: LnBuf<'a>,
    dy: LnBuf<'a>,
    dx: &'a MetalBuffer,
    mean: &'a MetalBuffer,
    rstd: &'a MetalBuffer,
    rows: usize,
    hidden: usize,
) -> Result<Vec<CheckedBufferArg<'a>>, BufferArgError> {
    let numel = rows
        .checked_mul(hidden)
        .ok_or(BufferArgError::Overflow { index: 0 })?;
    let read = |v: LnBuf<'a>, n: usize, index: usize| BufferArg {
        buf: v.buf,
        offset_elems: v.offset,
        numel: n,
        elem_size: 4,
        writable: false,
        index,
    };
    let write = |buf: &'a MetalBuffer, n: usize, elem_size: usize, index: usize| BufferArg {
        buf,
        offset_elems: 0,
        numel: n,
        elem_size,
        writable: true,
        index,
    };
    encoder_args::check_buffer_args(&[
        read(x, numel, 0),
        read(w, hidden, 1),
        read(dy, numel, 2),
        write(dx, numel, 4, 3),
        write(mean, rows, 8, 4),
        write(rstd, rows, 8, 5),
    ])
}

/// `layer_norm_bwd_dwdb_f32` のバッファ結線 6 本（index 0〜5）を MT-3 で検査する。x・dy は `numel`、
/// mean／rstd は `rows` 要素（`ulong`）の読み出し、dw・db は `hidden` の書き込み（`grad` 内の別 offset
/// になりうるので O6 の重なり検査が効く）。
#[allow(clippy::too_many_arguments)] // カーネルの引数 6 本＋形状 2 つ。
fn check_layer_norm_bwd_dwdb_args<'a>(
    x: LnBuf<'a>,
    dy: LnBuf<'a>,
    mean: &'a MetalBuffer,
    rstd: &'a MetalBuffer,
    dw: LnBuf<'a>,
    db: LnBuf<'a>,
    rows: usize,
    hidden: usize,
) -> Result<Vec<CheckedBufferArg<'a>>, BufferArgError> {
    let numel = rows
        .checked_mul(hidden)
        .ok_or(BufferArgError::Overflow { index: 0 })?;
    let read = |v: LnBuf<'a>, n: usize, elem_size: usize, index: usize| BufferArg {
        buf: v.buf,
        offset_elems: v.offset,
        numel: n,
        elem_size,
        writable: false,
        index,
    };
    let write = |v: LnBuf<'a>, index: usize| BufferArg {
        buf: v.buf,
        offset_elems: v.offset,
        numel: hidden,
        elem_size: 4,
        writable: true,
        index,
    };
    encoder_args::check_buffer_args(&[
        read(x, numel, 4, 0),
        read(dy, numel, 4, 1),
        read(
            LnBuf {
                buf: mean,
                offset: 0,
            },
            rows,
            8,
            2,
        ),
        read(
            LnBuf {
                buf: rstd,
                offset: 0,
            },
            rows,
            8,
            3,
        ),
        write(dw, 4),
        write(db, 5),
    ])
}

/// `layer_norm_bwd_dx_f32` のパイプライン設定・バッファ結線（index 0〜5。MT-3 の検査済み引数）・
/// スカラー引数（index 6〜10）・ディスパッチ。ホスト経路（`dispatch_sync` 内）と常駐経路
/// （`ctx.encode` 内）が共有する。
#[allow(clippy::too_many_arguments)] // カーネル引数をそのまま受ける。
fn encode_layer_norm_bwd_dx_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    args: &[CheckedBufferArg<'_>],
    rows: u32,
    hidden: u32,
    eps: f32,
    has_weight: i32,
    grid_size: u32,
) {
    encoder.setComputePipelineState(pipeline);
    // バッファ結線は MT-3 の検査済み引数のみ（インラインの `setBuffer_offset_atIndex` は持たない。
    // 監査記録 §12 条件 2。MT-9）。
    for arg in args {
        encoder_args::set_buffer_arg_at(encoder, arg);
    }
    // SAFETY: FFI 境界（`setBytes_length_atIndex`。即時複製契約）。各ローカル変数は本呼び出し中生存し、
    // 型・バイト数は `shaders/norm_backward.metal::layer_norm_bwd_dx_f32` の `constant uint&`／
    // `constant float&`／`constant int&` 宣言（index 6〜10）と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&rows).cast(),
            std::mem::size_of::<u32>(),
            6,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&hidden).cast(),
            std::mem::size_of::<u32>(),
            7,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&eps).cast(),
            std::mem::size_of::<f32>(),
            8,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&has_weight).cast(),
            std::mem::size_of::<i32>(),
            9,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&grid_size).cast(),
            std::mem::size_of::<u32>(),
            10,
        );
    }
    let threads_per_tg = MTLSize {
        width: NORM_BACKWARD_DX_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: grid_size as usize,
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `layer_norm_bwd_dwdb_f32` のパイプライン設定・バッファ結線（index 0〜5。MT-3 の検査済み引数）・
/// スカラー引数（index 6〜7）・ディスパッチ（1 スレッド = 1 列）。ホスト経路と常駐経路が共有する。
fn encode_layer_norm_bwd_dwdb_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    args: &[CheckedBufferArg<'_>],
    rows: u32,
    hidden: u32,
) {
    encoder.setComputePipelineState(pipeline);
    // バッファ結線は MT-3 の検査済み引数のみ（監査記録 §12 条件 2。MT-10。dw・db が `grad` 内の別 offset
    // になる場合の重なりは O6 が最初の encode より前に検査済み）。
    for arg in args {
        encoder_args::set_buffer_arg_at(encoder, arg);
    }
    // SAFETY: FFI 境界（`setBytes_length_atIndex`。即時複製契約）。型・バイト数は
    // `layer_norm_bwd_dwdb_f32` の `constant uint&` 宣言（index 6〜7）と一致させている。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&rows).cast(),
            std::mem::size_of::<u32>(),
            6,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&hidden).cast(),
            std::mem::size_of::<u32>(),
            7,
        );
    }
    let threads_per_tg = MTLSize {
        width: NORM_BACKWARD_REDUCE_TG,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (hidden as usize).div_ceil(NORM_BACKWARD_REDUCE_TG),
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// RMSNorm dw カーネル（`rmsnorm_bwd_dw_f32`）のパイプライン設定・
/// バッファ結線（index 0〜2 は `inputs`・index 3 は `out`）・スカラー
/// 引数（index 4〜5）・ディスパッチ（1 スレッド = 1 列。
/// `gemm.rs::encode_bias_grad_reduce_dispatch` の `REDUCE_TG` 方式と同型）。
fn encode_reduce_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    inputs: &[&MetalBuffer],
    out: &MetalBuffer,
    rows: u32,
    hidden: u32,
) {
    encoder.setComputePipelineState(pipeline);
    // SAFETY: FFI 境界（`setBuffer_offset_atIndex`）。`inputs`／`out` は
    // 呼び出し元の `dispatch_sync` クロージャが完了するまで生存する。
    unsafe {
        for (i, buf) in inputs.iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(buf.raw()), 0, i);
        }
        encoder.setBuffer_offset_atIndex(Some(out.raw()), 0, inputs.len());
    }
    // SAFETY: FFI 境界（`setBytes_length_atIndex`。即時複製契約）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&rows).cast(),
            std::mem::size_of::<u32>(),
            inputs.len() + 1,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&hidden).cast(),
            std::mem::size_of::<u32>(),
            inputs.len() + 2,
        );
    }
    let threads_per_tg = MTLSize {
        width: NORM_BACKWARD_REDUCE_TG,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (hidden as usize).div_ceil(NORM_BACKWARD_REDUCE_TG),
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_hidden_exact_f32_accepts_boundary() {
        assert!(validate_hidden_exact_f32(NORM_BACKWARD_MAX_HIDDEN_EXACT_F32).is_ok());
        assert!(validate_hidden_exact_f32(1).is_ok());
        assert!(validate_hidden_exact_f32(0).is_ok());
    }

    #[test]
    fn validate_hidden_exact_f32_rejects_above_boundary() {
        let err = validate_hidden_exact_f32(NORM_BACKWARD_MAX_HIDDEN_EXACT_F32 + 1)
            .expect_err("hidden = 2^24 + 1 must be rejected");
        assert!(matches!(err, MetalError::InvalidRowKernelShape { .. }));
    }

    #[test]
    fn validate_dy_len_rejects_mismatch() {
        let err = validate_dy_len(10, 9).expect_err("mismatched dy length must be rejected");
        assert!(matches!(err, MetalError::InvalidRowKernelShape { .. }));
        assert!(validate_dy_len(10, 10).is_ok());
    }
}
