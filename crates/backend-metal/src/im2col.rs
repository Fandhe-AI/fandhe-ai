//! Conv2d の im2col／col2im 起動 API（イシュー #1768・親 #1644・設計 `docs/conv-ops-design.md`）。
//!
//! `constant_pad.rs::MetalConstantPad` 等と同じ構成: [`MetalIm2col::new`] が `shaders/im2col.metal`
//! （`im2col_f32`／`col2im_f32`）を実行時コンパイルしてパイプラインを保持し、
//! [`MetalIm2col::run_im2col_f32`]／[`MetalIm2col::run_col2im_f32`] がバッファ確保・ディスパッチ・
//! readback を内部で完結する。`ops.rs::MetalBackendOps::im2col`／`col2im` から呼ばれる。
//!
//! shape 検証（`.claude/rules/security.md` A08 と同じ二重検査）: 呼び出し元 `ops.rs` が
//! [`fandhe_ai_tensor_core::im2col_out_shape`] で `input.shape()`／`params`（`im2col`）または
//! `d_col.shape()`／`input_shape`／`params`（`col2im`）を再検査してから委譲するが、`pub` な起動 API を直接
//! 呼ぶ経路でも安全なよう、本モジュール自身も [`crate::im2col_model::derive_im2col_dims`] で形状を
//! 再検証し、ホストスライスの実長も検査する（短いスライスは GPU 側の範囲外読み出しになるため）。
//!
//! 数値契約（[`shaders/im2col.metal`](../shaders/im2col.metal) 冒頭参照）: `im2col_f32` は純粋コピーで
//! CPU 参照と bit 完全一致。`col2im_f32` は binary64 ソフトウェアエミュレーションアキュムレータへの
//! 逐次加算で CPU `f64` 逐次和と bit 完全一致。

use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::{Conv2dParams, DispatchFailureCell};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::encoder_args::{self, BufferArg};
use crate::error::MetalError;
use crate::im2col_model::{self, Im2colDims, Im2colIndexWidth, Im2colKind};
use crate::pipeline::{self, MtlPipeline};

/// `shaders/im2col.metal` のソース。
const IM2COL_MSL_SRC: &str = include_str!("shaders/im2col.metal");

/// 1 スレッドグループあたりのスレッド数（`scan.rs::
/// SCAN_THREADGROUP_WIDTH` と同じ値・同じ判断根拠）。
const IM2COL_THREADGROUP_WIDTH: usize = 256;

/// [`Im2colDims`] のバイト数を検証する場所を 1 箇所に集約するための
/// `size_of` 定数。
const IM2COL_DIMS_SIZE: usize = std::mem::size_of::<Im2colDims>();

/// [`crate::im2col_model::Im2colPrepareError`] を [`MetalError`] へ
/// 変換する（[`MetalIm2col::run_im2col_f32`]／[`MetalIm2col::
/// run_col2im_f32`] 共通。`SizeLimitExceeded` と `InvalidShape` の
/// 区別を保ったまま伝播させる——呼び出し元 `ops.rs::map_im2col_error`
/// がこの区別を使って `Unsupported`（ホストフォールバック）／
/// `ShapeMismatch` を振り分ける。`.claude/rules/security.md` A08）。
/// `shape` の要素数を overflow 検査つきで計算する（`gemm.rs` の `MetalError::DimProductOverflow`
/// 各所と同じ設計判断）。形状検証〈`derive_im2col_dims`〉より前に実行するため、`usize` 素の
/// `iter().product()`（overflow チェック有効時は panic・無効時は折り返して誤って `Ok(0)`）ではなく
/// `checked_mul` を使う（`.claude/rules/coding-rust.md` の本番経路 panic 禁止・型付きエラー契約）。
fn checked_numel(shape: &[usize]) -> Result<usize, MetalError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(MetalError::DimProductOverflow)
}

fn map_prepare_error(err: im2col_model::Im2colPrepareError) -> MetalError {
    match err {
        im2col_model::Im2colPrepareError::SizeLimitExceeded { .. } => {
            MetalError::Im2colSizeLimitExceeded {
                detail: err.to_string(),
            }
        }
        im2col_model::Im2colPrepareError::InvalidShape { .. } => MetalError::InvalidIm2colShape {
            detail: err.to_string(),
        },
    }
}

/// im2col／col2im（各 64bit・32bit 添字の計 4 入口）のコンパイル済みパイプラインを保持する
/// ハンドル。
pub struct MetalIm2col {
    im2col_f32: objc2::rc::Retained<MtlPipeline>,
    col2im_f32: objc2::rc::Retained<MtlPipeline>,
    im2col_f32_i32: objc2::rc::Retained<MtlPipeline>,
    col2im_f32_i32: objc2::rc::Retained<MtlPipeline>,
    im2col_kmajor_f32_i32: objc2::rc::Retained<MtlPipeline>,
    col2im_kmajor_f32_i32: objc2::rc::Retained<MtlPipeline>,
    cols_to_nchw: objc2::rc::Retained<MtlPipeline>,
    nchw_to_cols: objc2::rc::Retained<MtlPipeline>,
}

/// 並べ替えカーネルのスレッドグループ形状（x = 列方向・y = 行方向）。
const REORDER_TG_X: usize = 64;
const REORDER_TG_Y: usize = 4;

/// 並べ替えカーネルの形（`conv_forward_model::ConvSimdgroupGeometry` の値。`u32` に収まる検査済み）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvReorderShape {
    pub(crate) n_batch: usize,
    pub(crate) cout: usize,
    pub(crate) p: usize,
    pub(crate) col_ld: usize,
}

impl ConvReorderShape {
    fn args(&self) -> Result<[u32; 4], MetalError> {
        let to = |v: usize| u32::try_from(v).map_err(|_| MetalError::DimProductOverflow);
        Ok([
            to(self.n_batch)?,
            to(self.cout)?,
            to(self.p)?,
            to(self.col_ld)?,
        ])
    }

    fn valid_cols(&self) -> Result<usize, MetalError> {
        self.n_batch
            .checked_mul(self.p)
            .ok_or(MetalError::DimProductOverflow)
    }
}

fn reorder_grid(x_extent: usize, rows: usize, layers: usize) -> (MTLSize, MTLSize) {
    (
        MTLSize {
            width: x_extent.div_ceil(REORDER_TG_X),
            height: rows.div_ceil(REORDER_TG_Y),
            depth: layers,
        },
        MTLSize {
            width: REORDER_TG_X,
            height: REORDER_TG_Y,
            depth: 1,
        },
    )
}

impl MetalIm2col {
    /// `ctx` のデバイス上で 2 カーネルを実行時コンパイルしパイプライン
    /// を構築する（`scan.rs::MetalScan::new` と同一手順）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(IM2COL_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;

        let im2col_f32 = pipeline::make_pipeline(ctx.device(), &library, "im2col_f32")?;
        let col2im_f32 = pipeline::make_pipeline(ctx.device(), &library, "col2im_f32")?;

        let im2col_f32_i32 = pipeline::make_pipeline(ctx.device(), &library, "im2col_f32_i32")?;
        let col2im_f32_i32 = pipeline::make_pipeline(ctx.device(), &library, "col2im_f32_i32")?;

        let im2col_kmajor_f32_i32 =
            pipeline::make_pipeline(ctx.device(), &library, "im2col_kmajor_f32_i32")?;
        let col2im_kmajor_f32_i32 =
            pipeline::make_pipeline(ctx.device(), &library, "col2im_kmajor_f32_i32")?;
        let cols_to_nchw =
            pipeline::make_pipeline(ctx.device(), &library, "conv_cols_to_nchw_f32")?;
        let nchw_to_cols =
            pipeline::make_pipeline(ctx.device(), &library, "conv_nchw_to_cols_f32")?;

        Ok(Self {
            im2col_f32,
            col2im_f32,
            im2col_f32_i32,
            col2im_f32_i32,
            im2col_kmajor_f32_i32,
            col2im_kmajor_f32_i32,
            cols_to_nchw,
            nchw_to_cols,
        })
    }

    fn im2col_pipeline(&self, width: Im2colIndexWidth) -> &MtlPipeline {
        match width {
            Im2colIndexWidth::I32 => &self.im2col_f32_i32,
            Im2colIndexWidth::I64 => &self.im2col_f32,
        }
    }

    fn col2im_pipeline(&self, width: Im2colIndexWidth) -> &MtlPipeline {
        match width {
            Im2colIndexWidth::I32 => &self.col2im_f32_i32,
            Im2colIndexWidth::I64 => &self.col2im_f32,
        }
    }

    /// Conv2d の im2col（`shaders/im2col.metal` 冒頭コメント参照）。
    /// `in_shape: [N, Cin, H, W]`・`out_shape: [N, G, K_g, P]`
    /// （呼び出し元 `ops.rs` が `im2col_out_shape` で検査・確定済み。
    /// モジュール doc「shape 検証の責務分担」参照）。
    ///
    /// `out_shape` の要素数が 0 の場合、それは `in_shape` のいずれかの
    /// 軸が 0（`N`／`Cin`。空間軸 `H`／`W` は `im2col_out_shape` が
    /// 事前に拒否する契約）であることに起因し `input` を読む必要が
    /// 一切ないため、空 `Vec` を早期に返す（`MetalBuffer` は 0 バイト
    /// 確保を拒否するため、確保・ディスパッチに入る前に返す。
    /// `scan.rs::run_scan` の空出力早期リターンと同じ理由）。
    pub fn run_im2col_f32(
        &self,
        ctx: &MetalContext,
        input: &[f32],
        in_shape: &[usize],
        out_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Vec<f32>, MetalError> {
        self.run_im2col_f32_with_width(ctx, input, in_shape, out_shape, params, None)
    }

    /// [`Self::run_im2col_f32`] の添字幅を指定できる版。`None` は自動選択。
    /// `Some(I64)` は 64bit 強制。`Some(I32)` は自動選択と同じで、収まらない形は 64bit へ戻す（fail-closed）。
    pub(crate) fn run_im2col_f32_with_width(
        &self,
        ctx: &MetalContext,
        input: &[f32],
        in_shape: &[usize],
        out_shape: &[usize],
        params: &Conv2dParams,
        width: Option<Im2colIndexWidth>,
    ) -> Result<Vec<f32>, MetalError> {
        let numel_out: usize = checked_numel(out_shape)?;
        if numel_out == 0 {
            return Ok(Vec::new());
        }
        let numel_in: usize = checked_numel(in_shape)?;
        if input.len() != numel_in {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "im2col: input.len()={} does not match in numel={numel_in}",
                    input.len()
                ),
            });
        }

        let dims = im2col_model::derive_im2col_dims(in_shape, out_shape, params, numel_out)
            .map_err(map_prepare_error)?;

        let width = im2col_model::select_im2col_index_width(
            &dims,
            Im2colKind::Im2col,
            numel_in,
            numel_out,
            width == Some(Im2colIndexWidth::I64),
        );
        let input_buf = MetalBuffer::new_with_data(ctx, input)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel_out)?;

        ctx.dispatch_sync(|encoder| {
            encode_im2col_dispatch(
                encoder,
                self.im2col_pipeline(width),
                &input_buf,
                &out_buf,
                &dims,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 常駐チェーンの Conv2d forward 用の encode-only 入口（イシュー #4513・承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4）。
    /// [`Self::run_im2col_f32`] と同じカーネルを、待たずに `ctx.encode` でバッチへ積む
    /// （`ops.rs::conv2d_forward_device_impl` からのみ呼ばれる）。`input` は常駐の入力バッファ
    /// （offset 0・論理長が `dims` の入力要素数と等しいこと）、`out` は col のスクラッチ
    /// （`dims.numel` 以上の長さ）。
    ///
    /// - 生存前提（L1）: `input`・`out` を `ctx.encode` の `resources` へ渡し、GPU 完了
    ///   （`synchronize`）まで `Batch::in_flight` が retain する。`out` を呼び出し元が先に drop
    ///   しても（プール返却は `PooledMetalHandle::drop` が `ctx.defer_pool_return` で繰り延べる）GPU 完了前に再利用されない
    /// - 失敗登録（L3）: `token` は `encode` と同一ロック区間で登録される
    /// - 前提: `dims` は `derive_im2col_dims` が返す整合した値。添字幅は `dims` と `input`／`out` の
    ///   要素数（`out` は `dims.numel` 個ぶんを論理長とみなす）が整合し 32bit に収まるときだけ 32bit、
    ///   それ以外は 64bit（`Err` にはしない）
    /// - 添字幅の選択は範囲外アクセスの防止ではない。防止はバッファ長の検査と、`derive_im2col_dims` が
    ///   返す整合した `dims` という前提が担う。`dims` が整合しないときは 64bit で進め、`Err` にはしない
    /// - 境界: `dims.numel == 0` は何も積まず `Ok`。`dims` の導出元
    ///   （`conv_forward_model::plan_conv2d_forward_device`）に加え、ここでも `input`／`out` の長さを
    ///   独立に検査する（多層防御。カーネル側の `gid >= numel` ガードは維持）
    /// - 連結バッファの view は受けない（#4564）: `input` は offset 0・論理長 == 入力要素数を厳密に
    ///   要求し、view やより長いバッファは常に `Err`。結線は offset 0 固定（MT-4。区分 (ii) では変えない）。
    ///   呼び出し元の計画（`conv_forward_model::plan_conv2d_forward_device`・`conv_backward_model`・
    ///   `layer_norm_device_model`）が最初の encode より前に同じ条件で拒否するため、ここでの `Err` は
    ///   多層防御であり、検査を `>=` へ緩めても view は通らず防御が弱まるだけなので緩めない
    pub(crate) fn encode_im2col_resident_tracked(
        &self,
        ctx: &MetalContext,
        input: &MetalBuffer,
        out: &MetalBuffer,
        dims: &Im2colDims,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let in_numel = [dims.n_batch, dims.cin, dims.h_in, dims.w_in]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize))
            .ok_or(MetalError::DimProductOverflow)?;
        if input.len() != in_numel {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "im2col(resident): input.len()={} does not match in numel={in_numel}",
                    input.len()
                ),
            });
        }
        if out.len() < dims.numel as usize {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "im2col(resident): out.len()={} is smaller than col numel={}",
                    out.len(),
                    dims.numel
                ),
            });
        }
        if dims.numel == 0 {
            return Ok(());
        }
        let width = im2col_model::select_im2col_index_width(
            dims,
            Im2colKind::Im2col,
            in_numel,
            dims.numel as usize,
            false,
        );
        let pipeline = self.im2col_pipeline(width);
        ctx.encode(
            "im2col_resident",
            &[input.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_im2col_dispatch(encoder, pipeline, input, out, dims);
            },
        )
    }

    /// 常駐チェーンの Conv2d backward（dX）用の encode-only 入口（イシュー #4514・承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-5）。[`Self::run_col2im_f32`] と同じ
    /// `col2im_f32` を、**待たず**に `ctx.encode` でバッチへ積む（`ops.rs::conv2d_backward_input_device_impl`
    /// からのみ呼ばれる）。`d_col` は dX 用 GEMM の出力 `[N, G, K_g, P]`、`out` は dX（`dims.numel` 個ちょうど）。
    ///
    /// - 生存前提（L1）: `d_col`・`out` を `ctx.encode` の `resources` へ渡し、GPU 完了（`synchronize`）まで
    ///   `Batch::in_flight` が retain する（スクラッチのプール返却は `ctx.defer_pool_return` で繰り延べ）
    /// - 失敗登録（L3）: `token` は `encode` と同一ロック区間で登録される
    /// - 前提: `dims` は `derive_im2col_dims` が返す整合した値。添字幅は `dims` と `d_col`（`dims` から導いた
    ///   col 要素数ぶんを論理長とみなす）・`out` の要素数が整合し 32bit に収まるときだけ 32bit、それ以外は
    ///   64bit（`Err` にはしない）
    /// - 添字幅の選択は範囲外アクセスの防止ではない。防止はバッファ長の検査と、`derive_im2col_dims` が
    ///   返す整合した `dims` という前提が担う。`dims` が整合しないときは 64bit で進め、`Err` にはしない
    /// - 境界: `dims.numel == 0` は何も積まず `Ok`。`d_col`・`out` の長さを `dims` から独立に検査する
    ///   （多層防御。カーネル側の `gid >= numel` ガードは維持）
    pub(crate) fn encode_col2im_resident_tracked(
        &self,
        ctx: &MetalContext,
        d_col: &MetalBuffer,
        out: &MetalBuffer,
        dims: &Im2colDims,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let col_numel = [dims.n_batch, dims.groups, dims.k_g, dims.p]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize))
            .ok_or(MetalError::DimProductOverflow)?;
        if d_col.len() < col_numel {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "col2im(resident): d_col.len()={} is smaller than col numel={col_numel}",
                    d_col.len()
                ),
            });
        }
        if out.len() != dims.numel as usize {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "col2im(resident): out.len()={} does not match in numel={}",
                    out.len(),
                    dims.numel
                ),
            });
        }
        if dims.numel == 0 {
            return Ok(());
        }
        let width = im2col_model::select_im2col_index_width(
            dims,
            Im2colKind::Col2im,
            dims.numel as usize,
            col_numel,
            false,
        );
        let pipeline = self.col2im_pipeline(width);
        ctx.encode(
            "col2im_resident",
            &[d_col.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_col2im_dispatch(encoder, pipeline, d_col, out, dims);
            },
        )
    }

    /// 統合 GEMM 経路の k-major im2col。`out` は `[K_g, col_ld]`（`dims.numel` 個を全要素書く。pad 列は 0）。
    /// - 前提: `dims` は `ConvFwdSimdgroupPlan::dims`（`numel = K_g * col_ld`・groups 1）。`input` は
    ///   offset 0・論理長 == 入力要素数
    /// - 検査: 長さと `kmajor_index_fits_i32` を再検査し、外れたら `Err`（`int` 専用カーネルを守る）
    /// - `col_ld` は MT-2 で index 3 へ先に結線し、既存の dispatch 関数へ k-major のパイプラインを渡す
    pub(crate) fn encode_im2col_kmajor_tracked(
        &self,
        ctx: &MetalContext,
        input: &MetalBuffer,
        out: &MetalBuffer,
        dims: &Im2colDims,
        col_ld: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let in_numel = [dims.n_batch, dims.cin, dims.h_in, dims.w_in]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d as usize))
            .ok_or(MetalError::DimProductOverflow)?;
        if input.len() != in_numel
            || out.len() < dims.numel as usize
            || !im2col_model::kmajor_index_fits_i32(dims, Im2colKind::Im2col, in_numel, col_ld)
        {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "im2col(kmajor): input.len()={} out.len()={} numel={} col_ld={col_ld} are inconsistent",
                    input.len(),
                    out.len(),
                    dims.numel
                ),
            });
        }
        let col_ld_u32 = u32::try_from(col_ld).map_err(|_| MetalError::DimProductOverflow)?;
        ctx.encode(
            "conv_fwd_kmajor_im2col",
            &[input.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder_args::set_u32_arg(encoder, col_ld_u32, 3);
                encode_im2col_dispatch(encoder, &self.im2col_kmajor_f32_i32, input, out, dims);
            },
        )
    }

    /// 統合 GEMM 経路の k-major col2im。`d_col` は `[K_g, col_ld]`、`out` は dX（`dims.numel` ちょうど）。
    /// 契約は [`Self::encode_im2col_kmajor_tracked`] と同型。soft-f64 の蓄積と (kh, kw) 昇順は不変。
    pub(crate) fn encode_col2im_kmajor_tracked(
        &self,
        ctx: &MetalContext,
        d_col: &MetalBuffer,
        out: &MetalBuffer,
        dims: &Im2colDims,
        col_ld: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let in_numel = dims.numel as usize;
        let col_numel = (dims.k_g as usize)
            .checked_mul(col_ld)
            .ok_or(MetalError::DimProductOverflow)?;
        if d_col.len() < col_numel
            || out.len() != in_numel
            || !im2col_model::kmajor_index_fits_i32(dims, Im2colKind::Col2im, in_numel, col_ld)
        {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "col2im(kmajor): d_col.len()={} out.len()={} numel={} col_ld={col_ld} are inconsistent",
                    d_col.len(),
                    out.len(),
                    dims.numel
                ),
            });
        }
        let col_ld_u32 = u32::try_from(col_ld).map_err(|_| MetalError::DimProductOverflow)?;
        ctx.encode(
            "conv_dx_kmajor_col2im",
            &[d_col.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder_args::set_u32_arg(encoder, col_ld_u32, 3);
                encode_col2im_dispatch(encoder, &self.col2im_kmajor_f32_i32, d_col, out, dims);
            },
        )
    }

    /// fwd の GEMM 出力 `cols`（`[Cout, col_ld]`）を `out`（`[N, Cout, P]`）へ並べ替え、bias と ReLU を適用する。
    /// - 前提: `cols.len() >= Cout * col_ld`・`out.len() >= N * Cout * P`・`bias` は `(buffer, 要素 offset)`
    ///   で `Cout` 要素ぶんの範囲（MT-3 が最初の encode より前に検査する）
    /// - 書き込み: `out` の `[0, N * Cout * P)` を全要素書く
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_conv_cols_to_nchw_tracked(
        &self,
        ctx: &MetalContext,
        cols: &MetalBuffer,
        out: &MetalBuffer,
        bias: Option<(&MetalBuffer, usize)>,
        shape: ConvReorderShape,
        act_relu: bool,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let [n_batch, cout, p, col_ld] = shape.args()?;
        let nchw = shape
            .valid_cols()?
            .checked_mul(shape.cout)
            .ok_or(MetalError::DimProductOverflow)?;
        let cols_numel = shape
            .cout
            .checked_mul(shape.col_ld)
            .ok_or(MetalError::DimProductOverflow)?;
        let mut specs = vec![
            BufferArg {
                buf: cols,
                offset_elems: 0,
                numel: cols_numel,
                elem_size: 4,
                writable: false,
                index: 0,
            },
            BufferArg {
                buf: out,
                offset_elems: 0,
                numel: nchw,
                elem_size: 4,
                writable: true,
                index: 1,
            },
        ];
        let mut resources = vec![cols.raw(), out.raw()];
        if let Some((b, off)) = bias {
            specs.push(BufferArg {
                buf: b,
                offset_elems: off,
                numel: shape.cout,
                elem_size: 4,
                writable: false,
                index: 2,
            });
            resources.push(b.raw());
        }
        let checked = encoder_args::check_buffer_args(&specs).map_err(|e| {
            MetalError::InvalidIm2colShape {
                detail: format!("conv_cols_to_nchw: {e}"),
            }
        })?;
        let has_bias = u32::from(bias.is_some());
        let (groups, tg) = reorder_grid(shape.p, shape.cout, shape.n_batch);
        ctx.encode(
            "conv_fwd_cols_to_nchw",
            &resources,
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.cols_to_nchw);
                for arg in &checked {
                    encoder_args::set_buffer_arg_at(encoder, arg);
                }
                if bias.is_none() {
                    // bias なしでも index 2 を埋める（読まない。`has_bias == 0`）。
                    encoder_args::set_buffer_arg(encoder, cols.raw(), 2);
                }
                encoder_args::set_u32_args(
                    encoder,
                    &[n_batch, cout, p, col_ld, has_bias, u32::from(act_relu)],
                    3,
                );
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
            },
        )
    }

    /// dX の g（`[N, Cout, P]`。`g_offset` 付き view）を `cols`（`[Cout, col_ld]`）へ並べ替える。
    /// - 書き込み: `cols` の `[0, Cout * col_ld)` を pad 列（0）を含めて全要素書く
    pub(crate) fn encode_conv_nchw_to_cols_tracked(
        &self,
        ctx: &MetalContext,
        g: &MetalBuffer,
        g_offset: usize,
        cols: &MetalBuffer,
        shape: ConvReorderShape,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let [n_batch, cout, p, col_ld] = shape.args()?;
        let valid = shape.valid_cols()?;
        let g_numel = valid
            .checked_mul(shape.cout)
            .ok_or(MetalError::DimProductOverflow)?;
        let cols_numel = shape
            .cout
            .checked_mul(shape.col_ld)
            .ok_or(MetalError::DimProductOverflow)?;
        let checked = encoder_args::check_buffer_args(&[
            BufferArg {
                buf: g,
                offset_elems: g_offset,
                numel: g_numel,
                elem_size: 4,
                writable: false,
                index: 0,
            },
            BufferArg {
                buf: cols,
                offset_elems: 0,
                numel: cols_numel,
                elem_size: 4,
                writable: true,
                index: 1,
            },
        ])
        .map_err(|e| MetalError::InvalidIm2colShape {
            detail: format!("conv_nchw_to_cols: {e}"),
        })?;
        let pad_cols = shape.col_ld - valid;
        // z の最後の層（`n_batch`）が pad 列の 0 書き込みを担う。
        let (groups, tg) = reorder_grid(shape.p.max(pad_cols), shape.cout, shape.n_batch + 1);
        ctx.encode(
            "conv_dx_nchw_to_cols",
            &[g.raw(), cols.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.nchw_to_cols);
                for arg in &checked {
                    encoder_args::set_buffer_arg_at(encoder, arg);
                }
                encoder_args::set_u32_args(encoder, &[n_batch, cout, p, col_ld], 2);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
            },
        )
    }

    /// Conv2d の col2im（[`Self::run_im2col_f32`] の随伴。
    /// `shaders/im2col.metal` 冒頭コメント参照）。`d_col: [N, G, K_g,
    /// P]`・`input_shape: [N, Cin, H, W]`（呼び出し元 `ops.rs` が
    /// `d_col.shape()` との完全一致を再検査済み）。
    ///
    /// `input_shape` の要素数が 0 の場合、空 `Vec` を早期に返す
    /// （`d_col` を読む必要が一切ない。[`Self::run_im2col_f32`] と同じ
    /// 早期リターン契約）。
    pub fn run_col2im_f32(
        &self,
        ctx: &MetalContext,
        d_col: &[f32],
        col_shape: &[usize],
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Vec<f32>, MetalError> {
        self.run_col2im_f32_with_width(ctx, d_col, col_shape, input_shape, params, None)
    }

    /// [`Self::run_col2im_f32`] の添字幅を指定できる版（[`Self::run_im2col_f32_with_width`] と同じ契約）。
    pub(crate) fn run_col2im_f32_with_width(
        &self,
        ctx: &MetalContext,
        d_col: &[f32],
        col_shape: &[usize],
        input_shape: &[usize],
        params: &Conv2dParams,
        width: Option<Im2colIndexWidth>,
    ) -> Result<Vec<f32>, MetalError> {
        let numel_out: usize = checked_numel(input_shape)?;
        if numel_out == 0 {
            return Ok(Vec::new());
        }
        let numel_col: usize = checked_numel(col_shape)?;
        if d_col.len() != numel_col {
            return Err(MetalError::InvalidIm2colShape {
                detail: format!(
                    "col2im: d_col.len()={} does not match col numel={numel_col}",
                    d_col.len()
                ),
            });
        }

        let dims = im2col_model::derive_im2col_dims(input_shape, col_shape, params, numel_out)
            .map_err(map_prepare_error)?;

        let width = im2col_model::select_im2col_index_width(
            &dims,
            Im2colKind::Col2im,
            numel_out,
            numel_col,
            width == Some(Im2colIndexWidth::I64),
        );
        let d_col_buf = MetalBuffer::new_with_data(ctx, d_col)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel_out)?;

        ctx.dispatch_sync(|encoder| {
            encode_col2im_dispatch(
                encoder,
                self.col2im_pipeline(width),
                &d_col_buf,
                &out_buf,
                &dims,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }
}

/// im2col／col2im カーネル共通のディスパッチサイズ計算（`dims.numel`
/// を [`IM2COL_THREADGROUP_WIDTH`] で `div_ceil` する。REQ-8: 末尾
/// ブロックの余剰スレッドはカーネル内境界チェック〈`gid >=
/// dims.numel`〉に委ねる契約）。
fn im2col_dispatch_sizes(numel: u32) -> (MTLSize, MTLSize) {
    let threads_per_tg = MTLSize {
        width: IM2COL_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (numel as usize).div_ceil(IM2COL_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    (threadgroups, threads_per_tg)
}

/// `im2col_f32` カーネルのエンコード（バッファ index 0〜1・
/// `Im2colDims` index 2・ディスパッチ）。`shaders/im2col.metal::
/// im2col_f32` のバッファ宣言と一致させる。
fn encode_im2col_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    input_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    dims: &Im2colDims,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: FFI 境界 1/2（`scan.rs::encode_scan_dispatch` と同じ
    // 契約）。`setBuffer_offset_atIndex` は生存中の `MTLBuffer` への
    // 参照を保持するのみで即座に読み書きしない。各バッファは呼び出し
    // 元 `ctx.dispatch_sync` が完了するまで、または
    // `encode_im2col_resident_tracked` の `ctx.encode` が `resources`
    // として retain する GPU 完了（`synchronize`）まで生存する
    // （承認記録 MT-4・L1・L2）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(input_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: FFI 境界 2/2。`setBytes_length_atIndex` は指定ポインタ
    // から `size_of::<Im2colDims>()` バイトを即座に複製する。`dims`
    // は本呼び出し中生存するローカル参照で、長さ・レイアウトは
    // `shaders/im2col.metal::struct Im2colDims`（19 × uint）と
    // 一致させている（`im2col_model.rs::
    // im2col_dims_size_matches_msl_struct` が Linux で機械検証）。
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(dims).cast(), IM2COL_DIMS_SIZE, 2);
    }

    let (threadgroups, threads_per_tg) = im2col_dispatch_sizes(dims.numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `col2im_f32` カーネルのエンコード（[`encode_im2col_dispatch`] と
/// 同型。カーネル・入力バッファの役割名のみ異なる）。
fn encode_col2im_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    d_col_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    dims: &Im2colDims,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_im2col_dispatch` と同じ契約。`d_col_buf`・`out_buf` は呼び出し元
    // `ctx.dispatch_sync` の完了まで、または `encode_col2im_resident_tracked` の `ctx.encode` が
    // `resources` として retain する GPU 完了まで生存する（承認記録 MT-5・L1・L2）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(d_col_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: `encode_im2col_dispatch` と同じ契約。
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(dims).cast(), IM2COL_DIMS_SIZE, 2);
    }

    let (threadgroups, threads_per_tg) = im2col_dispatch_sizes(dims.numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn im2col_msl_source_declares_both_kernels() {
        assert!(IM2COL_MSL_SRC.contains("kernel void im2col_f32("));
        assert!(IM2COL_MSL_SRC.contains("kernel void col2im_f32("));
        assert!(IM2COL_MSL_SRC.contains("kernel void im2col_f32_i32("));
        assert!(IM2COL_MSL_SRC.contains("kernel void col2im_f32_i32("));
    }
}
