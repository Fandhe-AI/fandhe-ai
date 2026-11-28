//! Conv2d の im2col／col2im 起動 API（実行時コンパイル・保持・実行。
//! イシュー #1768・親 #1644・設計 `docs/conv-ops-design.md`）。
//!
//! `constant_pad.rs::MetalConstantPad`・`scan.rs::MetalScan` と同じ
//! 構成方針を踏襲する: [`MetalIm2col::new`] が `shaders/im2col.metal`
//! （`im2col_f32`／`col2im_f32`）を実行時コンパイルしてパイプラインを
//! 保持し、[`MetalIm2col::run_im2col_f32`]／[`MetalIm2col::
//! run_col2im_f32`] へホスト側スライスを渡すだけでバッファ確保・
//! ディスパッチ・readback を内部で完結できる。`ops.rs::
//! MetalBackendOps::im2col`／`col2im` から呼ばれる。
//!
//! **shape 検証の責務分担**（`constant_pad.rs` モジュール doc・
//! `.claude/rules/security.md` A08 と同じ二重検査方針）: 呼び出し元
//! `ops.rs` が [`fandhe_ai_tensor_core::im2col_out_shape`] で
//! `input.shape()`／`params`（`im2col`）または `d_col.shape()`／
//! `input_shape`／`params`（`col2im`）を再検査してから本モジュールへ
//! 委譲する契約だが、`pub` な起動 API を `ops.rs` を経由せず直接
//! 呼び出す経路でも安全なよう、本モジュール自身も独立に
//! [`crate::im2col_model::derive_im2col_dims`] で形状を再検証する
//! （呼び出し元の検査結果を信頼しない。`gather_scatter.rs`／
//! `interpolate.rs` と同じ多層防御）。ホストスライスの実長検査も
//! 独立に行う（スライスが短いと GPU 側で範囲外読み出しになりうる
//! ため、バッファ確保前の必須の安全策）。
//!
//! **数値契約**（[`shaders/im2col.metal`](../shaders/im2col.metal)
//! 冒頭コメント参照）: `im2col_f32` は算術を含まない純粋コピーのため
//! CPU 参照実装と bit 完全一致。`col2im_f32` は binary64 ソフトウェア
//! エミュレーションアキュムレータへの逐次加算で CPU `f64` 逐次和と
//! bit 完全一致。

use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::{Conv2dParams, DispatchFailureCell};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::MetalError;
use crate::im2col_model::{self, Im2colDims};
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
/// `shape` の要素数を overflow 検査つきで計算する（`gemm.rs` の
/// `MetalError::DimProductOverflow` 各所と同じ設計判断。
/// codex-review P1 是正: 形状検証〈`derive_im2col_dims`〉より前に
/// 実行する要素数計算を `usize` 素の `iter().product()`〈overflow
/// チェック有効時は panic・無効時は積が折り返して誤って `Ok(0)` を
/// 返しうる〉から `checked_mul` へ置き換える。`.claude/rules/
/// coding-rust.md` の本番経路 panic 禁止・型付きエラー契約）。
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

/// im2col／col2im 2 カーネルのコンパイル済みパイプラインを保持する
/// ハンドル。
pub struct MetalIm2col {
    im2col_f32: objc2::rc::Retained<MtlPipeline>,
    col2im_f32: objc2::rc::Retained<MtlPipeline>,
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

        Ok(Self {
            im2col_f32,
            col2im_f32,
        })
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

        let input_buf = MetalBuffer::new_with_data(ctx, input)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel_out)?;

        ctx.dispatch_sync(|encoder| {
            encode_im2col_dispatch(encoder, &self.im2col_f32, &input_buf, &out_buf, &dims);
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 常駐チェーンの Conv2d forward 用の encode-only 入口（イシュー #4513・承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4）。
    /// [`Self::run_im2col_f32`] と同じカーネルを、**待たず**に `ctx.encode` でバッチへ積む
    /// （`ops.rs::conv2d_forward_device_impl` からのみ呼ばれる）。`input` は常駐の入力バッファ
    /// （offset 0・論理長が `dims` の入力要素数と等しいこと）、`out` は col のスクラッチ
    /// （`dims.numel` 以上の長さ）。
    ///
    /// - 生存前提（L1）: `input`・`out` を `ctx.encode` の `resources` へ渡し、GPU 完了
    ///   （`synchronize`）まで `Batch::in_flight` が retain する。呼び出し元が `out` を関数スコープで
    ///   drop しても（プール返却は `PooledMetalHandle::drop` が `ctx.defer_pool_return` で繰り延べる）
    ///   GPU 完了前に解放・再利用されない
    /// - 失敗登録（L3）: `token` は `encode` と同一ロック区間で登録される
    /// - 境界: `dims.numel == 0` は何も積まず `Ok`。範囲の再検査は `dims` 導出元
    ///   （`conv_forward_model::plan_conv2d_forward_device` が確定済み）に加え、ここでも `input`／`out`
    ///   の長さを独立に検査する（多層防御。カーネル側の `gid >= numel` ガードは維持）
    /// - 連結バッファの view は受けない（#4564）: `input` はバッファ全体（offset 0・論理長 == 入力要素数）
    ///   を厳密に要求するため、offset ≠ 0 の view やより長いバッファを渡すと常に `Err` になる。結線は
    ///   offset 0 固定（MT-4。区分 (ii) では変えない）。呼び出し元の計画
    ///   （`conv_forward_model::plan_conv2d_forward_device`・`conv_backward_model`・`layer_norm_device_model`）が
    ///   最初の encode より前に同じ条件で拒否するため、ここでの `Err` は多層防御である。検査を範囲検査
    ///   （`>=`）へ緩めても view は通らず防御が弱まるだけなので緩めない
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
        ctx.encode(
            "im2col_resident",
            &[input.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_im2col_dispatch(encoder, &self.im2col_f32, input, out, dims);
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
        ctx.encode(
            "col2im_resident",
            &[d_col.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_col2im_dispatch(encoder, &self.col2im_f32, d_col, out, dims);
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

        let d_col_buf = MetalBuffer::new_with_data(ctx, d_col)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel_out)?;

        ctx.dispatch_sync(|encoder| {
            encode_col2im_dispatch(encoder, &self.col2im_f32, &d_col_buf, &out_buf, &dims);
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
    }
}
