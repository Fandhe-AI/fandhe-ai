//! 常駐チェーンの MultiheadAttention backward（イシュー #4519・親 #4488。承認記録
//! `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-12・§18）が使う新設カーネル
//! （`shaders/mha_backward.metal` の softmax VJP・勾配合流の加算）の起動 API。
//!
//! # 役割と呼び出し文脈
//! [`MetalMhaBackward::new`] が `shaders/mha_backward.metal` を実行時コンパイルしてパイプラインを保持する。
//! `context_cache::cached_mha_backward` がプロセス内でキャッシュし、`ops.rs::
//! multihead_attention_backward_device_impl` からのみ呼ばれる（GEMM・scale・head 並べ替えは既存の
//! `MetalGemm`・`MetalMha` の encode-only 入口を直接呼ぶ。dispatch 列の組み立ては
//! `mha_device_model::plan_mha_backward_device` の純関数モデルが決める）。
//!
//! # 待たない・失敗の登録
//! 2 つの `encode_*_tracked` はいずれも `ctx.encode` でバッチへ積むのみで `synchronize` しない。
//! 入出力バッファは `resources` へ渡して GPU 完了まで retain させ（L1）、`token` は `encode` と同一
//! ロック区間で登録する（L3）。結線は `encoder_args::set_buffer_arg`（MT-1）と `set_u32_args`（MT-2）
//! だけで、このファイルに `unsafe` はない。

use fandhe_ai_tensor_core::DispatchFailureCell;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::pipeline::{self, MtlPipeline};

/// `shaders/mha_backward.metal` のソース（softmax VJP・add の 2 カーネル）。
const MHA_BACKWARD_MSL_SRC: &str = include_str!("shaders/mha_backward.metal");

/// 1 スレッドグループあたりのスレッド数（`mha.rs` と同じ値。1 スレッド = 1 行または 1 要素）。
const MHA_BACKWARD_THREADGROUP_WIDTH: usize = 256;

/// 常駐チェーンの MHA backward が使う 2 つのカーネルのコンパイル済みパイプライン。
pub struct MetalMhaBackward {
    softmax_vjp_f32: objc2::rc::Retained<MtlPipeline>,
    add_f32: objc2::rc::Retained<MtlPipeline>,
}

/// `threads` スレッドを 1 次元 grid に並べる（末尾の余剰スレッドはカーネル内の早期 return に委ねる。REQ-8）。
fn dispatch_sizes(threads: u32) -> (MTLSize, MTLSize) {
    let threads_per_tg = MTLSize {
        width: MHA_BACKWARD_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (threads as usize).div_ceil(MHA_BACKWARD_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups.max(1),
        height: 1,
        depth: 1,
    };
    (threadgroups, threads_per_tg)
}

fn shape_err(detail: String) -> MetalError {
    MetalError::InvalidElementwiseShape { detail }
}

impl MetalMhaBackward {
    /// `ctx` のデバイス上で 2 カーネルを実行時コンパイルする（`MetalMha::new` と同一手順）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(MHA_BACKWARD_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        let softmax_vjp_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "mha_softmax_vjp_f32")?;
        let add_f32 = pipeline::make_pipeline(ctx.device(), &library, "mha_add_f32")?;
        Ok(Self {
            softmax_vjp_f32,
            add_f32,
        })
    }

    /// 長さ `len` の行 `rows` 本について softmax の VJP（`out = y * (g - Σ(g*y))`。f64 相当の逐次和）を
    /// 待たずに積む。`y`・`g`・`out` は `rows * len` 要素以上で、互いに別バッファでなければならない
    /// （満たさなければ起動前に型付きエラー）。`rows == 0` または `len == 0` は何も積まない。
    /// `rows` は `u32` に収まること（カーネルの `uint rows`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_softmax_vjp_resident_tracked(
        &self,
        ctx: &MetalContext,
        y: &MetalBuffer,
        g: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        len: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        if rows == 0 || len == 0 {
            return Ok(());
        }
        let numel = rows
            .checked_mul(len)
            .ok_or(MetalError::DimProductOverflow)?;
        let rows_u32 = u32::try_from(rows).map_err(|_| MetalError::DimProductOverflow)?;
        let len_u32 = u32::try_from(len).map_err(|_| MetalError::DimProductOverflow)?;
        if y.len() < numel || g.len() < numel || out.len() < numel {
            return Err(shape_err(format!(
                "mha_softmax_vjp: buffer too short: y_len={}, g_len={}, out_len={}, numel={numel}",
                y.len(),
                g.len(),
                out.len()
            )));
        }
        ctx.encode(
            "mha_softmax_vjp_resident",
            &[y.raw(), g.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.softmax_vjp_f32);
                set_buffer_arg(encoder, y.raw(), 0);
                set_buffer_arg(encoder, g.raw(), 1);
                set_buffer_arg(encoder, out.raw(), 2);
                set_u32_args(encoder, &[rows_u32, len_u32], 3);
                let (threadgroups, threads_per_tg) = dispatch_sizes(rows_u32);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
            },
        )
    }

    /// `out[i] = a[i] + b[i]`（`i < numel`。単一の f32 加算）を待たずに積む。
    ///
    /// `a`・`b`・`out` の長さは `numel` 以上で、互いに別バッファでなければならない（呼び出し元が重ねない）。
    /// `numel == 0` は何も積まない。`numel` は `u32` に収まること。
    pub(crate) fn encode_add_resident_tracked(
        &self,
        ctx: &MetalContext,
        a: &MetalBuffer,
        b: &MetalBuffer,
        out: &MetalBuffer,
        numel: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        if numel == 0 {
            return Ok(());
        }
        let numel_u32 = u32::try_from(numel).map_err(|_| MetalError::DimProductOverflow)?;
        if a.len() < numel || b.len() < numel || out.len() < numel {
            return Err(shape_err(format!(
                "mha_add: buffer too short: a_len={}, b_len={}, out_len={}, numel={numel}",
                a.len(),
                b.len(),
                out.len()
            )));
        }
        ctx.encode(
            "mha_add_resident",
            &[a.raw(), b.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.add_f32);
                set_buffer_arg(encoder, a.raw(), 0);
                set_buffer_arg(encoder, b.raw(), 1);
                set_buffer_arg(encoder, out.raw(), 2);
                set_u32_args(encoder, &[numel_u32], 3);
                let (threadgroups, threads_per_tg) = dispatch_sizes(numel_u32);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msl_source_declares_both_kernels() {
        assert!(MHA_BACKWARD_MSL_SRC.contains("kernel void mha_softmax_vjp_f32("));
        assert!(MHA_BACKWARD_MSL_SRC.contains("kernel void mha_add_f32("));
    }

    #[test]
    fn dispatch_sizes_cover_all_threads() {
        let (tg, per) = dispatch_sizes(257);
        assert_eq!((tg.width, per.width), (2, MHA_BACKWARD_THREADGROUP_WIDTH));
        assert_eq!(dispatch_sizes(1).0.width, 1);
    }
}
