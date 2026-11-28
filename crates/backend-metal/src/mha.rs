//! 常駐チェーンの MultiheadAttention forward（イシュー #4518・親 #4488。承認記録
//! `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-18・§17）が使う新設カーネル
//! （`shaders/mha.metal` の scale・head 結合）の起動 API。
//!
//! # 役割と呼び出し文脈
//! [`MetalMha::new`] が `shaders/mha.metal` を実行時コンパイルしてパイプラインを保持する。
//! `context_cache::cached_mha` がプロセス内でキャッシュし、`ops.rs::
//! multihead_attention_forward_device_impl` からのみ呼ばれる（GEMM・softmax は既存の
//! `MetalGemm`・`MetalSoftmax` の encode-only 入口を直接呼ぶ。dispatch 列の組み立ては
//! `mha_device_model` の純関数モデルが決める）。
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

/// `shaders/mha.metal` のソース（scale・permute の 2 カーネル）。
const MHA_MSL_SRC: &str = include_str!("shaders/mha.metal");

/// 1 スレッドグループあたりのスレッド数（`pooling.rs` と同じ値。1 スレッド = 1 出力要素）。
const MHA_THREADGROUP_WIDTH: usize = 256;

/// 常駐チェーンの MHA が使う 2 つの単純カーネルのコンパイル済みパイプライン。
pub struct MetalMha {
    scale_f32: objc2::rc::Retained<MtlPipeline>,
    permute_0213_f32: objc2::rc::Retained<MtlPipeline>,
}

/// `numel` 要素を 1 スレッド 1 要素で処理する 1 次元 grid（末尾の余剰スレッドはカーネル内の
/// `gid >= numel` に委ねる。REQ-8）。
fn dispatch_sizes(numel: u32) -> (MTLSize, MTLSize) {
    let threads_per_tg = MTLSize {
        width: MHA_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (numel as usize).div_ceil(MHA_THREADGROUP_WIDTH);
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

impl MetalMha {
    /// `ctx` のデバイス上で 2 カーネルを実行時コンパイルする（`MetalPoolingBackward::new` と同一手順）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(MHA_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        let scale_f32 = pipeline::make_pipeline(ctx.device(), &library, "mha_scale_f32")?;
        let permute_0213_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "mha_permute_0213_f32")?;
        Ok(Self {
            scale_f32,
            permute_0213_f32,
        })
    }

    /// `out[i] = x[i] * f32::from_bits(scale_bits)`（`i < numel`）を待たずに積む。
    ///
    /// `x`・`out` の長さは `numel` 以上でなければならない（満たさなければ起動前に型付きエラー）。
    /// `numel == 0` は何も積まない。`numel` は `u32` に収まること（カーネルの `uint numel`）。
    pub(crate) fn encode_scale_resident_tracked(
        &self,
        ctx: &MetalContext,
        x: &MetalBuffer,
        out: &MetalBuffer,
        numel: usize,
        scale_bits: u32,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        if numel == 0 {
            return Ok(());
        }
        let numel_u32 = u32::try_from(numel).map_err(|_| MetalError::DimProductOverflow)?;
        if x.len() < numel || out.len() < numel {
            return Err(shape_err(format!(
                "mha_scale: buffer too short: x_len={}, out_len={}, numel={numel}",
                x.len(),
                out.len()
            )));
        }
        ctx.encode(
            "mha_scale_resident",
            &[x.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.scale_f32);
                set_buffer_arg(encoder, x.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                set_u32_args(encoder, &[numel_u32, scale_bits], 2);
                let (threadgroups, threads_per_tg) = dispatch_sizes(numel_u32);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
            },
        )
    }

    /// `[d0, d1, d2, d3]` → `[d0, d2, d1, d3]` の純コピー（head 結合）を待たずに積む。
    ///
    /// `src`・`dst` は `d0*d1*d2*d3` 以上の長さで、別バッファでなければならない（呼び出し元が重ねない）。
    /// いずれかの次元が 0 のときは何も積まない。`d1`・`d2`・`d3` と積は `u32` に収まること。
    pub(crate) fn encode_permute_0213_resident_tracked(
        &self,
        ctx: &MetalContext,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        dims: [usize; 4],
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let numel = dims
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or(MetalError::DimProductOverflow)?;
        if numel == 0 {
            return Ok(());
        }
        let numel_u32 = u32::try_from(numel).map_err(|_| MetalError::DimProductOverflow)?;
        let conv = |v: usize| u32::try_from(v).map_err(|_| MetalError::DimProductOverflow);
        let (d1, d2, d3) = (conv(dims[1])?, conv(dims[2])?, conv(dims[3])?);
        if src.len() < numel || dst.len() < numel {
            return Err(shape_err(format!(
                "mha_permute_0213: buffer too short: src_len={}, dst_len={}, numel={numel}",
                src.len(),
                dst.len()
            )));
        }
        ctx.encode(
            "mha_permute_0213_resident",
            &[src.raw(), dst.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(&self.permute_0213_f32);
                set_buffer_arg(encoder, src.raw(), 0);
                set_buffer_arg(encoder, dst.raw(), 1);
                set_u32_args(encoder, &[numel_u32, d1, d2, d3], 2);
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
        assert!(MHA_MSL_SRC.contains("kernel void mha_scale_f32("));
        assert!(MHA_MSL_SRC.contains("kernel void mha_permute_0213_f32("));
    }

    #[test]
    fn dispatch_sizes_cover_all_elements() {
        let (tg, per) = dispatch_sizes(257);
        assert_eq!((tg.width, per.width), (2, MHA_THREADGROUP_WIDTH));
        assert_eq!(dispatch_sizes(1).0.width, 1);
    }
}
