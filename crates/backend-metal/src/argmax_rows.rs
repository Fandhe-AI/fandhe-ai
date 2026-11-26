//! 行ごとの argmax の起動 API（イシュー #4376・PR #4470 レビュー指摘）。
//!
//! `ops.rs::MetalBackendOps::argmax_rows_device_tracked` が呼ぶ。`cross_entropy.rs::MetalCrossEntropy` と
//! 同型の encode-only 部品で、`MetalBuffer` を受けて **encode のみ（wait 0）** を行い、読み戻さない。
//! 常駐チェーンの検証が分類 metrics の予測クラスを `[m]` だけ読み出す（logits 全体を転送しない）ための
//! 部品で、MSL は `shaders/argmax_rows.metal`（走査契約はそこが正）。
//!
//! 形状検査（rank 2・非空・`C <= 2^24`）は呼び出し側が `fandhe_ai_tensor_core::argmax_rows_plan` で済ませ、
//! 本モジュールは `m*C <= u32::MAX` とバッファ実長を encode 前に再検査する（fail-closed）。
//! 引数の結線は既存の安全ヘルパ（`encoder_args`）だけを使い、新規 `unsafe` を持たない。

use fandhe_ai_tensor_core::DispatchFailureCell;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::pipeline::{self, MtlPipeline};

/// `shaders/argmax_rows.metal` のソース（1 カーネル）。
const ARGMAX_ROWS_MSL_SRC: &str = include_str!("shaders/argmax_rows.metal");

/// 1 threadgroup あたりのスレッド数の上限（パイプラインの `maxTotalThreadsPerThreadgroup` で clamp する）。
const ARGMAX_ROWS_THREADGROUP_WIDTH: usize = 256;

/// 行ごとの argmax カーネルのコンパイル済みパイプライン。
pub struct MetalArgmaxRows {
    rows_f32: objc2::rc::Retained<MtlPipeline>,
}

impl MetalArgmaxRows {
    /// `ctx` のデバイス上で MSL を実行時コンパイルしパイプラインを構築する
    /// （`cross_entropy.rs::MetalCrossEntropy::new` と同一手順）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(ARGMAX_ROWS_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;
        Ok(Self {
            rows_f32: pipeline::make_pipeline(ctx.device(), &library, "argmax_rows_f32")?,
        })
    }

    /// `logits`（`m*c` 要素以上）の行ごとの argmax を `out`（`m` 要素以上）へ encode する。
    /// **待たず・読み戻さない**。`out` の全 `s < m` をカーネルが必ず書く（既存値を読まない）。
    pub(crate) fn encode_tracked(
        &self,
        ctx: &MetalContext,
        logits: &MetalBuffer,
        out: &MetalBuffer,
        m: usize,
        c: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let numel = m.checked_mul(c);
        let ok = m > 0
            && c > 0
            && c <= fandhe_ai_tensor_core::ARGMAX_ROWS_MAX_CLASSES
            && m <= u32::MAX as usize
            && numel.is_some_and(|n| n <= u32::MAX as usize && logits.len() >= n)
            && out.len() >= m;
        if !ok {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "argmax_rows: invalid launch: m={m}, c={c}, logits_len={}, out_len={}",
                    logits.len(),
                    out.len()
                ),
            });
        }
        ctx.encode(
            "argmax_rows_f32",
            &[logits.raw(), out.raw()],
            Some(token),
            |encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>| {
                encoder.setComputePipelineState(&self.rows_f32);
                set_buffer_arg(encoder, logits.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                set_u32_args(encoder, &[m as u32, c as u32], 2);
                let width = ARGMAX_ROWS_THREADGROUP_WIDTH
                    .min(self.rows_f32.maxTotalThreadsPerThreadgroup())
                    .max(1);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: m.div_ceil(width),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width,
                        height: 1,
                        depth: 1,
                    },
                );
            },
        )
    }
}
