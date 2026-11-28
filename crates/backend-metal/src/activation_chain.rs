//! 常駐学習チェーンの活性化部品（Sigmoid・Tanh・GELU 誤差関数版）の起動 API（イシュー #4522・親 #4488。
//! 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15）。
//!
//! # 役割と呼び出し文脈
//! [`MetalActivationChain::new`] が forward 3 本（`activation_device_model::forward_kernel_source` の生成
//! ソース）と backward 3 本（`activation_device_model::BACKWARD_MSL_SRC` = soft-f64 ヘルパー + `shaders/activation_chain_backward.metal`）を実行時コンパイルして
//! パイプラインを保持する。`context_cache::cached_activation_chain` がプロセス内でキャッシュし、
//! `ops.rs::activation_{forward,backward}_device_impl` からのみ呼ばれる。検査・計画は
//! `activation_device_model` の純関数モデルが encode より前に済ませる。
//!
//! # 待たない・失敗の登録
//! `encode_*_tracked` は `ctx.encode` でバッチへ積むのみで `synchronize` しない。入出力バッファは
//! `resources` へ渡して GPU 完了まで retain させ（L1）、`token` は `encode` と同一ロック区間で登録する
//! （L3）。結線は `encoder_args::set_buffer_arg`（MT-1）と `set_u32_args`（MT-2）だけで、
//! このファイルに `unsafe` はない。出力は呼び出し元が新規確保するため入力との別名は生じない（O6）。
//!
//! # 範囲の防御（#4564）
//! backward カーネル（`shaders/activation_chain_backward.metal`）は view の範囲外で status を返さず、
//! 範囲外のスレッドは 0 を書くだけである。範囲の防御はホスト側の
//! `activation_device_model::plan_activation_backward`（`g_end`・`v_end` が論理長に収まる検査）だけが担う。
//! plan を通さずにカーネルを起動する経路を作ってはならない。
//!
//! # 数値
//! Tape とは bit 一致を目標にする（イシュー #4576）。Sigmoid だけは、Tape が使う macOS の `expf` が正しく
//! 丸められない入力を持つため、Mac で実測した構成に限り REQ-2 統一複合判定で比べる（所有者決定 2026-11-28。
//! tolerance・判定式は不変。監査記録 §23.10）。Tanh・GELU の forward は Tape
//! （`MetalBackendOps` の演算）と同じ式・同じ `compile_options()`（pragma なし）。Sigmoid forward と
//! backward 3 本は、ホスト libm の `expf`・ホストの f64 `exp`・ホストの f32 演算と最終桁がずれる原因を
//! 避けるため、整数演算の soft-f64（`shaders/activation_chain_soft_f64.metal`。ホストモデルは
//! `activation_soft_model`）で Tape と同じ演算列を再現する（Sigmoid forward の `exp` は正しく丸める実装。
//! Mac 実機の結果は監査記録 §23.10）。

use fandhe_ai_tensor_core::DispatchFailureCell;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use crate::activation_device_model::{
    ActBackwardPlan, ActForwardPlan, BACKWARD_MSL_SRC, ChainActKind, backward_kernel_name,
    forward_kernel_name, forward_kernel_source,
};
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::encoder_args::{set_buffer_arg, set_u32_args};
use crate::error::MetalError;
use crate::pipeline::{self, MtlPipeline};

/// 1 スレッドグループあたりのスレッド数（1 スレッド = 1 要素）。
const ACT_THREADGROUP_WIDTH: usize = 256;

/// 種別ごとのコンパイル済みパイプライン（forward・backward 各 3 本）。
pub struct MetalActivationChain {
    fwd: [objc2::rc::Retained<MtlPipeline>; 3],
    bwd: [objc2::rc::Retained<MtlPipeline>; 3],
}

fn slot(kind: ChainActKind) -> usize {
    match kind {
        ChainActKind::Sigmoid => 0,
        ChainActKind::Tanh => 1,
        ChainActKind::Gelu => 2,
    }
}

fn shape_err(detail: String) -> MetalError {
    MetalError::InvalidElementwiseShape { detail }
}

fn to_u32(v: usize, what: &str) -> Result<u32, MetalError> {
    u32::try_from(v).map_err(|_| shape_err(format!("activation chain: {what}={v} exceeds u32")))
}

/// `threads`（1 以上）スレッドを 1 次元 grid に並べる（余剰スレッドはカーネル内の早期 return）。
fn dispatch_sizes(threads: u32) -> (MTLSize, MTLSize) {
    let per = MTLSize {
        width: ACT_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (threads as usize).div_ceil(ACT_THREADGROUP_WIDTH).max(1);
    (
        MTLSize {
            width: groups,
            height: 1,
            depth: 1,
        },
        per,
    )
}

impl MetalActivationChain {
    /// `ctx` のデバイス上で forward 3 本・backward 1 ライブラリ（3 本）を実行時コンパイルする。
    /// コンパイルは `pipeline::compile_source`（= `compile_options()`）を通し、迂回しない。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let kinds = [
            ChainActKind::Sigmoid,
            ChainActKind::Tanh,
            ChainActKind::Gelu,
        ];
        let mut fwd = Vec::with_capacity(3);
        for kind in kinds {
            let lib = pipeline::compile_source(ctx.device(), &forward_kernel_source(kind))?;
            fwd.push(pipeline::make_pipeline(
                ctx.device(),
                &lib,
                forward_kernel_name(kind),
            )?);
        }
        let bwd_lib = pipeline::compile_source(ctx.device(), BACKWARD_MSL_SRC)?;
        let mut bwd = Vec::with_capacity(3);
        for kind in kinds {
            bwd.push(pipeline::make_pipeline(
                ctx.device(),
                &bwd_lib,
                backward_kernel_name(kind),
            )?);
        }
        let to_arr = |v: Vec<objc2::rc::Retained<MtlPipeline>>| -> Result<_, MetalError> {
            <[objc2::rc::Retained<MtlPipeline>; 3]>::try_from(v)
                .map_err(|_| shape_err("activation chain: pipeline count mismatch".to_string()))
        };
        Ok(Self {
            fwd: to_arr(fwd)?,
            bwd: to_arr(bwd)?,
        })
    }

    /// forward（`out[i] = act(src[src_off + i])`）を待たずに積む。`plan.numel == 0` は何も積まない。
    /// `src`・`out` は別バッファ（呼び出し元が新規確保する出力）。
    pub(crate) fn encode_activation_forward_resident_tracked(
        &self,
        ctx: &MetalContext,
        kind: ChainActKind,
        src: &MetalBuffer,
        out: &MetalBuffer,
        plan: &ActForwardPlan,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        if plan.numel == 0 {
            return Ok(());
        }
        if src.len() < plan.src_end || out.len() < plan.numel {
            return Err(shape_err(format!(
                "activation_forward buffer too short: src_len={}, out_len={}, src_end={}, numel={}",
                src.len(),
                out.len(),
                plan.src_end,
                plan.numel
            )));
        }
        let args = [
            to_u32(plan.numel, "numel")?,
            to_u32(plan.src_off, "src_off")?,
            to_u32(plan.src_end, "src_end")?,
        ];
        let pipeline = &self.fwd[slot(kind)];
        ctx.encode(
            "activation_forward_resident",
            &[src.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(pipeline);
                set_buffer_arg(encoder, src.raw(), 0);
                set_buffer_arg(encoder, out.raw(), 1);
                set_u32_args(encoder, &args, 2);
                let (tgs, per) = dispatch_sizes(args[0]);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(tgs, per);
            },
        )
    }

    /// backward（`out[i] = g[..] * factor(v[v_off + i])`）を待たずに積む。`plan.mask.numel == 0` は
    /// 何も積まない。`g`・`v`・`out` は互いに別バッファ。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_activation_backward_resident_tracked(
        &self,
        ctx: &MetalContext,
        kind: ChainActKind,
        g: &MetalBuffer,
        v: &MetalBuffer,
        out: &MetalBuffer,
        plan: &ActBackwardPlan,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let m = &plan.mask;
        if m.numel == 0 {
            return Ok(());
        }
        if g.len() < plan.g_end || v.len() < plan.v_end || out.len() < m.numel {
            return Err(shape_err(format!(
                "activation_backward buffer too short: g_len={}, v_len={}, out_len={}, \
                 g_end={}, v_end={}, numel={}",
                g.len(),
                v.len(),
                out.len(),
                plan.g_end,
                plan.v_end,
                m.numel
            )));
        }
        // 順序は `shaders/activation_chain_backward.metal` の宣言（numel・rows_l・cols_l・
        // g_transposed・g_off・v_off・g_end・v_end）と一致させる。
        let args = [
            to_u32(m.numel, "numel")?,
            to_u32(m.rows, "rows")?,
            to_u32(m.cols, "cols")?,
            u32::from(m.g_transposed),
            to_u32(m.g_off, "g_off")?,
            to_u32(m.mask_off, "v_off")?,
            to_u32(plan.g_end, "g_end")?,
            to_u32(plan.v_end, "v_end")?,
        ];
        let pipeline = &self.bwd[slot(kind)];
        ctx.encode(
            "activation_backward_resident",
            &[g.raw(), v.raw(), out.raw()],
            Some(token),
            |encoder| {
                encoder.setComputePipelineState(pipeline);
                set_buffer_arg(encoder, g.raw(), 0);
                set_buffer_arg(encoder, v.raw(), 1);
                set_buffer_arg(encoder, out.raw(), 2);
                set_u32_args(encoder, &args, 3);
                let (tgs, per) = dispatch_sizes(args[0]);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(tgs, per);
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_sizes_cover_all_threads() {
        let (tg, per) = dispatch_sizes(257);
        assert_eq!((tg.width, per.width), (2, ACT_THREADGROUP_WIDTH));
        assert_eq!(dispatch_sizes(1).0.width, 1);
    }

    #[test]
    fn slots_are_distinct() {
        let s = [
            slot(ChainActKind::Sigmoid),
            slot(ChainActKind::Tanh),
            slot(ChainActKind::Gelu),
        ];
        assert_eq!(s, [0, 1, 2]);
    }
}
