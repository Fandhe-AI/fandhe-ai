//! elementwise（`add`／`mul`／`relu`／`exp`／`tanh`）の起動 API（イシュー
//! #605。CUDA 側 `backend-cuda::elementwise`〈#599〉の Metal 対応版）。
//!
//! [`MetalElementwise::new`] が `shaders/elementwise.metal` を実行時
//! コンパイルして 5 パイプラインを保持し、[`MetalElementwise::run_add_f32`]
//! 等へホスト側スライスを渡すだけでバッファ確保・ディスパッチ・readback を
//! 内部で完結できる（`crate::gemm::MetalGemm`・`crate::rmsnorm::MetalRmsNorm`
//! と同じ構成方針）。
//!
//! `ops.rs::MetalBackendOps` から `BackendOps::add`／`mul`／`relu`／`exp`／
//! `tanh` の実装として呼ばれる。ブロードキャスト対応（NumPy 互換）は
//! `ops.rs` 側が `Tensor::broadcast_with` → `contiguous()` で同一 shape の
//! 密なバッファへ実体化してから本モジュールへ渡す契約（本モジュール自体は
//! 同一長バッファの 1:1 演算のみを扱う。`shaders/elementwise.metal` 冒頭
//! コメント「ブロードキャスト」参照）。

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::{BinaryElementwiseOp, UnaryElementwiseOp};

use crate::broadcast_elementwise_model::{BcastOp, BroadcastBinaryPlan};
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::error::MetalError;
use crate::pipeline::{self, MtlPipeline};

/// `shaders/elementwise.metal` のソース（5 カーネルを含む）。
const ELEMENTWISE_MSL_SRC: &str = include_str!("shaders/elementwise.metal");

/// 融合カーネル `ew_relu_mask_max_f32` の引数（`shaders/elementwise.metal` の `constant` 宣言と同順）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReluMaskMaxArgs {
    pub lanes: u32,
    pub axis_len: u32,
    pub mask_div: u32,
    pub mask_len: u32,
    /// 0 = `mask + relu`・1 = `relu + mask`・2 = `masked_fill`。
    pub mode: u32,
    pub fill_value: f32,
}

/// 1 スレッドグループあたりのスレッド数（1 次元）。`crate::gemm` の
/// `THREADGROUP_SIDE`（16×16・2 次元）とは無関係の独立したパラメータ
/// （elementwise カーネルは threadgroup 共有メモリを使わないため、幅は
/// オキュパンシ最適化のみが関心事）。PoC 実測なしの保守的な固定値
/// （CUDA 側 `kernels_elementwise::EW_BLOCK_DIM` と同じ 256）とし、
/// チューニングは別イシューのスコープとする（out-of-scope-tracking.md 対象）。
const EW_THREADGROUP_WIDTH: usize = 256;

/// `a_len`／`b_len` が一致することを検証する（二項演算向け）。
///
/// `pub(crate)`: 実機非依存の単体テスト（本ファイル末尾 `#[cfg(test)]`）
/// から直接呼べるよう公開範囲をクレート内に限定する（CUDA 側
/// `elementwise.rs::validate_elementwise_binary_dims` と同じ設計）。
pub(crate) fn validate_elementwise_binary_dims(
    a_len: usize,
    b_len: usize,
) -> Result<(), MetalError> {
    if a_len != b_len {
        return Err(MetalError::InvalidElementwiseShape {
            detail: format!("elementwise length mismatch: a_len={a_len}, b_len={b_len}"),
        });
    }
    validate_elementwise_len(a_len)
}

/// `cond_len`／`a_len`／`b_len` が全て一致することを検証する（3 入力
/// 演算〈`where_cond`〉向け。イシュー #1637）。
/// [`validate_elementwise_binary_dims`] の 3 項版。
pub(crate) fn validate_elementwise_ternary_dims(
    cond_len: usize,
    a_len: usize,
    b_len: usize,
) -> Result<(), MetalError> {
    if cond_len != a_len || cond_len != b_len {
        return Err(MetalError::InvalidElementwiseShape {
            detail: format!(
                "elementwise length mismatch: cond_len={cond_len}, a_len={a_len}, b_len={b_len}"
            ),
        });
    }
    validate_elementwise_len(cond_len)
}

/// 単項演算向け: 長さが `u32::MAX` に収まることのみを検証する。
///
/// カーネル引数 `constant uint& numel`（`shaders/elementwise.metal`）は
/// 32bit のため、`numel as u32` キャストが検証なしだと `numel >
/// u32::MAX` で切り詰まり、出力バッファの一部のみ計算されゼロ埋めの
/// まま正常応答してしまう（数値契約違反。CUDA 側
/// `elementwise.rs::validate_elementwise_len` と同じ理由。OWASP A03。
/// `.claude/rules/security.md`）。
pub(crate) fn validate_elementwise_len(len: usize) -> Result<(), MetalError> {
    if len > u32::MAX as usize {
        return Err(MetalError::InvalidElementwiseShape {
            detail: format!(
                "elementwise numel must fit in u32 (kernel argument type): numel={len}"
            ),
        });
    }
    Ok(())
}

/// elementwise 5 カーネル（`add`／`mul`／`relu`／`exp`／`tanh`。いずれも
/// f32）のコンパイル済みパイプラインを保持するハンドル。
pub struct MetalElementwise {
    add_f32: objc2::rc::Retained<MtlPipeline>,
    mul_f32: objc2::rc::Retained<MtlPipeline>,
    relu_f32: objc2::rc::Retained<MtlPipeline>,
    exp_f32: objc2::rc::Retained<MtlPipeline>,
    tanh_f32: objc2::rc::Retained<MtlPipeline>,
    /// `torch.where` 相当（イシュー #1637）。
    where_f32: objc2::rc::Retained<MtlPipeline>,
    /// `torch.masked_fill` 相当（イシュー #1637）。
    masked_fill_f32: objc2::rc::Retained<MtlPipeline>,
    /// ReLU backward マスクの選択（イシュー #3218。
    /// `BackendOps::relu_backward_mask_device`）。
    relu_mask_select_f32: objc2::rc::Retained<MtlPipeline>,
    /// broadcast 付き `add`／`mul`（`ew_{add,mul}_bcast_f32`）。
    add_bcast_f32: objc2::rc::Retained<MtlPipeline>,
    mul_bcast_f32: objc2::rc::Retained<MtlPipeline>,
    /// `relu → マスク → 最終軸 max` の融合（イシュー #5059。`crate::relu_mask_max`）。
    relu_mask_max_f32: objc2::rc::Retained<MtlPipeline>,
}

impl MetalElementwise {
    /// `ctx` のデバイス上で elementwise 5 カーネルを実行時コンパイルし
    /// パイプラインを構築する。
    ///
    /// `pipeline::compile_options()`（`MathMode::Safe` +
    /// `MathFloatingPointFunctions::Precise`）を使う点は
    /// `crate::pipeline::compile_gemm_library`・`crate::rmsnorm::MetalRmsNorm::new`
    /// と同一であり、両カーネル間で丸め・関数ディスパッチ先の精度契約が
    /// 揃うことを保証する。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let src = objc2_foundation::NSString::from_str(ELEMENTWISE_MSL_SRC);
        let options = pipeline::compile_options();
        let library = ctx
            .device()
            .newLibraryWithSource_options_error(&src, Some(&options))
            .map_err(|err| MetalError::LibraryCompilation {
                message: err.localizedDescription().to_string(),
            })?;

        let add_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_add_f32")?;
        let mul_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_mul_f32")?;
        let relu_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_relu_f32")?;
        let exp_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_exp_f32")?;
        let tanh_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_tanh_f32")?;
        let where_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_where_f32")?;
        let masked_fill_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "ew_masked_fill_f32")?;
        let relu_mask_select_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "ew_relu_mask_select_f32")?;

        let add_bcast_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_add_bcast_f32")?;
        let mul_bcast_f32 = pipeline::make_pipeline(ctx.device(), &library, "ew_mul_bcast_f32")?;

        let relu_mask_max_f32 =
            pipeline::make_pipeline(ctx.device(), &library, "ew_relu_mask_max_f32")?;

        Ok(Self {
            relu_mask_max_f32,
            add_bcast_f32,
            mul_bcast_f32,
            add_f32,
            mul_f32,
            relu_f32,
            exp_f32,
            tanh_f32,
            where_f32,
            masked_fill_f32,
            relu_mask_select_f32,
        })
    }

    /// 二項演算共通の起動手続き（バッファ確保 → ディスパッチ → readback）。
    ///
    /// `a.len() == 0`（呼び出し元の shape が空要素）の場合はカーネル起動
    /// 自体を回避し空の結果を返す（`crate::gemm::MetalGemm::dispatch_variant`
    /// の `m == 0 || n == 0` 早期 return と同じ理由。0 バイトバッファ確保は
    /// `crate::buffer::MetalBuffer` が `ZeroLengthAllocation` として拒否する
    /// ため、その手前で回避する）。
    fn run_binary(
        &self,
        ctx: &MetalContext,
        pipeline: &MtlPipeline,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        validate_elementwise_binary_dims(a.len(), b.len())?;
        let numel = a.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        let a_buf = MetalBuffer::new_with_data(ctx, a)?;
        let b_buf = MetalBuffer::new_with_data(ctx, b)?;
        // イシュー #1021: encode_binary_dispatch／encode_unary_dispatch は
        // numel 全要素を書き切る出力専用バッファのため alloc_uninit_pooled
        // を使う（設計文書 §6「A02」）。
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel)?;

        ctx.dispatch_sync(|encoder| {
            encode_binary_dispatch(encoder, pipeline, &a_buf, &b_buf, &out_buf, numel as u32);
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 3 項演算共通の起動手続き（`where_cond` 専用。イシュー #1637）。
    /// [`Self::run_binary`] と同一構造で入力が 1 本増えただけ。
    fn run_ternary(
        &self,
        ctx: &MetalContext,
        pipeline: &MtlPipeline,
        cond: &[f32],
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        validate_elementwise_ternary_dims(cond.len(), a.len(), b.len())?;
        let numel = cond.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        let cond_buf = MetalBuffer::new_with_data(ctx, cond)?;
        let a_buf = MetalBuffer::new_with_data(ctx, a)?;
        let b_buf = MetalBuffer::new_with_data(ctx, b)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel)?;

        ctx.dispatch_sync(|encoder| {
            encode_ternary_dispatch(
                encoder,
                pipeline,
                &cond_buf,
                &a_buf,
                &b_buf,
                &out_buf,
                numel as u32,
            );
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 条件テンソルによる要素選択（`torch.where` 相当。イシュー #1637）。
    pub fn run_where_f32(
        &self,
        ctx: &MetalContext,
        cond: &[f32],
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        self.run_ternary(ctx, &self.where_f32, cond, a, b)
    }

    /// マスク位置を定数で置換する（`torch.masked_fill` 相当。イシュー
    /// #1637）。
    pub fn run_masked_fill_f32(
        &self,
        ctx: &MetalContext,
        x: &[f32],
        mask: &[f32],
        value: f32,
    ) -> Result<Vec<f32>, MetalError> {
        validate_elementwise_binary_dims(x.len(), mask.len())?;
        let numel = x.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        let x_buf = MetalBuffer::new_with_data(ctx, x)?;
        let mask_buf = MetalBuffer::new_with_data(ctx, mask)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel)?;

        ctx.dispatch_sync(|encoder| {
            self.encode_masked_fill(encoder, &x_buf, &mask_buf, &out_buf, value, numel as u32);
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 呼び出し元の encoder へ `masked_fill` を積む（`relu_masked_fill_max` 専用）。
    /// - 前提: `numel` は検証済みで、3 バッファはいずれも `numel` 要素以上
    pub(crate) fn encode_masked_fill(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MetalBuffer,
        mask_buf: &MetalBuffer,
        out_buf: &MetalBuffer,
        value: f32,
        numel: u32,
    ) {
        encode_binary_scalar_dispatch(
            encoder,
            &self.masked_fill_f32,
            x_buf,
            mask_buf,
            out_buf,
            value,
            numel,
        );
    }

    /// 単項演算共通の起動手続き。[`Self::run_binary`] と同一構造。
    /// `payload` はイシュー #1709 で追加した `ScalarUnaryOp::Clamp` 等
    /// ペイロードあり kind 向けの追加起動引数（`numel` の後ろへ
    /// `p0`／`p1` として渡す。`crate::scalar_op_source` モジュール doc
    /// 「ペイロード seam」参照）。既存呼び出し（`run_relu_f32` 等）は
    /// 空スライスを渡すため、エンコード列は変更前と不変＝bit 同一
    /// （非後退契約）。
    fn run_unary(
        &self,
        ctx: &MetalContext,
        pipeline: &MtlPipeline,
        a: &[f32],
        payload: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        validate_elementwise_len(a.len())?;
        let numel = a.len();
        if numel == 0 {
            return Ok(Vec::new());
        }

        let a_buf = MetalBuffer::new_with_data(ctx, a)?;
        // イシュー #1021: encode_binary_dispatch／encode_unary_dispatch は
        // numel 全要素を書き切る出力専用バッファのため alloc_uninit_pooled
        // を使う（設計文書 §6「A02」）。
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel)?;

        ctx.dispatch_sync(|encoder| {
            encode_unary_dispatch(encoder, pipeline, &a_buf, &out_buf, numel as u32, payload);
        })?;

        Ok(out_buf.read_to_vec())
    }

    /// 融合カーネル `ew_relu_mask_max_f32` を起動できるか。simdgroup 幅が 32 で、threadgroup 幅 256 を
    /// 持てるときだけ真（外れたら呼び出し元は従来の 3 dispatch 経路へ戻す）。
    pub(crate) fn relu_mask_max_available(&self) -> bool {
        let p = &self.relu_mask_max_f32;
        p.threadExecutionWidth() == crate::relu_mask_max_model::FUSED_SIMD_WIDTH
            && p.maxTotalThreadsPerThreadgroup()
                >= crate::relu_mask_max_model::FUSED_THREADGROUP_WIDTH
    }

    /// 呼び出し元の encoder へ融合カーネル（`relu → マスク → 最終軸 max`）を積む（`relu_mask_max` 専用）。
    /// - 前提: [`Self::relu_mask_max_available`] が真。`args` は検証済みで、`x`・`y` は `lanes * axis_len` 要素、
    ///   `mask` は `args.mask_len` 要素、`max` は `lanes` 要素以上
    pub(crate) fn encode_relu_mask_max(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        mask: &MetalBuffer,
        y: &MetalBuffer,
        max: &MetalBuffer,
        args: &ReluMaskMaxArgs,
    ) {
        encoder.setComputePipelineState(&self.relu_mask_max_f32);
        crate::encoder_args::set_buffer_arg(encoder, x.raw(), 0);
        crate::encoder_args::set_buffer_arg(encoder, mask.raw(), 1);
        crate::encoder_args::set_buffer_arg(encoder, y.raw(), 2);
        crate::encoder_args::set_buffer_arg(encoder, max.raw(), 3);
        // `constant float& fill_value`（index 9）は 4 バイトの bit 列として同じ値になる。
        crate::encoder_args::set_u32_args(
            encoder,
            &[
                args.lanes,
                args.axis_len,
                args.mask_div,
                args.mask_len,
                args.mode,
                args.fill_value.to_bits(),
            ],
            4,
        );
        let width = crate::relu_mask_max_model::FUSED_THREADGROUP_WIDTH;
        let threads = args.lanes as usize * crate::relu_mask_max_model::FUSED_SIMD_WIDTH;
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: threads.div_ceil(width),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width,
                height: 1,
                depth: 1,
            },
        );
    }

    /// 呼び出し元の encoder へ `relu` を積む（`relu_add_max` 専用。同期・転送は呼び出し元が担う）。
    /// - 前提: `numel` は `validate_elementwise_len` 済みで、両バッファは `numel` 要素以上
    pub(crate) fn encode_relu(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        in_buf: &MetalBuffer,
        out_buf: &MetalBuffer,
        numel: u32,
    ) {
        encode_unary_dispatch(encoder, &self.relu_f32, in_buf, out_buf, numel, &[]);
    }

    /// 呼び出し元の encoder へ broadcast `add` を積む（`relu_add_max` 専用）。
    /// - 前提: バッファ長は `plan` の `a_len`／`b_len`／`numel` と一致
    pub(crate) fn encode_add_bcast(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        out_buf: &MetalBuffer,
        plan: &BroadcastBinaryPlan,
    ) {
        encode_broadcast_dispatch(encoder, &self.add_bcast_f32, a_buf, b_buf, out_buf, plan);
    }

    /// shape が異なる連続入力の `add`／`mul`。元バッファのまま上げ、GPU 側で broadcast する。
    /// - 前提: `plan` は `plan_broadcast_binary` の戻り値
    /// - エラー: `a`／`b` の長さが計画と不一致なら起動せず `InvalidElementwiseShape`
    pub fn run_binary_broadcast_f32(
        &self,
        ctx: &MetalContext,
        op: BcastOp,
        a: &[f32],
        b: &[f32],
        plan: &BroadcastBinaryPlan,
    ) -> Result<Vec<f32>, MetalError> {
        if a.len() != plan.a_len() || b.len() != plan.b_len() {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "broadcast length mismatch: a_len={}, b_len={}, plan=({}, {})",
                    a.len(),
                    b.len(),
                    plan.a_len(),
                    plan.b_len()
                ),
            });
        }
        validate_elementwise_len(plan.numel())?;
        if plan.numel() == 0 {
            return Ok(Vec::new());
        }
        let pipeline = match op {
            BcastOp::Add => &self.add_bcast_f32,
            BcastOp::Mul => &self.mul_bcast_f32,
        };
        let a_buf = MetalBuffer::new_with_data(ctx, a)?;
        let b_buf = MetalBuffer::new_with_data(ctx, b)?;
        let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, plan.numel())?;
        ctx.dispatch_sync(|encoder| {
            encode_broadcast_dispatch(encoder, pipeline, &a_buf, &b_buf, &out_buf, plan);
        })?;
        Ok(out_buf.read_to_vec())
    }

    /// `out[i] = a[i] + b[i]`（f32・同一長）。
    pub fn run_add_f32(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        self.run_binary(ctx, &self.add_f32, a, b)
    }

    /// `out[i] = a[i] * b[i]`（f32・同一長）。
    pub fn run_mul_f32(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        self.run_binary(ctx, &self.mul_f32, a, b)
    }

    /// `out[i] = max(a[i], 0)`（f32）。
    pub fn run_relu_f32(&self, ctx: &MetalContext, a: &[f32]) -> Result<Vec<f32>, MetalError> {
        self.run_unary(ctx, &self.relu_f32, a, &[])
    }

    /// `out[i] = exp(a[i])`（f32、`metal::precise::exp`）。
    pub fn run_exp_f32(&self, ctx: &MetalContext, a: &[f32]) -> Result<Vec<f32>, MetalError> {
        self.run_unary(ctx, &self.exp_f32, a, &[])
    }

    /// `out[i] = tanh(a[i])`（f32、`metal::precise::tanh`）。
    pub fn run_tanh_f32(&self, ctx: &MetalContext, a: &[f32]) -> Result<Vec<f32>, MetalError> {
        self.run_unary(ctx, &self.tanh_f32, a, &[])
    }

    /// テンプレート生成された [`fandhe_ai_tensor_core::ScalarUnaryOp`] カーネルの起動。
    ///
    /// `run_relu_f32` 等と違い `pipeline` を呼び出し元（`context_cache::cached_scalar_unary_pipeline`）
    /// から都度受け取り、バッファ確保・ディスパッチ・readback は `run_unary`
    /// （境界検査・`numel == 0` 早期 return を含む）を再利用する。
    ///
    /// `pub(crate)` 限定: `run_unary`／`run_binary` は「渡された `pipeline` が固定のバッファ配置・
    /// 全出力要素書き切りの契約を満たす」ことを前提に `alloc_uninit_pooled` の出力を読み戻す。
    /// `pub` だと外部クレートが契約を満たさないカーネルを渡せ、境界外アクセスやプールの
    /// 未初期化内容の返却につながる（CUDA 側 `run_scalar_unary_f32`／`run_scalar_binary_f32` も同型）。
    ///
    /// `payload` は [`ScalarUnaryOp::Clamp`] 等ペイロードあり kind の追加起動引数
    /// （`crate::scalar_op_source::unary_payload` の戻り値をそのまま渡す。なし kind は空スライス）。
    pub(crate) fn run_scalar_unary_f32(
        &self,
        ctx: &MetalContext,
        pipeline: &MtlPipeline,
        a: &[f32],
        payload: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        self.run_unary(ctx, pipeline, a, payload)
    }

    /// [`Self::run_scalar_unary_f32`] の 2 項版
    /// （[`fandhe_ai_tensor_core::ScalarBinaryOp`]。イシュー #1707）。
    /// `pub(crate)` 限定の理由は [`Self::run_scalar_unary_f32`] を参照。
    pub(crate) fn run_scalar_binary_f32(
        &self,
        ctx: &MetalContext,
        pipeline: &MtlPipeline,
        a: &[f32],
        b: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        self.run_binary(ctx, pipeline, a, b)
    }

    /// `op` に対応するコンパイル済みパイプラインを返す
    /// （[`Self::dispatch_binary_resident`] 専用の内部選択。ホスト版
    /// `run_add_f32`／`run_mul_f32` と同一カーネルを再利用するため bit
    /// 同一契約が成立する）。
    ///
    /// `BinaryElementwiseOp` は `#[non_exhaustive]`。未知 variant を
    /// `_ =>` で `add_f32` へフォールバックすると、将来 variant が
    /// 追加された際に「別の演算を代わりに計算して黙って成功する」
    /// fail-open になる（CUDA 側
    /// `elementwise.rs::function_for_binary` と同じ設計）。
    fn pipeline_for_binary(&self, op: BinaryElementwiseOp) -> Result<&MtlPipeline, MetalError> {
        match op {
            BinaryElementwiseOp::Add => Ok(&self.add_f32),
            BinaryElementwiseOp::Mul => Ok(&self.mul_f32),
            _ => Err(MetalError::UnsupportedElementwiseOp {
                detail: format!("unknown BinaryElementwiseOp variant: {op:?}"),
            }),
        }
    }

    /// [`Self::pipeline_for_binary`] の単項版。
    fn pipeline_for_unary(&self, op: UnaryElementwiseOp) -> Result<&MtlPipeline, MetalError> {
        match op {
            UnaryElementwiseOp::Relu => Ok(&self.relu_f32),
            UnaryElementwiseOp::Exp => Ok(&self.exp_f32),
            UnaryElementwiseOp::Tanh => Ok(&self.tanh_f32),
            _ => Err(MetalError::UnsupportedElementwiseOp {
                detail: format!("unknown UnaryElementwiseOp variant: {op:?}"),
            }),
        }
    }

    /// `a op b` を [`MetalBuffer`] 常駐のまま計算する（イシュー #1584。
    /// `tensor-core::BackendOps::binary_elementwise_device` の Metal
    /// 実装が呼ぶ）。CUDA 版（`backend-cuda::elementwise::
    /// launch_binary_resident`）と異なり、本メソッドは
    /// [`MetalContext::dispatch_sync`]（encode → `waitUntilCompleted`
    /// の同期版）を使う: Metal の encode-only（非同期・待たない）経路
    /// は失敗検出のために `*_tracked` 版・`failure_token` への登録が
    /// 必要になる設計上の要件があり（`linear_forward_device` が使う
    /// `encode_strided_bias_act_prepared` 系と同じ制約）、本イシューの
    /// スコープでは踏み込まない。そのため本 API は呼び出しごとに 1 回
    /// 同期する（H2D／D2H 相当の転送は発生しないが、CUDA 版の「同期点を
    /// 呼び出し元の `download` へ集約する」契約とは異なる）。
    pub(crate) fn dispatch_binary_resident(
        &self,
        ctx: &MetalContext,
        op: BinaryElementwiseOp,
        a: &MetalBuffer,
        b: &MetalBuffer,
        out: &MetalBuffer,
        numel: usize,
    ) -> Result<(), MetalError> {
        validate_elementwise_len(numel)?;
        // `a`／`b`／`out` の長さが `numel` と 1:1 対応することを明示検証
        // する（CUDA 版 `launch_binary_resident` と同じ検証）。
        if a.len() != numel || b.len() != numel || out.len() != numel {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "elementwise buffer length must equal numel: a_len={}, b_len={}, \
                     out_len={}, numel={numel}",
                    a.len(),
                    b.len(),
                    out.len()
                ),
            });
        }
        if numel == 0 {
            return Ok(());
        }
        let pipeline = self.pipeline_for_binary(op)?;
        ctx.dispatch_sync(|encoder| {
            encode_binary_dispatch(encoder, pipeline, a, b, out, numel as u32);
        })
    }

    /// [`Self::dispatch_binary_resident`] の単項版。
    pub(crate) fn dispatch_unary_resident(
        &self,
        ctx: &MetalContext,
        op: UnaryElementwiseOp,
        a: &MetalBuffer,
        out: &MetalBuffer,
        numel: usize,
    ) -> Result<(), MetalError> {
        validate_elementwise_len(numel)?;
        if a.len() != numel || out.len() != numel {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "elementwise buffer length must equal numel: a_len={}, out_len={}, numel={numel}",
                    a.len(),
                    out.len()
                ),
            });
        }
        if numel == 0 {
            return Ok(());
        }
        let pipeline = self.pipeline_for_unary(op)?;
        // `UnaryElementwiseOp`（`Relu`／`Exp`／`Tanh`）はいずれもペイロード
        // を持たないため空スライス（イシュー #1709 の payload 配線とは
        // 無関係。エンコード列は変更前と不変）。
        ctx.dispatch_sync(|encoder| {
            encode_unary_dispatch(encoder, pipeline, a, out, numel as u32, &[]);
        })
    }
}

impl MetalElementwise {
    /// [`Self::dispatch_unary_resident`] の encode-only・token 付き版
    /// （イシュー #2113。`ops.rs::gemm_resident_rhs_act` の Metal
    /// オーバーライドが gemm の直後に relu を同一バッチへ積むために使う）。
    ///
    /// **待たない**: `ctx.encode` でバッチへ登録するのみで `synchronize` は
    /// しない。呼び出し元が `ctx.synchronize()` と `token` 検査（fail-closed）を
    /// 行う契約。検証（`numel` の u32 上限・バッファ長 1:1・`numel == 0` の
    /// 早期 return）は [`Self::dispatch_unary_resident`] と同一（REQ-8・A03）で、
    /// カーネル側の境界チェックは変更しない。`a`／`out` は `resources` として
    /// バッチへ retain させる（GPU 完了前の解放防止）。
    pub(crate) fn encode_unary_resident_tracked(
        &self,
        ctx: &MetalContext,
        op: UnaryElementwiseOp,
        a: &MetalBuffer,
        out: &MetalBuffer,
        numel: usize,
        token: &fandhe_ai_tensor_core::DispatchFailureCell,
    ) -> Result<(), MetalError> {
        validate_elementwise_len(numel)?;
        if a.len() != numel || out.len() != numel {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "elementwise buffer length must equal numel: a_len={}, out_len={}, numel={numel}",
                    a.len(),
                    out.len()
                ),
            });
        }
        if numel == 0 {
            return Ok(());
        }
        let pipeline = self.pipeline_for_unary(op)?;
        ctx.encode(
            "elementwise_unary_resident",
            &[a.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_unary_dispatch(encoder, pipeline, a, out, numel as u32, &[]);
            },
        )
    }
}

impl MetalElementwise {
    /// ReLU backward マスク選択の encode-only・token 付き入口（イシュー #3218。
    /// `ops.rs::relu_backward_mask_device_impl` から呼ばれる）。
    ///
    /// **待たない**: `ctx.encode` でバッチへ登録するのみ。`token` は `encode` と
    /// 同一ロック区間で登録される（別スレッドの `synchronize` が先に失敗バッチを
    /// 回収しても fail-closed を保つため。設計 §5）。トークンなしの encode-only
    /// 入口は意図的に設けない。`plan` は `relu_mask_model::plan_relu_mask` で検証
    /// 済みであることが前提で、本関数は `g`／`mask`／`out` の長さが view 終端・
    /// 論理要素数と整合することを再確認する（REQ-8・A03）。
    pub(crate) fn encode_relu_mask_select_tracked(
        &self,
        ctx: &MetalContext,
        g: &MetalBuffer,
        mask: &MetalBuffer,
        out: &MetalBuffer,
        plan: &crate::relu_mask_model::ReluMaskPlan,
        token: &fandhe_ai_tensor_core::DispatchFailureCell,
    ) -> Result<(), MetalError> {
        validate_elementwise_len(plan.numel)?;
        let g_end = plan.g_off.checked_add(plan.numel);
        let mask_end = plan.mask_off.checked_add(plan.numel);
        let in_bounds = g_end.is_some_and(|e| e <= g.len())
            && mask_end.is_some_and(|e| e <= mask.len())
            && out.len() >= plan.numel;
        if !in_bounds {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "relu_mask_select buffer too short: g_len={}, mask_len={}, out_len={}, \
                     g_off={}, mask_off={}, numel={}",
                    g.len(),
                    mask.len(),
                    out.len(),
                    plan.g_off,
                    plan.mask_off,
                    plan.numel
                ),
            });
        }
        if plan.numel == 0 {
            return Ok(());
        }
        // `plan_relu_mask` が u32 範囲を保証済み。防御として変換失敗は型付きエラー。
        let to_u32 = |v: usize| {
            u32::try_from(v).map_err(|_| MetalError::InvalidElementwiseShape {
                detail: format!("relu_mask_select argument {v} exceeds u32"),
            })
        };
        let args = [
            to_u32(plan.numel)?,
            to_u32(plan.rows)?,
            to_u32(plan.cols)?,
            u32::from(plan.g_transposed),
            to_u32(plan.g_off)?,
            to_u32(plan.mask_off)?,
            to_u32(plan.g_off + plan.numel)?,
            to_u32(plan.mask_off + plan.numel)?,
        ];
        let pipeline = &self.relu_mask_select_f32;
        ctx.encode(
            "relu_mask_select_resident",
            &[g.raw(), mask.raw(), out.raw()],
            Some(token),
            |encoder| {
                encode_relu_mask_select_dispatch(encoder, pipeline, g, mask, out, &args);
            },
        )
    }
}

/// `ew_relu_mask_select_f32` のエンコード（バッファ index 0〜2・`uint` 引数
/// index 3〜10・ディスパッチ）。`encoder_args` の既存ヘルパだけで結線し、
/// view 起点は `setBuffer` のバイトオフセットではなくカーネル引数
/// （`g_off`／`mask_off`）で渡す（新規 `unsafe` を増やさないため）。
/// `args` の順序は `shaders/elementwise.metal` の宣言順
/// （`numel`・`rows_l`・`cols_l`・`g_transposed`・`g_off`・`mask_off`・
/// `g_end`・`mask_end`）と一致させる。
fn encode_relu_mask_select_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    g: &MetalBuffer,
    mask: &MetalBuffer,
    out: &MetalBuffer,
    args: &[u32; 8],
) {
    encoder.setComputePipelineState(pipeline);
    crate::encoder_args::set_buffer_arg(encoder, g.raw(), 0);
    crate::encoder_args::set_buffer_arg(encoder, mask.raw(), 1);
    crate::encoder_args::set_buffer_arg(encoder, out.raw(), 2);
    crate::encoder_args::set_u32_args(encoder, args, 3);
    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(args[0]);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `numel` に対する grid/threadgroup サイズを構築する（`div_ceil` による
/// 末尾ブロックの余剰スレッドはカーネル内境界チェックに委ねる契約。REQ-8。
/// `crate::gemm` の `THREADGROUP_SIDE`／grid 計算と同じ考え方の 1 次元版）。
fn ew_dispatch_sizes(numel: u32) -> (MTLSize, MTLSize) {
    let threads_per_tg = MTLSize {
        width: EW_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let groups = (numel as usize).div_ceil(EW_THREADGROUP_WIDTH);
    let threadgroups = MTLSize {
        width: groups,
        height: 1,
        depth: 1,
    };
    (threadgroups, threads_per_tg)
}

/// 二項カーネル共通のエンコード（バッファ結線 index 0〜2・`numel`
/// index 3・ディスパッチ）。[`MetalElementwise::run_binary`] が
/// [`MetalContext::dispatch_sync`] のクロージャから呼ぶ。
fn encode_binary_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    numel: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: FFI 境界 1/2。`setBuffer_offset_atIndex` は生存中の
    // `MTLBuffer` への参照を保持するのみで即座に読み書きしない
    // （`crate::gemm::encode_dispatch` の同種コメント参照）。`a_buf`／
    // `b_buf`／`out_buf` は呼び出し元 `ctx.dispatch_sync` が完了するまで
    // 生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 2);
    }

    // SAFETY: FFI 境界 2/2。`setBytes_length_atIndex` は指定ポインタから
    // 指定バイト数を即座に複製する。`numel` はローカル変数でありポインタは
    // 本呼び出し中生存し、長さは `size_of::<u32>()` と一致する
    // （`shaders/elementwise.metal` の `constant uint& numel` 宣言と型を
    // 揃える）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            3,
        );
    }

    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// broadcast 二項カーネルのエンコード（buffer 0〜2・`numel` 3・`rank` 4・
/// `out_shape`／`a_strides`／`b_strides` 5〜7 の各 8 要素 u32 配列）。
fn encode_broadcast_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    plan: &BroadcastBinaryPlan,
) {
    encoder.setComputePipelineState(pipeline);
    crate::encoder_args::set_buffer_arg(encoder, a_buf.raw(), 0);
    crate::encoder_args::set_buffer_arg(encoder, b_buf.raw(), 1);
    crate::encoder_args::set_buffer_arg(encoder, out_buf.raw(), 2);
    crate::encoder_args::set_u32_arg(encoder, plan.numel() as u32, 3);
    crate::encoder_args::set_u32_arg(encoder, plan.rank() as u32, 4);
    for (arr, index) in [
        (plan.out_shape(), 5usize),
        (plan.a_strides(), 6),
        (plan.b_strides(), 7),
    ] {
        // SAFETY: `setBytes_length_atIndex` は指定バイト数を即座に複製する。`arr` は
        // 本呼び出し中生存し、長さは `[u32; 8]` のバイト数と一致する
        // （MSL の `constant uint*` 宣言と同型）。
        unsafe {
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(arr).cast(),
                std::mem::size_of_val(arr),
                index,
            );
        }
    }
    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(plan.numel() as u32);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// 単項カーネル共通のエンコード（バッファ結線 index 0〜1・`numel`
/// index 2・ディスパッチ）。[`encode_binary_dispatch`] と同一構造だが
/// バッファ引数が 1 つ少ないため index が 1 つずつ前へずれる
/// （`shaders/elementwise.metal` の `ew_relu_f32`／`ew_exp_f32`／
/// `ew_tanh_f32` のバッファ宣言と一致させる）。
///
/// `payload`（イシュー #1709 追加）は `numel`（index 2）の後ろへ
/// `constant float& p0 [[buffer(3)]]`／`p1 [[buffer(4)]]` として順に
/// 結線する（`crate::scalar_op_source::unary_kernel_source` が生成する
/// ペイロードあり kind〈`Clamp`〉の宣言と一致させる）。空スライス
/// （既存 `run_relu_f32`／`run_exp_f32`／`run_tanh_f32`・
/// `dispatch_unary_resident` の呼び出し）はこのループが 0 回になり
/// エンコード列は変更前と完全に不変＝bit 同一（非後退契約）。
fn encode_unary_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    numel: u32,
    payload: &[f32],
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_binary_dispatch` と同一の根拠（該当コメント参照）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
    }

    // SAFETY: `encode_binary_dispatch` と同一の根拠（該当コメント参照）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            2,
        );
    }

    // SAFETY: `p` はループ内のローカル参照でありポインタは
    // `setBytes_length_atIndex` 呼び出し中生存し、長さは
    // `size_of::<f32>()` と一致する（`encode_binary_scalar_dispatch` の
    // `value` と同一の根拠。`unary_kernel_source` が宣言する
    // `constant float& p0`／`p1` と型を揃える）。
    for (i, p) in payload.iter().enumerate() {
        unsafe {
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(p).cast(),
                std::mem::size_of::<f32>(),
                3 + i,
            );
        }
    }

    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// 3 項カーネル共通のエンコード（`where_cond` 専用。イシュー #1637）。
/// [`encode_binary_dispatch`] と同一構造で `cond`／`a`／`b` の 3 入力
/// バッファを index 0〜2、`out` を index 3、`numel` を index 4 へ結線
/// する（`shaders/elementwise.metal::ew_where_f32` のバッファ宣言と
/// 一致させる）。
fn encode_ternary_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    cond_buf: &MetalBuffer,
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    numel: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_binary_dispatch` と同一の根拠（該当コメント参照）。
    // `cond_buf`／`a_buf`／`b_buf`／`out_buf` は呼び出し元
    // `ctx.dispatch_sync` が完了するまで生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(cond_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 3);
    }

    // SAFETY: `encode_binary_dispatch` と同一の根拠。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
    }

    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// 二項＋スカラー演算共通のエンコード（`masked_fill` 専用。イシュー
/// #1637）。`x`／`mask` を index 0〜1、`out` を index 2、`value`
/// （スカラー f32）を index 3、`numel` を index 4 へ結線する
/// （`shaders/elementwise.metal::ew_masked_fill_f32` のバッファ宣言と
/// 一致させる）。
fn encode_binary_scalar_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    x_buf: &MetalBuffer,
    mask_buf: &MetalBuffer,
    out_buf: &MetalBuffer,
    value: f32,
    numel: u32,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_binary_dispatch` と同一の根拠。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(mask_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 2);
    }

    // SAFETY: `value`／`numel` はローカル変数でありポインタは本呼び出し
    // 中生存し、長さはそれぞれ `size_of::<f32>()`／`size_of::<u32>()`
    // と一致する（`encode_binary_dispatch` と同一の根拠。`shaders/
    // elementwise.metal` の `constant float& value`／`constant uint&
    // numel` 宣言と型を揃える）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&value).cast(),
            std::mem::size_of::<f32>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            4,
        );
    }

    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// N 引数カーネル共通のエンコード（GPU `run_fused` の elementwise
/// allowlist 融合カーネル専用。区分 B-1・イシュー #2085）。
/// [`encode_binary_dispatch`]／[`encode_unary_dispatch`] と同一構造だが
/// 葉入力の本数（`leaf_bufs.len()`）が呼び出しごとに可変なため、
/// バッファ結線を `for` ループで行う。`out` を index `leaf_bufs.len()`、
/// `numel` を index `leaf_bufs.len() + 1` へ結線する
/// （`fused_elementwise_source.rs::generate_source` が宣言する
/// `[[buffer(i)]]` 番号と一致させる）。呼び出し元は `objc2` 系 FFI に
/// 触れない `crate::fused_elementwise`（Linux でも単体テスト可能な
/// allowlist 判定）を経て、本関数（macOS 限定・`ops.rs` からのみ到達）
/// でのみディスパッチを行う（役割分担は `lib.rs::fused_elementwise`
/// モジュール登録コメント参照）。
pub(crate) fn encode_nary_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    leaf_bufs: &[&MetalBuffer],
    out_buf: &MetalBuffer,
    numel: u32,
) {
    // Metal の buffer 引数スロットは index 0..=30（31 個）。最大 index は
    // numel の `leaf_bufs.len() + 1` なので `leaf_bufs.len() + 1 < 31` が
    // 必要。上流 `match_elementwise_plan` が葉数を 13 以下に制限しており
    // 通常到達しない前提を debug ビルドで検査する（独立監査 P2。
    // `docs/facade-graph-tier-b-optin-exposure-decision.md` §13.4）。
    debug_assert!(leaf_bufs.len() + 1 < 31);
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_binary_dispatch` と同一の根拠（該当コメント参照）。
    // `leaf_bufs` の各要素・`out_buf` は呼び出し元 `ctx.dispatch_sync` が
    // 完了するまで生存する。buffer index は 0..=`leaf_bufs.len() + 1` で、
    // 上記のとおり Metal のスロット上限 31 未満に収まる前提
    // （release ではこの前提を上流の葉数上限 13 が担保する）。
    for (i, buf) in leaf_bufs.iter().enumerate() {
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(buf.raw()), 0, i);
        }
    }
    let out_index = leaf_bufs.len();
    let numel_index = leaf_bufs.len() + 1;
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, out_index);
    }

    // SAFETY: `encode_binary_dispatch` と同一の根拠。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&numel).cast(),
            std::mem::size_of::<u32>(),
            numel_index,
        );
    }

    let (threadgroups, threads_per_tg) = ew_dispatch_sizes(numel);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// N 引数演算共通の起動手続き（GPU `run_fused` の elementwise
/// allowlist 融合カーネル専用。[`encode_nary_dispatch`] を呼ぶだけの
/// 薄いラッパー。CUDA 側 `elementwise.rs::launch_nary` と同型）。
/// `leaves` は全て同一長であること（不一致は
/// [`MetalError::InvalidElementwiseShape`]）。
pub(crate) fn run_fused_nary(
    ctx: &MetalContext,
    pipeline: &MtlPipeline,
    leaves: &[&[f32]],
) -> Result<Vec<f32>, MetalError> {
    let numel = leaves.first().map_or(0, |s| s.len());
    for (i, l) in leaves.iter().enumerate() {
        if l.len() != numel {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "fused elementwise leaf length mismatch: leaf[{i}].len()={}, expected \
                     {numel} (leaf[0])",
                    l.len()
                ),
            });
        }
    }
    validate_elementwise_len(numel)?;
    if numel == 0 {
        return Ok(Vec::new());
    }

    let mut leaf_bufs: Vec<MetalBuffer> = Vec::with_capacity(leaves.len());
    for l in leaves {
        leaf_bufs.push(MetalBuffer::new_with_data(ctx, l)?);
    }
    let out_buf = MetalBuffer::alloc_uninit_pooled(ctx, numel)?;

    let leaf_refs: Vec<&MetalBuffer> = leaf_bufs.iter().collect();
    ctx.dispatch_sync(|encoder| {
        encode_nary_dispatch(encoder, pipeline, &leaf_refs, &out_buf, numel as u32);
    })?;

    Ok(out_buf.read_to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_elementwise_binary_dims_accepts_matching_lengths() {
        assert!(validate_elementwise_binary_dims(4, 4).is_ok());
    }

    #[test]
    fn validate_elementwise_binary_dims_rejects_length_mismatch() {
        let err = validate_elementwise_binary_dims(4, 5).unwrap_err();
        assert!(matches!(err, MetalError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_len_accepts_small_len() {
        assert!(validate_elementwise_len(4).is_ok());
    }

    #[test]
    fn validate_elementwise_len_rejects_len_exceeding_u32() {
        let err = validate_elementwise_len(u32::MAX as usize + 1).unwrap_err();
        assert!(matches!(err, MetalError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_binary_dims_rejects_len_exceeding_u32_even_when_matching() {
        let len = u32::MAX as usize + 1;
        let err = validate_elementwise_binary_dims(len, len).unwrap_err();
        assert!(matches!(err, MetalError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn ew_dispatch_sizes_covers_all_elements_with_div_ceil() {
        let (threadgroups, threads_per_tg) = ew_dispatch_sizes(EW_THREADGROUP_WIDTH as u32 + 1);
        assert_eq!(threads_per_tg.width, EW_THREADGROUP_WIDTH);
        assert_eq!(threadgroups.width, 2);
    }

    #[test]
    fn validate_elementwise_ternary_dims_accepts_matching_lengths() {
        assert!(validate_elementwise_ternary_dims(4, 4, 4).is_ok());
    }

    #[test]
    fn validate_elementwise_ternary_dims_rejects_cond_mismatch() {
        let err = validate_elementwise_ternary_dims(4, 4, 5).unwrap_err();
        assert!(matches!(err, MetalError::InvalidElementwiseShape { .. }));
    }

    #[test]
    fn validate_elementwise_ternary_dims_rejects_a_mismatch() {
        let err = validate_elementwise_ternary_dims(4, 5, 4).unwrap_err();
        assert!(matches!(err, MetalError::InvalidElementwiseShape { .. }));
    }
}
/// `encode_relu_mask_select_tracked` の encode-only／failure_token 登録の実機
/// テスト（イシュー #3218）。専用 `MetalContext` を使い、共有 context を使う
/// 他テストのバッチと干渉しない。
#[cfg(all(test, target_os = "macos"))]
mod relu_mask_encode_tests {
    use super::*;
    use crate::relu_mask_model::{plan_relu_mask, relu_mask_select_host_model};
    use fandhe_ai_tensor_core::{DeviceMatrixLayout, DispatchFailureCell};

    /// encode-only 版が (1) 待たず (2) token を `encode` と同一ロック区間で
    /// バッチへ登録し、(3) 後続 `synchronize` 後の結果がホストモデルと bit
    /// 一致することを確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn tracked_encode_registers_token_without_waiting() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        let ew = MetalElementwise::new(&ctx).expect("elementwise pipelines");
        let (r, c) = (7usize, 13usize);
        let n = r * c;
        let g: Vec<f32> = (0..n)
            .map(|i| {
                if i.is_multiple_of(11) {
                    f32::NAN
                } else {
                    i as f32 - 40.0
                }
            })
            .collect();
        let m: Vec<f32> = (0..n)
            .map(|i| {
                if i.is_multiple_of(7) {
                    f32::NAN
                } else {
                    (i as f32 - 30.0) * 0.5
                }
            })
            .collect();
        let g_buf = MetalBuffer::new_with_data(&ctx, &g).expect("g");
        let m_buf = MetalBuffer::new_with_data(&ctx, &m).expect("mask");
        let out = MetalBuffer::new_zeroed(&ctx, n).expect("out");
        let plan = plan_relu_mask(&[r, c], 0, DeviceMatrixLayout::RowMajor, &[r, c], 0).unwrap();
        let token = DispatchFailureCell::new();

        let before = ctx.diagnostic_batch_counters();
        ew.encode_relu_mask_select_tracked(&ctx, &g_buf, &m_buf, &out, &plan, &token)
            .expect("encode");
        let after = ctx.diagnostic_batch_counters();

        assert_eq!(ctx.open_batch_token_count().unwrap(), 1);
        assert_eq!(after.encode_calls, before.encode_calls + 1);
        assert_eq!(after.wait_until_completed, before.wait_until_completed);

        ctx.synchronize().expect("synchronize");
        assert!(!token.is_set());
        let want = relu_mask_select_host_model(&plan, &g, &m).unwrap();
        let got = out.read_to_vec();
        for (i, (a, e)) in got.iter().zip(&want).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "idx {i}");
            } else {
                assert_eq!(a.to_bits(), e.to_bits(), "idx {i}");
            }
        }
    }
}
