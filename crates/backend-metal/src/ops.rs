//! Metal バックエンドの `BackendOps` 実装。
//!
//! `fandhe_ai_tensor_core::backend_ops::BackendOps` の Metal 実装。GEMM は既定で `gemm::MetalGemm::dispatch_auto`
//! （動的タイル選択済み）へ委譲する（既存カーネル・許容誤差・境界検査には触れない）。`dispatch_auto` は内部に split-K 2 パス経路の
//! 本番結線ゲート（`self.split_k_auto_enabled`〈既定 `true` 固定〉・`SPLIT_K_NUMERIC_CONTRACT_APPROVED`・実行時トグル
//! `crate::split_k_runtime::split_k_enabled()`〈既定 `true`〉）を持つが、`gemm` メソッドは `dispatch_auto` を呼ぶのみでゲートの
//! 状態を意識しない（トグルを `false` にすると結線前と bit 同一の classic 経路。`docs/backend-metal-splitk-decision.md` §5）。
//! 片側のみが転置 view（NT/TN。`autodiff::grad` の VJP が `transpose2d` した勾配を渡す形状）の場合は
//! `gemm::MetalGemm::dispatch_strided_bias_act_prepared`（classic strided カーネル）へ結線し、ホスト側の転置再パックコピーを省く
//! （NN・TT・分類不能形状は `contiguous()` + `dispatch_auto` の bit 同一経路。数値契約は
//! `docs/matmul-vjp-zero-copy-decision.md` §4.4）。elementwise（`add`／`mul`／`relu`／`exp`／`tanh`）は
//! `elementwise::MetalElementwise`、汎用 reduction の `sum`／`min`／`max` は `reduce::MetalReduce` へ委譲する。
//!
//! `cfg(target_os = "macos")` 限定（`objc2`／`objc2-foundation`／`objc2-metal` と同じ cfg 境界。`.claude/rules/deps-policy.md`）。
//! 非 macOS 環境ではこのファイル自体がコンパイル対象に入らない（`lib.rs` の cfg 境界と整合。`device.rs` と同方針）。
//!
//! `f16` の [`fandhe_ai_tensor_core::TypedOps<half::f16>`] 実装は `crate::typed_f16` に置く
//! （`typed_ops_f16` accessor はこのファイルで結線する）。

use fandhe_ai_tensor_core::buffer::{DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{
    Activation, BackendOps, BatchNormTrainOutput, BceKind, BinaryElementwiseOp, Conv2dParams,
    DType, DispatchFailureCell, FusionPlan, GruBackwardOutput, GruPointwiseOutput, HuberKind,
    InterpolateMode, KlDivTarget, LayerNormBackwardOutput, LstmPointwiseOutput, MatrixNormOrd,
    MseReduction, PagedAttentionArgs, PagedKvLayout, Pool2dParams, QrFactors, ScalarBinaryOp,
    ScalarUnaryOp, ScatterReduce, ShapeError, SvdFactors, Tensor, UnaryElementwiseOp,
    adaptive_pool2d_out_shape, batch_norm_layout, gather_out_shape, im2col_out_shape,
    interpolate_out_shape_for_mode, one_hot_out_shape, pad_out_shape, pool2d_out_shape,
    reduce_out_shape, require_same_shape, row_norm_layout, row_softmax_layout, scatter_out_shape,
    sort_out_shape, topk_out_shape, validate_paged_attention, validate_paged_kv_append,
};

use crate::broadcast_elementwise_model::{BcastOp, plan_broadcast_binary};
use crate::context::MetalContext;
use crate::context_cache;
use crate::elementwise::MetalElementwise;
use crate::error::MetalError;
use crate::fused_elementwise::{
    ElementwiseProgram, gpu_elementwise_fusion_enabled, match_elementwise_plan,
};
use crate::fused_elementwise_source::{self, FUSED_EW_FUNCTION_NAME};
use crate::gather_scatter_model::{GS_MAX_RANK, validate_index_range, validate_shapes_fit_u32};
use crate::layout::{self, MatrixLayout};
use crate::memory::{MetalBufferHandle, MetalMemory, map_metal_error};
use crate::row_kernel::{self, plan_dtype_is_f32};

/// 融合 conv プールの装置・切り替えの条件（順伝播と形の問い合わせが共有する）。
pub(crate) fn fused_pool_device_enabled(ctx: &crate::context::MetalContext) -> bool {
    ctx.caps().metal_apple7_supported
        && crate::conv_simdgroup_runtime::enabled()
        && crate::conv_forward_resident_runtime::conv_forward_resident_enabled()
}

/// `scan_model::plan_scan`（Metal `cumsum`／`cumprod` の起動前ホスト側検証）のエラーを `BackendOps::cumsum`／`cumprod` の
/// 戻り値へ変換する。唯一の variant `SizeLimitExceeded`（`lanes`／`axis_len`／`inner` がカーネル `uint` 引数の範囲
/// 〈`u32::MAX`〉を超過）を `BackendError::Unsupported` へ写像し、`Var::cumsum`／`cumprod` のホストフォールバック
/// （`eval::cumsum_along`／`cumprod_along`）へ委ねる（CUDA `ops.rs::map_scan_error`・Metal `map_sort_prepare_error` と同型）。
/// 要素数積の `usize` オーバーフローは本関数の対象外で、`run_scan` が `checked_numel` で `ShapeMismatch` として先に拒否する。
fn map_scan_prepare_error(err: crate::scan_model::ScanPrepareError) -> BackendError {
    match err {
        crate::scan_model::ScanPrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(err.to_string())
        }
    }
}

/// `crate::reduce_model::{plan_reduce_all, plan_reduce_axis}`（`ops::
/// MetalBackendOps::sum` が起動前に呼ぶ。イシュー #1896）のエラーを
/// `BackendOps::sum` の戻り値へ変換する。唯一の variant
/// `SizeLimitExceeded`（`numel`／`num_chunks`〈全要素〉または
/// `lanes`／`axis_len`／`inner`〈単一軸〉がカーネル `uint` 引数の範囲
/// 〈`u32::MAX`〉を超過、または中間積が `usize` をオーバーフロー）を
/// `BackendError::Unsupported` へ写像する。`Var::sum` 自体はホスト
/// フォールバックを持たない（`docs/backend-metal-reduce-sum-design.md`
/// §10「`Var::sum` ホストフォールバックの設計判断」段階 0）ため、
/// 本エラーは `AutodiffError::Backend(Unsupported)` として呼び出し元
/// へそのまま伝播する（`map_scan_prepare_error`・CUDA
/// `ops.rs::map_reduce_error` とは異なり、Metal 側は `TypedOps<f16|
/// bf16>::sum` の f32 経路委譲・`Op::Mean` 再計算からも到達するが、
/// いずれもこのサイズ上限に実用上到達しない〈f32 で 16 GiB 超〉）。
fn map_reduce_prepare_error(err: crate::reduce_model::ReducePrepareError) -> BackendError {
    match err {
        crate::reduce_model::ReducePrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(err.to_string())
        }
    }
}

/// `argmax`／`argmin`（イシュー #1951）共通の実装。`kind` で切替える
/// 以外は完全に対称（`fandhe_ai_backend_cpu::reduction::{argmax,
/// argmin}` の CPU 側実装と同じ構成方針）。エラー契約・段取りは
/// `MetalBackendOps::argmax`／`argmin` doc 参照。
fn metal_argext(
    a: &Tensor<f32>,
    dim: Option<usize>,
    kind: crate::reduce::ArgExtKind,
) -> Result<Tensor<i32>, BackendError> {
    let op_name = match kind {
        crate::reduce::ArgExtKind::Max => "argmax",
        crate::reduce::ArgExtKind::Min => "argmin",
    };
    let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
    let shape = a.shape().to_vec();

    if shape.contains(&0) {
        if dim.is_none() {
            // `numel == 0`: CPU `reduction::argmax`／`argmin` は単位元を
            // 持たないため `EmptyReduction` を返す。`reduce_error_to_
            // backend_error` の `"argmax"`／`"argmin"` は `else` 分岐
            // （`KernelLaunchFailed`）に落ちるため、ここでも同じ分類へ
            // 直接写像する（同一形状に対し CPU／Metal で同じエラー
            // 分類になることを保証する）。
            return Err(BackendError::KernelLaunchFailed(format!(
                "empty reduction for op \"{op_name}\""
            )));
        }
        if out_shape.contains(&0) {
            // 空出力（`dim` 以外のいずれかの軸が 0）: 添字も 0 件。
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        // `dim=Some(axis)` かつ `shape[axis]==0` のみ（他軸は非零）:
        // 空縮約でありエラー（CPU と同じ `EmptyReduction` 相当）。
        return Err(BackendError::KernelLaunchFailed(format!(
            "empty reduction for op \"{op_name}\""
        )));
    }

    let numel =
        crate::gather_scatter_model::checked_numel(&shape).map_err(BackendError::ShapeMismatch)?;

    // カーネル `uint`／`i32` 引数の上限超過を、デバイス初期化
    // （`context_cache::cached_context`）より前に先出しして検査する。
    // `Var::argmax`／`argmin` はホスト参照実装（`eval::argmax`／
    // `argmin`）へのフォールバックを持つため、この `Unsupported` は
    // ホストへ迂回される（`sum` とは異なる）。
    let axis_plan = match dim {
        None => {
            crate::reduce_model::plan_argext_all(numel).map_err(map_reduce_prepare_error)?;
            None
        }
        Some(axis) => Some(
            crate::reduce_model::plan_argext_axis(&shape, axis)
                .map_err(map_reduce_prepare_error)?,
        ),
    };

    let a_owned = a.contiguous();
    let a_slice = a_owned.as_slice().ok_or_else(|| {
        BackendError::KernelLaunchFailed(format!("{op_name}: input not contiguous"))
    })?;

    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let reduce = context_cache::cached_reduce(&ctx)
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

    let data: Vec<i32> = match axis_plan {
        None => {
            let value = reduce
                .run_arg_all_f32(&ctx, a_slice, kind)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
            vec![value]
        }
        Some(plan) => reduce
            .run_arg_axis_f32(&ctx, a_slice, plan.outer, plan.axis_len, plan.inner, kind)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?,
    };
    Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
}

/// `sort_model::SortPrepareError` を `BackendError` へ写像する（`ops.rs::sort`／`topk` から呼ばれる。CUDA 側
/// `map_sort_error` と同型）: `SizeLimitExceeded`（合成キー配列長がバックエンド固有上限を超過）のみ `Unsupported` として
/// ホストフォールバックへ委ねる。`DimSizeTooLarge`（`dim_size` がカーネル引数型の範囲〈`i32::MAX`〉を超過）は
/// `ShapeMismatch(ShapeError::IndexRangeOverflow)` へ写像する（CPU 参照実装 `backend-cpu::sort_topk` が同じ状況で返す
/// variant に合わせる。CUDA 側 `CudaError::SortDimSizeTooLarge` も同型）。
fn map_sort_prepare_error(err: crate::sort_model::SortPrepareError) -> BackendError {
    match err {
        crate::sort_model::SortPrepareError::SizeLimitExceeded { .. } => {
            BackendError::Unsupported(err.to_string())
        }
        crate::sort_model::SortPrepareError::DimSizeTooLarge { dim_size } => {
            BackendError::ShapeMismatch(ShapeError::IndexRangeOverflow { index: dim_size })
        }
    }
}

std::thread_local! {
    /// [`MetalBackendOps::gemm_resident_lhs`]／[`MetalBackendOps::
    /// gemm_resident_rhs`] が「転置 view の zero-repack 経路」に乗れず
    /// `Tensor::contiguous()`（ホスト側転置コピー）へフォールバックした
    /// 回数（イシュー #1040。`gemm::BIAS_ACT_FUSED_LAUNCH_COUNT` と同型の
    /// 可観測点）。`crate::layout::classify_2d` が `None` を返す入力
    /// （stride 0 のブロードキャスト等の非対応形状）のみがこのフォール
    /// バックへ到達する。`pub(crate)`（`gemm::BIAS_ACT_FUSED_LAUNCH_COUNT`
    /// と同じ可視性方針。クレート境界外の `tests/gemm_resident_parity.rs`
    /// からは参照できないため、「フォールバック非経由」の確認は本ファイル
    /// 内の `#[cfg(test)]` クレート内テスト（macOS 実機・`#[ignore]`）に
    /// 委ね、外部テストファイルは数値一致のみを検証する契約とする）。
    pub(crate) static RESIDENT_HOST_REPACK_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };

    /// [`MetalBackendOps::gemm`] が NT/TN の strided 入口
    /// （`gemm_strided_nt_tn`）に乗れず `Tensor::contiguous()`
    /// （ホスト側転置コピー）へフォールバックした回数（イシュー #1215。
    /// `RESIDENT_HOST_REPACK_COUNT` と同型の可観測点だが対象メソッドが
    /// 異なるため独立カウンタとする。TT（両方転置）・`classify_2d` が
    /// `None` を返す入力〈stride 0 のブロードキャスト等〉が実際に
    /// `contiguous()` を要した場合（＝元から contiguous でなかった
    /// オペランド）にのみ本カウンタを増やす。両オペランドとも
    /// contiguous な NN（`VJP` が渡す通常の非転置入力）は増えないが、
    /// 両方とも `transposed: false` に分類されるが非 contiguous な
    /// 行優先 view（`ld > cols` の narrow 等）は本経路（従来
    /// `contiguous()` + `dispatch_auto`）に落ちるため増加しうる
    /// （`gemm` 内の `!a.is_contiguous()`／`!b.is_contiguous()`
    /// ガード参照）。`backend-cuda::ops::
    /// GEMM_HOST_REPACK_COUNT`〈イシュー #1214〉と同名・同意図の
    /// クロスバックエンド可観測点。`pub(crate)`（`RESIDENT_HOST_REPACK_COUNT`
    /// と同じ可視性方針。クレート境界外テストは数値一致のみ検証する）。
    pub(crate) static GEMM_HOST_REPACK_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };

    /// `gemm_batched` が view 経路に乗れず、オペランドをホストで実体化した回数
    /// （非 contiguous の並べ直し・バッチ broadcast の複製の両方。イシュー #4824）。
    pub(crate) static GEMM_BATCHED_HOST_MATERIALIZE_COUNT: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    /// 上記で実体化したバイト数（`batch_len * rows * cols * 4`。飽和加算）。
    pub(crate) static GEMM_BATCHED_HOST_MATERIALIZE_BYTES: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

/// `gemm_batched` の 1 オペランドを upload し、レイアウトとバッチオフセット記述を返す（イシュー #4824）。
///
/// `[batch.., rows, cols]` へ zero-copy で broadcast した view が `layout::batched_operand_view` で
/// 分類でき `as_view_slice` を借用できるなら、ホストで実体化せず借用スライスを upload する。
/// それ以外は従来どおり `normalize_batched_operand`（実体化）して NN レイアウトで渡し、
/// 実体化した回数・バイト数を計上する。
fn upload_batched_operand(
    mem: &MetalMemory,
    operand: &Tensor<f32>,
    batch_shape: &[usize],
    rows: usize,
    cols: usize,
) -> Result<
    (
        fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        layout::BatchedOperandView,
    ),
    BackendError,
> {
    let batch_len: usize = batch_shape.iter().product();
    let materialized_len = batch_len
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols));
    if let Some(materialized_len) = materialized_len {
        let mut full = Vec::with_capacity(batch_shape.len() + 2);
        full.extend_from_slice(batch_shape);
        full.extend([rows, cols]);
        if let Ok(view) = operand.broadcast_to(&full)
            && let Some(slice) = view.as_view_slice()
            && let Some(desc) = layout::batched_operand_view(
                view.shape(),
                view.strides(),
                rows,
                cols,
                slice.len(),
                materialized_len,
            )
        {
            let dev_buf = mem
                .upload_view(slice, view.shape())
                .map_err(map_metal_error)?;
            return Ok((dev_buf, desc));
        }
    }
    if !operand.is_contiguous() {
        GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
    }
    let norm = fandhe_ai_tensor_core::normalize_batched_operand(operand, batch_shape, rows, cols)?;
    let rank = operand.shape().len();
    let copied = !operand.is_contiguous() || operand.shape()[..rank - 2] != *batch_shape;
    if copied {
        let bytes = (batch_len as u64)
            .saturating_mul(rows as u64)
            .saturating_mul(cols as u64)
            .saturating_mul(4);
        GEMM_BATCHED_HOST_MATERIALIZE_COUNT.with(|c| c.set(c.get() + 1));
        GEMM_BATCHED_HOST_MATERIALIZE_BYTES.with(|c| c.set(c.get().saturating_add(bytes)));
    }
    let dev_buf = mem.upload(&norm)?;
    let desc = layout::BatchedOperandView {
        layout: MatrixLayout {
            rows,
            cols,
            ld: cols,
            transposed: false,
        },
        batch_shape: vec![batch_len],
        batch_strides: vec![rows * cols],
    };
    Ok((dev_buf, desc))
}

/// GEMM オペランド 1 個をアップロードする（イシュー #1040）。
/// `layout::classify_2d` が分類できる view（行優先 contiguous・転置
/// view のいずれか）は [`MetalMemory::upload_view`] 経由で
/// `Tensor::as_view_slice`（借用）をそのままアップロードし、ホスト側の
/// 転置コピーを発生させない。分類できない形状（stride 0 の
/// ブロードキャスト等）のみ、従来どおり `MemoryOps::upload`
/// （`Tensor::contiguous()` 経由）へフォールバックし
/// [`RESIDENT_HOST_REPACK_COUNT`] を増やす。
///
/// 戻り値の [`MatrixLayout`] は `dispatch_strided_bias_act_prepared` へ
/// そのまま渡す（フォールバック時は `contiguous()` 後の実際の行優先
/// 形状に対応する NN レイアウトを返す）。
fn upload_operand_for_resident_gemm(
    mem: &MetalMemory,
    tensor: &Tensor<f32>,
) -> Result<
    (
        fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        MatrixLayout,
    ),
    BackendError,
> {
    if let Some(layout) = layout::classify_2d(tensor.shape(), tensor.strides())
        && let Some(slice) = tensor.as_view_slice()
    {
        let dev_buf = mem
            .upload_view(slice, tensor.shape())
            .map_err(map_metal_error)?;
        return Ok((dev_buf, layout));
    }
    RESIDENT_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
    let dev_buf = mem.upload(tensor)?;
    let (rows, cols) = (tensor.shape()[0], tensor.shape()[1]);
    let layout = MatrixLayout {
        rows,
        cols,
        ld: cols,
        transposed: false,
    };
    Ok((dev_buf, layout))
}

/// RNN／LSTM／GRU セル演算の入口検査: `shape` が rank-2 であることを検証する（`backend-cpu::ops::require_rank2`・
/// `backend-cuda::ops::require_rank2_cell` と同型）。平坦化後の要素数一致だけでは異形状の取り違えを検出できないため、
/// `lstm_pointwise`／`lstm_hidden_backward`／`lstm_cell_backward`／`gru_pointwise`／`gru_backward` の各エントリで使う。
fn require_rank2_cell(shape: &[usize]) -> Result<(), BackendError> {
    if shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        }));
    }
    Ok(())
}

/// `.contiguous()`（内部で無検査の `Vec::with_capacity(numel)` を呼ぶ）を呼び出す前に、要素型 `T` 換算のバイトサイズが
/// `Vec` の allocation 上限（`isize::MAX` バイト）に収まるか検査する（`fandhe_ai_tensor_core::tensor::checked_numel_for::<T>`
/// と同型の独立複製。同関数は `pub(crate)` でクレートを跨いで共有できないため）。`interpolate` は巨大な `broadcast_to` view を
/// 小さい `size` へ縮小できてしまう（forward 契約は出力 shape のみを検査する）ため、要素数積が `usize` に収まっても
/// `numel * size_of::<T>() > isize::MAX` となり、`.contiguous()` が capacity overflow panic しうる。本番経路 panic 禁止規約
/// `.claude/rules/coding-rust.md` に反するため、`.contiguous()` 直前に本関数で確保前検査する。型パラメータ `T` は
/// `cast` の複数要素型（`f32`／`i32`／`i64`／`bool`）に対応するため。
pub(crate) fn checked_bytes_for<T>(shape: &[usize]) -> Result<(), ShapeError> {
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(ShapeError::ElementCountOverflow)?;
    let elem_size = std::mem::size_of::<T>();
    if elem_size > 0 {
        let bytes = numel
            .checked_mul(elem_size)
            .ok_or(ShapeError::ElementCountOverflow)?;
        if bytes > isize::MAX as usize {
            return Err(ShapeError::ElementCountOverflow);
        }
    }
    Ok(())
}

/// `interpolate.rs::MetalInterpolate::run_nearest_f32` のエラーを `BackendOps::interpolate` の戻り値へ変換する。
///
/// `run_nearest_f32` は自身の独立検査（`interpolate_model::validate_interpolate_launch`。モジュール doc 参照）に失敗すると
/// `MetalError::InvalidInterpolateShape` を返す。これを他の起動失敗と区別せず `KernelLaunchFailed` にすると、
/// `gather`／`scatter`／`pad` や `backend-cuda::ops::map_interpolate_error` と異なり、呼び出し元が「形状不正」を
/// `BackendError::ShapeMismatch` として識別できず、`Var` 側のホストフォールバック判定（`Unsupported`／`ShapeMismatch` 分岐）を
/// 素通りしてしまう（`size=[u32::MAX as usize + 1]` のように `interpolate_out_shape` の共通形状検証は通過しうる）。
/// `InvalidInterpolateShape` のみ `ShapeError::ElementCountOverflow` 経由の `ShapeMismatch` へ、それ以外
/// （デバイス・パイプライン起動失敗等）は `KernelLaunchFailed` へ変換する（`backend-cuda::ops::map_gather_scatter_error`／
/// `map_interpolate_error` と同型）。
fn map_interpolate_error(err: MetalError) -> BackendError {
    match err {
        MetalError::InvalidInterpolateShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// `im2col.rs::MetalIm2col::run_im2col_f32`／`run_col2im_f32` のエラー
/// を `BackendOps::im2col`／`col2im` の戻り値へ変換する（イシュー
/// #1768）。[`MetalError::Im2colSizeLimitExceeded`]（形状パラメータが
/// カーネル引数 `uint` 上限を超過。`im2col.rs::map_prepare_error` が
/// [`crate::im2col_model::Im2colPrepareError::SizeLimitExceeded`] を
/// 写像したもの）**のみ** [`BackendError::Unsupported`] へ写像し、
/// `fandhe_ai_autodiff::grad::im2col_with_fallback`／
/// `col2im_with_fallback` のホストフォールバック（`eval::im2col`／
/// `col2im`）へ委ねる（col は入力の `kH·kW` 倍で現実的形状でも上限へ
/// 到達しうるため hard fail ではなくフォールバックが妥当。
/// `map_scan_prepare_error`・`backend-cuda::ops::map_im2col_error` と
/// 同じ設計判断）。[`MetalError::InvalidIm2colShape`]（内部契約違反。
/// 呼び出し元 `ops.rs` の事前検証を通過した入力からは実質到達しない
/// 防御的経路）は `ShapeError::ElementCountOverflow` へ、それ以外
/// （デバイス・パイプライン起動失敗等）は `KernelLaunchFailed` へ
/// 変換する（判定迂回経路を作らない。`.claude/rules/security.md`
/// A08）。
fn map_im2col_error(err: MetalError) -> BackendError {
    match err {
        MetalError::Im2colSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        MetalError::InvalidIm2colShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// `batch_norm.rs::MetalBatchNorm::run_batch_norm_train_f32`／
/// `run_batch_norm_infer_f32` のエラーを `BackendOps::
/// batch_norm_train`／`batch_norm_infer` の戻り値へ変換する（イシュー
/// #1736）。[`MetalError::BatchNormSizeLimitExceeded`]（`n`／`c`／
/// `spatial`／`m`／`numel` のいずれかがカーネル引数の `uint`
/// （`u32::MAX`）上限を超過）**のみ** [`BackendError::Unsupported`]
/// へ写像し、`fandhe_ai_autodiff::grad::batch_norm_train_with_fallback`／
/// `batch_norm_infer_with_fallback` のホストフォールバック
/// （`eval::batch_norm_train_channels`／`batch_norm_infer_channels`）
/// へ委ねる（`map_im2col_error` と同じ設計判断・`backend-cuda::ops::
/// map_batch_norm_error` と対になる）。[`MetalError::
/// InvalidBatchNormShape`]（`weight`／`bias`／`mean`／`var` の長さ
/// 不一致・`eps` 検査等）は CPU 側 `CpuBackendOps::batch_norm_train`
/// （`BackendError::KernelLaunchFailed` を返す）と同じ variant へ
/// 揃える（既存 CPU テストの `matches!(…, KernelLaunchFailed)` との
/// 整合）。それ以外（デバイス・パイプライン起動失敗等）も
/// `KernelLaunchFailed` へ変換する（判定迂回経路を作らない。
/// `.claude/rules/security.md` A08）。
fn map_batch_norm_error(err: MetalError) -> BackendError {
    match err {
        MetalError::BatchNormSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// `pooling.rs::MetalPooling::run_max_pool2d_f32`／
/// `run_avg_pool2d_f32`／`run_adaptive_avg_pool2d_f32` のエラーを
/// `BackendOps::max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d` の
/// 戻り値へ変換する（イシュー #1730・追従イシュー。#1607 ツリー）。
/// [`MetalError::PoolingSizeLimitExceeded`]（形状パラメータがカーネル
/// 引数 `uint` 上限を超過）**のみ** [`BackendError::Unsupported`] へ
/// 写像し、`fandhe_ai_autodiff` 側のホストフォールバック（`eval::
/// max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d`）へ委ねる
/// （`map_im2col_error`／`map_batch_norm_error` と同じ設計判断）。
/// [`MetalError::InvalidPoolingShape`]（内部契約違反。呼び出し元
/// `ops.rs` の事前検証を通過した入力からは実質到達しない防御的経路）
/// は `ShapeError::ElementCountOverflow` へ、それ以外（デバイス・
/// パイプライン起動失敗等）は `KernelLaunchFailed` へ変換する（判定
/// 迂回経路を作らない。`.claude/rules/security.md` A08）。
fn map_pooling_error(err: MetalError) -> BackendError {
    match err {
        MetalError::PoolingSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        MetalError::InvalidPoolingShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// `norm_backward::MetalNormBackward::run_rmsnorm_backward_f32`／
/// `run_layer_norm_backward_f32` のエラーを `BackendOps::
/// rmsnorm_backward`／`layer_norm_backward` の戻り値へ変換する
/// （イシュー #1953）。[`MetalError::InvalidRowKernelShape`]（`hidden`
/// の `2^24` 上限・`row_kernel::validate_row_kernel_launch` の
/// `i32::MAX` 上限超過等、起動前 fail-closed 検査の失敗）**のみ**
/// [`BackendError::Unsupported`] へ写像し、`fandhe_ai_autodiff` 側の
/// ホストフォールバック（`grad::rmsnorm_vjp_rows`／
/// `layer_norm_vjp_rows`）へ委ねる（`map_batch_norm_error`／
/// `map_pooling_error` と同じ設計判断）。それ以外（デバイス・パイプ
/// ライン起動失敗等）は `KernelLaunchFailed` へ変換する（判定迂回経路を
/// 作らない。`.claude/rules/security.md` A08）。
fn map_norm_backward_error(err: MetalError) -> BackendError {
    match err {
        MetalError::InvalidRowKernelShape { .. } => BackendError::Unsupported(err.to_string()),
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// RNN／LSTM／GRU 系エントリが形状比較の前に必要とする `gates * hidden`
/// （ゲート幅）を `checked_mul` で検証する（`backend-cpu::ops::
/// checked_gate_width`／`backend-cuda::ops::checked_gate_width` と
/// 同型）。
///
/// 本番経路 panic 禁止（AGENTS.md）: `4 * hidden`／`3 * hidden` を未検証のまま `require_same_shape` の期待値へ
/// 埋め込むと、`hidden` が `usize::MAX` 近傍（要素数 0 の空テンソルは `shape[1]` を自由に取れる）のとき乗算が
/// overflow して期待幅が小さい値へ周回し、本来 shape mismatch で拒否すべき不正な入力を誤って受理してしまう
/// （受理後は下層カーネルが `hidden` を使った添字アクセスで範囲外参照する）。
fn checked_gate_width(gates: usize, hidden: usize) -> Result<usize, BackendError> {
    gates.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountMismatch {
            expected: usize::MAX,
            actual: 0,
        },
    ))
}

/// 線形代数 5 演算の共通前段（イシュー #2676・設計記録 §4.4 の結線順序）。
///
/// 1. ゲート OFF（既定）→ `Unsupported`（デバイスに触れない）。
/// 2. rank-2 検査（`ShapeMismatch(RankMismatch)`）。
/// 3. `require_square` なら正方検査（`InvalidArgument`。CPU の
///    `require_square_2d` と同じ判定規律）。
///
/// サイズ検証は呼び出し側が演算別の関数（`crate::linalg::validate_*`）で続ける。
fn linalg_gate_prepare(
    op: &str,
    shape: &[usize],
    require_square: bool,
) -> Result<(), BackendError> {
    if !crate::linalg::gpu_linalg_enabled() {
        return Err(BackendError::Unsupported(format!(
            "MetalBackendOps::{op}: GPU 線形代数は opt-in ゲート OFF（既定）。\
             fandhe_ai_backend_metal::linalg::set_gpu_linalg_enabled(true) で有効化（イシュー #2676）"
        )));
    }
    if shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        }));
    }
    if require_square && shape[0] != shape[1] {
        return Err(BackendError::InvalidArgument(format!(
            "{op}: 正方行列（[n,n]）が必要（形状 {shape:?}）"
        )));
    }
    Ok(())
}

/// 線形代数の起動前検証（`crate::linalg` の純関数）の失敗を `InvalidArgument` へ写す。
fn linalg_dim_err(op: &str, e: crate::linalg::LinalgDimError) -> BackendError {
    BackendError::InvalidArgument(format!("{op}: {e}"))
}

/// 連続メモリのテンソルを得る（非連続なら contiguous 化して所有する）。
fn linalg_contiguous(op: &str, t: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
    let owned = t.contiguous();
    if owned.as_slice().is_none() {
        return Err(BackendError::KernelLaunchFailed(format!(
            "{op}: input not contiguous"
        )));
    }
    Ok(owned)
}

/// 線形代数カーネルの起動口（イシュー #3137）。ゲート判定・サイズ検証・空入力の短絡の
/// **後**にのみ呼ぶ（デバイス初期化より前に入力検証を済ませる。設計記録 §4）。
/// デバイス・確保の失敗は `map_metal_error`（`Unsupported` には写さない。`Unsupported` は
/// ゲート OFF・未実装に限る）。
fn linalg_kernel_handle() -> Result<
    (
        std::sync::Arc<MetalContext>,
        std::sync::Arc<crate::linalg_kernel::MetalLinalg>,
    ),
    BackendError,
> {
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let kernel = context_cache::cached_linalg(&ctx).map_err(map_metal_error)?;
    Ok((ctx, kernel))
}

/// LU 代入の共通本体（`inv`／`solve`）。特異（ピボット厳密 0）は `InvalidArgument`。
/// 戻り値は `n*k` 要素の解（`k == 0` なら空）。
fn linalg_lu_solve_host(
    op: &str,
    a: &[f32],
    n: usize,
    b: &[f32],
    k: usize,
) -> Result<Vec<f32>, BackendError> {
    let (ctx, kernel) = linalg_kernel_handle()?;
    let raw = kernel
        .run_lu_solve_f32(&ctx, a, n, b, k)
        .map_err(map_metal_error)?;
    let flags = crate::linalg::decode_lu_status(&raw.status)
        .map_err(|e| BackendError::KernelLaunchFailed(format!("{op}: {e}")))?;
    if flags.singular {
        return Err(BackendError::InvalidArgument(format!(
            "{op}: 行列が特異（ピボットが厳密 0）"
        )));
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    raw.x.ok_or_else(|| {
        BackendError::KernelLaunchFailed(format!("{op}: 非特異なのに解が読み戻されなかった"))
    })
}

/// `shape` の要素積を `checked_mul` の連鎖で求め、`usize` オーバーフロー時は `ShapeError::ElementCountOverflow` を返す
/// （`checked_bytes_for` 内のロジックを独立関数化したもの）。`nll_loss`／`nll_loss_backward` の `NllLayout` 構築が
/// 利用者から渡される任意の `input_shape` から直接 `.iter().product()` しないために使う。
/// `pub(crate)` なのは `crate::cast` が同じ要素数積オーバーフロー検査を再利用するため。
pub(crate) fn checked_shape_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(ShapeError::ElementCountOverflow)
}

/// Metal バックエンドの `BackendOps` 実装。`Device::Metal` は ordinal を
/// 持たない単一 variant のため（`docs/public-api-design.md` §4.1・
/// `device.rs::MetalDeviceProvider` と同じ位置付け）、本実装は複数 GPU の
/// 個別選択をサポートしない（システムデフォルトの Metal デバイスに
/// 対応する）。
///
/// `MetalContext`／`MetalGemm`／`MetalElementwise`／`MetalRmsNorm`／
/// `MetalSoftmax` はいずれも `crate::context_cache` 経由でプロセス内
/// キャッシュから取得する（イシュー #930 で常駐化完了。診断 #927 が特定
/// した「演算メソッド呼び出しごとの都度構築」固定オーバーヘッド〈約 5 ms・
/// N 非依存〉を解消する。CUDA 側 `backend-cuda::ops::CudaBackendOps`
/// も同時期に同型キャッシュ〈#929〉へ移行済み）。
#[derive(Debug, Default, Clone, Copy)]
pub struct MetalBackendOps;

impl MetalBackendOps {
    /// 新規 `MetalBackendOps` を構築する。構築自体はデバイス初期化を
    /// 行わないため常に成功する（実際の初期化は各メソッドが
    /// `MetalContext::new` を経由した時点）。
    pub fn new() -> Self {
        Self
    }

    /// 二項 elementwise 共通のディスパッチ（`add`／`mul`。イシュー #605）。
    ///
    /// `Tensor::broadcast_with`（NumPy 互換ブロードキャスト）で共通 shape
    /// の view を得たのち `contiguous()` で密なバッファへ実体化してから
    /// `MetalElementwise`（同一長バッファのみを扱う。`elementwise.rs`
    /// 冒頭コメント「ブロードキャスト」参照）へ渡す。`run` は
    /// `MetalElementwise::run_add_f32`／`run_mul_f32` のいずれかを呼ぶ
    /// クロージャとして呼び出し側から注入される（`backend-cuda::ops::
    /// CudaBackendOps::elementwise_binary` と同型の構成）。
    fn elementwise_binary(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        run: impl FnOnce(
            &MetalElementwise,
            &MetalContext,
            &[f32],
            &[f32],
        ) -> Result<Vec<f32>, MetalError>,
    ) -> Result<Tensor<f32>, BackendError> {
        let (a_bc, b_bc) = a.broadcast_with(b).map_err(BackendError::ShapeMismatch)?;
        let out_shape = a_bc.shape().to_vec();

        let a_owned = a_bc.contiguous();
        let b_owned = b_bc.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: lhs not contiguous".into())
        })?;
        let b_slice = b_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: rhs not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = run(&ew, &ctx, a_slice, b_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// shape が異なる連続入力の `add`／`mul` を GPU 側 broadcast で処理する。
    /// 条件（shape 差・両入力連続・計画が作れる）を満たさなければ `None` を返し、
    /// 呼び出し側が [`Self::elementwise_binary`]（ホスト実体化）へ倒す。
    fn elementwise_binary_bcast(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        op: BcastOp,
    ) -> Option<Result<Tensor<f32>, BackendError>> {
        if a.shape() == b.shape() || !a.is_contiguous() || !b.is_contiguous() {
            return None;
        }
        let plan = plan_broadcast_binary(a.shape(), b.shape())?;
        let (a_s, b_s) = (a.as_slice()?, b.as_slice()?);
        let run = || {
            let ctx = context_cache::cached_context().map_err(map_metal_error)?;
            let ew = context_cache::cached_elementwise(&ctx)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
            let out = ew
                .run_binary_broadcast_f32(&ctx, op, a_s, b_s, &plan)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
            let shape: Vec<usize> = plan.out_shape()[..plan.rank()]
                .iter()
                .map(|&d| d as usize)
                .collect();
            Tensor::new(out, &shape).map_err(BackendError::ShapeMismatch)
        };
        Some(run())
    }

    /// 単項 elementwise 共通のディスパッチ（`relu`／`exp`／`tanh`。
    /// イシュー #605）。ブロードキャストが発生しない点を除き
    /// [`Self::elementwise_binary`] と同一構造。
    fn elementwise_unary(
        &self,
        a: &Tensor<f32>,
        run: impl FnOnce(&MetalElementwise, &MetalContext, &[f32]) -> Result<Vec<f32>, MetalError>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = a.shape().to_vec();
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = run(&ew, &ctx, a_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// 3 項 elementwise 共通のディスパッチ（`where_cond`。イシュー
    /// #1637）。[`Self::elementwise_binary`] と異なり broadcast は
    /// 行わない（`BackendOps::where_cond` doc の契約どおり、`cond`／
    /// `a`／`b` は呼び出し元〈`Var::where_cond`〉が同一 `out_shape` へ
    /// 実体化済みで渡す前提。ここでは形状一致を再検査するのみ・
    /// `.claude/rules/security.md` A08）。
    fn elementwise_ternary(
        &self,
        cond: &Tensor<f32>,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        run: impl FnOnce(
            &MetalElementwise,
            &MetalContext,
            &[f32],
            &[f32],
            &[f32],
        ) -> Result<Vec<f32>, MetalError>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = a.shape().to_vec();
        if cond.shape() != out_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: cond.shape().to_vec(),
                rhs: out_shape,
            }));
        }
        if b.shape() != out_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: b.shape().to_vec(),
                rhs: out_shape,
            }));
        }

        let cond_owned = cond.contiguous();
        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let cond_slice = cond_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: cond not contiguous".into())
        })?;
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: lhs not contiguous".into())
        })?;
        let b_slice = b_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: rhs not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = run(&ew, &ctx, cond_slice, a_slice, b_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// 二項＋スカラー elementwise 共通のディスパッチ（`masked_fill`。
    /// イシュー #1637）。broadcast は行わない（`BackendOps::
    /// masked_fill` doc の契約どおり `mask` は `x` と同一 shape）。
    fn elementwise_binary_scalar(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
        run: impl FnOnce(
            &MetalElementwise,
            &MetalContext,
            &[f32],
            &[f32],
            f32,
        ) -> Result<Vec<f32>, MetalError>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = x.shape().to_vec();
        if mask.shape() != out_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: mask.shape().to_vec(),
                rhs: out_shape,
            }));
        }

        let x_owned = x.contiguous();
        let mask_owned = mask.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: lhs not contiguous".into())
        })?;
        let mask_slice = mask_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: mask not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = run(&ew, &ctx, x_slice, mask_slice, value)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::scalar_unary`] の Metal ディスパッチ（イシュー
    /// #1707・#1708・#1709〈`Clamp` 追加〉。CUDA 側
    /// `CudaBackendOps::scalar_unary_dispatch`〈#1700〉の Metal
    /// 対応版）。`crate::scalar_op_source` が対応する kind のみ
    /// パイプラインを生成・キャッシュして起動し、未対応 kind は
    /// `BackendError::Unsupported` を返す（呼び出し元
    /// `fandhe_ai_autodiff::grad::scalar_unary_with_fallback` がホスト
    /// 参照実装へフォールバックする既存契約。`BackendOps::scalar_unary`
    /// の既定トレイト実装と同じエラー種別を返すことで判定迂回経路を
    /// 作らない。`.claude/rules/security.md` A08）。
    ///
    /// 対応 kind 判定を `context_cache::cached_context()`（Metal デバイス取得）より前に行う（CUDA 側と同じ理由。
    /// 先に判定しないと、Metal 利用不可環境で未対応 kind に対し本来返すべき `Unsupported` ではなく
    /// `DeviceUnavailable` を返してしまい、フォールバック契約が後退する）。
    fn scalar_unary_dispatch(
        &self,
        op: ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if crate::scalar_op_source::unary_kernel_source(op).is_none() {
            return Err(BackendError::Unsupported(format!(
                "scalar_unary: Metal template kernel not implemented for {op:?} \
                 (いずれの sub issue にも含まれない kind。ホスト参照実装へフォールバック)"
            )));
        }

        let out_shape = a.shape().to_vec();
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scalar_unary: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let pipeline = context_cache::cached_scalar_unary_pipeline(&ctx, op)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let Some(pipeline) = pipeline else {
            return Err(BackendError::Unsupported(format!(
                "scalar_unary: Metal template kernel not implemented for {op:?} \
                 (いずれの sub issue にも含まれない kind。ホスト参照実装へフォールバック)"
            )));
        };
        // `Clamp` 等（イシュー #1709）のペイロード（`min`／`max`）を
        // 起動引数として渡す（`crate::scalar_op_source` モジュール doc
        // 「ペイロード seam」参照。ペイロードなし kind は空スライス）。
        let payload = crate::scalar_op_source::unary_payload(op);
        let out = ew
            .run_scalar_unary_f32(&ctx, &pipeline, a_slice, payload.as_slice())
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::scalar_unary_dispatch`] の 2 項版（イシュー #1707・
    /// #1708・#1709〈比較演算 6 種追加〉）。ブロードキャストは
    /// `elementwise_binary`（`add`／`mul`）と同じ `Tensor::broadcast_with`。
    fn scalar_binary_dispatch(
        &self,
        op: ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if crate::scalar_op_source::binary_kernel_source(op).is_none() {
            return Err(BackendError::Unsupported(format!(
                "scalar_binary: Metal template kernel not implemented for {op:?} \
                 (いずれの sub issue にも含まれない kind。ホスト参照実装へフォールバック)"
            )));
        }

        let (a_bc, b_bc) = a.broadcast_with(b).map_err(BackendError::ShapeMismatch)?;
        let out_shape = a_bc.shape().to_vec();
        let a_owned = a_bc.contiguous();
        let b_owned = b_bc.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scalar_binary: lhs not contiguous".into())
        })?;
        let b_slice = b_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scalar_binary: rhs not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let pipeline = context_cache::cached_scalar_binary_pipeline(&ctx, op)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let Some(pipeline) = pipeline else {
            return Err(BackendError::Unsupported(format!(
                "scalar_binary: Metal template kernel not implemented for {op:?} \
                 (いずれの sub issue にも含まれない kind。ホスト参照実装へフォールバック)"
            )));
        };
        let out = ew
            .run_scalar_binary_f32(&ctx, &pipeline, a_slice, b_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::gemm`] の NT/TN 専用経路（イシュー #1215）。呼び出し元が
    /// `a`／`b` の `layout::classify_2d` 結果（`la`／`lb`）を既に取得済み
    /// （`transposed` フラグが互いに異なることを確認済み）である前提で、
    /// 両オペランドを `MetalMemory::upload_view`（借用スライスの
    /// zero-copy アップロード。`upload_operand_for_resident_gemm` と同じ
    /// 経路）でアップロードし、`gemm::MetalGemm::
    /// dispatch_strided_bias_act_prepared`（`gemm_resident_lhs`〈#1040〉
    /// が確立した classic strided カーネル入口。bias／activation は
    /// 使わない）で GEMM 本体を計算する。`m == 0 || n == 0 || k == 0` は
    /// `dispatch_auto` 経路の `validate_dims`（`ZeroDimension` を拒否）と
    /// 挙動を揃えるため、本経路は `classify_2d` が rows/cols == 0 を
    /// 一律 `None` とする契約（`layout.rs` doc 参照）によりそもそも
    /// 到達しない（呼び出し元 `gemm` のガードで従来経路へ落ちる）。
    ///
    /// `#[allow(clippy::too_many_arguments)]`（9/7）: `&self`・`a`・`la`・
    /// `b`・`lb`・`m`・`n`・`k`・`out_shape` はいずれも呼び出し元 `gemm`
    /// が既に導出済みの値で、構造体へまとめると呼び出し側の一時変数が
    /// 増えるだけで可読性が上がらない（`gemm.rs::dispatch_strided_
    /// bias_act_prepared`〈13 引数〉と同じ判断。同ファイル冒頭の
    /// 複数箇所で同様の `#[allow]` を使用済み）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_nt_tn(
        &self,
        a: &Tensor<f32>,
        la: MatrixLayout,
        b: &Tensor<f32>,
        lb: MatrixLayout,
        m: usize,
        n: usize,
        k: usize,
        out_shape: &[usize],
    ) -> Result<Tensor<f32>, BackendError> {
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());

        let a_slice = a
            .as_view_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: lhs not contiguous".into()))?;
        let a_dev_buf = mem
            .upload_view(a_slice, a.shape())
            .map_err(map_metal_error)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm: lhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let b_slice = b
            .as_view_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: rhs not contiguous".into()))?;
        let b_dev_buf = mem
            .upload_view(b_slice, b.shape())
            .map_err(map_metal_error)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm: rhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm: output buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        gemm.dispatch_strided_bias_act_prepared(
            &ctx, a_buf, 0, la, b_buf, 0, lb, None, false, c_buf, m, n, k,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let out = mem.download(&c_dev_buf)?;
        debug_assert_eq!(out.shape(), out_shape);
        Ok(out)
    }

    /// [`BackendOps::gemm_fp32_strict_into`]／[`BackendOps::gemm_fp32_strict_into_tracked`] 共通の検証・ディスパッチ本体
    /// （二重化を避けるため `token` 引数付きで切り出した。検証ロジックは両者で共通）。
    ///
    /// NN/TT・分類不能形状のホスト経路フォールバック（`self.
    /// gemm_fp32_strict(a, b)` → `MemoryOps::upload_into`）は既に
    /// `gemm_fp32_strict` 自身の内部で `ctx.synchronize()` まで完結する
    /// 同期経路であり、その復帰直後に `upload_into`（これも内部で
    /// download/upload の都度同期を伴う）が続くため、`token` を渡す
    /// 対象は NT/TN の encode-only 経路に限る（他クラスの `Unsupported`
    /// 迂回はここでは発生しない。トレイト側 doc 参照）。
    fn gemm_fp32_strict_into_impl(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), BackendError> {
        if out.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let _ = out_shape; // shape 検証のみに使用（`gemm_fp32_strict_into` の CPU 実装と同型）

        // REQ-8「カーネル側の手動境界チェックを省略しない」・OWASP A03:
        // `out_offset + m*n` を `checked_mul`/`checked_add` で検査し、
        // `out.numel()` を超える書き込みを事前に拒否する（カーネル起動
        // 前・NT/TN 判定より前。範囲外オフセットは形状に関わらず常に
        // `InvalidArgument`）。
        let mn = m.checked_mul(n).ok_or_else(|| {
            BackendError::InvalidArgument("gemm_fp32_strict_into: m * n overflowed usize".into())
        })?;
        let end = out_offset.checked_add(mn).ok_or_else(|| {
            BackendError::InvalidArgument(
                "gemm_fp32_strict_into: out_offset + m * n overflowed usize".into(),
            )
        })?;
        if end > out.numel() {
            return Err(BackendError::InvalidArgument(format!(
                "gemm_fp32_strict_into: write range [{out_offset}, {end}) exceeds out buffer \
                 length {}",
                out.numel()
            )));
        }

        let layout_pair = match (
            layout::classify_2d(a.shape(), a.strides()),
            layout::classify_2d(b.shape(), b.strides()),
        ) {
            (Some(la), Some(lb))
                if la.transposed != lb.transposed
                    && a.as_view_slice().is_some()
                    && b.as_view_slice().is_some() =>
            {
                Some((la, lb))
            }
            _ => None,
        };

        // NT/TN 以外（NN・TT・分類不能形状。`gemm_fp32_strict_into` doc 参照）は `Unsupported` を返さず、ホスト経路
        // `gemm_fp32_strict`（trait 契約上 `Self::gemm` と bit 同一）の戻り値を `MemoryOps::upload_into` で `out` へ書き込む。
        // `DeviceParamStore::fill_resident_weight_grad` は最初の `Unsupported` でストア全体の `resident_grad_capability` を
        // `Some(false)` にキャッシュするため、形状単位で `Unsupported` を返すと同一 backward 内で先に成功済みの resident slot が
        // `param_grads_to_host` から読めなくなる（`MissingGradient`）。
        let Some((la, lb)) = layout_pair else {
            let result = self.gemm_fp32_strict(a, b)?;
            let ctx = context_cache::cached_context().map_err(map_metal_error)?;
            let mem = MetalMemory::from_shared(ctx);
            return mem.upload_into(&result, out, out_offset);
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());

        let a_slice = a.as_view_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gemm_fp32_strict_into: lhs not contiguous".into())
        })?;
        let a_dev_buf = mem
            .upload_view(a_slice, a.shape())
            .map_err(map_metal_error)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into: lhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let b_slice = b.as_view_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gemm_fp32_strict_into: rhs not contiguous".into())
        })?;
        let b_dev_buf = mem
            .upload_view(b_slice, b.shape())
            .map_err(map_metal_error)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into: rhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let out_handle = out
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_buf) = out_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into: out buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx, a_buf, 0, la, b_buf, 0, lb, None, false, out_buf, out_offset, m, n, k, token,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        Ok(())
    }
}

/// [`MetalBackendOps::gemm_bias_act`] が融合カーネル
/// （`gemm::MetalGemm::run_tiled_bias_act_f32`）と
/// `fandhe_ai_tensor_core::backend_ops::BackendOps::gemm_bias_act` のデフォルト実装
/// （非融合 `gemm`→`add`→`relu` 3 段合成）のどちらを経由するかを表す
/// （イシュー #605。CUDA 側 `fandhe_ai_backend_cuda::ops::GemmBiasActRoute`〈#599〉と
/// 同一の意味論）。
///
/// `backend-cpu::ops::CpuBackendOps::gemm_bias_act`・`backend-cuda::ops::
/// CudaBackendOps::gemm_bias_act` の分岐条件（`bias` が `None`、または
/// `bias.shape()` が厳密に `[n]` の場合にのみ融合カーネルへ進む）と同一の
/// 意味論を Metal 側にも適用する（バックエンド間で `gemm_bias_act` の
/// 経路依存の挙動差を作らない）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmBiasActRoute {
    /// 融合カーネル（epilogue 内で bias 加算・activation を適用）へ進む。
    Fused,
    /// デフォルト実装（`gemm`→`add`→act の非融合合成）へフォールバックする。
    ComposedFallback,
}

/// [`GemmBiasActRoute`] の選択ロジック（純関数。実機なしで単体テスト可能。
/// 本ファイル末尾 `#[cfg(test)]` 参照）。CUDA 側
/// `fandhe_ai_backend_cuda::ops::gemm_bias_act_route` と同一実装（`pub(crate)`:
/// `MetalBackendOps::gemm_bias_act` から呼ばれる）。
pub(crate) fn gemm_bias_act_route(bias_shape: Option<&[usize]>, n: usize) -> GemmBiasActRoute {
    match bias_shape {
        None => GemmBiasActRoute::Fused,
        Some(shape) if shape == [n] => GemmBiasActRoute::Fused,
        Some(_) => GemmBiasActRoute::ComposedFallback,
    }
}
/// view の device・ハンドル型を検査して Metal のハンドルを返す（LayerNorm の常駐部品
/// `layer_norm_{forward,backward}_device_impl` が共有。device 違い・ハンドル型違いは `DeviceMismatch`）。
fn ln_handle_of<'a>(v: &DeviceBufferView<'a>) -> Result<&'a MetalBufferHandle, BackendError> {
    if v.device() != Device::Metal {
        return Err(BackendError::DeviceMismatch);
    }
    v.buffer()
        .downcast_handle::<MetalBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)
}

/// `Device::Metal`（単一 variant。ordinal なし）に対応する `&'static MetalMemory` をプロセス内シングルトンとして取得する。
///
/// `BackendOps::memory_ops(&self) -> Option<&dyn MemoryOps>` は戻り値を `&self`（`MetalBackendOps`。unit struct・`Copy`）の
/// 寿命へ束縛できる型で返す必要がある一方、`AllocationTracker` の計測系列（`docs/device-resident-update-design.md` §3.3d）を
/// 維持するには `MetalMemory` をプロセス全体で 1 個だけ共有しなければならない。`backend-cuda::ops::static_cuda_memory` と同型の
/// 意図的な `Box::leak`（`context_cache.rs` モジュール冒頭コメントの「エントリはプロセスの生存期間中 evict されない」設計に倣う）。
///
/// `MetalMemory::from_shared`（`memory.rs` 参照）が `context_cache::cached_context()` の `Arc<MetalContext>` をそのまま
/// 受け取れるため、バッファ確保用の `MetalContext` とカーネルディスパッチ（`sgd.rs::MetalSgd::run` 等）が使う
/// `MetalContext` を同一インスタンスに揃える（同 §3.3d「`XMemory` が持つ stream/context は必ず既存 `context_cache` 経由で
/// 取得〈独自初期化禁止〉」）。`MetalMemory::new`（所有権を要求する既存の公開シグネチャ）は crates.io 公開済み API のため変更しない。
pub(crate) fn static_metal_memory() -> Result<&'static MetalMemory, BackendError> {
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<Option<&'static MetalMemory>>> = OnceLock::new();
    let cell = CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().map_err(|_| {
        BackendError::DeviceUnavailable("static_metal_memory: cache mutex poisoned".to_string())
    })?;
    if let Some(mem) = *guard {
        return Ok(mem);
    }
    let ctx = context_cache::cached_context().map_err(map_metal_error)?;
    let mem: &'static MetalMemory = Box::leak(Box::new(MetalMemory::from_shared(ctx)));
    *guard = Some(mem);
    Ok(mem)
}

/// 常駐チェーンの MHA（forward・backward）が既存の encode-only 入口を積むときの共通の結線
/// （イシュー #4518・#4519）。`multihead_attention_forward_device_impl` と
/// `multihead_attention_backward_device_impl`（forward の再計算段）が共有する。encode の順序・引数は
/// 抽出前の forward と同一で、`unsafe` はない。
struct MhaEncoder<'a> {
    ctx: &'a MetalContext,
    gemm: &'a crate::gemm::MetalGemm,
    softmax: &'a crate::softmax::MetalSoftmax,
    mha: &'a crate::mha::MetalMha,
    token: &'a DispatchFailureCell,
}

/// forward の再計算段が読み書くスクラッチ（いずれも全要素を書いてから読む）。
struct MhaStageBufs<'a> {
    qp: &'a crate::buffer::MetalBuffer,
    kp: &'a crate::buffer::MetalBuffer,
    vp: &'a crate::buffer::MetalBuffer,
    qs: &'a crate::buffer::MetalBuffer,
    scores: &'a crate::buffer::MetalBuffer,
    weights: &'a crate::buffer::MetalBuffer,
    attn: &'a crate::buffer::MetalBuffer,
    merged: &'a crate::buffer::MetalBuffer,
}

impl MhaEncoder<'_> {
    fn launch(e: MetalError) -> BackendError {
        BackendError::KernelLaunchFailed(e.to_string())
    }

    /// 射影 GEMM 1 本（`p` = 0 q・1 k・2 v・3 out）。bias は epilogue の `v += bias[col]`。
    fn projection(
        &self,
        plan: &crate::mha_device_model::MhaForwardPlan,
        p: usize,
        src: &crate::buffer::MetalBuffer,
        w: &crate::buffer::MetalBuffer,
        bias: Option<&crate::buffer::MetalBuffer>,
        dst: &crate::buffer::MetalBuffer,
    ) -> Result<(), BackendError> {
        let call = plan.proj_call(p)?;
        let bias_arg = match (bias, call.bias_offset) {
            (Some(bb), Some(off)) => Some((bb, off)),
            _ => None,
        };
        self.strided(call, src, w, bias_arg, dst)
    }

    /// `(b, h)` ごとの head GEMM など、bias なしの strided GEMM 1 本。
    fn head_gemm(
        &self,
        call: crate::conv_forward_model::StridedGemmCall,
        a: &crate::buffer::MetalBuffer,
        b: &crate::buffer::MetalBuffer,
        c: &crate::buffer::MetalBuffer,
    ) -> Result<(), BackendError> {
        self.strided(call, a, b, None, c)
    }

    fn strided(
        &self,
        call: crate::conv_forward_model::StridedGemmCall,
        a: &crate::buffer::MetalBuffer,
        b: &crate::buffer::MetalBuffer,
        bias: Option<(&crate::buffer::MetalBuffer, usize)>,
        c: &crate::buffer::MetalBuffer,
    ) -> Result<(), BackendError> {
        self.gemm
            .encode_strided_bias_act_prepared_with_c_offset(
                self.ctx,
                a,
                call.a_offset,
                call.a_layout,
                b,
                call.b_offset,
                call.b_layout,
                bias,
                false,
                c,
                call.c_offset,
                call.m,
                call.n,
                call.k,
                Some(self.token),
            )
            .map_err(Self::launch)
    }

    /// 射影 `p` の weight 勾配 `dW_p = srcᵀ · g_p` を grads の weight 区間へ、bias があれば同じ encode で
    /// `g_p` の行方向和（bias 勾配。ホスト `f64` 逐次和と bit 一致する `gemm_bias_grad_reduce_f32`）を
    /// bias 区間へ書く。既存の encode-only 入口 `encode_weight_and_bias_grad_with_offsets`（MT-16・MT-17）を
    /// そのまま呼ぶだけで、範囲検査は入口側と `plan_mha_backward_device` の二重で持つ。
    fn weight_grad(
        &self,
        plan: &crate::mha_device_model::MhaBackwardPlan,
        p: usize,
        src: &crate::buffer::MetalBuffer,
        g: &crate::buffer::MetalBuffer,
        grads: &crate::buffer::MetalBuffer,
    ) -> Result<(), BackendError> {
        let call = plan.dw_call(p)?;
        self.gemm
            .encode_weight_and_bias_grad_with_offsets(
                self.ctx,
                src,
                call.a_offset,
                call.a_layout,
                g,
                call.b_offset,
                call.b_layout,
                grads,
                call.c_offset,
                call.bias_offset.map(|off| (off, call.n)),
                call.m,
                call.n,
                call.k,
                Some(self.token),
            )
            .map(|_| ())
            .map_err(Self::launch)
    }

    /// forward の段（q・k・v 射影 → q の scale → QKᵀ → softmax → AV → head 結合）を積む。out 射影は含まない。
    fn forward_stages(
        &self,
        plan: &crate::mha_device_model::MhaForwardPlan,
        x: &crate::buffer::MetalBuffer,
        w_bufs: &[&crate::buffer::MetalBuffer],
        b_bufs: &[Option<&crate::buffer::MetalBuffer>],
        s: &MhaStageBufs<'_>,
    ) -> Result<(), BackendError> {
        self.projection(plan, 0, x, w_bufs[0], b_bufs[0], s.qp)?;
        self.projection(plan, 1, x, w_bufs[1], b_bufs[1], s.kp)?;
        self.projection(plan, 2, x, w_bufs[2], b_bufs[2], s.vp)?;
        // q へスカラー 1/sqrt(Dh)（分割の前。要素ごとの演算なので head 分割と可換）。
        self.mha
            .encode_scale_resident_tracked(
                self.ctx,
                s.qp,
                s.qs,
                plan.io_numel,
                plan.scale_bits,
                self.token,
            )
            .map_err(Self::launch)?;
        for i in 0..plan.head_pairs() {
            self.head_gemm(plan.qk_call(i)?, s.qs, s.kp, s.scores)?;
        }
        self.softmax
            .encode_softmax_resident_tracked(
                self.ctx,
                s.scores,
                s.weights,
                plan.b * plan.h * plan.l,
                plan.l,
                self.token,
            )
            .map_err(Self::launch)?;
        for i in 0..plan.head_pairs() {
            self.head_gemm(plan.av_call(i)?, s.weights, s.vp, s.attn)?;
        }
        self.mha
            .encode_permute_0213_resident_tracked(
                self.ctx,
                s.attn,
                s.merged,
                [plan.b, plan.h, plan.l, plan.dh],
                self.token,
            )
            .map_err(Self::launch)
    }
}

/// 統合 GEMM の計画エラーのうち、形の不適格（旧経路へ戻してよいもの）か。
/// パイプライン構築の失敗・バッファ長の不一致などは含めず、呼び出し元が `Err` で返す。
fn is_unified_gemm_shape_ineligible(e: &MetalError) -> bool {
    matches!(
        e,
        MetalError::StridedTiledIneligible { .. }
            | MetalError::DimensionExceedsU32 { .. }
            | MetalError::DimProductOverflow
    )
}

/// `DeviceBuffer` から Metal の確保実体（[`crate::buffer::MetalBuffer`]）を取り出す
/// （`downcast` 失敗は `DeviceMismatch`、未確保は型付きエラー。`linear_forward_device_impl` の
/// 取り出しと同じ検査を paged KV 用にまとめたもの）。
fn metal_buffer_ref<'a>(
    buf: &'a fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    what: &str,
) -> Result<&'a crate::buffer::MetalBuffer, BackendError> {
    let handle = buf
        .downcast_handle::<MetalBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle.buffer.as_ref().ok_or_else(|| {
        BackendError::DeviceAllocationFailed(format!(
            "{what}: buffer has numel > 0 but no device allocation"
        ))
    })
}

/// MSE forward の縮約係数（`Mean` は `1/numel`〈`numel == 0` は 1.0〉、`Sum` は 1.0）。
/// ホスト版 `mse_loss` とデバイス版 `mse_loss_device_impl` が共有する唯一の式で、
/// 両者の factor を bit 同一にする（イシュー #3219）。未知の variant は `Unsupported`。
fn mse_factor(reduction: MseReduction, numel: usize) -> Result<f32, BackendError> {
    match reduction {
        MseReduction::Mean => Ok(if numel == 0 { 1.0 } else { 1.0 / numel as f32 }),
        MseReduction::Sum => Ok(1.0),
        _ => Err(BackendError::Unsupported(format!(
            "mse_loss: unsupported MseReduction variant {reduction:?}"
        ))),
    }
}

impl MetalBackendOps {
    /// [`BackendOps::paged_kv_append`]／[`BackendOps::paged_kv_append_tracked`] の共有本体
    /// （イシュー #3111。`sgd_step_device_impl` と同じ二重化回避パターン）。デバイス一致検査 →
    /// 共通検証（`tensor-core::validate_paged_kv_append`。FFI より前）→ encode。
    #[allow(clippy::too_many_arguments)]
    fn paged_kv_append_impl(
        &self,
        k_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), BackendError> {
        if [
            k_new.device(),
            v_new.device(),
            k_pool.device(),
            v_pool.device(),
        ]
        .iter()
        .any(|d| *d != Device::Metal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        let rows = validate_paged_kv_append(
            k_new.numel(),
            v_new.numel(),
            k_pool.numel(),
            v_pool.numel(),
            slot_mapping,
            layout,
        )?;
        if rows == 0 {
            return Ok(());
        }
        let kn = metal_buffer_ref(k_new, "paged_kv_append: k_new")?;
        let vn = metal_buffer_ref(v_new, "paged_kv_append: v_new")?;
        let kp = metal_buffer_ref(&*k_pool, "paged_kv_append: k_pool")?;
        let vp = metal_buffer_ref(&*v_pool, "paged_kv_append: v_pool")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let paged = context_cache::cached_paged_kv(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        paged
            .run_append(&ctx, kn, vn, kp, vp, slot_mapping, layout, token)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))
    }

    /// [`BackendOps::paged_attention_forward`]／[`BackendOps::paged_attention_forward_tracked`]
    /// の共有本体（イシュー #3111）。出力は呼び出し元へ escape するため
    /// `static_metal_memory()`（`memory_ops()` と同一インスタンス）で確保する
    /// （`linear_forward_device_impl` と同じ判断）。
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_forward_impl(
        &self,
        q: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if [q.device(), k_pool.device(), v_pool.device()]
            .iter()
            .any(|d| *d != Device::Metal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = validate_paged_attention(
            q.numel(),
            k_pool.numel(),
            v_pool.numel(),
            block_tables,
            seq_lens,
            args,
        )?;
        let out_shape = [args.batch, args.l_new, args.layout.embed_dim];
        let mem = static_metal_memory()?;
        if plan.query_rows == 0 || plan.out_numel == 0 {
            return mem.alloc_zeroed(&out_shape);
        }
        let qb = metal_buffer_ref(q, "paged_attention_forward: q")?;
        let kp = metal_buffer_ref(k_pool, "paged_attention_forward: k_pool")?;
        let vp = metal_buffer_ref(v_pool, "paged_attention_forward: v_pool")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let out_dev = mem.alloc_zeroed(&out_shape)?;
        let out_buf = metal_buffer_ref(&out_dev, "paged_attention_forward: out")?;
        let paged = context_cache::cached_paged_kv(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        paged
            .run_attention(
                &ctx,
                qb,
                kp,
                vp,
                block_tables,
                seq_lens,
                out_buf,
                args,
                &plan,
                token,
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        // `download`／`synchronize` しない（tracked 版）。同期点は呼び出し元の `download`。
        Ok(out_dev)
    }
}

/// [`MetalBackendOps::run_scan`] が `cumsum`／`cumprod` のいずれを
/// 起動するかを選択するための内部列挙（イシュー #1740。`backend-cuda::
/// ops::ScanOpKind` と同一設計だがクレートをまたいだ共有はしない
/// ——各バックエンドの `run_scan` はそれぞれの `*Scan` 型に閉じた
/// private ディスパッチのため）。
enum ScanOpKind {
    Sum,
    Prod,
}

impl MetalBackendOps {
    /// `Self::cumsum`／`cumprod`（イシュー #1740）の共通骨格。`dim` を
    /// [`reduce_out_shape`] で再検査し、`x.numel()`（内部で無検査の
    /// 乗算を呼ぶ）より前に要素数積のオーバーフローを検査
    /// （`gather_scatter_model::checked_numel` 適用方針。`unique` と
    /// 同型）してから `outer`／`axis_len`／`inner`（`backend-cpu::scan`
    /// と同一の lane 分解）を `scan_model::plan_scan` で導出し
    /// （カーネル `uint` 引数の上限超過はここで `Unsupported` →
    /// ホストフォールバックへ写像。`map_scan_prepare_error` 参照）
    /// `scan::MetalScan` へ委譲する。
    /// `shape` の要素数が 0（いずれかの軸が 0）の場合は GPU 起動なしで
    /// 空テンソルを返す（`checked_numel` は 0 を含む shape でも中間積
    /// オーバーフローの恐れがあるため、この早期リターンを先に行う。
    /// `backend-cpu::scan::cumsum`／`cumprod` と同じ順序）。
    fn run_scan(
        &self,
        x: &Tensor<f32>,
        dim: usize,
        kind: ScanOpKind,
    ) -> Result<Tensor<f32>, BackendError> {
        reduce_out_shape(x.shape(), Some(dim)).map_err(BackendError::ShapeMismatch)?;
        let shape = x.shape().to_vec();
        if shape.contains(&0) {
            return Tensor::new(Vec::new(), &shape).map_err(BackendError::ShapeMismatch);
        }
        crate::gather_scatter_model::checked_numel(&shape).map_err(BackendError::ShapeMismatch)?;
        // カーネル `uint` 引数（`lanes`／`axis_len`／`inner`）の上限超過を `dispatch_sync` に入る前に先出しし、
        // `Unsupported`（ホストフォールバック）へ写像する（`map_scan_prepare_error` 参照。`Self::sort` の `plan_sort` 先出し・
        // CUDA `ScanSizeLimitExceeded` と同型）。`scan.rs::MetalScan::run_scan` 内の同じ `u32` 検査は「呼び出し元を
        // 信頼しない」二重検査として残し、そこで失敗した場合は内部契約違反として `KernelLaunchFailed` のまま伝播する。
        let plan = crate::scan_model::plan_scan(&shape, dim).map_err(map_scan_prepare_error)?;
        let (outer, axis_len, inner) = (plan.outer, plan.axis_len, plan.inner);

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("cumsum/cumprod: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let s = context_cache::cached_scan(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = match kind {
            ScanOpKind::Sum => s.run_cumsum_f32(&ctx, x_slice, outer, axis_len, inner),
            ScanOpKind::Prod => s.run_cumprod_f32(&ctx, x_slice, outer, axis_len, inner),
        }
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::sgd_step_device`]／
    /// [`BackendOps::sgd_step_device_tracked`] 共通の検証・ディスパッチ
    /// 本体（イシュー #1017 でトークン引数を追加する際に二重化を避ける
    /// ため切り出した。それ以前の検証ロジック自体は無変更）。
    fn sgd_step_device_impl(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        token: Option<&DispatchFailureCell>,
        segments: Option<&[fandhe_ai_tensor_core::SgdStepSegment]>,
    ) -> Result<(), BackendError> {
        if param.device() != Device::Metal || grad.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        if param.shape() != grad.shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: param.shape().to_vec(),
                rhs: grad.shape().to_vec(),
            }));
        }
        let use_momentum = config.momentum != 0.0;
        if let Some(v) = &velocity {
            // デバイス不一致とテンソル shape 不一致を同一の
            // `ShapeMismatch` に丸めていた（`backend-cuda`
            // 側 `ops.rs::sgd_step_device` と同型の問題）。
            // `BackendOps::sgd_step_device` の契約（`param`/`grad` と同じ
            // く、デバイス不一致は `DeviceMismatch` を返す）に velocity
            // も揃えるため、判定を分離する。
            if v.device() != Device::Metal {
                return Err(BackendError::DeviceMismatch);
            }
            if v.shape() != param.shape() {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: param.shape().to_vec(),
                    rhs: v.shape().to_vec(),
                }));
            }
        }
        if use_momentum && velocity.is_none() {
            return Err(BackendError::Unsupported(
                "sgd_step_device: momentum enabled but no velocity buffer provided".into(),
            ));
        }

        let numel = param.numel();
        if let Some(segs) = segments {
            check_grouped_segment_total(
                segs.iter().map(|s| s.numel),
                numel,
                "sgd_step_device_grouped",
            )?;
        }
        if numel == 0 {
            return Ok(());
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let sgd = context_cache::cached_sgd(&ctx).map_err(map_metal_error)?;

        let grad_handle = grad
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(grad_metal_buf) = grad_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "sgd_step_device: grad buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let velocity_metal_buf = match &velocity {
            Some(v) => {
                let handle = v
                    .downcast_handle::<MetalBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)?;
                Some(handle.buffer.as_ref().ok_or_else(|| {
                    BackendError::DeviceAllocationFailed(
                        "sgd_step_device: velocity buffer has numel > 0 but no device allocation"
                            .into(),
                    )
                })?)
            }
            None => None,
        };

        let param_handle = param
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(param_metal_buf) = param_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "sgd_step_device: param buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let kernel_params = crate::sgd::SgdKernelParams {
            lr: config.lr,
            momentum: config.momentum,
            dampening: config.dampening,
            weight_decay: config.weight_decay,
            nesterov: config.nesterov,
            is_first_step: config.is_first_step,
        };
        match segments {
            None => sgd.run(
                &ctx,
                param_metal_buf,
                grad_metal_buf,
                velocity_metal_buf,
                numel,
                &kernel_params,
                token,
            ),
            Some(segs) => sgd.run_grouped(
                &ctx,
                param_metal_buf,
                grad_metal_buf,
                velocity_metal_buf,
                segs,
                &kernel_params,
                token,
            ),
        }
        .map_err(map_metal_error)
    }

    /// [`BackendOps::relu_backward_mask_device`]／
    /// [`BackendOps::relu_backward_mask_device_tracked`] の共有本体（イシュー
    /// #3218。`sgd_step_device_impl` と同じ二重化回避パターン）。
    ///
    /// 手順は 検証（device・`relu_mask_model::plan_relu_mask`。encode より前）→
    /// 出力の確保（最初の encode より前に `static_metal_memory()` で確保。escape
    /// する `DeviceBuffer` のため REQ-14 の単一計測系列。`linear_forward_device_
    /// impl` と同じ）→ encode。`token == None`（非 tracked）はローカル cell で
    /// encode → `synchronize` → `check_merged_dispatch_token` で完了と成否を
    /// 保証する。`Some`（tracked）は encode のみで待たない。
    fn relu_backward_mask_device_impl(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if g.device() != Device::Metal || mask_src.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::relu_mask_model::plan_relu_mask(
            g.shape(),
            g.offset(),
            g_layout,
            mask_src.shape(),
            mask_src.offset(),
        )?;
        let logical = plan.logical_shape();
        if plan.numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&logical);
        }

        let g_buf = metal_buffer_ref(g.buffer(), "relu_backward_mask_device: g")?;
        let mask_buf = metal_buffer_ref(mask_src.buffer(), "relu_backward_mask_device: mask_src")?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&logical)?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "relu_backward_mask_device: output")?;

        match token {
            Some(token) => {
                ew.encode_relu_mask_select_tracked(&ctx, g_buf, mask_buf, out_buf, &plan, token)
                    .map_err(map_metal_error)?;
            }
            None => {
                let local = DispatchFailureCell::new();
                ew.encode_relu_mask_select_tracked(&ctx, g_buf, mask_buf, out_buf, &plan, &local)
                    .map_err(map_metal_error)?;
                check_merged_dispatch_token(ctx.synchronize(), &local).map_err(map_metal_error)?;
            }
        }
        Ok(out_dev_buf)
    }

    /// [`BackendOps::activation_forward_device_tracked`] の本体（イシュー #4522・親 #4488。
    /// 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15）。
    ///
    /// 手順は 種別検査（`Unsupported` はデバイス取得より前。A08）→ device 一致 →
    /// `activation_device_model::plan_activation_forward`（全検査を確保・encode より前に行う）→
    /// 出力の確保（REQ-14 の単一計測系列）→ encode のみ（待たない・`token` 登録）。出力は新規確保のため
    /// 入力との別名は生じない。`_into_tracked` は既定（`Unsupported`）のまま: 常駐チェーンは確保版へ落ちる。
    ///
    /// `numel == 0` の契約（#4564 で CPU・CUDA と突き合わせ済み。監査記録 §22.4）: plan が shape・offset・範囲を
    /// 検査した後、確保版は同 shape の空バッファを成功で返す（encode しない）。CPU・CUDA も同じ。
    fn activation_forward_device_impl(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        let kind = crate::activation_device_model::chain_kind(act)?;
        let handle = ln_handle_of(&src)?;
        let buf_len = handle
            .buffer
            .as_ref()
            .map_or(0, crate::buffer::MetalBuffer::len);
        let plan = crate::activation_device_model::plan_activation_forward(
            src.shape(),
            src.offset(),
            buf_len,
        )?;
        if plan.numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&plan.out_shape);
        }
        let src_buf = metal_buffer_ref(src.buffer(), "activation_forward_device: src")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let chain = context_cache::cached_activation_chain(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&plan.out_shape)?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "activation_forward_device: output")?;
        chain
            .encode_activation_forward_resident_tracked(&ctx, kind, src_buf, out_buf, &plan, token)
            .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::activation_backward_device_tracked`] の本体（`activation_forward_device_impl` と同じ
    /// 手順・同じ承認範囲）。`g` は格納形 rank 2 で `g_layout` に従い読み、`src` は論理形と一致させる。
    /// 空形状の契約は forward と同じ。backward カーネルは view 範囲外で status を返さず 0 を書くため、範囲の防御は
    /// `plan_activation_backward` だけが担う（#4564）。
    fn activation_backward_device_impl(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        let kind = crate::activation_device_model::chain_kind(act)?;
        let g_handle = ln_handle_of(&g)?;
        let v_handle = ln_handle_of(&src)?;
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let plan = crate::activation_device_model::plan_activation_backward(
            g.shape(),
            g.offset(),
            g_layout,
            len_of(g_handle),
            src.shape(),
            src.offset(),
            len_of(v_handle),
        )?;
        let logical = plan.mask.logical_shape();
        if plan.mask.numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&logical);
        }
        let g_buf = metal_buffer_ref(g.buffer(), "activation_backward_device: g")?;
        let v_buf = metal_buffer_ref(src.buffer(), "activation_backward_device: src")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let chain = context_cache::cached_activation_chain(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&logical)?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "activation_backward_device: output")?;
        chain
            .encode_activation_backward_resident_tracked(
                &ctx, kind, g_buf, v_buf, out_buf, &plan, token,
            )
            .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::gemm_fp32_strict_into_device`]／
    /// [`BackendOps::gemm_fp32_strict_into_device_tracked`] の共有本体（イシュー
    /// #3220。`relu_backward_mask_device_impl` と同じ二重化回避パターン）。
    ///
    /// ホスト版 `gemm_fp32_strict_into_with_bias_reduce_tracked` の NT/TN 経路と
    /// 同じ `encode_weight_and_bias_grad_with_offsets`・同じ `MatrixLayout`・同じ
    /// dims を渡すことで bit 一致を構造で保つ（差は a/b が常駐 view の実体になり
    /// `setBuffer:offset:` のバイトオフセットで渡る点だけ）。
    ///
    /// 検査の順序（REQ-8・OWASP A03。すべて encode・FFI より前）: device 一致 →
    /// rank 2・レイアウト写像 → 内側次元一致 → weight/bias 書き込み範囲
    /// （`layout::validate_gemm_bias_write_ranges`）→ NN/TT 拒否 → 0 次元拒否。
    /// NN/TT はホスト版が `gemm_fp32_strict`（split-K を含む）へ落ちる形で、classic
    /// strided カーネルとの bit 一致を保証できないため `Unsupported` にする（ホスト版が
    /// `Unsupported` を返さない理由〈`resident_grad_capability` の汚染防止〉は、
    /// 呼び出し元が #3251 のチェーンだけで dW が常に TN になる本入口には当てはまらない）。
    /// 0 次元は wait なしで正しく書く方法が無い（ホスト版は `upload_into` で同期する）
    /// ため同じく `Unsupported`。`token == None` はローカル cell で encode →
    /// `synchronize` → `check_merged_dispatch_token`、`Some` は encode のみで待たない。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device_impl(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        token: Option<&DispatchFailureCell>,
    ) -> Result<bool, BackendError> {
        if a.device() != Device::Metal
            || b.device() != Device::Metal
            || out.device() != Device::Metal
        {
            return Err(BackendError::DeviceMismatch);
        }
        let la = layout::matrix_layout_from_device_view(a.shape(), a_layout)?;
        let lb = layout::matrix_layout_from_device_view(b.shape(), b_layout)?;
        let (m, k) = (la.rows, la.cols);
        let (kb, n) = (lb.rows, lb.cols);
        if k != kb {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: vec![m, k],
                rhs: vec![kb, n],
            }));
        }
        layout::validate_gemm_bias_write_ranges(m, n, out_offset, out.numel(), bias)?;
        if la.transposed == lb.transposed {
            return Err(BackendError::Unsupported(
                "gemm_fp32_strict_into_device: NN/TT cannot be encode-only (host path uses \
                 gemm_fp32_strict with split-K; bit parity not guaranteed)"
                    .into(),
            ));
        }
        if m == 0 || n == 0 || k == 0 {
            return Err(BackendError::Unsupported(
                "gemm_fp32_strict_into_device: zero-sized dimension cannot be written \
                 without a wait"
                    .into(),
            ));
        }

        let a_buf = metal_buffer_ref(a.buffer(), "gemm_fp32_strict_into_device: a")?;
        let b_buf = metal_buffer_ref(b.buffer(), "gemm_fp32_strict_into_device: b")?;
        let out_buf = metal_buffer_ref(out, "gemm_fp32_strict_into_device: out")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let encode = |cell: &DispatchFailureCell| {
            gemm.encode_weight_and_bias_grad_with_offsets(
                &ctx,
                a_buf,
                a.offset(),
                la,
                b_buf,
                b.offset(),
                lb,
                out_buf,
                out_offset,
                bias,
                m,
                n,
                k,
                Some(cell),
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))
        };
        match token {
            Some(token) => encode(token),
            None => {
                let local = DispatchFailureCell::new();
                let filled = encode(&local)?;
                check_merged_dispatch_token(ctx.synchronize(), &local).map_err(map_metal_error)?;
                Ok(filled)
            }
        }
    }

    /// [`BackendOps::gemm_resident_lhs_device`]／
    /// [`BackendOps::gemm_resident_lhs_device_tracked`] の共有本体（イシュー #3220）。
    ///
    /// ホスト版 `gemm_resident_lhs` と同じ strided 本体（`encode_strided_bias_act_
    /// prepared_with_c_offset`、`c_offset = 0`）・同じ `MatrixLayout` を使い bit 一致を
    /// 保つ。ホスト版との差は入力が常駐 view であることと、末尾の `download` を行わず
    /// `DeviceBuffer` を返す点（同期は非 tracked 版のローカル cell 経路だけ）。
    /// 0 次元はホスト版と同じ（`p == 0 || r == 0` は空、`q == 0` は全 0。dispatch・wait なし）。
    /// 出力は呼び出し元へ渡る `DeviceBuffer` なので `static_metal_memory()` で確保する
    /// （REQ-14 の単一計測系列。`relu_backward_mask_device_impl` と同じ）。
    fn gemm_resident_lhs_device_impl(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if w.device() != Device::Metal || b.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let w_layout = layout::matrix_layout_from_device_view(
            w.shape(),
            fandhe_ai_tensor_core::DeviceMatrixLayout::RowMajor,
        )?;
        let lb = layout::matrix_layout_from_device_view(b.shape(), b_layout)?;
        let (p, q) = (w_layout.rows, w_layout.cols);
        let (qb, r) = (lb.rows, lb.cols);
        if qb != q {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: vec![p, q],
                rhs: vec![qb, r],
            }));
        }
        if p == 0 || r == 0 || q == 0 {
            // `p == 0 || r == 0` は空、`q == 0` は全 0（`alloc_zeroed`）。
            return static_metal_memory()?.alloc_zeroed(&[p, r]);
        }

        let w_buf = metal_buffer_ref(w.buffer(), "gemm_resident_lhs_device: w")?;
        let b_buf = metal_buffer_ref(b.buffer(), "gemm_resident_lhs_device: b")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let c_dev_buf = static_metal_memory()?.alloc_zeroed(&[p, r])?;
        let c_buf = metal_buffer_ref(&c_dev_buf, "gemm_resident_lhs_device: output")?;
        let encode = |cell: &DispatchFailureCell| {
            gemm.encode_strided_bias_act_prepared_with_c_offset(
                &ctx,
                w_buf,
                w.offset(),
                w_layout,
                b_buf,
                b.offset(),
                lb,
                None,
                false,
                c_buf,
                0,
                p,
                r,
                q,
                Some(cell),
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))
        };
        match token {
            Some(token) => encode(token)?,
            None => {
                let local = DispatchFailureCell::new();
                encode(&local)?;
                check_merged_dispatch_token(ctx.synchronize(), &local).map_err(map_metal_error)?;
            }
        }
        Ok(c_dev_buf)
    }

    /// [`BackendOps::mse_loss_device`]／[`BackendOps::mse_loss_device_tracked`] の共有本体
    /// （イシュー #3219。`relu_backward_mask_device_impl` と同じ二重化回避パターン）。
    ///
    /// 検証（device・shape・u32 上限・reduction。すべて encode／FFI より前）→ 出力確保
    /// （escape する `DeviceBuffer` のため REQ-14 の計測系列に乗せ `alloc_zeroed`）→
    /// encode。`token == None` はローカル cell で encode → `synchronize` →
    /// `check_merged_dispatch_token`、`Some` は encode のみで待たない。確保は pool 再利用
    /// 時に同期しない（#1099。OOM フォールバックのみ例外）。縮約は
    /// `MetalMse::encode_mse_loss_f32_tracked` を通りホスト版と同一カーネル・同一 factor。
    fn mse_loss_device_impl(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        reduction: MseReduction,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if pred.device() != Device::Metal || target.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let numel = pred.numel();
        crate::mse::validate_mse_len(numel)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        let factor = mse_factor(reduction, numel)?;
        if numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&[]);
        }
        let pred_buf = metal_buffer_ref(pred, "mse_loss_device: pred")?;
        let target_buf = metal_buffer_ref(target, "mse_loss_device: target")?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mse = context_cache::cached_mse(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&[])?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "mse_loss_device: output")?;

        match token {
            Some(token) => {
                mse.encode_mse_loss_f32_tracked(
                    &ctx, pred_buf, target_buf, out_buf, numel, factor, token,
                )
                .map_err(map_metal_error)?;
            }
            None => {
                let local = DispatchFailureCell::new();
                mse.encode_mse_loss_f32_tracked(
                    &ctx, pred_buf, target_buf, out_buf, numel, factor, &local,
                )
                .map_err(map_metal_error)?;
                check_merged_dispatch_token(ctx.synchronize(), &local).map_err(map_metal_error)?;
            }
        }
        Ok(out_dev_buf)
    }

    /// [`BackendOps::mse_loss_backward_device`]／`_tracked` の共有本体（イシュー
    /// #3219）。構成は [`Self::mse_loss_device_impl`] と同じで、出力は `pred.shape()` の
    /// `dPred`。`scale` はホスト版と同じく検証せずそのまま渡す。
    fn mse_loss_backward_device_impl(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        scale: f32,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if pred.device() != Device::Metal || target.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let numel = pred.numel();
        crate::mse::validate_mse_len(numel)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        if numel == 0 {
            return static_metal_memory()?.alloc_zeroed(pred.shape());
        }
        let pred_buf = metal_buffer_ref(pred, "mse_loss_backward_device: pred")?;
        let target_buf = metal_buffer_ref(target, "mse_loss_backward_device: target")?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mse = context_cache::cached_mse(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(pred.shape())?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "mse_loss_backward_device: output")?;

        match token {
            Some(token) => {
                mse.encode_mse_backward_f32_tracked(
                    &ctx, pred_buf, target_buf, out_buf, numel, scale, token,
                )
                .map_err(map_metal_error)?;
            }
            None => {
                let local = DispatchFailureCell::new();
                mse.encode_mse_backward_f32_tracked(
                    &ctx, pred_buf, target_buf, out_buf, numel, scale, &local,
                )
                .map_err(map_metal_error)?;
                check_merged_dispatch_token(ctx.synchronize(), &local).map_err(map_metal_error)?;
            }
        }
        Ok(out_dev_buf)
    }

    /// [`BackendOps::cross_entropy_loss_device_tracked`] の Metal 実装本体（イシュー #4365）。
    /// 検査順は device → プラン（rank・targets shape・空形状・`m*C` 上限）→ downcast → 確保 → encode。
    /// 出力は `static_metal_memory()?.alloc_zeroed`（REQ-14 の計測系列に載る確保）。待たない
    /// encode のみで、`token` を `encode_with_status` が同一ロック区間で登録する（不正 target は
    /// 同期完了時に `InvalidArgument` として登録される。`crate::cross_entropy` 冒頭コメント）。
    fn cross_entropy_loss_device_impl(
        &self,
        logits: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        targets: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if logits.device() != Device::Metal || targets.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::cross_entropy_model::plan_cross_entropy(logits.shape(), targets.shape())?;
        let logits_buf = metal_buffer_ref(logits, "cross_entropy_loss_device: logits")?;
        let targets_buf = metal_buffer_ref(targets, "cross_entropy_loss_device: targets")?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ce = context_cache::cached_cross_entropy(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&[])?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "cross_entropy_loss_device: output")?;
        ce.encode_loss_tracked(
            &ctx,
            &plan,
            crate::cross_entropy::CeBuffers {
                logits: logits_buf,
                targets: targets_buf,
                out: out_buf,
            },
            token,
        )
        .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::cross_entropy_loss_backward_device_tracked`] の Metal 実装本体（#4365）。
    /// 構成は [`Self::cross_entropy_loss_device_impl`] と同じで、出力は `logits.shape()` の `dLogits`。
    /// 検査順は device → プラン → downcast → **`scale` の有限性** → context → 確保 → encode。
    fn cross_entropy_loss_backward_device_impl(
        &self,
        logits: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        targets: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        scale: f32,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if logits.device() != Device::Metal || targets.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::cross_entropy_model::plan_cross_entropy(logits.shape(), targets.shape())?;
        let logits_buf = metal_buffer_ref(logits, "cross_entropy_loss_backward_device: logits")?;
        let targets_buf = metal_buffer_ref(targets, "cross_entropy_loss_backward_device: targets")?;
        // 非有限 `scale` は context 取得・出力確保・encode の前に拒否する（所有者承認済みの契約）。検証順序は CPU 部品と同じく
        // 既存の検査のあと。target 値はカーネル内でしか検査できないため、「不正 target かつ非有限 scale」はこの拒否が先に返り
        // encode されず token も立たない。
        crate::cross_entropy_model::require_finite_scale(scale)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ce = context_cache::cached_cross_entropy(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(logits.shape())?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "cross_entropy_loss_backward_device: output")?;
        ce.encode_backward_tracked(
            &ctx,
            &plan,
            crate::cross_entropy::CeBuffers {
                logits: logits_buf,
                targets: targets_buf,
                out: out_buf,
            },
            scale,
            token,
        )
        .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::embedding_forward_device_tracked`] の Metal 実装本体（イシュー #4517。親 #4488。
    /// 方式の承認は監査記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §20）。
    ///
    /// 検査（device・ハンドル型・rank・view の範囲・u32 上限）は純関数 `plan_embedding_forward` が、
    /// 最初の確保と `cached_context()` より前に済ませる（A03・REQ-8）。続いて出力を
    /// `static_metal_memory()` で確保し、新設の `embedding_fwd_f32` を待たない encode で積む。
    /// 不正 id はカーネルが出力を NaN にして `status` を立て、同期完了時に `token` へ `InvalidArgument` が
    /// 登録される（CPU の「書き込み前に拒否」との契約差。所有者承認済み）。`m * D == 0` は起動せず空の
    /// `[m, D]` を返す。数値は Tape の `Var::embedding`（gather）と同じ行コピーで bit 一致を目標とする
    /// （実機は未検証）。新規 `unsafe` はない。
    fn embedding_forward_device_impl(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::conv_forward_model::ViewSpec;
        use crate::embedding_device_model::plan_embedding_forward;
        use crate::embedding_resident::EmbForwardBuffers;

        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let ids_handle = ln_handle_of(&ids)?;
        let w_handle = ln_handle_of(&weight)?;
        let plan = plan_embedding_forward(
            ViewSpec {
                shape: ids.shape(),
                offset: ids.offset(),
                buf_len: len_of(ids_handle),
            },
            ViewSpec {
                shape: weight.shape(),
                offset: weight.offset(),
                buf_len: len_of(w_handle),
            },
        )?;
        let mem = static_metal_memory()?;
        if plan.numel == 0 {
            return mem.alloc_zeroed(&plan.out_shape);
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "embedding_forward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let ids_buf = ids_handle.buffer.as_ref().ok_or_else(|| missing("ids"))?;
        let w_buf = w_handle.buffer.as_ref().ok_or_else(|| missing("weight"))?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let emb = context_cache::cached_embedding_resident(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "embedding_forward_device: output")?;
        emb.encode_forward_tracked(
            &ctx,
            &plan,
            EmbForwardBuffers {
                ids: ids_buf,
                weight: w_buf,
                out: out_buf,
            },
            token,
        )
        .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::embedding_backward_device_tracked`] の Metal 実装本体（イシュー #4517）。
    ///
    /// 検査は `plan_embedding_backward` と `grad` の別名検査（`grad` の裏の MTLBuffer が ids・g と同一なら
    /// `InvalidArgument`。O6）を、最初の確保・encode より前に済ませる。`grad[offset, offset + V*D)` を
    /// `embedding_bwd_f32` が**上書き**する（soft-f64 の逐次加算＝Tape の `scatter_add_f32` と同じ加算順・
    /// 精度。範囲の外は書かない）。`m == 0 && V*D > 0` も範囲の上書き（+0）が要るので起動し、ids・g の
    /// 実バッファが無いときは 1 要素のダミーを結線する。待たない。不正 id はカーネルが NaN にして `status`
    /// を立て、同期完了時に `token` へ登録される。新規 `unsafe` はない。
    fn embedding_backward_device_impl(
        &self,
        ids: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        use crate::buffer::MetalBuffer;
        use crate::conv_forward_model::ViewSpec;
        use crate::embedding_device_model::plan_embedding_backward;
        use crate::embedding_resident::EmbBackwardBuffers;

        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let ids_handle = ln_handle_of(&ids)?;
        let g_handle = ln_handle_of(&g)?;
        if grad.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let grad_numel = grad.numel();
        let grad_handle = grad
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let plan = plan_embedding_backward(
            ViewSpec {
                shape: ids.shape(),
                offset: ids.offset(),
                buf_len: len_of(ids_handle),
            },
            ViewSpec {
                shape: g.shape(),
                offset: g.offset(),
                buf_len: len_of(g_handle),
            },
            g_layout,
            target,
            grad_numel,
        )?;
        if plan.total == 0 {
            return Ok(());
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "embedding_backward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let grad_buf = grad_handle.buffer.as_ref().ok_or_else(|| missing("grad"))?;
        // 別名検査（多層防御。確保・encode より前）。実バッファがあるものだけを比べる。
        let buf_id = |b: &MetalBuffer| std::ptr::from_ref(b.raw()).cast::<()>() as usize;
        let mut alias_others: Vec<(&'static str, usize)> = Vec::new();
        if let Some(b) = ids_handle.buffer.as_ref() {
            alias_others.push(("ids", buf_id(b)));
        }
        if let Some(b) = g_handle.buffer.as_ref() {
            alias_others.push(("g", buf_id(b)));
        }
        crate::mha_device_model::check_grads_not_aliased(buf_id(grad_buf), &alias_others)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let emb = context_cache::cached_embedding_resident(&ctx).map_err(launch)?;
        // `m == 0` のとき ids・g は読まれない。実バッファが無いので 1 要素のダミーを結線する
        // （GPU 完了まで繰り延べてプールへ返る。L4）。
        let dummy = if plan.m == 0 {
            Some(MetalBuffer::alloc_zeroed_pooled(&ctx, 1).map_err(launch)?)
        } else {
            None
        };
        let (ids_buf, g_buf) = match dummy.as_ref() {
            Some(d) => (d, d),
            None => (
                ids_handle.buffer.as_ref().ok_or_else(|| missing("ids"))?,
                g_handle.buffer.as_ref().ok_or_else(|| missing("g"))?,
            ),
        };
        emb.encode_backward_tracked(
            &ctx,
            &plan,
            EmbBackwardBuffers {
                ids: ids_buf,
                g: g_buf,
                grad: grad_buf,
            },
            token,
        )
        .map_err(launch)
    }

    /// [`BackendOps::adam_step_device`]／
    /// [`BackendOps::adam_step_device_tracked`] 共通の検証・ディスパッチ
    /// 本体（イシュー #2070。`sgd_step_device_impl` と同じ二重化回避
    /// パターン）。検証順序は `sgd_step_device_impl` に揃える（device →
    /// shape → `AdamStepKind` 分岐評価 → `cached_adam` 構築 → downcast →
    /// `numel == 0` 早期 return → 起動）。
    ///
    /// device 一致検査（`Device::Metal` 比較）は本メソッド（macOS 限定
    /// の `ops.rs`）の責務とする。`crate::adam_model` は
    /// `Device::Metal` variant 自体が `cfg(target_os = "macos")` 限定の
    /// ため device 検査を持たず、shape 検証・`AdamStepKind` 分岐フラグ
    /// 導出のみを担う（`adam_model.rs` モジュール doc 参照）。
    fn adam_step_device_impl(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        moments: fandhe_ai_tensor_core::LambMoments<'_>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
        token: Option<&DispatchFailureCell>,
        segments: Option<&[fandhe_ai_tensor_core::AdamStepSegment]>,
    ) -> Result<(), BackendError> {
        let fandhe_ai_tensor_core::LambMoments { m, v } = moments;
        if param.device() != Device::Metal
            || grad.device() != Device::Metal
            || m.device() != Device::Metal
            || v.device() != Device::Metal
        {
            return Err(BackendError::DeviceMismatch);
        }
        crate::adam_model::validate_adam_step_shapes(
            param.shape(),
            grad.shape(),
            m.shape(),
            v.shape(),
        )
        .map_err(BackendError::ShapeMismatch)?;

        // `#[non_exhaustive]` の `AdamStepKind` は将来 variant が増えうる
        // ため、driver（Metal コンテキスト）接触前に fail-closed で拒否
        // する（`backend-cpu::ops::adam_step_device`／`backend-cuda::
        // ops::adam_step_device` と同じ「どの要素も更新前」契約）。
        let flags = crate::adam_model::adam_kernel_flags(config.kind, config.weight_decay)?;
        // 区間ごとのフラグ（coupled の weight decay 有無は区間値で再評価する）。ドライバ接触前に
        // 全区間を評価し、未知 kind は書き込み前に拒否する。
        let seg_flags: Option<Vec<(fandhe_ai_tensor_core::AdamStepSegment, _)>> = match segments {
            Some(segs) => {
                check_grouped_segment_total(
                    segs.iter().map(|s| s.numel),
                    param.numel(),
                    "adam_step_device_grouped",
                )?;
                let mut out = Vec::with_capacity(segs.len());
                for seg in segs {
                    out.push((
                        *seg,
                        crate::adam_model::adam_kernel_flags(config.kind, seg.weight_decay)?,
                    ));
                }
                Some(out)
            }
            None => None,
        };

        let numel = param.numel();
        if numel == 0 {
            return Ok(());
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let adam = context_cache::cached_adam(&ctx).map_err(map_metal_error)?;

        let grad_handle = grad
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(grad_metal_buf) = grad_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "adam_step_device: grad buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let m_handle = m
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(m_metal_buf) = m_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "adam_step_device: m buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let v_handle = v
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(v_metal_buf) = v_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "adam_step_device: v buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let param_handle = param
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(param_metal_buf) = param_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "adam_step_device: param buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let kernel_params = crate::adam::AdamKernelParams::from_config(config, flags);
        match seg_flags.as_deref() {
            None => adam.run(
                &ctx,
                param_metal_buf,
                grad_metal_buf,
                m_metal_buf,
                v_metal_buf,
                numel,
                &kernel_params,
                token,
            ),
            Some(segs) => adam.run_grouped(
                &ctx,
                param_metal_buf,
                grad_metal_buf,
                m_metal_buf,
                v_metal_buf,
                segs,
                &kernel_params,
                token,
            ),
        }
        .map_err(map_metal_error)
    }

    /// [`Self::linear_forward_device`]／[`Self::
    /// linear_forward_device_tracked`] の共有本体（`gemm_fp32_strict_
    /// into_impl` と同じ二重化回避パターン）。`token` は
    /// [`gemm::MetalGemm::encode_strided_bias_act_prepared_with_c_
    /// offset`] へそのまま渡す。
    fn linear_forward_device_impl(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        token: Option<&DispatchFailureCell>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Metal || w.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let a_shape = a.shape();
        if a_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: a_shape.len(),
            }));
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let w_shape = w.shape();
        if w_shape.len() != 2 || w_shape[0] != k {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: a_shape.to_vec(),
                rhs: w_shape.to_vec(),
            }));
        }
        let n = w_shape[1];
        if let Some(b) = bias {
            if b.device() != Device::Metal {
                return Err(BackendError::DeviceMismatch);
            }
            if b.shape() != [n] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![n],
                }));
            }
        }
        let act_relu = match act {
            Activation::None => false,
            Activation::Relu => true,
            // `Activation` は `#[non_exhaustive]`。CPU／CUDA 実装と同じ
            // 方針で未知 variant を黙って恒等関数として扱わず明示的に
            // 拒否する。
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "linear_forward_device: unsupported activation {act:?}"
                )));
            }
        };
        if k == 0 {
            // `gemm_resident_rhs` と同じ理由（`Linear::new` が
            // `in_features == 0` を構築時に拒否するため到達不能）で
            // フォールバックを設けず型付きエラーで拒否する。
            return Err(BackendError::InvalidArgument(
                "linear_forward_device: k == 0 is unreachable via Linear::new (in_features == 0 \
                 is rejected at construction); a host epilogue fallback would require \
                 downloading the resident inputs, defeating the zero-D2H contract this method \
                 exists for"
                    .to_string(),
            ));
        }
        if m == 0 || n == 0 {
            return static_metal_memory()?.alloc_zeroed(&[m, n]);
        }

        let a_handle = a
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let a_layout = MatrixLayout {
            rows: m,
            cols: k,
            ld: k,
            transposed: false,
        };

        let w_handle = w
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_buf) = w_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_layout = MatrixLayout {
            rows: k,
            cols: n,
            ld: n,
            transposed: false,
        };

        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<MetalBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset()))
            })
            .transpose()?;
        let bias_arg = match &bias_handle {
            Some((h, offset)) => {
                let buf = h.buffer.as_ref().ok_or_else(|| {
                    BackendError::DeviceAllocationFailed(
                        "linear_forward_device: bias buffer has numel > 0 but no device \
                         allocation"
                            .into(),
                    )
                })?;
                Some((buf, *offset))
            }
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        // 出力は呼び出し元へ escape するため `static_metal_memory()`（`memory_ops()`
        // と同一インスタンス）で確保する（本メソッド doc「出力バッファの
        // 確保元」参照。`gemm_resident_rhs` の一時 `MetalMemory::
        // from_shared` とは異なる）。
        let mem = static_metal_memory()?;
        let c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: output buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        // `encode_strided_bias_act_prepared`（encode-only・待たない）を使う（本メソッド doc「同期契約」参照）。
        // `dispatch_strided_bias_act_prepared`〈`ctx.dispatch_sync` 経由〉は呼ぶたびに `waitUntilCompleted` するため、
        // 多層チェーンで層ごとの同期点が生じ「同期点を最終 `download` の 1 回へ集約する」契約を満たさない。
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx,
            a_buf,
            0,
            a_layout,
            w_buf,
            w.offset(),
            w_layout,
            bias_arg,
            act_relu,
            c_buf,
            0,
            m,
            n,
            k,
            token,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        // `download`／`synchronize` しない: 同期点は呼び出し元の
        // `download`（`synchronize`）へ集約される（本メソッド doc
        // 「同期契約」参照）。
        Ok(c_dev_buf)
    }

    /// [`BackendOps::conv2d_forward_device_tracked`] の本体（承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4・MT-16）。
    ///
    /// # 構成
    /// 全検査と dispatch 計画は純関数 `conv_forward_model::plan_conv2d_forward_device` が最初の encode より前に済ませる
    /// （A03・A04）。続いて im2col を col のスクラッチへ積み（`MetalIm2col::encode_im2col_resident_tracked`）、計画の `call(i)` を
    /// 既存の `encode_strided_bias_act_prepared_with_c_offset` へ順に渡す（bias なしは `(n, g)` ごとの NN。bias ありは
    /// `bias_batch()` が `Some` なら bias 融合の strided batched GEMM 1 dispatch、`None` なら `(n, co)` ごとの
    /// `n = 1` の TN。`conv_forward_model` の doc 参照）。新規 `unsafe` はない。
    ///
    /// # 同期・生存契約
    /// 待たない（`download`／`synchronize` しない）。同期点は呼び出し元の最終 `download` へ集約される。`token` は im2col と
    /// 全 GEMM の `ctx.encode` へ渡す（L3。`encode` と同一ロック区間で登録）。col のスクラッチは `alloc_uninit_pooled`
    /// （im2col が全要素を書く）で、プールへの返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` により GPU 完了まで
    /// 繰り延べられる（L4。`gemm.rs` の `zero_bias` と同じ先例）。出力は呼び出し元へ escape するため
    /// `static_metal_memory()` で確保する。
    ///
    /// # 統合 GEMM 経路
    /// `ConvForwardPlan::simdgroup` が適格なら、k-major im2col → 本番の simdgroup GEMM（`should_split_k` を通らない
    /// 単一 K ループ）→ 並べ替え＋bias＋ReLU の 3 dispatch を積む。外れたら下の従来の経路へ戻る（ルートカウンタで観測）。
    ///
    /// # 数値契約
    /// 判定は REQ-2 の統一複合判定。同一デバイスの Tape 経路 `conv2d_with_fallback` との bit 一致は、従来の経路は
    /// 構成から言え、統合 GEMM 経路は M4 で観測した事実（構成からの保証ではない。実機 `#[ignore]` テストで確認）。
    /// 不一致の機種では判定を緩めず、新経路をその機種から外すか所有者へ戻す。
    fn conv2d_forward_device_impl(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::conv_forward_model::{ViewSpec, plan_conv2d_forward_device};

        if input.device() != Device::Metal || weight.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        if let Some(b) = bias.as_ref()
            && b.device() != Device::Metal
        {
            return Err(BackendError::DeviceMismatch);
        }
        let in_handle = input
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let w_handle = weight
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = bias
            .as_ref()
            .map(|b| {
                b.buffer()
                    .downcast_handle::<MetalBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
            })
            .transpose()?;
        // 論理長（確保なしの空バッファは 0）。範囲検査はプランが行う。
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);

        let plan = plan_conv2d_forward_device(
            input.shape(),
            len_of(in_handle),
            ViewSpec {
                shape: weight.shape(),
                offset: weight.offset(),
                buf_len: len_of(w_handle),
            },
            match (bias.as_ref(), b_handle) {
                (Some(b), Some(h)) => Some(ViewSpec {
                    shape: b.shape(),
                    offset: b.offset(),
                    buf_len: len_of(h),
                }),
                _ => None,
            },
            params,
            act,
        )?;

        let mem = static_metal_memory()?;
        if plan.out_numel == 0 {
            return mem.alloc_zeroed(&plan.out_shape);
        }
        // 以降、プランが入力・weight・bias の確保を保証している（numel > 0）。
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "conv2d_forward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let in_buf = in_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let w_buf = w_handle.buffer.as_ref().ok_or_else(|| missing("weight"))?;
        let b_buf = match b_handle {
            Some(h) => Some(h.buffer.as_ref().ok_or_else(|| missing("bias"))?),
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let ic = context_cache::cached_im2col(&ctx).map_err(launch)?;
        let gemm = context_cache::cached_gemm(&ctx).map_err(launch)?;

        // 統合 GEMM 経路（k-major im2col → simdgroup GEMM → 並べ替え＋bias＋ReLU）。適格判定と GEMM の計画は
        // 最初の確保・encode より前に済ませ、外れたら従来の経路へ戻る。
        let gate = crate::conv_forward_model::ConvSimdgroupGate {
            apple7: ctx.caps().metal_apple7_supported,
            enabled: crate::conv_simdgroup_runtime::enabled(),
        };
        let sg_route = match plan.simdgroup(gate) {
            None => None,
            Some(sg) => {
                let c = sg.gemm;
                match gemm.plan_strided_tiled(
                    &ctx,
                    w_buf.len(),
                    c.a_offset,
                    c.a_layout,
                    sg.geometry.col_numel(),
                    c.b_offset,
                    c.b_layout,
                    sg.geometry.cout_cols_numel(),
                    c.m,
                    c.n,
                    c.k,
                ) {
                    Ok(planned) => Some((sg, planned)),
                    // 形の不適格だけを旧経路へ戻す。パイプライン構築の失敗などは旧経路と同じく `Err`。
                    Err(e) if is_unified_gemm_shape_ineligible(&e) => None,
                    Err(e) => return Err(launch(e)),
                }
            }
        };
        if let Some((sg, planned)) = sg_route {
            let g = sg.geometry;
            // 確保と検査（MT-3・GEMM のバッファ長を含む）はすべて最初の encode より前に行う。col・GEMM 出力は
            // 後続の dispatch が全要素（pad 列を含む）を書く。ここ以降の検査失敗は旧経路へ戻らず `Err` で返す
            // （旧経路へ戻すのは計画時の形の不適格だけ）。
            let col = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, g.col_numel())
                .map_err(launch)?;
            let cmat = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, g.cout_cols_numel())
                .map_err(launch)?;
            let out_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
            let out_handle = out_dev_buf
                .downcast_handle::<MetalBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let out_buf = out_handle
                .buffer
                .as_ref()
                .ok_or_else(|| missing("output"))?;
            let bias_arg = match (b_buf, sg.bias_offset) {
                (Some(bb), Some(off)) => Some((bb, off)),
                _ => None,
            };
            let reorder = ic
                .prepare_conv_cols_to_nchw(
                    &cmat,
                    out_buf,
                    bias_arg,
                    crate::im2col::ConvReorderShape {
                        n_batch: g.n_batch,
                        cout: g.cout,
                        k_g: g.k_g,
                        p: g.p,
                        col_ld: g.col_ld,
                    },
                )
                .map_err(launch)?;
            planned
                .check_lens(w_buf.len(), col.len(), cmat.len())
                .map_err(launch)?;
            ic.encode_im2col_kmajor_tracked(&ctx, in_buf, &col, &sg.dims, g.col_ld, token)
                .map_err(launch)?;
            gemm.encode_strided_tiled_planned_tracked(
                &ctx,
                "conv_fwd_simdgroup_gemm",
                &planned,
                w_buf,
                &col,
                &cmat,
                token,
            )
            .map_err(launch)?;
            ic.encode_conv_cols_to_nchw_tracked(&ctx, &reorder, sg.act_relu, token)
                .map_err(launch)?;
            crate::conv_simdgroup_runtime::record_route(
                crate::conv_simdgroup_runtime::ConvRoute::FwdSimdgroup,
            );
            return Ok(out_dev_buf);
        }
        crate::conv_simdgroup_runtime::record_route(
            crate::conv_simdgroup_runtime::ConvRoute::FwdFallback,
        );

        // 確保はすべて最初の encode より前に行う。
        let col = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, plan.col_numel)
            .map_err(launch)?;
        let out_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let out_buf = out_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("output"))?;

        ic.encode_im2col_resident_tracked(&ctx, in_buf, &col, &plan.dims, token)
            .map_err(launch)?;
        // bias あり: `(n, g)` の NN を行方向 bias 融合のバッチ 1 dispatch で積む（積めない形状は下の
        // `(n, co)` ごとのループへ落とす。数値は同一）。
        if let (Some(bb), Some(bias_buf)) = (plan.bias_batch(), b_buf) {
            return gemm
                .encode_strided_batched_bias_prepared_tracked(
                    &ctx,
                    w_buf,
                    &col,
                    out_buf,
                    &bb.gemm,
                    crate::gemm::BatchedBias {
                        buf: bias_buf,
                        offset: bb.bias_offset,
                        sg: bb.bias_sg,
                        act_relu: plan.act_relu,
                    },
                    Some(token),
                )
                .map_err(launch)
                .map(|()| out_dev_buf);
        }
        for i in 0..plan.call_count() {
            let call = plan.call(i);
            // bias なしは A = weight・B = col、bias ありは A = col・B = weight（TN）。
            let (a_buf, b_op) = match plan.route {
                crate::conv_forward_model::ConvForwardRoute::NoBias => (w_buf, &col),
                crate::conv_forward_model::ConvForwardRoute::BiasPerChannel => (&col, w_buf),
            };
            let bias_arg = match (b_buf, call.bias_offset) {
                (Some(bb), Some(off)) => Some((bb, off)),
                _ => None,
            };
            gemm.encode_strided_bias_act_prepared_with_c_offset(
                &ctx,
                a_buf,
                call.a_offset,
                call.a_layout,
                b_op,
                call.b_offset,
                call.b_layout,
                bias_arg,
                plan.act_relu,
                out_buf,
                call.c_offset,
                call.m,
                call.n,
                call.k,
                Some(token),
            )
            .map_err(launch)?;
        }
        Ok(out_dev_buf)
    }

    /// [`BackendOps::conv2d_backward_weight_device_tracked`] の本体（イシュー #4514・親 #4488。承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-4・MT-16・MT-17）。
    ///
    /// # 構成
    /// 全検査と dispatch 計画は純関数 `conv_backward_model::plan_conv2d_backward_weight_device` が**最初の
    /// encode より前**に済ませる（A03・A04）。確保（col・dW 縮約前・db 用の転置済み行）をすべて済ませてから、
    /// im2col(input) → 全 `(n, g)` の NT の GEMM（バッチ軸 1 dispatch。不可なら `(n, g)` ごと）→ （db ありなら）`g` の転置 im2col の順に積み、
    /// **`grad` を書く 2 つの縮約を最後に 1 回の `ctx.encode`** で積む（途中の encode が失敗しても `grad` へは
    /// 何も積まれない。encode 時点で検出できる範囲）。新しいシェーダーも新規 `unsafe` もない。
    ///
    /// # 同期・生存契約
    /// 待たない。同期点は呼び出し元の最終 `download` へ集約される。`token` は全 encode へ渡す（L3）。
    /// スクラッチは `alloc_uninit_pooled`（GEMM・im2col が全要素を書く。被覆は単体テストで検証）で、
    /// プール返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` により GPU 完了まで繰り延べる（L4）。
    ///
    /// # 数値契約（bit 一致の目標。実機は未検証）
    /// 同一デバイスの Tape 経路と bit 一致する（`conv_backward_model` の doc）。成り立たない構成が実測で
    /// 見つかっても判定は緩めない。
    fn conv2d_backward_weight_device_impl(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        use crate::conv_backward_model::plan_conv2d_backward_weight_device;
        use crate::conv_forward_model::ViewSpec;

        for dev in [input.device(), g.device(), grad.device()] {
            if dev != Device::Metal {
                return Err(BackendError::DeviceMismatch);
            }
        }
        fn handle_of(
            b: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        ) -> Result<&MetalBufferHandle, BackendError> {
            b.downcast_handle::<MetalBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)
        }
        let (in_handle, g_handle, grad_handle) = (
            handle_of(input.buffer())?,
            handle_of(g.buffer())?,
            handle_of(grad)?,
        );
        // 論理長（確保なしの空バッファは 0）。範囲検査はプランが行う。
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let plan = plan_conv2d_backward_weight_device(
            ViewSpec {
                shape: input.shape(),
                offset: input.offset(),
                buf_len: len_of(in_handle),
            },
            ViewSpec {
                shape: g.shape(),
                offset: g.offset(),
                buf_len: len_of(g_handle),
            },
            params,
            len_of(grad_handle),
            offsets,
        )?;

        // 以降、プランが入力・g・grad の確保を保証している（numel > 0）。
        let in_buf = metal_buffer_ref(input.buffer(), "conv2d_backward_weight_device: input")?;
        let g_buf = metal_buffer_ref(g.buffer(), "conv2d_backward_weight_device: g")?;
        let grad_buf = metal_buffer_ref(grad, "conv2d_backward_weight_device: grad")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let ic = context_cache::cached_im2col(&ctx).map_err(launch)?;
        let gemm = context_cache::cached_gemm(&ctx).map_err(launch)?;
        // 確保はすべて最初の encode より前に行う。
        let col = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, plan.col_numel)
            .map_err(launch)?;
        let dw_full = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, plan.dw_full_numel)
            .map_err(launch)?;
        let rows = match plan.transpose_dims {
            Some(_) => Some(
                crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, plan.rows_numel)
                    .map_err(launch)?,
            ),
            None => None,
        };

        ic.encode_im2col_resident_tracked(&ctx, in_buf, &col, &plan.col_dims, token)
            .map_err(launch)?;
        if let Some(batch) = plan.dw_batch() {
            gemm.encode_strided_batched_prepared_tracked(
                &ctx,
                g_buf,
                &col,
                &dw_full,
                &batch,
                Some(token),
            )
            .map_err(launch)?;
        } else {
            for i in 0..plan.dw_call_count() {
                let call = plan.dw_call(i);
                gemm.encode_strided_bias_act_prepared_with_c_offset(
                    &ctx,
                    g_buf,
                    call.a_offset,
                    call.a_layout,
                    &col,
                    call.b_offset,
                    call.b_layout,
                    None,
                    false,
                    &dw_full,
                    call.c_offset,
                    call.m,
                    call.n,
                    call.k,
                    Some(token),
                )
                .map_err(launch)?;
            }
        }
        if let (Some(td), Some(rows)) = (plan.transpose_dims.as_ref(), rows.as_ref()) {
            ic.encode_im2col_resident_tracked(&ctx, g_buf, rows, td, token)
                .map_err(launch)?;
        }
        // `grad` を書くのはこの 1 回の encode だけ。
        let mut reduces = vec![(&dw_full, plan.dw_reduce())];
        if let (Some(rows), Some(db)) = (rows.as_ref(), plan.db_reduce()) {
            reduces.push((rows, db));
        }
        gemm.encode_bias_grad_reduces_with_offsets(&ctx, grad_buf, &reduces, Some(token))
            .map_err(launch)?;
        Ok(())
    }

    /// [`BackendOps::conv2d_backward_input_device_tracked`] の本体（イシュー #4514。承認記録 §12 の
    /// MT-5・MT-16）。検査と計画は `conv_backward_model::plan_conv2d_backward_input_device` が最初の encode
    /// より前に済ませる。全 `(n, g)` の TN の GEMM（`w_gᵀ @ g`。バッチ軸 1 dispatch。不可なら `(n, g)` ごと）で d_col `[N, G, K_g, P]` を作り、
    /// `MetalIm2col::encode_col2im_resident_tracked` で dX へ積む（待たない・`token` は全 encode へ。L3）。
    /// d_col は `alloc_uninit_pooled`（GEMM が全要素を書く）、dX は呼び出し元へ escape するため
    /// `static_metal_memory()` で確保する。入力が空なら確保だけを返す。
    ///
    /// `ConvBackwardInputPlan::simdgroup` が適格なら、g の並べ替え → simdgroup GEMM（co 昇順の単一 K ループ。
    /// `should_split_k` を通らない）→ k-major col2im（soft-f64・(kh, kw) 昇順は不変）を積む。数値は REQ-2 判定で、
    /// Tape 経路との bit 一致は M4 での観測（fwd と同じ位置づけ）。
    fn conv2d_backward_input_device_impl(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::conv_backward_model::plan_conv2d_backward_input_device;
        use crate::conv_forward_model::ViewSpec;

        if weight.device() != Device::Metal || g.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let w_handle = weight
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let g_handle = g
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let plan = plan_conv2d_backward_input_device(
            ViewSpec {
                shape: weight.shape(),
                offset: weight.offset(),
                buf_len: len_of(w_handle),
            },
            ViewSpec {
                shape: g.shape(),
                offset: g.offset(),
                buf_len: len_of(g_handle),
            },
            input_shape,
            params,
        )?;

        let mem = static_metal_memory()?;
        if plan.in_numel == 0 {
            return mem.alloc_zeroed(&plan.input_shape);
        }
        let w_buf = metal_buffer_ref(weight.buffer(), "conv2d_backward_input_device: weight")?;
        let g_buf = metal_buffer_ref(g.buffer(), "conv2d_backward_input_device: g")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let ic = context_cache::cached_im2col(&ctx).map_err(launch)?;
        let gemm = context_cache::cached_gemm(&ctx).map_err(launch)?;

        // 統合 GEMM 経路（g の並べ替え → simdgroup GEMM → k-major col2im）。判定と GEMM の計画は最初の
        // 確保・encode より前に済ませ、外れたら従来の経路へ戻る。
        let gate = crate::conv_forward_model::ConvSimdgroupGate {
            apple7: ctx.caps().metal_apple7_supported,
            enabled: crate::conv_simdgroup_runtime::enabled(),
        };
        let sg_route = match plan.simdgroup(gate) {
            None => None,
            Some(sg) => {
                let c = sg.gemm;
                match gemm.plan_strided_tiled(
                    &ctx,
                    w_buf.len(),
                    c.a_offset,
                    c.a_layout,
                    sg.geometry.cout_cols_numel(),
                    c.b_offset,
                    c.b_layout,
                    sg.geometry.col_numel(),
                    c.m,
                    c.n,
                    c.k,
                ) {
                    Ok(planned) => Some((sg, planned)),
                    Err(e) if is_unified_gemm_shape_ineligible(&e) => None,
                    Err(e) => return Err(launch(e)),
                }
            }
        };
        if let Some((sg, planned)) = sg_route {
            let geo = sg.geometry;
            // 確保と検査（MT-3・GEMM のバッファ長を含む）はすべて最初の encode より前に行う。g の並べ替えと
            // GEMM が全要素（pad 列を含む）を書く。ここ以降の検査失敗は旧経路へ戻らず `Err` で返す
            // （旧経路へ戻すのは計画時の形の不適格だけ）。
            let g_cols =
                crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, geo.cout_cols_numel())
                    .map_err(launch)?;
            let d_col = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, geo.col_numel())
                .map_err(launch)?;
            let dx_dev_buf = mem.alloc_zeroed(&plan.input_shape)?;
            let dx_buf = metal_buffer_ref(&dx_dev_buf, "conv2d_backward_input_device: output")?;
            let reorder = ic
                .prepare_conv_nchw_to_cols(
                    g_buf,
                    sg.g_offset,
                    &g_cols,
                    crate::im2col::ConvReorderShape {
                        n_batch: geo.n_batch,
                        cout: geo.cout,
                        k_g: geo.k_g,
                        p: geo.p,
                        col_ld: geo.col_ld,
                    },
                )
                .map_err(launch)?;
            planned
                .check_lens(w_buf.len(), g_cols.len(), d_col.len())
                .map_err(launch)?;
            ic.encode_conv_nchw_to_cols_tracked(&ctx, &reorder, token)
                .map_err(launch)?;
            gemm.encode_strided_tiled_planned_tracked(
                &ctx,
                "conv_dx_simdgroup_gemm",
                &planned,
                w_buf,
                &g_cols,
                &d_col,
                token,
            )
            .map_err(launch)?;
            ic.encode_col2im_kmajor_tracked(&ctx, &d_col, dx_buf, &sg.dims, geo.col_ld, token)
                .map_err(launch)?;
            crate::conv_simdgroup_runtime::record_route(
                crate::conv_simdgroup_runtime::ConvRoute::DxSimdgroup,
            );
            return Ok(dx_dev_buf);
        }
        crate::conv_simdgroup_runtime::record_route(
            crate::conv_simdgroup_runtime::ConvRoute::DxFallback,
        );

        // 確保はすべて最初の encode より前に行う。
        let d_col = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, plan.col_numel)
            .map_err(launch)?;
        let dx_dev_buf = mem.alloc_zeroed(&plan.input_shape)?;
        let dx_buf = metal_buffer_ref(&dx_dev_buf, "conv2d_backward_input_device: output")?;

        if let Some(batch) = plan.batch() {
            gemm.encode_strided_batched_prepared_tracked(
                &ctx,
                w_buf,
                g_buf,
                &d_col,
                &batch,
                Some(token),
            )
            .map_err(launch)?;
        } else {
            for i in 0..plan.call_count() {
                let call = plan.call(i);
                gemm.encode_strided_bias_act_prepared_with_c_offset(
                    &ctx,
                    w_buf,
                    call.a_offset,
                    call.a_layout,
                    g_buf,
                    call.b_offset,
                    call.b_layout,
                    None,
                    false,
                    &d_col,
                    call.c_offset,
                    call.m,
                    call.n,
                    call.k,
                    Some(token),
                )
                .map_err(launch)?;
            }
        }
        ic.encode_col2im_resident_tracked(&ctx, &d_col, dx_buf, &plan.dims, token)
            .map_err(launch)?;
        Ok(dx_dev_buf)
    }

    /// [`BackendOps::max_pool2d_forward_device_tracked`] の本体（イシュー #4515・親 #4488。承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-6・§15）。
    ///
    /// 全検査は純関数 `max_pool_device_model::plan_max_pool2d_forward_device` が**最初の確保・encode
    /// より前**に済ませる（A03・A04）。続いて出力を `static_metal_memory()` で確保し、既存の
    /// `max_pool2d_f32` を `MetalPooling::encode_max_pool2d_resident_tracked` で積む（新しいシェーダー・
    /// 新規 `unsafe` なし）。索引はトレイト契約により返さず、scratch へ捨てる。
    ///
    /// 待たない（`download`／`synchronize` しない）。`token` は `ctx.encode` へ渡す（L3）。空出力
    /// （`N == 0` 等）は起動せずゼロ確保だけ返す。数値は同じカーネル・同じ入力なので Tape 経路
    /// （`MetalBackendOps::max_pool2d`）の値と bit 一致する（実機は未検証）。
    fn max_pool2d_forward_device_impl(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &Pool2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::max_pool_device_model::plan_max_pool2d_forward_device;

        if input.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let in_handle = input
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let in_len = in_handle
            .buffer
            .as_ref()
            .map_or(0, crate::buffer::MetalBuffer::len);
        let plan = plan_max_pool2d_forward_device(input.shape(), in_len, params)?;

        let mem = static_metal_memory()?;
        if plan.out_numel == 0 {
            return mem.alloc_zeroed(&plan.out_shape);
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "max_pool2d_forward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let in_buf = in_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let pooling = context_cache::cached_pooling(&ctx).map_err(launch)?;
        // 確保はすべて最初の encode より前に行う。
        let out_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let out_buf = out_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("output"))?;
        pooling
            .encode_max_pool2d_resident_tracked(&ctx, in_buf, out_buf, &plan.dims, token)
            .map_err(launch)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::max_pool2d_backward_device_tracked`] の本体（イシュー #4515。承認記録 §12 の MT-7・
    /// §15）。新設シェーダー `max_pool2d_backward_f32`（unsafe なし）が、勝者を `input` から再計算して
    /// 1 スレッド = dX の 1 要素で `g` を加算する。
    ///
    /// 検査は純関数 `plan_max_pool2d_backward_device` が最初の確保・encode より前に済ませる。dX は
    /// 呼び出し元へ escape するので `static_metal_memory()` で確保する。待たない。数値は Tape の
    /// `Op::MaxPool2d` VJP（`[N*C, H*W]` 上の `scatter` Add）と同じ加算順・初期値・丸めで、bit 一致を
    /// 目標とする（静的な根拠は `max_pool_device_model`・`shaders/pooling_backward.metal`。実機は未検証）。
    fn max_pool2d_backward_device_impl(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Pool2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::conv_forward_model::ViewSpec;
        use crate::max_pool_device_model::plan_max_pool2d_backward_device;

        if input.device() != Device::Metal || g.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let x_handle = input
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let g_handle = g
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let plan = plan_max_pool2d_backward_device(
            ViewSpec {
                shape: input.shape(),
                offset: input.offset(),
                buf_len: len_of(x_handle),
            },
            ViewSpec {
                shape: g.shape(),
                offset: g.offset(),
                buf_len: len_of(g_handle),
            },
            params,
        )?;

        let mem = static_metal_memory()?;
        if plan.in_numel == 0 || plan.out_numel == 0 {
            return mem.alloc_zeroed(&plan.in_shape);
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "max_pool2d_backward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let x_buf = x_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let g_buf = g_handle.buffer.as_ref().ok_or_else(|| missing("g"))?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let pooling_bwd = context_cache::cached_pooling_backward(&ctx).map_err(launch)?;
        let dx_dev_buf = mem.alloc_zeroed(&plan.in_shape)?;
        let dx_handle = dx_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let dx_buf = dx_handle.buffer.as_ref().ok_or_else(|| missing("dx"))?;
        pooling_bwd
            .encode_max_pool2d_backward_resident_tracked(&ctx, x_buf, g_buf, dx_buf, &plan, token)
            .map_err(launch)?;
        Ok(dx_dev_buf)
    }

    /// [`BackendOps::multihead_attention_forward_device_tracked`] の本体
    /// （承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-11・MT-16・MT-18、§17）。
    ///
    /// # 構成
    /// 全検査と dispatch 計画は純関数 `mha_device_model::plan_mha_forward_device` が**最初の確保・encode
    /// より前**に済ませる（A03・A04）。続いて射影 3 本（bias は GEMM の epilogue）→ q の scale 乗算 →
    /// `(b, h)` ごとの QKᵀ（head 分割は strided view の直読みでコピーなし）→ softmax → `(b, h)` ごとの AV
    /// → head 結合（新設 `mha_permute_0213_f32`）→ out 射影を、既存の encode-only 入口で待たずに積む。
    /// 新設は MSL 2 本（`shaders/mha.metal`）だけで、この関数に `unsafe` はない。
    ///
    /// # 失敗の境界（fail-closed。いずれも最初の確保・書き込みより前）
    /// device・ハンドル型・形状・head 数・bias の all-or-none・要素数の積・u32／i32 の上限・view 範囲。
    /// 空形状と、Tape の射影・head GEMM（QKᵀ・AV）が split-K 経路へ振り向けられる形状（`MetalGemm::auto_route_is_split_k`。
    /// 結合順序が異なり構造上 bit 一致しない）は `Unsupported`（確保版へ任せる。黙って別カーネルで
    /// 計算しない）。
    ///
    /// # 同期・生存契約
    /// 待たない（`download`／`synchronize` しない）。`token` は全 `ctx.encode` へ渡す（L3）。scratch は
    /// pooled で、全要素を書いてから読む（`alloc_uninit_pooled`）。返却は `PooledMetalHandle::drop` →
    /// `ctx.defer_pool_return` により GPU 完了まで繰り延べられる（L4）。出力は呼び出し元へ escape するため
    /// `static_metal_memory()` で確保する。
    ///
    /// # 数値契約（bit 一致の目標。実機は未検証）
    /// 同一デバイスの Tape 経路 `MultiheadAttentionVars::forward` と bit 一致する。静的な根拠は
    /// `mha_device_model` の doc。成り立たない構成が実測で見つかっても判定は緩めない（実測は #4520）。
    fn multihead_attention_forward_device_impl(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::buffer::MetalBuffer;
        use crate::conv_forward_model::ViewSpec;
        use crate::mha_device_model::plan_mha_forward_device;

        if input.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let in_handle = input
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let w_views = [
            params.q_weight,
            params.k_weight,
            params.v_weight,
            params.out_weight,
        ];
        let b_views = [params.q_bias, params.k_bias, params.v_bias, params.out_bias];
        let mut w_handles: Vec<&MetalBufferHandle> = Vec::with_capacity(4);
        for w in &w_views {
            w_handles.push(ln_handle_of(w)?);
        }
        let mut b_handles: Vec<Option<&MetalBufferHandle>> = Vec::with_capacity(4);
        for b in &b_views {
            b_handles.push(b.as_ref().map(ln_handle_of).transpose()?);
        }
        let w_specs = [0, 1, 2, 3].map(|i| ViewSpec {
            shape: w_views[i].shape(),
            offset: w_views[i].offset(),
            buf_len: len_of(w_handles[i]),
        });
        let b_specs = [0, 1, 2, 3].map(|i| match (b_views[i].as_ref(), b_handles[i]) {
            (Some(v), Some(h)) => Some(ViewSpec {
                shape: v.shape(),
                offset: v.offset(),
                buf_len: len_of(h),
            }),
            _ => None,
        });
        let plan = plan_mha_forward_device(
            input.shape(),
            len_of(in_handle),
            w_specs,
            b_specs,
            params.num_heads,
        )?;

        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "multihead_attention_forward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let x_buf = in_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let mut w_bufs: Vec<&MetalBuffer> = Vec::with_capacity(4);
        for h in &w_handles {
            w_bufs.push(h.buffer.as_ref().ok_or_else(|| missing("weight"))?);
        }
        let mut b_bufs: Vec<Option<&MetalBuffer>> = Vec::with_capacity(4);
        for h in &b_handles {
            b_bufs.push(match h {
                Some(h) => Some(h.buffer.as_ref().ok_or_else(|| missing("bias"))?),
                None => None,
            });
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let gemm = context_cache::cached_gemm(&ctx).map_err(launch)?;
        let softmax = context_cache::cached_softmax(&ctx).map_err(launch)?;
        let mha = context_cache::cached_mha(&ctx).map_err(launch)?;
        // Tape の GEMM（`dispatch_auto`）が split-K へ振り向ける形状は bit 一致しないので、確保・書き込み
        // より前に拒否する。射影 4 本は `(B*L, E, E)`、`(b, h)` ごとの QKᵀ は `(L, L, Dh)`、AV は
        // `(L, Dh, L)`（k=L が大きく m・n が小さい AV は特に振り向けられやすい）。
        for (name, (gm, gn, gk)) in [
            ("projection", (plan.bl, plan.e, plan.e)),
            ("QK^T head", (plan.l, plan.l, plan.dh)),
            ("AV head", (plan.l, plan.dh, plan.l)),
        ] {
            if gemm.auto_route_is_split_k(&ctx, gm, gn, gk) {
                return Err(BackendError::Unsupported(format!(
                    "multihead_attention_forward_device_tracked: {name} GEMM shape ({gm}, {gn}, {gk}) \
                     takes the split-K route on the Tape path and is not reproduced bit-for-bit"
                )));
            }
        }

        // 確保はすべて最初の encode より前に行う。scratch は全要素を書いてから読む。
        let n_io = plan.io_numel;
        let n_sc = plan.scores_numel;
        let alloc = |len: usize| MetalBuffer::alloc_uninit_pooled(&ctx, len).map_err(launch);
        let qp = alloc(n_io)?;
        let kp = alloc(n_io)?;
        let vp = alloc(n_io)?;
        let qs = alloc(n_io)?;
        let scores = alloc(n_sc)?;
        let weights = alloc(n_sc)?;
        let attn = alloc(n_io)?;
        let merged = alloc(n_io)?;
        let mem = static_metal_memory()?;
        let out_dev_buf = mem.alloc_zeroed(input.shape())?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let out_buf = out_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("output"))?;

        let enc = MhaEncoder {
            ctx: &ctx,
            gemm: &gemm,
            softmax: &softmax,
            mha: &mha,
            token,
        };
        enc.forward_stages(
            &plan,
            x_buf,
            &w_bufs,
            &b_bufs,
            &MhaStageBufs {
                qp: &qp,
                kp: &kp,
                vp: &vp,
                qs: &qs,
                scores: &scores,
                weights: &weights,
                attn: &attn,
                merged: &merged,
            },
        )?;
        enc.projection(&plan, 3, &merged, w_bufs[3], b_bufs[3], out_buf)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::multihead_attention_backward_device_tracked`] の本体
    /// （承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-12・MT-16・MT-17・MT-18、§18）。
    ///
    /// # 構成
    /// 全検査と dispatch 計画は純関数 `plan_mha_forward_device`（形状・head 数・bias・view 範囲・u32／i32 上限）と
    /// `plan_mha_backward_device`（upstream・勾配 offset の範囲と重なり）が最初の確保・encode より前に済ませる（A03・A04）。
    /// 続いて forward の段を再計算し（中間値は受け取らない契約）、CPU 部品と同じ順で逆伝播を待たずに積む:
    /// out 射影の逆（`dWo`＋`dbo`・`d_merged`）→ AV の逆 → softmax の逆（新設 `mha_softmax_vjp_f32`。MT-12・soft-f64）→
    /// QKᵀ の逆 → scale・head 分割の逆（流用）→ q・k・v 射影の逆 → `dx = (dx_v + dx_k) + dx_q`（新設 `mha_add_f32`）。
    /// 新設は MSL 2 本（`shaders/mha_backward.metal`）だけで、この関数に `unsafe` はない。
    ///
    /// # 失敗の境界（fail-closed。いずれも最初の確保・書き込みより前）
    /// device・ハンドル型・形状・head 数・bias の all-or-none・offset の範囲と重なり・要素数の積・u32／i32 の上限・view 範囲。
    /// 空形状と、Tape の射影・head GEMM が split-K 経路へ振り向けられる形状（forward と同じ判定）は `Unsupported`
    /// （学習チェーンは書き込み後の `Unsupported` を poison に変えるため、backward だけが余分に拒否する形を作らない）。
    /// 別名（`grads` の裏の MTLBuffer が input・upstream・weight・bias のいずれかと同一）は契約違反として `InvalidArgument` で
    /// 拒否する（多層防御。`mha_device_model::check_grads_not_aliased`）。
    /// # 同期・生存契約
    /// 待たない（`download`／`synchronize` しない）。`token` は全 `ctx.encode` へ渡す（L3）。scratch は pooled で全要素を書いてから
    /// 読む（`alloc_uninit_pooled`）。返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` により GPU 完了まで繰り延べられる
    /// （L4）。出力 `dx` は呼び出し元へ escape するため `static_metal_memory()` で確保する。
    ///
    /// # 数値契約（bit 一致の目標。実機は未検証）
    /// 同一デバイスの Tape 経路の逆伝播と bit 一致する（NaN はクラス一致）。静的な根拠は `mha_device_model` の doc と監査記録 §18。
    /// 成り立たない構成が実測で見つかっても判定は緩めない（実測は #4520）。
    fn multihead_attention_backward_device_impl(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        upstream: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        grads: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        offsets: &fandhe_ai_tensor_core::MhaBackwardGradOffsets,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::buffer::MetalBuffer;
        use crate::conv_forward_model::ViewSpec;
        use crate::mha_device_model::{
            MhaGradLayout, plan_mha_backward_device, plan_mha_forward_device,
        };

        if input.device() != Device::Metal
            || upstream.device() != Device::Metal
            || grads.device() != Device::Metal
        {
            return Err(BackendError::DeviceMismatch);
        }
        let in_handle = input
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let up_handle = upstream
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let grads_handle = grads
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let w_views = [
            params.q_weight,
            params.k_weight,
            params.v_weight,
            params.out_weight,
        ];
        let b_views = [params.q_bias, params.k_bias, params.v_bias, params.out_bias];
        let mut w_handles: Vec<&MetalBufferHandle> = Vec::with_capacity(4);
        for w in &w_views {
            w_handles.push(ln_handle_of(w)?);
        }
        let mut b_handles: Vec<Option<&MetalBufferHandle>> = Vec::with_capacity(4);
        for b in &b_views {
            b_handles.push(b.as_ref().map(ln_handle_of).transpose()?);
        }
        let w_specs = [0, 1, 2, 3].map(|i| ViewSpec {
            shape: w_views[i].shape(),
            offset: w_views[i].offset(),
            buf_len: len_of(w_handles[i]),
        });
        let b_specs = [0, 1, 2, 3].map(|i| match (b_views[i].as_ref(), b_handles[i]) {
            (Some(v), Some(h)) => Some(ViewSpec {
                shape: v.shape(),
                offset: v.offset(),
                buf_len: len_of(h),
            }),
            _ => None,
        });
        let fwd_plan = plan_mha_forward_device(
            input.shape(),
            len_of(in_handle),
            w_specs,
            b_specs,
            params.num_heads,
        )?;
        let plan = plan_mha_backward_device(
            fwd_plan,
            upstream.shape(),
            len_of(up_handle),
            MhaGradLayout {
                grad_numel: grads.numel(),
                w_offsets: [
                    offsets.q_weight,
                    offsets.k_weight,
                    offsets.v_weight,
                    offsets.out_weight,
                ],
                b_offsets: [
                    offsets.q_bias,
                    offsets.k_bias,
                    offsets.v_bias,
                    offsets.out_bias,
                ],
            },
        )?;
        let f = &plan.fwd;

        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "multihead_attention_backward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let x_buf = in_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let up_buf = up_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("upstream"))?;
        let mut w_bufs: Vec<&MetalBuffer> = Vec::with_capacity(4);
        for h in &w_handles {
            w_bufs.push(h.buffer.as_ref().ok_or_else(|| missing("weight"))?);
        }
        let mut b_bufs: Vec<Option<&MetalBuffer>> = Vec::with_capacity(4);
        for h in &b_handles {
            b_bufs.push(match h {
                Some(h) => Some(h.buffer.as_ref().ok_or_else(|| missing("bias"))?),
                None => None,
            });
        }

        // 多層防御（#4564）: `grads`（書き込み先）の裏の MTLBuffer が読み取り専用の入力系と同一なら、
        // GPU 上で読み書きが競合するため最初の確保・encode より前に `InvalidArgument` で拒否する。
        // `grad_numel > 0` は plan が保証している。id の作り方は `encoder_args::check_buffer_args` と同じ。
        let grads_buf = grads_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("grads"))?;
        let buf_id = |b: &MetalBuffer| std::ptr::from_ref(b.raw()).cast::<()>() as usize;
        let mut alias_others: Vec<(&'static str, usize)> =
            vec![("input", buf_id(x_buf)), ("upstream", buf_id(up_buf))];
        for (name, b) in ["q_weight", "k_weight", "v_weight", "out_weight"]
            .into_iter()
            .zip(&w_bufs)
        {
            alias_others.push((name, buf_id(b)));
        }
        for (name, b) in ["q_bias", "k_bias", "v_bias", "out_bias"]
            .into_iter()
            .zip(&b_bufs)
        {
            if let Some(b) = b {
                alias_others.push((name, buf_id(b)));
            }
        }
        crate::mha_device_model::check_grads_not_aliased(buf_id(grads_buf), &alias_others)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let gemm = context_cache::cached_gemm(&ctx).map_err(launch)?;
        let softmax = context_cache::cached_softmax(&ctx).map_err(launch)?;
        let mha = context_cache::cached_mha(&ctx).map_err(launch)?;
        let bwd = context_cache::cached_mha_backward(&ctx).map_err(launch)?;
        // forward と同じ集合を、確保・書き込みより前に拒否する（forward の doc を参照）。再計算する forward の
        // 段が Tape と同じカーネルで積めない形状では、backward も bit 一致を主張できない。
        for (name, (gm, gn, gk)) in [
            ("projection", (f.bl, f.e, f.e)),
            ("QK^T head", (f.l, f.l, f.dh)),
            ("AV head", (f.l, f.dh, f.l)),
        ] {
            if gemm.auto_route_is_split_k(&ctx, gm, gn, gk) {
                return Err(BackendError::Unsupported(format!(
                    "multihead_attention_backward_device_tracked: {name} GEMM shape ({gm}, {gn}, {gk}) \
                     takes the split-K route on the Tape path and is not reproduced bit-for-bit"
                )));
            }
        }

        // 確保はすべて最初の encode より前に行う。scratch は全要素を書いてから読む。
        let n_io = f.io_numel;
        let n_sc = f.scores_numel;
        let alloc = |len: usize| MetalBuffer::alloc_uninit_pooled(&ctx, len).map_err(launch);
        let qp = alloc(n_io)?;
        let kp = alloc(n_io)?;
        let vp = alloc(n_io)?;
        let qs = alloc(n_io)?;
        let scores = alloc(n_sc)?;
        let weights = alloc(n_sc)?;
        let attn = alloc(n_io)?;
        let merged = alloc(n_io)?;
        let d_merged = alloc(n_io)?;
        let d_weights = alloc(n_sc)?;
        let d_scores = alloc(n_sc)?;
        let dv_heads = alloc(n_io)?;
        let dqs_heads = alloc(n_io)?;
        let dk_heads = alloc(n_io)?;
        let dq_heads = alloc(n_io)?;
        let g_proj = [alloc(n_io)?, alloc(n_io)?, alloc(n_io)?];
        let dx_proj = [alloc(n_io)?, alloc(n_io)?, alloc(n_io)?];
        let dx_tmp = alloc(n_io)?;
        let mem = static_metal_memory()?;
        let dx_dev_buf = mem.alloc_zeroed(input.shape())?;
        let dx_handle = dx_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let dx_buf = dx_handle.buffer.as_ref().ok_or_else(|| missing("dx"))?;
        let grads_buf = metal_buffer_ref(grads, "multihead_attention_backward_device: grads")?;

        let enc = MhaEncoder {
            ctx: &ctx,
            gemm: &gemm,
            softmax: &softmax,
            mha: &mha,
            token,
        };
        // 1. forward の段の再計算（out 射影は不要）。
        enc.forward_stages(
            f,
            x_buf,
            &w_bufs,
            &b_bufs,
            &MhaStageBufs {
                qp: &qp,
                kp: &kp,
                vp: &vp,
                qs: &qs,
                scores: &scores,
                weights: &weights,
                attn: &attn,
                merged: &merged,
            },
        )?;
        // 2. out 射影の逆（dWo・dbo は 1 回の encode で grads の 2 つの offset へ）。
        enc.weight_grad(&plan, 3, &merged, up_buf, grads_buf)?;
        enc.strided(plan.dx_call(3)?, up_buf, w_bufs[3], None, &d_merged)?;
        // 3. AV の逆（head 結合の逆はコピーせず `d_merged` の view を読む）。
        for i in 0..f.head_pairs() {
            enc.head_gemm(plan.dweights_call(i)?, &d_merged, &vp, &d_weights)?;
            enc.head_gemm(plan.dv_call(i)?, &weights, &d_merged, &dv_heads)?;
        }
        // 4. softmax の逆（新設。soft-f64）。
        bwd.encode_softmax_vjp_resident_tracked(
            &ctx,
            &weights,
            &d_weights,
            &d_scores,
            f.b * f.h * f.l,
            f.l,
            token,
        )
        .map_err(launch)?;
        // 5. QKᵀ の逆。
        for i in 0..f.head_pairs() {
            enc.head_gemm(plan.dqs_call(i)?, &d_scores, &kp, &dqs_heads)?;
            enc.head_gemm(plan.dk_call(i)?, &d_scores, &qs, &dk_heads)?;
        }
        // 6. scale の逆と head 分割の逆（`[B, H, L, Dh]` → `[B, L, H, Dh]` = `[B*L, E]`）。
        mha.encode_scale_resident_tracked(&ctx, &dqs_heads, &dq_heads, n_io, f.scale_bits, token)
            .map_err(launch)?;
        for (src, dst) in [
            (&dq_heads, &g_proj[0]),
            (&dk_heads, &g_proj[1]),
            (&dv_heads, &g_proj[2]),
        ] {
            mha.encode_permute_0213_resident_tracked(&ctx, src, dst, [f.b, f.h, f.l, f.dh], token)
                .map_err(launch)?;
        }
        // 7. q・k・v 射影の逆。
        for p in 0..3 {
            enc.weight_grad(&plan, p, x_buf, &g_proj[p], grads_buf)?;
            enc.strided(plan.dx_call(p)?, &g_proj[p], w_bufs[p], None, &dx_proj[p])?;
        }
        // 8. dx = (dx_v + dx_k) + dx_q（Tape が x の 3 本の reshape ノードを v → k → q の順に累積する順）。
        bwd.encode_add_resident_tracked(&ctx, &dx_proj[2], &dx_proj[1], &dx_tmp, n_io, token)
            .map_err(launch)?;
        bwd.encode_add_resident_tracked(&ctx, &dx_tmp, &dx_proj[0], dx_buf, n_io, token)
            .map_err(launch)?;
        Ok(dx_dev_buf)
    }

    /// [`BackendOps::layer_norm_forward_device_tracked`] の本体（イシュー #4516・親 #4488。承認記録
    /// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-8・§16）。
    ///
    /// 全検査は純関数 `layer_norm_device_model::plan_layer_norm_forward_device` が**最初の確保・encode
    /// より前**に済ませる（A03・A04。MT-3 の検査は `MetalLayerNorm::encode_layer_norm_resident_tracked`
    /// が最初の encode より前に行う）。続いて出力を `static_metal_memory()` で確保し、既存の
    /// `layer_norm_f32` を待たない encode で積む（MSL 変更なし）。w／b が無いときはホスト経路と同じく
    /// `hidden` 要素のゼロ確保ダミーを結線し `has_weight`／`has_bias = 0` を渡す。
    ///
    /// 待たない（`download`／`synchronize` しない）。`token` は `ctx.encode` へ渡す（L3）。空出力は
    /// 起動せずゼロ確保だけ返す。数値は Tape 経路（`MetalBackendOps::layer_norm`）と同じカーネル・同じ
    /// スカラー・同じ入力値なので bit 一致を目標とする（静的な根拠は監査記録 §16。実機は未検証）。
    fn layer_norm_forward_device_impl(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::buffer::MetalBuffer;
        use crate::conv_forward_model::ViewSpec;
        use crate::layer_norm::LnBuf;
        use crate::layer_norm_device_model::plan_layer_norm_forward_device;

        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let x_handle = ln_handle_of(&src)?;
        let w_handle = weight.as_ref().map(ln_handle_of).transpose()?;
        let b_handle = bias.as_ref().map(ln_handle_of).transpose()?;
        let spec = |v: &'_ DeviceBufferView<'_>, h: &MetalBufferHandle| -> (usize, usize) {
            (v.offset(), len_of(h))
        };
        let (x_off, x_len) = spec(&src, x_handle);
        let plan = plan_layer_norm_forward_device(
            ViewSpec {
                shape: src.shape(),
                offset: x_off,
                buf_len: x_len,
            },
            weight.as_ref().zip(w_handle).map(|(v, h)| ViewSpec {
                shape: v.shape(),
                offset: v.offset(),
                buf_len: len_of(h),
            }),
            bias.as_ref().zip(b_handle).map(|(v, h)| ViewSpec {
                shape: v.shape(),
                offset: v.offset(),
                buf_len: len_of(h),
            }),
            eps,
        )?;

        let mem = static_metal_memory()?;
        if plan.numel == 0 {
            return mem.alloc_zeroed(&plan.out_shape);
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "layer_norm_forward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let x_buf = x_handle.buffer.as_ref().ok_or_else(|| missing("input"))?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let layer_norm = context_cache::cached_layer_norm(&ctx).map_err(launch)?;
        // 確保はすべて最初の encode より前に行う。w／b が無いときのダミーは GPU 完了まで繰り延べて
        // プールへ返る（`PooledMetalHandle::drop` → `ctx.defer_pool_return`。L4）。
        let w_dummy = match w_handle {
            Some(_) => None,
            None => Some(MetalBuffer::alloc_zeroed_pooled(&ctx, plan.hidden).map_err(launch)?),
        };
        let b_dummy = match b_handle {
            Some(_) => None,
            None => Some(MetalBuffer::alloc_zeroed_pooled(&ctx, plan.hidden).map_err(launch)?),
        };
        let out_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let out_buf = out_handle
            .buffer
            .as_ref()
            .ok_or_else(|| missing("output"))?;
        let w_buf = match (w_handle, w_dummy.as_ref()) {
            (Some(h), _) => h.buffer.as_ref().ok_or_else(|| missing("weight"))?,
            (None, Some(d)) => d,
            (None, None) => return Err(missing("weight")),
        };
        let b_buf = match (b_handle, b_dummy.as_ref()) {
            (Some(h), _) => h.buffer.as_ref().ok_or_else(|| missing("bias"))?,
            (None, Some(d)) => d,
            (None, None) => return Err(missing("bias")),
        };
        layer_norm
            .encode_layer_norm_resident_tracked(
                &ctx,
                LnBuf {
                    buf: x_buf,
                    offset: plan.x_off,
                },
                LnBuf {
                    buf: w_buf,
                    offset: plan.w_off.unwrap_or(0),
                },
                LnBuf {
                    buf: b_buf,
                    offset: plan.b_off.unwrap_or(0),
                },
                plan.w_off.is_some(),
                plan.b_off.is_some(),
                out_buf,
                eps,
                plan.rows,
                plan.hidden,
                token,
            )
            .map_err(launch)?;
        Ok(out_dev_buf)
    }

    /// [`BackendOps::layer_norm_backward_device_tracked`] の本体（イシュー #4516。承認記録 §12 の MT-9
    /// 〔dx〕・MT-10〔dγ・dβ〕・§16）。
    ///
    /// 検査は純関数 `plan_layer_norm_backward_device` が最初の確保・encode より前に済ませ、MT-3 の検査
    /// （範囲・整列・重なり）は `precheck_layer_norm_backward_resident` が 2 起動ぶんをまとめて、転置を含む
    /// **最初の encode より前**に行う（検査 → 転置 → dx → dwdb の順に積む）。`g_layout == Transposed`（直後が Linear の常用構成）は、既存の `im2col_f32`
    /// （純コピー）を転置器として行優先の作業バッファへ写す（`layer_norm_device_model` の doc。MT-4 の
    /// 流用先の追加）。dx は呼び出し元へ escape するので `static_metal_memory()` で確保する。dγ・dβ は
    /// `grad` の `dw_offset`・`db_offset` へ**上書き**する。dwdb カーネルは両方を無条件に書くため、不要な
    /// 側は `hidden` 要素の scratch へ向け、`grad` には絶対に結線しない。
    ///
    /// 待たない。`Err` のとき `grad` も出力も書かない（検査はすべて先行）。数値は Tape の
    /// `MetalBackendOps::layer_norm_backward`（同じ dx・dwdb カーネル）と同じ値で動き、bit 一致を目標と
    /// する（実機は未検証）。
    #[allow(clippy::too_many_arguments)] // 部品の契約（x・w・g・layout・eps・grad・offset 2 つ・token）を 1 か所に保つ。
    fn layer_norm_backward_device_impl(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        eps: f32,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        use crate::buffer::MetalBuffer;
        use crate::conv_forward_model::ViewSpec;
        use crate::layer_norm::LnBuf;
        use crate::layer_norm_device_model::plan_layer_norm_backward_device;
        use crate::norm_backward::LnBwdResident;

        let len_of =
            |h: &MetalBufferHandle| h.buffer.as_ref().map_or(0, crate::buffer::MetalBuffer::len);
        let x_handle = ln_handle_of(&x)?;
        let g_handle = ln_handle_of(&g)?;
        let w_handle = weight.as_ref().map(ln_handle_of).transpose()?;
        if grad.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let grad_numel = grad.numel();
        let grad_handle = grad
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let plan = plan_layer_norm_backward_device(
            ViewSpec {
                shape: x.shape(),
                offset: x.offset(),
                buf_len: len_of(x_handle),
            },
            weight.as_ref().zip(w_handle).map(|(v, h)| ViewSpec {
                shape: v.shape(),
                offset: v.offset(),
                buf_len: len_of(h),
            }),
            ViewSpec {
                shape: g.shape(),
                offset: g.offset(),
                buf_len: len_of(g_handle),
            },
            g_layout,
            eps,
            grad_numel,
            dw_offset,
            db_offset,
        )?;

        let mem = static_metal_memory()?;
        // dx（`numel == 0` でも空バッファを返す。呼び出し元へ escape するので `static_metal_memory()`）。
        let dx_dev_buf = mem.alloc_zeroed(&plan.out_shape)?;
        if plan.hidden == 0 {
            return Ok(dx_dev_buf);
        }
        let missing = |what: &str| {
            BackendError::DeviceAllocationFailed(format!(
                "layer_norm_backward_device: {what} buffer has numel > 0 but no device allocation"
            ))
        };
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let launch = |e: MetalError| BackendError::KernelLaunchFailed(e.to_string());
        let norm_bwd = context_cache::cached_norm_backward(&ctx).map_err(launch)?;
        let (rows, hidden) = (plan.rows, plan.hidden);
        let want_dwdb = dw_offset.is_some() || db_offset.is_some();
        let pooled_zero = |n: usize| MetalBuffer::alloc_zeroed_pooled(&ctx, n).map_err(launch);
        let pooled_uninit = |n: usize| MetalBuffer::alloc_uninit_pooled(&ctx, n).map_err(launch);

        // ---- 確保（すべて最初の encode より前。プールの scratch は GPU 完了まで繰り延べて返る。L4）----
        // `rows == 0` では x／dy／mean／rstd は読まれない（numel 0 として結線する）ので 1 要素のダミーを使う。
        let dummy = if rows == 0 {
            Some(pooled_zero(1)?)
        } else {
            None
        };
        // w が無いとき（`has_weight = 0`）のダミー。コンパイラが `w[idx]` を無条件ロードしうるため
        // `hidden` 要素のゼロ確保を結線する（REQ-8）。
        let w_dummy = match w_handle {
            Some(_) => None,
            None => Some(pooled_zero(hidden)?),
        };
        let mean_buf = if rows > 0 {
            // `ulong`（8 バイト）× rows ＝ f32 長 rows * 2（ホスト経路と同じ）。
            Some(pooled_uninit(rows.checked_mul(2).ok_or(
                BackendError::ShapeMismatch(ShapeError::ElementCountOverflow),
            )?)?)
        } else {
            None
        };
        let rstd_buf = if rows > 0 {
            Some(pooled_uninit(rows * 2)?)
        } else {
            None
        };
        let g_rm = match plan.transpose {
            Some(ref t) => Some(pooled_uninit(t.numel)?),
            None => None,
        };
        let dw_scratch = if want_dwdb && dw_offset.is_none() {
            Some(pooled_uninit(hidden)?)
        } else {
            None
        };
        let db_scratch = if want_dwdb && db_offset.is_none() {
            Some(pooled_uninit(hidden)?)
        } else {
            None
        };

        // ---- バッファの解決 ----
        let x_buf = match (rows, x_handle.buffer.as_ref()) {
            (0, _) => dummy.as_ref().ok_or_else(|| missing("dummy"))?,
            (_, b) => b.ok_or_else(|| missing("input"))?,
        };
        let g_buf = match (rows, g_handle.buffer.as_ref()) {
            (0, _) => dummy.as_ref().ok_or_else(|| missing("dummy"))?,
            (_, b) => b.ok_or_else(|| missing("g"))?,
        };
        let w_buf = match (w_handle, w_dummy.as_ref()) {
            (Some(h), _) => h.buffer.as_ref().ok_or_else(|| missing("weight"))?,
            (None, Some(d)) => d,
            (None, None) => return Err(missing("weight")),
        };
        let dx_handle = dx_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let dx_buf = match (rows, dx_handle.buffer.as_ref()) {
            (0, _) => dummy.as_ref().ok_or_else(|| missing("dummy"))?,
            (_, b) => b.ok_or_else(|| missing("dx"))?,
        };
        let mean_ref = match (rows, mean_buf.as_ref()) {
            (0, _) => dummy.as_ref().ok_or_else(|| missing("dummy"))?,
            (_, b) => b.ok_or_else(|| missing("mean"))?,
        };
        let rstd_ref = match (rows, rstd_buf.as_ref()) {
            (0, _) => dummy.as_ref().ok_or_else(|| missing("dummy"))?,
            (_, b) => b.ok_or_else(|| missing("rstd"))?,
        };

        // ---- dx 起動が読む dy（Transposed は転置後の作業バッファ。転置の encode は検査の後）----
        let dy = match (&plan.transpose, g_rm.as_ref()) {
            (Some(_), Some(rm)) => LnBuf { buf: rm, offset: 0 },
            _ => LnBuf {
                buf: g_buf,
                offset: if rows == 0 { 0 } else { plan.g_off },
            },
        };

        // ---- dγ・dβ の書き込み先（grad の offset か scratch。dwdb は両方を無条件に書く）----
        let dwdb = if want_dwdb {
            let grad_buf = if dw_offset.is_some() || db_offset.is_some() {
                // 範囲は plan が検査済み（hidden > 0 のとき grad_numel >= hidden > 0）。
                grad_handle.buffer.as_ref()
            } else {
                None
            };
            fn dest<'a>(
                off: Option<usize>,
                scratch: Option<&'a MetalBuffer>,
                grad_buf: Option<&'a MetalBuffer>,
            ) -> Option<LnBuf<'a>> {
                match (off, scratch) {
                    (Some(o), _) => grad_buf.map(|buf| LnBuf { buf, offset: o }),
                    (None, Some(sc)) => Some(LnBuf { buf: sc, offset: 0 }),
                    (None, None) => None,
                }
            }
            let dw_dest = dest(plan.dw_off, dw_scratch.as_ref(), grad_buf)
                .ok_or_else(|| missing("dw scratch or grad"))?;
            let db_dest = dest(plan.db_off, db_scratch.as_ref(), grad_buf)
                .ok_or_else(|| missing("db scratch or grad"))?;
            Some((dw_dest, db_dest))
        } else {
            None
        };

        let resident = LnBwdResident {
            x: LnBuf {
                buf: x_buf,
                offset: if rows == 0 { 0 } else { plan.x_off },
            },
            w: LnBuf {
                buf: w_buf,
                offset: plan.w_off.unwrap_or(0),
            },
            has_weight: plan.w_off.is_some(),
            dy,
            dx: dx_buf,
            mean: mean_ref,
            rstd: rstd_ref,
            dwdb,
        };
        // 最初の encode（転置を含む）より前に、MT-3 の検査（範囲・整列・重なり）を 2 起動ぶんすべて済ませる
        // （§10 A04。`Err` なら `grad` も出力も書かない）。
        norm_bwd
            .precheck_layer_norm_backward_resident(&resident, eps, rows, hidden)
            .map_err(launch)?;
        // Transposed の g を行優先へ（im2col を転置器として流用。待たない）。
        if let (Some(t), Some(rm)) = (&plan.transpose, g_rm.as_ref()) {
            let im2col = context_cache::cached_im2col(&ctx).map_err(launch)?;
            im2col
                .encode_im2col_resident_tracked(&ctx, g_buf, rm, &t.dims, token)
                .map_err(launch)?;
        }
        norm_bwd
            .encode_layer_norm_backward_resident_tracked(&ctx, &resident, eps, rows, hidden, token)
            .map_err(launch)?;
        Ok(dx_dev_buf)
    }

    /// [`BackendOps::gemm_resident_rhs_act`] の ON（`act == Relu`）経路
    /// （イシュー #2113）。[`Self::gemm_resident_rhs`] と同じ検証・同じ
    /// カーネル（`gemm_tiled_bias_act`。epilogue の ReLU は融合せず
    /// `act_relu=false`）で gemm を積み、その出力 `c` を入力に resident relu
    /// （`run_relu_f32` と同一パイプライン）を同一バッチへ積んだうえで
    /// `synchronize` を 1 回だけ呼ぶ。
    ///
    /// 検証・ハンドル解決は `gemm_resident_rhs` と対応する重複実装（OFF 経路の
    /// 呼び出し列を変えないため抽出しない。両者の契約は同一に保つこと）。
    ///
    /// **encode の間に確保・ホスト書き込みをしない**: `c`／relu 出力はどちらも
    /// 最初の encode より前に確保する（relu カーネルは全要素を書くため出力は
    /// `alloc_uninit_pooled`。`mse.rs` の #1690 と同じ）。
    ///
    /// **fail-closed**: 呼び出しローカルの [`DispatchFailureCell`] を全 encode へ
    /// 渡し、`synchronize` 後に `check_merged_dispatch_token` で検査する。
    fn gemm_resident_rhs_relu_merged(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let a_shape = a.shape();
        if a_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: a_shape.len(),
            }));
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let w_shape = w.shape();
        if w_shape.len() != 2 || w_shape[0] != k {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: a_shape.to_vec(),
                rhs: w_shape.to_vec(),
            }));
        }
        let n = w_shape[1];
        if let Some(b) = bias {
            if b.device() != Device::Metal {
                return Err(BackendError::DeviceMismatch);
            }
            if b.shape() != [n] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![n],
                }));
            }
        }
        if k == 0 {
            return Err(BackendError::InvalidArgument(
                "gemm_resident_rhs_act: k == 0 is unreachable via Linear::new (in_features == 0 \
                 is rejected at construction)"
                    .to_string(),
            ));
        }
        if m == 0 || n == 0 {
            return Tensor::new(Vec::new(), &[m, n]).map_err(BackendError::ShapeMismatch);
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_buf) = w_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs_act: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<MetalBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset()))
            })
            .transpose()?;
        let bias_arg = match &bias_handle {
            Some((h, offset)) => {
                let buf = h.buffer.as_ref().ok_or_else(|| {
                    BackendError::DeviceAllocationFailed(
                        "gemm_resident_rhs_act: bias buffer has numel > 0 but no device \
                         allocation"
                            .into(),
                    )
                })?;
                Some((buf, *offset))
            }
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());
        let (a_dev_buf, a_layout) = upload_operand_for_resident_gemm(&mem, a)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs_act: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_layout = MatrixLayout {
            rows: k,
            cols: n,
            ld: n,
            transposed: false,
        };

        // gemm 出力 `c`・relu 出力とも最初の encode より前に確保する
        // （encode 間に確保を挟まない。本メソッド doc 参照）。
        let c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs_act: output buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };
        let out_buf = crate::buffer::MetalBuffer::alloc_uninit_pooled(&ctx, m * n)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let token = DispatchFailureCell::new();
        gemm.encode_strided_bias_act_prepared_with_c_offset(
            &ctx,
            a_buf,
            0,
            a_layout,
            w_buf,
            w.offset(),
            w_layout,
            bias_arg,
            false,
            c_buf,
            0,
            m,
            n,
            k,
            Some(&token),
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        ew.encode_unary_resident_tracked(
            &ctx,
            UnaryElementwiseOp::Relu,
            c_buf,
            &out_buf,
            m * n,
            &token,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        check_merged_dispatch_token(ctx.synchronize(), &token)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        Tensor::new(out_buf.read_to_vec(), &[m, n]).map_err(BackendError::ShapeMismatch)
    }
}

/// `ctx.synchronize()` の結果を `token` と突き合わせる（`mse.rs` の同名
/// private ヘルパと同型。`mse.rs` に触れないためローカルに置く。イシュー
/// #2113）。`Err` はそのまま伝播し、`Ok` でも別スレッドが先に同じバッチを
/// `synchronize()` して失敗を消費した場合（`token` 設定済み）は fail-closed で
/// 拒否する。
fn check_merged_dispatch_token(
    sync_result: Result<(), MetalError>,
    token: &DispatchFailureCell,
) -> Result<(), MetalError> {
    sync_result?;
    if token.is_set() {
        let message = token.take().map(|err| err.to_string()).unwrap_or_else(|| {
            "dispatch failure token was set by a concurrent synchronize() on the shared \
             MetalContext before this call's own synchronize() observed the batch"
                .to_string()
        });
        return Err(MetalError::CommandBufferExecutionFailed { message });
    }
    Ok(())
}

impl BackendOps for MetalBackendOps {
    fn device(&self) -> Device {
        Device::Metal
    }

    /// `static_metal_memory()`（プロセス内シングルトン）を返す
    /// （イシュー #935）。デバイス非対応等で初期化に失敗した場合は
    /// `None`（`memory_ops` のデフォルト契約と同じ fail-safe）。
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        static_metal_memory().ok().map(|m| m as &dyn MemoryOps)
    }

    /// プロセス共有コンテキストのコマンドバッチを D2H なしで同期する（イシュー #3254 P7。
    /// `BackendOps::synchronize_device` の Metal 実装）。encode-only（`*_tracked`）で積んだ仕事は
    /// このコンテキストのバッチに溜まっているため、`synchronize`（`waitUntilCompleted` 1 回）で
    /// 完了する。実行時エラーは `map_metal_error` で型付きエラーへ変換する。
    fn synchronize_device(&self) -> Result<(), BackendError> {
        crate::context_cache::cached_context()
            .map_err(crate::memory::map_metal_error)?
            .synchronize()
            .map_err(crate::memory::map_metal_error)
    }

    /// [`Self::synchronize_device`] と同じ完了保証・エラー伝播で、待ちを status の spin に替える
    /// （イシュー #5266。`BackendOps::synchronize_device_spin` の Metal 実装）。
    /// 予算超過時は `waitUntilCompleted` へ落ちる（`MetalContext::synchronize_spin`）。
    fn synchronize_device_spin(&self) -> Result<(), BackendError> {
        crate::context_cache::cached_context()
            .map_err(crate::memory::map_metal_error)?
            .synchronize_spin()
            .map_err(crate::memory::map_metal_error)
    }

    /// 積んだコマンドバッファを待たずに commit する（イシュー #5007。
    /// `BackendOps::submit_device_work` の Metal 実装）。
    fn submit_device_work(&self) -> Result<(), BackendError> {
        crate::context_cache::cached_context()
            .map_err(crate::memory::map_metal_error)?
            .commit_open_batch()
            .map_err(crate::memory::map_metal_error)
    }

    /// `crate::typed_f16::MetalBackendOps`（`impl TypedOps<f16>`）への
    /// capability accessor（イシュー #1705）。`typed_ops_f64` は
    /// オーバーライドせず既定 `None`（恒久 `Unsupported`。MSL に
    /// `double` 型が存在せず構造的に不可。`docs/backend-dtype-
    /// dispatch-design.md` §5・§14）のまま残す。
    fn typed_ops_f16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<half::f16>> {
        Some(self)
    }

    /// `crate::typed_bf16::impl TypedOps<half::bf16> for MetalBackendOps`
    /// （イシュー #1706）への accessor。`memory_ops`（上記）と異なり
    /// `TypedOps<bf16>` の実体は `self`（ZST）自身でありデバイス初期化に
    /// 一切触れないため、常に `Some(self)` を返す（`crate::typed_bf16`
    /// モジュール doc「accessor `typed_ops_bf16` は無条件に `Some(self)`
    /// を返す」参照。実行時の Metal 実機不在は各演算メソッド内部が型付き
    /// エラーで返す）。
    ///
    /// **`TypedOps` を top-level `use` しない**: `self.add`／`self.relu`
    /// 等の f32 専用内部呼び出しが `impl TypedOps<bf16>` の同名メソッド
    /// と衝突し「multiple applicable items in scope」で解決不能になる
    /// ため、戻り値型でのみ `fandhe_ai_tensor_core::TypedOps<half::bf16>`
    /// を完全修飾参照する（CPU／CUDA 側 `ops.rs` と同じ回避策）。
    fn typed_ops_bf16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<half::bf16>> {
        Some(self)
    }

    /// [`fandhe_ai_tensor_core::CastOps`]（dtype 変換。イシュー #1751・
    /// 親 #1613・依存 #1750）の capability accessor。`typed_ops_bf16` と
    /// 同じ根拠（`impl CastOps for MetalBackendOps` の実体は `self`
    /// 自身であり、accessor 自体は Metal デバイスに一切触れない）で
    /// 無条件に `Some(self)` を返す。f64 2 方向は MSL `double` 非対応
    /// のため未オーバーライドのまま既定 `Unsupported` を返す
    /// （`crate::cast` モジュール doc 参照）。
    fn cast_ops(&self) -> Option<&dyn fandhe_ai_tensor_core::CastOps> {
        Some(self)
    }

    /// SGD の 1 パラメータ分の更新を in-place で実行する（`docs/device-resident-update-design.md` §3.2・§5.2）。
    /// `context_cache::cached_sgd`（プロセス内 MSL コンパイル済みパイプラインキャッシュ）を経由するため、
    /// 学習ループの 2 回目以降のステップは再コンパイルを支払わない。
    ///
    /// 実体は `sgd_step_device_impl`（`token: None`）で、[`BackendOps::sgd_step_device_tracked`] のオーバーライド（下記）と
    /// ロジックを共有する。`token: None` を受けた `sgd.rs::MetalSgd::run` が `encode` 直後に `ctx.synchronize()` まで
    /// 行うため、本メソッドは復帰時点で GPU 実行の完了・成否を返す同期契約を保つ（バッチ化された非同期契約は
    /// `sgd_step_device_tracked` 限定）。
    fn sgd_step_device(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
    ) -> Result<(), BackendError> {
        self.sgd_step_device_impl(param, grad, velocity, config, None, None)
    }

    /// [`BackendOps::sgd_step_device_tracked`] の Metal オーバーライド
    /// （イシュー #1017・`docs/backend-metal-command-batching-design.md`
    /// §3.7）。`token` を `sgd_step_device_impl` → `sgd.rs::
    /// MetalSgd::run` → `context.rs::MetalContext::encode` へそのまま
    /// 渡し、encode と同一ロック区間でバッチへ登録させる。`token` が
    /// `Some` のため `MetalSgd::run` は `encode` 後に待たず、遅延実行
    /// （バッチ化）される非同期契約となる（`sgd_step_device` との違いは
    /// 同メソッド doc 参照）。
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore::step`
    /// が呼び出し元となる（`device_store.rs` モジュール冒頭コメント
    /// 「遅延失敗トークン経由の poison」参照）。
    fn sgd_step_device_tracked(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.sgd_step_device_impl(param, grad, velocity, config, Some(token), None)
    }

    fn supports_grouped_optimizer_step(&self) -> bool {
        true
    }

    /// 区間テーブル版 SGD（イシュー #3837・設計 §19）。区間ごとに既存 `sgd_step_f32` を
    /// バッファオフセット付きで同一 encoder に起動する（`sgd.rs::MetalSgd::run_grouped`）。
    /// `token: None` の本メソッドは `sgd_step_device` と同じ同期契約。
    fn sgd_step_device_grouped(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        segments: &[fandhe_ai_tensor_core::SgdStepSegment],
    ) -> Result<(), BackendError> {
        self.sgd_step_device_impl(param, grad, velocity, config, None, Some(segments))
    }

    /// [`Self::sgd_step_device_grouped`] のバッチ化（失敗トークン付き）版。
    fn sgd_step_device_grouped_tracked(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        segments: &[fandhe_ai_tensor_core::SgdStepSegment],
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.sgd_step_device_impl(param, grad, velocity, config, Some(token), Some(segments))
    }

    /// Adam・AdamW の 1 パラメータ分の更新を in-place で実行する
    /// （イシュー #2070・`docs/device-resident-update-design.md`
    /// 「Adam／AdamW の常駐 step 結線」節の追補）。`context_cache::
    /// cached_adam`（プロセス内 MSL コンパイル済みパイプラインキャッシュ）
    /// を経由するため、学習ループの 2 回目以降のステップは再コンパイル
    /// を支払わない。
    ///
    /// 実体は `adam_step_device_impl`（`token: None`）。
    /// [`BackendOps::adam_step_device_tracked`] のオーバーライド
    /// （下記）とロジックを共有する（`sgd_step_device`／
    /// `sgd_step_device_tracked` と同じ二重化回避パターン）が、
    /// `token: None` を受けた `adam.rs::MetalAdam::run` が `encode` 直後
    /// に `ctx.synchronize()` まで行うため、本メソッドは**同期契約**
    /// （復帰時点で GPU 実行の完了・成否を返す）を保つ。バッチ化された
    /// 非同期契約は `adam_step_device_tracked` 限定。
    fn adam_step_device(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        m: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
    ) -> Result<(), BackendError> {
        self.adam_step_device_impl(
            param,
            grad,
            fandhe_ai_tensor_core::LambMoments { m, v },
            config,
            None,
            None,
        )
    }

    /// [`BackendOps::adam_step_device_tracked`] の Metal オーバーライド
    /// （イシュー #2070・`docs/backend-metal-command-batching-design.md`
    /// §3.7 と同型）。`token` を `adam_step_device_impl` → `adam.rs::
    /// MetalAdam::run` → `context.rs::MetalContext::encode` へそのまま
    /// 渡し、encode と同一ロック区間でバッチへ登録させる。`token` が
    /// `Some` のため `MetalAdam::run` は `encode` 後に待たず、遅延実行
    /// （バッチ化）される非同期契約となる（`adam_step_device` との違いは
    /// 同メソッド doc 参照）。`fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore::step_adam`／`step_adamw` が呼び出し元となる。
    fn adam_step_device_tracked(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        m: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adam_step_device_impl(
            param,
            grad,
            fandhe_ai_tensor_core::LambMoments { m, v },
            config,
            Some(token),
            None,
        )
    }

    /// 区間テーブル版 Adam／AdamW（`sgd_step_device_grouped` と同方針。イシュー #3837）。
    fn adam_step_device_grouped(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        moments: fandhe_ai_tensor_core::LambMoments<'_>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
        segments: &[fandhe_ai_tensor_core::AdamStepSegment],
    ) -> Result<(), BackendError> {
        self.adam_step_device_impl(param, grad, moments, config, None, Some(segments))
    }

    /// [`Self::adam_step_device_grouped`] のバッチ化（失敗トークン付き）版。
    fn adam_step_device_grouped_tracked(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        moments: fandhe_ai_tensor_core::LambMoments<'_>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
        segments: &[fandhe_ai_tensor_core::AdamStepSegment],
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.adam_step_device_impl(param, grad, moments, config, Some(token), Some(segments))
    }

    /// GEMM 本体（f32）。片側のみが転置 view（NT: `b` が転置・TN: `a` が
    /// 転置）の場合は `gemm_strided_nt_tn`（非公開ヘルパー。`dispatch_
    /// strided_bias_act_prepared` 経由の classic strided カーネル）へ
    /// 分岐し、
    /// ホスト側の転置再パックコピーを省く（イシュー #1215。呼び出し元は
    /// `autodiff::grad::matmul_vjp`／`Op::LinearResident` の VJP が
    /// `BackendOps::gemm_fp32_strict`〈既定実装から本メソッドへ委譲〉
    /// 経由で渡す転置 view）。NN（両方行優先）・TT（両方転置）・
    /// `layout::classify_2d` が分類できない形状（stride 0 の
    /// ブロードキャスト等）は従来どおり `contiguous()` +
    /// `dispatch_auto` へフォールバックする。
    ///
    /// **数値契約**: NN 経路は本イシュー導入前と bit 完全一致（カーネル
    /// 不変）。NT/TN 経路は `dispatch_auto`（`gemm_simdgroup_tiled`）とは
    /// 異なるカーネル（`gemm_tiled_bias_act`）を通るため累積順序が変わり
    /// うる——受け入れ判定は REQ-2 統一複合判定（相対誤差 1e-3 未満 または
    /// 絶対誤差 1e-5 未満。`gemm_resident_lhs`〈#1040〉と同じ契約）とし、
    /// `assert_eq!` によるビット一致は要求しない
    /// （`docs/matmul-vjp-zero-copy-decision.md` §4.4 参照）。
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];

        if let (Some(la), Some(lb)) = (
            layout::classify_2d(a.shape(), a.strides()),
            layout::classify_2d(b.shape(), b.strides()),
        ) && la.transposed != lb.transposed
            && a.as_view_slice().is_some()
            && b.as_view_slice().is_some()
        {
            return self.gemm_strided_nt_tn(a, la, b, lb, m, n, k, &out_shape);
        }

        // 従来経路（NN・TT・分類不能形状）。`contiguous()` が実際に
        // ホスト側コピーを発生させた場合のみ [`GEMM_HOST_REPACK_COUNT`]
        // を増やす（NN は元から contiguous のため増えない。TT・非対応
        // 形状のみ計上する）。
        if !a.is_contiguous() {
            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        }
        if !b.is_contiguous() {
            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        }

        // `dispatch_auto` は contiguous な `&[f32]` を要求する（CPU／CUDA
        // 実装と同じ契約）。
        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: lhs not contiguous".into()))?;
        let b_slice = b_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: rhs not contiguous".into()))?;

        // コンテキスト取得（`context_cache::cached_context`）の失敗（デバイス不在等）は `MetalDeviceProvider::select`
        // （`device.rs`）と同一分類の `BackendError::DeviceUnavailable` に統一する（`map_metal_error` 経由。
        // `DeviceAllocationFailed`〈VRAM／アロケータ起因〉に誤分類すると、呼び出し側が Metal デバイス不在を
        // 検知する経路が一方に偏る）。
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = gemm
            .dispatch_auto(&ctx, a_slice, b_slice, m, n, k)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::gemm_batched`] の Metal オーバーライド（`docs/compat-api-scope.md` §1.2）。
    ///
    /// 既定合成実装（`default_gemm_batched`。バッチをほどいて `batch_len` 回 `self.gemm` を呼び、各回が upload・
    /// `dispatch_auto`〈内部 `ctx.synchronize()`〉・download する）と異なり、(a) オペランド `a`／`b` を 1 回ずつ upload し、(b) バッチごとの GEMM を
    /// `gemm::MetalGemm::encode_strided_bias_act_prepared_with_c_offset`（`gemm_fp32_strict_into`・`linear_forward_device`・
    /// `gemm_resident_lhs` と同じ encode-only パターン）で 1 つのコマンドバッチへ待たずに積み、(c) 最後の `download` 1 回だけが
    /// GPU 完了を待つ。
    ///
    /// - 経路: オペランドは `broadcast_to` した zero-copy view のまま借用スライスを 1 回 upload し、バッチ `i` の
    ///   オフセットとレイアウト（転置・`ld`）は `layout::batched_operand_view` が求める（イシュー #4824。転置・バッチ broadcast
    ///   のホスト実体化を避ける）。分類不能・範囲超過の view は `normalize_batched_operand` で実体化する従来経路（NN）へ落ちる
    ///   （`GEMM_BATCHED_HOST_MATERIALIZE_COUNT` で計上）。どちらも同じ `gemm_tiled_bias_act` を通り、添字だけが異なる。
    ///   起動前の範囲検査は `gemm::validate_strided_dims_impl` がバッチごとに行う（REQ-8・OWASP A03）。
    /// - 数値契約: rank 2 同士（`plan.batch_shape().is_empty()`）は [`Self::gemm`] へ委譲し bit 同一。rank≥3 は classic strided
    ///   カーネル（`gemm_tiled_bias_act`）を通るため per-batch `gemm`（`dispatch_auto`）と bit 同一は主張しない
    ///   （`gemm_strided_nt_tn`・`gemm_collapsed_lhs` と同じ）。受け入れ判定は REQ-2 統一複合判定（相対誤差 1e-3 未満
    ///   または絶対誤差 1e-5 未満）。`dispatch_auto` を経由しないため split-K 実行時トグルに依存しない
    ///   （`tests/gemm_batched_parity.rs` が固定）。
    /// - fail-closed: dispatch の失敗は `download` の同期点まで遅延する。ローカルの `DispatchFailureCell` を各バッチの
    ///   encode へ渡し、`download` 復帰後に `token.is_set()` を確認してから成功を返す（共有 `MetalContext` を使う別スレッドが
    ///   先に `synchronize()` して失敗バッチを回収しても成功として返らない。`linear_forward_device` doc「同期契約」と同型）。
    /// - 退化形状（`m`／`n`／`k` が 0）: `validate_strided_dims_impl` はゼロ次元を拒否しないが、ゼロサイズの GPU dispatch を避け
    ///   CPU `gemm_batched`・`gemm_collapsed_lhs` と挙動を揃えるため、正規化（broadcast の実体化を伴いうる）より前に処理する:
    ///   出力要素数 0（`batch_len == 0`／`m == 0`／`n == 0`）は空テンソル、`k == 0`（`m, n > 0`）は GPU 起動なしの全 0 テンソル。
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let plan = fandhe_ai_tensor_core::batched_matmul_plan(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;

        if plan.batch_shape().is_empty() {
            return self.gemm(a, b);
        }

        let (m, k, n) = (plan.m(), plan.k(), plan.n());
        let batch_len: usize = plan.batch_shape().iter().product();

        let mn = m
            .checked_mul(n)
            .ok_or(ShapeError::ElementCountOverflow)
            .map_err(BackendError::ShapeMismatch)?;
        let total = fandhe_ai_tensor_core::checked_gemm_batched_output_len(batch_len, m, n)
            .map_err(BackendError::ShapeMismatch)?;

        // 出力要素数 0（`batch_len == 0`／`m == 0`／`n == 0`）は
        // 正規化（broadcast 実体化）へ入らず即座に空テンソルを返す
        // （CPU `gemm_batched`〈#1715〉と同じ判断。上記 doc「退化形状」
        // 参照）。
        if total == 0 {
            return Tensor::new(Vec::new(), &plan.out_shape()).map_err(BackendError::ShapeMismatch);
        }

        if k == 0 {
            // `m, n > 0` かつ `k == 0`: 内積の項が 0 個のため結果は
            // 恒等的に 0。GPU dispatch を発行せずホスト側で直接構築する
            // （上記 doc「退化形状」参照。他バックエンドとのゼロ次元
            // 挙動整合が目的で、`validate_strided_dims_impl` 自体は
            // ゼロ次元を拒否しない）。
            return Tensor::from_shape_fill(&plan.out_shape(), |_| 0.0f32)
                .map_err(BackendError::ShapeMismatch);
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());

        let (a_dev_buf, a_desc) = upload_batched_operand(&mem, a, plan.batch_shape(), m, k)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_batched: lhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let (b_dev_buf, b_desc) = upload_batched_operand(&mem, b, plan.batch_shape(), k, n)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_batched: rhs buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let c_dev_buf = mem.alloc_zeroed(&[batch_len, m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_batched: out buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        // fail-closed トークン（上記 doc 参照）。本メソッド専用の
        // ローカルインスタンスで、`download` 復帰後に検査してから
        // 成功を返す。
        let token = DispatchFailureCell::new();
        for i in 0..batch_len {
            let overflow =
                || BackendError::KernelLaunchFailed("gemm_batched: batch offset overflow".into());
            let a_off = a_desc.batch_offset(i).ok_or_else(overflow)?;
            let b_off = b_desc.batch_offset(i).ok_or_else(overflow)?;
            gemm.encode_strided_bias_act_prepared_with_c_offset(
                &ctx,
                a_buf,
                a_off,
                a_desc.layout,
                b_buf,
                b_off,
                b_desc.layout,
                None,
                false,
                c_buf,
                i * mn,
                m,
                n,
                k,
                Some(&token),
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        }

        let out = mem.download(&c_dev_buf)?;
        if token.is_set() {
            return Err(BackendError::KernelLaunchFailed(
                "gemm_batched: GPU dispatch failed for one or more batches".into(),
            ));
        }
        out.reshape(&plan.out_shape())
            .map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::gemm_batched`] と同じバッチ行列積だが、各バッチの計算を
    /// [`Self::gemm_batched`] へそのまま委譲する（イシュー #1717）。
    ///
    /// trait doc（`fandhe_ai_tensor_core::backend_ops::BackendOps::
    /// gemm_batched_fp32_strict`）のとおり Metal は TF32 の概念を持た
    /// ず、rank 2 の `gemm_fp32_strict` は既定で `gemm` へ委譲される
    /// （`Self` は `gemm_fp32_strict` をオーバーライドしていない）。
    /// 本オーバーライドを置かない場合、`gemm_batched_fp32_strict` は
    /// 既定合成実装（バッチをほどいて `batch_len` 回 `gemm_fp32_strict`
    /// を呼ぶ）へ落ち、`autodiff::grad::matmul_vjp` の rank≥3 経路
    /// （`ops.gemm_batched_fp32_strict(...)` を呼ぶ）が forward
    /// （`Self::gemm_batched`）と異なるカーネル・per-batch 同期の経路を
    /// 通ってしまう（`docs/perf/train-backward-gemm-wiring.md` と同種の
    /// 「VJP がホスト scalar 経由に落ちる」問題を防ぐための明示的な
    /// 委譲）。
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm_batched(a, b)
    }

    /// [`BackendOps::gemm_fp32_strict_into`] の Metal 実装（`docs/device-resident-update-design.md` 追補）。
    /// `Self::gemm` の NT/TN 判定条件（`layout::classify_2d` が両方 `Some` かつ `transposed` が互いに異なり、かつ両方
    /// `as_view_slice().is_some()`）を満たす形状は encode-only の直接書き込み経路を使い、それ以外（NN・TT・分類不能形状）は
    /// `Unsupported` を返さずホスト経路へフォールバックする。
    ///
    /// - NT/TN だけ encode-only にできる理由: NN は `dispatch_auto`（split-K 実行時トグル込み。`Self::gemm` doc 参照）を
    ///   経由しないと `gemm_fp32_strict` と bit 同一にならず、本メソッドが使う classic カーネルは split-K を持たない。
    ///   TT・分類不能形状は `contiguous()`（ホスト側転置コピー）が必要で zero-copy 化できない。
    /// - `Unsupported` を返さない理由: `resident_grad_capability`（呼び出し元 `DeviceParamStore::fill_resident_weight_grad`。
    ///   `crates/autodiff/src/optim/device_store.rs`）はストア全体で 1 度だけ確定するフラグで、形状単位の非対応を
    ///   `Unsupported` で返すと `Some(false)` に倒れ、先に NT/TN で充填済みの勾配が `MissingGradient` で失われる。
    ///   そこで `self.gemm_fp32_strict(a, b)`（`Self::gemm` と bit 同一）の結果を [`MemoryOps::upload_into`] で `out` へ書いて常に成功させる。
    ///
    /// **同期の回収（NT/TN）**: `gemm` の NT/TN 経路は dispatch 版の `ctx.synchronize()` → `download` の 2 段同期を経るが、
    /// 本メソッドは `gemm::MetalGemm::encode_strided_bias_act_prepared_with_c_offset`（`Self::linear_forward_device` と
    /// 同型のバッチ結合）で積むだけで復帰する。`out` への書き込み完了と GPU 側 dispatch 失敗の表面化は、呼び出し元の
    /// 後段 `MemoryOps::download`／`upload_into` の `synchronize()` まで遅延する（`linear_forward_device` doc「同期契約」と同一）。
    ///
    /// **境界検査の順序**: `out.device()` → shape（`gemm_out_shape`）→ `out_offset + m*n <= out.numel()`（REQ-8・OWASP A03）
    /// → NT/TN 判定。範囲外オフセットは非対応形状でも常に `InvalidArgument`（`Unsupported` へ丸めない。fail-closed）。
    ///
    /// **`upload_view` 一時バッファ**: `a_dev_buf`/`b_dev_buf` は復帰時にスコープを抜けるが、`ctx.encode` の `resources` へ
    /// `raw()` を渡しており、`MTLBuffer` は `Batch::in_flight` の retain（`context.rs` 参照）で GPU 完了まで生存する。
    /// 実体は `gemm_fp32_strict_into_impl`（`token: None`）で、`gemm_fp32_strict_into_tracked`（下記）とロジックを共有する。
    fn gemm_fp32_strict_into(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
    ) -> Result<(), BackendError> {
        self.gemm_fp32_strict_into_impl(a, b, out, out_offset, None)
    }

    /// [`BackendOps::gemm_fp32_strict_into_tracked`] の Metal オーバーライド。`token` を `gemm_fp32_strict_into_impl` →
    /// `gemm::MetalGemm::encode_strided_bias_act_prepared_with_c_offset` → `context.rs::MetalContext::encode` へ
    /// そのまま渡し、encode と同一ロック区間でバッチへ登録させる（`sgd_step_device_tracked` と同一の設計。
    /// トレイト側 doc「共有 `MetalContext` を使う別スレッドが先に `synchronize()` して...」参照）。
    fn gemm_fp32_strict_into_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.gemm_fp32_strict_into_impl(a, b, out, out_offset, Some(token))
    }

    /// [`BackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked`] の Metal 実装
    /// （`docs/backend-metal-command-batching-design.md` §10「案 A′」）。`gemm_fp32_strict_into_impl` と同じ
    /// NT/TN 判定条件（`layout::classify_2d` が両方 `Some` かつ `transposed` が互いに異なり、かつ両方
    /// `as_view_slice().is_some()`）を使うが、bias 縮約も同時に試みる:
    ///
    /// - **NT/TN**: `gemm::MetalGemm::encode_weight_and_bias_grad_with_offsets`（同一 `ctx.encode` 呼び出しで
    ///   weight・bias 両方を dispatch する。encode-only・待たない）へ委譲する。
    /// - **NN/TT・分類不能形状**: `gemm_fp32_strict_into_impl` と同じ理由（`Unsupported` を返さない理由は同メソッド doc
    ///   参照）でホスト経路にフォールバックする。weight は `self.gemm_fp32_strict(a, b)` → `upload_into`、bias は
    ///   `b`（`g`）を `contiguous()` して `layout::reduce_bias_grad_rows_host`（行優先 `[m, n]`。
    ///   `grad::reduce_to_shape` の rank-2→rank-1 特殊ケースと同一アルゴリズムを独立実装）で計算し、
    ///   `upload_into` で `out` の `bias_offset` へ書く。この 2 回目の `upload_into` は、weight の `upload_into` が
    ///   既に同期済みで `committed` が空なら `synchronize` が早期リターンする（同 §10.2-3）ため、
    ///   恒久的な同期増加にはならない。
    ///
    /// **数値方式**（`.claude/rules/coding-rust.md` の勾配長軸縮約 `f64` アキュムレータ方針）: ホスト経路
    /// `reduce_bias_grad_rows_host` は `f64` アキュムレータ。GPU カーネル `gemm_bias_grad_reduce_f32`（Metal は
    /// `double` 非対応）は binary64 の逐次加算を 64bit 整数演算でエミュレートし（ホスト側逐語モデル `crate::soft_f64`）
    /// 同じ演算列を辿るため、両経路は bit 完全一致する（同 §10.14・`shaders/gemm.metal::gemm_bias_grad_reduce_f32` 冒頭コメント）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_with_bias_reduce_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        if out.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let _ = out_shape;

        // REQ-8・OWASP A03: weight・bias 双方の書き込み範囲（および両者の重複禁止。同一領域を指すと bias の書き込みが
        // weight の一部を無言で上書きする）をカーネル起動・NT/TN 判定より前に検証する（`gemm_fp32_strict_into_impl` と
        // 同じ順序規約）。検証本体（`m * n`／オフセット加算のオーバーフロー・バッファ範囲超過・weight/bias 範囲重複）は
        // Linux 実行可能な単体テストを持つ純関数 `layout::validate_gemm_bias_write_ranges` に委譲する。
        layout::validate_gemm_bias_write_ranges(m, n, out_offset, out.numel(), bias)?;

        let layout_pair = match (
            layout::classify_2d(a.shape(), a.strides()),
            layout::classify_2d(b.shape(), b.strides()),
        ) {
            (Some(la), Some(lb))
                if la.transposed != lb.transposed
                    && a.as_view_slice().is_some()
                    && b.as_view_slice().is_some() =>
            {
                Some((la, lb))
            }
            _ => None,
        };

        let Some((la, lb)) = layout_pair else {
            // NN・TT・分類不能形状: `gemm_fp32_strict_into_impl` の
            // フォールバックと同じ理由で `Unsupported` を返さず常に
            // 成功させる（同メソッド doc「`Unsupported` を返さない
            // 理由」参照）。
            let result = self.gemm_fp32_strict(a, b)?;
            let ctx = context_cache::cached_context().map_err(map_metal_error)?;
            let mem = MetalMemory::from_shared(ctx);
            mem.upload_into(&result, out, out_offset)?;

            let Some((bias_offset, bn)) = bias else {
                return Ok(false);
            };
            let b_owned = b.contiguous();
            let b_slice = b_owned.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed(
                    "gemm_fp32_strict_into_with_bias_reduce_tracked: bias reduce source not \
                     contiguous after contiguous()"
                        .into(),
                )
            })?;
            // `contiguous()` 後は行優先密配置（`ld == n`・非転置）のため
            // `MatrixLayout` を直接構成できる（`layout::classify_2d` を
            // 経由する必要はない。値は `classify_2d(b.shape(),
            // b.contiguous().strides())` が返すものと同一）。
            let contiguous_layout = MatrixLayout {
                rows: k,
                cols: n,
                ld: n,
                transposed: false,
            };
            let contribution = layout::reduce_bias_grad_rows_host(b_slice, &contiguous_layout)?;
            debug_assert_eq!(contribution.len(), bn);
            let contribution_tensor =
                Tensor::new(contribution, &[bn]).map_err(BackendError::ShapeMismatch)?;
            let ctx2 = context_cache::cached_context().map_err(map_metal_error)?;
            let mem2 = MetalMemory::from_shared(ctx2);
            mem2.upload_into(&contribution_tensor, out, bias_offset)?;
            return Ok(true);
        };

        // NT/TN: encode-only（`gemm_fp32_strict_into_impl` と同じ
        // アップロード・ハンドル取得手順。bias 縮約も同一 `ctx.encode`
        // 呼び出しへ含める）。
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());

        let a_slice = a.as_view_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed(
                "gemm_fp32_strict_into_with_bias_reduce_tracked: lhs not contiguous".into(),
            )
        })?;
        let a_dev_buf = mem
            .upload_view(a_slice, a.shape())
            .map_err(map_metal_error)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into_with_bias_reduce_tracked: lhs buffer has numel > 0 but \
                 no device allocation"
                    .into(),
            ));
        };

        let b_slice = b.as_view_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed(
                "gemm_fp32_strict_into_with_bias_reduce_tracked: rhs not contiguous".into(),
            )
        })?;
        let b_dev_buf = mem
            .upload_view(b_slice, b.shape())
            .map_err(map_metal_error)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into_with_bias_reduce_tracked: rhs buffer has numel > 0 but \
                 no device allocation"
                    .into(),
            ));
        };

        let out_handle = out
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_buf) = out_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into_with_bias_reduce_tracked: out buffer has numel > 0 but \
                 no device allocation"
                    .into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let bias_written = gemm
            .encode_weight_and_bias_grad_with_offsets(
                &ctx,
                a_buf,
                0,
                la,
                b_buf,
                0,
                lb,
                out_buf,
                out_offset,
                bias,
                m,
                n,
                k,
                Some(token),
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        Ok(bias_written)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_bias_act`] のデフォルト実装（非融合
    /// `gemm` → `add` → `relu` 合成）を、GEMM epilogue に bias 加算・
    /// activation を融合したカーネル
    /// （[`crate::gemm::MetalGemm::run_tiled_bias_act_f32`]）へ差し替える
    /// （イシュー #605）。CPU／CUDA 実装と同型の分岐（`gemm_bias_act_route`
    /// 参照）を採り、`bias` が `None` またはブロードキャストの厳密一致
    /// 形状 `[n]` の場合にのみ融合カーネルを使う。それ以外（`[1]`・
    /// `[1, n]` 等）はデフォルト実装と同じ 3 段合成（`self.gemm` →
    /// `self.add` → `self.relu`）へフォールバックする（本イシューで
    /// `add`／`relu` を実装済みのため CPU／CUDA と異なり `Unsupported` を
    /// 透過しない。モジュール冒頭コメント参照）。
    fn gemm_bias_act(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        bias: Option<&Tensor<f32>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        // 融合・合成いずれの経路でも、未対応の活性化（Sigmoid・Tanh 等）は GEMM・出力確保より前に
        // `Unsupported` で拒否する（イシュー #4371。bias 形状による経路差で拒否のタイミングを変えない）。
        if !matches!(act, Activation::None | Activation::Relu) {
            return Err(BackendError::Unsupported(format!(
                "gemm_bias_act: unsupported activation {act:?}"
            )));
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];

        let bias_shape = bias.map(|t| t.shape());
        match gemm_bias_act_route(bias_shape, n) {
            GemmBiasActRoute::ComposedFallback => {
                if let Some(bias) = bias {
                    // GEMM 本体を実行する前にブロードキャスト可否を検証
                    // する（CPU／CUDA 実装と同じ「カーネル本体アクセス前に
                    // 検証」の順序契約）。
                    fandhe_ai_tensor_core::broadcast_shape(&out_shape, bias.shape())
                        .map_err(BackendError::ShapeMismatch)?;
                }
                // `self.gemm`（`MetalGemm::dispatch_auto` 経由）は `m`/`n`/`k == 0` を `ZeroDimension` として拒否する
                // （`gemm.rs::validate_dims`）が、CPU／CUDA の `gemm` はゼロ次元を合法な形状として受理しゼロ初期化バッファを
                // 返す。この非対称のため、ブロードキャスト bias（`[1]`・`[1, n]` 等。`Fused` 経路に乗らない形状）かつ
                // ゼロ次元で `self.gemm` を呼ぶと Metal のみ `ZeroDimension` で失敗し、`gemm_bias_act` の CPU／CUDA と
                // 共有される契約が破れる。`Fused` 経路（本関数末尾）は既にゼロ次元をホスト側 epilogue で受理しているため、
                // ここでも `self.gemm` を経由せず CPU／CUDA と同じゼロ初期化 `m * n` 結果を直接構築して zero-dim 挙動を揃える。
                let mut out = if m == 0 || n == 0 || k == 0 {
                    Tensor::new(vec![0.0f32; m * n], &out_shape)
                        .map_err(BackendError::ShapeMismatch)?
                } else {
                    self.gemm(a, b)?
                };
                if let Some(bias) = bias {
                    out = self.add(&out, bias)?;
                }
                out = match act {
                    Activation::None => out,
                    Activation::Relu => self.relu(&out)?,
                    // `Activation` は `#[non_exhaustive]`。CPU／CUDA 実装と
                    // 同じ方針で未知 variant を黙って恒等関数として扱わず
                    // 明示的に拒否する。
                    _ => {
                        return Err(BackendError::Unsupported(format!(
                            "gemm_bias_act: unsupported activation {act:?} in non-fused fallback path"
                        )));
                    }
                };
                Ok(out)
            }
            GemmBiasActRoute::Fused => {
                let act_relu = match act {
                    Activation::None => false,
                    Activation::Relu => true,
                    _ => {
                        return Err(BackendError::Unsupported(format!(
                            "gemm_bias_act: unsupported activation {act:?} in fused epilogue path"
                        )));
                    }
                };

                let a_owned = a.contiguous();
                let b_owned = b.contiguous();
                let a_slice = a_owned.as_slice().ok_or_else(|| {
                    BackendError::KernelLaunchFailed("gemm_bias_act: lhs not contiguous".into())
                })?;
                let b_slice = b_owned.as_slice().ok_or_else(|| {
                    BackendError::KernelLaunchFailed("gemm_bias_act: rhs not contiguous".into())
                })?;

                let bias_owned;
                let bias_slice = match bias {
                    Some(bias) => {
                        bias_owned = bias.contiguous();
                        Some(bias_owned.as_slice().ok_or_else(|| {
                            BackendError::KernelLaunchFailed(
                                "gemm_bias_act: bias not contiguous".into(),
                            )
                        })?)
                    }
                    None => None,
                };

                let ctx = context_cache::cached_context().map_err(map_metal_error)?;
                let gemm = context_cache::cached_gemm(&ctx)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                let out = gemm
                    .run_tiled_bias_act_f32(&ctx, a_slice, b_slice, bias_slice, act_relu, m, n, k)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
            }
        }
    }

    /// デバイス常駐 `w`（・`bias`）のまま `y = a @ w (+ bias)` を計算する
    /// （イシュー #1022・#1023「R3」）。`a`（活性化値）のみをホストから
    /// アップロードし、`w`／`bias` は [`crate::gemm::MetalGemm::
    /// dispatch_bias_act_prepared`]（イシュー #1022 で追加した
    /// prepared 版入口。#1023 でオフセット引数を追加し `DeviceBufferView`
    /// の部分範囲をそのまま `setBuffer:offset:` へ渡せるようにした）へ
    /// そのまま渡すことでこれらの download を発生させない（Apple Silicon
    /// の UMA・`StorageModeShared` のため CUDA のような明示同期は不要。
    /// `memory.rs` モジュールコメント参照）。
    fn gemm_resident_rhs(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let a_shape = a.shape();
        if a_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: a_shape.len(),
            }));
        }
        let (m, k) = (a_shape[0], a_shape[1]);
        let w_shape = w.shape();
        if w_shape.len() != 2 || w_shape[0] != k {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: a_shape.to_vec(),
                rhs: w_shape.to_vec(),
            }));
        }
        let n = w_shape[1];
        if let Some(b) = bias {
            if b.device() != Device::Metal {
                return Err(BackendError::DeviceMismatch);
            }
            if b.shape() != [n] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![n],
                }));
            }
        }
        if k == 0 {
            // `fandhe_ai_autodiff::nn::linear::Linear::new` が
            // `in_features == 0` を構築時に拒否するため到達不能
            // （CPU／CUDA 実装の同分岐と同じ判断。`tensor-core::
            // backend_ops::BackendOps::gemm_resident_rhs` doc 参照）。
            return Err(BackendError::InvalidArgument(
                "gemm_resident_rhs: k == 0 is unreachable via Linear::new (in_features == 0 is \
                 rejected at construction); a host epilogue fallback would require downloading \
                 the resident bias, defeating the zero-D2H contract this method exists for"
                    .to_string(),
            ));
        }
        if m == 0 || n == 0 {
            return Tensor::new(Vec::new(), &[m, n]).map_err(BackendError::ShapeMismatch);
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_buf) = w_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<MetalBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset()))
            })
            .transpose()?;
        let bias_arg = match &bias_handle {
            Some((h, offset)) => {
                let buf = h.buffer.as_ref().ok_or_else(|| {
                    BackendError::DeviceAllocationFailed(
                        "gemm_resident_rhs: bias buffer has numel > 0 but no device allocation"
                            .into(),
                    )
                })?;
                Some((buf, *offset))
            }
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());
        // イシュー #1040: `a` が転置 view（`classify_2d` で分類可能）の
        // 場合は `Tensor::contiguous()`（ホスト側転置コピー）を経由せず
        // アップロードする（`upload_operand_for_resident_gemm` 参照）。
        let (a_dev_buf, a_layout) = upload_operand_for_resident_gemm(&mem, a)?;
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_layout = MatrixLayout {
            rows: k,
            cols: n,
            ld: n,
            transposed: false,
        };

        let c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: output buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        gemm.dispatch_strided_bias_act_prepared(
            &ctx,
            a_buf,
            0,
            a_layout,
            w_buf,
            w.offset(),
            w_layout,
            bias_arg,
            false,
            c_buf,
            m,
            n,
            k,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        mem.download(&c_dev_buf)
    }

    /// `y = act(a @ w (+ bias))`（`w`／`bias` はデバイス常駐）。イシュー
    /// #2113 の Metal オーバーライド。
    ///
    /// - **OFF（既定）または `act == None`**: `tensor-core` の既定合成と
    ///   同一の呼び出し列（[`Self::gemm_resident_rhs`] → `act == Relu` なら
    ///   `self.relu`）。カウンタ・出力ビットとも変更前と不変。
    /// - **ON かつ `act == Relu`**: `Self::gemm_resident_rhs_relu_merged`
    ///   で gemm と relu を同一コマンドバッファへ encode-only で積み、同期を
    ///   1 回へ合流する（train reuse forward の `waitUntilCompleted` を 1 回
    ///   削減する見積り。encode 総数は不変・カーネルも不変で bit 同一）。
    ///
    /// 同期契約: 戻り値の時点で GPU 完了・成否確定（`Tensor` を返すため）。
    /// 呼び出し元は `DeviceParamStore::linear_forward_with_activation`
    /// （autodiff）。未知の `Activation` は明示的に拒否する。
    /// 融合 epilogue（`act_relu=true`）は encode-only 化ではなくカーネル融合の
    /// 結線であり効果の帰属が混ざるため本イシューでは採らない
    /// （`docs/backend-metal-command-batching-design.md` §7.6）。
    fn gemm_resident_rhs_act(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        match act {
            Activation::None => self.gemm_resident_rhs(a, w, bias),
            Activation::Relu => {
                if crate::train_forward_encode_runtime::train_forward_encode_only_enabled() {
                    self.gemm_resident_rhs_relu_merged(a, w, bias)
                } else {
                    let out = self.gemm_resident_rhs(a, w, bias)?;
                    self.relu(&out)
                }
            }
            // `Activation` は `#[non_exhaustive]`（`linear_forward_device_impl`
            // と同じ方針で未知 variant を黙って恒等扱いしない）。
            _ => Err(BackendError::Unsupported(format!(
                "gemm_resident_rhs_act: unsupported activation {act:?}"
            ))),
        }
    }

    /// `a`（デバイス常駐）・`w`（デバイス常駐）・`bias`（デバイス常駐・任意）から `y = act(a @ w + bias)` を、
    /// 入力・出力いずれもホストへ実体化せずに計算する（`docs/inference-forward-fixed-cost-design.md` §3.2「段階 B」）。
    /// [`Self::gemm_resident_rhs`] と同じ融合カーネルの encode-only 版
    /// （[`crate::gemm::MetalGemm::encode_strided_bias_act_prepared`]）を使うが、`a` も常駐
    /// [`fandhe_ai_tensor_core::buffer::DeviceBuffer`] で受け取り結果も `DeviceBuffer` のまま返す点が異なる
    /// （`gemm_resident_rhs*` 系は `w`／`bias` のみ常駐）。多層 MLP 推論チェーン
    /// （`fandhe_ai_autodiff::optim::device_store`）が連鎖させることで、層間の D2H→H2D を発生させず最終出力の
    /// 1 回の `download` へ同期点を集約できる（trait 定義側 doc 参照）。
    ///
    /// **同期契約**: `encode_strided_bias_act_prepared` は `ctx.encode` でバッチへ積むのみで待たない
    /// （呼び出しごとの `waitUntilCompleted` は発生しない）。次層の dispatch は同一コマンドバッファ
    /// （または `should_auto_flush` で分割された後続コマンドバッファ。同一キューの serial 実行順）に積まれるため、
    /// 前層出力 `c` を次層の `a` として読む順序は GPU 側で保証される。CPU 側からの読み取りは `download`
    /// （`synchronize`）のみで、UMA・`StorageModeShared` のため明示的なストリーム同期は不要（`gemm_resident_rhs` doc 参照）。
    ///
    /// **出力バッファの確保元**: 呼び出し元へ escape する戻り値のため `static_metal_memory()`
    /// （`memory_ops()` と同一インスタンス・`context_cache::cached_context()` 共有）で確保する
    /// （REQ-14 の単一計測系列。`docs/device-resident-update-design.md` §3.3d）。
    fn linear_forward_device(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.linear_forward_device_impl(a, w, bias, act, None)
    }

    /// [`BackendOps::linear_forward_device_tracked`] の Metal オーバーライド。`token` を
    /// `linear_forward_device_impl` → `gemm::MetalGemm::
    /// encode_strided_bias_act_prepared_with_c_offset` → `context.rs::
    /// MetalContext::encode` へそのまま渡し、`encode` と同一ロック区間で
    /// バッチへ登録させる（`gemm_fp32_strict_into_tracked`／
    /// `sgd_step_device_tracked` と同一の設計。トレイト側 doc「共有
    /// `MetalContext` を使う別スレッドが先に `synchronize()` して...」
    /// 参照）。既定実装（`token` を無視して `linear_forward_device` へ
    /// 委譲するのみ）のままでは、`encode_strided_bias_act_prepared`
    /// （`token: None`）経由のため本メソッドが表す dispatch の失敗が
    /// どの `DispatchFailureCell` にも登録されず、共有 `MetalContext`
    /// を使う別スレッドが先に `synchronize()` して失敗バッチを回収して
    /// しまうと、本経路の `download`（次層以降の `synchronize`）は
    /// エラーを検出できず不正な結果を成功として返しかねない
    /// （fail-closed 維持規約違反）ため、このオーバーライドが必須。
    fn linear_forward_device_tracked(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.linear_forward_device_impl(a, w, bias, act, Some(token))
    }

    /// [`BackendOps::conv2d_forward_device_tracked`] の Metal オーバーライド（イシュー #4513）。
    /// 本体は `conv2d_forward_device_impl`（待たない encode のみ・`token` 登録）。
    fn conv2d_forward_device_tracked(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.conv2d_forward_device_impl(input, weight, bias, params, act, token)
    }

    /// [`BackendOps::conv2d_backward_weight_device_tracked`] の Metal オーバーライド（イシュー #4514）。
    /// 本体は `conv2d_backward_weight_device_impl`（待たない encode のみ・`token` 登録）。
    fn conv2d_backward_weight_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.conv2d_backward_weight_device_impl(input, g, params, grad, offsets, token)
    }

    /// [`BackendOps::conv2d_backward_input_device_tracked`] の Metal オーバーライド（イシュー #4514）。
    /// 本体は `conv2d_backward_input_device_impl`（待たない encode のみ・`token` 登録）。
    fn conv2d_backward_input_device_tracked(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.conv2d_backward_input_device_impl(weight, g, input_shape, params, token)
    }

    /// tape の `Op::Conv2d` 順伝播を常駐 forward へ回すか。既定 ON（#4918 で ADOPT・設計
    /// `docs/metal-conv-backward-tape-resident-design.md` §10.3・§15）。
    fn conv2d_forward_prefers_resident(&self) -> bool {
        crate::conv_forward_resident_runtime::conv_forward_resident_enabled()
    }

    /// tape の `Op::Conv2d` VJP を常駐 backward へ回す（完了待ち 4 回 → 1 回。設計
    /// `docs/metal-conv-backward-tape-resident-design.md` §4。実機 bit 一致は未検証）。
    fn conv2d_backward_prefers_resident(&self) -> bool {
        true
    }

    /// [`BackendOps::max_pool2d_forward_device_tracked`] の Metal オーバーライド（イシュー #4515）。
    /// 本体は `max_pool2d_forward_device_impl`（待たない encode のみ・`token` 登録）。
    fn max_pool2d_forward_device_tracked(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &Pool2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.max_pool2d_forward_device_impl(input, params, token)
    }

    /// [`BackendOps::max_pool2d_backward_device_tracked`] の Metal オーバーライド（イシュー #4515）。
    /// 本体は `max_pool2d_backward_device_impl`（待たない encode のみ・`token` 登録）。
    /// `prepare_max_pool2d_device` は既定（`Ok(())`）のまま: Metal は形状配列を持たない。
    fn max_pool2d_backward_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Pool2dParams,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.max_pool2d_backward_device_impl(input, g, params, token)
    }

    /// [`BackendOps::activation_forward_device_tracked`] の Metal オーバーライド（イシュー #4522）。
    /// 本体は `activation_forward_device_impl`（待たない encode のみ・`token` 登録）。
    /// `activation_forward_device_into_tracked` は既定（`Unsupported`）のまま: 常駐チェーンは確保版へ落ちる。
    fn activation_forward_device_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.activation_forward_device_impl(act, src, token)
    }

    /// [`BackendOps::activation_backward_device_tracked`] の Metal オーバーライド（イシュー #4522）。
    /// `_into_tracked` は既定（`Unsupported`）のまま。
    fn activation_backward_device_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.activation_backward_device_impl(act, g, g_layout, src, token)
    }

    /// [`BackendOps::multihead_attention_forward_device_tracked`] の Metal オーバーライド（イシュー #4518）。
    /// 本体は `multihead_attention_forward_device_impl`（待たない encode のみ・`token` 登録）。
    /// backward は `multihead_attention_backward_device_tracked`（#4519）が担う。
    fn multihead_attention_forward_device_tracked(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.multihead_attention_forward_device_impl(input, params, token)
    }

    /// [`BackendOps::multihead_attention_backward_device_tracked`] の Metal オーバーライド（イシュー #4519）。
    /// 本体は `multihead_attention_backward_device_impl`（待たない encode のみ・`token` 登録）。
    fn multihead_attention_backward_device_tracked(
        &self,
        input: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        upstream: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        grads: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        offsets: &fandhe_ai_tensor_core::MhaBackwardGradOffsets,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.multihead_attention_backward_device_impl(
            input, upstream, params, grads, offsets, token,
        )
    }

    /// [`BackendOps::layer_norm_forward_device_tracked`] の Metal オーバーライド（イシュー #4516）。
    /// 本体は `layer_norm_forward_device_impl`（待たない encode のみ・`token` 登録）。
    /// `layer_norm_forward_device_into_tracked` は既定（`Unsupported`）のまま: Metal は `_into` を
    /// 持たず、常駐チェーンは確保版へ落ちる。
    fn layer_norm_forward_device_tracked(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.layer_norm_forward_device_impl(src, weight, bias, eps, token)
    }

    /// [`BackendOps::layer_norm_backward_device_tracked`] の Metal オーバーライド（イシュー #4516）。
    /// 本体は `layer_norm_backward_device_impl`。`_into_tracked` は既定（`Unsupported`）のまま。
    #[allow(clippy::too_many_arguments)] // トレイトのシグネチャに合わせる。
    fn layer_norm_backward_device_tracked(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        eps: f32,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.layer_norm_backward_device_impl(
            x, weight, g, g_layout, eps, grad, dw_offset, db_offset, token,
        )
    }

    /// [`BackendOps::gemm_device`] の Metal 実装（イシュー #3250 P4）。upload 済みの
    /// `a`／`b` に対し、`gemm`（`dispatch_auto`）と同じ経路選択・同じ dispatch を
    /// `MetalGemm::dispatch_auto_resident` で行う。復帰時点で GPU 実行は完了している。
    /// `k == 0` は `gemm` と同じ全 0 を返す。**`m`／`n`／`k` が 8 の倍数でない形状は
    /// `Unsupported`**（`gemm` はホストでパディングしてから起動するが、常駐バッファを
    /// ホストへ戻さずにパディングできない。別カーネルで黙って計算しない）。
    fn gemm_device(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        b: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Metal || b.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let mem = static_metal_memory()?;
        if m == 0 || n == 0 || k == 0 {
            return mem.alloc_zeroed(&out_shape);
        }
        let a_handle = a
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = b
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let (Some(a_buf), Some(b_buf)) = (a_handle.buffer.as_ref(), b_handle.buffer.as_ref())
        else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_device: operand has numel > 0 but no device allocation".into(),
            ));
        };
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let c_dev_buf = mem.alloc_zeroed(&out_shape)?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_device: output buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let launched = gemm
            .dispatch_auto_resident(&ctx, a_buf, b_buf, c_buf, m, n, k)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        if !launched {
            return Err(BackendError::Unsupported(format!(
                "gemm_device: Metal requires m, n, k to be multiples of 8 (got {m}x{k}x{n}); \
                 padding a resident buffer would need a host round trip"
            )));
        }
        Ok(c_dev_buf)
    }

    /// ReLU backward マスク選択の Metal 実装（イシュー #3218）。復帰時点で GPU
    /// 実行の完了・成否を返す同期版（ローカル cell で encode → `synchronize` →
    /// token 検査）。実体は `relu_backward_mask_device_impl`。
    fn relu_backward_mask_device(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.relu_backward_mask_device_impl(g, g_layout, mask_src, None)
    }

    /// [`BackendOps::relu_backward_mask_device_tracked`] の Metal オーバー
    /// ライド（イシュー #3218）。**待たない** encode-only 版で、`token` を
    /// `MetalContext::encode` と同一ロック区間でバッチへ登録する（既定実装の
    /// ままでは本 dispatch の失敗がどの cell にも登録されず、共有 context の
    /// 別スレッドが先に `synchronize` すると失敗を取りこぼす。
    /// `linear_forward_device_tracked` と同じ理由）。
    fn relu_backward_mask_device_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.relu_backward_mask_device_impl(g, g_layout, mask_src, Some(token))
    }

    /// MSE forward のデバイス入出力版の Metal 実装（イシュー #3219）。復帰時点で GPU
    /// 実行の完了・成否を返す同期版。実体は `mse_loss_device_impl`。
    fn mse_loss_device(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        reduction: MseReduction,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.mse_loss_device_impl(pred, target, reduction, None)
    }

    /// [`BackendOps::mse_loss_device_tracked`] の Metal オーバーライド（#3219）。待たない
    /// encode のみの版で、`token` を `MetalContext::encode` と同一ロック区間で登録する
    /// （既定実装のままでは失敗がどの cell にも登録されず取りこぼす。
    /// `relu_backward_mask_device_tracked` と同じ理由）。
    fn mse_loss_device_tracked(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        reduction: MseReduction,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.mse_loss_device_impl(pred, target, reduction, Some(token))
    }

    /// MSE backward のデバイス入出力版の Metal 実装（#3219）。同期版。実体は
    /// `mse_loss_backward_device_impl`。
    fn mse_loss_backward_device(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.mse_loss_backward_device_impl(pred, target, scale, None)
    }

    /// [`BackendOps::mse_loss_backward_device_tracked`] の Metal オーバーライド（#3219）。
    /// encode のみで待たない。理由は [`Self::mse_loss_device_tracked`] と同じ。
    fn mse_loss_backward_device_tracked(
        &self,
        pred: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        target: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        scale: f32,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.mse_loss_backward_device_impl(pred, target, scale, Some(token))
    }

    /// CrossEntropy（mean）forward の Metal オーバーライド（イシュー #4365。常駐チェーン用）。
    /// encode のみで待たない。`_into_tracked` 版は既定（`Unsupported`）のまま: Metal は全部品で
    /// `_into` が未実装で、チェーンは部品単位で確保版へ落ちて成立する
    /// （`docs/train-step-resident-parts-design.md` §3・`docs/compat-resident-train-step-decision.md` §12）。
    fn cross_entropy_loss_device_tracked(
        &self,
        logits: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        targets: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.cross_entropy_loss_device_impl(logits, targets, token)
    }

    /// 再生部品（`crate::replay_small`）への薄い委譲。契約は各トレイトメソッドの doc に従う。
    fn transpose_copy_tracked(
        &self,
        src: DeviceBufferView<'_>,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_small::transpose_copy_tracked_impl(src, out, out_offset, token)
    }

    fn concat_dropout_tracked(
        &self,
        src: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: fandhe_ai_tensor_core::replay_parts::ColumnBlock,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_small::concat_dropout_tracked_impl(src, mask, block, out, out_offset, token)
    }

    fn gemm_nn_auto_tracked(
        &self,
        a: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        dims: fandhe_ai_tensor_core::replay_parts::GemmNnDims,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_small::gemm_nn_auto_tracked_impl(a, b, dims, out, out_offset, token)
            .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)] // トレイトのシグネチャに合わせる。
    fn split_dropout_backward_tracked(
        &self,
        g: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: fandhe_ai_tensor_core::replay_parts::ColumnBlock,
        width: usize,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_small::split_dropout_backward_tracked_impl(
            g, mask, block, width, out, out_offset, token,
        )
    }

    fn embed_conv_pool_multi_forward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::EmbedConvPoolMultiForwardArgs<'_>,
        pooled3: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        info: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        bits: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_c3_fused::embed_conv_pool_multi_forward_tracked_impl(
            args, pooled3, info, bits, token,
        )
    }

    /// 待たない残差加算（forward 用。#5206）。`BackendOps::add`（ネイティブ f32 加算）と bit 一致する。
    /// `_into_tracked` は既定の `Unsupported` のまま置き、呼び出し側が確保版へ落ちる。
    fn residual_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        crate::replay_residual_add::residual_add_tracked_impl(
            false, a, a_layout, b, b_layout, token,
        )
    }

    /// 待たない残差加算（勾配合流用。#5206）。eager の勾配合流（ホストの f32 加算）と bit 一致する。
    fn residual_merge_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        crate::replay_residual_add::residual_add_tracked_impl(true, a, a_layout, b, b_layout, token)
    }

    fn conv_pool_multi_backward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolMultiBackwardArgs<'_>,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        dx: (&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, usize),
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_c3_backward::conv_pool_multi_backward_tracked_impl(args, grad, dx, token)
    }

    fn fill_rows_tracked(
        &self,
        dst: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        rows: fandhe_ai_tensor_core::replay_parts::RowFill,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_small::fill_rows_tracked_impl(dst, rows, token)
    }

    fn nonfinite_flags_or_tracked(
        &self,
        ranges: &[fandhe_ai_tensor_core::replay_parts::NonFiniteRange<'_>],
        flags: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        word: usize,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_nonfinite::nonfinite_flags_or_tracked_impl(ranges, flags, word, token)
    }

    fn conv1d_relu_add_max_forward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolForwardDeviceArgs<'_>,
        pooled: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        arg: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_fused::conv_forward_tracked_impl(args, pooled, arg, token)
    }

    fn conv1d_relu_add_max_backward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolBackwardDeviceArgs<'_>,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        dx: Option<(&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_fused::conv_backward_tracked_impl(args, grad, dx, token)
    }

    fn embedding_backward_csr_tracked(
        &self,
        csr: fandhe_ai_tensor_core::replay_parts::EmbeddingCsr<'_>,
        g: DeviceBufferView<'_>,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        crate::replay_fused::embedding_backward_csr_tracked_impl(csr, g, target, grad, token)
    }

    /// 行ごとの argmax の Metal オーバーライド（イシュー #4376。常駐チェーンの検証が予測クラスだけを
    /// 読み出す部品）。encode のみで待たない。検査順は device → 形状（`argmax_rows_plan`）→ downcast →
    /// context → 確保 → encode。**Mac 実機では未検証**（Linux では `cargo check --target
    /// aarch64-apple-darwin` までで、MSL のコンパイルと実行には Mac mini 等の実機が要る）。
    fn argmax_rows_device_tracked(
        &self,
        logits: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if logits.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let (m, c) = fandhe_ai_tensor_core::argmax_rows_plan(logits.shape())?;
        let logits_buf = metal_buffer_ref(logits, "argmax_rows_device: logits")?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let kernel = context_cache::cached_argmax_rows(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out_dev_buf = static_metal_memory()?.alloc_zeroed(&[m])?;
        let out_buf = metal_buffer_ref(&out_dev_buf, "argmax_rows_device: output")?;
        kernel
            .encode_tracked(&ctx, logits_buf, out_buf, m, c, token)
            .map_err(map_metal_error)?;
        Ok(out_dev_buf)
    }

    /// CrossEntropy（mean）backward の Metal オーバーライド（#4365）。理由・`_into` の扱いは
    /// [`Self::cross_entropy_loss_device_tracked`] と同じ。
    fn cross_entropy_loss_backward_device_tracked(
        &self,
        logits: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        targets: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        scale: f32,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.cross_entropy_loss_backward_device_impl(logits, targets, scale, token)
    }

    /// 常駐チェーンの Embedding forward の Metal オーバーライド（イシュー #4517）。encode のみで待たない。
    /// `embedding_forward_device_into_tracked` は既定（`Unsupported`）のまま: チェーンは部品単位で確保版へ
    /// 落ちて成立する（CE と同じ）。
    ///
    /// # Metal の契約差（#4517。所有者承認済み。監査記録 §20）
    /// 不正な ids（非有限・非整数・負・`>= V`）は書き込み前の `InvalidArgument` ではなく、カーネル内の復号で
    /// 該当行の全要素を NaN にし、同期完了時に `token` へ `InvalidArgument` が登録される（`_tracked` 自体は
    /// `Ok`）。
    fn embedding_forward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.embedding_forward_device_impl(ids, weight, token)
    }

    /// 常駐チェーンの Embedding backward の Metal オーバーライド（イシュー #4517）。契約差・`_into` の扱いは
    /// [`Self::embedding_forward_device_tracked`] と同じ。不正 id があると `grad` の範囲全体が NaN になる。
    fn embedding_backward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.embedding_backward_device_impl(ids, g, g_layout, target, grad, token)
    }

    /// dW の GEMM（デバイス入力版。イシュー #3220）。非 tracked 版は復帰時点で
    /// 完了・成否を返す。実体は `gemm_fp32_strict_into_device_impl`。
    fn gemm_fp32_strict_into_device(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_device_impl(
            a, a_layout, b, b_layout, out, out_offset, bias, None,
        )
    }

    /// [`BackendOps::gemm_fp32_strict_into_device_tracked`] の Metal オーバーライド。
    /// encode のみで待たず、`token` を encode と同一ロック区間でバッチへ登録する。
    /// 既定のままだと失敗がどの cell にも登録されず取りこぼすため override 必須
    /// （`relu_backward_mask_device_tracked` と同じ理由）。
    fn gemm_fp32_strict_into_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_device_impl(
            a,
            a_layout,
            b,
            b_layout,
            out,
            out_offset,
            bias,
            Some(token),
        )
    }

    /// d_input の GEMM（デバイス入出力版。イシュー #3220）。実体は
    /// `gemm_resident_lhs_device_impl`。
    fn gemm_resident_lhs_device(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.gemm_resident_lhs_device_impl(w, b, b_layout, None)
    }

    /// [`BackendOps::gemm_resident_lhs_device_tracked`] の Metal オーバーライド
    /// （encode のみ。token の扱いは `gemm_fp32_strict_into_device_tracked` と同じ）。
    fn gemm_resident_lhs_device_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.gemm_resident_lhs_device_impl(w, b, b_layout, Some(token))
    }

    /// ページ化 KV プールへのスロット写像どおりの追記（K-3。イシュー #3111）。
    /// `token: None` の同期版で、復帰時点で GPU 実行の完了・成否を返す
    /// （`sgd_step_device` と同じ契約）。実体は `paged_kv_append_impl`。
    fn paged_kv_append(
        &self,
        k_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
    ) -> Result<(), BackendError> {
        self.paged_kv_append_impl(k_new, v_new, k_pool, v_pool, slot_mapping, layout, None)
    }

    /// [`BackendOps::paged_kv_append_tracked`] の Metal オーバーライド。`token` を
    /// `paged_kv::MetalPagedKv::run_append` → `context.rs::MetalContext::encode` へ渡し、
    /// encode と同一ロック区間でバッチへ登録する（`sgd_step_device_tracked` と同型）。
    /// 待たずに返す非同期契約で、遅延失敗は呼び出し元が `download` 後に `token` を再検査する。
    fn paged_kv_append_tracked(
        &self,
        k_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_new: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
        token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.paged_kv_append_impl(
            k_new,
            v_new,
            k_pool,
            v_pool,
            slot_mapping,
            layout,
            Some(token),
        )
    }

    /// ページ化 KV プールに対する attention（K-3。イシュー #3111）。`token: None` の
    /// 同期版。縮約順序は `shaders/paged_kv.metal` 冒頭コメント。
    fn paged_attention_forward(
        &self,
        q: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.paged_attention_forward_impl(q, k_pool, v_pool, block_tables, seq_lens, args, None)
    }

    /// [`BackendOps::paged_attention_forward_tracked`] の Metal オーバーライド
    /// （[`Self::paged_kv_append_tracked`] と同じ設計）。
    fn paged_attention_forward_tracked(
        &self,
        q: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        k_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v_pool: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
        token: &DispatchFailureCell,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        self.paged_attention_forward_impl(
            q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            args,
            Some(token),
        )
    }

    /// `a op b`（`op` は [`BinaryElementwiseOp`]）を `MetalBuffer`
    /// 常駐のまま計算する（イシュー #1584）。`elementwise::
    /// MetalElementwise::dispatch_binary_resident` へ委譲する（同メソッド
    /// doc「同期契約」参照: `MetalContext::dispatch_sync` を使うため
    /// 呼び出しごとに 1 回同期する。CUDA 版の「同期点を呼び出し元の
    /// `download` へ集約する」契約とは異なる）。`a`／`b` は shape 完全
    /// 一致限定（ブロードキャスト非対応）で、不一致は起動前に
    /// `ShapeMismatch` で拒否する。
    fn binary_elementwise_device(
        &self,
        op: BinaryElementwiseOp,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        b: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Metal || b.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        if a.shape() != b.shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: a.shape().to_vec(),
                rhs: b.shape().to_vec(),
            }));
        }
        let shape = a.shape().to_vec();
        let numel = a.numel();

        if numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&shape);
        }

        let a_handle = a
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let b_handle = b
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: b buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        // 出力は呼び出し元へ escape するため `static_metal_memory()`
        // （`linear_forward_device` の「出力バッファの確保元」と同じ
        // 判断。REQ-14 の単一計測系列）。
        let mem = static_metal_memory()?;
        let out_dev_buf = mem.alloc_zeroed(&shape)?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_buf) = out_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: output buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };

        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        ew.dispatch_binary_resident(&ctx, op, a_buf, b_buf, out_buf, numel)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        Ok(out_dev_buf)
    }

    /// [`Self::binary_elementwise_device`] の単項版（イシュー #1584）。
    fn unary_elementwise_device(
        &self,
        op: UnaryElementwiseOp,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let shape = a.shape().to_vec();
        let numel = a.numel();

        if numel == 0 {
            return static_metal_memory()?.alloc_zeroed(&shape);
        }

        let a_handle = a
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "unary_elementwise_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = static_metal_memory()?;
        let out_dev_buf = mem.alloc_zeroed(&shape)?;
        let out_handle = out_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_buf) = out_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "unary_elementwise_device: output buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };

        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        ew.dispatch_unary_resident(&ctx, op, a_buf, out_buf, numel)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        Ok(out_dev_buf)
    }

    /// デバイス常駐 `w` のまま `c = w @ b` を計算する（イシュー #1022・
    /// #1023「R3」）。`Op::LinearResident` の VJP が `d_input^T = w @ g^T`
    /// を計算するために使う。`bias` なし（`None`）で [`Self::
    /// gemm_resident_rhs`] と同じ [`crate::gemm::MetalGemm::
    /// dispatch_bias_act_prepared`] を呼ぶ（`has_bias=0`・`act=0` で
    /// 純粋な `w @ b` になる）。
    ///
    /// **同期の合流点（イシュー #1563）**: 本メソッド末尾の `mem.download`
    /// は内部で `MetalContext::synchronize` を呼ぶ（`download` doc
    /// 参照）。呼び出し元 `crates/autodiff/src/grad.rs` の
    /// `Op::LinearResident` VJP は、この呼び出しより**前**に同じ層の
    /// d_weight（`DeviceParamStore::fill_resident_weight_grad` 経由の
    /// encode-only dispatch。個別に同期しない）を積むよう順序付けられて
    /// いる（両者は独立計算のため出力は bit 同一）。このため本メソッドの
    /// `synchronize` は d_input 自身だけでなく、直前に積まれた同じ層の
    /// d_weight の GPU コマンドも一緒に完了させる合流点として働く
    /// （`docs/backend-metal-command-batching-design.md` §7.4）。
    fn gemm_resident_lhs(
        &self,
        w: DeviceBufferView<'_>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Metal {
            return Err(BackendError::DeviceMismatch);
        }
        let w_shape = w.shape();
        if w_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: w_shape.len(),
            }));
        }
        let (p, q) = (w_shape[0], w_shape[1]);
        let b_shape = b.shape();
        if b_shape.len() != 2 || b_shape[0] != q {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: w_shape.to_vec(),
                rhs: b_shape.to_vec(),
            }));
        }
        let r = b_shape[1];
        if p == 0 || r == 0 {
            return Tensor::new(Vec::new(), &[p, r]).map_err(BackendError::ShapeMismatch);
        }
        if q == 0 {
            // `w` の縮約次元（`out_features`）が 0 の場合、GEMM の数学的
            // 定義どおり結果は全 0（CPU／CUDA 実装の同分岐と同じ判断）。
            // GPU 起動を回避してホスト側で直接構築する。
            return Tensor::from_shape_fill(&[p, r], |_| 0.0).map_err(BackendError::ShapeMismatch);
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_buf) = w_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: w buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());
        // イシュー #1040: `Op::LinearResident` の VJP は `transpose2d`
        // した upstream 勾配（転置 view）をここへ渡す。`classify_2d` で
        // 分類できる限りホスト側転置コピーなしでアップロードする
        // （`upload_operand_for_resident_gemm` 参照）。
        let (b_dev_buf, b_layout) = upload_operand_for_resident_gemm(&mem, b)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: b buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_layout = MatrixLayout {
            rows: p,
            cols: q,
            ld: q,
            transposed: false,
        };
        let c_dev_buf = mem.alloc_zeroed(&[p, r])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: output buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        gemm.dispatch_strided_bias_act_prepared(
            &ctx,
            w_buf,
            w.offset(),
            w_layout,
            b_buf,
            0,
            b_layout,
            None,
            false,
            c_buf,
            p,
            r,
            q,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        mem.download(&c_dev_buf)
    }

    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if let Some(r) = self.elementwise_binary_bcast(a, b, BcastOp::Add) {
            return r;
        }
        self.elementwise_binary(a, b, |ew, ctx, a_s, b_s| ew.run_add_f32(ctx, a_s, b_s))
    }

    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if let Some(r) = self.elementwise_binary_bcast(a, b, BcastOp::Mul) {
            return r;
        }
        self.elementwise_binary(a, b, |ew, ctx, a_s, b_s| ew.run_mul_f32(ctx, a_s, b_s))
    }

    /// `BackendOps::where_cond` の Metal 実装（イシュー #1637）。
    /// `elementwise::MetalElementwise::run_where_f32` へ委譲する。
    fn where_cond(
        &self,
        cond: &Tensor<f32>,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_ternary(cond, a, b, |ew, ctx, cond_s, a_s, b_s| {
            ew.run_where_f32(ctx, cond_s, a_s, b_s)
        })
    }

    /// `BackendOps::masked_fill` の Metal 実装（イシュー #1637）。
    fn masked_fill(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_binary_scalar(x, mask, value, |ew, ctx, x_s, mask_s, v| {
            ew.run_masked_fill_f32(ctx, x_s, mask_s, v)
        })
    }

    /// `BackendOps::scalar_unary` の Metal 実装（イシュー #1707・#1708）。
    /// `Sqrt`（#1707）＋超越関数系 8 kind（`Neg`／`Abs`／`Log`／`Log2`／
    /// `Log10`／`Sin`／`Cos`／`Tan`。#1708）実装済み（`crate::
    /// scalar_op_source` モジュール doc「スコープ」参照。他 kind は既定
    /// `Unsupported` のまま）。
    fn scalar_unary(
        &self,
        op: ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.scalar_unary_dispatch(op, a)
    }

    /// `BackendOps::scalar_binary` の Metal 実装（イシュー #1707）。
    /// `Sub`／`Div`／`Pow` のみ実装済み。
    fn scalar_binary(
        &self,
        op: ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.scalar_binary_dispatch(op, a, b)
    }

    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, ctx, a_s| ew.run_relu_f32(ctx, a_s))
    }

    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, ctx, a_s| ew.run_exp_f32(ctx, a_s))
    }

    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, ctx, a_s| ew.run_tanh_f32(ctx, a_s))
    }

    /// `torch.sum(x)` / `torch.sum(x, dim=dim)` 相当（`reduce::MetalReduce::run_sum_all_f32`／`run_sum_axis_f32` への
    /// 委譲。`Var::sum`／`Var::mean`／`sum_dims`／`Op::Mean` 再計算・`TypedOps<f16|bf16>::sum`〈f32 経路への薄い委譲〉の
    /// 唯一の到達先）。
    ///
    /// 検査順序（`run_scan`・CUDA `reduce_dispatch` と同型。ここでは shape の正しさのみ検査し、カーネル `uint` 引数上限等の
    /// 起動前検証は `reduce_model::plan_reduce_*` に委ねる）:
    /// 1. [`reduce_out_shape`] で `dim` の範囲を検査し出力 shape を導出する（デバイス初期化前）。
    /// 2. 0 サイズ契約を要素数積の検査より先に処理する（`shape` が 0 を含むとき、巨大な非零軸〈例 `[1<<40, 0, 1<<40]`〉の
    ///    中間積 overflow で `checked_numel` が誤って `ShapeMismatch` を返すのを避ける）。
    ///    `fandhe_ai_backend_cpu::reduction::sum` の空縮約契約と同じ: `dim=None` → `0.0`・`dim=Some` かつ `out_shape` に 0 を
    ///    含む → 空テンソル・`dim=Some` かつ `shape[axis]==0` のみ → 出力を `0.0` で埋める。いずれも GPU 非接触。
    /// 3. `gather_scatter_model::checked_numel` で要素数積の `usize` オーバーフローを検査する（`a.numel()` を無検査で呼ぶ前）。
    /// 4. 起動計画を先出しし（`plan_reduce_all`／`plan_reduce_axis`）、カーネル `uint` 引数の上限超過を `Unsupported` へ
    ///    写像する（`map_reduce_prepare_error`）。`Var::sum` はホストフォールバックを持たない
    ///    （`docs/backend-metal-reduce-sum-design.md` §10）ため、`AutodiffError::Backend` としてそのまま伝播する。
    /// 5. `context_cache::cached_reduce` 経由で [`crate::reduce::MetalReduce`] へ委譲する。
    ///
    /// 数値契約: `fandhe_ai_backend_cpu::reduction::sum` と bit 完全一致（`crate::reduce_model` doc 参照）。
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let shape = a.shape().to_vec();
        if shape.contains(&0) {
            if dim.is_none() {
                return Tensor::new(vec![0.0], &out_shape).map_err(BackendError::ShapeMismatch);
            }
            if out_shape.contains(&0) {
                return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
            }
            // `dim=Some(axis)` かつ `shape[axis]==0` のみ（他軸は非零）: 空縮約契約により各出力要素が `0.0` になる。
            // `f32` 込みのバイトサイズが `Vec` の allocation 上限（`isize::MAX` バイト）を超えうるため、
            // `vec![0.0; lanes]` を直接確保せず `Tensor::zeros`（内部で `checked_numel_for::<f32>` を経る）を使い
            // `ShapeError` として伝播する。
            return Tensor::zeros(&out_shape).map_err(BackendError::ShapeMismatch);
        }
        let numel = crate::gather_scatter_model::checked_numel(&shape)
            .map_err(BackendError::ShapeMismatch)?;

        // カーネル `uint` 引数の上限超過を、デバイス初期化
        // （`context_cache::cached_context`）より前に先出しして検査する
        // （`map_reduce_prepare_error` 参照。`Var::sum` はホスト
        // フォールバックを持たないため `Unsupported` はそのまま呼び
        // 出し元へ伝播する。§10）。
        let axis_plan = match dim {
            None => {
                crate::reduce_model::plan_reduce_all(numel).map_err(map_reduce_prepare_error)?;
                None
            }
            Some(axis) => Some(
                crate::reduce_model::plan_reduce_axis(&shape, axis)
                    .map_err(map_reduce_prepare_error)?,
            ),
        };

        let a_owned = a.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("sum: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let reduce = context_cache::cached_reduce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let data = match axis_plan {
            None => {
                let value = reduce
                    .run_sum_all_f32(&ctx, a_slice)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                vec![value]
            }
            Some(plan) => reduce
                .run_sum_axis_f32(&ctx, a_slice, plan.outer, plan.axis_len, plan.inner)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?,
        };
        Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `torch.max(x)` / `torch.max(x, dim=dim).values` 相当（`reduce::MetalReduce::run_max_all_f32`／
    /// `run_max_axis_f32` への委譲）。段取りは [`Self::min`] と同一（shape 検査 → 空縮約の早期分岐 →
    /// `checked_numel` → 起動計画の先出し → `contiguous()` → `context_cache::cached_reduce`）。空縮約
    /// （`dim=None` かつ `numel==0`、または `dim=Some(axis)` かつ `shape[axis]==0`）は GPU を起動せず
    /// `KernelLaunchFailed("empty reduction for op \"max\"")` を返す（CPU `reduce_error_to_backend_error` の
    /// `"max"` 分岐と同じ分類）。
    ///
    /// 範囲外 `dim` は `ShapeMismatch`、空縮約は `KernelLaunchFailed`。`Var::max`／`amax`／`Op::Max` の再計算は
    /// ホストフォールバックを持たない（`sum` と同じ）ため、カーネル引数上限超過の `Unsupported` は
    /// `AutodiffError::Backend` として伝わる。
    ///
    /// 数値契約: `fandhe_ai_backend_cpu::reduction::max` と **bit 一致**（NaN は読み飛ばし全 NaN は `-inf`。±0 混在は
    /// `+0` 優先で、CPU の aarch64 実測挙動と一致。`crate::reduce_model` doc・
    /// `docs/backend-metal-reduce-sum-design.md` §14）。
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let shape = a.shape().to_vec();

        if shape.contains(&0) {
            if dim.is_none() {
                // `numel == 0`: CPU `reduction::max` は単位元を持たない
                // `fold` のため `EmptyReduction` を返す（本関数 doc
                // 「空縮約」参照）。
                return Err(BackendError::KernelLaunchFailed(
                    "empty reduction for op \"max\"".into(),
                ));
            }
            if out_shape.contains(&0) {
                // 空出力（`dim` 以外のいずれかの軸が 0）: 空 Tensor。
                return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
            }
            // `dim=Some(axis)` かつ `shape[axis]==0` のみ（他軸は非零）:
            // 空縮約でありエラー（CPU と同じ `EmptyReduction` 相当）。
            return Err(BackendError::KernelLaunchFailed(
                "empty reduction for op \"max\"".into(),
            ));
        }

        let numel = crate::gather_scatter_model::checked_numel(&shape)
            .map_err(BackendError::ShapeMismatch)?;

        // カーネル `uint` 引数の上限超過を、デバイス初期化
        // （`context_cache::cached_context`）より前に先出しして検査する
        // （`Self::sum` と同型。`Var::max` はホストフォールバックを
        // 持たないため、この `Unsupported` は `AutodiffError::Backend`
        // として伝わる〈`sum` と同じ・`min`／argmax とは異なる〉）。
        let axis_plan = match dim {
            None => {
                crate::reduce_model::plan_reduce_all(numel).map_err(map_reduce_prepare_error)?;
                None
            }
            Some(axis) => Some(
                crate::reduce_model::plan_reduce_axis(&shape, axis)
                    .map_err(map_reduce_prepare_error)?,
            ),
        };

        let a_owned = a.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("max: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let reduce = context_cache::cached_reduce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let data = match axis_plan {
            None => {
                let value = reduce
                    .run_max_all_f32(&ctx, a_slice)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                vec![value]
            }
            Some(plan) => reduce
                .run_max_axis_f32(&ctx, a_slice, plan.outer, plan.axis_len, plan.inner)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?,
        };
        Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `torch.min(x)` / `torch.min(x, dim=dim).values` 相当（`reduce::MetalReduce::run_min_all_f32`／
    /// `run_min_axis_f32` への委譲）。段取りは `metal_argext` と対称（shape 検査 → 空縮約の早期分岐 →
    /// `checked_numel` → 起動計画の先出し → `contiguous()` → `context_cache::cached_reduce`）。
    ///
    /// 空縮約（`dim=None` かつ `numel==0`、または `dim=Some(axis)` かつ `shape[axis]==0`）は、縮約結果の値そのものを
    /// 返すため argmax／argmin の「空出力は空 Tensor」と異なり `KernelLaunchFailed` として GPU を起動しない
    /// （CPU `reduction::min` は単位元を持たない `fold` のため `ReduceError::EmptyReduction { op: "min" }`。
    /// `crate::reduce_error_to_backend_error` の `"min"` 分岐と同じ文言・分類で、CPU・CUDA と揃う）。
    ///
    /// 数値契約: `fandhe_ai_backend_cpu::reduction::min`（`fold(f32::INFINITY, f32::min)`。NaN は伝播しない）と
    /// 値が一致する（`0.0 == -0.0` として比較。±0 の符号は実装依存のため bit 一致は主張しない。
    /// `crate::reduce_model` doc・`docs/backend-metal-reduce-sum-design.md` §13）。
    fn min(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let shape = a.shape().to_vec();

        if shape.contains(&0) {
            if dim.is_none() {
                // `numel == 0`: CPU `reduction::min` は単位元を持たない
                // `fold` のため `EmptyReduction` を返す（本関数 doc
                // 「空縮約」参照）。
                return Err(BackendError::KernelLaunchFailed(
                    "empty reduction for op \"min\"".into(),
                ));
            }
            if out_shape.contains(&0) {
                // 空出力（`dim` 以外のいずれかの軸が 0）: 空 Tensor。
                return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
            }
            // `dim=Some(axis)` かつ `shape[axis]==0` のみ（他軸は非零）:
            // 空縮約でありエラー（CPU と同じ `EmptyReduction` 相当）。
            return Err(BackendError::KernelLaunchFailed(
                "empty reduction for op \"min\"".into(),
            ));
        }

        let numel = crate::gather_scatter_model::checked_numel(&shape)
            .map_err(BackendError::ShapeMismatch)?;

        // カーネル `uint` 引数の上限超過を、デバイス初期化
        // （`context_cache::cached_context`）より前に先出しして検査する
        // （`Self::sum` と同型。`Var::min` はホストフォールバックを
        // 持つため、この `Unsupported` はホストへ迂回される
        // 〈argmax／argmin と同じ・`sum` とは異なる〉）。
        let axis_plan = match dim {
            None => {
                crate::reduce_model::plan_reduce_all(numel).map_err(map_reduce_prepare_error)?;
                None
            }
            Some(axis) => Some(
                crate::reduce_model::plan_reduce_axis(&shape, axis)
                    .map_err(map_reduce_prepare_error)?,
            ),
        };

        let a_owned = a.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("min: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let reduce = context_cache::cached_reduce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let data = match axis_plan {
            None => {
                let value = reduce
                    .run_min_all_f32(&ctx, a_slice)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                vec![value]
            }
            Some(plan) => reduce
                .run_min_axis_f32(&ctx, a_slice, plan.outer, plan.axis_len, plan.inner)
                .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?,
        };
        Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `argmax`。`crate::reduce::MetalReduce` の argmax カーネル（全要素 2 段・単一軸 1 段。CPU 参照実装
    /// `fandhe_ai_backend_cpu::reduction::argmax` と添字が完全一致する契約）へ結線する。エラー契約は
    /// [`Self::sum`] と対称（`docs/backend-metal-reduce-sum-design.md` §11「サイズ上限・エラー契約」参照）:
    /// 1. 空縮約（`dim=None` かつ `numel==0`、または `dim=Some(axis)` かつ `shape[axis]==0` で他軸が非零）は
    ///    CPU `reduction::argmax` と同じ `EmptyReduction` 相当（`BackendError::KernelLaunchFailed`）を GPU 起動なしで
    ///    返す（`reduce_error_to_backend_error` の `"argmax"`／`"argmin"` 分岐と同じ写像）。
    /// 2. `out_shape` に 0 を含む形状（空出力）は空 `Tensor` を返す。
    /// 3. `checked_numel` で要素数積のオーバーフローを検査する。
    /// 4. `reduce_model::plan_argext_all`／`plan_argext_axis`（`plan_reduce_*` に加えて添字が `i32` 範囲へ収まるかも
    ///    検査）を先出しし、カーネル `uint` 引数の上限超過・添字が `i32` 範囲を超えうる形状は `Unsupported` へ
    ///    写像する。`Var::argmax` はホスト参照実装（`eval::argmax`）フォールバックを持つため、`sum` と異なり
    ///    ホストへ迂回される。
    fn argmax(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        metal_argext(a, dim, crate::reduce::ArgExtKind::Max)
    }

    /// [`Self::argmax`] と対称（`v < best` のみ更新）。
    fn argmin(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        metal_argext(a, dim, crate::reduce::ArgExtKind::Min)
    }

    /// `log_softmax` backward（`dx = g − exp(y)·Σ_dim(g)`）。`crate::log_softmax_backward::MetalLogSoftmaxBackward` の
    /// 2 カーネル（lane 単位の `Σ_dim(g)`・要素単位の `dx` 計算）へ結線する。数値契約は
    /// `BackendOps::log_softmax_backward` trait doc・`shaders/log_softmax_backward.metal` 冒頭コメント参照
    /// （`exp(y)` 自体の丸めは bit 一致を主張せず REQ-2 統一複合判定で検証する）。
    ///
    /// `sum` と異なり任意の `dim`（最終軸限定ではない）を受理する（`outer`／`axis_len`／`inner` 分解は
    /// `reduce_sum_axis_f32` と同じ添字規約のため軸位置に依存しない）。
    ///
    /// 手順（`Self::sum` と対称）: 1. shape 一致検査。2. `dim` 範囲検査。3. 空 shape（`0` を含む）は空 `Tensor` を
    /// 早期 return（GPU 非接触）。4. `reduce_model::plan_reduce_axis` を先出しし、カーネル `uint` 引数の上限超過を
    /// `Unsupported` へ写像する（`Op::LogSoftmax` の VJP は `Unsupported` のときのみホストフォールバックへ委ねる。
    /// `grad.rs` の 3 分岐ディスパッチ参照）。5. 両入力 `contiguous()`。
    /// 6. `context_cache::cached_log_softmax_backward` 経由でカーネルを実行する。
    fn log_softmax_backward(
        &self,
        out: &Tensor<f32>,
        upstream: &Tensor<f32>,
        dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(out.shape(), upstream.shape()).map_err(BackendError::ShapeMismatch)?;
        let shape = out.shape().to_vec();
        if dim >= shape.len() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: shape.clone(),
                rhs: vec![dim],
            }));
        }
        if shape.contains(&0) {
            return Tensor::new(Vec::new(), &shape).map_err(BackendError::ShapeMismatch);
        }

        // カーネル `uint` 引数の上限超過を、デバイス初期化
        // （`context_cache::cached_context`）より前に先出しして検査
        // する（`Self::sum` の `axis_plan` 先出しと同じ判断）。
        let plan = crate::log_softmax_backward_model::plan_log_softmax_backward(&shape, dim)
            .map_err(map_reduce_prepare_error)?;

        let out_owned = out.contiguous();
        let out_slice = out_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed(
                "log_softmax_backward: out not contiguous after contiguous()".into(),
            )
        })?;
        let upstream_owned = upstream.contiguous();
        let upstream_slice = upstream_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed(
                "log_softmax_backward: upstream not contiguous after contiguous()".into(),
            )
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let kernel = context_cache::cached_log_softmax_backward(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let data = kernel
            .run_f32(
                &ctx,
                out_slice,
                upstream_slice,
                plan.outer,
                plan.axis_len,
                plan.inner,
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(data, &shape).map_err(BackendError::ShapeMismatch)
    }

    /// 線形代数 5 演算（`linalg_inv`／`solve`／`det`／`cholesky`／`qr`）の入口
    /// （イシュー #2676・#3137・`docs/backend-gpu-linalg-decision.md` §4・§6）。
    ///
    /// 既定（内部 opt-in ゲート OFF）は従来どおり `Unsupported` で、`Var` 側が
    /// ホスト `f64` 参照実装へフォールバックする（`device_handle()` を経由しない）。
    /// ゲート ON の非空入力は `crate::linalg_kernel::MetalLinalg` を起動する
    /// （Stage B。順序: ゲート → rank・正方 → `validate_*` → 空入力の短絡 →
    /// ストライド余裕検証 → デバイス）。エラー写像: solve／inv のピボット 0 は
    /// `InvalidArgument`、**det のピボット 0 は `0.0`**、非正定値は `InvalidArgument`、
    /// `Unsupported` は未実装またはゲート OFF に限る、デバイス失敗は
    /// `map_metal_error`。det はホストで `lu_diag_product`（diag を f64 化）×
    /// `permutation_sign` を計算して `as f32` する（`crate::linalg::det_from_lu`）。
    fn linalg_inv(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        linalg_gate_prepare("linalg_inv", a.shape(), true)?;
        let n = a.shape()[0];
        crate::linalg::validate_lu_dims(n, n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_inv: {e}")))?;
        if n == 0 {
            return Tensor::new(Vec::new(), &[0, 0]).map_err(BackendError::ShapeMismatch);
        }
        crate::linalg::validate_launch_stride_headroom("linalg_inv", n * n)
            .map_err(|e| linalg_dim_err("linalg_inv", e))?;
        let a_owned = linalg_contiguous("linalg_inv", a)?;
        let a_slice = a_owned.as_slice().unwrap_or(&[]);
        // inv は単位行列を右辺として LU 代入へ渡す。
        let mut eye = vec![0.0f32; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let x = linalg_lu_solve_host("linalg_inv", a_slice, n, &eye, n)?;
        Tensor::new(x, &[n, n]).map_err(BackendError::ShapeMismatch)
    }

    fn linalg_solve(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        linalg_gate_prepare("linalg_solve", a.shape(), true)?;
        let n = a.shape()[0];
        if b.shape().len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: b.shape().len(),
            }));
        }
        if b.shape()[0] != n {
            return Err(BackendError::InvalidArgument(format!(
                "linalg_solve: a の行数 {n} と b の行数 {} が一致しない",
                b.shape()[0]
            )));
        }
        let k = b.shape()[1];
        crate::linalg::validate_lu_dims(n, k)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_solve: {e}")))?;
        // n == 0 のみ空結果を直接返す。n > 0 で k == 0 の場合も A の特異性検査が
        // 必要（CPU／CUDA 経路は特異なら InvalidArgument）なため、LU のみ起動して
        // 特異性を判定する（solve カーネルは encode しない）。
        if n == 0 {
            return Tensor::new(Vec::new(), &[n, k]).map_err(BackendError::ShapeMismatch);
        }
        crate::linalg::validate_launch_stride_headroom("linalg_solve", (n * n).max(k))
            .map_err(|e| linalg_dim_err("linalg_solve", e))?;
        let a_owned = linalg_contiguous("linalg_solve", a)?;
        let b_owned = linalg_contiguous("linalg_solve", b)?;
        let x = linalg_lu_solve_host(
            "linalg_solve",
            a_owned.as_slice().unwrap_or(&[]),
            n,
            b_owned.as_slice().unwrap_or(&[]),
            k,
        )?;
        Tensor::new(x, &[n, k]).map_err(BackendError::ShapeMismatch)
    }

    fn linalg_det(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        linalg_gate_prepare("linalg_det", a.shape(), true)?;
        let n = a.shape()[0];
        crate::linalg::validate_lu_dims(n, n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_det: {e}")))?;
        if n == 0 {
            // 空積は 1（CPU 参照実装と同じ）。
            return Tensor::new(vec![1.0f32], &[]).map_err(BackendError::ShapeMismatch);
        }
        crate::linalg::validate_launch_stride_headroom("linalg_det", n * n)
            .map_err(|e| linalg_dim_err("linalg_det", e))?;
        let a_owned = linalg_contiguous("linalg_det", a)?;
        let (ctx, kernel) = linalg_kernel_handle()?;
        let (lu, status) = kernel
            .run_lu_det_f32(&ctx, a_owned.as_slice().unwrap_or(&[]), n)
            .map_err(map_metal_error)?;
        let flags = crate::linalg::decode_lu_status(&status)
            .map_err(|e| BackendError::KernelLaunchFailed(format!("linalg_det: {e}")))?;
        // 特異（ピボット 0）は det = 0.0（エラーにしない）。
        let det = crate::linalg::det_from_lu(&lu, n, &flags)
            .map_err(|e| BackendError::KernelLaunchFailed(format!("linalg_det: {e}")))?;
        Tensor::new(vec![det], &[]).map_err(BackendError::ShapeMismatch)
    }

    fn linalg_cholesky(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        linalg_gate_prepare("linalg_cholesky", a.shape(), true)?;
        let n = a.shape()[0];
        crate::linalg::validate_square_factor_dims("linalg_cholesky", n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_cholesky: {e}")))?;
        if n == 0 {
            return Tensor::new(Vec::new(), &[0, 0]).map_err(BackendError::ShapeMismatch);
        }
        crate::linalg::validate_launch_stride_headroom("linalg_cholesky", n * n)
            .map_err(|e| linalg_dim_err("linalg_cholesky", e))?;
        let a_owned = linalg_contiguous("linalg_cholesky", a)?;
        let (ctx, kernel) = linalg_kernel_handle()?;
        let (l, status) = kernel
            .run_cholesky_f32(&ctx, a_owned.as_slice().unwrap_or(&[]), n)
            .map_err(map_metal_error)?;
        let not_pd = crate::linalg::decode_cholesky_status(&status)
            .map_err(|e| BackendError::KernelLaunchFailed(format!("linalg_cholesky: {e}")))?;
        if not_pd {
            return Err(BackendError::InvalidArgument(
                "linalg_cholesky: 行列が対称正定値でない（対角が非有限または非正）".into(),
            ));
        }
        Tensor::new(l, &[n, n]).map_err(BackendError::ShapeMismatch)
    }

    fn linalg_qr(&self, a: &Tensor<f32>) -> Result<QrFactors, BackendError> {
        linalg_gate_prepare("linalg_qr", a.shape(), false)?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        crate::linalg::validate_qr_dims(m, n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_qr: {e}")))?;
        let k = m.min(n);
        if m == 0 || n == 0 {
            return Ok(QrFactors {
                q: Tensor::new(Vec::new(), &[m, k]).map_err(BackendError::ShapeMismatch)?,
                r: Tensor::new(Vec::new(), &[k, n]).map_err(BackendError::ShapeMismatch)?,
            });
        }
        // QR のストライドは max(m, n)（n=1 で m が u32::MAX 近傍になり得る。監査 §6-3）。
        crate::linalg::validate_launch_stride_headroom("linalg_qr", m.max(n))
            .map_err(|e| linalg_dim_err("linalg_qr", e))?;
        let a_owned = linalg_contiguous("linalg_qr", a)?;
        let (ctx, kernel) = linalg_kernel_handle()?;
        let (r_work, q_work) = kernel
            .run_qr_f32(&ctx, a_owned.as_slice().unwrap_or(&[]), m, n)
            .map_err(map_metal_error)?;
        let (r, q) = crate::linalg::qr_finalize(&r_work, &q_work, m, n)
            .map_err(|e| BackendError::KernelLaunchFailed(format!("linalg_qr: {e}")))?;
        Ok(QrFactors {
            q: Tensor::new(q, &[m, k]).map_err(BackendError::ShapeMismatch)?,
            r: Tensor::new(r, &[k, n]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    fn linalg_svd(&self, _a: &Tensor<f32>) -> Result<SvdFactors, BackendError> {
        Err(BackendError::Unsupported(
            "MetalBackendOps::linalg_svd: 線形代数カーネル未実装（SVD は GPU 化の対象外。イシュー #1621）"
                .into(),
        ))
    }

    fn linalg_matrix_norm(
        &self,
        _a: &Tensor<f32>,
        _ord: MatrixNormOrd,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "MetalBackendOps::linalg_matrix_norm: 線形代数カーネル未実装（イシュー #1621 \
             スコープ外）"
                .into(),
        ))
    }

    /// `BackendOps::gather` の Metal 実装（イシュー #1778）。
    /// [`gather_out_shape`] で `input`／`index` の shape を再検査し、
    /// [`validate_shapes_fit_u32`]（rank・shape 要素の `u32` 収容）・
    /// [`validate_index_range`]（`index` の値域）でカーネル起動前の
    /// fail-closed 検査を行ってから `crate::gather_scatter::
    /// MetalGatherScatter::run_gather_f32` へ委譲する（実装側の独立
    /// 検査。`Var::gather` も同じ検査を済ませているが判定迂回経路を
    /// 作らないため実装側でも独立に検査する。`.claude/rules/
    /// security.md` A08。`crates/backend-cpu/src/ops.rs::gather` と
    /// 同じ二重検査方針）。
    fn gather(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = gather_out_shape(input.shape(), index.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let in_shape = input.shape().to_vec();
        let index_shape = index.shape().to_vec();
        // `gather_out_shape` はテンソルとして有効な shape（rank 一致・非 dim 軸整合）までしか検査しないため、
        // rank がカーネルのスタック配列上限（`GS_MAX_RANK`）を超える有効なテンソル（shape=[1; 9] 等）もここまで
        // 到達しうる。これを `ShapeMismatch`（shape 不正）にするとホスト実装（`Var` 側フォールバック）へ
        // 委譲できなくなるため、カーネル固有の対応上限は入力形状の不正と区別して `Unsupported` で返す。
        if in_shape.len() > GS_MAX_RANK || index_shape.len() > GS_MAX_RANK {
            return Err(BackendError::Unsupported(format!(
                "gather: rank exceeds Metal kernel limit (GS_MAX_RANK={GS_MAX_RANK}): \
                 in_shape rank={}, index_shape rank={}",
                in_shape.len(),
                index_shape.len()
            )));
        }
        validate_shapes_fit_u32(&[&in_shape, &index_shape]).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let index_owned = index.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gather: input not contiguous".into())
        })?;
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gather: index not contiguous".into())
        })?;

        let dim_size = in_shape[dim];
        validate_index_range(index_slice, dim, dim_size).map_err(BackendError::ShapeMismatch)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gs = context_cache::cached_gather_scatter(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = gs
            .run_gather_f32(&ctx, input_slice, &in_shape, index_slice, &index_shape, dim)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::pad` の Metal 実装（イシュー #1756）。[`pad_out_shape`]
    /// で `input.shape()`／`pads` を再検査し、shape 要素の `u32` 収容
    /// （カーネル引数 `constant uint*` は 32bit のため）をカーネル起動前
    /// に fail-closed 検査してから `crate::constant_pad::
    /// MetalConstantPad::run_pad_f32` へ委譲する（`gather` と同じ二重
    /// 検査方針。`.claude/rules/security.md` A08）。pad は `dim` 軸限定の
    /// gather／scatter と異なりカーネル側が固定長スタック配列
    /// （`GS_MAX_RANK`）を使わない設計（`shaders/constant_pad.metal`
    /// モジュール doc 参照）のため rank 上限は存在しない。**この u32 収容検査には gather／scatter 専用の
    /// [`validate_shapes_fit_u32`] を使わない**（同関数は `GS_MAX_RANK`〈8〉の rank 上限も課すため、
    /// rank 9 以上の pad 入力が `BackendError::ShapeMismatch` で fail し、`Unsupported` でないためホスト
    /// フォールバックへ切り替わらず CPU／CUDA〈rank 上限なし〉と非対称になる）。
    fn pad(
        &self,
        input: &Tensor<f32>,
        pads: &[(usize, usize)],
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = pad_out_shape(input.shape(), pads).map_err(BackendError::ShapeMismatch)?;
        let in_shape = input.shape().to_vec();
        for &d in in_shape.iter().chain(out_shape.iter()) {
            if d > u32::MAX as usize {
                return Err(BackendError::ShapeMismatch(
                    ShapeError::ElementCountOverflow,
                ));
            }
        }

        // `input` が空でも出力は非空になりうる（全要素 `value`）ため、
        // その場合は `input` を実体化・GPU 転送せずに埋める
        // （`constant_pad.rs::MetalConstantPad::run_pad_f32` 内の同型
        // 早期リターンと対称。ここで先に判定することで `.contiguous()`
        // 呼び出し自体を回避する）。
        if in_shape.contains(&0) {
            return Tensor::new(vec![value; out_shape.iter().product()], &out_shape)
                .map_err(BackendError::ShapeMismatch);
        }

        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("pad: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let cp = context_cache::cached_constant_pad(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = cp
            .run_pad_f32(&ctx, input_slice, &in_shape, pads, &out_shape, value)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::im2col` の Metal 実装（イシュー #1768）。
    /// [`im2col_out_shape`] で `input.shape()`／`params` を再検査して
    /// から `im2col::MetalIm2col::run_im2col_f32` へ委譲する（`pad` と
    /// 同じ二重検査方針。`.claude/rules/security.md` A08）。`conv2d`
    /// 自身は override しない（`fandhe_ai_tensor_core::backend_ops::
    /// BackendOps::conv2d` doc・設計 `docs/conv-ops-design.md` §9）。
    fn im2col(
        &self,
        input: &Tensor<f32>,
        params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            im2col_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;

        // 出力が空なら（`N`／`Cin` 系の軸が 0。空間軸は
        // `im2col_out_shape` が事前に拒否する契約）`input` を読む必要
        // が一切ない（`pad` の空出力早期リターンと同じ理由）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("im2col: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ic = context_cache::cached_im2col(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = ic
            .run_im2col_f32(&ctx, input_slice, input.shape(), &out_shape, params)
            .map_err(map_im2col_error)?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::col2im` の Metal 実装（イシュー #1768）。
    /// [`im2col_out_shape`] で `input_shape`／`params` から期待する
    /// `d_col` 形状（`[N, G, Cin_g·kH·kW, Hout·Wout]`）を導出し、
    /// `d_col.shape()` との完全一致を検査したうえで `input_shape`
    /// `d_col.shape()` との完全一致を検査したうえで、`input_shape`（＝戻り値として確保する出力 shape）自体の
    /// バイトサイズも `checked_bytes_for::<f32>` で検査してから `im2col::MetalIm2col::run_col2im_f32` へ
    /// 委譲する（`im2col` と同じ二重検査方針。`backend-cuda::ops::CudaBackendOps::col2im` と同じ理由で、
    /// `d_col` のサイズに依らず `input_shape` 自体を確保前検査する）。
    fn col2im(
        &self,
        d_col: &Tensor<f32>,
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let expected_col_shape =
            im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
        if d_col.shape() != expected_col_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: d_col.shape().to_vec(),
                rhs: expected_col_shape,
            }));
        }
        checked_bytes_for::<f32>(input_shape).map_err(BackendError::ShapeMismatch)?;

        if input_shape.contains(&0) {
            return Tensor::new(Vec::new(), input_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(d_col.shape()).map_err(BackendError::ShapeMismatch)?;

        let d_col_owned = d_col.contiguous();
        let d_col_slice = d_col_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("col2im: d_col not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ic = context_cache::cached_im2col(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = ic
            .run_col2im_f32(&ctx, d_col_slice, d_col.shape(), input_shape, params)
            .map_err(map_im2col_error)?;
        Tensor::new(out, input_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::scatter` の Metal 実装（イシュー #1778）。
    /// [`scatter_out_shape`] で `input`／`index`／`src` の shape を
    /// 再検査し、[`Self::gather`] と同じ二重検査方針
    /// （[`validate_shapes_fit_u32`]／[`validate_index_range`]）を
    /// 適用してから `crate::gather_scatter::MetalGatherScatter::
    /// run_scatter_f32` へ委譲する。未知 `ScatterReduce` variant への
    /// フォールバックは `run_scatter_f32` 側（`Overwrite` へ委譲）が
    /// 担う（CPU 参照実装と同じ安全側の割り切り方針）。
    fn scatter(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
        src: &Tensor<f32>,
        reduce: ScatterReduce,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = scatter_out_shape(input.shape(), index.shape(), src.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let index_shape = index.shape().to_vec();
        // `Self::gather` と同じ理由（カーネル固有の rank 上限は入力形状の不正と区別し `Unsupported` を返す）。
        if out_shape.len() > GS_MAX_RANK || index_shape.len() > GS_MAX_RANK {
            return Err(BackendError::Unsupported(format!(
                "scatter: rank exceeds Metal kernel limit (GS_MAX_RANK={GS_MAX_RANK}): \
                 out_shape rank={}, index_shape rank={}",
                out_shape.len(),
                index_shape.len()
            )));
        }
        validate_shapes_fit_u32(&[&out_shape, &index_shape])
            .map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let index_owned = index.contiguous();
        let src_owned = src.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: input not contiguous".into())
        })?;
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: index not contiguous".into())
        })?;
        let src_slice = src_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: src not contiguous".into())
        })?;

        let dim_size = out_shape[dim];
        validate_index_range(index_slice, dim, dim_size).map_err(BackendError::ShapeMismatch)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gs = context_cache::cached_gather_scatter(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = gs
            .run_scatter_f32(
                &ctx,
                input_slice,
                &out_shape,
                index_slice,
                &index_shape,
                src_slice,
                dim,
                reduce,
            )
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::embedding_forward` の Metal 実装。入力も出力もホストにある純粋な行コピーなので、
    /// GPU の gather（転送と完了待ち）を通さずホストで写す。結果は `gather` と bit 一致。
    fn embedding_forward(
        &self,
        weight: &Tensor<f32>,
        ids: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        crate::embedding_device_model::embedding_forward_host(weight, ids)
    }

    /// `BackendOps::embedding_backward` の Metal 実装（#4838）。
    /// 区間（CSR）をホストで作り、重み勾配 `[V, D]` を返す。`N * D` が `HOST_MAX_ELEMS` 以下なら
    /// GPU の完了待ちを省いてホストで足し、超えればカーネルを使う（どちらも CPU 本体と bit 一致）。
    /// 検査は `plan_embedding_backward_csr` が確保・起動より前に行う（`Unsupported` は汎用経路へ落とされる）。
    fn embedding_backward(
        &self,
        index: &Tensor<i32>,
        upstream: &Tensor<f32>,
        num_embeddings: usize,
        padding_idx: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        use crate::embedding_backward_csr_model::{
            CsrPlan, HOST_MAX_ELEMS, backward_csr_host, plan_embedding_backward_csr,
        };
        let idx = index.host_slice();
        let plan = plan_embedding_backward_csr(
            index.shape(),
            &idx,
            upstream.shape(),
            num_embeddings,
            padding_idx,
        )?;
        let (out, dim) = match plan {
            CsrPlan::Zeros { vocab, dim } => (vec![0.0f32; vocab * dim], dim),
            CsrPlan::Launch(launch) if upstream.numel() <= HOST_MAX_ELEMS => (
                backward_csr_host(&launch, &upstream.host_slice()),
                launch.dim,
            ),
            CsrPlan::Launch(launch) => {
                let g = upstream.host_slice();
                let ctx = context_cache::cached_context().map_err(map_metal_error)?;
                let kernel = context_cache::cached_embedding_backward_csr(&ctx)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                let out = kernel
                    .run_f32(&ctx, &launch, &g)
                    .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
                (out, launch.dim)
            }
        };
        Tensor::new(out, &[num_embeddings, dim]).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::interpolate` の Metal 実装（イシュー #1757・#1762）。
    /// [`fandhe_ai_tensor_core::interpolate_out_shape_for_mode`] で
    /// `input`／`size`／`mode` の shape を再検査してから
    /// `interpolate.rs::MetalInterpolate` の各 `mode` 別カーネルへ
    /// 委譲する（`gather`／`scatter` と同じ二重検査方針）。
    /// interpolate カーネルは gather／scatter と異なり座標配列を
    /// 保持しないため `GS_MAX_RANK` の rank 上限は課さない
    /// （`shaders/interpolate.metal` 冒頭コメント参照）。`mode` の
    /// 未知 variant（`InterpolateMode` は `#[non_exhaustive]`）は
    /// `BackendError::Unsupported` を返す fail-safe（`ops.rs` 内他
    /// メソッドの未知 variant 分岐と同型）。
    fn interpolate(
        &self,
        input: &Tensor<f32>,
        size: &[usize],
        mode: InterpolateMode,
    ) -> Result<Tensor<f32>, BackendError> {
        match mode {
            InterpolateMode::Nearest | InterpolateMode::Bilinear { .. } => {}
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "MetalBackendOps::interpolate: 未対応の InterpolateMode variant {mode:?}"
                )));
            }
        }
        let out_shape = interpolate_out_shape_for_mode(input.shape(), size, mode)
            .map_err(BackendError::ShapeMismatch)?;
        let in_shape = input.shape().to_vec();

        // 出力が空なら `input` の shape に依らず結果は必ず空
        // （`gather`／`scatter` の同型早期リターンと同じ理由。空間軸は
        // `interpolate_out_shape_for_mode` により非 0 が保証されるため、
        // ここで 0 を含みうるのは先頭の残り軸のみ）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }

        // `.contiguous()` より前に、`f32` 換算バイト数が `Vec` の確保上限に収まるか検査する
        // （巨大な `broadcast_to` view を小さい `size` へ縮小するケースの capacity overflow panic 防止。
        // `checked_bytes_for` doc 参照）。
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("interpolate: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ip = context_cache::cached_interpolate(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = match mode {
            InterpolateMode::Nearest => ip
                .run_nearest_f32(&ctx, input_slice, &in_shape, size, &out_shape)
                .map_err(map_interpolate_error)?,
            InterpolateMode::Bilinear { align_corners } => ip
                .run_bilinear_f32(
                    &ctx,
                    input_slice,
                    &in_shape,
                    size,
                    &out_shape,
                    align_corners,
                )
                .map_err(map_interpolate_error)?,
            _ => unreachable!("checked above"),
        };
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::one_hot` の Metal 実装（**非微分演算**。イシュー
    /// #1755）。[`one_hot_out_shape`] で `index.shape()`／`num_classes`
    /// を再検査し、[`validate_index_range`]（`index` の値域）でカーネル
    /// 起動前の fail-closed 検査を行ってから `crate::gather_scatter::
    /// MetalGatherScatter::run_one_hot_f32` へ委譲する（[`Self::
    /// gather`] と同じ二重検査方針）。`gather`／`scatter` と異なり
    /// カーネルが座標展開・ストライド（`shapes` バッファ）を一切
    /// 使わないため、[`Self::gather`]／[`Self::scatter`] が行う
    /// `GS_MAX_RANK`／[`validate_shapes_fit_u32`] 検査は不要
    /// （`shaders/gather_scatter.metal::one_hot_f32` 参照）。
    fn one_hot(
        &self,
        index: &Tensor<i32>,
        num_classes: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            one_hot_out_shape(index.shape(), num_classes).map_err(BackendError::ShapeMismatch)?;
        let index_shape = index.shape().to_vec();

        let index_owned = index.contiguous();
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("one_hot: index not contiguous".into())
        })?;

        validate_index_range(index_slice, index_shape.len(), num_classes)
            .map_err(BackendError::ShapeMismatch)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let gs = context_cache::cached_gather_scatter(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = gs
            .run_one_hot_f32(&ctx, index_slice, &index_shape, num_classes)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::unique` の Metal 実装（イシュー #1734）。
    /// `x.contiguous()` で稠密化してから `unique.rs::MetalUnique::
    /// run_unique_f32`（ビットニックソート方式）へ委譲する。契約
    /// （totalOrder ソート・`==` による重複判定）は
    /// `fandhe_ai_tensor_core::BackendOps::unique` doc を正とする。
    ///
    /// `padded`（次の 2 のべき乗）がカーネル引数の範囲を超える場合は `Self::gather`／`scatter` の `GS_MAX_RANK`
    /// 超過と同じ設計判断で `BackendError::Unsupported` を返す（呼び出し元 `Var::unique` のホストフォールバックへ
    /// 委ねる。入力形状の不正〈`ShapeMismatch`〉とバックエンド固有上限〈`Unsupported`〉を区別する）。
    fn unique(&self, x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        // `x.numel()`（内部で無検査の `.iter().product()` を使い `overflow-checks` 有効ビルドで panic しうる）を
        // 呼ぶ前に要素数積のオーバーフローを検査する（`gather`／`scatter` が使う
        // `gather_scatter_model::checked_numel` を再利用）。
        crate::gather_scatter_model::checked_numel(x.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let n = x.numel();
        if n >= 2
            && let Err(e) = crate::unique_model::checked_padded_len(n)
        {
            return Err(BackendError::Unsupported(e.to_string()));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("unique: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let u = context_cache::cached_unique(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = u
            .run_unique_f32(&ctx, x_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let m = out.len();
        Tensor::new(out, &[m]).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::cumsum` の Metal 実装（イシュー #1740）。数値契約
    /// （lane ごとの binary64 ソフトウェアエミュレーションアキュムレータ
    /// 逐次計算・CPU 参照実装と bit 完全一致）は `shaders/scan.metal`
    /// 冒頭コメント・`fandhe_ai_tensor_core::BackendOps::cumsum` doc が
    /// 正。`dim` を [`reduce_out_shape`] で再検査してから `x.numel()`（内部で無検査の `.iter().product()` を使い
    /// `overflow-checks` 有効ビルドで panic しうる）を呼ぶ前に要素数積のオーバーフローを検査する
    /// （`unique` と同じ `gather_scatter_model::checked_numel` 適用方針）。
    fn cumsum(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        self.run_scan(x, dim, ScanOpKind::Sum)
    }

    /// `BackendOps::cumprod` の Metal 実装（イシュー #1740）。[`Self::
    /// cumsum`] と同じ検査・委譲構造だが `MetalScan::run_cumprod_f32`
    /// を起動する。
    fn cumprod(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        self.run_scan(x, dim, ScanOpKind::Prod)
    }

    /// `BackendOps::sort` の Metal 実装（イシュー #1741）。
    /// `x.contiguous()` で稠密化してから `sort.rs::MetalSort::
    /// run_sort_f32`（64bit 合成キー・ビットニックソート方式。
    /// `crate::sort_model` モジュール doc 参照）へ委譲する。契約
    /// （安定ソート相当の順序契約・NaN／±0 正規化・決定性）は
    /// `fandhe_ai_tensor_core::BackendOps::sort` doc を正とする。
    ///
    /// 合成キー配列長がカーネル引数の範囲（`i32::MAX` 相当）を超える
    /// 場合は `Self::unique` の `padded` 超過と同じ設計判断で
    /// `BackendError::Unsupported` を返し、呼び出し元 `Var::sort` の
    /// ホストフォールバックへ委ねる。
    fn sort(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        descending: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape = sort_out_shape(input.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            return Ok((
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
            ));
        }
        // `x.numel()`（無検査の `.iter().product()`）を呼ぶ前に要素数積のオーバーフローを検査する
        // （`Self::unique` と同一パターン）。
        crate::gather_scatter_model::checked_numel(input.shape())
            .map_err(BackendError::ShapeMismatch)?;
        // `sort.rs::MetalSort::run_sort_f32` 内部の `plan_sort` 検証を
        // `dispatch_sync` に入る前に先出しし、失敗理由（形状不正／
        // バックエンド固有上限超過）を区別してから写像する（`map_sort_error`
        // 参照。CUDA 側 `ops.rs::map_sort_error` と同型の判断）。
        crate::sort_model::plan_sort(input.shape(), dim).map_err(map_sort_prepare_error)?;
        let dim_size = input.shape()[dim];

        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("sort: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let s = context_cache::cached_sort(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (values, index) = s
            .run_sort_f32(&ctx, input_slice, input.shape(), dim, descending, dim_size)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(index, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// `BackendOps::topk` の Metal 実装（イシュー #1741）。`Self::sort`
    /// と同一の `sort.rs::MetalSort::run_sort_f32` へ `out_len = k`・
    /// `descending = largest` として委譲する（`largest=false` の
    /// upside-down 契約は `fandhe_ai_tensor_core::BackendOps::topk` doc
    /// を正とする）。
    fn topk(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        k: usize,
        largest: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape =
            topk_out_shape(input.shape(), dim, k).map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            return Ok((
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
            ));
        }
        crate::gather_scatter_model::checked_numel(input.shape())
            .map_err(BackendError::ShapeMismatch)?;
        crate::sort_model::plan_sort(input.shape(), dim).map_err(map_sort_prepare_error)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("topk: input not contiguous".into()))?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let s = context_cache::cached_sort(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (values, index) = s
            .run_sort_f32(&ctx, input_slice, input.shape(), dim, largest, k)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(index, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss`] の Metal 実装
    /// （イシュー #1045）。`Self::sum`／`Self::max`（汎用 reduction）とは
    /// 独立した専用融合カーネル（`crate::mse::MetalMse`）へのディスパッチ
    /// （`backend_ops.rs::BackendOps::mse_loss` doc の設計判断参照）。
    /// `reduction` に応じた `factor`（`Mean` は `1.0/n`、`Sum` は `1.0`）は
    /// ここで計算してカーネルへ渡す。未知 `MseReduction` variant は
    /// `backend-cpu`／`backend-cuda` と同じく `Unsupported` として拒否
    /// する。
    fn mse_loss(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_owned = pred.contiguous();
        let target_owned = target.contiguous();
        let pred_slice = pred_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("mse_loss: pred not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("mse_loss: target not contiguous".into())
        })?;
        let numel = pred_slice.len();
        let factor = mse_factor(reduction, numel)?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mse = context_cache::cached_mse(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let value = mse
            .run_mse_loss_f32(&ctx, pred_slice, target_slice, factor)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss_backward`] の Metal
    /// 実装（イシュー #1045）。`dTarget = −dPred` は呼び出し元
    /// （`fandhe_ai_autodiff::grad::vjp`）がホスト側で符号反転して得る
    /// 契約のため、本メソッドは `dPred` のみを計算して返す
    /// （`backend_ops.rs::BackendOps::mse_loss_backward` doc 参照）。
    fn mse_loss_backward(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_owned = pred.contiguous();
        let target_owned = target.contiguous();
        let pred_slice = pred_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("mse_loss_backward: pred not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("mse_loss_backward: target not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mse = context_cache::cached_mse(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = mse
            .run_mse_backward_f32(&ctx, pred_slice, target_slice, scale)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss`] の Metal 実装
    /// （イシュー #1739）。[`Self::mse_loss`] と同じ構成（専用融合カーネル
    /// `crate::huber::MetalHuber` へのディスパッチ・`factor` 計算・未知
    /// `MseReduction` variant の `Unsupported` 拒否）。
    fn huber_loss(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: HuberKind,
        delta: f32,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_owned = pred.contiguous();
        let target_owned = target.contiguous();
        let pred_slice = pred_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("huber_loss: pred not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("huber_loss: target not contiguous".into())
        })?;
        let numel = pred_slice.len();
        let factor = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    1.0
                } else {
                    1.0 / numel as f32
                }
            }
            MseReduction::Sum => 1.0,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "huber_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let huber = context_cache::cached_huber(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let value = huber
            .run_huber_loss_f32(&ctx, pred_slice, target_slice, kind, delta, factor)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss_backward`] の Metal
    /// 実装（イシュー #1739）。`dTarget = −dPred` は呼び出し元
    /// （`fandhe_ai_autodiff::grad::vjp`）がホスト側で符号反転して得る
    /// 契約のため、本メソッドは `dPred` のみを計算して返す
    /// （`backend_ops.rs::BackendOps::huber_loss_backward` doc 参照。
    /// [`Self::mse_loss_backward`] と同型）。
    fn huber_loss_backward(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: HuberKind,
        delta: f32,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_owned = pred.contiguous();
        let target_owned = target.contiguous();
        let pred_slice = pred_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("huber_loss_backward: pred not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("huber_loss_backward: target not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let huber = context_cache::cached_huber(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = huber
            .run_huber_backward_f32(&ctx, pred_slice, target_slice, kind, delta, scale)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss`] の Metal 実装
    /// （イシュー #1737。`mse_loss` と同型の委譲構成）。
    fn bce_loss(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: BceKind,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_owned = input.contiguous();
        let target_owned = target.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("bce_loss: input not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("bce_loss: target not contiguous".into())
        })?;
        let numel = input_slice.len();
        let factor = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    1.0
                } else {
                    1.0 / numel as f32
                }
            }
            MseReduction::Sum => 1.0,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "bce_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let bce = context_cache::cached_bce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let value = bce
            .run_bce_loss_f32(&ctx, input_slice, target_slice, kind, factor)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss_backward`] の Metal
    /// 実装（イシュー #1737）。`dTarget` は呼び出し元
    /// （`fandhe_ai_autodiff::grad::vjp`）がホスト側の逐次 map で計算
    /// する契約のため、本メソッドは `dInput` のみを計算して返す
    /// （`backend_ops.rs::BackendOps::bce_loss_backward` doc 参照）。
    fn bce_loss_backward(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: BceKind,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_owned = input.contiguous();
        let target_owned = target.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("bce_loss_backward: input not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("bce_loss_backward: target not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let bce = context_cache::cached_bce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = bce
            .run_bce_backward_f32(&ctx, input_slice, target_slice, kind, scale)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss`] の Metal 実装
    /// （イシュー #1738。`mse_loss` と同型の委譲構成）。
    fn nll_loss(
        &self,
        input: &Tensor<f32>,
        targets: &Tensor<i32>,
        class_dim: usize,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        let shape = input.shape();
        if class_dim >= shape.len() {
            return Err(BackendError::ShapeMismatch(ShapeError::AxisOutOfRange {
                axis: class_dim,
                rank: shape.len(),
            }));
        }
        let layout = crate::nll::NllLayout {
            outer: checked_shape_numel(&shape[..class_dim]).map_err(BackendError::ShapeMismatch)?,
            num_classes: shape[class_dim],
            inner: checked_shape_numel(&shape[class_dim + 1..])
                .map_err(BackendError::ShapeMismatch)?,
        };
        let input_owned = input.contiguous();
        let targets_owned = targets.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("nll_loss: input not contiguous".into())
        })?;
        let targets_slice = targets_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("nll_loss: targets not contiguous".into())
        })?;
        let n = layout
            .outer
            .checked_mul(layout.inner)
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        let factor = match reduction {
            MseReduction::Mean => {
                if n == 0 {
                    1.0
                } else {
                    1.0 / n as f32
                }
            }
            MseReduction::Sum => 1.0,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "nll_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let nll = context_cache::cached_nll(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let value = nll
            .run_nll_loss_f32(&ctx, input_slice, targets_slice, layout, factor)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss_backward`] の Metal
    /// 実装（イシュー #1738）。`targets` は非追跡のため `dInput` のみを
    /// 返す契約（`backend_ops.rs::BackendOps::nll_loss_backward` doc
    /// 参照）。
    fn nll_loss_backward(
        &self,
        input_shape: &[usize],
        targets: &Tensor<i32>,
        class_dim: usize,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        if class_dim >= input_shape.len() {
            return Err(BackendError::ShapeMismatch(ShapeError::AxisOutOfRange {
                axis: class_dim,
                rank: input_shape.len(),
            }));
        }
        let layout = crate::nll::NllLayout {
            outer: checked_shape_numel(&input_shape[..class_dim])
                .map_err(BackendError::ShapeMismatch)?,
            num_classes: input_shape[class_dim],
            inner: checked_shape_numel(&input_shape[class_dim + 1..])
                .map_err(BackendError::ShapeMismatch)?,
        };
        let targets_owned = targets.contiguous();
        let targets_slice = targets_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("nll_loss_backward: targets not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let nll = context_cache::cached_nll(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = nll
            .run_nll_backward_f32(&ctx, targets_slice, layout, scale)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, input_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss`] の Metal 実装
    /// （イシュー #1738。`mse_loss` と同型の委譲構成）。
    fn kl_div_loss(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: KlDivTarget,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_owned = input.contiguous();
        let target_owned = target.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("kl_div_loss: input not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("kl_div_loss: target not contiguous".into())
        })?;
        let numel = input_slice.len();
        let factor = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    1.0
                } else {
                    1.0 / numel as f32
                }
            }
            MseReduction::Sum => 1.0,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "kl_div_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let kl_div = context_cache::cached_kl_div(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let value = kl_div
            .run_kl_div_loss_f32(&ctx, input_slice, target_slice, kind, factor)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss_backward`] の
    /// Metal 実装（イシュー #1738）。`dTarget` は呼び出し元
    /// （`fandhe_ai_autodiff::grad::vjp`）がホスト側の逐次 map で計算
    /// する契約のため、本メソッドは `dInput` のみを計算して返す
    /// （`backend_ops.rs::BackendOps::kl_div_loss_backward` doc 参照）。
    fn kl_div_loss_backward(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: KlDivTarget,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_owned = input.contiguous();
        let target_owned = target.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("kl_div_loss_backward: input not contiguous".into())
        })?;
        let target_slice = target_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("kl_div_loss_backward: target not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let kl_div = context_cache::cached_kl_div(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = kl_div
            .run_kl_div_backward_f32(&ctx, input_slice, target_slice, kind, scale)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::rmsnorm`] の Metal 実装
    /// （イシュー #1596）。既存の [`Self::run_fused`] 経由（`match_
    /// rmsnorm_plan` の canonical プラン一致限定・`mean` 化なし・`eps`
    /// なし・`weight` なし）とは別の独立エントリで、[`row_norm_layout`]
    /// で `(rows, hidden)` を導出してから [`crate::rmsnorm::MetalRmsNorm::
    /// run_rmsnorm_f32`]（`mean` 化・`eps`・任意 `weight` を含む標準
    /// RMSNorm）を直接呼ぶ（`run_fused_rmsnorm` と同じ
    /// `context_cache::cached_rmsnorm` キャッシュを再利用する）。
    fn rmsnorm(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("rmsnorm: input not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("rmsnorm: weight not contiguous".into())
            })?),
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rmsnorm = context_cache::cached_rmsnorm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = rmsnorm
            .run_rmsnorm_f32(&ctx, x_slice, w_slice, eps, rows, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::layer_norm`] の Metal 実装
    /// （イシュー #1596）。[`Self::rmsnorm`] と同じ `row_norm_layout`
    /// 導出だが、`run_fused`（canonical 融合プラン一致経路）への
    /// LayerNorm 一致経路は追加しない——LayerNorm は本エントリ経由でのみ
    /// 到達する（`docs/norm-ops-design.md`）。新設カーネル
    /// [`crate::layer_norm::MetalLayerNorm::run_layer_norm_f32`]・
    /// `context_cache::cached_layer_norm` を使う。
    fn layer_norm(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        bias: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("layer_norm: input not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("layer_norm: weight not contiguous".into())
            })?),
            None => None,
        };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(b.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("layer_norm: bias not contiguous".into())
            })?),
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let layer_norm = context_cache::cached_layer_norm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = layer_norm
            .run_layer_norm_f32(&ctx, x_slice, w_slice, b_slice, eps, rows, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::rmsnorm_backward`] の Metal
    /// 実装（イシュー #1953・親 #1947。CUDA 側 #1950 と同じ
    /// recompute-in-backward 方式）。`x`／`weight`／`dy` は
    /// `.contiguous()` してから起動する（forward `rmsnorm` と同じ理由:
    /// `grad::vjp` は `Unsupported` 以外を伝播するため、ホスト経路が
    /// 受理していた非連続レイアウトを拒否すると学習が退行する）。
    /// `MetalError::InvalidRowKernelShape`（`hidden` の `2^24` 上限・
    /// `i32::MAX` 上限超過等の起動前検査失敗）のみ `Unsupported` へ写像
    /// してホスト参照実装〈`grad::rmsnorm_vjp_rows`〉へフォールバック
    /// させ、それ以外（実際のカーネル起動失敗）は伝播する
    /// （`.claude/rules/security.md` A08 の判定迂回経路を作らない方針）。
    fn rmsnorm_backward(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        dy: &Tensor<f32>,
        eps: f32,
    ) -> Result<(Tensor<f32>, Option<Tensor<f32>>), BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        if dy.shape() != x.shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: dy.shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("rmsnorm_backward: input not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("rmsnorm_backward: weight not contiguous".into())
            })?),
            None => None,
        };
        let dy_owned = dy.contiguous();
        let dy_slice = dy_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("rmsnorm_backward: dy not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let norm_backward = context_cache::cached_norm_backward(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (dx, dw) = norm_backward
            .run_rmsnorm_backward_f32(&ctx, x_slice, w_slice, dy_slice, eps, rows, hidden)
            .map_err(map_norm_backward_error)?;
        let dx_t = Tensor::new(dx, x.shape()).map_err(BackendError::ShapeMismatch)?;
        let dw_t = dw
            .map(|dw| Tensor::new(dw, &[hidden]).map_err(BackendError::ShapeMismatch))
            .transpose()?;
        Ok((dx_t, dw_t))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::layer_norm_backward`] の
    /// Metal 実装（イシュー #1953・親 #1947）。[`Self::rmsnorm_backward`]
    /// と同じ入力契約・フォールバック規律。
    fn layer_norm_backward(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        has_bias: bool,
        dy: &Tensor<f32>,
        eps: f32,
    ) -> Result<LayerNormBackwardOutput, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        if dy.shape() != x.shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: dy.shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("layer_norm_backward: input not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed(
                    "layer_norm_backward: weight not contiguous".into(),
                )
            })?),
            None => None,
        };
        let dy_owned = dy.contiguous();
        let dy_slice = dy_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("layer_norm_backward: dy not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let norm_backward = context_cache::cached_norm_backward(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (dx, dw, db) = norm_backward
            .run_layer_norm_backward_f32(
                &ctx, x_slice, w_slice, has_bias, dy_slice, eps, rows, hidden,
            )
            .map_err(map_norm_backward_error)?;
        let dx_t = Tensor::new(dx, x.shape()).map_err(BackendError::ShapeMismatch)?;
        let dw_t = dw
            .map(|dw| Tensor::new(dw, &[hidden]).map_err(BackendError::ShapeMismatch))
            .transpose()?;
        let db_t = db
            .map(|db| Tensor::new(db, &[hidden]).map_err(BackendError::ShapeMismatch))
            .transpose()?;
        Ok((dx_t, dw_t, db_t))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_train`] の Metal
    /// 実装（イシュー #1736・親 #1608）。チャネル軸・レイアウト契約の
    /// 導出は `batch_norm_layout`（`row_norm_layout` の BatchNorm 版。
    /// チャネル軸は常に dim 1）。新設カーネル `crate::batch_norm::
    /// MetalBatchNorm::run_batch_norm_train_f32`・`context_cache::
    /// cached_batch_norm` を使う（`docs/batch-norm-ops-design.md`
    /// §3.1「Metal（1 simdgroup = 1 channel）が再現すべき契約」）。
    fn batch_norm_train(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        bias: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<BatchNormTrainOutput, BackendError> {
        let (n, c, spatial) = batch_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("batch_norm_train: input not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("batch_norm_train: weight not contiguous".into())
            })?),
            None => None,
        };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(b.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("batch_norm_train: bias not contiguous".into())
            })?),
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let batch_norm = context_cache::cached_batch_norm(&ctx).map_err(map_batch_norm_error)?;
        let raw = batch_norm
            .run_batch_norm_train_f32(&ctx, x_slice, w_slice, b_slice, eps, n, c, spatial)
            .map_err(map_batch_norm_error)?;
        Ok(BatchNormTrainOutput {
            output: Tensor::new(raw.out, x.shape()).map_err(BackendError::ShapeMismatch)?,
            batch_mean: Tensor::new(raw.mean, &[c]).map_err(BackendError::ShapeMismatch)?,
            batch_var: Tensor::new(raw.var, &[c]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_infer`] の Metal
    /// 実装（イシュー #1736・親 #1608）。[`Self::batch_norm_train`] と
    /// 同じ shape 契約だが、`mean`／`var`（呼び出し元が保持する
    /// running stats）をバッチから計算し直さずそのまま使う。
    fn batch_norm_infer(
        &self,
        x: &Tensor<f32>,
        mean: &Tensor<f32>,
        var: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        bias: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let (n, c, spatial) = batch_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("batch_norm_infer: input not contiguous".into())
        })?;
        let mean_owned = mean.contiguous();
        let mean_slice = mean_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("batch_norm_infer: mean not contiguous".into())
        })?;
        let var_owned = var.contiguous();
        let var_slice = var_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("batch_norm_infer: var not contiguous".into())
        })?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("batch_norm_infer: weight not contiguous".into())
            })?),
            None => None,
        };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(b.as_slice().ok_or_else(|| {
                BackendError::KernelLaunchFailed("batch_norm_infer: bias not contiguous".into())
            })?),
            None => None,
        };

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let batch_norm = context_cache::cached_batch_norm(&ctx).map_err(map_batch_norm_error)?;
        let out = batch_norm
            .run_batch_norm_infer_f32(
                &ctx, x_slice, mean_slice, var_slice, w_slice, b_slice, eps, n, c, spatial,
            )
            .map_err(map_batch_norm_error)?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::max_pool2d` の Metal 実装。[`pool2d_out_shape`] で `input.shape()`／`params` を再検査し、
    /// `pooling_model::check_max_index_range`（非公開）で `H·W <= i32::MAX`（索引は `i32`）を検査してから
    /// `pooling::MetalPooling::run_max_pool2d_f32` へ委譲する（`im2col` と同じ二重検査方針）。
    /// `.contiguous()` 前の `checked_bytes_for` も `im2col`／`interpolate` と同型で適用し、非空入力の要素数積が
    /// `isize::MAX` バイト相当を超える場合の capacity overflow panic を防ぐ。索引テンソルの dtype は `i32` 固定
    /// （`crate::pooling::MetalPooling::run_max_pool2d_f32` doc 参照）。
    ///
    /// 索引範囲検査は出力が空（`out_shape.contains(&0)`）かどうかの早期 return より前に `input` の `H`／`W` を
    /// 直接見て行う（`N=0` でも `H·W` が `i32::MAX` 超なら拒否する契約を CPU・CUDA・tape 経路と揃える）。
    /// `derive_pool_dims` の `plane_in` 検査は残り多層防御となる（`check_max_index_range` doc 参照）。
    fn max_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let in_shape_for_index_check = input.shape();
        crate::pooling_model::check_max_index_range(
            in_shape_for_index_check.get(2).copied().unwrap_or(0),
            in_shape_for_index_check.get(3).copied().unwrap_or(0),
        )
        .map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            return Ok((
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
            ));
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("max_pool2d: input not contiguous".into())
        })?;

        let [kh, kw] = params.kernel_size();
        let [sh, sw] = params.stride();
        let [ph, pw] = params.padding();
        let [dh, dw] = params.dilation();

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let pooling = context_cache::cached_pooling(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (values, indices) = pooling
            .run_max_pool2d_f32(
                &ctx,
                input_slice,
                input.shape(),
                (kh, kw),
                (sh, sw),
                (ph, pw),
                (dh, dw),
            )
            .map_err(map_pooling_error)?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(indices, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// `BackendOps::avg_pool2d` の Metal 実装（イシュー #1730・
    /// 追従イシュー）。[`pool2d_out_shape`] で `input.shape()`／
    /// `params` を再検査してから `pooling::MetalPooling::
    /// run_avg_pool2d_f32` へ委譲する（`.contiguous()` 前の
    /// `checked_bytes_for` は [`Self::max_pool2d`] と同じ理由）。
    fn avg_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
        count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("avg_pool2d: input not contiguous".into())
        })?;

        let [kh, kw] = params.kernel_size();
        let [sh, sw] = params.stride();
        let [ph, pw] = params.padding();
        let [dh, dw] = params.dilation();

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let pooling = context_cache::cached_pooling(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let values = pooling
            .run_avg_pool2d_f32(
                &ctx,
                input_slice,
                input.shape(),
                (kh, kw),
                (sh, sw),
                (ph, pw),
                (dh, dw),
                count_include_pad,
            )
            .map_err(map_pooling_error)?;
        Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::adaptive_avg_pool2d` の Metal 実装（イシュー
    /// #1730・追従イシュー）。[`adaptive_pool2d_out_shape`] で
    /// `input.shape()`／`output_size` を再検査してから `pooling::
    /// MetalPooling::run_adaptive_avg_pool2d_f32` へ委譲する
    /// （`.contiguous()` 前の `checked_bytes_for` は [`Self::
    /// max_pool2d`] と同じ理由）。
    fn adaptive_avg_pool2d(
        &self,
        input: &Tensor<f32>,
        output_size: [usize; 2],
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = adaptive_pool2d_out_shape(input.shape(), output_size)
            .map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("adaptive_avg_pool2d: input not contiguous".into())
        })?;
        let [oh, ow] = output_size;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let pooling = context_cache::cached_pooling(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let values = pooling
            .run_adaptive_avg_pool2d_f32(&ctx, input_slice, input.shape(), (oh, ow))
            .map_err(map_pooling_error)?;
        Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_pointwise`] の Metal
    /// 実装（イシュー #1647）。`hidden` は `c_prev` の列数から導出する。
    fn lstm_pointwise(
        &self,
        pre: &Tensor<f32>,
        c_prev: &Tensor<f32>,
    ) -> Result<LstmPointwiseOutput, BackendError> {
        require_rank2_cell(c_prev.shape())?;
        let hidden = c_prev.shape()[1];
        let b_dim = c_prev.shape()[0];
        let gate_width = checked_gate_width(4, hidden)?;
        require_same_shape(pre.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        let pre_owned = pre.contiguous();
        let c_prev_owned = c_prev.contiguous();
        let pre_slice = pre_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_pointwise: pre not contiguous".into())
        })?;
        let c_prev_slice = c_prev_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_pointwise: c_prev not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rnn = context_cache::cached_rnn_cell(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (gates, c, h) = rnn
            .run_lstm_pointwise_f32(&ctx, pre_slice, c_prev_slice, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok(LstmPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            c: Tensor::new(c, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_hidden_backward`] の
    /// Metal 実装（イシュー #1647）。
    fn lstm_hidden_backward(
        &self,
        c: &Tensor<f32>,
        gate_o: &Tensor<f32>,
        dh: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        require_rank2_cell(c.shape())?;
        require_same_shape(gate_o.shape(), c.shape()).map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dh.shape(), c.shape()).map_err(BackendError::ShapeMismatch)?;
        let shape = c.shape().to_vec();
        let c_owned = c.contiguous();
        let gate_o_owned = gate_o.contiguous();
        let dh_owned = dh.contiguous();
        let c_slice = c_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_hidden_backward: c not contiguous".into())
        })?;
        let gate_o_slice = gate_o_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_hidden_backward: gate_o not contiguous".into())
        })?;
        let dh_slice = dh_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_hidden_backward: dh not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rnn = context_cache::cached_rnn_cell(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (d_pre_o, dc) = rnn
            .run_lstm_hidden_backward_f32(&ctx, c_slice, gate_o_slice, dh_slice)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok((
            Tensor::new(d_pre_o, &shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc, &shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_cell_backward`] の
    /// Metal 実装（イシュー #1647）。`hidden` は `c_prev` の列数から
    /// 導出する。
    fn lstm_cell_backward(
        &self,
        gates_ifg: &Tensor<f32>,
        c_prev: &Tensor<f32>,
        dc: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        require_rank2_cell(c_prev.shape())?;
        let hidden = c_prev.shape()[1];
        let b_dim = c_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(gates_ifg.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dc.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        let gates_owned = gates_ifg.contiguous();
        let c_prev_owned = c_prev.contiguous();
        let dc_owned = dc.contiguous();
        let gates_slice = gates_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_cell_backward: gates_ifg not contiguous".into())
        })?;
        let c_prev_slice = c_prev_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_cell_backward: c_prev not contiguous".into())
        })?;
        let dc_slice = dc_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("lstm_cell_backward: dc not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rnn = context_cache::cached_rnn_cell(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (d_pre_ifg, dc_prev) = rnn
            .run_lstm_cell_backward_f32(&ctx, gates_slice, c_prev_slice, dc_slice, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok((
            Tensor::new(d_pre_ifg, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc_prev, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_pointwise`] の Metal
    /// 実装（イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
    fn gru_pointwise(
        &self,
        pre_i: &Tensor<f32>,
        pre_h: &Tensor<f32>,
        h_prev: &Tensor<f32>,
    ) -> Result<GruPointwiseOutput, BackendError> {
        require_rank2_cell(h_prev.shape())?;
        let hidden = h_prev.shape()[1];
        let b_dim = h_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(pre_i.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(pre_h.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        let pre_i_owned = pre_i.contiguous();
        let pre_h_owned = pre_h.contiguous();
        let h_prev_owned = h_prev.contiguous();
        let pre_i_slice = pre_i_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_pointwise: pre_i not contiguous".into())
        })?;
        let pre_h_slice = pre_h_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_pointwise: pre_h not contiguous".into())
        })?;
        let h_prev_slice = h_prev_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_pointwise: h_prev not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rnn = context_cache::cached_rnn_cell(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (gates, q, h) = rnn
            .run_gru_pointwise_f32(&ctx, pre_i_slice, pre_h_slice, h_prev_slice, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok(GruPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            q: Tensor::new(q, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_backward`] の Metal
    /// 実装（イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
    fn gru_backward(
        &self,
        gates_rzn: &Tensor<f32>,
        q: &Tensor<f32>,
        h_prev: &Tensor<f32>,
        dh: &Tensor<f32>,
    ) -> Result<GruBackwardOutput, BackendError> {
        require_rank2_cell(h_prev.shape())?;
        let hidden = h_prev.shape()[1];
        let b_dim = h_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(gates_rzn.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(q.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dh.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        let gates_owned = gates_rzn.contiguous();
        let q_owned = q.contiguous();
        let h_prev_owned = h_prev.contiguous();
        let dh_owned = dh.contiguous();
        let gates_slice = gates_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_backward: gates_rzn not contiguous".into())
        })?;
        let q_slice = q_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_backward: q not contiguous".into())
        })?;
        let h_prev_slice = h_prev_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_backward: h_prev not contiguous".into())
        })?;
        let dh_slice = dh_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gru_backward: dh not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rnn = context_cache::cached_rnn_cell(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let (d_pre_i, d_pre_h, dh_prev_direct) = rnn
            .run_gru_backward_f32(&ctx, gates_slice, q_slice, h_prev_slice, dh_slice, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok((
            Tensor::new(d_pre_i, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(d_pre_h, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dh_prev_direct, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::softmax`] の Metal 実装
    /// （イシュー #1594）。[`row_softmax_layout`] が非最終軸を `Ok(None)`
    /// として区別する契約に従い、その場合はデフォルトの
    /// `Unsupported`（`Var::softmax` がホスト参照実装へフォールバック
    /// する合図）と同じ挙動を返す。最終軸の場合は `run_fused_softmax`
    /// （下記。`run_fused` の softmax 一致経路）と同じ
    /// `context_cache::cached_softmax` キャッシュ・`MetalSoftmax::
    /// run_softmax_f32` を直接呼ぶ（融合プランを経由しない独立入口）。
    fn softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "softmax: Metal 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）".into(),
            ));
        };

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("softmax: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let softmax = context_cache::cached_softmax(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = softmax
            .run_softmax_f32(&ctx, x_slice, rows, cols)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::log_softmax`] の Metal 実装
    /// （イシュー #2155）。`Self::softmax` と同型の段取り
    /// （[`row_softmax_layout`] が非最終軸を `Ok(None)` として区別する
    /// 契約に従い、その場合はデフォルトの `Unsupported`〈`Var::
    /// log_softmax` がホスト参照実装 `eval::log_softmax_along` へ
    /// フォールバックする合図〉を返す）だが、`context_cache::
    /// cached_softmax`・`MetalSoftmax::run_log_softmax_f32`
    /// （`softmax.rs::MetalSoftmax::run_row_kernel_f32` 共通 helper
    /// 経由）を呼ぶ点のみが異なる。数値契約は `softmax.rs::
    /// MetalSoftmax::run_log_softmax_f32` doc・`shaders/softmax.metal`
    /// 「log_softmax（イシュー #2155）」節参照（REQ-2 統一複合判定。
    /// CPU 参照実装との bit 一致は主張しない）。
    fn log_softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "log_softmax: Metal 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）"
                    .into(),
            ));
        };

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("log_softmax: input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let softmax = context_cache::cached_softmax(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = softmax
            .run_log_softmax_f32(&ctx, x_slice, rows, cols)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::run_fused`] のデフォルト実装（`Unsupported` fail-safe）を、
    /// canonical RMSNorm／softmax 融合プラン検出時のみ融合カーネル（[`crate::rmsnorm::MetalRmsNorm`]／
    /// [`crate::softmax::MetalSoftmax`]）へルーティングする。CUDA 側 `CudaBackendOps::run_fused` の
    /// fail-closed 検証列を踏襲する:
    ///
    /// 1. `row_kernel::match_rmsnorm_plan`（6 op 列・leaf 1 個・`axis: None` のみ受理）→ 一致時 `MetalRmsNorm`
    /// 2. `row_kernel::match_softmax_plan`（8 op 列・leaf 1 個・`axis` が最終次元または `None` のみ受理）
    ///    → 一致時 `MetalSoftmax`
    /// 3. どちらにも一致しないプランは `Unsupported` を返し per-op フォールバックへ委ねる
    ///    （allowlist 拒否・迂回経路を作らない。`.claude/rules/security.md` A08）
    /// 4. 一致後も `plan.dtype() == DType::F32`・leaf 個数 = 1・`leaf.shape() == plan.output_shape()` を
    ///    明示検証する（CUDA 側と同等の起動前検証）
    ///
    /// softmax の run_fused 配線は CUDA に先行するが、プラン形状は `tensor-core` の融合 IR のテストで固定済みのため
    /// 乖離リスクは低い（`row_kernel.rs` モジュール冒頭コメント・`softmax.rs` doc「CUDA との parity 状況」参照）。
    fn run_fused(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
    ) -> Result<Tensor<f32>, BackendError> {
        if let Some(hidden) = row_kernel::match_rmsnorm_plan(plan) {
            return self.run_fused_rmsnorm(plan, leaves, hidden);
        }
        if let Some(hidden) = row_kernel::match_softmax_plan(plan) {
            return self.run_fused_softmax(plan, leaves, hidden);
        }
        // 区分 B-1（イシュー #2085）: GPU elementwise allowlist 融合。
        // ゲートは**デバイスアクセス前**に判定する（`fused_elementwise.rs`
        // モジュール冒頭「opt-in ゲート」の契約）。
        if gpu_elementwise_fusion_enabled()
            && let Some(program) = match_elementwise_plan(plan)
        {
            return self.run_fused_elementwise_allowlist(plan, leaves, program);
        }
        Err(BackendError::Unsupported(
            "MetalBackendOps::run_fused: プランが canonical RMSNorm（x * rsqrt(sum(x^2))）／\
             softmax（exp(x-max(x))/sum）・opt-in 有効時の elementwise allowlist 形状\
             （区分 B-1・#2085）のいずれの形状にも一致しないため融合カーネルへ\
             ルーティングできない（#604／#2085 スコープ。呼び出し元の per-op フォールバックに \
             委ねる）"
                .into(),
        ))
    }

    /// `relu → broadcast 加算 → 軸 max` を 1 回の往復で実行する（イシュー #4896）。
    /// 形が一致しない場合はデバイスに触れる前に `Unsupported` を返し、呼び出し元の従来経路へ戻す。
    /// 値は per-op（`relu`／`add`／`max`）と同じカーネル列のため bit 一致する
    /// （詳細は `crate::relu_add_max`）。
    fn run_fused_then_max(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        dim: Option<usize>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        let unsupported = || {
            BackendError::Unsupported(
                "MetalBackendOps::run_fused_then_max: relu→broadcast add→軸 max の形状に一致しない"
                    .into(),
            )
        };
        let shapes: Vec<&[usize]> = leaves.iter().map(|t| t.shape()).collect();
        let contiguous: Vec<bool> = leaves.iter().map(|t| t.is_contiguous()).collect();
        let program =
            crate::relu_add_max_model::match_relu_add_max(plan, &shapes, &contiguous, dim)
                .ok_or_else(unsupported)?;
        let out_shape = plan.output_shape().to_vec();
        let max_shape = reduce_out_shape(&out_shape, dim).map_err(BackendError::ShapeMismatch)?;
        checked_bytes_for::<f32>(&out_shape).map_err(BackendError::ShapeMismatch)?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let reduce = context_cache::cached_reduce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        crate::relu_add_max::run(
            &ctx,
            &ew,
            &reduce,
            &program,
            leaves[program.x_leaf],
            leaves[program.mask_leaf],
            &max_shape,
        )
    }

    fn fuses_relu_masked_fill_max(&self) -> bool {
        true
    }

    /// `relu → masked_fill → 軸 max` を 1 回の往復で実行する（イシュー #5009）。
    /// 形が対象外ならデバイスに触れる前に `Unsupported`／`ShapeMismatch` を返し、呼び出し元の従来経路へ戻す。
    /// 値は per-op と同じカーネル列のため bit 一致する（詳細は `crate::relu_masked_fill_max`）。
    fn run_relu_masked_fill_max(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
        dim: Option<usize>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        use crate::relu_masked_fill_max_model::{MatchReject, match_relu_masked_fill_max};
        let program = match_relu_masked_fill_max(x.shape(), x.is_contiguous(), mask.shape(), dim)
            .map_err(|r| match r {
            MatchReject::Unsupported(why) => BackendError::Unsupported(format!(
                "MetalBackendOps::run_relu_masked_fill_max: {why}"
            )),
            MatchReject::ShapeMismatch { lhs, rhs } => {
                BackendError::ShapeMismatch(ShapeError::ShapeMismatch { lhs, rhs })
            }
        })?;
        checked_bytes_for::<f32>(x.shape()).map_err(BackendError::ShapeMismatch)?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let ew = context_cache::cached_elementwise(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let reduce = context_cache::cached_reduce(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        crate::relu_masked_fill_max::run(&ctx, &ew, &reduce, &program, x, mask, value)
    }

    /// 形の判定は順伝播と同じ `plan_fused_forward`（装置・切り替えは `fused_pool_device_enabled`）。
    /// コンテキスト・パイプラインを得られないときは `true`（順伝播が型付きエラーで失敗を報告する）。
    fn supports_conv1d_relu_add_max_forward(
        &self,
        x_shape: &[usize],
        w_shape: &[usize],
        b_shape: Option<&[usize]>,
        mask_shape: &[usize],
        padding: usize,
    ) -> bool {
        let Ok(ctx) = context_cache::cached_context() else {
            return true;
        };
        if !fused_pool_device_enabled(&ctx) {
            return false;
        }
        let Ok(kernel) = context_cache::cached_conv_pool_fused(&ctx) else {
            return true;
        };
        kernel.supports(&ctx, x_shape, w_shape, b_shape, mask_shape, padding)
    }

    /// 融合 Op の順伝播を 1 dispatch で実行する（イシュー #5090）。逆伝播は `conv1d_relu_add_max_backward`。
    /// 不適格な形・装置・切り替えは `Unsupported`／`ShapeMismatch` で eager へ戻す。
    fn conv1d_relu_add_max_forward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        b: Option<&Tensor<f32>>,
        mask: &Tensor<f32>,
        padding: usize,
    ) -> Result<fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward, BackendError> {
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        // 融合シェーダ（simdgroup matrix 使用）のコンパイルより前に装置・切り替えを判定し、
        // 非対応装置でも `Unsupported` で eager へ戻れるようにする。
        if !fused_pool_device_enabled(&ctx) {
            return Err(BackendError::Unsupported(
                "conv1d_relu_add_max: 装置が Apple7 未満、または切り替え OFF".into(),
            ));
        }
        let kernel = context_cache::cached_conv_pool_fused(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        kernel.forward(&ctx, x, w, b, mask, padding)
    }

    /// 融合 Op の疎な逆伝播。dX・dW・db を GPU で求める（イシュー #5091・#5092）。
    /// 検査・計画は確保・コンテキスト取得より前に済ませ、不適格は `Unsupported`／`ShapeMismatch` で参照核へ戻す。
    /// GPU の確保・起動・コンパイルの失敗は `KernelLaunchFailed`（参照核へ隠さない）。
    fn conv1d_relu_add_max_backward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        arg: &Tensor<i32>,
        g: &Tensor<f32>,
        padding: usize,
        need: fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed,
    ) -> Result<fandhe_ai_tensor_core::conv_pool_ref::ConvPoolGrads, BackendError> {
        use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};
        if !crate::conv_pool_fused_backward::BACKWARD_ENABLED || !(need.dx || need.dw || need.db) {
            return Err(BackendError::Unsupported(
                "conv1d_relu_add_max_backward(metal): 切り替え OFF、または dX・dW・db の要求なし"
                    .into(),
            ));
        }
        let none = ConvPoolNeed {
            dx: false,
            dw: false,
            db: false,
        };
        sparse_backward_ref(x, w, arg, g, padding, none)?;
        let plan = crate::conv_pool_fused_backward_model::plan_fused_backward(
            x.shape(),
            w.shape(),
            padding,
        )?;
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let kernel = context_cache::cached_conv_pool_fused_backward(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let inputs = crate::conv_pool_fused_backward::FusedBackwardInputs { x, w, arg, g };
        kernel.run(&ctx, &inputs, &plan, need)
    }

    /// REQ-14 の明示解放 API（イシュー #1021）。`crate::pool::
    /// MetalAllocator::release_cached`（内部メソッド。設計文書 §3.1
    /// 「2 段構成の命名規約」・§3.6 (2) のバックエンド別フェーズ表
    /// 「Metal」列）へ委譲する。バイト数は
    /// `device_memory_pool_stats()`（`PoolStats::cached_bytes`）から
    /// 確認できるため戻り値からは捨てる（設計文書 §3.1 同節）。
    fn release_cached_device_memory(&self) -> Result<(), BackendError> {
        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        context_cache::cached_allocator(&ctx)
            .map_err(map_metal_error)?
            .release_cached()
            .map(|_bytes| ())
            .map_err(map_metal_error)
    }

    /// デバイスメモリプールの統計スナップショット（イシュー #1021）。
    /// コンテキスト・アロケータ取得自体が失敗した場合（デバイス不在等）
    /// は `None`（プールを持たない扱い。`BackendOps::
    /// device_memory_pool_stats` の既定契約と同じ fail-safe）とし、
    /// panic・`Err` の握り潰しはしない（呼び出し元が診断目的でしか
    /// 使わない値のため、デバイス不在自体は他の演算メソッド呼び出しで
    /// 既に検出できる。ここで `Result` を返す必要はないという既存
    /// trait シグネチャ〈`Option<PoolStats>`〉の制約に従う）。
    fn device_memory_pool_stats(&self) -> Option<fandhe_ai_tensor_core::PoolStats> {
        let ctx = context_cache::cached_context().ok()?;
        let allocator = context_cache::cached_allocator(&ctx).ok()?;
        Some(allocator.stats())
    }
}

impl MetalBackendOps {
    /// `a`（rank >= 2 の `[B0, …, M, K]`）の先頭次元を行次元へ畳み、
    /// `b`（`[K, N]`）との GEMM を `[B0, …, M, N]` として計算する
    /// （イシュー #1040。バッチ matmul の公開 API 化は別イシュー——
    /// `BackendOps` trait は変更せず、本メソッドは `MetalBackendOps` の
    /// inherent メソッドとして追加する）。
    ///
    /// `crate::layout::collapse_leading_dims` が `Some` を返す場合
    /// （先頭次元が連続 view として畳める場合）は `a` を
    /// `contiguous()` せずそのまま `MatrixLayout` へ変換し、
    /// `gemm::MetalGemm::dispatch_strided_bias_act_prepared` へ渡す。
    /// `None`（collapse 不能な非連続 view）の場合は `a.contiguous()`
    /// 後に `[B0*…*M, K]` へ reshape してから同じ入口へ渡す
    /// （collapse 可否に関わらず数値結果は同一——`gemm.metal` の
    /// 添字計算は「連続な行優先バッファ」という前提のみに依存する）。
    ///
    /// `bias`・activation は扱わない（`gemm_bias_act` の trait 実装が
    /// 別途担う）。
    pub fn gemm_collapsed_lhs(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if a.rank() < 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: a.rank(),
            }));
        }
        let b_shape = b.shape();
        if b_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: b_shape.len(),
            }));
        }
        let a_shape = a.shape().to_vec();
        let k = a_shape[a_shape.len() - 1];
        if b_shape[0] != k {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: a_shape.clone(),
                rhs: b_shape.to_vec(),
            }));
        }
        let n = b_shape[1];
        let batch_dims = &a_shape[..a_shape.len() - 1];
        let out_shape: Vec<usize> = batch_dims.iter().copied().chain([n]).collect();
        let m: usize = batch_dims.iter().product();

        // `m == 0`（バッチ次元のいずれかが 0）または `n == 0` の場合、出力の要素数は 0 で GPU 起動は不要
        // （`gemm_resident_lhs`／`gemm_resident_rhs` と同じ「numel == 0 は空 Tensor」の判断）。Metal context 取得前に
        // 判定し、`MetalBufferHandle::buffer == None`（空バッファ）に起因する `DeviceAllocationFailed` を回避する。
        // `k == 0`（`m`・`n` は非 0）は GEMM の数学的定義どおり結果が全 0（`gemm_resident_lhs` の同分岐と同じ）で、
        // こちらも GPU 起動を避けホスト側で直接構築する。
        if m == 0 || n == 0 {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        if k == 0 {
            return Tensor::from_shape_fill(&out_shape, |_| 0.0)
                .map_err(BackendError::ShapeMismatch);
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let mem = MetalMemory::from_shared(ctx.clone());

        // `a` を collapse 可能なら zero-copy（`as_view_slice`）、
        // 不能なら `contiguous()` 後の実際の行優先形状で NN レイアウトを
        // 構築する（`upload_operand_for_resident_gemm` と同じ
        // 「分類できなければ contiguous へフォールバック」方針だが、
        // 本メソッドは rank >= 2 の先頭次元 collapse を扱うため
        // `collapse_leading_dims` を使う専用ロジックとする）。
        let (a_dev_buf, a_layout, m) = match layout::collapse_leading_dims(a.shape(), a.strides()) {
            Some(collapsed) => {
                let slice = a.as_view_slice().ok_or_else(|| {
                    BackendError::KernelLaunchFailed(
                        "gemm_collapsed_lhs: collapse_leading_dims succeeded but \
                         as_view_slice returned None (non-negative-stride invariant violated)"
                            .into(),
                    )
                })?;
                let dev_buf = mem.upload_view(slice, a.shape()).map_err(map_metal_error)?;
                let m = collapsed.rows;
                (dev_buf, collapsed, m)
            }
            None => {
                let a_owned = a.contiguous();
                let m: usize = batch_dims.iter().product();
                let a_reshaped = a_owned
                    .reshape(&[m, k])
                    .map_err(BackendError::ShapeMismatch)?;
                let dev_buf = mem.upload(&a_reshaped)?;
                let layout = MatrixLayout {
                    rows: m,
                    cols: k,
                    ld: k,
                    transposed: false,
                };
                (dev_buf, layout, m)
            }
        };
        let a_handle = a_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_buf) = a_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_collapsed_lhs: a buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let (b_dev_buf, b_layout) = upload_operand_for_resident_gemm(&mem, b)?;
        let b_handle = b_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_buf) = b_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_collapsed_lhs: b buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle::<MetalBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_buf) = c_handle.buffer.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_collapsed_lhs: output buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let gemm = context_cache::cached_gemm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        gemm.dispatch_strided_bias_act_prepared(
            &ctx, a_buf, 0, a_layout, b_buf, 0, b_layout, None, false, c_buf, m, n, k,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;

        let c_tensor = mem.download(&c_dev_buf)?;
        c_tensor
            .reshape(&out_shape)
            .map_err(BackendError::ShapeMismatch)
    }

    /// 一致した leaf・shape・dtype を検証してから
    /// [`crate::rmsnorm::MetalRmsNorm::run_rmsnorm_f32_raw`] を `inv_n = 1.0`・`eps = 0.0`・
    /// `w = None`（`has_weight = 0`）で直接呼ぶ（プランの意味論 `x *
    /// rsqrt(sum(x^2))` に厳密一致させる。`mean` 化・`eps` 加算・`weight`
    /// 乗算を勝手に補わない。`backend-cuda::ops::CudaBackendOps::run_fused`
    /// と同じ検証順序: dtype → leaf 数 → leaf shape の順にカーネル起動前
    /// （デバイスアクセス前）で fail-closed に検証する）。
    fn run_fused_rmsnorm(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        hidden: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let x = validate_fused_leaf(plan, leaves)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("run_fused: rmsnorm input not contiguous".into())
        })?;

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let rmsnorm = context_cache::cached_rmsnorm(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = rmsnorm
            .run_rmsnorm_f32_raw(&ctx, x_slice, None, 0.0, 1.0, 1, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::run_fused_rmsnorm`] と同じ検証順序で
    /// [`crate::softmax::MetalSoftmax::run_softmax_f32`] を呼ぶ。
    ///
    /// `row_kernel::match_softmax_plan` は `axis: None`（全軸縮約。
    /// `rows = 1` 相当）だけでなく `axis` が最終次元（行方向縮約。
    /// `rows > 1` になりうる）も受理するため、[`Self::run_fused_rmsnorm`]
    /// と異なり `rows` を固定値にできない。`x_slice.len() / hidden`
    /// （`validate_fused_leaf` が `x.shape() == plan.output_shape()` を
    /// 検証済みのため `x_slice.len()` は `plan.output_shape()` の要素数積
    /// と一致する）から導出する。`hidden == 0` は
    /// `crate::softmax::MetalSoftmax::run_softmax_f32` 側の 0 要素早期 return 契約に委ね、
    /// ここでは `checked_div`（`hidden == 0` なら `rows = 0`）でゼロ除算
    /// のみを避ける。
    fn run_fused_softmax(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        hidden: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let x = validate_fused_leaf(plan, leaves)?;

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("run_fused: softmax input not contiguous".into())
        })?;
        // `checked_div` を使い `hidden == 0` を除算前に排除する（clippy
        // `manual_checked_ops`。挙動は従来の if 分岐と同一: `hidden == 0`
        // の場合は `rows = 0`、それ以外は通常の整数除算）。
        let rows = x_slice.len().checked_div(hidden).unwrap_or(0);

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let softmax = context_cache::cached_softmax(&ctx)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let out = softmax
            .run_softmax_f32(&ctx, x_slice, rows, hidden)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::run_fused`] の GPU elementwise allowlist 融合経路
    /// （区分 B-1・イシュー #2085）。`run_fused_rmsnorm`／
    /// `run_fused_softmax` と同じ起動前 fail-closed 検証パターン
    /// （dtype F32 限定・leaf 数一致・leaf shape 恒等・contiguous）を
    /// 踏襲し、実行時 MSL ソース生成
    /// （`fused_elementwise_source::generate_source`）→
    /// `context_cache::cached_fused_elementwise_pipeline` によるキャッシュ
    /// 済みコンパイル → `elementwise::run_fused_nary`（ディスパッチ）
    /// の順で実行する。CUDA 側 `CudaBackendOps::
    /// run_fused_elementwise_allowlist` と同型の構成（`compile_program`
    /// 相当の処理は本メソッド内にインライン化。`fused_elementwise.rs`
    /// モジュール冒頭「役割分担」コメント参照）。
    fn run_fused_elementwise_allowlist(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        program: ElementwiseProgram,
    ) -> Result<Tensor<f32>, BackendError> {
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "MetalBackendOps::run_fused: unsupported dtype {:?} (GPU elementwise allowlist \
                 fusion kernel supports F32 only)",
                plan.dtype()
            )));
        }
        if leaves.len() != program.leaf_count {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: program.leaf_count,
                    actual: leaves.len(),
                },
            ));
        }
        let output_shape = plan.output_shape();
        let mut leaf_slices: Vec<Tensor<f32>> = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            if leaf.shape() != output_shape {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: output_shape.to_vec(),
                    rhs: leaf.shape().to_vec(),
                }));
            }
            // `leaf.contiguous()` は非連続 Tensor（broadcast 由来等）に対し内部で `Vec::with_capacity(numel)` を確保する。
            // numel が usize に収まっても必要バイト数が isize::MAX を超えると capacity overflow で panic しうる
            // （本番経路 panic 禁止規約違反）ため、`contiguous()` 呼び出し前に `checked_bytes_for::<f32>` で
            // 確保可能性を検証する（CUDA 側 `CudaBackendOps::run_fused_elementwise_allowlist` と同型）。
            checked_bytes_for::<f32>(leaf.shape()).map_err(BackendError::ShapeMismatch)?;
            leaf_slices.push(leaf.contiguous());
        }
        let mut slices: Vec<&[f32]> = Vec::with_capacity(leaf_slices.len());
        for (i, owned) in leaf_slices.iter().enumerate() {
            let s = owned.as_slice().ok_or_else(|| {
                BackendError::Unsupported(format!(
                    "MetalBackendOps::run_fused: leaf {i} is non-contiguous after \
                     contiguous() (unexpected; detect_fusion should already route \
                     non-contiguous chains to the non-fused fallback)"
                ))
            })?;
            slices.push(s);
        }

        let ctx = context_cache::cached_context().map_err(map_metal_error)?;
        let key = fused_elementwise_source::cache_key(&program.ops, program.leaf_count);
        let source = fused_elementwise_source::generate_source(&program.ops, program.leaf_count);
        let pipeline = context_cache::cached_fused_elementwise_pipeline(
            &ctx,
            &key,
            &source,
            FUSED_EW_FUNCTION_NAME,
        )
        .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        let Some(pipeline) = pipeline else {
            // キャッシュ上限到達（`context_cache::
            // cached_fused_elementwise_pipeline` が `Ok(None)`）。
            // fail-closed に `Unsupported` へ変換し、呼び出し元の per-op
            // フォールバックへ委ねる。
            return Err(BackendError::Unsupported(
                "MetalBackendOps::run_fused: fused elementwise kernel cache capacity reached \
                 (falling back to per-op execution)"
                    .into(),
            ));
        };

        let data = crate::elementwise::run_fused_nary(&ctx, &pipeline, &slices)
            .map_err(|e: MetalError| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(data, output_shape).map_err(BackendError::ShapeMismatch)
    }
}

/// [`MetalBackendOps::run_fused_rmsnorm`]／[`run_fused_softmax`] 共通のカーネル起動前検証
/// （デバイスアクセス前・fail-closed）。
///
/// `match_rmsnorm_plan`／`match_softmax_plan` は op 列・leaf 数・`row_fusion()` の形状のみを照合し、
/// `FusionPlan::from_ops` が受理しうる任意の `dtype` を検査しない。`plan.dtype() == DType::F32` を
/// 明示検証しないと `DType::F64` のプランでも f32 Metal カーネルとして実行されてしまう。leaf の shape が
/// `plan.output_shape()` と一致することも検証する: canonical プランは leaf 1 個・恒等 shape
/// （`axis: None`〈全軸縮約〉または行方向縮約後に broadcast で復元）の契約のため、要素数が一致しつつ
/// shape（次元分割）が異なる leaf を拒否する（`backend-cpu::fused_elementwise` の leaf shape 検証と同じ契約）。
///
/// 検証済みの唯一の leaf（`&Tensor<f32>`）を戻り値として返す。呼び出し元が `leaves` を再度パターンマッチせず、
/// `unreachable!` を使わずに済ませる（coding-rust.md「本番経路で unwrap/expect を使わない」）。
fn validate_fused_leaf<'a>(
    plan: &FusionPlan,
    leaves: &[&'a Tensor<f32>],
) -> Result<&'a Tensor<f32>, BackendError> {
    if !plan_dtype_is_f32(plan) {
        return Err(BackendError::Unsupported(format!(
            "MetalBackendOps::run_fused: unsupported dtype {:?} (canonical fusion kernels \
             support F32 only)",
            plan.dtype()
        )));
    }
    let [x] = leaves else {
        return Err(BackendError::Unsupported(format!(
            "MetalBackendOps::run_fused: canonical プランは leaf 1 個を要求するが {} 個が渡された",
            leaves.len()
        )));
    };
    if x.shape() != plan.output_shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: plan.output_shape().to_vec(),
            rhs: x.shape().to_vec(),
        }));
    }
    Ok(*x)
}

/// 区間 `numel` の合計が `expected` と一致することをデバイス接触前に検証する
/// （overflow も `InvalidArgument`。イシュー #3837・REQ-8）。
fn check_grouped_segment_total(
    numels: impl Iterator<Item = usize>,
    expected: usize,
    what: &str,
) -> Result<(), BackendError> {
    let mut acc: usize = 0;
    for n in numels {
        acc = acc.checked_add(n).ok_or_else(|| {
            BackendError::InvalidArgument(format!("{what}: segment numels sum overflowed usize"))
        })?;
    }
    if acc != expected {
        return Err(BackendError::InvalidArgument(format!(
            "{what}: segment numels sum ({acc}) does not match param numel ({expected})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_gemm_fallback_classifies_only_shape_ineligible() {
        for e in [
            MetalError::StridedTiledIneligible { detail: "x".into() },
            MetalError::DimensionExceedsU32 { m: 1, n: 1, k: 1 },
            MetalError::DimProductOverflow,
        ] {
            assert!(is_unified_gemm_shape_ineligible(&e), "{e:?}");
        }
        for e in [
            MetalError::ALenMismatch {
                expected: 1,
                actual: 2,
            },
            MetalError::BLenMismatch {
                expected: 1,
                actual: 2,
            },
            MetalError::CLenMismatch {
                expected: 1,
                actual: 2,
            },
            MetalError::ZeroDimension { m: 0, n: 1, k: 1 },
            MetalError::InvalidIm2colShape { detail: "x".into() },
        ] {
            assert!(!is_unified_gemm_shape_ineligible(&e), "{e:?}");
        }
    }

    // --- gemm_bias_act_route（pure・実機不要。イシュー #605） ---
    // CUDA 側 `fandhe_ai_backend_cuda::ops` の同名テスト群と同一の検証項目。

    #[test]
    fn gemm_bias_act_route_selects_fused_when_bias_is_none() {
        assert_eq!(gemm_bias_act_route(None, 8), GemmBiasActRoute::Fused);
    }

    #[test]
    fn gemm_bias_act_route_selects_fused_when_bias_shape_matches_n_exactly() {
        assert_eq!(gemm_bias_act_route(Some(&[8]), 8), GemmBiasActRoute::Fused);
    }

    #[test]
    fn gemm_bias_act_route_falls_back_when_bias_shape_is_broadcastable_but_not_n() {
        assert_eq!(
            gemm_bias_act_route(Some(&[1]), 8),
            GemmBiasActRoute::ComposedFallback
        );
        assert_eq!(
            gemm_bias_act_route(Some(&[1, 8]), 8),
            GemmBiasActRoute::ComposedFallback
        );
    }

    #[test]
    fn gemm_bias_act_route_falls_back_when_bias_len_mismatches_n() {
        assert_eq!(
            gemm_bias_act_route(Some(&[4]), 8),
            GemmBiasActRoute::ComposedFallback
        );
    }

    // --- gather／scatter の rank 上限フォールバック。ops.rs 内の rank 検査は Metal コンテキスト取得
    // （`context_cache::cached_context()`）より前で早期 return するため、実機非依存で検証できる
    // （`#[ignore]` 不要）。 ---

    #[test]
    fn gather_returns_unsupported_for_rank_exceeding_kernel_limit() {
        // `GS_MAX_RANK + 1` 階のテンソル（例: shape=[1; 9]）は `gather_out_shape` 自体は受理する有効な shape だが、
        // カーネルの `thread ulong coords[GS_MAX_RANK]` 上限を超える。`ShapeMismatch` ではなく `Unsupported` を返し、
        // 呼び出し元（`autodiff::grad::gather_with_fallback`）がホスト参照実装へフォールバックできることを確認する。
        let rank = GS_MAX_RANK + 1;
        let shape = vec![1usize; rank];
        let input = Tensor::new(vec![1.0f32], &shape).unwrap();
        let index = Tensor::<i32>::new(vec![0i32], &shape).unwrap();

        let ops = MetalBackendOps::new();
        let err = ops.gather(&input, 0, &index).unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "rank={rank}（GS_MAX_RANK={GS_MAX_RANK} 超過）は Unsupported を返すべき: {err:?}"
        );
    }

    #[test]
    fn scatter_returns_unsupported_for_rank_exceeding_kernel_limit() {
        let rank = GS_MAX_RANK + 1;
        let shape = vec![1usize; rank];
        let input = Tensor::new(vec![1.0f32], &shape).unwrap();
        let index = Tensor::<i32>::new(vec![0i32], &shape).unwrap();
        let src = Tensor::new(vec![1.0f32], &shape).unwrap();

        let ops = MetalBackendOps::new();
        let err = ops
            .scatter(&input, 0, &index, &src, ScatterReduce::Overwrite)
            .unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "rank={rank}（GS_MAX_RANK={GS_MAX_RANK} 超過）は Unsupported を返すべき: {err:?}"
        );
    }

    // --- im2col／col2im の N=0 早期リターン（イシュー #1769）。
    // `Self::im2col`／`Self::col2im` は出力（`im2col`）／`input_shape`
    // （`col2im`）が空（`0` を含む）のとき `context_cache::
    // cached_context()` より前で早期 return するため、`gather`／
    // `scatter` の rank 上限テストと同じ理由で実機非依存に検証できる
    // （`#[ignore]` 不要）。`backend-cuda::ops::tests::
    // im2col_returns_empty_for_zero_batch_1d_without_touching_device`
    // と同型。1d 形状（`H=1`・`kh=1`）で確認する。 ---

    #[test]
    fn im2col_returns_empty_for_zero_batch_1d_without_touching_device() {
        let params = Conv2dParams::new([1, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let input = Tensor::new(Vec::<f32>::new(), &[0usize, 1, 1, 4]).unwrap();

        let ops = MetalBackendOps::new();
        let out = ops.im2col(&input, &params).unwrap();
        assert_eq!(out.shape(), &[0, 1, 2, 3]);
        assert_eq!(out.as_slice().unwrap().len(), 0);
    }

    #[test]
    fn col2im_returns_empty_for_zero_batch_1d_without_touching_device() {
        let params = Conv2dParams::new([1, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let input_shape = [0usize, 1, 1, 4];
        let col_shape = im2col_out_shape(&input_shape, &params).unwrap();
        let d_col = Tensor::new(Vec::<f32>::new(), &col_shape).unwrap();

        let ops = MetalBackendOps::new();
        let out = ops.col2im(&d_col, &input_shape, &params).unwrap();
        assert_eq!(out.shape(), &input_shape);
        assert_eq!(out.as_slice().unwrap().len(), 0);
    }

    // --- pooling（max_pool2d／avg_pool2d／adaptive_avg_pool2d）の
    // `BackendOps` 配線確認（イシュー #1730・追従イシュー。#1607
    // ツリー）。親 #1730 が本体カーネル（`crate::pooling::
    // MetalPooling`）を実装済みだったが `ops.rs` への override 配線が
    // 漏れており本番経路が既定の `Unsupported`（ホストフォールバック）
    // に落ちてカーネルがデッドコードになっていた事実を回帰させる
    // （`backend-cuda::ops::tests` の同型テストと対称）。`input.shape()`
    // の batch 軸が 0 の早期リターンは `col2im` と同じ理由で実機非依存
    // に検証できる（`#[ignore]` 不要。ただしこのファイル自体が
    // `cfg(target_os = "macos")` 限定のため macOS 上でのみ実行される）。
    // 実機〈Apple Silicon〉でのカーネル実行自体（数値一致）は未実測の
    // まま申し送る。 ---

    #[test]
    fn max_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = MetalBackendOps::new();
        let (values, indices) = ops
            .max_pool2d(&x, &params)
            .expect("empty max_pool2d must succeed");
        assert_eq!(values.shape(), &[0, 1, 2, 2]);
        assert_eq!(indices.shape(), &[0, 1, 2, 2]);
        assert_eq!(values.as_slice().unwrap().len(), 0);
    }

    /// 空バッチ（`N=0`）でも `H·W`（本テストでは `W` 単独）が
    /// `i32::MAX` を超えていれば、出力が空だからといって索引範囲
    /// 検査（`pooling_model::check_max_index_range`）をすり抜けては
    /// ならない（CPU・CUDA・tape 経路と同型の契約是正・イシュー
    /// #2297）。`out_shape` の積は `N=0` のため `0` になり
    /// `pool2d_out_shape` の `checked_numel_for` では検出できない
    /// 契約違反を、`input` の `H`／`W` を直接見る検査が拾うことを
    /// 確認する。データは空バッチのため確保しない（Metal コンテキスト
    /// 非接触。このファイル自体が `cfg(target_os = "macos")` 限定の
    /// ため macOS 上でのみ実行される。Linux での多層防御固定は
    /// `pooling_model::tests::derive_pool_dims_rejects_index_range_
    /// overflow_on_empty_batch` を参照）。
    #[test]
    fn max_pool2d_rejects_index_range_overflow_on_empty_batch_without_touching_device() {
        let w = i32::MAX as usize + 1;
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 1, w]).unwrap();
        let params = Pool2dParams::new([1, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = MetalBackendOps::new();
        let err = ops.max_pool2d(&x, &params).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::IndexRangeOverflow { .. })
        ));
    }

    #[test]
    fn avg_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = MetalBackendOps::new();
        let out = ops
            .avg_pool2d(&x, &params, true)
            .expect("empty avg_pool2d must succeed");
        assert_eq!(out.shape(), &[0, 1, 2, 2]);
        assert_eq!(out.as_slice().unwrap().len(), 0);
    }

    #[test]
    fn adaptive_avg_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let ops = MetalBackendOps::new();
        let out = ops
            .adaptive_avg_pool2d(&x, [2, 2])
            .expect("empty adaptive_avg_pool2d must succeed");
        assert_eq!(out.shape(), &[0, 1, 2, 2]);
        assert_eq!(out.as_slice().unwrap().len(), 0);
    }

    // --- pooling（max_pool2d／avg_pool2d／adaptive_avg_pool2d）の `.contiguous()` 呼び出し前の確保前検査。
    // `interpolate_rejects_huge_broadcast_view_input_without_panicking` と同型だが、pooling は出力 N／C が
    // 入力 N／C の素通しのため、N 軸を巨大化すると出力側の `checked_numel_for` が先に overflow を検出して
    // `.contiguous()` 直前の新規ガードに届かない。そこで H 軸（N／C=1 のまま）を `broadcast_to` で巨大化し、
    // max／avg は `kernel=stride=H_in` で `hout=1` へ縮約する（adaptive は `output_size` が入力 H に依存しない）
    // ことで出力 shape を小さく保ったまま入力側だけを巨大にし、`checked_bytes_for::<f32>(input.shape())` が
    // `.contiguous()` より前に拒否することを固定する。Metal コンテキスト取得前に完了するため実機非依存。 ---

    // fixture は `1usize << 59` を使う。`1usize << 62` だと shape `[1, 1, H, 4]` が `numel = 2usize.pow(64)` となり
    // `Tensor::broadcast_to` 自身の `checked_numel`（`usize` 積のオーバーフロー検査のみ）が
    // `ElementCountOverflow` を返して fixture 構築が panic し、検査対象の `checked_bytes_for::<f32>` に
    // 届かない。`H = 1usize << 59` なら `numel = 2usize.pow(61)` で `broadcast_to` が成功し、
    // `bytes = numel * size_of::<f32>() = 2usize.pow(63)` が `isize::MAX` をちょうど 1 超えて
    // バイトサイズ超過の分岐を確実に通す。
    // `max_pool2d` のみ別 fixture を使う: `pooling_model::check_max_index_range` が `pool2d_out_shape` の直後・
    // 確保前検査より前に効くため、`H = 1usize << 59` だと `H*W = 2^61 > i32::MAX` で `IndexRangeOverflow` になり
    // `checked_bytes_for` の確保前検査（`ElementCountOverflow`）へ届かない。そこで N・C 軸を `1<<16` ずつに広げ、
    // H 軸は `1<<30`（`H*W=2^30 <= i32::MAX` で索引域検査は通過）に抑えて、入力側の総バイト数
    // （`numel=2^62`・`bytes=2^64` で `usize` overflow）だけを溢れさせる。出力 shape は `[2^16, 2^16, 1, 1]`。
    #[test]
    fn max_pool2d_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32], &[1usize, 1, 1, 1]).unwrap();
        let huge = base
            .broadcast_to(&[1usize << 16, 1usize << 16, 1usize << 30, 1])
            .unwrap();
        let params = Pool2dParams::new([1usize << 30, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = MetalBackendOps::new();
        let err = ops
            .max_pool2d(&huge, &params)
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn avg_pool2d_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32; 4], &[1usize, 1, 1, 4]).unwrap();
        let huge = base.broadcast_to(&[1, 1, 1usize << 59, 4]).unwrap();
        let params = Pool2dParams::new([1usize << 59, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = MetalBackendOps::new();
        let err = ops
            .avg_pool2d(&huge, &params, true)
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn adaptive_avg_pool2d_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32; 4], &[1usize, 1, 1, 4]).unwrap();
        let huge = base.broadcast_to(&[1, 1, 1usize << 59, 4]).unwrap();
        let ops = MetalBackendOps::new();
        let err = ops
            .adaptive_avg_pool2d(&huge, [2, 2])
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// `pad` は `gather`／`scatter` と異なりカーネル側に rank 上限が無い（`shaders/constant_pad.metal`
    /// モジュール doc 参照）ため、`GS_MAX_RANK`（8）を超える rank でも `BackendError::ShapeMismatch` を
    /// 誤って返さないことを確認する。後続の GPU 起動は実機必須でここでは検査せず、代わりに `u32::MAX` を超える
    /// shape 要素で早期 return する経路（`context_cache` へ到達する前に fail-closed で拒否）を実機不要で確認する。
    #[test]
    fn pad_rejects_dim_exceeding_u32_before_touching_metal_context() {
        // rank 9 以上（`GS_MAX_RANK` 超過）でも受理されること自体は GPU
        // 起動が必要なため実機不要のここでは検証できない。代わりに
        // shape 要素が `u32::MAX` を超える場合に `ElementCountOverflow`
        // へ fail-closed で拒否され、`context_cache::cached_context()`
        // （実機必須）へ到達しないことを確認する（`validate_shapes_
        // fit_u32` 除去後も u32 収容検査自体は維持されていることの
        // 回帰）。他方の軸を 0 にして要素数積を 0 に保つことで、巨大な
        // `Vec<f32>` を確保せずに `Tensor::new` を成立させる（`unique_
        // rejects_transposed_shape_with_overflowing_intermediate_
        // product` と同じ発想）。
        let rank = GS_MAX_RANK + 1;
        let mut shape = vec![0usize; rank];
        shape[0] = (u32::MAX as usize) + 1;
        let input = Tensor::new(Vec::<f32>::new(), &shape).unwrap();
        let pads = vec![(0usize, 0usize); rank];

        let ops = MetalBackendOps::new();
        let err = ops.pad(&input, &pads, 0.0).unwrap_err();
        assert!(
            matches!(
                err,
                BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
            ),
            "rank={rank}・shape[0] が u32::MAX 超過は ElementCountOverflow を返すべき: {err:?}"
        );
    }

    /// [`MetalBackendOps::unique`] の回帰テスト。`gather_returns_unsupported_for_rank_exceeding_kernel_limit`
    /// 系と同じ「実機に触れる前に早期 return する」性質を使い、`[0, 2, usize::MAX]` を `transpose(0, 2)` した
    /// `[usize::MAX, 2, 0]`（中間積 `usize::MAX * 2` が `usize` の範囲を超えるが最終的な要素数は 0）を渡すと、
    /// `x.numel()`（内部で無検査の `.iter().product()`）を呼ぶ前に `checked_numel` で拒否し、`overflow-checks`
    /// 有効ビルドでも panic せず型付きエラーを返すことを確認する（実機不要）。
    #[test]
    fn unique_rejects_transposed_shape_with_overflowing_intermediate_product() {
        let input_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = input_base.transpose(0, 2).unwrap();
        assert_eq!(input.shape(), &[usize::MAX, 2, 0]);

        let ops = MetalBackendOps::new();
        let err = ops.unique(&input).expect_err("overflow must be rejected");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// `[1]` を `broadcast_to([1usize << 63])` した巨大な非 contiguous view を小さい `size=[3]` へ縮小する
    /// `interpolate` は、`interpolate_out_shape` が検査する出力側のバイトサイズは小さいため通過するが、
    /// `.contiguous()`（内部で無検査の `Vec::with_capacity(numel)` を呼ぶ）が入力側の巨大な要素数
    /// （`f32` 換算で `isize::MAX` バイト超）で capacity overflow panic しうる。`checked_bytes_for::<f32>` による
    /// `.contiguous()` 前の確保前検査は Metal コンテキスト取得前に完了するため、実機非依存で実行できる。
    #[test]
    fn interpolate_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32], &[1usize]).unwrap();
        let huge = base.broadcast_to(&[1usize << 63]).unwrap();
        assert_eq!(huge.shape(), &[1usize << 63]);

        let ops = MetalBackendOps::new();
        let err = ops
            .interpolate(&huge, &[3], InterpolateMode::Nearest)
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`map_interpolate_error`] の回帰テスト。`MetalError::InvalidInterpolateShape`
    /// （`interpolate.rs::MetalInterpolate::run_nearest_f32` が内部の独立検査
    /// `interpolate_model::validate_interpolate_launch` の失敗時に返す）が
    /// `BackendError::ShapeMismatch(ElementCountOverflow)` へ変換されることを固定する。
    /// `in_shape=[1]`／`size=[u32::MAX as usize + 1]` のように共通形状検証は通過するが `u32` 収容検査で
    /// 拒否される入力が `ShapeMismatch` 判定を素通りしないこと（`CudaBackendOps::interpolate` の
    /// `map_interpolate_error` と対称）。GPU 非依存: `MetalError` を直接構築して検証する。
    #[test]
    fn map_interpolate_error_treats_invalid_interpolate_shape_as_shape_mismatch() {
        let err = map_interpolate_error(MetalError::InvalidInterpolateShape {
            detail: "validate_interpolate_launch: dim exceeds u32::MAX".into(),
        });
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`map_interpolate_error`]: `InvalidInterpolateShape` 以外の
    /// `MetalError`（デバイス・パイプライン起動失敗等）は従来どおり
    /// `BackendError::KernelLaunchFailed` へ変換されることを固定する
    /// （上記テストと対で「形状エラーのみを区別する」契約を検証する）。
    #[test]
    fn map_interpolate_error_falls_back_to_kernel_launch_failed_for_other_errors() {
        let err = map_interpolate_error(MetalError::LibraryCompilation {
            message: "boom".into(),
        });
        assert!(matches!(err, BackendError::KernelLaunchFailed(_)));
    }

    // --- gemm_resident_lhs／gemm_resident_rhs zero-repack 経路（イシュー
    // #1040。Metal 実機依存。`tests/gemm_bias_act_parity.rs` と同じ
    // 「pub(crate) カウンタはクレート内テストで検証」方針） ---

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_resident_lhs_transposed_b_does_not_increment_repack_counter() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ops = MetalBackendOps::new();
        let mem = ops
            .memory_ops()
            .expect("MetalBackendOps must implement MemoryOps");
        let (p, q, r) = (4usize, 8usize, 5usize);
        let w = Tensor::new((0..p * q).map(|i| i as f32 * 0.1).collect(), &[p, q]).unwrap();
        let w_dev = mem.upload(&w).expect("w upload must succeed");
        let w_shape = [p, q];
        let w_view = DeviceBufferView::new(&w_dev, 0, &w_shape).unwrap();

        // 転置 view（`Op::LinearResident` の VJP が渡す実際の形と同じ:
        // 元 [r, q] 行優先データを `transpose(0, 1)` して [q, r] として
        // 読む）。
        let b_rq = Tensor::new((0..r * q).map(|i| i as f32 * 0.01).collect(), &[r, q]).unwrap();
        let b_t = b_rq.transpose(0, 1).unwrap();
        assert!(
            b_t.as_slice().is_none(),
            "precondition: b_t must be non-contiguous"
        );

        let before = RESIDENT_HOST_REPACK_COUNT.with(|c| c.get());
        let _ = ops
            .gemm_resident_lhs(w_view, &b_t)
            .expect("gemm_resident_lhs must succeed on Metal-equipped test runner");
        let after = RESIDENT_HOST_REPACK_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "transposed view input must not fall back to contiguous() host repack"
        );
    }

    // --- gemm の NT/TN strided 入口（イシュー #1215。Metal 実機依存。
    // `GEMM_HOST_REPACK_COUNT` は `pub(crate)` のため
    // クレート内テストでのみ検証する。上記 `gemm_resident_lhs` 系
    // テストと同じ方針） ---

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_nt_transposed_b_does_not_increment_repack_counter() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ops = MetalBackendOps::new();
        let (m, k, n) = (4usize, 8usize, 5usize);
        let a = Tensor::new((0..m * k).map(|i| i as f32 * 0.1).collect(), &[m, k]).unwrap();
        // NT: `b` が転置 view（元 [n, k] 行優先データを転置して [k, n] として
        // 読む。`Op::LinearResident` の VJP が `matmul_vjp` の d_input =
        // `g @ Wᵀ` として渡す形と同型）。
        let b_nk = Tensor::new((0..n * k).map(|i| i as f32 * 0.01).collect(), &[n, k]).unwrap();
        let b_t = b_nk.transpose(0, 1).unwrap();
        assert!(
            b_t.as_slice().is_none(),
            "precondition: b_t must be non-contiguous"
        );

        let before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        let _ = ops
            .gemm(&a, &b_t)
            .expect("gemm(NT) must succeed on Metal-equipped test runner");
        let after = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "NT (b transposed) must not fall back to contiguous() host repack"
        );
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_tn_transposed_a_does_not_increment_repack_counter() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ops = MetalBackendOps::new();
        let (m, k, n) = (4usize, 8usize, 5usize);
        // TN: `a` が転置 view（元 [k, m] 行優先データを転置して [m, k] として
        // 読む。`Op::LinearResident.d_weight` = `xᵀ @ g` が渡す形と同型）。
        let a_km = Tensor::new((0..k * m).map(|i| i as f32 * 0.1).collect(), &[k, m]).unwrap();
        let a_t = a_km.transpose(0, 1).unwrap();
        assert!(
            a_t.as_slice().is_none(),
            "precondition: a_t must be non-contiguous"
        );
        let b = Tensor::new((0..k * n).map(|i| i as f32 * 0.01).collect(), &[k, n]).unwrap();

        let before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        let _ = ops
            .gemm(&a_t, &b)
            .expect("gemm(TN) must succeed on Metal-equipped test runner");
        let after = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "TN (a transposed) must not fall back to contiguous() host repack"
        );
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_tt_both_transposed_increments_repack_counter_twice() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ops = MetalBackendOps::new();
        let (m, k, n) = (4usize, 8usize, 5usize);
        // TT（両方転置）は NT/TN 分岐の対象外（`la.transposed != lb.transposed`
        // が成り立たない）ため、従来経路（`contiguous()` 2 回）へ落ちる
        // ことをカウンタで可観測にする。
        let a_km = Tensor::new((0..k * m).map(|i| i as f32 * 0.1).collect(), &[k, m]).unwrap();
        let a_t = a_km.transpose(0, 1).unwrap();
        let b_nk = Tensor::new((0..n * k).map(|i| i as f32 * 0.01).collect(), &[n, k]).unwrap();
        let b_t = b_nk.transpose(0, 1).unwrap();
        assert!(a_t.as_slice().is_none() && b_t.as_slice().is_none());

        let before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        let _ = ops
            .gemm(&a_t, &b_t)
            .expect("gemm(TT) must succeed on Metal-equipped test runner");
        let after = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        assert_eq!(
            after - before,
            2,
            "TT (both transposed) must fall back to contiguous() host repack for both operands"
        );
    }

    /// イシュー #3220: dW・d_input の `_tracked` 版が encode のみで待たず、共有失敗
    /// トークンを open バッチへ登録することの実機確認（`open_batch_token_count` は
    /// `#[cfg(test)] pub(crate)` のため in-crate に置く。`elementwise.rs` の relu mask
    /// の同型テストと同じ観点）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_device_tracked_registers_token_and_does_not_wait() {
        let _gpu = crate::test_gpu_lock::exclusive();
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        let ops = MetalBackendOps::new();
        let mem = ops.memory_ops().expect("memory_ops");
        let up = |n: usize, shape: &[usize]| {
            let t = Tensor::new((0..n).map(|i| (i % 7) as f32 - 3.0).collect(), shape).unwrap();
            mem.upload(&t).expect("upload")
        };
        let (bsz, inf, outf) = (8usize, 5usize, 3usize);
        let x = up(bsz * inf, &[bsz, inf]);
        let g = up(bsz * outf, &[bsz, outf]);
        let w = up(inf * outf, &[inf, outf]);
        let mut out = mem.alloc_zeroed(&[inf * outf + outf]).expect("alloc out");
        let (xs, gs, ws) = ([bsz, inf], [bsz, outf], [inf, outf]);
        let xv = DeviceBufferView::new(&x, 0, &xs).unwrap();
        let gv = DeviceBufferView::new(&g, 0, &gs).unwrap();
        let wv = DeviceBufferView::new(&w, 0, &ws).unwrap();
        let ctx = context_cache::cached_context().expect("ctx");

        // dW
        ctx.synchronize().expect("drain");
        let token = DispatchFailureCell::new();
        let before = ctx.diagnostic_batch_counters();
        let filled = ops
            .gemm_fp32_strict_into_device_tracked(
                xv,
                DeviceMatrixLayout::Transposed,
                gv,
                DeviceMatrixLayout::RowMajor,
                &mut out,
                0,
                Some((inf * outf, outf)),
                &token,
            )
            .expect("dW tracked");
        let after = ctx.diagnostic_batch_counters();
        assert!(filled);
        assert_eq!(ctx.open_batch_token_count().unwrap(), 1);
        assert_eq!(after.encode_calls, before.encode_calls + 1);
        assert_eq!(after.wait_until_completed, before.wait_until_completed);
        ctx.synchronize().expect("synchronize");
        assert!(!token.is_set());

        // d_input
        let token = DispatchFailureCell::new();
        let before = ctx.diagnostic_batch_counters();
        let _din = ops
            .gemm_resident_lhs_device_tracked(wv, gv, DeviceMatrixLayout::Transposed, &token)
            .expect("d_input tracked");
        let after = ctx.diagnostic_batch_counters();
        assert_eq!(ctx.open_batch_token_count().unwrap(), 1);
        assert_eq!(after.encode_calls, before.encode_calls + 1);
        assert_eq!(after.wait_until_completed, before.wait_until_completed);
        ctx.synchronize().expect("synchronize");
        assert!(!token.is_set());
    }

    // --- gemm_batched の view 経路（イシュー #4824。実機のみ） ---

    fn seq(len: usize, salt: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + 3) % 23) as f32 * 0.1 - 1.0 + salt)
            .collect()
    }

    /// view 入力の結果が「事前に contiguous 化した入力」と bit 一致し、ホスト実体化が起きないこと。
    fn assert_view_matches_contiguous(a: &Tensor<f32>, b: &Tensor<f32>) {
        let ops = MetalBackendOps::new();
        let c0 = GEMM_BATCHED_HOST_MATERIALIZE_COUNT.with(|c| c.get());
        let r0 = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        let got = ops.gemm_batched(a, b).expect("gemm_batched(view)");
        assert_eq!(c0, GEMM_BATCHED_HOST_MATERIALIZE_COUNT.with(|c| c.get()));
        assert_eq!(r0, GEMM_HOST_REPACK_COUNT.with(|c| c.get()));
        let want = ops
            .gemm_batched(&a.contiguous(), &b.contiguous())
            .expect("gemm_batched(contiguous)");
        assert_eq!(
            got.contiguous().as_slice().unwrap(),
            want.contiguous().as_slice().unwrap()
        );
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_batched_transposed_rhs_view_is_bit_identical_without_host_copy() {
        let _gpu = crate::test_gpu_lock::shared();
        // B1 型: rhs が末尾 2 軸の転置 view。
        let (nb, m, k, n) = (3usize, 5usize, 7usize, 4usize);
        let a = Tensor::new(seq(nb * m * k, 0.0), &[nb, m, k]).unwrap();
        let raw = Tensor::new(seq(nb * n * k, 0.5), &[nb, n, k]).unwrap();
        assert_view_matches_contiguous(&a, &raw.transpose(1, 2).unwrap());
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_batched_broadcast_lhs_view_is_bit_identical_without_host_copy() {
        let _gpu = crate::test_gpu_lock::shared();
        // F1 型: lhs `[1, m, k]` を `[nb, m, k]` へ broadcast。
        let (nb, m, k, n) = (4usize, 5usize, 7usize, 3usize);
        let a = Tensor::new(seq(m * k, 0.0), &[1, m, k]).unwrap();
        let b = Tensor::new(seq(nb * k * n, 0.5), &[nb, k, n]).unwrap();
        assert_view_matches_contiguous(&a, &b);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_batched_broadcast_transposed_lhs_view_is_bit_identical_without_host_copy() {
        let _gpu = crate::test_gpu_lock::shared();
        // B2 型: 転置 + broadcast した lhs。
        let (nb, m, k, n) = (4usize, 5usize, 7usize, 3usize);
        let raw = Tensor::new(seq(k * m, 0.0), &[1, k, m]).unwrap();
        let b = Tensor::new(seq(nb * k * n, 0.5), &[nb, k, n]).unwrap();
        assert_view_matches_contiguous(&raw.transpose(1, 2).unwrap(), &b);
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn gemm_batched_both_transposed_views_are_bit_identical_without_host_copy() {
        let _gpu = crate::test_gpu_lock::shared();
        let (nb, m, k, n) = (2usize, 5usize, 7usize, 3usize);
        let ra = Tensor::new(seq(nb * k * m, 0.0), &[nb, k, m]).unwrap();
        let rb = Tensor::new(seq(nb * n * k, 0.5), &[nb, n, k]).unwrap();
        assert_view_matches_contiguous(&ra.transpose(1, 2).unwrap(), &rb.transpose(1, 2).unwrap());
    }
}
