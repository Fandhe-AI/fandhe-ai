//! CUDA バックエンドの `BackendOps` 実装（TASK-1.9c・#46。イシュー #599 で
//! elementwise 5 演算・`gemm_bias_act` 実融合化を追加）。
//!
//! `fandhe_ai_tensor_core::backend_ops::BackendOps` の CUDA 実装。GEMM は
//! `gemm::CudaGemm::run_tiled_f32` へ委譲する（既存カーネル・許容誤差・
//! 境界検査には触れない）。`run_tiled_f32` 自体は内部で cp.async 3 stage
//! パイプラインカーネルへ形状条件付きに分岐しうる（整列形状のみ。
//! イシュー #1137・`gemm.rs::CudaGemm::select_tiled_f32_kernel`）ため、
//! 本ファイルのコードはこの分岐を意識せず既定 `run_tiled_f32` を呼ぶだけで
//! よい。elementwise（`add`／`mul`／`relu`／`exp`／
//! `tanh`）は `elementwise::CudaElementwise` へ委譲する（イシュー #599）。
//! 汎用 reduction（`sum`／`max`。全軸・単一軸）は `reduce::CudaReduce`
//! （`kernels_reduce.rs`。f64 アキュムレータ契約〈sum〉・厳密選択
//! `fmaxf`〈max〉）へ委譲する（イシュー #1584・親イシュー #1571。旧
//! `#599` スコープ外記述を解消）。DeviceBuffer 常駐版 elementwise
//! （`binary_elementwise_device`／`unary_elementwise_device`。イシュー
//! #1584）は `elementwise::CudaElementwise` の常駐起動 API
//! （`launch_binary_resident`／`launch_unary_resident`。H2D/D2H なし）へ
//! 委譲する。イシュー #592 で `run_fused` を
//! オーバーライドし、canonical RMSNorm 融合プラン（`x * rsqrt(sum(x^2))`）
//! 検出時のみ融合カーネル（[`crate::rmsnorm::CudaRmsNorm`]）へルーティング
//! する（`sum`／`max` 単独 API とは独立した経路）。
//!
//! `device.rs` の「動的ロード panic 回避ゲート」方針をそのまま踏襲する:
//! `CudaDevice::new` は driver 不在を `Err(CudaError::DriverUnavailable)`
//! で返す non-panicking な入口であり、本実装はこれを経由してから
//! `BackendError::CudaUnavailable` へ変換する（panic しない。
//! `.claude/rules/coding-rust.md`）。

use std::cell::Cell;
use std::sync::Arc;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{
    Activation, BackendOps, BatchNormTrainOutput, BceKind, BinaryElementwiseOp, Conv2dParams,
    DType, DispatchFailureCell, EighFactors, FusionPlan, GruBackwardOutput, GruPointwiseOutput,
    HuberKind, InterpolateMode, KlDivTarget, LstmPointwiseOutput, MatrixNormOrd, MseReduction,
    PagedAttentionArgs, PagedKvLayout, Pool2dParams, QrFactors, ScalarBinaryOp, ScalarUnaryOp,
    ScatterReduce, SegmentKey, SegmentResource, SegmentRun, ShapeError, SvdFactors, Tensor,
    TrainChainCapturePlan, UnaryElementwiseOp, adaptive_pool2d_out_shape, batch_norm_layout,
    conv2d_out_shape, gather_out_shape, im2col_out_shape, interpolate_out_shape_for_mode,
    one_hot_out_shape, pad_out_shape, pool2d_out_shape, reduce_out_shape, require_same_shape,
    row_norm_layout, row_softmax_layout, scatter_out_shape, sort_out_shape, topk_out_shape,
    validate_paged_attention, validate_paged_kv_append,
};
// `TypedOps` は意図的に `use` しない（`crate::typed_bf16` 参照）。
// この trait をスコープへ import すると、`self.add`／`self.relu`
// 等（本ファイル内の `BackendOps` 実装が使う f32 専用の内部呼び出し）が
// `impl TypedOps<bf16> for CudaBackendOps` の同名メソッドと衝突し
// 「multiple applicable items in scope」で解決不能になる（引数の型が
// 一致していても、trait メソッドの曖昧性はスコープ内の trait 集合のみで
// 決まり引数型では解決されない）。`backend-cpu::ops` が
// `fandhe_ai_tensor_core::TypedOps<f64>` を戻り値型でのみ完全修飾参照し
// `use` しないのと同じ回避策。
use half::bf16;

use crate::context_cache;
use crate::device::CudaDevice;
use crate::elementwise::CudaElementwise;
use crate::elementwise::cross_entropy::{CrossEntropyPlan, plan_cross_entropy};
use crate::elementwise::embedding::{
    EmbeddingBwdTarget, plan_embedding_backward, plan_embedding_forward,
};
use crate::error::CudaError;
use crate::fused_elementwise::{self, gpu_elementwise_fusion_enabled, match_elementwise_plan};
use crate::memory::{
    BasedArg, CudaArgMut, CudaBufferHandle, CudaMemory, CudaStorage, map_cuda_error,
};
use crate::rmsnorm::match_rmsnorm_plan;
use crate::softmax::match_softmax_plan;

thread_local! {
    /// `gemm_fp32_strict_impl`／`gemm_resident_lhs` の呼び出しのうち、
    /// 片側オペランドが dense な転置 view（[`dense_transposed_view`] が
    /// `Some` を返す形状）と判定できず `Tensor::contiguous()` の再パック
    /// コピー（またはそれに相当する `MemoryOps::upload` 内部の
    /// `contiguous()`）へフォールバックした回数（イシュー #1214）。
    /// `backend-cpu::ops::GEMM_HOST_REPACK_COUNT`（#1213）と同型の
    /// 可観測点で、`#[cfg(test)]` クレート内テストから「NT/TN 判定が
    /// 効いてフォールバックを通っていないこと」を検証するために使う
    /// （`pub(crate)`。クレート境界外の統合テストからは参照できないため、
    /// 外部テストファイルは数値一致のみを検証する契約とする）。
    pub(crate) static GEMM_HOST_REPACK_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// `gemm_fp32_strict_into_with_bias_reduce_tracked` が weight（GEMM 出力
/// `[m, n]`）と bias（縮約結果 `[n]`）を同一 `out` へ書く前の範囲検証
/// （イシュー #3204。`backend-metal::layout::validate_gemm_bias_write_
/// ranges` と同一契約。CUDA 非搭載の Linux CI でも単体テストできる純関数）。
/// `m * n`・`out_offset + m*n`・`bias_offset + n` の `checked_*` 検査、
/// `out_numel` 超過、`bn != n`、weight と bias の範囲重複を、driver 呼び出し
/// より前に拒否する（REQ-8・OWASP A03。`Err` なら weight・bias とも不書込）。
pub(crate) fn validate_gemm_bias_write_ranges(
    m: usize,
    n: usize,
    out_offset: usize,
    out_numel: usize,
    bias: Option<(usize, usize)>,
) -> Result<(), BackendError> {
    let mn = m.checked_mul(n).ok_or_else(|| {
        BackendError::InvalidArgument("gemm_fp32_strict_into: m * n overflowed usize".into())
    })?;
    let end = out_offset.checked_add(mn).ok_or_else(|| {
        BackendError::InvalidArgument(
            "gemm_fp32_strict_into: out_offset + m * n overflowed usize".into(),
        )
    })?;
    if end > out_numel {
        return Err(BackendError::InvalidArgument(format!(
            "gemm_fp32_strict_into: write range [{out_offset}, {end}) exceeds out buffer \
             length {out_numel}"
        )));
    }
    let Some((bias_offset, bn)) = bias else {
        return Ok(());
    };
    if bn != n {
        return Err(BackendError::InvalidArgument(format!(
            "gemm_fp32_strict_into: bias n ({bn}) does not match GEMM n ({n})"
        )));
    }
    let bias_end = bias_offset.checked_add(bn).ok_or_else(|| {
        BackendError::InvalidArgument(
            "gemm_fp32_strict_into: bias_offset + n overflowed usize".into(),
        )
    })?;
    if bias_end > out_numel {
        return Err(BackendError::InvalidArgument(format!(
            "gemm_fp32_strict_into: bias write range [{bias_offset}, {bias_end}) exceeds out \
             buffer length {out_numel}"
        )));
    }
    if mn > 0 && bn > 0 && out_offset < bias_end && bias_offset < end {
        return Err(BackendError::InvalidArgument(format!(
            "gemm_fp32_strict_into: weight write range [{out_offset}, {end}) overlaps bias \
             write range [{bias_offset}, {bias_end})"
        )));
    }
    Ok(())
}

/// bias 勾配（`g: [rows, cols]` 行優先密の列方向和）のホスト参照実装
/// （イシュー #3204。非 NT/TN フォールバック用。`autodiff::eval::
/// reduce_bias_grad_rows` と同一: `f64` アキュムレータで行昇順に加算し最後に
/// 1 回 `f32` へ downcast。`rows == 1` は加算せず直接コピーして `-0.0` を
/// 保つ）。`data.len() == rows * cols` は呼び出し元（`contiguous()` 済みの
/// `g`）の前提。
fn reduce_bias_grad_rows_dense(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if rows == 1 {
        return data[..cols].to_vec();
    }
    let mut acc = vec![0f64; cols];
    for row in 0..rows {
        for (col, a) in acc.iter_mut().enumerate() {
            *a += f64::from(data[row * cols + col]);
        }
    }
    acc.into_iter().map(|v| v as f32).collect()
}

/// デバイス入力 GEMM 入口（イシュー #3223）の起動エラーを `BackendError` へ写す。
/// graph capture 中にワークスペースの拡張が要る場合（確保がグラフに記録されて
/// しまう）は `Unsupported` で fail-closed にし、それ以外は起動失敗とする。
fn map_device_gemm_launch_error(e: CudaError) -> BackendError {
    match e {
        CudaError::CaptureExclusionRejected { .. } => BackendError::Unsupported(e.to_string()),
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// `bias`（`(offset, n)`）と `reduce` から GEMM 起動へ渡す縮約先ビューの
/// 範囲を組み立てる（`reduce` は `bias` が `Some` のときだけ取得される）。
fn bias_target(
    bias: Option<(usize, usize)>,
    reduce: Option<&crate::reduce::CudaReduce>,
    n: usize,
) -> Option<(&crate::reduce::CudaReduce, std::ops::Range<usize>)> {
    match (bias, reduce) {
        (Some((offset, _)), Some(r)) => Some((r, offset..offset + n)),
        _ => None,
    }
}

/// `out` の weight 範囲（と、あれば bias 範囲）を書き込みビューにして `f`
/// へ渡す（イシュー #3204）。bias があるときは同一ストレージの互いに
/// 重ならない 2 範囲を `split_at_mut`（safe）で同時に借りる。範囲の重複は
/// 呼び出し前の `validate_gemm_bias_write_ranges` で拒否済みだが、念のため
/// 分割不能なら型付きエラーにする。
fn with_weight_and_bias_views(
    storage: &mut CudaStorage,
    weight: std::ops::Range<usize>,
    bias: Option<(&crate::reduce::CudaReduce, std::ops::Range<usize>)>,
    f: impl FnOnce(
        &mut crate::memory::CudaArgMut<'_>,
        Option<crate::gemm::BiasReduceTarget<'_, '_>>,
    ) -> Result<(), CudaError>,
) -> Result<(), CudaError> {
    let Some((reduce, bias_range)) = bias else {
        let mut c_arg = storage.view_mut(weight);
        return f(&mut c_arg, None);
    };
    let weight_first = weight.end <= bias_range.start;
    let (first, second) = if weight_first {
        (weight, bias_range)
    } else {
        (bias_range, weight)
    };
    storage
        .with_view_mut_pair(first, second, |x, y| {
            let (mut c_arg, mut bias_arg) = if weight_first { (x, y) } else { (y, x) };
            f(
                &mut c_arg,
                Some(crate::gemm::BiasReduceTarget {
                    reduce,
                    out: &mut bias_arg,
                }),
            )
        })
        .unwrap_or_else(|| {
            Err(CudaError::InvalidShape {
                detail: "gemm bias reduce: weight and bias ranges must not overlap".to_string(),
            })
        })
}

/// `t` が「dense な転置格納」（`Tensor::transpose_2d()` を経た zero-copy
/// view のうち、元テンソルが行優先連続だったもの）であれば、その
/// storage をそのまま借用したフラットスライスを返す（イシュー #1214。
/// `backend-cpu::ops::dense_transposed_view`（#1213）と判定条件・契約が
/// 完全に同一の複製。`tensor-core`〈crates.io 公開クレート〉の公開 API
/// 拡張を避けるため backend-cuda 内に private 複製する。将来的な
/// `tensor-core` への昇格候補は PR 本文の out-of-scope に記す）。
///
/// 判定条件は `rank() == 2 && strides() == [1, shape()[0]]`。これは
/// `Tensor::transpose_2d`（`transpose(0,1)` の薄い委譲）が行優先連続
/// テンソルへ適用された結果と同値であり、返るスライスは「転置元の
/// テンソル」を行優先で並べたバイト列そのものになる（呼び出し元
/// `gemm_fp32_strict_impl`／`gemm_resident_lhs` が
/// `gemm::CudaGemm::run_tiled_f32_nt`／`run_tiled_f32_tn`／
/// `launch_tiled_f32_resident_nt` の `bt`／`at` 引数としてそのまま渡す
/// 前提）。
///
/// `narrow` 後の転置（一般 stride）・stride 0 の broadcast・rank ≠ 2 は
/// `None`（従来どおり `contiguous()` へフォールバックさせる。一般 stride
/// 化は本イシューのスコープ外。`docs/matmul-vjp-zero-copy-decision.md`
/// §3.2）。`rows == 0 || cols == 0` も呼び出し元の分岐を単純に保つため
/// `None` とし、`contiguous()`（`is_contiguous()` が空テンソルで常に
/// `true` を返す契約）に委ねる。
fn dense_transposed_view(t: &Tensor<f32>) -> Option<&[f32]> {
    if t.rank() != 2 {
        return None;
    }
    let shape = t.shape();
    let strides = t.strides();
    let (rows, cols) = (shape[0], shape[1]);
    if rows == 0 || cols == 0 {
        return None;
    }
    if strides.len() != 2 || strides[0] != 1 || strides[1] != rows as isize {
        return None;
    }
    let view = t.as_view_slice()?;
    if view.len() != rows.checked_mul(cols)? {
        return None;
    }
    Some(view)
}

/// 線形代数ハンドル（`cached_linalg_handle`／`linalg_factor_handle`）の構築失敗を
/// `BackendError` へ写す（`with_driver_call` の `map`。構築フェーズ専用）。
///
/// `CudaError::Driver` は `Display`（`{e:?}`）が `cuGetErrorString` を呼び、`culib()` の
/// 遅延ロードによりドライバ未ロード環境で panic しうる（cudarc-0.19.8
/// `src/driver/result.rs`。`with_driver_call` 回帰テストの注記と同じ教訓）ため整形せず
/// 静的メッセージにする。環境不在 variant は `detail` をそのまま使い、それ以外は
/// 従来どおり `Display` を通す（driver の遅延ロードを要求しない variant のみ）。
fn linalg_handle_error(err: CudaError) -> BackendError {
    match err {
        CudaError::DriverUnavailable { detail } | CudaError::NvrtcUnavailable { detail } => {
            BackendError::CudaUnavailable(detail)
        }
        CudaError::Driver(_) => BackendError::CudaUnavailable(
            "GPU 線形代数ハンドルの構築中に CUDA driver エラー（詳細は整形しない）".to_string(),
        ),
        other => BackendError::CudaUnavailable(other.to_string()),
    }
}

/// LU 系 3 演算（`linalg_inv`／`linalg_solve`／`linalg_det`）の共通前段
/// （イシュー #2674・設計記録 §4.4 の結線順序）。
///
/// 1. ゲート OFF（既定）→ `Unsupported`（デバイスに触れない）。
/// 2. 形状検証（rank-2・正方・`solve` は `b` の rank-2 と行数一致。
///    `backend-cpu::ops::require_square_2d` と同じ判定規律）。
/// 3. サイズ検証（`validate_lu_dims`。`i32`／確保上限）。
/// 4. `n == 0` なら `true`（呼び出し元がホストで CPU と同じ結果を返す）、
///    それ以外は `false`（カーネル起動へ進む）。
fn lu_gate_prepare(
    op: &str,
    a_shape: &[usize],
    b_shape: Option<&[usize]>,
) -> Result<bool, BackendError> {
    if !crate::linalg::gpu_linalg_enabled() {
        return Err(BackendError::Unsupported(format!(
            "CudaBackendOps::{op}: GPU 線形代数は opt-in ゲート OFF（既定）。\
             fandhe_ai_backend_cuda::linalg::set_gpu_linalg_enabled(true) で有効化（イシュー #2674）"
        )));
    }
    if a_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: a_shape.len(),
        }));
    }
    if a_shape[0] != a_shape[1] {
        return Err(BackendError::InvalidArgument(format!(
            "{op}: 正方行列（[n,n]）が必要（形状 {a_shape:?}）"
        )));
    }
    let n = a_shape[0];
    let mut k = n;
    if let Some(b_shape) = b_shape {
        if b_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: b_shape.len(),
            }));
        }
        if b_shape[0] != n {
            return Err(BackendError::InvalidArgument(format!(
                "{op}: a の行数 {n} と b の行数 {} が一致しない",
                b_shape[0]
            )));
        }
        k = b_shape[1];
    }
    crate::linalg::validate_lu_dims(n, k)
        .map_err(|e| BackendError::InvalidArgument(format!("{op}: {e}")))?;
    Ok(n == 0)
}

/// LU 系 3 演算の入力を連続化したホストスライスとして取り出す。
fn lu_input_slice<'a>(op: &str, owned: &'a Tensor<f32>) -> Result<&'a [f32], BackendError> {
    owned
        .as_slice()
        .ok_or_else(|| BackendError::KernelLaunchFailed(format!("{op}: a not contiguous")))
}

/// 特異（ピボットが厳密 0）を CPU と同じ文言の `InvalidArgument` へ写す
/// （solve／inv。det は `0.0` を返すためここを通らない）。
fn lu_singular_error(op: &str) -> BackendError {
    let what = if op == "linalg_inv" {
        "行列"
    } else {
        "係数行列"
    };
    BackendError::InvalidArgument(format!("{op}: {what}が特異（ピボットが厳密 0）"))
}

/// 分解系 3 演算（`linalg_cholesky`／`linalg_qr`／`linalg_eigh`）の共通前段
/// （イシュー #2675・設計記録 §4.4 の結線順序。`lu_gate_prepare` の分解系版）。
///
/// 1. ゲート OFF（既定）→ `Unsupported`（デバイスに触れない）。
/// 2. rank-2 検査（`ShapeMismatch(RankMismatch)`）。
/// 3. `require_square` なら正方検査（`InvalidArgument`。CPU の
///    `require_square_2d` と同じ判定規律）。
///
/// サイズ検証は呼び出し側が演算別の関数（`validate_square_factor_dims`／
/// `validate_qr_dims`）で続ける。
fn linalg_gate_prepare(
    op: &str,
    shape: &[usize],
    require_square: bool,
) -> Result<(), BackendError> {
    if !crate::linalg::gpu_linalg_enabled() {
        return Err(BackendError::Unsupported(format!(
            "CudaBackendOps::{op}: GPU 線形代数は opt-in ゲート OFF（既定）。\
             fandhe_ai_backend_cuda::linalg::set_gpu_linalg_enabled(true) で有効化（イシュー #2675）"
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

/// 分解系 3 演算（`linalg_cholesky`／`linalg_qr`／`linalg_eigh`。イシュー
/// #3136）の `CudaError` を `BackendError` へ写像する。
///
/// - [`CudaError::LinalgInvalidArgument`]（非正定値・eigh 非収束）と
///   [`CudaError::InvalidElementwiseShape`]（内部契約違反の防御経路）は
///   `InvalidArgument`（CPU 参照実装と同じエラー分類。`Var` はホストへ
///   フォールバックせず利用者へ返す）。
/// - [`CudaError::LinalgKernelStatusInvalid`] を含むその他は `map_cuda_error`
///   へ委ね、`KernelLaunchFailed`／`CudaUnavailable` 等になる（成功扱いにしない）。
fn map_linalg_factor_error(op: &'static str, err: CudaError) -> BackendError {
    match err {
        CudaError::LinalgInvalidArgument { detail }
        | CudaError::InvalidElementwiseShape { detail } => {
            BackendError::InvalidArgument(format!("{op}: {detail}"))
        }
        other => map_cuda_error(other),
    }
}

/// RNN／LSTM／GRU セル演算（イシュー #1647）の入口検査: `shape` が
/// rank-2 であることを検証する（`backend-cpu::ops::require_rank2` と
/// 同型。平坦化後の要素数一致だけでは異形状の取り違えを検出できない
/// ため、`lstm_pointwise`／`lstm_hidden_backward`／`lstm_cell_backward`
/// ／`gru_pointwise`／`gru_backward` の各エントリで使う。codex-review
/// P2 指摘）。
fn require_rank2_cell(shape: &[usize]) -> Result<(), BackendError> {
    if shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        }));
    }
    Ok(())
}

/// RNN／LSTM／GRU 系エントリが形状比較の前に必要とする `gates * hidden`
/// （ゲート幅）を `checked_mul` で検証する（`backend-cpu::ops::
/// checked_gate_width` と同型）。
///
/// 本番経路 panic 禁止（AGENTS.md）: `4 * hidden`／`3 * hidden` を
/// 未検証のまま `require_same_shape` の期待値へ埋め込むと、`hidden`
/// が `usize::MAX` 近傍（要素数 0 の空テンソルは `shape[1]` を自由に
/// 取れる）のとき乗算が overflow して期待幅が小さい値へ周回し、
/// 本来 shape mismatch で拒否すべき不正な入力を誤って受理してしまう
/// （受理後は `rnn_cell` 側カーネルが `hidden` を使った添字アクセス
/// で範囲外参照する）。イシュー #1647 codex-review P1 指摘。
fn checked_gate_width(gates: usize, hidden: usize) -> Result<usize, BackendError> {
    gates.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountMismatch {
            expected: usize::MAX,
            actual: 0,
        },
    ))
}

/// CUDA バックエンドの `BackendOps` 実装。`ordinal` は `Device::Cuda(_)`
/// の一致判定に使う `cudarc` のデバイス番号
/// （`CudaContext::new(ordinal)` に対応。`fandhe_ai_tensor_core::device::Device`
/// の doc コメント参照）。
///
/// イシュー #929: `CudaDevice`／`CudaGemm`／`CudaElementwise`／
/// `CudaRmsNorm`／`CudaSoftmax` は各メソッド呼び出し時に都度構築せず、
/// `crate::context_cache`（`ordinal` キーのプロセス内キャッシュ）経由で
/// 取得する。同一プロセス内の 2 回目以降の呼び出しは `CudaContext` 生成・
/// NVRTC コンパイルを再実行しない（`context_cache` モジュール冒頭コメント
/// 参照。実測根拠: `scripts/bench/framework-compare/results/
/// summary.md:177`）。エラー（driver 不在等）はキャッシュされず毎回
/// 再試行される（fail-fast 契約は不変）ため、`Self::device_handle` の
/// 戻り値型が `Result<..., BackendError>` である点・エラー伝播の意味論
/// 自体は変更しない。
#[derive(Debug, Clone, Copy)]
pub struct CudaBackendOps {
    ordinal: usize,
}

impl CudaBackendOps {
    /// `conv2d_forward_device_tracked` の本体（イシュー #4502。親 #4487。監査記録
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md`）。
    ///
    /// 手順は `activation_forward_device_core` と同じ: デバイス → ハンドル型 → act（未対応は書き込み前に
    /// `Unsupported`）→ rank・kernel_size → `conv2d_out_shape`／`im2col_out_shape` → bias の shape →
    /// 要素数の overflow・`i32` 上限 → 世代・poison 検査 → 空形状の扱い → 各ハンドルの実長（等値）→
    /// 出力確保（呼び出し元へ渡るため `static_cuda_memory`）→ 起動列（`CudaIm2col::launch_conv2d_forward`）。
    /// すべての検査は最初の起動より前に済ませる。`download`・`synchronize`・H2D／D2H はしない。
    /// ホストへ黙って落とさない（未対応は `Unsupported`）。
    fn conv2d_forward_device_core(
        &self,
        input: &DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        const NAME: &str = "conv2d_forward_device_tracked";
        let device_id = Device::Cuda(self.ordinal);
        if input.device() != device_id || weight.device() != device_id {
            return Err(BackendError::DeviceMismatch);
        }
        if let Some(b) = bias.as_ref()
            && b.device() != device_id
        {
            return Err(BackendError::DeviceMismatch);
        }
        let relu = match act {
            Activation::None => false,
            Activation::Relu => true,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "{NAME}: unsupported activation {act:?}"
                )));
            }
        };
        let w_shape = weight.shape();
        if w_shape.len() != 4 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: w_shape.len(),
            }));
        }
        if [w_shape[2], w_shape[3]] != params.kernel_size() {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: weight kernel {:?} != params.kernel_size {:?}",
                [w_shape[2], w_shape[3]],
                params.kernel_size()
            )));
        }
        let out_shape = conv2d_out_shape(input.shape(), w_shape, params)
            .map_err(BackendError::ShapeMismatch)?;
        im2col_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let cout = w_shape[0];
        if let Some(b) = bias.as_ref()
            && b.shape() != [cout]
        {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: b.shape().to_vec(),
                rhs: vec![cout],
            }));
        }
        let out_numel = out_shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        if i32::try_from(out_numel).is_err() {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: output numel={out_numel} must fit in i32 (kernel argument type)"
            )));
        }
        // `k_g = (cin/groups)*kh*kw == 0` で出力が空でないとき、Tape・CPU は k=0 の GEMM（ゼロ＋bias）として
        // 動くが、常駐経路は im2col・GEMM の k=0 起動列を持たず（実機で確かめていない）、起動後に
        // `InvalidArgument` を返すと書き込み後の失敗になりうる。driver に触れる前・出力確保の前に
        // `Unsupported`（#4563 R6）で拒否する。常駐チェーン（autodiff の `conv_eval.rs`）は部品の
        // `Unsupported` をホストへ戻さないため、この形状では fit が止まる（Tape はゼロ＋bias を返す。
        // 所有者が 2026-11-28 に挙動差として受け入れた）。
        if out_numel != 0 && conv_k_g_is_zero(w_shape, params.kernel_size()) {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: K_g == 0 (cin/groups * kh * kw == 0) with non-empty output is not supported \
                 by the resident conv2d forward"
            )));
        }

        let resident_generations = [
            Some(input.generation()),
            Some(weight.buffer().generation()),
            bias.as_ref().map(|b| b.buffer().generation()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        if out_numel == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する
            // （`activation_forward_device_core` の `numel == 0` と同じ理由）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&out_shape)?;
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(empty);
        }

        // ハンドル型は空出力の早期 return の後で確かめる（`linear_forward_device` と同じ順。空出力は
        // 世代・poison を検査したうえで確保経路へ進み、ハンドルの実体を読まない）。
        let input_handle = input
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let weight_handle = weight
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let bias_handle = bias
            .as_ref()
            .map(|b| {
                b.buffer()
                    .downcast_handle::<CudaBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
            })
            .transpose()?;
        // 実長は等値で確かめる（`CudaStorage::view` は範囲外で panic するため先に拒否する）。
        let Some(input_full) = input_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{NAME}: input buffer has numel > 0 but no device allocation"
            )));
        };
        if input_full.len() != input.numel() {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: input.numel(),
                    actual: input_full.len(),
                },
            ));
        }
        let Some(weight_full) = weight_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{NAME}: weight buffer has numel > 0 but no device allocation"
            )));
        };
        if weight
            .offset()
            .checked_add(weight.numel())
            .is_none_or(|end| end > weight_full.len())
        {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: weight view range exceeds backing buffer (offset={}, numel={})",
                weight.offset(),
                weight.numel()
            )));
        }
        let bias_src = match (bias.as_ref(), bias_handle) {
            (Some(b), Some(h)) => {
                let Some(full) = h.storage.as_ref() else {
                    return Err(BackendError::DeviceAllocationFailed(format!(
                        "{NAME}: bias buffer has numel > 0 but no device allocation"
                    )));
                };
                if b.offset()
                    .checked_add(b.numel())
                    .is_none_or(|end| end > full.len())
                {
                    return Err(BackendError::InvalidArgument(format!(
                        "{NAME}: bias view range exceeds backing buffer (offset={}, numel={})",
                        b.offset(),
                        b.numel()
                    )));
                }
                Some((full, b.offset()))
            }
            _ => None,
        };

        // 重み view の offset が GEMM の整列を満たさない構成は、出力の確保より前に `Unsupported` で拒否する
        // （staging は採らない。所有者決定 2026-11-28）。`P`・`K_g` は launch 側の導出と同じ式。
        crate::im2col::check_conv_weight_alignment(
            bias_src.is_some(),
            weight.offset(),
            out_shape[2] * out_shape[3],
            w_shape[1] * w_shape[2] * w_shape[3],
        )
        .map_err(map_conv_forward_error)?;
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // 出力は呼び出し元へ escape するため `static_cuda_memory` で確保する。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_buf = mem.alloc_zeroed(&out_shape)?;
        let out_storage = cuda_storage_mut(&mut out_buf, out_numel, "conv2d_forward_device: out")?;
        let (im2col, gemm, ew) = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                Ok((
                    context_cache::cached_im2col(&device)?,
                    context_cache::cached_gemm(&device)?,
                    context_cache::cached_elementwise(&device)?,
                ))
            },
        )?;
        let input_arg = input_full.as_arg();
        self.with_driver_call(&resident_generations, map_conv_forward_error, || {
            im2col.launch_conv2d_forward(
                crate::im2col::ConvForwardArgs {
                    gemm: &gemm,
                    elementwise: &ew,
                    input: &input_arg,
                    in_shape: input.shape(),
                    weight: weight_full,
                    weight_offset: weight.offset(),
                    weight_shape: w_shape,
                    bias: bias_src,
                    params,
                    relu,
                },
                out_storage,
            )
        })?;
        // `download` しない: 同期点は呼び出し元へ集約される（同一ストリーム FIFO）。
        Ok(out_buf)
    }
    /// `conv2d_backward_weight_device_tracked` の本体（イシュー #4503。親 #4487。監査記録
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §23）。dW を `grad[dw_offset..+numel(W)]`、
    /// `db_offset` が `Some` なら db を `grad[db_offset..+Cout]` へ**上書き**する。
    ///
    /// 手順: デバイス → shape の連鎖（CPU 部品 `conv2d_backward_shapes` と同じ意味）→ 要素数の overflow・
    /// `i32` 上限 → grad の範囲（overflow・範囲外・dW と db の重なり。CPU 部品と同じ型・文言）→ 世代・poison →
    /// 空形状（`N == 0`／`Cout == 0` は dW・db を +0.0 で埋める。CPU 部品・Tape・LayerNorm backward の
    /// `rows == 0` と同じ契約）→ ハンドル型・各ストレージの実長と view の範囲 → 整列 → 起動列
    /// （`CudaIm2col::launch_conv2d_backward_weight`）。`Err` のとき `grad` は変えない（起動前の検査で
    /// 弾く）。`download`・`synchronize`・H2D／D2H はしない。ホストへ黙って落とさない。
    fn conv2d_backward_weight_device_core(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
    ) -> Result<(), BackendError> {
        const NAME: &str = "conv2d_backward_weight_device_tracked";
        let (dw_offset, db_offset) = offsets;
        let want = Device::Cuda(self.ordinal);
        for dev in [input.device(), g.device(), grad.device()] {
            if dev != want {
                return Err(BackendError::DeviceMismatch);
            }
        }
        let (w_shape, col_shape) =
            conv_backward_shapes(NAME, input.shape(), g.shape(), None, params)?;
        let w_numel =
            conv_backward_check_sizes(NAME, input.shape(), g.shape(), &w_shape, &col_shape)?;
        let cout = w_shape[0];
        let n_batch = input.shape()[0];
        // grad の範囲（overflow・範囲外・dW と db の重なり）を書き込み前に確かめる。
        let grad_numel = grad.numel();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
        for (off, len) in [(Some(dw_offset), w_numel), (db_offset, cout)] {
            let Some(off) = off else { continue };
            let end = off.checked_add(len).ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "{NAME}: grad offset + length overflowed usize"
                ))
            })?;
            if end > grad_numel {
                return Err(BackendError::InvalidArgument(format!(
                    "{NAME}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_numel})"
                )));
            }
            ranges.push((off, end));
        }
        if let [(a0, a1), (b0, b1)] = ranges[..]
            && a0 < b1
            && b0 < a1
        {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: dW and db ranges overlap in the gradient buffer"
            )));
        }
        let resident_generations = [
            input.buffer().generation(),
            g.buffer().generation(),
            grad.generation(),
        ];

        // `P == 0`（Hout／Wout が 0。例: カーネルがパディング後の入力より大きい）も空の総和で +0.0。
        // k = 0 の GEMM・axis_len = 0 の bias 縮約へは到達させない（CPU/Tape と同じ契約）。
        if n_batch == 0 || cout == 0 || col_shape[3] == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            if cout == 0 {
                // dW・db とも長さ 0。書くものがない（grad のストレージも要らない）。
                return Ok(());
            }
            // `N == 0` または `P == 0`: 総和は空なので dW・db は +0.0（memset。H2D ではない）。
            grad.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let stream = device.stream().clone();
            let storage = cuda_storage_mut(grad, grad_numel, NAME)?;
            return with_conv_grad_views(
                storage,
                (dw_offset, w_numel),
                db_offset.map(|o| (o, cout)),
                |dw, db| {
                    self.with_driver_call(&resident_generations, map_conv_forward_error, || {
                        for mut a in [Some(dw), db].into_iter().flatten() {
                            if a.len() > 0 {
                                a.zero_fill(&stream)?;
                            }
                        }
                        Ok(())
                    })
                },
            )?;
        }

        // `g` の offset が GEMM の整列を満たさない構成は、起動より前に `Unsupported` で拒否する
        // （staging は採らない。所有者決定 2026-11-28）。
        crate::im2col::check_conv_backward_g_alignment(
            crate::im2col::ConvBackwardPart::Weight,
            g.offset(),
            col_shape[3],
            col_shape[2],
            cout / col_shape[1],
        )
        .map_err(map_conv_forward_error)?;
        // ハンドル型・実長・view の範囲は、空形状の早期 return の後で確かめる。
        let input_full = ln_view_storage(&input, input.numel(), NAME, "input")?;
        let g_full = ln_view_storage(&g, g.numel(), NAME, "g")?;
        grad.downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let (im2col, gemm, reduce) = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                Ok((
                    context_cache::cached_im2col(&device)?,
                    context_cache::cached_gemm(&device)?,
                    context_cache::cached_reduce(&device)?,
                ))
            },
        )?;
        let input_arg = input_full.view(input.offset()..input.offset() + input.numel());
        let grad_storage = cuda_storage_mut(grad, grad_numel, NAME)?;
        with_conv_grad_views(
            grad_storage,
            (dw_offset, w_numel),
            db_offset.map(|o| (o, cout)),
            |mut dw, mut db| {
                self.with_driver_call(&resident_generations, map_conv_forward_error, || {
                    im2col.launch_conv2d_backward_weight(
                        crate::im2col::ConvBackwardWeightArgs {
                            gemm: &gemm,
                            reduce: &reduce,
                            input: &input_arg,
                            in_shape: input.shape(),
                            g: g_full,
                            g_offset: g.offset(),
                            g_shape: g.shape(),
                            params,
                        },
                        &mut dw,
                        db.as_mut(),
                    )
                })
            },
        )??;
        // `download` しない: 同期点は呼び出し元へ集約される（同一ストリーム FIFO）。
        Ok(())
    }

    /// `conv2d_backward_input_device_tracked` の本体（イシュー #4503。監査記録 §23）。dX
    /// （`input_shape`・行優先）を新しく確保して返す。手順は dW と同じ（shape の連鎖 → サイズ上限 →
    /// 世代・poison → 空形状〈入力が空、または `N == 0`／`Cout == 0` は +0.0 の確保だけ返す。Tape の
    /// col2im(0) と bit 一致〉→ ハンドル型・範囲 → 整列 → 出力確保 → 起動列）。
    fn conv2d_backward_input_device_core(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        const NAME: &str = "conv2d_backward_input_device_tracked";
        let want = Device::Cuda(self.ordinal);
        if weight.device() != want || g.device() != want {
            return Err(BackendError::DeviceMismatch);
        }
        let (w_shape, col_shape) =
            conv_backward_shapes(NAME, input_shape, g.shape(), Some(weight.shape()), params)?;
        conv_backward_check_sizes(NAME, input_shape, g.shape(), &w_shape, &col_shape)?;
        let n_batch = input_shape[0];
        let cout = w_shape[0];
        let in_numel = input_shape.iter().product::<usize>();
        let resident_generations = [weight.buffer().generation(), g.buffer().generation()];

        // `P == 0` も dx は +0.0（出力が空で入力へ寄与しない）。col2im・GEMM へは到達させない。
        if in_numel == 0 || n_batch == 0 || cout == 0 || col_shape[3] == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(input_shape)?;
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(empty);
        }

        crate::im2col::check_conv_backward_g_alignment(
            crate::im2col::ConvBackwardPart::Input,
            g.offset(),
            col_shape[3],
            col_shape[2],
            cout / col_shape[1],
        )
        .map_err(map_conv_forward_error)?;
        let weight_full = ln_view_storage(&weight, weight.numel(), NAME, "weight")?;
        let g_full = ln_view_storage(&g, g.numel(), NAME, "g")?;
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // 出力は呼び出し元へ escape するため `static_cuda_memory` で確保する。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_buf = mem.alloc_zeroed(input_shape)?;
        let out_storage =
            cuda_storage_mut(&mut out_buf, in_numel, "conv2d_backward_input_device: out")?;
        let (im2col, gemm) = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                Ok((
                    context_cache::cached_im2col(&device)?,
                    context_cache::cached_gemm(&device)?,
                ))
            },
        )?;
        self.with_driver_call(&resident_generations, map_conv_forward_error, || {
            im2col.launch_conv2d_backward_input(
                crate::im2col::ConvBackwardInputArgs {
                    gemm: &gemm,
                    weight: weight_full,
                    weight_offset: weight.offset(),
                    weight_shape: weight.shape(),
                    g: g_full,
                    g_offset: g.offset(),
                    g_shape: g.shape(),
                    input_shape,
                    params,
                },
                out_storage,
            )
        })?;
        // `download` しない: 同期点は呼び出し元へ集約される（同一ストリーム FIFO）。
        Ok(out_buf)
    }
    /// `linear_forward_device`／`linear_forward_device_into_tracked` が共有する入力検査
    /// （デバイス・rank・shape・bias・活性化・`k == 0`）。戻り値は `(m, k, n, act_relu)`。
    /// 検査の内容と順序は #3205 以前の `linear_forward_device` 本体と同一（切り出しのみ）。
    fn linear_forward_validate(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<(usize, usize, usize, bool), BackendError> {
        if a.device() != Device::Cuda(self.ordinal) || w.device() != Device::Cuda(self.ordinal) {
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
            if b.device() != Device::Cuda(self.ordinal) {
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
            // `Activation` は `#[non_exhaustive]`。CPU 実装・
            // `gemm_bias_act` と同じ方針で未知 variant を黙って恒等関数
            // として扱わず明示的に拒否する。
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
        Ok((m, k, n, act_relu))
    }
    /// `gemm_resident_rhs`／`gemm_resident_rhs_act` の共通本体（#3202）。
    /// `act_relu` を GEMM epilogue へ渡す以外は #1022・#1023 の実装そのまま
    /// （検査順序・poison／generation 検査・エラー文言を変えない）。
    fn gemm_resident_rhs_impl(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act_relu: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Cuda(self.ordinal) {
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
            if b.device() != Device::Cuda(self.ordinal) {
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
            // `in_features == 0` を構築時に拒否するため、この分岐は
            // `Sequential` 経由の forward では到達しない
            // （`tensor-core::backend_ops::BackendOps::gemm_resident_rhs`
            // doc 参照）。CPU 参照実装のようにホスト側 epilogue のみで
            // 済ませるには resident `bias` を download する必要があり、
            // それは本メソッドが排除する対象の D2H そのものになるため、
            // フォールバックを設けず型付きエラーで拒否する。
            return Err(BackendError::InvalidArgument(
                "gemm_resident_rhs: k == 0 is unreachable via Linear::new (in_features == 0 is \
                 rejected at construction); a host epilogue fallback would require downloading \
                 the resident bias, defeating the zero-D2H contract this method exists for"
                    .to_string(),
            ));
        }
        if m == 0 || n == 0 {
            // 早期 return でも poison 状態は fail-closed に検査する
            // （Cursor Bugbot 指摘・PR #1064 追補: 空入力の早期 return は
            // driver へ触れないため、begin_driver_call の poison 検査を明示的に
            // 経由しないと poison 済み ordinal でも「空 step」相当が黙って
            // 成功してしまう）。世代も通常経路（`resident_generations`。
            // 本関数下部参照）と同じ `w`／`bias` の generation を渡す
            // （codex-review P1 指摘・PR #1064 追補: 空スライスのままだと
            // `invalidate` 後の旧世代 `w`／`bias` ビューがこの分岐だけ
            // `StaleDeviceGeneration` を経由せず成功してしまい、「旧世代は
            // 全て拒否する」という公開エラー契約を経路依存に破る）。
            let empty_shape_generations = [
                Some(w.buffer().generation()),
                bias.map(|b| b.buffer().generation()),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &empty_shape_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Tensor::new(Vec::new(), &[m, n]).map_err(BackendError::ShapeMismatch);
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_full) = w_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_view = w_full.view(w.offset()..w.offset() + w.numel());
        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<CudaBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset(), b.numel()))
            })
            .transpose()?;
        let bias_view = match &bias_handle {
            Some((h, offset, numel)) => {
                let Some(full) = h.storage.as_ref() else {
                    return Err(BackendError::DeviceAllocationFailed(
                        "gemm_resident_rhs: bias buffer has numel > 0 but no device allocation"
                            .into(),
                    ));
                };
                Some(full.view(*offset..*offset + *numel))
            }
            None => None,
        };

        // `w`（・`bias`）はデバイス常駐のまま渡す唯一の入力（`a` はこの
        // 呼び出し内で毎回アップロードし直すため世代を跨がない。イシュー
        // #1013 設計文書 §9 item 7）。
        let resident_generations = [
            Some(w.buffer().generation()),
            bias.map(|b| b.buffer().generation()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        // `device_handle_raw`（キャッシュミス時の `CudaDevice::new`）自体も
        // poison 検査・観測の対象に含める（codex-review P0 指摘・PR #1064
        // 追補・`ops.rs:147` 相当: `device_handle()` を `with_driver_call`
        // より前に呼ぶと、poison 済み ordinal でも拒否前に driver 初期化が
        // 走ってしまう）。
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = CudaMemory::new(&device);
        let a_dev_buf = mem.upload(a)?;
        let a_handle = a_dev_buf
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_storage) = a_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let a_arg = a_storage.as_arg();

        let mut c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_storage) = c_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_rhs: output buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let mut c_arg = c_storage.as_arg_mut();

        // キャッシュ構築（`cached_gemm`）自体の driver 呼び出し（NVRTC
        // コンパイル・モジュールロード）も同じ観測対象とする（Cursor
        // Bugbot 指摘・PR #1064 追補: cold-cache 構築中の sticky エラーが
        // 観測なしで消費され fail-open になっていた）。
        let gemm = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                gemm.launch_tiled_bias_act_f32_resident(
                    &a_arg,
                    &w_view,
                    bias_view.as_ref(),
                    act_relu,
                    &mut c_arg,
                    m as u32,
                    n as u32,
                    k as u32,
                )
            },
        )?;

        mem.download(&c_dev_buf)
    }

    /// GEMM 本体（f32）の FP32 厳密経路（`run_tiled_f32`）のみを実行する
    /// 内部ヘルパー。`crate::precision::gemm_precision()` の状態に
    /// 関わらず常に FP32 厳密で計算する（`Tf32`／`Tf32x3` いずれの
    /// opt-in モードも一切見ない）。
    ///
    /// `gemm`（公開経路。opt-in 時は `Tf32`／`Tf32x3` へ分岐しうる）・
    /// `gemm_bias_act`
    /// の `ComposedFallback`（非融合合成経路）・
    /// `BackendOps::gemm_fp32_strict`（`dyn BackendOps` 経由の学習経路
    /// 向け入口。イシュー #1211 codex-review 指摘・PR #1223）の 3 者から
    /// 呼ばれる。いずれも `self.gemm(a, b)` を直接呼ぶと `gemm` 側の TF32
    /// 分岐へ意図せず波及し、`crate::precision` モジュール冒頭コメントの
    /// 契約（「適用範囲は `CudaBackendOps::gemm`（素の f32 GEMM）のみ」）
    /// に反するため、必ずこのヘルパーを経由する（`gemm_bias_act` は
    /// codex-review 指摘・PR #1091 で同様の理由により導入済み）。
    ///
    /// イシュー #1214: 片側オペランドが dense な転置 view（
    /// [`dense_transposed_view`] が `Some` を返す形状）と判定できる場合、
    /// `Tensor::contiguous()` の再パックコピーを経由せず
    /// `gemm::CudaGemm::run_tiled_f32_nt`／`run_tiled_f32_tn`（GPU 側 smem
    /// 転置カーネルで転置してから既存 NN GEMM カーネルへ渡す）へ直接
    /// 渡す（CPU 版 #1213 と同型の判定・分岐）。両方転置（TT）・判定
    /// 不能（一般 stride・broadcast 等）・転置カーネル自体が使用不能
    /// （`new` 時のコンパイル失敗）な環境は従来どおり両オペランドを
    /// `contiguous()` で実体化し `run_tiled_f32` を呼ぶ（フォールバック
    /// でオペランドを再パックした回数は [`GEMM_HOST_REPACK_COUNT`] へ
    /// 計上する。`docs/matmul-vjp-zero-copy-decision.md` §4.3）。
    fn gemm_fp32_strict_impl(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0] as u32, a.shape()[1] as u32);
        let n = b.shape()[1] as u32;

        let gemm = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gemm(&device)
            },
        )?;

        // 転置カーネル自体が使用不能（`CudaGemm::new` 時のコンパイル
        // 失敗）な環境では NT/TN 判定結果に関わらず常に従来経路へ
        // フォールバックする（`transpose_smem_f32_available` は driver
        // 呼び出しを伴わない静的照会のため `with_driver_call` の外で
        // 判定してよい。`tiled_f32_kernel_for` 等の可用性照会 API と
        // 同じ扱い）。
        let out = if gemm.transpose_smem_f32_available() {
            match (dense_transposed_view(a), dense_transposed_view(b)) {
                // TN: a は転置格納（at: 論理形状 [k,m] 行優先）、b は通常。
                // `crate::transpose::transpose_rows_fit_grid_y_limit(k)` は
                // `run_tiled_f32_tn` 内の `transpose_to_pooled(at_dev, k, m)`
                // が構築する grid.y（`k.div_ceil(TRANSPOSE_TILE)`）が CUDA の
                // グリッド次元上限を超えないことの事前検査（イシュー #1214
                // codex-review 指摘）。超過する場合は NN 経路（この制約を
                // 受けない）へフォールバックする。
                (Some(at), None) if crate::transpose::transpose_rows_fit_grid_y_limit(k) => {
                    if !b.is_contiguous() {
                        GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
                    }
                    let b_owned = b.contiguous();
                    let b_slice = b_owned.as_slice().ok_or_else(|| {
                        BackendError::KernelLaunchFailed("gemm: rhs not contiguous".into())
                    })?;
                    self.with_driver_call(
                        &[],
                        |e| BackendError::KernelLaunchFailed(e.to_string()),
                        || gemm.run_tiled_f32_tn(at, b_slice, m, n, k),
                    )?
                }
                // NT: b は転置格納（bt: 論理形状 [n,k] 行優先）、a は通常。
                // 事前検査は上記 TN 分岐と同型で、対象は
                // `run_tiled_f32_nt` 内の `transpose_to_pooled(bt_dev, n, k)`
                // が構築する grid.y（`n.div_ceil(TRANSPOSE_TILE)`）。
                (None, Some(bt)) if crate::transpose::transpose_rows_fit_grid_y_limit(n) => {
                    if !a.is_contiguous() {
                        GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
                    }
                    let a_owned = a.contiguous();
                    let a_slice = a_owned.as_slice().ok_or_else(|| {
                        BackendError::KernelLaunchFailed("gemm: lhs not contiguous".into())
                    })?;
                    self.with_driver_call(
                        &[],
                        |e| BackendError::KernelLaunchFailed(e.to_string()),
                        || gemm.run_tiled_f32_nt(a_slice, bt, m, n, k),
                    )?
                }
                _ => self.gemm_fp32_strict_fallback(&gemm, a, b, m, n, k)?,
            }
        } else {
            self.gemm_fp32_strict_fallback(&gemm, a, b, m, n, k)?
        };
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::gemm_fp32_strict_impl`] の従来経路（両オペランドを
    /// `contiguous()` で実体化してから `run_tiled_f32` を呼ぶ）。TT
    /// （両方転置）・判定不能形状・転置カーネル使用不能環境の 3 通り
    /// から共通で呼ばれる（イシュー #1214）。
    fn gemm_fp32_strict_fallback(
        &self,
        gemm: &crate::gemm::CudaGemm,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, BackendError> {
        if !a.is_contiguous() {
            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        }
        if !b.is_contiguous() {
            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        }
        // `run_tiled_f32` は contiguous な `&[f32]` を要求する（CPU 実装と
        // 同じ契約。`ops.rs`（backend-cpu）参照）。
        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: lhs not contiguous".into()))?;
        let b_slice = b_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: rhs not contiguous".into()))?;
        self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || gemm.run_tiled_f32(a_slice, b_slice, m, n, k),
        )
    }

    /// [`BackendOps::gemm_batched_fp32_strict`] の CUDA 実体（イシュー
    /// #1716）。常に FP32 厳密（`crate::precision::gemm_precision()` を
    /// 一切参照しない。`gemm_fp32_strict_impl` と同じ契約）で計算する。
    ///
    /// rank 2 同士（`plan.batch_shape()` が空）は
    /// [`Self::gemm_fp32_strict_impl`] へ直接委譲する（既定合成実装と
    /// 同じ「rank 2 入力は 2 次元入口と bit 同一」契約）。rank≥3 は
    /// [`fandhe_ai_tensor_core::normalize_batched_operand`]（既定合成
    /// 実装・CPU オーバーライドと共有する単一情報源）でオペランドを
    /// `[B, m, k]`／`[B, k, n]` contiguous へ正規化したうえで
    /// [`crate::gemm::CudaGemm::run_tiled_f32_batched`]（H2D 2 回・出力
    /// 確保 1 回・バッチループ起動・D2H 1 回の「バッチループ方式」）
    /// を呼ぶ。
    ///
    /// 正規化された `a_norm`／`b_norm` は常に contiguous（バッチ 1 件
    /// あたり `m*k`／`k*n` 要素）のため、正規化そのもの（`contiguous()`
    /// が noop の場合を含む）で発生した再パックは
    /// [`GEMM_HOST_REPACK_COUNT`] へ計上しない——per-batch 委譲
    /// （既定合成実装・`gemm_fp32_strict_impl` のバッチループ版）でも
    /// 各バッチの `a_i`／`b_i` は常に contiguous であり同カウンタを
    /// 発火させないため、精度モード・バックエンド間で可観測性を揃える
    /// （`gemm_batched` オーバーライドの doc コメントも同じ注記を持つ）。
    fn gemm_batched_fp32_strict_impl(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let plan = fandhe_ai_tensor_core::batched_matmul_plan(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;

        if plan.batch_shape().is_empty() {
            return self.gemm_fp32_strict_impl(a, b);
        }

        let (m, k, n) = (plan.m(), plan.k(), plan.n());
        let batch_len: usize = plan.batch_shape().iter().product();

        let total = fandhe_ai_tensor_core::checked_gemm_batched_output_len(batch_len, m, n)
            .map_err(BackendError::ShapeMismatch)?;
        // 出力要素数が 0 なら空テンソルで確定するため、H2D・カーネル
        // 起動を回避する（既定合成実装・CPU オーバーライドと同じ早期
        // return。巨大な `batch_len` と空軸の組合せによるハング回避）。
        if total == 0 {
            return Tensor::new(Vec::new(), &plan.out_shape()).map_err(BackendError::ShapeMismatch);
        }

        let a_norm = fandhe_ai_tensor_core::normalize_batched_operand(a, plan.batch_shape(), m, k)?;
        let b_norm = fandhe_ai_tensor_core::normalize_batched_operand(b, plan.batch_shape(), k, n)?;
        let a_slice = a_norm.as_slice().ok_or_else(|| {
            BackendError::InvalidArgument(
                "gemm_batched_fp32_strict: normalized lhs is not contiguous (contract violation)"
                    .into(),
            )
        })?;
        let b_slice = b_norm.as_slice().ok_or_else(|| {
            BackendError::InvalidArgument(
                "gemm_batched_fp32_strict: normalized rhs is not contiguous (contract violation)"
                    .into(),
            )
        })?;

        let (m_u32, n_u32, k_u32) = (
            u32::try_from(m).map_err(|_| {
                BackendError::InvalidArgument(format!(
                    "gemm_batched_fp32_strict: m={m} exceeds u32"
                ))
            })?,
            u32::try_from(n).map_err(|_| {
                BackendError::InvalidArgument(format!(
                    "gemm_batched_fp32_strict: n={n} exceeds u32"
                ))
            })?,
            u32::try_from(k).map_err(|_| {
                BackendError::InvalidArgument(format!(
                    "gemm_batched_fp32_strict: k={k} exceeds u32"
                ))
            })?,
        );

        let gemm = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gemm(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || gemm.run_tiled_f32_batched(a_slice, b_slice, batch_len, m_u32, n_u32, k_u32),
        )?;
        Tensor::new(out, &plan.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::gemm_fp32_strict_into`]／[`BackendOps::
    /// gemm_fp32_strict_into_tracked`] 共通の検証・ディスパッチ本体
    /// （イシュー #1559。`backend-metal::ops::
    /// MetalBackendOps::gemm_fp32_strict_into_impl` と同型の二重化回避
    /// パターンだが、CUDA には Metal のような共有コマンドバッファ
    /// バッチング問題がないため `token` 引数は持たない——
    /// [`BackendOps::gemm_fp32_strict_into_tracked`] のトレイト側 doc
    /// 「CUDA は既定のままでよい」参照。実際に `_tracked` 側の
    /// オーバーライドは本メソッドへ委譲するだけの薄い明示委譲であり、
    /// `context_cache` のポイズン検査（`begin_driver_call`／
    /// `observe_cuda_result`）は本メソッド自身が呼び出しごとに同期的に
    /// 完結させる）。
    ///
    /// NT/TN 以外（NN・TT・分類不能形状・退化形状・転置カーネル使用
    /// 不能環境）は `Unsupported` を返さず、ホスト経路
    /// `gemm_fp32_strict`（trait 契約上 `Self::gemm_fp32_strict_impl` と
    /// bit 同一）の戻り値を `CudaMemory::upload_into` で `out` へ
    /// 書き込むフォールバックにする（`backend-metal` の同名フォール
    /// バックと同じ理由——`DeviceParamStore::fill_resident_weight_grad`
    /// は最初の `Unsupported` でストア全体の `resident_grad_capability`
    /// を `Some(false)` にキャッシュするため、形状単位で `Unsupported`
    /// を返すと同一 backward 内で先に成功済みの resident slot が読めなく
    /// なる〈`MissingGradient`〉）。
    ///
    /// # bias 勾配縮約（イシュー #3204）
    ///
    /// `bias = Some((bias_offset, n))` のとき、NT/TN 経路は GEMM が読む
    /// `g` の device バッファを再利用して `reduce_sum_axis_f32`（汎用軸版。
    /// 1 スレッド = 1 出力・`double` 逐次加算・最後に 1 回 `float`）を同じ
    /// ストリームへ積み、同期 1 回で weight・bias を `out` へ書く（ホスト
    /// 縮約と `upload_into` が不要になる）。NN/TT・分類不能・退化形状は
    /// weight を従来のフォールバックで書いたうえで、bias もホスト `f64` 逐次
    /// 和で計算して `upload_into` する（常に `Ok(true)`。`Unsupported` を
    /// 返さない契約は不変）。戻り値は bias を書いたか。
    fn gemm_fp32_strict_into_impl(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        // codex-review 指摘（PR #1569）対応: capture 中の拒否は
        // NT/TN 経路の `with_sync_point_call`（後続）だけでなく、本関数
        // 全体の共通入口でも行う。NN/TT・分類不能・退化形状はフォール
        // バック（`gemm_fp32_strict` → `run_tiled_f32` 系）へ進み、
        // そちらは内部で `Self::with_driver_call`（`gemm.rs` 側。
        // capture 中でも同一スレッドなら通す設計）経由の同期的な
        // D2H readback（`clone_dtoh` 相当）を伴う——このホスト
        // ブロッキング読み出しは capture 対象にできない（グラフに記録
        // できるのは driver 呼び出しの列であり、ホスト側の同期完了待ちは
        // 記録できない）ため、そもそも `with_sync_point_call` を経由
        // しない分岐が存在する。加えて NT/TN 経路自体も、`cached_gemm`
        // 取得（後続の `with_driver_call`）や NT/TN 判定用の
        // `dense_transposed_view`／`contiguous()` 呼び出しより後で
        // ようやく `with_sync_point_call` に到達するため、それより前の
        // 区間（判定自体は driver 非依存だが `cached_gemm` の
        // `with_driver_call` は driver に触れる）で capture 状態を
        // 分岐ごとに個別判定するのではなく、最初の driver 呼び出しより
        // 前の本関数入口 1 箇所で一律拒否する（`docs/
        // backend-cuda-async-execution-design.md` §15「同期点は driver
        // 操作前に拒否する」契約）。`context_cache::
        // is_capturing_on_current_thread` は driver に触れない純粋な
        // レジストリ照会（`begin_sync_point_call` 内部と同じ判定）。
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(BackendError::Unsupported(
                "cuda graph capture: gemm_fp32_strict_into is a host synchronization point and \
                 cannot be captured"
                    .into(),
            ));
        }

        if out.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let _ = out_shape; // shape 検証のみに使用（`gemm_fp32_strict_into` の CPU/Metal 実装と同型）

        // REQ-8「カーネル側の手動境界チェックを省略しない」・OWASP A03:
        // `out_offset + m*n` を `checked_mul`/`checked_add` で検査し、
        // `out.numel()` を超える書き込みを driver 呼び出し（NT/TN 判定・
        // カーネル起動）より前に拒否する。
        validate_gemm_bias_write_ranges(m, n, out_offset, out.numel(), bias)?;
        let end = out_offset + m * n; // 上の検証で overflow しないことを確認済み。

        // 退化形状ガード（`m == 0 || n == 0 || k == 0`）は分類（NT/TN
        // 判定）を行わず直接フォールバックへ進む。理由: `dense_
        // transposed_view(t)` は `t` 自身の shape が 0 次元を含む場合
        // `None` を返す実装のため、`m == 0` のとき
        // `dense_transposed_view(a)` が `None` になる一方で
        // `dense_transposed_view(b)`（`b` は shape `[k, n]` で `k`／`n`
        // が非ゼロなら非退化）が `Some` を返しうる——`(None, Some(bt))`
        // という NT パターンに誤って一致しうる（`n == 0` も対称的に
        // TN パターンへの誤一致を起こしうる）。`k == 0` 自体は
        // `launch_tiled_f32_nt_into`／`_tn_into` 側に `zero_fill`
        // （`CudaArgMut::zero_fill`）による正しい処理があるが、`m == 0`
        // ／`n == 0` にはこの誤分類を吸収する手段がないため、3 条件を
        // まとめて一律フォールバックへ回し個別のゼロ埋め分岐を持たない
        // ようにする（フォールバックの `gemm_fp32_strict` 自身が
        // `run_tiled_f32_nt`／`_tn`／`run_tiled_f32` いずれの経路でも
        // `m==0||n==0`／`k==0` を正しく処理する）。
        if m != 0 && n != 0 && k != 0 {
            let gemm = self.with_driver_call(
                &[],
                |e| BackendError::CudaUnavailable(e.to_string()),
                || {
                    let device = self.device_handle_raw()?;
                    context_cache::cached_gemm(&device)
                },
            )?;

            let reduce = match bias {
                Some(_) => Some(self.with_driver_call(
                    &[],
                    |e| BackendError::CudaUnavailable(e.to_string()),
                    || {
                        let device = self.device_handle_raw()?;
                        context_cache::cached_reduce(&device)
                    },
                )?),
                None => None,
            };

            if gemm.transpose_smem_f32_available() {
                let (m32, n32, k32) = (m as u32, n as u32, k as u32);
                match (dense_transposed_view(a), dense_transposed_view(b)) {
                    (Some(at), None) if crate::transpose::transpose_rows_fit_grid_y_limit(k32) => {
                        if !b.is_contiguous() {
                            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
                        }
                        let b_owned = b.contiguous();
                        let b_slice = b_owned.as_slice().ok_or_else(|| {
                            BackendError::KernelLaunchFailed(
                                "gemm_fp32_strict_into: rhs not contiguous".into(),
                            )
                        })?;
                        let out_gen = out.generation();
                        let out_handle = out
                            .downcast_handle_mut::<CudaBufferHandle>()
                            .ok_or(BackendError::DeviceMismatch)?;
                        let storage = out_handle.storage.as_mut().ok_or_else(|| {
                            BackendError::DeviceAllocationFailed(
                                "gemm_fp32_strict_into: out buffer has numel > 0 but no device \
                                 allocation"
                                    .into(),
                            )
                        })?;
                        return self
                            .with_sync_point_call(
                                &[out_gen],
                                "gemm_fp32_strict_into",
                                |e| BackendError::KernelLaunchFailed(e.to_string()),
                                || {
                                    with_weight_and_bias_views(
                                        storage,
                                        out_offset..end,
                                        bias_target(bias, reduce.as_deref(), n),
                                        |c_arg, bias_t| {
                                            gemm.launch_tiled_f32_tn_into(
                                                at, b_slice, c_arg, m32, n32, k32, bias_t,
                                            )
                                        },
                                    )
                                },
                            )
                            .map(|()| bias.is_some());
                    }
                    (None, Some(bt)) if crate::transpose::transpose_rows_fit_grid_y_limit(n32) => {
                        if !a.is_contiguous() {
                            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
                        }
                        let a_owned = a.contiguous();
                        let a_slice = a_owned.as_slice().ok_or_else(|| {
                            BackendError::KernelLaunchFailed(
                                "gemm_fp32_strict_into: lhs not contiguous".into(),
                            )
                        })?;
                        let out_gen = out.generation();
                        let out_handle = out
                            .downcast_handle_mut::<CudaBufferHandle>()
                            .ok_or(BackendError::DeviceMismatch)?;
                        let storage = out_handle.storage.as_mut().ok_or_else(|| {
                            BackendError::DeviceAllocationFailed(
                                "gemm_fp32_strict_into: out buffer has numel > 0 but no device \
                                 allocation"
                                    .into(),
                            )
                        })?;
                        return self
                            .with_sync_point_call(
                                &[out_gen],
                                "gemm_fp32_strict_into",
                                |e| BackendError::KernelLaunchFailed(e.to_string()),
                                || {
                                    with_weight_and_bias_views(
                                        storage,
                                        out_offset..end,
                                        bias_target(bias, reduce.as_deref(), n),
                                        |c_arg, bias_t| {
                                            gemm.launch_tiled_f32_nt_into(
                                                a_slice, bt, c_arg, m32, n32, k32, bias_t,
                                            )
                                        },
                                    )
                                },
                            )
                            .map(|()| bias.is_some());
                    }
                    _ => {}
                }
            }
        }

        // フォールバック（NN・TT・分類不能形状・退化形状・転置カーネル
        // 使用不能環境）: `Unsupported` を返さず常に正しい結果を書き込む
        // （`gemm_fp32_strict`〈内部で自身の poison/世代検査・NT/TN 判定・
        // repack 計上を完結する〉→ `CudaMemory::upload_into`〈H2D。
        // `gemm_resident_lhs` のフォールバックと同型で新規 `DeviceBuffer`
        // を escape させない〉）。
        // all-or-nothing（トレイト契約: エラー時は weight・bias 両レンジとも
        // 未変更）: 失敗しうる計算・検査（GEMM、bias のホスト縮約、書き込み
        // レンジ検査）を **いずれの書き込みよりも前に** すべて済ませ、書き込み
        // 段階には H2D のデバイス障害以外の失敗要因を残さない（PR #3464
        // レビュー指摘）。bias（イシュー #3204）は非 NT/TN 経路でも
        // `Ok(true)` を保つためホスト `f64` 逐次和
        // （`autodiff::eval::reduce_bias_grad_rows` と同一契約。`k == 1` は
        // 直接コピーで `-0.0` を保つ）で縮約する。
        let bias_contribution = match bias {
            Some((bias_offset, _)) => {
                let b_owned = b.contiguous();
                let b_slice = b_owned.as_slice().ok_or_else(|| {
                    BackendError::KernelLaunchFailed(
                        "gemm_fp32_strict_into: bias reduce source not contiguous".into(),
                    )
                })?;
                let contribution = reduce_bias_grad_rows_dense(b_slice, k, n);
                let contribution =
                    Tensor::new(contribution, &[n]).map_err(BackendError::ShapeMismatch)?;
                let bias_end = bias_offset.checked_add(n).ok_or_else(|| {
                    BackendError::InvalidArgument(
                        "gemm_fp32_strict_into: bias_offset + n overflowed usize".into(),
                    )
                })?;
                if bias_end > out.numel() {
                    return Err(BackendError::InvalidArgument(format!(
                        "gemm_fp32_strict_into: bias range [{bias_offset}, {bias_end}) exceeds \
                         out buffer length {}",
                        out.numel()
                    )));
                }
                Some((bias_offset, contribution))
            }
            None => None,
        };
        let result = self.gemm_fp32_strict(a, b)?;
        let device = self.with_driver_call(
            &[out.generation()],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = CudaMemory::new(&device);
        mem.upload_into(&result, out, out_offset)?;
        let Some((bias_offset, contribution)) = bias_contribution else {
            return Ok(false);
        };
        mem.upload_into(&contribution, out, bias_offset)?;
        Ok(true)
    }

    /// 指定した `ordinal` に対応する `CudaBackendOps` を構築する。
    /// 構築自体は driver 初期化を行わないため常に成功する（実際の
    /// driver 呼び出しは各メソッドが `Self::device_handle`（`context_cache`
    /// 経由）を呼んだ時点）。
    pub fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    /// `context_cache::cached_device` を経由してデバイスハンドルを取得
    /// する（イシュー #929。プロセス内キャッシュのヒット時は
    /// `CudaContext::new` を再実行しない）。driver 不在・初期化失敗は
    /// `BackendError::CudaUnavailable` へ変換する（panic 回避ゲートは
    /// `CudaDevice::new` 内部で完結する。`device.rs` 参照）。
    ///
    /// **poison 検査を経由しない**（codex-review P0 指摘・PR #1064 追補・
    /// `ops.rs:147` 相当: `device_handle()` はキャッシュミス時に
    /// `CudaDevice::new` を呼び実際に driver を操作するが、これを
    /// `with_driver_call`（`begin_driver_call` によるポイズン検査を含む）
    /// より前に呼ぶと、poison 済み ordinal でも拒否前に driver 操作が
    /// 走ってしまい、その失敗も観測されない）。そのため本メソッドは
    /// [`Self::memory_ops`]／[`Self::device_memory_pool_stats`] という
    /// 「driver へは触れず `Option` で fail-safe に縮退する」経路専用に
    /// 限定して使い、driver を実際に操作する演算（`gemm`／`elementwise`
    /// 等）は [`Self::device_handle_raw`] を `with_driver_call` の
    /// クロージャ内部から呼ぶ（poison 検査の後）。
    fn device_handle(&self) -> Result<Arc<CudaDevice>, BackendError> {
        self.device_handle_raw()
            .map_err(|e: CudaError| BackendError::CudaUnavailable(e.to_string()))
    }

    /// `resources` から [`SegmentResource`] 列を導出する（イシュー
    /// #1349）。`captured_segment_key`（capture 対象キーの新規発行）・
    /// `run_captured_sgd_step_segment`（replay 直前の再検証。codex-review P0
    /// 指摘対応）の双方が同じロジックを使う必要がある——**2 箇所で
    /// アドレス導出ロジックが乖離すると、片方だけを見て再検証が
    /// 「常に一致する」だけの無意味な処理へ形骸化しうる**ため、本関数へ
    /// 一本化する。`numel == 0`（空バッファ）は `addr == 0` とする契約
    /// （`SegmentResource` doc コメント参照）。
    fn segment_resources_for(
        resources: &[&fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>],
        stream: &Arc<cudarc::driver::CudaStream>,
    ) -> Result<Vec<SegmentResource>, BackendError> {
        let mut segment_resources = Vec::with_capacity(resources.len());
        for buf in resources {
            let numel = buf.numel();
            let addr = if numel == 0 {
                0u64
            } else {
                let handle = buf
                    .downcast_handle::<CudaBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)?;
                let storage = handle.storage.as_ref().ok_or_else(|| {
                    BackendError::DeviceAllocationFailed(
                        "segment_resources_for: buffer has numel > 0 but no device allocation"
                            .to_string(),
                    )
                })?;
                // `CudaStorage::Device`／`Managed`（イシュー #1352）の
                // いずれも `cudarc::driver::DevicePtr` を実装するため、
                // graph capture 対象の segment key（アドレス比較による
                // 差し替え検出）は配置に依らず同じ経路で導出できる
                // （`crate::memory::CudaStorage::as_arg` と同じ分岐方針）。
                match storage {
                    CudaStorage::Device(slice) => {
                        let (ptr, _sync) = cudarc::driver::DevicePtr::device_ptr(slice, stream);
                        ptr
                    }
                    CudaStorage::Managed(unified) => {
                        let (ptr, _sync) = cudarc::driver::DevicePtr::device_ptr(unified, stream);
                        ptr
                    }
                }
            };
            segment_resources.push(SegmentResource { addr, numel });
        }
        Ok(segment_resources)
    }

    /// [`Self::device_handle`] の `CudaError` 版。`with_driver_call` の
    /// クロージャ内部（＝ `begin_driver_call` によるポイズン検査の後）から
    /// 呼ぶことで、`CudaDevice::new`（キャッシュミス時の driver 初期化）
    /// 自体も poison 検査・sticky エラー観測の対象に含める
    /// （codex-review P0 指摘・PR #1064 追補）。
    ///
    /// イシュー #1703 で `pub(crate)` へ緩和した（`crate::typed_f16`
    /// の `TypedOps<f16>::gemm` が `Self::with_driver_call` の外側で
    /// `context_cache::cached_gemm_auto` を構築するために呼ぶ。本ファイル
    /// 内の他の呼び出し元・可視性の意味論は変更しない）。
    pub(crate) fn device_handle_raw(&self) -> Result<Arc<CudaDevice>, CudaError> {
        context_cache::cached_device(self.ordinal)
    }

    /// LU 系 3 演算（`linalg_inv`／`linalg_solve`／`linalg_det`。イシュー
    /// #3135）が使う [`crate::linalg::CudaLinalg`] を取得する。デバイス初期化
    /// ・NVRTC 構築も driver 呼び出し境界（`with_driver_call`）の内側に置き、
    /// sticky エラーの観測と Graph capture 排他に参加させる（`mse_loss` と同型）。
    fn cached_linalg_handle(&self) -> Result<Arc<crate::linalg::CudaLinalg>, BackendError> {
        self.with_driver_call(&[], linalg_handle_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_linalg(&device)
        })
    }

    /// 分解系線形代数 3 カーネルのハンドルを取得する（イシュー #3136）。
    /// 初回は NVRTC コンパイル・モジュールロードという driver 呼び出しを伴う
    /// ため、構築も `with_driver_call` の内側に置く（監査記録 不変条件 (d)。
    /// `run_scan` と同じ構築・実行の 2 段構成）。
    fn linalg_factor_handle(&self) -> Result<Arc<crate::linalg::CudaLinalgFactor>, BackendError> {
        self.with_driver_call(&[], linalg_handle_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_linalg_factor(&device)
        })
    }

    /// `Self::cumsum`／`cumprod`（イシュー #1740）の共通骨格。`dim` を
    /// [`reduce_out_shape`] で再検査し、`.contiguous()`（内部で
    /// `numel()` の無検査乗算を呼ぶ）より前に要素数積のオーバーフロー
    /// を検査（`gather`／`unique` と同じ `checked_shape_numel` 適用
    /// 方針）してから `outer`／`axis_len`／`inner`（`backend-cpu::scan`
    /// と同一の lane 分解）を導出し `scan::CudaScan` へ委譲する。
    /// `shape` の要素数が 0（いずれかの軸が 0）の場合は GPU 起動なしで
    /// 空テンソルを返す（`checked_shape_numel` は 0 を含む shape でも
    /// 中間積オーバーフローの恐れがあるため、この早期リターンを先に
    /// 行う。`backend-cpu::scan::cumsum`／`cumprod` と同じ順序）。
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
        checked_shape_numel(&shape).map_err(BackendError::ShapeMismatch)?;
        let outer: usize = shape[..dim].iter().product();
        let axis_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("cumsum/cumprod: input not contiguous".into())
        })?;

        let s = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_scan(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_scan_error, || match kind {
            ScanOpKind::Sum => s.run_cumsum_f32(x_slice, outer, axis_len, inner),
            ScanOpKind::Prod => s.run_cumprod_f32(x_slice, outer, axis_len, inner),
        })?;
        Tensor::new(out, &shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps` の各公開メソッドが唯一の driver 呼び出し境界として
    /// 使う共通ヘルパー（イシュー #1013 設計文書 §9 item 7・9。PR #1064
    /// の Phase C 結線。`memory.rs::CudaMemory::with_driver_call` と同じ
    /// 設計）。
    ///
    /// `context_cache::begin_driver_call` を演算入口で 1 回だけ呼び
    /// （`resource_generations` には当該演算が読み書きするデバイス常駐
    /// バッファ〈`DeviceBuffer`／`DeviceBufferView`〉の
    /// [`fandhe_ai_tensor_core::buffer::DeviceBuffer::generation`] を渡す。
    /// ホスト `Tensor` のみを読み書きする演算〈`gemm`／`add`／`relu` 等〉
    /// には検査対象の既存デバイス常駐バッファがないため空スライスでよく、
    /// これは検査を省略する fail-open ではなく「1 回の呼び出し内で
    /// 完結し、跨ぐ世代が存在しない」ことに対応する）、`f` の内部で
    /// `gemm.rs`／`elementwise.rs`／`softmax.rs`／`rmsnorm.rs`／`sgd.rs`
    /// が行う 1 回以上の driver 呼び出しの結果（`?` で直結しているため
    /// 呼び出し元まで伝播する `CudaError` は常に最初に失敗した 1 回を
    /// 表す）を `observe_cuda_result` で観測し、sticky エラーなら
    /// ordinal を poison する。
    ///
    /// **cold-cache 構築も同じ境界に含める**（Cursor Bugbot 指摘・
    /// PR #1064 追補）: `context_cache::cached_gemm`／`cached_elementwise`／
    /// `cached_rmsnorm`／`cached_softmax`／`cached_sgd` はキャッシュミス時
    /// （初回呼び出し、または将来 `invalidate` が新世代のコンテキストを
    /// 再構築した直後）に NVRTC コンパイル・モジュールロードという実際の
    /// driver 呼び出しを行う。この構築呼び出しを `with_driver_call` の
    /// 外側（`device_handle()` 直後）で素通しに実行すると、構築中に
    /// sticky エラーが発生しても観測されず ordinal が poison されない
    /// まま fail-open になる（構築失敗自体はキャッシュされず毎回
    /// 再試行されるため、poison されない限りこの経路は永久に「観測なしで
    /// 消費される」窓になる）。各呼び出し元は `cached_*` 取得自体も
    /// 本ヘルパーで包む（`f` に `context_cache::cached_gemm(&device)` 等を
    /// 渡す）ことでこの窓を閉じる。`resource_generations` は続く実行部と
    /// 同じ値を渡し（`begin_driver_call` は世代不一致以外の目的では
    /// 副作用を持たないため二重に渡しても安全）、構築用のトークンと
    /// 実行用のトークンは別個に取得・解放する。
    ///
    /// イシュー #1703 で `pub(crate)` へ緩和した（`crate::typed_f64`／
    /// `crate::typed_f16` が同じ driver 呼び出し境界を再利用するため）。
    pub(crate) fn with_driver_call<T>(
        &self,
        resource_generations: &[u64],
        map: impl FnOnce(CudaError) -> BackendError,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, BackendError> {
        let token = context_cache::begin_driver_call_waiting(
            self.ordinal,
            resource_generations,
            context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
        )?;
        context_cache::observe_cuda_result(self.ordinal, &token, f()).map_err(map)
    }

    /// [`Self::with_driver_call`] と同じだが、CUDA Graph capture 中
    /// （イシュー #1349・`docs/backend-cuda-graph-step-capture-design.md`
    /// §4.2）は driver に触れる前に拒否する（`context_cache::
    /// begin_sync_point_call`。`memory.rs::CudaMemory::
    /// with_sync_point_call` と同型で、`CudaBackendOps` 側にも同じ排他が
    /// 要る呼び出し向けに複製する）。イシュー #1559 の
    /// `gemm_fp32_strict_into` NT/TN 経路（関数内で明示 `stream.
    /// synchronize()` を行うホストブロック型の同期点。`docs/
    /// backend-cuda-async-execution-design.md` §15）が使う。`what` は
    /// 診断メッセージ用の呼び出し名。
    fn with_sync_point_call<T>(
        &self,
        resource_generations: &[u64],
        what: &'static str,
        map: impl FnOnce(CudaError) -> BackendError,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, BackendError> {
        let token = context_cache::begin_sync_point_call_waiting(
            self.ordinal,
            resource_generations,
            what,
            context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
        )?;
        context_cache::observe_cuda_result(self.ordinal, &token, f()).map_err(map)
    }

    /// 二項 elementwise 共通のディスパッチ（`add`／`mul`）。
    ///
    /// `Tensor::broadcast_with`（NumPy 互換ブロードキャスト。CPU
    /// `elementwise::binary_elementwise` と同じ意味論）で共通 shape の
    /// view を得たのち `contiguous()` で密なバッファへ実体化してから
    /// `CudaElementwise`（同一長バッファのみを扱う。`elementwise.rs` 冒頭
    /// コメント「ブロードキャスト」参照）へ渡す。`run` は
    /// `CudaElementwise::run_add_f32`／`run_mul_f32` のいずれかを呼ぶ
    /// クロージャとして呼び出し側から注入される。
    fn elementwise_binary(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        run: impl FnOnce(&CudaElementwise, &[f32], &[f32]) -> Result<Vec<f32>, CudaError>,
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

        let ew = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_elementwise(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || run(&ew, a_slice, b_slice),
        )?;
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
        run: impl FnOnce(&CudaElementwise, &[f32], &[f32], &[f32]) -> Result<Vec<f32>, CudaError>,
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

        let ew = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_elementwise(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || run(&ew, cond_slice, a_slice, b_slice),
        )?;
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
        run: impl FnOnce(&CudaElementwise, &[f32], &[f32], f32) -> Result<Vec<f32>, CudaError>,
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

        let ew = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_elementwise(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || run(&ew, x_slice, mask_slice, value),
        )?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// 単項 elementwise 共通のディスパッチ（`relu`／`exp`／`tanh`）。
    /// ブロードキャストが発生しない点を除き [`Self::elementwise_binary`]
    /// と同一構造。
    fn elementwise_unary(
        &self,
        a: &Tensor<f32>,
        run: impl FnOnce(&CudaElementwise, &[f32]) -> Result<Vec<f32>, CudaError>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = a.shape().to_vec();
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("elementwise: input not contiguous".into())
        })?;

        let ew = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_elementwise(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || run(&ew, a_slice),
        )?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::scalar_unary`] の CUDA ディスパッチ（イシュー
    /// #1700）。`kernels_scalar_op` が対応する kind のみカーネルを生成・
    /// キャッシュして起動し、未対応 kind は `BackendError::Unsupported`
    /// を返す（呼び出し元 `fandhe_ai_autodiff::grad::scalar_unary_with_
    /// fallback` がホスト参照実装へフォールバックする既存契約。
    /// `BackendOps::scalar_unary` の既定トレイト実装と同じエラー種別を
    /// 返すことで判定迂回経路を作らない。`.claude/rules/security.md`
    /// A08）。`elementwise_unary` と異なり、カーネルの有無自体を
    /// （呼び出し前に）判定する必要があるため専用の dispatch にする。
    fn scalar_unary_dispatch(
        &self,
        op: ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        // 対応 kind 判定（CUDA デバイス取得・カーネルコンパイルより前に行う）。
        // `kernels_scalar_op::unary_kernel_source` はソース文字列生成のみの
        // 純関数（デバイス・NVRTC 非依存）で、未対応 kind では `None` を返す。
        // ここで先に判定しないと、CUDA/NVRTC 利用不可環境で未対応 kind に対し
        // 本来返すべき `Unsupported`（ホスト参照実装へフォールバックする契約。
        // `fandhe_ai_autodiff::grad::scalar_unary_with_fallback` 参照）ではなく
        // `CudaUnavailable` を返してしまい、フォールバック契約が後退する
        // （codex-review 指摘・PR #1781）。
        if crate::kernels_scalar_op::unary_kernel_source(op).is_none() {
            return Err(BackendError::Unsupported(format!(
                "scalar_unary: CUDA template kernel not implemented for {op:?} \
                 (#1702 が担当するスコープ外の可能性あり)"
            )));
        }

        let out_shape = a.shape().to_vec();
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scalar_unary: input not contiguous".into())
        })?;

        let (ew, func) = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                let ew = context_cache::cached_elementwise(&device)?;
                let func = context_cache::cached_scalar_unary_kernel(&device, op)?;
                Ok((ew, func))
            },
        )?;
        let Some(func) = func else {
            return Err(BackendError::Unsupported(format!(
                "scalar_unary: CUDA template kernel not implemented for {op:?} \
                 (#1702 が担当するスコープ外の可能性あり)"
            )));
        };
        // `Clamp` 等ペイロードあり kind の起動引数（イシュー #1702）。
        // ペイロードなし kind（`Sqrt` 等）は `unary_payload` が空スライス
        // を返すため既存呼び出しと同じ起動引数列になる。
        let payload = crate::kernels_scalar_op::unary_payload(op);
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ew.run_scalar_unary_f32(&func, a_slice, payload.as_slice()),
        )?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::scalar_unary_dispatch`] の 2 項版（イシュー #1700）。
    /// ブロードキャストは `elementwise_binary`（`add`／`mul`）と同じ
    /// `Tensor::broadcast_with`。
    fn scalar_binary_dispatch(
        &self,
        op: ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        // 対応 kind 判定を CUDA デバイス取得・カーネルコンパイルより前に行う
        // 理由は `scalar_unary_dispatch` 冒頭コメントと同じ（codex-review
        // 指摘・PR #1781）。
        if crate::kernels_scalar_op::binary_kernel_source(op).is_none() {
            return Err(BackendError::Unsupported(format!(
                "scalar_binary: CUDA template kernel not implemented for {op:?} \
                 (#1702 が担当するスコープ外の可能性あり)"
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

        let (ew, func) = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                let ew = context_cache::cached_elementwise(&device)?;
                let func = context_cache::cached_scalar_binary_kernel(&device, op)?;
                Ok((ew, func))
            },
        )?;
        let Some(func) = func else {
            return Err(BackendError::Unsupported(format!(
                "scalar_binary: CUDA template kernel not implemented for {op:?} \
                 (#1702 が担当するスコープ外の可能性あり)"
            )));
        };
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ew.run_scalar_binary_f32(&func, a_slice, b_slice),
        )?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::sum`]／[`Self::max`] 共通のディスパッチ（イシュー #1584）。
    /// `reduce_out_shape` で `dim` を検査・出力 shape を導出した後、
    /// `a.contiguous()` を `reduce::CudaReduce` の該当エントリ
    /// （`kind` で分岐）へ渡す。`dim = Some(axis)` は `reduce::
    /// reduce_axis_layout` で `(outer, axis_len, inner)` を導出する
    /// （`ops.rs` 側は shape の正しさのみ検査し、`i32::MAX` 上限等の
    /// カーネル起動前検証は `reduce.rs` 側に委ねる二重責務分離）。
    fn reduce_dispatch(
        &self,
        a: &Tensor<f32>,
        dim: Option<usize>,
        kind: ReduceKind,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("reduce: input not contiguous".into())
        })?;

        let reduce = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_reduce(&device)
            },
        )?;

        let data = match dim {
            None => {
                let value = self.with_driver_call(&[], map_reduce_error, || match kind {
                    ReduceKind::Sum => reduce.run_sum_all_f32(a_slice),
                    ReduceKind::Max => reduce.run_max_all_f32(a_slice),
                    ReduceKind::Min => reduce.run_min_all_f32(a_slice),
                })?;
                vec![value]
            }
            Some(axis) => {
                let (outer, axis_len, inner) =
                    crate::reduce::reduce_axis_layout(a_owned.shape(), axis)
                        .map_err(map_reduce_error)?;
                self.with_driver_call(&[], map_reduce_error, || match kind {
                    ReduceKind::Sum => reduce.run_sum_axis_f32(a_slice, outer, axis_len, inner),
                    ReduceKind::Max => reduce.run_max_axis_f32(a_slice, outer, axis_len, inner),
                    ReduceKind::Min => reduce.run_min_axis_f32(a_slice, outer, axis_len, inner),
                })?
            }
        };
        Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`Self::argmax`]／[`Self::argmin`] 共通のディスパッチ（イシュー
    /// #1948）。`reduce_dispatch` と同型の二重責務分離（`ops.rs` が
    /// shape の正しさのみ検査し、`i32::MAX` 上限等のカーネル起動前検証は
    /// `arg_reduce::CudaArgReduce` 側に委ねる）だが、出力 dtype が `i32`
    /// である点・`dim = None` の戻り値が単一 `i32` 値である点が
    /// `reduce_dispatch` と異なるため別関数として持つ。
    fn arg_reduce_dispatch(
        &self,
        a: &Tensor<f32>,
        dim: Option<usize>,
        kind: ArgKind,
    ) -> Result<Tensor<i32>, BackendError> {
        let out_shape = reduce_out_shape(a.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let a_owned = a.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("arg_reduce: input not contiguous".into())
        })?;

        let arg_reduce = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_arg_reduce(&device)
            },
        )?;

        let data = match dim {
            None => {
                let value = self.with_driver_call(&[], map_reduce_error, || match kind {
                    ArgKind::Max => arg_reduce.run_argmax_all_f32(a_slice),
                    ArgKind::Min => arg_reduce.run_argmin_all_f32(a_slice),
                })?;
                vec![value]
            }
            Some(axis) => {
                let (outer, axis_len, inner) =
                    crate::reduce::reduce_axis_layout(a_owned.shape(), axis)
                        .map_err(map_reduce_error)?;
                self.with_driver_call(&[], map_reduce_error, || match kind {
                    ArgKind::Max => arg_reduce.run_argmax_axis_f32(a_slice, outer, axis_len, inner),
                    ArgKind::Min => arg_reduce.run_argmin_axis_f32(a_slice, outer, axis_len, inner),
                })?
            }
        };
        Tensor::new(data, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::run_fused`] の RMSNorm 一致経路（イシュー #592）。
    /// `match_rmsnorm_plan` が一致した後の dtype／leaf 数／leaf shape の
    /// 起動前 fail-closed 検証と、`CudaRmsNorm::run_rmsnorm_f32_raw`
    /// （`inv_n = 1.0`・`eps = 0.0`・`w = None`）への委譲を行う。
    fn run_fused_rmsnorm(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        hidden: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        // `match_rmsnorm_plan` は op 列・leaf 数・`row_fusion()` の形状
        // のみを照合し、`FusionPlan::from_ops` が受理しうる任意の
        // `dtype`（`FusionPlan` の DTO は現状 `DType` を素通しする。
        // `plan.rs` §2.1 参照）を検査しない。カーネル起動前に
        // `plan.dtype() == DType::F32` を明示検証しないと、例えば
        // `DType::F64` のプランでも f32 CUDA カーネルとして実行されて
        // しまう（`backend-cpu::fused_elementwise::run_fused_elementwise`
        // が実施する同種の fail-closed 検証との不整合。codex-review
        // 指摘・PR #706 レビュー）。
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "CudaBackendOps::run_fused: unsupported dtype {:?} (canonical RMSNorm fusion \
                 kernel supports F32 only)",
                plan.dtype()
            )));
        }
        let [x] = leaves else {
            return Err(BackendError::Unsupported(format!(
                "CudaBackendOps::run_fused: canonical RMSNorm プランは leaf 1 個を要求するが \
                 {} 個が渡された",
                leaves.len()
            )));
        };
        // leaf の shape が `plan.output_shape()` と一致することも明示
        // 検証する。`match_rmsnorm_plan` は要素数（`row_fusion().row_len()`）
        // のみを照合するため、要素数が一致しつつ shape（次元分割）が
        // 異なる leaf（例: `[8]` に対する `[2, 4]`）を渡しても
        // `run_rmsnorm_f32_raw` の長さ検証だけでは検出できない。canonical
        // プランは `axis: None`（全軸縮約）で `x` と出力の shape が恒等
        // （elementwise 型の最終 Mul）である契約のため、ここで shape 恒等
        // を fail-closed に強制する（`backend-cpu::fused_elementwise` の
        // leaf shape 検証と同じ契約）。
        if x.shape() != plan.output_shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: plan.output_shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("run_fused: rmsnorm input not contiguous".into())
        })?;

        let rmsnorm = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_rmsnorm(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rmsnorm.run_rmsnorm_f32_raw(x_slice, None, 0.0, 1.0, 1, hidden),
        )?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::run_fused`] の softmax 一致経路（イシュー #594）。
    /// `run_fused_rmsnorm` と同じ起動前 fail-closed 検証パターン（dtype
    /// F32 限定・leaf 1 個・leaf shape 恒等）を踏襲し、
    /// `CudaSoftmax::run_softmax_f32_raw` を `scale = log2(e)` で呼ぶ。
    fn run_fused_softmax(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        rows: usize,
        cols: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "CudaBackendOps::run_fused: unsupported dtype {:?} (canonical softmax fusion \
                 kernel supports F32 only)",
                plan.dtype()
            )));
        }
        let [x] = leaves else {
            return Err(BackendError::Unsupported(format!(
                "CudaBackendOps::run_fused: canonical softmax プランは leaf 1 個を要求するが \
                 {} 個が渡された",
                leaves.len()
            )));
        };
        // `run_fused_rmsnorm` と同じ理由（要素数一致だけでは shape の
        // 取り違えを検出できない）で leaf shape の恒等性を明示検証する。
        if x.shape() != plan.output_shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: plan.output_shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("run_fused: softmax input not contiguous".into())
        })?;

        let softmax = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_softmax(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || softmax.run_softmax_f32_raw(x_slice, std::f32::consts::LOG2_E, rows, cols),
        )?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }
}

/// [`CudaBackendOps::gemm_bias_act`] が融合カーネル
/// （`gemm::CudaGemm::run_tiled_bias_act_f32`）と
/// `fandhe_ai_tensor_core::backend_ops::BackendOps::gemm_bias_act` のデフォルト実装
/// （非融合 `gemm`→`add`→`relu` 3 段合成）のどちらを経由するかを表す。
///
/// `backend-cpu::ops::CpuBackendOps::gemm_bias_act` の分岐条件
/// （`bias` が `None`、または `bias.shape()` が厳密に `[n]`
/// の場合にのみ融合カーネルへ進む）と同一の意味論を CUDA 側にも適用する
/// （バックエンド間で `gemm_bias_act` の経路依存の挙動差を作らない。
/// イシュー #203 Review 指摘と同じ理由）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmBiasActRoute {
    /// 融合カーネル（epilogue 内で bias 加算・activation を適用）へ進む。
    Fused,
    /// デフォルト実装（`gemm`→`add`→act の非融合合成）へフォールバックする。
    ComposedFallback,
}

/// [`crate::rmsnorm::CudaRmsNorm::new`]／[`crate::softmax::CudaSoftmax::new`] の初期化失敗を
/// `BackendError` へ変換する（純関数。実機なしで単体テスト可能）。
///
/// `CudaError::DriverUnavailable`／`NvrtcUnavailable` のみを環境不在
/// （`BackendError::CudaUnavailable`。CUDA/NVRTC 非搭載環境での早期
/// フォールバックを想定した variant）として扱う。それ以外
/// （NVRTC コンパイルエラー・関数ロード失敗・デバイス属性負値検出の
/// `InvalidKernelDescriptor` 等）を一律 `CudaUnavailable` に丸めると、
/// CUDA/NVRTC が利用可能な環境でもカーネル実装側の回帰が「環境不在」に
/// 化けて握りつぶされる（`tests/rmsnorm_parity.rs` の env-adaptive
/// スモークテストは `CudaUnavailable` を無条件に成功扱いするため。
/// codex-review 指摘・PR #706 レビュー）。よって環境不在の既知 variant
/// 以外は `BackendError::KernelLaunchFailed` として実装回帰を検出できる
/// ようにする（`memory.rs::map_cuda_error` と同じ variant 分岐方針。
/// `#[non_exhaustive]` の `CudaError` に対する将来 variant 追加への
/// フォールバックとして `KernelLaunchFailed` を wildcard の受け皿とする
/// 点も揃える）。
///
/// イシュー #594: 判定ロジックは RMSNorm 固有ではなく `CudaError` の
/// variant 分岐のみに依るため、`run_fused` の softmax ルーティング
/// （[`crate::softmax::CudaSoftmax::new`] の初期化失敗変換）でもそのまま共用する（実装
/// 計画 §3.4「初期化エラー変換は共通化」。旧名 `map_rmsnorm_init_error`
/// から RMSNorm 専用でない名前へ改名した）。
fn map_fused_kernel_init_error(err: CudaError) -> BackendError {
    match err {
        CudaError::DriverUnavailable { detail } => BackendError::CudaUnavailable(detail),
        CudaError::NvrtcUnavailable { detail } => BackendError::CudaUnavailable(detail),
        other => BackendError::KernelLaunchFailed(other.to_string()),
    }
}

/// [`GemmBiasActRoute`] の選択ロジック（純関数。実機なしで単体テスト可能。
/// 本ファイル末尾 `#[cfg(test)]` 参照）。
///
/// `bias_shape` は呼び出し元の `bias.map(|t| t.shape())`、`n` は
/// `B: [k, n]` の列数。`bias_shape` が `None`（bias 指定なし）または
/// 厳密に `[n]`（行方向複製）の場合にのみ [`GemmBiasActRoute::Fused`] を
/// 返す。`pub(crate)`: `CudaBackendOps::gemm_bias_act` から呼ばれる。
pub(crate) fn gemm_bias_act_route(bias_shape: Option<&[usize]>, n: usize) -> GemmBiasActRoute {
    match bias_shape {
        None => GemmBiasActRoute::Fused,
        Some(shape) if shape == [n] => GemmBiasActRoute::Fused,
        Some(_) => GemmBiasActRoute::ComposedFallback,
    }
}

/// [`CudaBackendOps::linear_chain_forward_captured`] の host-only 検査
/// （イシュー #2115）。層の連鎖が既存の `linear_forward_device` の受理条件
/// と同じで、capture 対象にできる場合のみ `(m, 層記述)` を返し、それ以外は
/// `None`（不適用。エラーの型付けは既存の非 capture 経路へ委ねる）。
fn chain_layers_for_capture<'a>(
    ordinal: usize,
    input_shape: &[usize],
    layers: &[(
        DeviceBufferView<'a>,
        Option<DeviceBufferView<'a>>,
        Activation,
    )],
) -> Option<(usize, Vec<crate::graph::ChainLayer<'a>>)> {
    if layers.is_empty() || input_shape.len() != 2 {
        return None;
    }
    let (m, mut k) = (input_shape[0], input_shape[1]);
    if m == 0 || k == 0 {
        return None;
    }
    let mut chain = Vec::with_capacity(layers.len());
    for (w, bias, act) in layers {
        if w.device() != Device::Cuda(ordinal) {
            return None;
        }
        let w_shape = w.shape();
        if w_shape.len() != 2 || w_shape[0] != k || w_shape[1] == 0 {
            return None;
        }
        let n = w_shape[1];
        if let Some(b) = bias
            && (b.device() != Device::Cuda(ordinal) || b.shape() != [n])
        {
            return None;
        }
        let relu = match act {
            Activation::None => false,
            Activation::Relu => true,
            _ => return None,
        };
        let k_u32 = u32::try_from(k).ok()?;
        crate::gemm::validate_tiled_k_bound(k_u32).ok()?;
        u32::try_from(n).ok()?;
        u32::try_from(m).ok()?;
        chain.push(crate::graph::ChainLayer {
            w: *w,
            bias: *bias,
            relu,
            k,
            n,
        });
        k = n;
    }
    Some((m, chain))
}

/// [`CudaBackendOps::train_chain_captured`] の host-only 検査（イシュー #3260）。plan が capture
/// 対象にできる形（全バッファがこのデバイス・層の形状連鎖と配列の本数が整合・u32 範囲・`k` 上限・
/// 活性化が `None`／`Relu`）なら `true`。`false` は不適用（`Ok(None)`）で、型付きエラーの付与は
/// 既存の非 capture チェーンへ委ねる。driver には触れない。
fn train_chain_plan_fits_capture(ordinal: usize, plan: &TrainChainCapturePlan<'_>) -> bool {
    let n = plan.layers.len();
    if n == 0 || plan.outs.len() != n || plan.d_input.len() != n - 1 || plan.masked.len() != n - 1 {
        return false;
    }
    let here = Device::Cuda(ordinal);
    let single = [
        plan.x,
        plan.y,
        &*plan.params,
        &*plan.grad,
        &*plan.dpred,
        &*plan.loss,
    ];
    if single.iter().any(|b| b.device() != here)
        || plan.velocity.as_deref().is_some_and(|v| v.device() != here)
        || plan
            .outs
            .iter()
            .chain(plan.d_input.iter())
            .chain(plan.masked.iter())
            .any(|b| b.device() != here)
    {
        return false;
    }
    let (xs, ys) = (plan.x.shape(), plan.y.shape());
    if xs.len() != 2 || ys.len() != 2 || xs[0] == 0 || xs[1] == 0 || ys[0] != xs[0] {
        return false;
    }
    if u32::try_from(xs[0]).is_err() {
        return false;
    }
    let mut k = xs[1];
    for l in plan.layers {
        if l.k != k || l.n == 0 || !matches!(l.act, Activation::None | Activation::Relu) {
            return false;
        }
        let Ok(k_u32) = u32::try_from(l.k) else {
            return false;
        };
        if crate::gemm::validate_tiled_k_bound(k_u32).is_err() || u32::try_from(l.n).is_err() {
            return false;
        }
        k = l.n;
    }
    ys[1] == k
}

/// [`CudaBackendOps::train_chain_captured`] の `SegmentKey::config_key`（イシュー #3260）。焼き込まれる
/// 起動パラメータ（`m`・x／y の形状・層の構成・MSE の係数・SGD の全設定・velocity の有無）を
/// `DefaultHasher`（SipHash 系。#4.5 の衝突耐性の前例）で畳み込む。lr などが変わるとキーが変わり、
/// 再 capture になる（決定記録 §8.3・R5）。f32 は `to_bits` で畳み込み、`-0.0`／NaN も区別する。
fn train_chain_config_key(plan: &TrainChainCapturePlan<'_>, workspace_epoch: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    // GEMM 内部ワークスペースの grow 世代（焼き込まれたアドレスの寿命。#3260 codex P0）。
    workspace_epoch.hash(&mut h);
    plan.x.shape().hash(&mut h);
    plan.y.shape().hash(&mut h);
    for l in plan.layers {
        (
            l.w_offset,
            l.k,
            l.n,
            l.bias_offset,
            matches!(l.act, Activation::Relu),
        )
            .hash(&mut h);
    }
    plan.mse_scale.to_bits().hash(&mut h);
    let s = &plan.sgd;
    (
        s.lr.to_bits(),
        s.momentum.to_bits(),
        s.dampening.to_bits(),
        s.weight_decay.to_bits(),
        s.nesterov,
        s.is_first_step,
        plan.velocity.is_some(),
    )
        .hash(&mut h);
    h.finish()
}

/// `ordinal` に対応する `&'static CudaMemory` をプロセス内キャッシュから
/// 取得する（イシュー #935）。
///
/// `BackendOps::memory_ops(&self) -> Option<&dyn MemoryOps>` は戻り値の
/// 参照を `&self`（`CudaBackendOps`。`ordinal: usize` のみを持つ軽量な
/// `Copy` 値で、呼び出しのたびに新規構築されうる）の寿命に束縛できる型で
/// 返す必要がある一方、`AllocationTracker` の計測系列（`docs/
/// device-resident-update-design.md` §3.3d「計測系列単一化」）を維持する
/// には `CudaMemory` 自体をプロセス全体で 1 個だけ共有しなければならない。
/// `context_cache`（`Arc<T>` を返す）はこの用途に使えない（`Arc` の中身は
/// `&self` の寿命へ縮小できるが、`Arc` 自体をどこかに所有し続ける主体が
/// 必要で、`CudaBackendOps` 自身はフィールド追加不可の `Copy` 値のため
/// 保持先がない）ため、本関数は `Box::leak` で `'static` 参照へ格上げして
/// 保持する。`ordinal`（物理 GPU 台数で有界）をキーとする点は
/// `context_cache` と同じ「エントリはプロセスの生存期間中 evict されない」
/// 設計（`context_cache.rs` モジュール冒頭コメント「所有モデル・生存
/// 期間」）に倣った意図的なリークであり、通常のメモリリークとは区別する。
pub(crate) fn static_cuda_memory(
    ordinal: usize,
    device: &CudaDevice,
) -> Result<&'static CudaMemory, BackendError> {
    use std::collections::HashMap;
    use std::sync::Mutex;

    static CACHE: std::sync::OnceLock<Mutex<HashMap<usize, &'static CudaMemory>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().map_err(|_| {
        BackendError::DeviceUnavailable("static_cuda_memory: cache mutex poisoned".to_string())
    })?;
    if let Some(mem) = guard.get(&ordinal) {
        return Ok(mem);
    }
    let mem: &'static CudaMemory = Box::leak(Box::new(CudaMemory::new(device)));
    guard.insert(ordinal, mem);
    Ok(mem)
}

/// `DeviceBuffer` から CUDA 確保実体（[`crate::memory::CudaStorage`]）を取り出し、
/// 要素数がバッファの `numel` と一致することを検査する（`downcast` 失敗は
/// `DeviceMismatch`、未確保・長さのずれは型付きエラー。REQ-8・OWASP A03。
/// `linear_forward_device` の取り出し手順と同じ検査を paged KV 用にまとめたもの）。
fn cuda_storage_ref<'a>(
    buf: &'a DeviceBuffer<f32>,
    expected_len: usize,
    what: &str,
) -> Result<&'a crate::memory::CudaStorage, BackendError> {
    let handle = buf
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(storage) = handle.storage.as_ref() else {
        return Err(BackendError::DeviceAllocationFailed(format!(
            "{what}: buffer has numel > 0 but no device allocation"
        )));
    };
    if storage.len() != expected_len {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch {
                expected: expected_len,
                actual: storage.len(),
            },
        ));
    }
    Ok(storage)
}

/// [`cuda_storage_ref`] の可変版（K／V プール・出力バッファ用）。
fn cuda_storage_mut<'a>(
    buf: &'a mut DeviceBuffer<f32>,
    expected_len: usize,
    what: &str,
) -> Result<&'a mut crate::memory::CudaStorage, BackendError> {
    let handle = buf
        .downcast_handle_mut::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(storage) = handle.storage.as_mut() else {
        return Err(BackendError::DeviceAllocationFailed(format!(
            "{what}: buffer has numel > 0 but no device allocation"
        )));
    };
    if storage.len() != expected_len {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch {
                expected: expected_len,
                actual: storage.len(),
            },
        ));
    }
    Ok(storage)
}

/// MSE の `reduction` に応じた係数 `factor`（`Mean` は `1.0/numel`、空は `1.0`、
/// `Sum` は `1.0`）を求める（イシュー #3222。ホスト版 `mse_loss` とデバイス版
/// `mse_loss_device_impl` が同じ関数を通り、bit 同一の係数を構造的に保証する。
/// Metal の `mse_factor` と同名・同形）。未知 variant は `Unsupported` で拒否する。
fn mse_factor(reduction: MseReduction, numel: usize) -> Result<f32, BackendError> {
    match reduction {
        MseReduction::Mean => Ok(if numel == 0 { 1.0 } else { 1.0 / numel as f32 }),
        MseReduction::Sum => Ok(1.0),
        _ => Err(BackendError::Unsupported(format!(
            "mse_loss: unsupported MseReduction variant {reduction:?}"
        ))),
    }
}

/// MSE デバイス版（イシュー #3222）の入口検査結果。
struct MseDevicePlan {
    shape: Vec<usize>,
    numel: usize,
    generations: [u64; 2],
}

/// [`CudaBackendOps::reduce_dispatch`] が `sum`／`max` のどちらを実行
/// するかを選ぶ内部専用の選択子（イシュー #1584）。`tensor-core` 公開
/// API の一部ではなく `ops.rs` 内でのみ使う（`BackendOps::sum`／`max`
/// は演算ごとに別メソッドのため、この enum 自体は crate 外へ公開しない）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReduceKind {
    Sum,
    Max,
    /// イシュー #1720（`BackendOps::min` の CUDA 実装）で追加。
    Min,
}

/// [`CudaBackendOps::arg_reduce_dispatch`] が `argmax`／`argmin` の
/// どちらを実行するかを選ぶ内部専用の選択子（イシュー #1948）。
/// `ReduceKind` と同じく `tensor-core` 公開 API の一部ではない。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArgKind {
    Max,
    Min,
}

/// `reduce::CudaReduce`／`reduce::reduce_axis_layout` が返す `CudaError`
/// を `BackendError` へ写像する（イシュー #1584）。`CudaError::
/// EmptyReduction` は `backend-cpu::reduction::ReduceError::
/// EmptyReduction` と同一の `BackendError::KernelLaunchFailed` 文言
/// （`"empty reduction for op \"{op}\""`）へ、`InvalidReduceShape`
/// （起動前 `i32::MAX` 上限・`checked_mul` オーバーフロー検査の失敗。
/// `ops.rs` 側の shape 検証〈`reduce_out_shape`〉を通過した入力からは
/// 実質到達しない防御的経路）は `ShapeError::ElementCountOverflow` へ、
/// それ以外は既存 [`map_cuda_error`] へ委譲する。`arg_reduce::
/// CudaArgReduce`（イシュー #1948。`op: "argmax"`／`"argmin"`）もこの
/// エラー写像をそのまま共用する（`CudaError::EmptyReduction` の `op`
/// フィールドは呼び出し元が任意の文字列を渡せる汎用設計のため）。
///
/// [`CudaError::ArgReduceSizeLimitExceeded`]（`arg_reduce.rs` 専用。
/// 全要素／単一軸いずれの縮約でもカーネル引数 `int` 上限〈`i32::MAX`〉
/// を超過した実在しうる巨大テンソルの入力。PR #2005 の Cursor Bugbot
/// 指摘の是正）**のみ** [`BackendError::Unsupported`] へ写像し、
/// `fandhe_ai_autodiff::grad::argext_with_fallback` のホスト
/// フォールバック（`eval::argmax`／`argmin`）へ委ねる
/// （`map_scan_error`／`map_batch_norm_error` と同じ設計判断:
/// 「形状不正」〈`InvalidReduceShape`〉と「このカーネルでは非対応」
/// 〈サイズ上限超過〉を別 variant で区別し、後者のみホスト
/// フォールバックへ流す）。`reduce::CudaReduce`（`sum`／`max`／`min`）
/// 側はこの variant を生成しないため、本関数で扱っても安全。
///
/// イシュー #2060 で `pub(crate)` へ緩和した（`crate::typed_f64` の
/// `TypedOps<f64>::sum`／`max` 実装が `reduce::reduce_axis_layout`
/// （dtype 非依存）と組み合わせて同じエラー写像を再利用するため。
/// `device_handle_raw`／`with_driver_call`〈イシュー #1703〉と同型の
/// 可視性緩和）。
pub(crate) fn map_reduce_error(err: CudaError) -> BackendError {
    match err {
        CudaError::EmptyReduction { op } => {
            BackendError::KernelLaunchFailed(format!("empty reduction for op \"{op}\""))
        }
        CudaError::ArgReduceSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidReduceShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// `gather_scatter::CudaGatherScatter` が返す `CudaError` を
/// `BackendError` へ写像する（イシュー #1777）。`InvalidGatherScatterShape`
/// （起動前の要素数積オーバーフロー・`i32::MAX` 上限・長さ不一致検査の
/// 失敗。`ops.rs` 側の shape 検証〈`gather_out_shape`／
/// `scatter_out_shape`〉を通過した入力からは実質到達しない防御的経路）
/// は `map_reduce_error` の `InvalidReduceShape` と同じ理由で
/// `ShapeError::ElementCountOverflow` へ、それ以外は既存 [`map_cuda_error`]
/// へ委譲する。
fn map_gather_scatter_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidGatherScatterShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// `interpolate.rs::CudaInterpolate::run_nearest_f32` のエラーを
/// `BackendOps::interpolate` の戻り値へ変換する（イシュー #1757）。
/// `map_gather_scatter_error` と同型の変換方針。
///
/// `run_nearest_f32` は shape・ストライドの `i32` 収容検査を
/// `gather_scatter.rs::{shape_to_i32, row_major_strides_i32}`
/// （`CudaError::InvalidGatherScatterShape` を返す）へ委譲しているため
/// （`interpolate.rs` モジュール doc 参照）、`InvalidInterpolateShape`
/// だけでなく `InvalidGatherScatterShape` も同じ `ShapeMismatch` へ
/// 変換する。この分岐が無いと dim／stride が `i32::MAX` を超える
/// 入力が汎用 `map_cuda_error` 経由で `KernelLaunchFailed`（gather／
/// scatter 由来の内部メッセージ付き）になり、呼び出し元の shape
/// overflow ハンドリング（`ShapeMismatch` 判定）から漏れる
/// （イシュー #1834 Cursor Bugbot 指摘の是正）。
fn map_interpolate_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidInterpolateShape { .. } | CudaError::InvalidGatherScatterShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// [`CudaError::InvalidConstantPadShape`]（`constant_pad.rs::
/// CudaConstantPad::run_pad_f32` のホスト側検証失敗。`ops.rs` 側の
/// shape 検証〈`pad_out_shape`〉を通過した入力からは実質到達しない
/// 防御的経路）は `map_gather_scatter_error` と同じ理由で
/// `ShapeError::ElementCountOverflow` へ、それ以外は既存
/// [`map_cuda_error`] へ委譲する。
fn map_constant_pad_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidConstantPadShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// `im2col.rs::CudaIm2col::run_im2col_f32`／`run_col2im_f32` のエラーを
/// `BackendOps::im2col`／`col2im` の戻り値へ変換する（イシュー
/// #1766）。[`CudaError::Im2colSizeLimitExceeded`]（形状パラメータが
/// カーネル引数 `int` 上限を超過）**のみ**
/// [`BackendError::Unsupported`] へ写像し、
/// `fandhe_ai_autodiff::grad::im2col_with_fallback`／
/// `col2im_with_fallback` のホストフォールバック（`eval::im2col`／
/// `col2im`）へ委ねる（`map_scan_error`／`map_unique_error` と同じ
/// 設計判断——col は入力の `kH·kW` 倍で現実的形状でも上限へ到達し
/// うるため hard fail ではなくフォールバックが妥当）。
/// [`CudaError::InvalidIm2colShape`]（内部契約違反。呼び出し元
/// `ops.rs` の事前検証を通過した入力からは実質到達しない防御的経路）
/// は `ShapeError::ElementCountOverflow` へ、それ以外（driver 不在
/// 等）は既存 [`map_cuda_error`] へ委譲する（判定迂回経路を作らない。
/// `.claude/rules/security.md` A08）。
fn map_im2col_error(err: CudaError) -> BackendError {
    match err {
        CudaError::Im2colSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidIm2colShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// 常駐 Conv2d backward の共通 shape 検査（CPU 部品 `backend-cpu::ops_train_chain_parts::
/// conv2d_backward_shapes` と同じ連鎖と型。イシュー #4503）。返す `(w_shape, im2col_shape)` は
/// `conv2d_out_shape(input, w_shape, params) == g_shape` を満たす。`w_shape` が `None` のときは `g`・
/// `input`・`params` から `[Cout, Cin/groups, kH, kW]` を導く。
fn conv_backward_shapes(
    name: &str,
    input_shape: &[usize],
    g_shape: &[usize],
    w_shape: Option<&[usize]>,
    params: &Conv2dParams,
) -> Result<(Vec<usize>, Vec<usize>), BackendError> {
    let im2col_shape =
        im2col_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
    if g_shape.len() != 4 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 4,
            actual: g_shape.len(),
        }));
    }
    let groups = params.groups();
    let cout = g_shape[1];
    if groups == 0 || !cout.is_multiple_of(groups) {
        return Err(BackendError::InvalidArgument(format!(
            "{name}: Cout {cout} is not divisible by groups {groups}"
        )));
    }
    let [kh, kw] = params.kernel_size();
    let w_shape: Vec<usize> = match w_shape {
        Some(w) => {
            if w.len() != 4 {
                return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                    expected: 4,
                    actual: w.len(),
                }));
            }
            if [w[2], w[3]] != params.kernel_size() {
                return Err(BackendError::InvalidArgument(format!(
                    "{name}: weight kernel {:?} != params.kernel_size {:?}",
                    [w[2], w[3]],
                    params.kernel_size()
                )));
            }
            w.to_vec()
        }
        None => vec![cout, input_shape[1] / groups, kh, kw],
    };
    let out_shape =
        conv2d_out_shape(input_shape, &w_shape, params).map_err(BackendError::ShapeMismatch)?;
    if out_shape != g_shape {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: g_shape.to_vec(),
            rhs: out_shape,
        }));
    }
    Ok((w_shape, im2col_shape))
}

/// 常駐 Conv2d backward の要素数検査（overflow は `ElementCountOverflow`、カーネル引数・縮約の添字が
/// `int` に収まらない形状は `Unsupported`）。`numel(W)` を返す。ホストの Tape は `i32` 上限を超える形状を
/// ホストの `col2im` へ落としうるが、常駐経路は黙って落とさず `Unsupported` で止める。
fn conv_backward_check_sizes(
    name: &str,
    input_shape: &[usize],
    g_shape: &[usize],
    w_shape: &[usize],
    col_shape: &[usize],
) -> Result<usize, BackendError> {
    let overflow = || BackendError::ShapeMismatch(ShapeError::ElementCountOverflow);
    let product = |s: &[usize]| {
        s.iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(overflow)
    };
    let w_numel = product(w_shape)?;
    let (n_batch, p, cout) = (input_shape[0], col_shape[3], w_shape[0]);
    let dw_full = n_batch.checked_mul(w_numel).ok_or_else(overflow)?;
    let rows = n_batch
        .checked_mul(p)
        .and_then(|v| v.checked_mul(cout))
        .ok_or_else(overflow)?;
    for (what, v) in [
        ("numel(input)", product(input_shape)?),
        ("numel(g)", product(g_shape)?),
        ("numel(col)", product(col_shape)?),
        ("N*numel(W)", dw_full),
        ("N*P*Cout", rows),
    ] {
        if i32::try_from(v).is_err() {
            return Err(BackendError::Unsupported(format!(
                "{name}: {what}={v} must fit in i32 (kernel argument type)"
            )));
        }
    }
    Ok(w_numel)
}

/// 勾配連結バッファの dW・db の 2 範囲（互いに重ならないことは検査済み）を、同時に生存できる書き込み
/// view として `f` へ渡す（`with_ln_grad_views` の長さ可変版。イシュー #4503）。`dw`／`db` は
/// `(offset, len)`。重なりや範囲外は panic せず `InvalidArgument`。
fn with_conv_grad_views<R>(
    storage: &mut CudaStorage,
    (dw_off, dw_len): (usize, usize),
    db: Option<(usize, usize)>,
    f: impl FnOnce(CudaArgMut<'_>, Option<CudaArgMut<'_>>) -> R,
) -> Result<R, BackendError> {
    let bad = || {
        BackendError::InvalidArgument(
            "conv2d backward: dw/db ranges are not disjoint views of the gradient buffer"
                .to_string(),
        )
    };
    let Some((db_off, db_len)) = db else {
        if dw_off.checked_add(dw_len).is_none_or(|e| e > storage.len()) {
            return Err(bad());
        }
        return Ok(f(storage.view_mut(dw_off..dw_off + dw_len), None));
    };
    if dw_off + dw_len <= db_off {
        storage
            .with_view_mut_pair(
                dw_off..dw_off + dw_len,
                db_off..db_off + db_len,
                |dw, db| f(dw, Some(db)),
            )
            .ok_or_else(bad)
    } else {
        storage
            .with_view_mut_pair(
                db_off..db_off + db_len,
                dw_off..dw_off + dw_len,
                |db, dw| f(dw, Some(db)),
            )
            .ok_or_else(bad)
    }
}
/// 常駐 Conv2d forward（`im2col.rs::CudaIm2col::launch_conv2d_forward`）のエラーを `BackendError`
/// へ写す（イシュー #4502）。上限超過は `Unsupported`、形状・長さの内部契約違反は
/// `InvalidArgument`（`map_im2col_error` の `ElementCountOverflow` 写像と違い詳細を保つ）。
/// 重み形状 `[cout, cin/groups, kh, kw]` と kernel_size から `k_g == 0`（`w_shape[1]*kh*kw` が 0。
/// overflow は 0 ではない扱い）かを返す（driver 非依存。#4563 R6）。
fn conv_k_g_is_zero(w_shape: &[usize], kernel: [usize; 2]) -> bool {
    w_shape[1]
        .checked_mul(kernel[0])
        .and_then(|v| v.checked_mul(kernel[1]))
        .is_some_and(|v| v == 0)
}

fn map_conv_forward_error(err: CudaError) -> BackendError {
    match err {
        CudaError::Im2colSizeLimitExceeded { .. }
        | CudaError::UnsupportedLaunchLayout { .. }
        | CudaError::TransposeEntryUnavailable { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidIm2colShape { detail } | CudaError::InvalidReduceShape { detail } => {
            BackendError::InvalidArgument(detail)
        }
        CudaError::CaptureExclusionRejected { detail } => BackendError::Unsupported(detail),
        other => map_cuda_error(other),
    }
}

/// `batch_norm.rs::CudaBatchNorm::run_batch_norm_train_f32`／
/// `run_batch_norm_infer_f32` のエラーを `BackendOps::batch_norm_train`／
/// `batch_norm_infer` の戻り値へ変換する（イシュー #1735）。
/// [`CudaError::BatchNormSizeLimitExceeded`]（形状パラメータがカーネル
/// 引数 `int` 上限を超過）**のみ** [`BackendError::Unsupported`] へ
/// 写像し、`fandhe_ai_autodiff::grad::batch_norm_train_with_fallback`／
/// `batch_norm_infer_with_fallback` のホストフォールバック
/// （`eval::batch_norm_train_channels`／`batch_norm_infer_channels`）
/// へ委ねる（`map_im2col_error`／`map_unique_error` と同じ設計判断）。
/// [`CudaError::InvalidBatchNormShape`]（`weight`／`bias`／`mean`／
/// `var` の長さ不一致・`eps` 検査等）は `ops.rs` 側で事前検査せず
/// `CudaBatchNorm::run_batch_norm_train_f32`／`run_batch_norm_infer_f32`
/// 内部の `validate_batch_norm_launch` が唯一の検査点であるため、CPU
/// 側 `CpuBackendOps::batch_norm_train`（`gemm_contiguity_fail_safe`
/// 経由で `BackendError::KernelLaunchFailed` を返す）と同じ variant へ
/// 揃える（既存 CPU テストの `matches!(…, KernelLaunchFailed)` との
/// 整合）。それ以外（driver 不在等）は既存 [`map_cuda_error`] へ委譲
/// する（判定迂回経路を作らない。`.claude/rules/security.md` A08）。
fn map_batch_norm_error(err: CudaError) -> BackendError {
    match err {
        CudaError::BatchNormSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidBatchNormShape { .. } => {
            BackendError::KernelLaunchFailed(err.to_string())
        }
        other => map_cuda_error(other),
    }
}

/// `pooling.rs::CudaPooling::run_max_pool2d_f32`／
/// `run_avg_pool2d_f32`／`run_adaptive_avg_pool2d_f32` のエラーを
/// `BackendOps::max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d` の
/// 戻り値へ変換する（イシュー #1729・追従イシュー）。
/// [`CudaError::PoolingSizeLimitExceeded`]（形状パラメータがカーネル
/// 引数 `int` 上限を超過）**のみ** [`BackendError::Unsupported`] へ
/// 写像し、`fandhe_ai_autodiff` 側のホストフォールバック
/// （`eval::max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d`）へ委ねる
/// （`map_im2col_error`／`map_unique_error` と同じ設計判断）。
/// [`CudaError::InvalidPoolingShape`]（内部契約違反。呼び出し元
/// `ops.rs` の事前検証を通過した入力からは実質到達しない防御的経路）
/// は `ShapeError::ElementCountOverflow` へ、それ以外（driver 不在
/// 等）は既存 [`map_cuda_error`] へ委譲する（判定迂回経路を作らない。
/// `.claude/rules/security.md` A08）。
fn map_pooling_error(err: CudaError) -> BackendError {
    match err {
        CudaError::PoolingSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidPoolingShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// 常駐 MaxPool2d（イシュー #4504）の入力ビューから CUDA ストレージを取り出し、ビュー範囲を
/// 型付きエラーで検査する（`CudaStorage::view` は範囲外で panic するため、呼ぶより前に拒否する）。
fn max_pool_view_storage<'a>(
    v: &DeviceBufferView<'a>,
    numel: usize,
    what: &str,
) -> Result<&'a crate::memory::CudaStorage, BackendError> {
    let handle = v
        .buffer()
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(full) = handle.storage.as_ref() else {
        return Err(BackendError::DeviceAllocationFailed(format!(
            "max_pool2d_device: {what} buffer has numel > 0 but no device allocation"
        )));
    };
    if v.offset()
        .checked_add(numel)
        .is_none_or(|end| end > full.len())
    {
        return Err(BackendError::InvalidArgument(format!(
            "max_pool2d_device: {what} view range exceeds backing buffer (offset={}, numel={numel})",
            v.offset()
        )));
    }
    Ok(full)
}

/// 常駐 MaxPool2d（イシュー #4504）の `CudaError` を `BackendError` へ写す。
/// `map_pooling_error` は流用しない（あれは `PoolingSizeLimitExceeded` を Tape のホスト
/// フォールバック向けに `Unsupported` へ落とす専用写像）。常駐チェーンにはホストへ落ちる経路がなく、
/// 上限超過は型付きエラーで止まるだけである。形状系は `InvalidArgument`（事前検査済みのため
/// 防御的経路）、起動失敗は `KernelLaunchFailed`、driver 失敗は `map_cuda_error` に従う。
fn map_max_pool_device_error(err: CudaError) -> BackendError {
    match err {
        CudaError::PoolingSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidPoolingShape { detail }
        | CudaError::InvalidGatherScatterShape { detail } => BackendError::InvalidArgument(detail),
        CudaError::CaptureExclusionRejected { detail } => BackendError::Unsupported(detail),
        other => map_cuda_error(other),
    }
}

/// `unique.rs::CudaUnique::run_unique_f32` のエラーを `BackendOps::
/// unique` の戻り値へ変換する（イシュー #1734）。
/// [`CudaError::UniqueSizeLimitExceeded`]（対象サイズがバックエンド
/// 固有上限を超過）**のみ** [`BackendError::Unsupported`] へ写像し、
/// `Var::unique` のホストフォールバック（`eval::unique`）へ委ねる。
/// [`CudaError::InvalidUniqueShape`]（内部契約違反。呼び出し元の事前
/// 検証を通過した入力からは実質到達しない防御的経路）は
/// `ShapeError::ElementCountOverflow` へ、それ以外（driver 不在等）は
/// 既存 [`map_cuda_error`] へ委譲する——`Unsupported` へ写像するのは
/// サイズ上限超過の専用 variant のみとし、内部契約違反・driver 失敗を
/// ホストフォールバックで覆い隠さない（`.claude/rules/security.md`
/// A08）。
fn map_unique_error(err: CudaError) -> BackendError {
    match err {
        CudaError::UniqueSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidUniqueShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// `scan.rs::CudaScan::run_cumsum_f32`／`run_cumprod_f32` のエラーを
/// `BackendOps::cumsum`／`cumprod` の戻り値へ変換する（イシュー #1740）。
/// [`CudaError::ScanSizeLimitExceeded`]（対象サイズがバックエンド固有
/// 上限を超過）**のみ** [`BackendError::Unsupported`] へ写像し、
/// `Var::cumsum`／`cumprod` のホストフォールバック（`eval::
/// cumsum_along`／`cumprod_along`）へ委ねる。[`CudaError::
/// InvalidScanShape`]（内部契約違反。呼び出し元の事前検証を通過した
/// 入力からは実質到達しない防御的経路）は `ShapeError::
/// ElementCountOverflow` へ、それ以外（driver 不在等）は既存
/// [`map_cuda_error`] へ委譲する（`map_unique_error` と同じ設計判断。
/// `Unsupported` へ写像するのはサイズ上限超過の専用 variant のみとし、
/// 内部契約違反・driver 失敗をホストフォールバックで覆い隠さない。
/// `.claude/rules/security.md` A08）。
/// [`CudaBackendOps::run_scan`] が `cumsum`／`cumprod` のいずれかを
/// 選択するための内部列挙（イシュー #1740）。
enum ScanOpKind {
    Sum,
    Prod,
}

fn map_scan_error(err: CudaError) -> BackendError {
    match err {
        CudaError::ScanSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::InvalidScanShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// `sort.rs::CudaSort::run_sort_f32` のエラーを `BackendOps::sort`／
/// `topk` の戻り値へ変換する（イシュー #1741）。`map_unique_error` と
/// 同じ方針: [`CudaError::SortSizeLimitExceeded`]（バックエンド固有
/// 上限超過）**のみ** `BackendError::Unsupported` へ写像し
/// `Var::sort`／`Var::topk` のホストフォールバックへ委ねる。
/// [`CudaError::InvalidSortShape`]（内部契約違反。呼び出し元の事前
/// 検証を通過した入力からは実質到達しない防御的経路）は
/// `ShapeError::ElementCountOverflow` へ、それ以外（driver 不在等）は
/// 既存 [`map_cuda_error`] へ委譲する。[`CudaError::SortDimSizeTooLarge`]
/// （`dim_size` が `i32::MAX` を超える）は `InvalidSortShape` とは別に
/// `ShapeError::IndexRangeOverflow` へ写像する（PR #1844 codex-review
/// 指摘の是正: CPU 参照実装 `backend-cpu::sort_topk` が同じ状況
/// （軸内添字の `i32::try_from` 失敗）で返す variant とバックエンド間で
/// 揃える。Metal 側 `ops.rs::map_sort_prepare_error` も同型に是正済み）。
fn map_sort_error(err: CudaError) -> BackendError {
    match err {
        CudaError::SortSizeLimitExceeded { .. } => BackendError::Unsupported(err.to_string()),
        CudaError::SortDimSizeTooLarge { dim_size } => {
            BackendError::ShapeMismatch(ShapeError::IndexRangeOverflow { index: dim_size })
        }
        CudaError::InvalidSortShape { .. } => {
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        }
        other => map_cuda_error(other),
    }
}

/// shape の要素数積を `checked_mul` の畳み込みで検査する（PR #1795
/// codex-review 指摘の是正・イシュー #1777）。`Tensor::contiguous()`
/// は内部で `is_contiguous()` → `numel()`（`shape.iter().product()`。
/// 無検査の乗算）を呼ぶため、たとえば `shape=[0, 2, usize::MAX]` を
/// `transpose(0, 2)` して得られる `[usize::MAX, 2, 0]`（最終的な要素数
/// は 0 だが `usize::MAX * 2` の中間積で `usize` の範囲を超える）を
/// `CudaBackendOps::gather`／`scatter` に渡すと、`overflow-checks` 有効
/// ビルドで `numel()` 内の乗算が panic しうる（`gather_out_shape`／
/// `scatter_out_shape` は出力 shape の要素数をチェックするだけで、
/// `input`／`index`／`src` それぞれの実体化前 shape 自体はここまで
/// 検査していない）。本関数を各 `.contiguous()` 呼び出しの直前で
/// 呼び、オーバーフロー時は型付きエラー
/// `ShapeError::ElementCountOverflow` を返す（本番経路で panic
/// させない方針。`.claude/rules/coding-rust.md`）。
/// `gather_scatter::checked_numel`（`pub(crate)` ではなく private の
/// ため crate を跨いで共有できない）と同型の検査を複製する。
/// イシュー #1751 で `pub(crate)` へ緩和した（`crate::cast` が同じ
/// 要素数積オーバーフロー検査を再利用するため。可視性の意味論・
/// 検査内容自体は変更しない）。
pub(crate) fn checked_shape_numel(shape: &[usize]) -> Result<usize, ShapeError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(ShapeError::ElementCountOverflow)
}

/// `checked_shape_numel` の要素数積検査に加え、要素型 `T` 換算の
/// バイトサイズが `Vec` の allocation 上限（`isize::MAX` バイト）に
/// 収まるかも検査する（`fandhe_ai_tensor_core::tensor::
/// checked_numel_for::<T>` と同型の独立複製。同関数は `pub(crate)` で
/// クレートを跨いで共有できないため。`checked_shape_numel` 単体は
/// 要素数積が `usize` の範囲に収まるかしか見ないため、例えば `[1] を
/// broadcast_to([1usize << 63])` した非 contiguous な巨大 view を
/// `interpolate` で小さい `size` へ縮小したり `cast` へそのまま渡すと、
/// `.contiguous()`（内部で無検査の `Vec::with_capacity(numel)` を呼ぶ）
/// が `numel * size_of::<T>() > isize::MAX` で capacity overflow panic
/// する（`checked_shape_numel` 自体は `1usize << 63` を usize
/// オーバーフローと判定しないため通過してしまう）。本番経路 panic
/// 禁止規約 `.claude/rules/coding-rust.md` に反するため、
/// `.contiguous()` 呼び出し直前に本関数で確保前検査する（当初
/// `interpolate` 限定〈イシュー #1834 Cursor Bugbot 指摘〉の
/// `checked_f32_bytes` を、`cast`〈イシュー #1751〉の複数要素型
/// 〈`f32`／`f64`／`i32`／`i64`／`bool`〉に対応するため型パラメータ
/// `T` へ一般化した）。
pub(crate) fn checked_bytes_for<T>(shape: &[usize]) -> Result<usize, ShapeError> {
    let numel = checked_shape_numel(shape)?;
    let elem_size = std::mem::size_of::<T>();
    if elem_size > 0 {
        let bytes = numel
            .checked_mul(elem_size)
            .ok_or(ShapeError::ElementCountOverflow)?;
        if bytes > isize::MAX as usize {
            return Err(ShapeError::ElementCountOverflow);
        }
    }
    Ok(numel)
}

/// CrossEntropy backward の `scale` 検査（driver 非依存の純粋関数）。非有限（NaN・±inf）は
/// `InvalidArgument`、有限値（負値・±0・非正規化数・`f32::MAX` を含む）は受理する。
/// `cross_entropy_loss_backward_device_core` が既存の検査の後・driver 接触の前に呼ぶ
/// （契約: `tensor-core::backend_ops`・所有者承認 2026-11-24・#4365）。
fn validate_cross_entropy_scale(scale: f32, what: &str) -> Result<(), BackendError> {
    if scale.is_finite() {
        Ok(())
    } else {
        Err(BackendError::InvalidArgument(format!(
            "{what}: scale must be finite (got {scale})"
        )))
    }
}

/// `*_into_tracked` が受け取る `out` の driver 前検査（イシュー #3252。A03）: デバイス一致 →
/// shape 一致 → ハンドル型（`CudaBufferHandle`。正規の空ハンドル `storage: None` は許容。イシュー #4463）。
/// 型の誤りを空形状の早期 return の `Unsupported` や driver 接触後の検出へ回さない（CPU の
/// `check_cpu_into_out` と同順）。世代（`StaleDeviceGeneration`）は各本体が `out.generation()` を
/// `resident_generations` へ含めて `begin_driver_call` で検査する。
fn check_into_out(
    out: &DeviceBuffer<f32>,
    ordinal: usize,
    expected_shape: &[usize],
) -> Result<(), BackendError> {
    if out.device() != Device::Cuda(ordinal) {
        return Err(BackendError::DeviceMismatch);
    }
    if out.shape() != expected_shape {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: out.shape().to_vec(),
            rhs: expected_shape.to_vec(),
        }));
    }
    out.downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    Ok(())
}

/// 常駐チェーンの活性化種別をカーネルの `act` 引数（0 = Sigmoid・1 = Tanh・2 = Gelu）へ写す（イシュー #4371）。
/// `Activation` は `#[non_exhaustive]` のため `None`・`Relu`・未知の variant は書き込み前に
/// `Unsupported` で拒否する（ホストや恒等写像へ黙って落とさない。A08）。
fn chain_act_code(act: Activation, name: &str) -> Result<i32, BackendError> {
    match act {
        Activation::Sigmoid => Ok(0),
        Activation::Tanh => Ok(1),
        Activation::Gelu => Ok(2),
        _ => Err(BackendError::Unsupported(format!(
            "{name}: unsupported activation {act:?} (only Sigmoid/Tanh/Gelu)"
        ))),
    }
}

/// 常駐チェーンの LayerNorm 部品（イシュー #4505）が受ける rank 2 入力 `[rows, hidden]` の形状取り出し
/// （rank 違いは `ShapeMismatch`。CPU 部品 `ops_train_chain_parts::ln_rows_hidden` と同じ契約）。
fn ln_rows_hidden(shape: &[usize]) -> Result<(usize, usize), BackendError> {
    match shape {
        [rows, hidden] => Ok((*rows, *hidden)),
        other => Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: other.len(),
        })),
    }
}

/// LayerNorm の `eps` 検査（有限かつ 0 以上。CPU 部品と同じ条件を書き込み前に型付きで拒否する）。
fn ln_check_eps(eps: f32, name: &str) -> Result<(), BackendError> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(BackendError::InvalidArgument(format!(
            "{name}: eps must be finite and non-negative, got {eps}"
        )))
    }
}

/// `v`（部分ビュー）の裏の CUDA ストレージを取り出し、ビュー範囲を型付きエラーで検査する
/// （`CudaStorage::view` は範囲外で panic するため、呼ぶより前に拒否する。A03）。
fn ln_view_storage<'a>(
    v: &DeviceBufferView<'a>,
    numel: usize,
    name: &str,
    what: &str,
) -> Result<&'a crate::memory::CudaStorage, BackendError> {
    let handle = v
        .buffer()
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(full) = handle.storage.as_ref() else {
        return Err(BackendError::DeviceAllocationFailed(format!(
            "{name}: {what} buffer has numel > 0 but no device allocation"
        )));
    };
    if v.offset()
        .checked_add(numel)
        .is_none_or(|end| end > full.len())
    {
        return Err(BackendError::InvalidArgument(format!(
            "{name}: {what} view range exceeds backing buffer (offset={}, numel={numel})",
            v.offset()
        )));
    }
    Ok(full)
}

/// 常駐 LayerNorm（イシュー #4505）の `CudaError` を `BackendError` へ写す。常駐チェーンにはホストへ落ちる
/// 経路がなく、未対応（capture 中・転置カーネル不在）は `Unsupported` の型付きエラーで止める（A08）。
/// 形状系は `InvalidArgument`（事前検査済みのため防御的経路）、起動失敗は `KernelLaunchFailed`、
/// driver 失敗は `map_cuda_error` に従う。
fn map_ln_device_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidRmsNormShape { detail } => BackendError::InvalidArgument(detail),
        CudaError::CaptureExclusionRejected { detail }
        | CudaError::TransposeEntryUnavailable { detail } => BackendError::Unsupported(detail),
        CudaError::ContextCacheUnavailable { detail } => BackendError::KernelLaunchFailed(detail),
        other => map_cuda_error(other),
    }
}

/// 常駐 MultiheadAttention（forward・backward 共通）の入口検査の結果（形状と、driver 呼び出しの世代検査に渡す
/// リソース世代）。`mha_check_params` だけが作る。
struct MhaChecked {
    b: usize,
    l: usize,
    e: usize,
    h: usize,
    io_numel: usize,
    generations: Vec<u64>,
}

/// MultiheadAttention の forward・backward が共有する入口検査（イシュー #4507・#4579。CPU 部品
/// `backend-cpu::ops_train_chain_mha::check_and_load` と同じ検査・同じエラー型・同じ順序）: デバイス・
/// ハンドル型・rank 3・head 数・bias の all-or-none・要素数の積（`checked_mul`）・各射影のデバイスと形状。
/// 最初の確保・起動より前に型付きエラーで返す（REQ-8・OWASP A03）。
fn mha_check_params(
    name: &str,
    ordinal: usize,
    input: &DeviceBuffer<f32>,
    params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
) -> Result<MhaChecked, BackendError> {
    let want = Device::Cuda(ordinal);
    if input.device() != want {
        return Err(BackendError::DeviceMismatch);
    }
    input
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let in_shape = input.shape();
    if in_shape.len() != 3 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 3,
            actual: in_shape.len(),
        }));
    }
    let (b, l, e) = (in_shape[0], in_shape[1], in_shape[2]);
    let h = params.num_heads;
    if h == 0 || e == 0 || !e.is_multiple_of(h) {
        return Err(BackendError::InvalidArgument(format!(
            "{name}: embed_dim {e} must be a positive multiple of num_heads {h}"
        )));
    }
    let projs_in = [
        (&params.q_weight, params.q_bias.as_ref()),
        (&params.k_weight, params.k_bias.as_ref()),
        (&params.v_weight, params.v_bias.as_ref()),
        (&params.out_weight, params.out_bias.as_ref()),
    ];
    // bias は 4 つとも有るか 4 つとも無い（`MultiheadAttentionVars::new` と同じ契約）。
    let any_bias = projs_in.iter().any(|(_, bias)| bias.is_some());
    let all_bias = projs_in.iter().all(|(_, bias)| bias.is_some());
    if any_bias != all_bias {
        return Err(BackendError::InvalidArgument(format!(
            "{name}: biases must be all present or all absent"
        )));
    }
    // 要素数の積はすべて checked で先に確かめる（scores は B*H*L*L）。
    let overflow = || BackendError::ShapeMismatch(ShapeError::ElementCountOverflow);
    let bl = b.checked_mul(l).ok_or_else(overflow)?;
    let io_numel = bl.checked_mul(e).ok_or_else(overflow)?;
    b.checked_mul(h)
        .and_then(|x| x.checked_mul(l))
        .and_then(|x| x.checked_mul(l))
        .ok_or_else(overflow)?;
    let want_shape = |got: &[usize], rhs: &[usize]| {
        BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: got.to_vec(),
            rhs: rhs.to_vec(),
        })
    };
    let mut generations = vec![input.generation()];
    for (w, bias) in projs_in.iter() {
        if w.device() != want {
            return Err(BackendError::DeviceMismatch);
        }
        if w.shape() != [e, e] {
            return Err(want_shape(w.shape(), &[e, e]));
        }
        generations.push(w.buffer().generation());
        if let Some(bias) = bias {
            if bias.device() != want {
                return Err(BackendError::DeviceMismatch);
            }
            if bias.shape() != [e] {
                return Err(want_shape(bias.shape(), &[e]));
            }
            generations.push(bias.buffer().generation());
        }
    }
    Ok(MhaChecked {
        b,
        l,
        e,
        h,
        io_numel,
        generations,
    })
}

/// 常駐チェーンの MultiheadAttention の起動列（`mha.rs`）のエラーを `BackendError` へ写す（イシュー #4507）。
/// 入力起因の形状・引数エラーは `InvalidArgument`、配置・環境が未対応のもの（capture 中・転置カーネル不在・
/// 転置の grid 上限・softmax の整列拒否）は書き込み前の `Unsupported`、ほかは既存の `map_cuda_error`。
fn map_mha_device_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidShape { detail }
        | CudaError::InvalidSoftmaxShape { detail }
        | CudaError::InvalidTransposeShape { detail }
        | CudaError::InvalidElementwiseShape { detail } => BackendError::InvalidArgument(detail),
        CudaError::CaptureExclusionRejected { detail }
        | CudaError::TransposeEntryUnavailable { detail }
        | CudaError::InvalidKernelConfig { detail }
        | CudaError::UnsupportedLaunchLayout { detail } => BackendError::Unsupported(detail),
        CudaError::ContextCacheUnavailable { detail } => BackendError::KernelLaunchFailed(detail),
        other => map_cuda_error(other),
    }
}

/// 常駐チェーンの Embedding（イシュー #4506。`elementwise/embedding.rs`）の `CudaError` を `BackendError` へ写す。
/// 形状系は `InvalidArgument`（plan で事前検査済みのため防御的経路）、capture 中の排他は書き込み前の
/// `Unsupported`、ほかは既存の `map_cuda_error`。
fn map_embedding_device_error(err: CudaError) -> BackendError {
    match err {
        CudaError::InvalidElementwiseShape { detail } => BackendError::InvalidArgument(detail),
        CudaError::CaptureExclusionRejected { detail } => BackendError::Unsupported(detail),
        CudaError::ContextCacheUnavailable { detail } => BackendError::KernelLaunchFailed(detail),
        other => map_cuda_error(other),
    }
}

/// 勾配連結バッファ `storage` の dγ・dβ の範囲（`[off, off + hidden)`）を、互いに重ならない書き込みビューとして
/// `f` へ渡す（イシュー #4505。承認条件 5・監査 §3 (e)）。両方あるときは `with_view_mut_pair`（`first.end <=
/// second.start` が前提）のため、offset の小さい側を先にして渡し、`f` へは常に `(dw, db)` の順で返す。
/// 範囲の検査（`checked_add`・`end <= numel`・重なり）は呼び出し側が書き込み前に済ませている。破れた場合は
/// panic せず `InvalidArgument`。
fn with_ln_grad_views<R>(
    storage: Option<&mut CudaStorage>,
    hidden: usize,
    (dw_off, db_off): (Option<usize>, Option<usize>),
    f: impl FnOnce(Option<CudaArgMut<'_>>, Option<CudaArgMut<'_>>) -> R,
) -> Result<R, BackendError> {
    let bad = || {
        BackendError::InvalidArgument(
            "layer_norm backward: dw/db ranges are not disjoint views of the gradient buffer"
                .to_string(),
        )
    };
    // dγ／dβ がともに不要（affine なし）なら grad のストレージは要らない（空の grad ハンドルでも成立させる）。
    if dw_off.is_none() && db_off.is_none() {
        return Ok(f(None, None));
    }
    let Some(storage) = storage else {
        return Err(bad());
    };
    match (dw_off, db_off) {
        (None, None) => Ok(f(None, None)),
        (Some(a), None) => Ok(f(Some(storage.view_mut(a..a + hidden)), None)),
        (None, Some(b)) => Ok(f(None, Some(storage.view_mut(b..b + hidden)))),
        (Some(a), Some(b)) if a <= b => storage
            .with_view_mut_pair(a..a + hidden, b..b + hidden, |dw, db| f(Some(dw), Some(db)))
            .ok_or_else(bad),
        (Some(a), Some(b)) => storage
            .with_view_mut_pair(b..b + hidden, a..a + hidden, |db, dw| f(Some(dw), Some(db)))
            .ok_or_else(bad),
    }
}

/// 確保版の本体 `*_core(.., None)` が返す `Some(出力)` を取り出す（`None` は内部矛盾）。
fn expect_owned_out(
    r: Option<DeviceBuffer<f32>>,
    what: &str,
) -> Result<DeviceBuffer<f32>, BackendError> {
    r.ok_or_else(|| {
        BackendError::InvalidArgument(format!("{what}: output buffer missing (internal error)"))
    })
}

impl CudaBackendOps {
    /// [`BackendOps::relu_backward_mask_device`]／
    /// [`BackendOps::relu_backward_mask_device_tracked`] の共有本体（イシュー
    /// #3221。Metal の `relu_backward_mask_device_impl` と同じ二重化回避）。
    ///
    /// 手順は `binary_elementwise_device` と同じ: device 一致 → 形状検証
    /// （`relu_mask_model::plan_relu_mask`。driver 呼び出しと範囲外で panic する
    /// `CudaStorage::view` より前。A03）→ 世代・poison 検査 → 空形状の早期
    /// return → view 切り出し → 出力確保（呼び出し元へ渡るため
    /// `static_cuda_memory`。`linear_forward_device` と同じ判断）→ 起動。
    /// `download`・`synchronize`・H2D／D2H はしない（同期点は呼び出し元へ集約。
    /// 起動エラーは次の同期点で poison／世代検査から観測される）。view の起点
    /// ずらしは `CudaStorage::view` のスライスで渡すためカーネルに offset
    /// 引数はない。
    fn relu_backward_mask_device_impl(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.relu_backward_mask_device_core(g, g_layout, mask_src, None)?;
        expect_owned_out(r, "relu_backward_mask_device")
    }

    /// [`Self::relu_backward_mask_device_impl`] の本体。`out` が `Some` なら呼び出し元の
    /// 既存バッファへ書き（確保しない。イシュー #3252）、`None` なら確保して `Some(出力)` を返す。
    /// カーネル `ew_relu_mask_select_f32` は論理形の全要素へ無条件に代入する（`out[idx] = ..`。
    /// 既存値を読まない）ため、再利用バッファでも確保版（memset 済み）と bit 一致する。
    /// 空形状は `out` ありなら確保経路へ任せる `Unsupported`。
    fn relu_backward_mask_device_core(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        if g.device() != Device::Cuda(self.ordinal)
            || mask_src.device() != Device::Cuda(self.ordinal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::relu_mask_model::plan_relu_mask(g.shape(), g_layout, mask_src.shape())?;
        let logical = plan.logical_shape();
        let numel = plan.numel;
        let mut resident_generations =
            vec![g.buffer().generation(), mask_src.buffer().generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &logical)?;
            resident_generations.push(o.generation());
        }

        if numel == 0 {
            if out.is_some() {
                return Err(BackendError::Unsupported(
                    "relu_backward_mask_device_into_tracked: empty output is handled by the \
                     allocating path"
                        .to_string(),
                ));
            }
            // 早期 return でも poison 状態・世代は fail-closed に検査する
            // （`binary_elementwise_device` の `numel == 0` と同じ理由）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&logical)?;
            // 確保の後に入力世代を再検査する（最初の検査の token は確保前に解放されるため、
            // その間に invalidate が完了すると旧世代の入力へ新世代の空バッファを成功で返せる）。
            // 世代が変わっていれば `StaleDeviceGeneration` を返す。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(Some(empty));
        }

        let g_handle = g
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(g_full) = g_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "relu_backward_mask_device: g buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let mask_handle = mask_src
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(mask_full) = mask_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "relu_backward_mask_device: mask_src buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        // `CudaStorage::view` は範囲外で panic するため、先に型付きエラーで
        // 拒否する（`DeviceBufferView::new` も検査済みだが fail-closed で再検査）。
        let in_range =
            |off: usize, full_len: usize| off.checked_add(numel).is_some_and(|end| end <= full_len);
        if !in_range(g.offset(), g_full.len()) || !in_range(mask_src.offset(), mask_full.len()) {
            return Err(BackendError::InvalidArgument(format!(
                "relu_backward_mask_device: view range exceeds backing buffer \
                 (g_offset={}, mask_offset={}, numel={numel})",
                g.offset(),
                mask_src.offset()
            )));
        }
        let g_arg = g_full.view(g.offset()..g.offset() + numel);
        let mask_arg = mask_full.view(mask_src.offset()..mask_src.offset() + numel);

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&logical)?)
            }
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, numel, "relu_backward_mask_device: out")?.as_arg_mut();

        let ew = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_elementwise(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                ew.launch_relu_mask_select_resident(
                    &g_arg,
                    &mask_arg,
                    &mut out_arg,
                    plan.rows,
                    plan.cols,
                    plan.g_transposed,
                )
            },
        )?;

        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(owned)
    }

    /// `max_pool2d_forward_device_tracked`／`max_pool2d_backward_device_tracked` の共有本体
    /// （イシュー #4504。親 #4487。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §7 の
    /// forward = CU-9、backward = CU-9 → ゼロ化 → CU-7）。
    ///
    /// # 役割と呼び出し文脈
    /// `autodiff` の常駐チェーン（`train_chain/conv_train.rs`）が `BackendOps` 越しに呼ぶ。`g` が
    /// `None` なら forward（出力 `[N, C, Hout, Wout]`）、`Some` なら backward（出力 dX `[N, C, H, W]`）。
    /// 起動は `CudaPooling::launch_max_pool2d_forward`／`launch_max_pool2d_backward` へ委譲し、
    /// ストリームへ積むだけで `download`・`synchronize`・D2H はしない（同期点は呼び出し元の
    /// `download` へ集約）。H2D もしない: backward の形状配列は step の外で
    /// `BackendOps::prepare_max_pool2d_device` が用意し、未準備なら転送せず型付きエラーで拒否する。
    /// 失敗の表現は型付き `Err` のみで、`DispatchFailureCell` は使わない（CUDA は値としての失敗表現を
    /// 持たない。`DispatchFailureCell` は NaN 方式のバックエンド向け）。
    ///
    /// # 境界検査（REQ-8・OWASP A03）
    /// デバイス・形状（rank 4・`g` の shape 一致）・`H·W <= i32::MAX`・ビューの範囲は、確保・起動より前に
    /// 型付きエラーで検査し panic させない。CPU 部品にある「ホストでの索引範囲検査」は、デバイスでは D2H が
    /// 要るため置かない（索引は CU-9 が `[0, H·W)` で書いた値だけで、CU-7 は比較にしか使わない。不正が
    /// あっても範囲外アクセスにはならない）。ホストへ黙って落とさない（`PoolingSizeLimitExceeded` も
    /// `Unsupported` の型付きエラーで止める）。
    fn max_pool2d_device_core(
        &self,
        input: DeviceBufferView<'_>,
        g: Option<DeviceBufferView<'_>>,
        params: &Pool2dParams,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let want = Device::Cuda(self.ordinal);
        if input.device() != want || g.as_ref().is_some_and(|g| g.device() != want) {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let in_shape: [usize; 4] = input.shape().try_into().map_err(|_| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: input.shape().len(),
            })
        })?;
        crate::pooling::check_max_index_range(in_shape[2], in_shape[3])
            .map_err(BackendError::ShapeMismatch)?;
        if let Some(g) = g.as_ref()
            && g.shape() != out_shape.as_slice()
        {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: g.shape().to_vec(),
                rhs: out_shape.clone(),
            }));
        }
        let numel_in = checked_bytes_for::<f32>(&in_shape)
            .map_err(BackendError::ShapeMismatch)
            .map(|_| in_shape.iter().product::<usize>())?;
        let numel_out: usize = out_shape.iter().product();
        let result_shape: Vec<usize> = if g.is_some() {
            in_shape.to_vec()
        } else {
            out_shape.clone()
        };

        let mut resident_generations = vec![input.buffer().generation()];
        if let Some(g) = g.as_ref() {
            resident_generations.push(g.buffer().generation());
        }

        if numel_in == 0 || numel_out == 0 {
            // 空（N=0／C=0）。poison・世代は早期 return でも fail-closed に検査する。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&result_shape)?;
            // 確保の後に入力世代を再検査する（`relu_backward_mask_device_core` と同じ理由）。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(empty);
        }

        let in_full = max_pool_view_storage(&input, numel_in, "input")?;
        let in_arg = in_full.view(input.offset()..input.offset() + numel_in);
        let g_full = match g.as_ref() {
            Some(g) => Some(max_pool_view_storage(g, numel_out, "g")?),
            None => None,
        };
        let g_arg = match (g.as_ref(), g_full) {
            (Some(g), Some(full)) => Some(full.view(g.offset()..g.offset() + numel_out)),
            _ => None,
        };

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_buf = mem.alloc_zeroed(&result_shape)?;
        let result_numel: usize = result_shape.iter().product();
        let mut out_arg =
            cuda_storage_mut(&mut out_buf, result_numel, "max_pool2d_device: out")?.as_arg_mut();

        let pooling = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_pooling(&device),
        )?;
        let window = (
            params.kernel_size(),
            params.stride(),
            params.padding(),
            params.dilation(),
        );
        match g_arg {
            None => {
                self.with_driver_call(&resident_generations, map_max_pool_device_error, || {
                    pooling.launch_max_pool2d_forward(&in_arg, &mut out_arg, in_shape, window)
                })?
            }
            Some(g_arg) => {
                let gs = self.with_driver_call(
                    &resident_generations,
                    |e| BackendError::CudaUnavailable(e.to_string()),
                    || context_cache::cached_gather_scatter(&device),
                )?;
                self.with_driver_call(&resident_generations, map_max_pool_device_error, || {
                    pooling.launch_max_pool2d_backward(
                        &gs,
                        (&in_arg, &g_arg),
                        &mut out_arg,
                        in_shape,
                        window,
                    )
                })?
            }
        }
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(out_buf)
    }
    /// [`BackendOps::layer_norm_forward_device_tracked`]／`..._into_tracked` の共有本体（イシュー #4505。
    /// 親 #4487。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §18 の CU-3）。
    ///
    /// # 役割と呼び出し文脈
    /// `autodiff` の常駐チェーン（`train_chain.rs` の `PART_LN`）が `BackendOps` 越しに呼ぶ。CPU 部品
    /// （`backend-cpu::ops_train_chain_parts::layer_norm_forward_device_core`）と**同じ検査・同じエラー型・
    /// 同じ順序**で、起動は `CudaLayerNorm::launch_layer_norm_forward` へ委譲する（ホスト経路
    /// `BackendOps::layer_norm` と同じカーネル・同じ起動 config なので同一デバイスの Tape と bit 一致する）。
    /// ストリームへ積むだけで `download`・`synchronize`・H2D・D2H はしない。`out` が `Some` で `numel == 0` の
    /// ときは契約どおり `Unsupported`（確保版へ任せる）。失敗の表現は型付き `Err` のみで
    /// `DispatchFailureCell` は使わない（CUDA は値としての失敗表現を持たない）。
    ///
    /// # 境界検査（REQ-8・OWASP A03）
    /// rank・`eps`・`weight`／`bias` の shape・要素数の overflow と `i32` 上限・デバイス・ハンドル型・
    /// ビュー範囲は、確保・起動より前に型付きエラーで検査し panic させない。
    fn layer_norm_forward_device_core(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let name = if out.is_some() {
            "layer_norm_forward_device_into_tracked"
        } else {
            "layer_norm_forward_device_tracked"
        };
        let (rows, hidden) = ln_rows_hidden(src.shape())?;
        ln_check_eps(eps, name)?;
        let logical = [rows, hidden];
        for p in [weight.as_ref(), bias.as_ref()].into_iter().flatten() {
            if p.shape() != [hidden] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: p.shape().to_vec(),
                    rhs: vec![hidden],
                }));
            }
        }
        let numel = rows.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
        if numel > i32::MAX as usize {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: rows*hidden={numel} exceeds i32::MAX"
            )));
        }
        let want = Device::Cuda(self.ordinal);
        for dev in [
            Some(src.device()),
            weight.as_ref().map(|w| w.device()),
            bias.as_ref().map(|b| b.device()),
        ]
        .into_iter()
        .flatten()
        {
            if dev != want {
                return Err(BackendError::DeviceMismatch);
            }
        }
        // 空形状の早期 return より前にハンドル型を検証する（正規の空ハンドル `storage: None` は許容）。
        for v in [Some(&src), weight.as_ref(), bias.as_ref()]
            .into_iter()
            .flatten()
        {
            v.buffer()
                .downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
        }
        let mut resident_generations = vec![src.buffer().generation()];
        for v in [weight.as_ref(), bias.as_ref()].into_iter().flatten() {
            resident_generations.push(v.buffer().generation());
        }
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &logical)?;
            o.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            resident_generations.push(o.generation());
        }

        if numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            // `out` ありの空形状は確保経路へ任せる `Unsupported` だが、返す前に全バッファの世代・poison を
            // 検査済みにする（`StaleDeviceGeneration` を `Unsupported` で隠さない）。
            if out.is_some() {
                return Err(BackendError::Unsupported(format!(
                    "{name}: empty output is handled by the allocating path"
                )));
            }
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&logical)?;
            // 確保の後に入力世代を再検査する（`activation_backward_device_core` と同じ理由）。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(Some(empty));
        }

        let x_full = ln_view_storage(&src, numel, name, "src")?;
        let x_arg = x_full.view(src.offset()..src.offset() + numel);
        let w_arg = match weight.as_ref() {
            Some(w) => Some(
                ln_view_storage(w, hidden, name, "weight")?.view(w.offset()..w.offset() + hidden),
            ),
            None => None,
        };
        let b_arg = match bias.as_ref() {
            Some(b) => Some(
                ln_view_storage(b, hidden, name, "bias")?.view(b.offset()..b.offset() + hidden),
            ),
            None => None,
        };

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&logical)?)
            }
        };
        let mut out_arg = cuda_storage_mut(out_buf, numel, name)?.as_arg_mut();
        let ln = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_layer_norm(&device),
        )?;
        self.with_driver_call(&resident_generations, map_ln_device_error, || {
            ln.launch_layer_norm_forward(
                &x_arg,
                (w_arg.as_ref(), b_arg.as_ref()),
                &mut out_arg,
                (rows, hidden),
                eps,
            )
        })?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(owned)
    }

    /// [`BackendOps::multihead_attention_forward_device_tracked`] の本体（イシュー #4507。親 #4487。
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §20）。
    ///
    /// # 役割と呼び出し文脈
    /// `autodiff` の常駐チェーン（eval の `mha_eval.rs`・`dense_seq_eval.rs`、学習の `mha_train.rs`）が
    /// `BackendOps` 越しに呼ぶ。CPU 部品（`backend-cpu::ops_train_chain_mha::check_and_load`）と**同じ検査・
    /// 同じエラー型・同じ順序**で形状を検査し直し、起動列は `mha::CudaMha::launch_forward` へ委譲する
    /// （起動はすべて既存の承認済みヘルパー。本関数に `unsafe` はない）。ストリームへ積むだけで `download`・
    /// `synchronize`・H2D・D2H はしない。
    ///
    /// # 失敗の境界
    /// 形状・head 数・bias の all-or-none・要素数の積・`i32` の上限・デバイス・ハンドル型・ビュー範囲・TF32 系
    /// 精度モード・CUDA Graph capture・転置の可否・スケール定数が準備済みかは、出力の確保・最初の起動より前に
    /// 型付きエラーで返す（fail-closed。REQ-8・OWASP A03）。空形状は世代・poison を検査したうえで
    /// `Unsupported`（確保版へ任せる契約）。
    fn multihead_attention_forward_device_core(
        &self,
        input: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        const NAME: &str = "multihead_attention_forward_device_tracked";
        let in_shape = input.shape();
        let MhaChecked {
            b,
            l,
            e,
            h,
            io_numel,
            generations,
            ..
        } = mha_check_params(NAME, self.ordinal, input, params)?;
        let projs_in = [
            (&params.q_weight, params.q_bias.as_ref()),
            (&params.k_weight, params.k_bias.as_ref()),
            (&params.v_weight, params.v_bias.as_ref()),
            (&params.out_weight, params.out_bias.as_ref()),
        ];
        // 空形状は世代・poison を検査してから `Unsupported`（確保版へ任せる。`StaleDeviceGeneration` を隠さない）。
        if io_numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Err(BackendError::Unsupported(format!(
                "{NAME}: empty/degenerate shape is left to the allocating path"
            )));
        }
        let dims = crate::mha::MhaDims::new(b, l, e, h).map_err(map_mha_device_error)?;
        // 本経路は FP32-strict の GEMM（Tape の `gemm`／`gemm_batched` と同じ関数）だけを再現する。
        // TF32 系の opt-in 中は黙って別精度で計算せず、書き込み前に拒否する（A04・A08）。
        if crate::precision::gemm_precision() != crate::precision::CudaGemmPrecision::Fp32Strict {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: only the FP32-strict GEMM precision mode is reproduced bit-for-bit"
            )));
        }

        // storage の取り出しとビュー範囲の検査（確保・起動より前）。
        let in_view = DeviceBufferView::new(input, 0, in_shape)?;
        let x_arg = ln_view_storage(&in_view, io_numel, NAME, "input")?.view(0..io_numel);
        let mut proj_args: Vec<crate::mha::MhaProjArg<'_>> = Vec::with_capacity(4);
        for (w, bias) in projs_in.iter() {
            let w_arg =
                ln_view_storage(w, e * e, NAME, "weight")?.view(w.offset()..w.offset() + e * e);
            let b_arg = match bias {
                Some(bv) => {
                    Some(ln_view_storage(bv, e, NAME, "bias")?.view(bv.offset()..bv.offset() + e))
                }
                None => None,
            };
            proj_args.push(crate::mha::MhaProjArg { w: w_arg, b: b_arg });
        }
        let Ok(projs): Result<[crate::mha::MhaProjArg<'_>; 4], _> = proj_args.try_into() else {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: projection list length mismatch (internal error)"
            )));
        };

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let (gemm, softmax, ew, mha) = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                Ok((
                    context_cache::cached_gemm(&device)?,
                    context_cache::cached_softmax(&device)?,
                    context_cache::cached_elementwise(&device)?,
                    context_cache::cached_mha(&device)?,
                ))
            },
        )?;
        // 出力の確保より前に、起動できる状態かを検査する（capture 中・転置の可否・スケール定数の準備）。
        mha.check_ready(&gemm, &dims)
            .map_err(map_mha_device_error)?;

        // 出力は呼び出し元へ escape するため `static_cuda_memory`（`memory_ops()` と同一インスタンス）で確保する。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_buf = mem.alloc_zeroed(in_shape)?;
        let mut out_arg = cuda_storage_mut(&mut out_buf, io_numel, NAME)?.as_arg_mut();
        self.with_driver_call(&generations, map_mha_device_error, || {
            mha.launch_forward((&gemm, &softmax, &ew), &x_arg, &projs, &mut out_arg, &dims)
        })?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(out_buf)
    }

    /// [`BackendOps::multihead_attention_backward_device_tracked`] の本体（イシュー #4579。親 #4508。
    /// `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §21.10）。
    ///
    /// # 役割と呼び出し文脈
    /// `autodiff` の常駐チェーン（`mha_train.rs`）が `BackendOps` 越しに呼ぶ。CPU 部品
    /// （`backend-cpu::ops_train_chain_mha::multihead_attention_backward_device_core`）と**同じ検査・同じ
    /// エラー型・同じ順序**で入力を検査し直し、起動列は `mha::CudaMha::launch_backward` へ委譲する
    /// （起動はすべて既存の承認済みヘルパーで、本関数に `unsafe` はない）。dx は `static_cuda_memory` で確保して
    /// 返し、8 本の勾配は `grads` の指定区間へ上書きする。同期・H2D・D2H はしない（同期点は呼び出し元の
    /// `download` へ集約）。
    ///
    /// # 失敗の境界（all-or-nothing）
    /// 形状・head 数・bias の all-or-none・bias offset の一致・8 区間の範囲と重なり・要素数の積・`i32` の上限・
    /// `k = B*L` の上限と転置の grid.y 上限・デバイス・ハンドル型・TF32 系精度モード・CUDA Graph capture・
    /// スケール定数が準備済みかは、dx の確保・最初の起動より前に型付きエラーで返す。この範囲の `Err` では
    /// `grads` も dx も 1 要素も変えない。**書き込み開始後**（dx の最終加算以降。`grads` への D2D コピー途中を含む）の
    /// driver 失敗はロールバックできない。その場合は `with_driver_call` が ordinal を poison し、チェーン側の
    /// poison 検査が以降の step を止める（監査記録 §21.10）。空形状は世代・poison を検査したうえで `Unsupported`。
    fn multihead_attention_backward_device_core(
        &self,
        input: &DeviceBuffer<f32>,
        upstream: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        grads: &mut DeviceBuffer<f32>,
        offsets: &fandhe_ai_tensor_core::MhaBackwardGradOffsets,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        const NAME: &str = "multihead_attention_backward_device_tracked";
        let want = Device::Cuda(self.ordinal);
        let in_shape = input.shape();
        let MhaChecked {
            b,
            l,
            e,
            h,
            io_numel,
            mut generations,
            ..
        } = mha_check_params(NAME, self.ordinal, input, params)?;
        // 上流勾配は入力と同じ `[B, L, E]` の行優先（CPU 部品と同じ順序で検査する）。
        if upstream.device() != want || grads.device() != want {
            return Err(BackendError::DeviceMismatch);
        }
        upstream
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        grads
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if upstream.shape() != in_shape {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: upstream.shape().to_vec(),
                rhs: in_shape.to_vec(),
            }));
        }
        // offset の bias の有無は params の bias と一致させる。
        let has_bias = params.q_bias.is_some();
        let off_bias = [
            offsets.q_bias,
            offsets.k_bias,
            offsets.v_bias,
            offsets.out_bias,
        ];
        let any_off = off_bias.iter().any(Option::is_some);
        if any_off != has_bias || any_off != off_bias.iter().all(Option::is_some) {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: bias offsets must be all present exactly when the biases are present"
            )));
        }
        let dest = crate::mha::MhaGradDest {
            w: [
                offsets.q_weight,
                offsets.k_weight,
                offsets.v_weight,
                offsets.out_weight,
            ],
            b: match off_bias {
                [Some(q), Some(k), Some(v), Some(o)] => Some([q, k, v, o]),
                _ => None,
            },
        };
        // 8 区間の範囲と重なりを書き込み前に確かめる（`checked_add`・バッファ長以内・互いに素）。
        dest.validate(grads.numel(), e)
            .map_err(map_mha_device_error)?;
        generations.push(upstream.generation());
        generations.push(grads.generation());
        // 空形状は世代・poison を検査してから `Unsupported`（確保版へ任せる。`StaleDeviceGeneration` を隠さない）。
        if io_numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Err(BackendError::Unsupported(format!(
                "{NAME}: empty/degenerate shape is left to the allocating path"
            )));
        }
        let dims = crate::mha::MhaDims::new(b, l, e, h).map_err(map_mha_device_error)?;
        dims.check_backward_bounds().map_err(map_mha_device_error)?;
        // 本経路は FP32-strict の GEMM（Tape の `gemm`／`gemm_batched` と同じ関数）だけを再現する。
        // TF32 系の opt-in 中は黙って別精度で計算せず、書き込み前に拒否する（A04・A08）。
        if crate::precision::gemm_precision() != crate::precision::CudaGemmPrecision::Fp32Strict {
            return Err(BackendError::Unsupported(format!(
                "{NAME}: only the FP32-strict GEMM precision mode is reproduced bit-for-bit"
            )));
        }

        // storage の取り出しとビュー範囲の検査（確保・起動より前）。入力・上流勾配は確保の先頭から切り出す。
        let based_err = |e: CudaError| BackendError::InvalidArgument(format!("{NAME}: {e}"));
        let in_view = DeviceBufferView::new(input, 0, in_shape)?;
        let x_full = ln_view_storage(&in_view, io_numel, NAME, "input")?;
        let x_origin = BasedArg::storage(x_full);
        let x_based = x_origin.sub(0, io_numel).map_err(based_err)?;
        let up_view = DeviceBufferView::new(upstream, 0, in_shape)?;
        let up_full = ln_view_storage(&up_view, io_numel, NAME, "upstream")?;
        let up_origin = BasedArg::storage(up_full);
        let up_based = up_origin.sub(0, io_numel).map_err(based_err)?;
        let projs_in = [
            (&params.q_weight, params.q_bias.as_ref()),
            (&params.k_weight, params.k_bias.as_ref()),
            (&params.v_weight, params.v_bias.as_ref()),
            (&params.out_weight, params.out_bias.as_ref()),
        ];
        // weight は確保全体を起点にして `sub` で切り出す（offset をビューと一体で運ぶ。#4573）。
        let mut w_origins: Vec<BasedArg<'_>> = Vec::with_capacity(4);
        for (w, _) in projs_in.iter() {
            w_origins.push(BasedArg::storage(ln_view_storage(
                w,
                e * e,
                NAME,
                "weight",
            )?));
        }
        let mut proj_args: Vec<crate::mha::MhaBackwardProj<'_>> = Vec::with_capacity(4);
        for ((w, bias), origin) in projs_in.iter().zip(w_origins.iter()) {
            let w_based = origin.sub(w.offset(), e * e).map_err(based_err)?;
            let b_arg = match bias {
                Some(bv) => {
                    Some(ln_view_storage(bv, e, NAME, "bias")?.view(bv.offset()..bv.offset() + e))
                }
                None => None,
            };
            proj_args.push(crate::mha::MhaBackwardProj {
                w: w_based,
                b: b_arg,
            });
        }
        let Ok(projs): Result<[crate::mha::MhaBackwardProj<'_>; 4], _> = proj_args.try_into()
        else {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: projection list length mismatch (internal error)"
            )));
        };

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let (gemm, softmax, ew, reduce, softmax_vjp, mha) = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                Ok((
                    context_cache::cached_gemm(&device)?,
                    context_cache::cached_softmax(&device)?,
                    context_cache::cached_elementwise(&device)?,
                    context_cache::cached_reduce(&device)?,
                    context_cache::cached_softmax_vjp(&device)?,
                    context_cache::cached_mha(&device)?,
                ))
            },
        )?;
        // dx の確保より前に、起動できる状態かを検査する（capture 中・転置の可否・スケール定数の準備）。
        mha.check_ready(&gemm, &dims)
            .map_err(map_mha_device_error)?;

        // 出力は呼び出し元へ escape するため `static_cuda_memory`（`memory_ops()` と同一インスタンス）で確保する。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut dx_buf = mem.alloc_zeroed(in_shape)?;
        let mut dx_arg = cuda_storage_mut(&mut dx_buf, io_numel, NAME)?.as_arg_mut();
        let grad_numel = grads.numel();
        let grads_handle = grads
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(grads_storage) = grads_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{NAME}: gradient buffer has numel > 0 but no device allocation"
            )));
        };
        if grads_storage.len() < grad_numel {
            return Err(BackendError::InvalidArgument(format!(
                "{NAME}: gradient buffer is shorter than its shape"
            )));
        }
        let suite = crate::mha::MhaBackwardSuite {
            gemm: &gemm,
            softmax: &softmax,
            ew: &ew,
            reduce: &reduce,
            softmax_vjp: &softmax_vjp,
        };
        self.with_driver_call(&generations, map_mha_device_error, || {
            mha.launch_backward(
                &suite,
                &x_based,
                &up_based,
                &projs,
                &mut dx_arg,
                grads_storage,
                &dest,
                &dims,
            )
        })?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(dx_buf)
    }
    /// [`BackendOps::layer_norm_backward_device_tracked`]／`..._into_tracked` の共有本体（イシュー #4505。
    /// 監査 §18 の CU-4・CU-5）。契約・検査・エラー型・順序は CPU 部品
    /// （`backend-cpu::ops_train_chain_parts::layer_norm_backward_device_core`）と同じで、起動は
    /// `CudaNormBackward::launch_layer_norm_backward`（転置 → dx → dγ／dβ を同一ストリームへ積む）へ委譲する。
    ///
    /// dγ・dβ は `grad` の指定範囲へ**上書き**する（加算しない。trait の契約とカーネルの `dw[col] =` が一致
    /// することを監査 §14.3 の項目として確認済み）。`Err` のとき `grad` も出力も書かない（検査はすべて最初の
    /// 書き込み・起動より前）。`rows == 0` では dγ／dβ の範囲を 0 で埋める（ホスト経路の `vec![0.0; hidden]` と
    /// 同値）。`out` が `Some` で `numel == 0` のときは書き込み前に `Unsupported`。
    #[allow(clippy::too_many_arguments)] // 部品の契約（trait）と同じ引数列。
    fn layer_norm_backward_device_core(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        eps: f32,
        grad: &mut DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        let name = if out.is_some() {
            "layer_norm_backward_device_into_tracked"
        } else {
            "layer_norm_backward_device_tracked"
        };
        let (rows, hidden) = ln_rows_hidden(x.shape())?;
        ln_check_eps(eps, name)?;
        let g_shape = g.shape();
        if g_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: g_shape.len(),
            }));
        }
        let g_logical = match g_layout {
            DeviceMatrixLayout::RowMajor => [g_shape[0], g_shape[1]],
            DeviceMatrixLayout::Transposed => [g_shape[1], g_shape[0]],
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "{name}: unsupported layout {g_layout:?}"
                )));
            }
        };
        let logical = [rows, hidden];
        if g_logical != logical {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: g_logical.to_vec(),
                rhs: logical.to_vec(),
            }));
        }
        if let Some(w) = weight.as_ref()
            && w.shape() != [hidden]
        {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: w.shape().to_vec(),
                rhs: vec![hidden],
            }));
        }
        // dγ は weight があるときだけ、dβ は bias があるときだけ要る（呼び出し側が offset の有無で伝える）。
        if weight.is_some() != dw_offset.is_some() {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: dw_offset must be Some exactly when weight is Some"
            )));
        }
        let numel = rows.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))?;
        if numel > i32::MAX as usize {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: rows*hidden={numel} exceeds i32::MAX"
            )));
        }
        let want = Device::Cuda(self.ordinal);
        for dev in [
            Some(x.device()),
            Some(g.device()),
            Some(grad.device()),
            weight.as_ref().map(|w| w.device()),
        ]
        .into_iter()
        .flatten()
        {
            if dev != want {
                return Err(BackendError::DeviceMismatch);
            }
        }
        for v in [Some(&x), Some(&g), weight.as_ref()].into_iter().flatten() {
            v.buffer()
                .downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
        }
        grad.downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        // grad の範囲（overflow・範囲外・dγ と dβ の重なり）を書き込み前に確かめる。
        let grad_numel = grad.numel();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2);
        for off in [dw_offset, db_offset].into_iter().flatten() {
            let end = off.checked_add(hidden).ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "{name}: grad offset + hidden overflowed usize"
                ))
            })?;
            if end > grad_numel {
                return Err(BackendError::InvalidArgument(format!(
                    "{name}: grad range [{off}, {end}) exceeds the gradient buffer ({grad_numel})"
                )));
            }
            ranges.push((off, end));
        }
        if let [(a0, a1), (b0, b1)] = ranges[..]
            && hidden > 0
            && a0 < b1
            && b0 < a1
        {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: dw and db ranges overlap in the gradient buffer"
            )));
        }
        let mut resident_generations = vec![x.buffer().generation(), g.buffer().generation()];
        if let Some(w) = weight.as_ref() {
            resident_generations.push(w.buffer().generation());
        }
        resident_generations.push(grad.generation());
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &logical)?;
            o.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            resident_generations.push(o.generation());
        }
        let g_transposed = matches!(g_layout, DeviceMatrixLayout::Transposed);

        if numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            // `out` ありの空形状は書き込み前に `Unsupported`（世代・poison は上で検査済み）。
            if out.is_some() {
                return Err(BackendError::Unsupported(format!(
                    "{name}: empty output is handled by the allocating path"
                )));
            }
            // 失敗しうる処理（確保・確保後の世代再確認）を先にすべて終え、成功が確定してから grad を書く
            // （`Err` のとき grad に触れない契約）。
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&logical)?;
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            if hidden > 0 && (dw_offset.is_some() || db_offset.is_some()) {
                // rows == 0: dγ／dβ をゼロで埋める（`memset`。H2D ではない）。
                let stream = device.stream().clone();
                let storage = cuda_storage_mut(grad, grad_numel, name)?;
                with_ln_grad_views(Some(storage), hidden, (dw_offset, db_offset), |dw, db| {
                    self.with_driver_call(
                        &resident_generations,
                        |e| BackendError::KernelLaunchFailed(e.to_string()),
                        || {
                            for mut a in [dw, db].into_iter().flatten() {
                                a.zero_fill(&stream)?;
                            }
                            Ok(())
                        },
                    )
                })??;
            }
            return Ok(Some(empty));
        }

        let x_full = ln_view_storage(&x, numel, name, "x")?;
        let x_arg = x_full.view(x.offset()..x.offset() + numel);
        let g_full = ln_view_storage(&g, numel, name, "g")?;
        let g_arg = g_full.view(g.offset()..g.offset() + numel);
        let w_arg = match weight.as_ref() {
            Some(w) => Some(
                ln_view_storage(w, hidden, name, "weight")?.view(w.offset()..w.offset() + hidden),
            ),
            None => None,
        };

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&logical)?)
            }
        };
        let mut dx_arg = cuda_storage_mut(out_buf, numel, name)?.as_arg_mut();
        let nb = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_norm_backward(&device),
        )?;
        let gemm = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;
        // affine なし（dγ・dβ とも不要）では grad のストレージを取得しない。
        let grad_storage = if dw_offset.is_some() || db_offset.is_some() {
            Some(cuda_storage_mut(grad, grad_numel, name)?)
        } else {
            None
        };
        with_ln_grad_views(grad_storage, hidden, (dw_offset, db_offset), |dw, db| {
            self.with_driver_call(&resident_generations, map_ln_device_error, || {
                nb.launch_layer_norm_backward(
                    &gemm,
                    (&x_arg, w_arg.as_ref()),
                    (&g_arg, g_transposed),
                    &mut dx_arg,
                    (dw, db),
                    (rows, hidden, eps),
                )
            })
        })??;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(owned)
    }

    /// [`BackendOps::activation_forward_device_tracked`]／`..._into_tracked` の共有本体
    /// （イシュー #4371。常駐学習チェーンの中間層 Sigmoid・Tanh の forward）。
    ///
    /// 手順は `relu_backward_mask_device_core` と同じ: 種別検査（Sigmoid・Tanh 以外は書き込み前に
    /// `Unsupported`。A08）→ device 一致 → 形状検査（要素数は `i32` 上限。driver 呼び出しと範囲外で
    /// panic する `CudaStorage::view` より前。A03）→ 世代・poison 検査 → 空形状の扱い → view 切り出し →
    /// 出力確保（呼び出し元へ渡るため `static_cuda_memory`）→ 起動。`download`・`synchronize`・H2D／D2H は
    /// しない（ストリーム順序契約。起動エラーは次の同期点で poison／世代検査から観測される）。
    /// `out` が `Some` なら呼び出し元の既存バッファへ書き（確保しない）、`None` なら確保して返す。
    /// カーネルは論理形の全要素へ無条件に代入する（既存値を読まない）ため、再利用バッファでも確保版と
    /// bit 一致する。空形状は `out` ありなら確保経路へ任せる `Unsupported`。
    /// `DispatchFailureCell` は使わない（CUDA は共有コマンドバッファのバッチングを持たない。設計 §5）。
    fn activation_forward_device_core(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let name = if out.is_some() {
            "activation_forward_device_into_tracked"
        } else {
            "activation_forward_device_tracked"
        };
        let code = chain_act_code(act, name)?;
        if src.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let shape = src.shape().to_vec();
        let numel = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidArgument(format!("{name}: element count overflows usize"))
            })?;
        if i32::try_from(numel).is_err() {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: numel={numel} must fit in i32 (kernel argument type)"
            )));
        }
        // 空形状の早期 return より前にハンドル型を検証する（正規の空ハンドル `storage: None` は許容）。
        let src_handle = src
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let mut resident_generations = vec![src.buffer().generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &shape)?;
            // 出力側も空形状の早期 return より前にハンドル型を検証する（別型の空 `out` を
            // `Unsupported` で隠さない。正規の空ハンドル `storage: None` は許容）。
            o.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            resident_generations.push(o.generation());
        }

        if numel == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する
            // （`relu_backward_mask_device_core` の `numel == 0` と同じ理由）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            // `out` ありの空形状は確保経路へ任せる `Unsupported` だが、返す前に出力を含む全バッファの
            // 世代・poison を検査済みにする（`StaleDeviceGeneration` を `Unsupported` で隠さない。設計 §3）。
            if out.is_some() {
                return Err(BackendError::Unsupported(format!(
                    "{name}: empty output is handled by the allocating path"
                )));
            }
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&shape)?;
            // 確保の後に入力世代を再検査する（最初の検査の token は確保前に解放されるため、
            // その間に invalidate が完了すると旧世代の入力へ新世代の空バッファを成功で返せる）。
            // 世代が変わっていれば `StaleDeviceGeneration` を返す。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(Some(empty));
        }

        let Some(src_full) = src_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{name}: src buffer has numel > 0 but no device allocation"
            )));
        };
        // `CudaStorage::view` は範囲外で panic するため、先に型付きエラーで拒否する。
        if src
            .offset()
            .checked_add(numel)
            .is_none_or(|end| end > src_full.len())
        {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: view range exceeds backing buffer (offset={}, numel={numel})",
                src.offset()
            )));
        }
        let src_arg = src_full.view(src.offset()..src.offset() + numel);

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&shape)?)
            }
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, numel, "activation_forward_device: out")?.as_arg_mut();
        let ew = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_elementwise(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ew.launch_activation_forward_resident(code, &src_arg, &mut out_arg, numel),
        )?;
        Ok(owned)
    }

    /// [`BackendOps::activation_backward_device_tracked`]／`..._into_tracked` の共有本体
    /// （イシュー #4371）。手順・同期契約は [`Self::activation_forward_device_core`] と同じで、
    /// 形状・layout 検証は ReLU マスク選択と共通の `relu_mask_model::plan_relu_mask`（`g` は格納形
    /// rank 2、`v` は論理形と一致）を使う。`g` の NaN／inf はそのまま `factor` との積へ流れる。
    fn activation_backward_device_core(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        v: DeviceBufferView<'_>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let name = if out.is_some() {
            "activation_backward_device_into_tracked"
        } else {
            "activation_backward_device_tracked"
        };
        let code = chain_act_code(act, name)?;
        if g.device() != Device::Cuda(self.ordinal) || v.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::relu_mask_model::plan_relu_mask(g.shape(), g_layout, v.shape())?;
        let logical = plan.logical_shape();
        let numel = plan.numel;
        // 空形状の早期 return より前にハンドル型を検証する（正規の空ハンドル `storage: None` は許容）。
        let g_handle = g
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let v_handle = v
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let mut resident_generations = vec![g.buffer().generation(), v.buffer().generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &logical)?;
            // 出力側も空形状の早期 return より前にハンドル型を検証する（別型の空 `out` を
            // `Unsupported` で隠さない。正規の空ハンドル `storage: None` は許容）。
            o.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            resident_generations.push(o.generation());
        }

        if numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            // `out` ありの空形状は確保経路へ任せる `Unsupported` だが、返す前に出力を含む全バッファの
            // 世代・poison を検査済みにする（`StaleDeviceGeneration` を `Unsupported` で隠さない。設計 §3）。
            if out.is_some() {
                return Err(BackendError::Unsupported(format!(
                    "{name}: empty output is handled by the allocating path"
                )));
            }
            let mem = static_cuda_memory(self.ordinal, &device)?;
            let empty = mem.alloc_zeroed(&logical)?;
            // 確保の後に入力世代を再検査する（最初の検査の token は確保前に解放されるため、
            // その間に invalidate が完了すると旧世代の入力へ新世代の空バッファを成功で返せる）。
            // 世代が変わっていれば `StaleDeviceGeneration` を返す。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(Some(empty));
        }

        let Some(g_full) = g_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{name}: g buffer has numel > 0 but no device allocation"
            )));
        };
        let Some(v_full) = v_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(format!(
                "{name}: v buffer has numel > 0 but no device allocation"
            )));
        };
        let in_range =
            |off: usize, full_len: usize| off.checked_add(numel).is_some_and(|end| end <= full_len);
        if !in_range(g.offset(), g_full.len()) || !in_range(v.offset(), v_full.len()) {
            return Err(BackendError::InvalidArgument(format!(
                "{name}: view range exceeds backing buffer \
                 (g_offset={}, v_offset={}, numel={numel})",
                g.offset(),
                v.offset()
            )));
        }
        let g_arg = g_full.view(g.offset()..g.offset() + numel);
        let v_arg = v_full.view(v.offset()..v.offset() + numel);

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&logical)?)
            }
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, numel, "activation_backward_device: out")?.as_arg_mut();
        let ew = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_elementwise(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                ew.launch_activation_backward_resident(
                    code,
                    &g_arg,
                    &v_arg,
                    &mut out_arg,
                    (plan.rows, plan.cols),
                    plan.g_transposed,
                )
            },
        )?;
        Ok(owned)
    }

    /// [`BackendOps::gemm_fp32_strict_into_device`]／`_tracked` の共有本体
    /// （イシュー #3223。Metal の `gemm_fp32_strict_into_device_impl` と同じ二重化回避）。
    ///
    /// 手順は `relu_backward_mask_device_impl` と同じ: device 一致 → 形状検証
    /// （`gemm_device_model::plan_dw_device`。NN/TT・0 次元は `Unsupported` で、ホストへ
    /// 黙示フォールバックしない = A08）→ 書き込み範囲検証（`validate_gemm_bias_write_
    /// ranges`）→ 各 view の範囲検証（`CudaStorage::view` は範囲外で panic するため
    /// driver より前に型付きエラーで拒否。A03）→ 世代・poison 検査つきの起動。
    ///
    /// 起動は `CudaGemm::launch_gemm_dw_device`（永続ワークスペースで転置・staging し、
    /// H2D・`synchronize`・プール由来バッファなし）。**CUDA は非 tracked でも同期
    /// しない**（ストリーム順序契約。Metal の「復帰時に完了」とは異なる。起動エラーは
    /// 次の同期点で poison／世代検査から観測される）。ホスト版の同期はプール由来の
    /// 転置バッファを関数内で drop するためのもので、本入口には該当しない。
    /// `Err` のとき weight・bias とも書かない契約のため、起動前に検証できるものは
    /// すべて済ませる。
    // 引数は a/b それぞれ view+layout・out+offset・bias の 7 個と self で削れない
    // （trait の `gemm_fp32_strict_into_device` と同じ判断）。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device_impl(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        use crate::gemm::DwDeviceKind;
        use crate::gemm_device_model::{DwKind, plan_dw_device};

        let dev = Device::Cuda(self.ordinal);
        if a.device() != dev || b.device() != dev || out.device() != dev {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = plan_dw_device(a.shape(), a_layout, b.shape(), b_layout)?;
        let (m, n, k) = (plan.m, plan.n, plan.k);
        validate_gemm_bias_write_ranges(m, n, out_offset, out.numel(), bias)?;
        let end = out_offset + m * n; // 上の検証で overflow しないことを確認済み。
        let to_u32 = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| {
                BackendError::InvalidArgument(format!(
                    "gemm_fp32_strict_into_device: {what} ({v}) exceeds u32 (kernel argument type)"
                ))
            })
        };
        let (m32, n32, k32) = (to_u32(m, "m")?, to_u32(n, "n")?, to_u32(k, "k")?);
        let (kind, t_rows) = match plan.kind {
            DwKind::Tn => (DwDeviceKind::Tn, k32),
            DwKind::Nt => (DwDeviceKind::Nt, n32),
        };
        if !crate::transpose::transpose_rows_fit_grid_y_limit(t_rows) {
            return Err(BackendError::Unsupported(format!(
                "gemm_fp32_strict_into_device: transpose rows {t_rows} exceed the grid.y limit"
            )));
        }

        let a_handle = a
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = b
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let (Some(a_full), Some(b_full)) = (a_handle.storage.as_ref(), b_handle.storage.as_ref())
        else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into_device: input buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        let in_range = |off: usize, numel: usize, full_len: usize| {
            off.checked_add(numel).is_some_and(|e| e <= full_len)
        };
        if !in_range(a.offset(), a.numel(), a_full.len())
            || !in_range(b.offset(), b.numel(), b_full.len())
        {
            return Err(BackendError::InvalidArgument(format!(
                "gemm_fp32_strict_into_device: view range exceeds backing buffer \
                 (a_offset={}, b_offset={})",
                a.offset(),
                b.offset()
            )));
        }
        // #4573: ビューは確保全体（offset 0）から `sub` で切り出し、offset をビューと一体で運ぶ
        // （直接渡す側の整列判定は `launch_gemm_dw_device` が `base_offset()` から導く）。範囲は
        // 上の `in_range` で検査済みのため `sub` の `Err` は到達しない防御的な分岐（panic しない）。
        let (a_origin, b_origin) = (BasedArg::storage(a_full), BasedArg::storage(b_full));
        let based_err = |e: CudaError| {
            BackendError::InvalidArgument(format!("gemm_fp32_strict_into_device: {e}"))
        };
        let a_arg = a_origin.sub(a.offset(), a.numel()).map_err(based_err)?;
        let b_arg = b_origin.sub(b.offset(), b.numel()).map_err(based_err)?;

        let out_gen = out.generation();
        let generations = [a.buffer().generation(), b.buffer().generation(), out_gen];
        let out_handle = out
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_storage) = out_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_fp32_strict_into_device: out buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };

        let gemm = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gemm(&device)
            },
        )?;
        if !gemm.transpose_smem_f32_available() {
            return Err(BackendError::Unsupported(
                "gemm_fp32_strict_into_device: transpose kernel unavailable".into(),
            ));
        }
        let reduce = match bias {
            Some(_) => Some(self.with_driver_call(
                &generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || {
                    let device = self.device_handle_raw()?;
                    context_cache::cached_reduce(&device)
                },
            )?),
            None => None,
        };

        self.with_driver_call(&generations, map_device_gemm_launch_error, || {
            with_weight_and_bias_views(
                out_storage,
                out_offset..end,
                bias_target(bias, reduce.as_deref(), n),
                |c_arg, bias_t| {
                    gemm.launch_gemm_dw_device(kind, &a_arg, &b_arg, c_arg, m32, n32, k32, bias_t)
                },
            )
        })?;
        // 同期しない: 同期点は呼び出し元（チェーン末尾の download）へ集約。
        Ok(bias.is_some())
    }

    /// [`BackendOps::gemm_resident_lhs_device`]／`_tracked` の共有本体（イシュー #3223）。
    ///
    /// 手順・同期契約は [`Self::gemm_fp32_strict_into_device_impl`] と同じ。退化形状は
    /// ホスト版 `gemm_resident_lhs` と同じ（`p == 0 || r == 0` は空、`q == 0` は全 0 の
    /// `[p, r]`。dispatch せず、早期 return でも poison・世代は検査する）。出力は
    /// 呼び出し元へ渡る `DeviceBuffer` なので `static_cuda_memory` で確保する
    /// （`relu_backward_mask_device_impl` と同じ判断）。
    fn gemm_resident_lhs_device_impl(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.gemm_resident_lhs_device_core(w, b, b_layout, None)?;
        expect_owned_out(r, "gemm_resident_lhs_device")
    }

    /// [`Self::gemm_resident_lhs_device_impl`] の本体。`out` が `Some`（shape `[p, r]`）なら既存
    /// バッファへ書き（確保しない。イシュー #3252）、`None` なら確保して返す。選ばれうる全 tiled
    /// f32 カーネル（classic／pipeline／128x64）は `c[..] = acc` と無条件に代入し既存値を読まない
    /// ため、再利用バッファでも bit 一致する。退化形状（`p == 0 || r == 0 || q == 0`）は
    /// `out` ありなら `Unsupported`（確保経路へ任せる）。
    fn gemm_resident_lhs_device_core(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let dev = Device::Cuda(self.ordinal);
        if w.device() != dev || b.device() != dev {
            return Err(BackendError::DeviceMismatch);
        }
        let plan = crate::gemm_device_model::plan_dinput_device(w.shape(), b.shape(), b_layout)?;
        let (p, q, r) = (plan.p, plan.q, plan.r);
        let mut generations = vec![w.buffer().generation(), b.buffer().generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &[p, r])?;
            generations.push(o.generation());
        }

        if p == 0 || r == 0 || q == 0 {
            if out.is_some() {
                return Err(BackendError::Unsupported(
                    "gemm_resident_lhs_device_into_tracked: degenerate shape is handled by the \
                     allocating path"
                        .to_string(),
                ));
            }
            // 早期 return でも poison・世代は fail-closed に検査する
            // （`relu_backward_mask_device_impl` の `numel == 0` と同じ理由）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return Ok(Some(mem.alloc_zeroed(&[p, r])?));
        }
        let to_u32 = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| {
                BackendError::InvalidArgument(format!(
                    "gemm_resident_lhs_device: {what} ({v}) exceeds u32 (kernel argument type)"
                ))
            })
        };
        let (p32, q32, r32) = (to_u32(p, "p")?, to_u32(q, "q")?, to_u32(r, "r")?);
        if plan.b_transposed && !crate::transpose::transpose_rows_fit_grid_y_limit(r32) {
            return Err(BackendError::Unsupported(format!(
                "gemm_resident_lhs_device: transpose rows {r32} exceed the grid.y limit"
            )));
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = b
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let (Some(w_full), Some(b_full)) = (w_handle.storage.as_ref(), b_handle.storage.as_ref())
        else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs_device: input buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };
        let in_range = |off: usize, numel: usize, full_len: usize| {
            off.checked_add(numel).is_some_and(|e| e <= full_len)
        };
        if !in_range(w.offset(), w.numel(), w_full.len())
            || !in_range(b.offset(), b.numel(), b_full.len())
        {
            return Err(BackendError::InvalidArgument(format!(
                "gemm_resident_lhs_device: view range exceeds backing buffer \
                 (w_offset={}, b_offset={})",
                w.offset(),
                b.offset()
            )));
        }
        // #4573: ビューは確保全体（offset 0）から `sub` で切り出し、offset をビューと一体で運ぶ。
        // 範囲は上の `in_range` で検査済みのため `sub` の `Err` は到達しない防御的な分岐。
        let (w_origin, b_origin) = (BasedArg::storage(w_full), BasedArg::storage(b_full));
        let based_err =
            |e: CudaError| BackendError::InvalidArgument(format!("gemm_resident_lhs_device: {e}"));
        let w_arg = w_origin.sub(w.offset(), w.numel()).map_err(based_err)?;
        let b_arg = b_origin.sub(b.offset(), b.numel()).map_err(based_err)?;

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let gemm = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;
        if plan.b_transposed && !gemm.transpose_smem_f32_available() {
            return Err(BackendError::Unsupported(
                "gemm_resident_lhs_device: transpose kernel unavailable".into(),
            ));
        }
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&[p, r])?)
            }
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, p * r, "gemm_resident_lhs_device: out")?.as_arg_mut();

        self.with_driver_call(&generations, map_device_gemm_launch_error, || {
            gemm.launch_gemm_dinput_device(
                &w_arg,
                &b_arg,
                plan.b_transposed,
                &mut out_arg,
                p32,
                r32,
                q32,
            )
        })?;
        // `download` しない: 同期点は呼び出し元へ集約。
        Ok(owned)
    }

    /// MSE デバイス版 2 本（forward／backward）の driver 前検査（イシュー #3222）:
    /// device 一致 → shape 一致 → numel（checked・`i32::MAX` 以下）→ 世代採取。
    /// いずれも driver 呼び出しより前に型付きエラーで拒否する（A03）。
    fn mse_device_plan(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        what: &str,
    ) -> Result<MseDevicePlan, BackendError> {
        if pred.device() != Device::Cuda(self.ordinal)
            || target.device() != Device::Cuda(self.ordinal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let numel = pred
            .shape()
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "{what}: shape {:?} の要素数が usize を超える",
                    pred.shape()
                ))
            })?;
        if numel > i32::MAX as usize {
            return Err(BackendError::InvalidArgument(format!(
                "{what}: numel must fit in i32 (kernel argument type): numel={numel}"
            )));
        }
        Ok(MseDevicePlan {
            shape: pred.shape().to_vec(),
            numel,
            generations: [pred.generation(), target.generation()],
        })
    }

    /// [`BackendOps::mse_loss_device`]／[`BackendOps::mse_loss_device_tracked`] の
    /// 共有本体（イシュー #3222。Metal の `mse_loss_device_impl` と同じ二重化回避）。
    ///
    /// 手順は `binary_elementwise_device` と同じ: 検査（`mse_device_plan`）→
    /// factor（未知 variant を driver 前に拒否）→ 世代・poison 検査 → 空形状の
    /// 早期 return（0.0 のスカラー）→ storage 取り出し → 出力確保（呼び出し元へ
    /// 渡るため `static_cuda_memory`）→ 起動。`download`・`synchronize` は
    /// しない（同期点は呼び出し元へ集約。起動エラーは次の同期点で poison／世代
    /// 検査から観測される）。出力は shape `[]` の 1 要素バッファ。
    fn mse_loss_device_impl(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.mse_loss_device_core(pred, target, reduction, None)?;
        expect_owned_out(r, "mse_loss_device")
    }

    /// [`Self::mse_loss_device_impl`] の本体。`out`（shape `[]`）が `Some` なら既存のスカラーへ
    /// 書き（確保しない。イシュー #3252）、`None` なら確保して返す。`mse_finalize_f32` の lane 0 が
    /// `out[0]` へ無条件に代入する（既存値を読まない）ため bit 一致する。空形状は `out` ありなら
    /// `Unsupported`。
    fn mse_loss_device_core(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let plan = self.mse_device_plan(pred, target, "mse_loss_device")?;
        let factor = mse_factor(reduction, plan.numel)?;
        let mut generations = plan.generations.to_vec();
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &[])?;
            generations.push(o.generation());
            if plan.numel == 0 {
                return Err(BackendError::Unsupported(
                    "mse_loss_device_into_tracked: empty input is handled by the allocating path"
                        .to_string(),
                ));
            }
        }

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        if plan.numel == 0 {
            // `with_driver_call` 経由で poison・世代は検査済み。空和は 0.0。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Ok(Some(mem.alloc_zeroed(&[])?));
        }

        let pred_arg = cuda_storage_ref(pred, plan.numel, "mse_loss_device: pred")?.as_arg();
        let target_arg = cuda_storage_ref(target, plan.numel, "mse_loss_device: target")?.as_arg();
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => owned.insert(mem.alloc_zeroed(&[])?),
        };
        let mut out_arg = cuda_storage_mut(out_buf, 1, "mse_loss_device: out")?.as_arg_mut();

        let mse = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_mse(&device),
        )?;
        self.with_driver_call(
            &generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                mse.launch_mse_loss_device_f32(
                    &pred_arg,
                    &target_arg,
                    &mut out_arg,
                    plan.numel,
                    factor,
                )
            },
        )?;

        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(owned)
    }

    /// [`BackendOps::mse_loss_backward_device`]／`_tracked` の共有本体（イシュー
    /// #3222）。手順・同期契約は [`Self::mse_loss_device_impl`] と同じ。
    /// `dPred`（`pred.shape()`）のみ返す（`dTarget` は呼び出し側の責務）。
    fn mse_loss_backward_device_impl(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.mse_loss_backward_device_core(pred, target, scale, None)?;
        expect_owned_out(r, "mse_loss_backward_device")
    }

    /// [`Self::mse_loss_backward_device_impl`] の本体。`out`（pred と同 shape）が `Some` なら既存
    /// バッファへ書き（確保しない。イシュー #3252）、`None` なら確保して返す。カーネル
    /// `mse_backward_f32` は `dpred[idx] = ..` と無条件に代入する。空形状は `out` ありなら
    /// `Unsupported`。
    fn mse_loss_backward_device_core(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let plan = self.mse_device_plan(pred, target, "mse_loss_backward_device")?;
        let mut generations = plan.generations.to_vec();
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &plan.shape)?;
            generations.push(o.generation());
            if plan.numel == 0 {
                return Err(BackendError::Unsupported(
                    "mse_loss_backward_device_into_tracked: empty input is handled by the \
                     allocating path"
                        .to_string(),
                ));
            }
        }

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        if plan.numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Ok(Some(mem.alloc_zeroed(&plan.shape)?));
        }

        let pred_arg =
            cuda_storage_ref(pred, plan.numel, "mse_loss_backward_device: pred")?.as_arg();
        let target_arg =
            cuda_storage_ref(target, plan.numel, "mse_loss_backward_device: target")?.as_arg();
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => owned.insert(mem.alloc_zeroed(&plan.shape)?),
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, plan.numel, "mse_loss_backward_device: out")?.as_arg_mut();

        let mse = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_mse(&device),
        )?;
        self.with_driver_call(
            &generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                mse.launch_mse_backward_device_f32(
                    &pred_arg,
                    &target_arg,
                    &mut out_arg,
                    plan.numel,
                    scale,
                )
            },
        )?;

        Ok(owned)
    }

    /// CrossEntropy（mean）デバイス版の driver 前検査（イシュー #4364）: device 一致 →
    /// [`plan_cross_entropy`]（rank → targets shape → 空形状 → checked_mul → `i32::MAX`。CPU 部品
    /// `ce_inputs` と同順）。いずれも driver 呼び出しより前に型付きエラーで拒否する（A03）。
    /// MSE と順序が違う点: MSE は空形状でも先に poison 済み ordinal を検査して `DeviceContextPoisoned`
    /// を返すが、本関数は空形状を（poison 検査より前の）shape 検査で `Unsupported` にする。
    fn cross_entropy_device_plan(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        what: &str,
    ) -> Result<CrossEntropyPlan, BackendError> {
        if logits.device() != Device::Cuda(self.ordinal)
            || targets.device() != Device::Cuda(self.ordinal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        plan_cross_entropy(logits.shape(), targets.shape(), what)
    }

    /// `cross_entropy_loss_device_tracked`／`..._into_tracked` の共有本体（イシュー #4364）。
    /// `out`（shape `[]`）が `Some` なら既存のスカラーへ書き（確保しない）、`None` なら確保して返す。
    /// `ce_loss_f32` の thread 0 が `out[0]` へ無条件に代入する（既存値を読まない）ため、再利用
    /// バッファでも確保版と bit 一致する。同期・`download` はしない（同期点は呼び出し元へ集約。
    /// 起動エラーは次の同期点の poison／世代検査で観測される）。`DispatchFailureCell` は使わない
    /// （CUDA はストリーム順序契約。不正 target はカーネルが NaN で表す。`kernels_cross_entropy.rs` 参照）。
    fn cross_entropy_loss_device_core(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let what = if out.is_some() {
            "cross_entropy_loss_device_into_tracked"
        } else {
            "cross_entropy_loss_device_tracked"
        };
        let plan = self.cross_entropy_device_plan(logits, targets, what)?;
        let mut generations = vec![logits.generation(), targets.generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &[])?;
            generations.push(o.generation());
        }

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let logits_arg =
            cuda_storage_ref(logits, plan.numel(), "cross_entropy_loss_device: logits")?.as_arg();
        let targets_arg =
            cuda_storage_ref(targets, plan.m(), "cross_entropy_loss_device: targets")?.as_arg();
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => owned.insert(mem.alloc_zeroed(&[])?),
        };
        let mut out_arg =
            cuda_storage_mut(out_buf, 1, "cross_entropy_loss_device: out")?.as_arg_mut();

        let ce = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_cross_entropy(&device),
        )?;
        self.with_driver_call(
            &generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ce.launch_loss_device_f32(&logits_arg, &targets_arg, &mut out_arg, plan),
        )?;
        Ok(owned)
    }

    /// `cross_entropy_loss_backward_device_tracked`／`..._into_tracked` の共有本体（イシュー #4364）。
    /// 出力は `logits.shape()`。手順・同期契約は [`Self::cross_entropy_loss_device_core`] と同じ。
    /// `ce_loss_backward_f32` は全要素へ無条件に書く（不正 target の行は全要素 NaN）ため既存値を読まない。
    fn cross_entropy_loss_backward_device_core(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let what = if out.is_some() {
            "cross_entropy_loss_backward_device_into_tracked"
        } else {
            "cross_entropy_loss_backward_device_tracked"
        };
        let plan = self.cross_entropy_device_plan(logits, targets, what)?;
        let mut generations = vec![logits.generation(), targets.generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, logits.shape())?;
            generations.push(o.generation());
        }
        // 契約（`tensor-core::backend_ops`。所有者承認 2026-11-24・#4365）: backward の `scale` は有限。
        // 既存の検査（device・形状・空形状・out 形状）のあと、driver 接触・encode の前に拒否する。
        validate_cross_entropy_scale(scale, what)?;

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let logits_arg = cuda_storage_ref(
            logits,
            plan.numel(),
            "cross_entropy_loss_backward_device: logits",
        )?
        .as_arg();
        let targets_arg = cuda_storage_ref(
            targets,
            plan.m(),
            "cross_entropy_loss_backward_device: targets",
        )?
        .as_arg();
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => owned.insert(mem.alloc_zeroed(logits.shape())?),
        };
        let mut out_arg = cuda_storage_mut(
            out_buf,
            plan.numel(),
            "cross_entropy_loss_backward_device: out",
        )?
        .as_arg_mut();

        let ce = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_cross_entropy(&device),
        )?;
        self.with_driver_call(
            &generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ce.launch_backward_device_f32(&logits_arg, &targets_arg, &mut out_arg, plan, scale),
        )?;
        Ok(owned)
    }

    /// [`BackendOps::embedding_forward_device_tracked`]／`..._into_tracked` の共有本体（イシュー #4506。
    /// 承認記録 `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19）。専用カーネル
    /// `embedding_fwd_f32` が ids をカーネル内で復号して行をコピーする（`out[i, :] = weight[ids[i], :]`。
    /// bit 保存）。CPU 部品との意図的な差: 不正な ids は事前に `InvalidArgument` で止めず、**該当行の全要素を
    /// NaN にして**値で表す（CE と同じ前例。正規経路は `upload_embedding_ids` が H2D 前に止める）。
    ///
    /// 検査（形状・device・ハンドル型・`out` の shape・`i32` の上限・view の範囲）はすべて書き込み・起動より前に
    /// 型付きエラーで止める。`m*D == 0` は起動せず、確保版は空の `[m, D]` を返し、`out` ありは書き込み前に
    /// `Unsupported`（世代・poison は検査する）。同期・`download`・H2D・D2H はしない（ストリーム順序契約）。
    fn embedding_forward_device_core(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        out: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
        let name = if out.is_some() {
            "embedding_forward_device_into_tracked"
        } else {
            "embedding_forward_device_tracked"
        };
        let plan = plan_embedding_forward(ids.shape(), weight.shape(), name)?;
        let logical = [plan.m(), plan.dim()];
        let want = Device::Cuda(self.ordinal);
        if ids.device() != want || weight.device() != want {
            return Err(BackendError::DeviceMismatch);
        }
        for v in [&ids, &weight] {
            v.buffer()
                .downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
        }
        let mut generations = vec![ids.buffer().generation(), weight.buffer().generation()];
        if let Some(o) = out.as_deref() {
            check_into_out(o, self.ordinal, &logical)?;
            o.downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            generations.push(o.generation());
        }

        if plan.is_empty() {
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            let device = self.with_driver_call(
                &generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            // `out` ありの空形状は書き込み前に `Unsupported`（世代・poison は上で検査済み）。
            if out.is_some() {
                return Err(BackendError::Unsupported(format!(
                    "{name}: empty output is handled by the allocating path"
                )));
            }
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return Ok(Some(mem.alloc_zeroed(&logical)?));
        }

        let ids_arg = ln_view_storage(&ids, plan.m(), name, "ids")?
            .view(ids.offset()..ids.offset() + plan.m());
        let weight_arg = ln_view_storage(&weight, plan.weight_numel(), name, "weight")?
            .view(weight.offset()..weight.offset() + plan.weight_numel());

        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut owned: Option<DeviceBuffer<f32>> = None;
        let out_buf: &mut DeviceBuffer<f32> = match out {
            Some(o) => o,
            None => {
                let mem = static_cuda_memory(self.ordinal, &device)?;
                owned.insert(mem.alloc_zeroed(&logical)?)
            }
        };
        let mut out_arg = cuda_storage_mut(out_buf, plan.out_numel(), name)?.as_arg_mut();
        let emb = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_embedding(&device),
        )?;
        self.with_driver_call(&generations, map_embedding_device_error, || {
            emb.launch_forward_device_f32(&ids_arg, &weight_arg, &mut out_arg, plan)
        })?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(owned)
    }

    /// [`BackendOps::embedding_backward_device_tracked`] の本体（イシュー #4506。承認記録 §19）。
    /// 重み勾配を `grad[offset, offset + V*D)` へ**上書き**する（加算しない）。専用カーネル `embedding_bwd_f32` が
    /// 1 スレッド 1 要素で、ids の行（j）の昇順に `f64` で加算し 1 回だけ `f32` へ丸める（Tape の VJP・CPU 部品と
    /// bit 一致）。`padding_idx` の行は 0。CPU 部品との意図的な差: ids に不正値があれば、範囲**全体**を NaN にする
    /// （`padding_idx` の行も。勾配が黙って欠けないように値で観測させる。A08）。
    ///
    /// `m == 0` は範囲を 0 で埋める（`memset`）。`V*D == 0` は何も書かない。いずれも世代・poison は検査する。
    /// 検査はすべて最初の書き込み・起動より前で、`Err` のとき `grad` を書かない。範囲の外は触らない。
    fn embedding_backward_device_core(
        &self,
        ids: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut DeviceBuffer<f32>,
    ) -> Result<(), BackendError> {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        const NAME: &str = "embedding_backward_device_tracked";
        let g_transposed = match g_layout {
            DeviceMatrixLayout::RowMajor => false,
            DeviceMatrixLayout::Transposed => true,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "{NAME}: unsupported layout {g_layout:?}"
                )));
            }
        };
        let grad_numel = grad.numel();
        let plan = plan_embedding_backward(
            ids.shape(),
            g.shape(),
            g_transposed,
            EmbeddingBwdTarget {
                offset: target.offset,
                vocab: target.num_embeddings,
                padding_idx: target.padding_idx,
                grad_numel,
            },
            NAME,
        )?;
        let want = Device::Cuda(self.ordinal);
        if ids.device() != want || g.device() != want || grad.device() != want {
            return Err(BackendError::DeviceMismatch);
        }
        for v in [&ids, &g] {
            v.buffer()
                .downcast_handle::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
        }
        grad.downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let generations = [
            ids.buffer().generation(),
            g.buffer().generation(),
            grad.generation(),
        ];

        if plan.is_noop() {
            // 書く要素がない。早期 return でも poison・世代は fail-closed に検査する。
            drop(context_cache::begin_driver_call_waiting(
                self.ordinal,
                &generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?);
            return Ok(());
        }
        let range = plan.offset()..plan.offset() + plan.total();
        if plan.needs_zero_fill_only() {
            // m == 0: 範囲を 0 で埋める（`memset`。H2D ではない）。
            let device = self.with_driver_call(
                &generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let stream = device.stream().clone();
            let mut grad_arg = cuda_storage_mut(grad, grad_numel, NAME)?.view_mut(range);
            return self.with_driver_call(
                &generations,
                |e| BackendError::KernelLaunchFailed(e.to_string()),
                || grad_arg.zero_fill(&stream),
            );
        }

        let ids_arg = ln_view_storage(&ids, plan.m(), NAME, "ids")?
            .view(ids.offset()..ids.offset() + plan.m());
        let g_arg = ln_view_storage(&g, plan.g_numel(), NAME, "g")?
            .view(g.offset()..g.offset() + plan.g_numel());
        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mut grad_arg = cuda_storage_mut(grad, grad_numel, NAME)?.view_mut(range);
        let emb = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_embedding(&device),
        )?;
        self.with_driver_call(&generations, map_embedding_device_error, || {
            emb.launch_backward_device_f32(&ids_arg, &g_arg, &mut grad_arg, plan)
        })?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約。
        Ok(())
    }

    /// [`BackendOps::run_fused`] の GPU elementwise allowlist 融合経路
    /// （区分 B-1・イシュー #2085）。`run_fused_rmsnorm`／
    /// `run_fused_softmax` と同じ起動前 fail-closed 検証パターン
    /// （dtype F32 限定・leaf 数一致・leaf shape 恒等・contiguous）を
    /// 踏襲し、[`fused_elementwise::compile_program`]（構築フェーズ）・
    /// [`fused_elementwise::launch_program_f32`]（実行フェーズ）へ
    /// 委譲する。
    fn run_fused_elementwise_allowlist(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        program: fused_elementwise::ElementwiseProgram,
    ) -> Result<Tensor<f32>, BackendError> {
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "CudaBackendOps::run_fused: unsupported dtype {:?} (GPU elementwise allowlist \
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
            // `leaf.contiguous()` は非連続 Tensor（broadcast 由来等）に対し
            // 内部で `Vec::with_capacity(numel)` を確保する。numel が usize に
            // 収まっても必要バイト数が isize::MAX を超えると capacity overflow
            // で panic しうるため（本番経路 panic 禁止規約違反）、`contiguous()`
            // 呼び出し前に `checked_bytes_for::<f32>` で確保可能性を検証する
            // （3673 行目付近の im2col 経路と同じパターン。codex-review 指摘
            // PRRT_kwDOTuUCJc6lE7o4／PRRT_kwDOTuUCJc6lEzQv。イシュー #2085）。
            checked_bytes_for::<f32>(leaf.shape()).map_err(BackendError::ShapeMismatch)?;
            leaf_slices.push(leaf.contiguous());
        }
        let mut slices: Vec<&[f32]> = Vec::with_capacity(leaf_slices.len());
        for (i, owned) in leaf_slices.iter().enumerate() {
            let s = owned.as_slice().ok_or_else(|| {
                BackendError::Unsupported(format!(
                    "CudaBackendOps::run_fused: leaf {i} is non-contiguous after \
                     contiguous() (unexpected; detect_fusion should already route \
                     non-contiguous chains to the non-fused fallback)"
                ))
            })?;
            slices.push(s);
        }

        // 構築フェーズ（デバイスハンドル取得・NVRTC コンパイル・
        // allocator 取得）: 失敗は `CudaUnavailable` へ分類する
        // （`run_fused_rmsnorm`／`run_fused_softmax` と同じ
        // `map_fused_kernel_init_error` を使い、`DriverUnavailable`／
        // `NvrtcUnavailable` を `CudaUnavailable` へ、それ以外を
        // `KernelLaunchFailed` へ振り分ける）。
        let (device, func, allocator) =
            self.with_driver_call(&[], map_fused_kernel_init_error, || {
                let device = self.device_handle_raw()?;
                let func = fused_elementwise::compile_program(&device, &program)?;
                let allocator = context_cache::cached_allocator(&device)?;
                Ok((device, func, allocator))
            })?;
        let Some(func) = func else {
            // キャッシュ上限到達（`context_cache::
            // cached_fused_elementwise_kernel` が `Ok(None)`）。fail-closed
            // に `Unsupported` へ変換し、呼び出し元の per-op フォールバック
            // へ委ねる（`fused_elementwise.rs::compile_program` doc 参照）。
            return Err(BackendError::Unsupported(
                "CudaBackendOps::run_fused: fused elementwise kernel cache capacity reached \
                 (falling back to per-op execution)"
                    .into(),
            ));
        };

        // 実行フェーズ（起動）: 失敗は `KernelLaunchFailed` へ分類する。
        let data = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || fused_elementwise::launch_program_f32(&device, &allocator, &func, &slices),
        )?;
        Tensor::new(data, output_shape).map_err(BackendError::ShapeMismatch)
    }
}

impl BackendOps for CudaBackendOps {
    fn device(&self) -> Device {
        Device::Cuda(self.ordinal)
    }

    /// `context_cache::cached_device` で得たデバイス上に `ordinal` キーの
    /// プロセス内シングルトン `CudaMemory` を構築・共有する
    /// （`static_cuda_memory`。イシュー #935）。driver 不在等で
    /// `device_handle()` が失敗した場合は `None` を返す（`memory_ops`
    /// のデフォルト契約と同じ fail-safe。`tensor-core::backend_ops`
    /// 参照）。
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        let device = self.device_handle().ok()?;
        static_cuda_memory(self.ordinal, &device)
            .ok()
            .map(|m| m as &dyn MemoryOps)
    }

    /// `BackendOps::typed_ops_f64` の CUDA 実装（イシュー #1703・親
    /// #1650）。`CudaBackendOps` 自身が
    /// [`fandhe_ai_tensor_core::TypedOps<f64>`] を実装する
    /// （`crate::typed_f64` 参照。8 演算すべて driver 非接触の
    /// `Unsupported`）ため、`memory_ops` と同じく `self` をそのまま
    /// 返す。
    fn typed_ops_f64(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<f64>> {
        Some(self)
    }

    /// `BackendOps::typed_ops_f16` の CUDA 実装（イシュー #1703・親
    /// #1650）。`CudaBackendOps` 自身が
    /// [`fandhe_ai_tensor_core::TypedOps<half::f16>`] を実装する
    /// （`crate::typed_f16` 参照。`gemm` は `CudaGemmAuto::run_f16` へ
    /// 結線・残り 7 演算は f32 昇格→既存 CUDA カーネル→1 回丸め）
    /// ため、`memory_ops` と同じく `self` をそのまま返す。
    fn typed_ops_f16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<half::f16>> {
        Some(self)
    }

    /// `TypedOps<half::bf16>` の CUDA 実装を公開する（イシュー #1704。
    /// `crate::typed_bf16` にホスト側 bf16⇔f32 変換＋既存 f32
    /// `BackendOps` カーネル委譲として実装済み）。
    ///
    /// **`memory_ops` との対比**: `memory_ops` は `CudaMemory` を構築
    /// するために `device_handle()`（driver 初期化）を経由する必要が
    /// あり、driver 不在時は `None` へ縮退する（上記参照）。一方
    /// `TypedOps<bf16>` の実体は `self`（`CudaBackendOps`）自身であり、
    /// accessor 自体は driver に一切触れない。実行時の CUDA 不在は
    /// 各演算メソッド内部（`BackendOps::add` 等・`gemm_fp32_strict`）が
    /// `BackendError::CudaUnavailable` を返す形で伝えるため、本
    /// accessor は無条件に `Some(self)` を返してよい（`device_handle()`
    /// を呼んで poison 検査を迂回する必要がない。本ファイル冒頭の
    /// poison 検査に関する既存コメント参照）。
    fn typed_ops_bf16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<bf16>> {
        Some(self)
    }

    /// [`fandhe_ai_tensor_core::CastOps`]（dtype 変換。イシュー #1751・
    /// 親 #1613・依存 #1750）の capability accessor。`typed_ops_bf16` と
    /// 同じ根拠（`impl CastOps for CudaBackendOps` の実体は `self`
    /// 自身であり、accessor 自体は driver に一切触れない。実行時の
    /// CUDA 不在は各 `cast_*` メソッド内部が `BackendError::
    /// CudaUnavailable` を返す形で伝える）で無条件に `Some(self)` を
    /// 返す。
    fn cast_ops(&self) -> Option<&dyn fandhe_ai_tensor_core::CastOps> {
        Some(self)
    }

    /// SGD の 1 パラメータ分の更新を in-place で実行する（イシュー #935・
    /// `docs/device-resident-update-design.md` §3.2・§5.2）。
    /// `context_cache::cached_sgd`（`ordinal` キーのプロセス内 NVRTC
    /// コンパイル済みカーネルキャッシュ）を経由するため、学習ループの
    /// 2 回目以降のステップは再コンパイルを支払わない。
    fn sgd_step_device(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
    ) -> Result<(), BackendError> {
        sgd_step_device_impl(self, param, grad, velocity, config, None)
    }

    /// 区間テーブル版 SGD（イシュー #3837・設計 `docs/autodiff-param-groups-decision.md`
    /// §19）。区間ごとに既存 `sgd_step_f32` カーネルを部分ビューへ起動する（新規 NVRTC
    /// ソースなし。実機 parity は #3862）。
    fn sgd_step_device_grouped(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        segments: &[fandhe_ai_tensor_core::SgdStepSegment],
    ) -> Result<(), BackendError> {
        sgd_step_device_impl(self, param, grad, velocity, config, Some(segments))
    }

    fn supports_grouped_optimizer_step(&self) -> bool {
        true
    }

    /// Adam・AdamW の 1 パラメータ分の更新を in-place で実行する
    /// （イシュー #2069・`docs/device-resident-update-design.md`
    /// 「Adam／AdamW の常駐 step 結線」節）。`context_cache::cached_adam`
    /// （`context_cache::ContextKey`〈ordinal + `CudaContext` 同一性〉
    /// キーのプロセス内 NVRTC コンパイル済みカーネルキャッシュ）を
    /// 経由するため、学習ループの 2 回目以降のステップは
    /// 再コンパイルを支払わない。検証順序は `sgd_step_device` と同一に
    /// 揃える（device → shape → generation 収集 → `cached_adam` 構築 →
    /// downcast → `numel == 0` 早期 return → storage 取得 → 起動）。
    fn adam_step_device(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        m: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        v: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
    ) -> Result<(), BackendError> {
        adam_step_device_impl(self, param, grad, m, v, config, None)
    }

    /// 区間テーブル版 Adam／AdamW（`sgd_step_device_grouped` と同方針）。
    fn adam_step_device_grouped(
        &self,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        moments: fandhe_ai_tensor_core::LambMoments<'_>,
        config: &fandhe_ai_tensor_core::AdamStepConfig,
        segments: &[fandhe_ai_tensor_core::AdamStepSegment],
    ) -> Result<(), BackendError> {
        adam_step_device_impl(
            self,
            param,
            grad,
            moments.m,
            moments.v,
            config,
            Some(segments),
        )
    }

    /// 学習 step の update 区間（[`Self::sgd_step_device_tracked`]）を
    /// CUDA Graph で capture・再利用できるかを判定する（イシュー #1349・
    /// `docs/backend-cuda-graph-step-capture-design.md` §4.4）。
    ///
    /// opt-in（`crate::graph::step_graph_enabled()`）OFF・現在のデバイスが
    /// capture 可能なストリーム（`CudaDevice::is_capturable_stream`）で
    /// 初期化されていない場合は `Ok(None)` を返し、呼び出し元は現行の
    /// 直接実行経路へフォールバックする——ただし後者（opt-in ON だが
    /// 対象デバイスが legacy stream のまま）は「opt-in を最初のデバイス
    /// 初期化より後に有効化した」設定順序の誤りを示すため、
    /// [`BackendError::Unsupported`] を返し fail-closed に顕在化させる
    /// （design doc §4.7。opt-in OFF 時の `Ok(None)` と区別する）。
    ///
    /// **driver 呼び出し境界（codex-review P0 指摘対応）**: 旧稿は
    /// `Self::device_handle`（poison 検査を経由しない。`device_handle`
    /// doc コメント参照）を driver 呼び出し境界より前に呼んでいたため、
    /// poison・Retiring・別スレッド capture 中のいずれでも拒否される前に
    /// `CudaDevice::new`（キャッシュミス時）や `segment_resources_for`
    /// （`DevicePtr::device_ptr` によるイベント同期を伴いうる）が driver
    /// を操作しうる fail-closed 契約違反があった。本実装は `resources`
    /// の世代収集（host-only・driver 非接触）→
    /// `context_cache::begin_driver_call`（poison／世代検査）→
    /// `observe_cuda_result` で包んだ `Self::device_handle_raw` →
    /// `segment_resources_for` の順に固定する。
    fn captured_segment_key(
        &self,
        resources: &[&fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>],
        config_key: u64,
    ) -> Result<Option<SegmentKey>, BackendError> {
        if !crate::graph::step_graph_enabled() {
            return Ok(None);
        }
        // codex-review P0 指摘対応（PR #1390 再修正）: `sgd_step_device`
        // （通常経路）と同じ `Device::Cuda(self.ordinal)` 一致検査を
        // driver に触れる前（host-only）に行う。この検査を欠くと、GPU 0
        // の `CudaBackendOps` へ GPU 1 のバッファを渡して `SegmentKey` を
        // 導出できてしまい、`run_captured_sgd_step_segment` 側の一致
        // 検査（`key.resources` との比較）は「同じ誤った組」を渡せば
        // 通過してしまうため防御にならない（`run_captured_sgd_step_segment`
        // doc コメント「replay 直前の再検証」参照）。
        if resources
            .iter()
            .any(|b| b.device() != Device::Cuda(self.ordinal))
        {
            return Err(BackendError::DeviceMismatch);
        }
        // host-only（driver 非接触）: 世代は `DeviceBuffer` 自身が保持する
        // ため、driver に触れずに集められる。
        let generations: Vec<u64> = resources.iter().map(|b| b.generation()).collect();
        let token = context_cache::begin_driver_call(self.ordinal, &generations)?;
        let device =
            context_cache::observe_cuda_result(self.ordinal, &token, self.device_handle_raw())
                .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
        if !device.is_capturable_stream() {
            return Err(BackendError::Unsupported(
                "captured_segment_key: CUDA Graph step capture is enabled but this device was \
                 initialized with a non-capturable legacy stream. This happens either because \
                 the opt-in was set after the first CUDA device initialization, or because the \
                 `internal-diagnostics` build feature is enabled (that feature forces \
                 StreamKind::Legacy unconditionally so that `CudaDevice::context()`/`stream()` \
                 can be exposed as `pub` without breaking the single-stream invariant that \
                 `disable_event_tracking()` relies on; see `device.rs::CudaDevice::new` cfg \
                 branch comment). Enable the opt-in before the first CUDA device initialization \
                 and build without `internal-diagnostics` to use CUDA Graph step capture."
                    .to_string(),
            ));
        }
        let stream = device.stream();
        let segment_resources = Self::segment_resources_for(resources, stream)?;
        Ok(Some(SegmentKey {
            generation: token.generation(),
            config_key,
            resources: segment_resources,
        }))
    }

    /// [`Self::captured_segment_key`] が返した `key` に対応する SGD 更新
    /// 区間を capture・再生する（イシュー #1349）。実体は
    /// `crate::graph::run_captured_sgd_step_segment`（thread-local
    /// graph キャッシュ・stream capture の手順は同モジュールのドキュ
    /// メント参照）。
    ///
    /// **任意クロージャの撤廃（codex-review P0 指摘対応）**: 旧稿の
    /// `resources: &mut [&mut DeviceBuffer<f32>]` + 任意クロージャ
    /// `body` という public 安全 API は、`body` が `resources` に
    /// 含まれない外部バッファをクロージャキャプチャ経由で触れる抜け道を
    /// 持っていた（トレイト doc コメント参照）。本メソッドは区間が
    /// 触れる全リソース（`param`／`grad`／`velocity`）を直接引数として
    /// 受け取り、クロージャは受け取らない。
    ///
    /// **driver 呼び出し境界（codex-review P0 指摘対応）**: `captured_
    /// segment_key` と同じ理由で、`param`／`grad`／`velocity` の世代
    /// 収集（host-only）→ `begin_driver_call` → `observe_cuda_result` で
    /// 包んだ `device_handle_raw` → アドレス再検証、の順に固定する。
    ///
    /// **replay 直前の再検証（codex-review P0 指摘対応。`docs/backend-
    /// cuda-graph-step-capture-design.md` §4.4 追記）**: `SegmentKey`
    /// 自身はバッファの所有権・借用を保持しない値型のため、`param`／
    /// `grad`／`velocity`（この呼び出しの間ライフタイムが保証される
    /// 借用）から現在のアドレス集合を再計算し、`key.resources` と完全
    /// 一致することを確認してから初めて `crate::graph::
    /// run_captured_sgd_step_segment` へ委譲する。不一致（呼び出し元が
    /// `key` を取得した [`Self::captured_segment_key`] 呼び出しと異なる
    /// バッファを渡した契約違反、または `key` 自体が別ドメインの値）
    /// なら、graph 機構の driver 呼び出し（capture・replay）に進まず
    /// [`BackendError::InvalidArgument`] で拒否する（fail-closed。
    /// 解放済み・別バッファへ再利用済みのアドレスを参照する古い graph を
    /// 安全確認なしに再生する事態を防ぐ）。
    fn run_captured_sgd_step_segment(
        &self,
        key: SegmentKey,
        param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
        config: &fandhe_ai_tensor_core::SgdStepConfig,
        token: &fandhe_ai_tensor_core::DispatchFailureCell,
    ) -> Result<SegmentRun, BackendError> {
        // codex-review P0 指摘対応（PR #1390 再修正）: `sgd_step_device`
        // （通常経路）にある `Device::Cuda(self.ordinal)` 一致検査を
        // driver に触れる前（host-only）に行う。この検査を欠くと、同一
        // スレッドで GPU 0 の graph をキャッシュした `key` と、GPU 1 の
        // `param`／`grad`／`velocity`（`Device::Cuda(1)`）を GPU 1 の
        // `CudaBackendOps`（`self.ordinal == 1`）へ渡した際、世代番号が
        // たまたま一致すれば下記の「replay 直前の再検証」（アドレス
        // 一致検査）も通過してしまい、検査・エラー観測が GPU 1 に対して
        // 行われる一方でキャッシュ済み graph は GPU 0 上で再生される
        // ——GPU 0 の capture 排他・poison 機構を迂回する（design doc
        // §4.4）。
        if param.device() != Device::Cuda(self.ordinal)
            || grad.device() != Device::Cuda(self.ordinal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        if let Some(v) = velocity.as_deref()
            && v.device() != Device::Cuda(self.ordinal)
        {
            return Err(BackendError::DeviceMismatch);
        }
        let mut generations = vec![param.generation(), grad.generation()];
        if let Some(v) = velocity.as_deref() {
            generations.push(v.generation());
        }
        let call_token = context_cache::begin_driver_call(self.ordinal, &generations)?;
        let device =
            context_cache::observe_cuda_result(self.ordinal, &call_token, self.device_handle_raw())
                .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
        let stream = device.stream();

        let shared_view: Vec<&fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>> = {
            let mut v: Vec<&fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>> = vec![&*param, grad];
            if let Some(vv) = velocity.as_deref() {
                v.push(vv);
            }
            v
        };
        let current_resources = Self::segment_resources_for(&shared_view, stream)?;
        drop(shared_view);
        if current_resources != key.resources {
            return Err(BackendError::InvalidArgument(
                "run_captured_sgd_step_segment: the live `param`/`grad`/`velocity` passed to \
                 this call do not match the resources recorded in `key` (the buffers used to \
                 obtain `key` via `captured_segment_key` must be the exact same borrows, in \
                 the same order, passed here); refusing to replay or capture against a \
                 possibly stale/freed buffer address"
                    .to_string(),
            ));
        }
        // このメソッド自身のトークンはここで役目を終える
        // （poison／世代検査・アドレス再検証は完了した）。以降の実際の
        // capture／replay は `crate::graph::run_captured_sgd_step_segment`
        // が `context_cache::begin_capture_session`（呼び出しスレッドが
        // トークンを 1 つも保持していないことを前提とする in_flight
        // ドレイン契約。同関数 doc コメント参照）から独自に開始する
        // ため、ここでトークンを保持し続けると自己デッドロックしうる。
        drop(call_token);

        crate::graph::run_captured_sgd_step_segment(
            self.ordinal,
            stream,
            key,
            self,
            param,
            grad,
            velocity,
            config,
            token,
        )
    }

    /// 推論 forward チェーンを CUDA Graph へ capture し、2 回目以降は
    /// graph launch 1 回で再生する opt-in 経路（イシュー #2115。学習 step
    /// の update 区間 capture〈#1349〉とは別機構。実体は
    /// `crate::graph::run_captured_linear_chain`）。
    ///
    /// **`Ok(None)`（不適用）にする条件**: opt-in OFF（既定・
    /// `crate::graph::infer_graph_enabled`）、`layers` 空、`input` が
    /// rank≠2／`m == 0`、層の shape 連鎖・device・bias shape・活性化
    /// （`None`／`Relu` 以外）・`k` 上限（`validate_tiled_k_bound`）の
    /// いずれかが既存経路の受理条件を満たさない場合、対象デバイスが
    /// capture 不能な legacy stream（opt-in の設定順序誤り・
    /// `internal-diagnostics` ビルド）の場合。不適用の判定は既存の
    /// 非 capture チェーンへ委ね、そちらが同じ入力に型付きエラーを返す。
    /// `captured_segment_key` と違い不適用を `Err(Unsupported)` にしない
    /// のは、チェーン側の `Unsupported` が tape 経路への全体
    /// フォールバックを意味するため（設計文書決定 7）。
    ///
    /// **driver 呼び出し境界**: `captured_segment_key` と同じ順序
    /// （世代収集〈host-only〉→ `begin_driver_call` → 観測付き
    /// `device_handle_raw` → アドレス導出）で `SegmentKey` を作り、その
    /// トークンを drop してから graph 機構へ委譲する
    /// （`begin_capture_session` の in_flight ドレイン契約）。key は毎回
    /// この呼び出しの live 借用から計算するため、ヒットした graph が焼き
    /// 込んだ weight/bias アドレスは現在生存しているバッファと一致する。
    fn linear_chain_forward_captured(
        &self,
        input: &Tensor<f32>,
        layers: &[(
            DeviceBufferView<'_>,
            Option<DeviceBufferView<'_>>,
            Activation,
        )],
    ) -> Result<Option<Tensor<f32>>, BackendError> {
        if !crate::graph::infer_graph_enabled() {
            return Ok(None);
        }
        let Some((m, chain)) = chain_layers_for_capture(self.ordinal, input.shape(), layers) else {
            return Ok(None);
        };
        let k0 = chain[0].k;

        // host-only（driver 非接触）: 世代収集。
        let mut generations = Vec::with_capacity(layers.len() * 2);
        let mut bases: Vec<&DeviceBuffer<f32>> = Vec::with_capacity(layers.len() * 2);
        for (w, b, _) in layers {
            generations.push(w.buffer().generation());
            bases.push(w.buffer());
            if let Some(b) = b {
                generations.push(b.buffer().generation());
                bases.push(b.buffer());
            }
        }
        let token = context_cache::begin_driver_call(self.ordinal, &generations)?;
        let device =
            context_cache::observe_cuda_result(self.ordinal, &token, self.device_handle_raw())
                .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
        if !device.is_capturable_stream() {
            return Ok(None);
        }
        let segment_resources = Self::segment_resources_for(&bases, device.stream())?;

        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (m, k0).hash(&mut hasher);
        for ((w, b, _), l) in layers.iter().zip(chain.iter()) {
            (
                l.k,
                l.n,
                w.offset(),
                w.numel(),
                b.map(|b| (b.offset(), b.numel())),
                l.relu,
            )
                .hash(&mut hasher);
        }
        let key = SegmentKey {
            generation: token.generation(),
            config_key: hasher.finish(),
            resources: segment_resources,
        };
        drop(token);

        let mem = static_cuda_memory(self.ordinal, &device)?;
        crate::graph::run_captured_linear_chain(self.ordinal, &device, mem, key, input, m, &chain)
            .map(Some)
    }

    /// 学習 1 step 全体（forward・MSE・backward・SGD）を CUDA Graph へ capture し、2 回目以降は
    /// graph launch 1 回で再生する opt-in 経路（イシュー #3260。実体は
    /// `crate::graph::run_captured_train_chain`。決定記録は
    /// `docs/backend-cuda-graph-step-capture-design.md` §8）。
    ///
    /// **`Ok(None)`（不適用）にする条件**: opt-in OFF（既定・`crate::graph::train_graph_enabled`）、
    /// GEMM 精度が `Fp32Strict` 以外（replay だけ FP32 で走り非 graph 経路と食い違うのを防ぐ）、
    /// plan が capture 対象の形でない（`train_chain_plan_fits_capture`）、対象デバイスが capture
    /// 不能な legacy stream（opt-in の設定順序誤り・`internal-diagnostics` ビルド）の場合。
    /// 不適用を `Err(Unsupported)` にしないのは、チェーン側の `Unsupported` が書き込み前の
    /// Tape 経路への全体フォールバックを意味するため。
    ///
    /// **driver 呼び出し境界**: `linear_chain_forward_captured` と同じ順序（世代収集〈host-only〉→
    /// `begin_driver_call` → 観測付き `device_handle_raw` → アドレス導出）で `SegmentKey` を作り、
    /// そのトークンを drop してから graph 機構へ委譲する（`begin_capture_session` の in_flight
    /// ドレイン契約）。key は毎回この呼び出しの live 借用（x・y・params・勾配・中間バッファ全て）から
    /// 計算するため、ヒットした graph が焼き込んだアドレスは現在生存しているバッファと一致する。
    fn train_chain_captured(
        &self,
        plan: TrainChainCapturePlan<'_>,
    ) -> Result<Option<SegmentRun>, BackendError> {
        if !crate::graph::train_graph_enabled() {
            return Ok(None);
        }
        if crate::precision::gemm_precision() != crate::precision::CudaGemmPrecision::Fp32Strict {
            return Ok(None);
        }
        if !train_chain_plan_fits_capture(self.ordinal, &plan) {
            return Ok(None);
        }

        let workspace_epoch;
        let key_and_device = {
            // キーに含める全バッファ（順序は固定。`SegmentKey::resources` は順序を含めて比較する）。
            let mut bufs: Vec<&DeviceBuffer<f32>> = vec![&*plan.params, &*plan.grad];
            bufs.extend(plan.velocity.as_deref());
            bufs.push(&*plan.loss);
            bufs.extend(plan.outs.iter());
            bufs.push(&*plan.dpred);
            bufs.extend(plan.d_input.iter());
            bufs.extend(plan.masked.iter());
            bufs.push(plan.x);
            bufs.push(plan.y);
            let generations: Vec<u64> = bufs.iter().map(|b| b.generation()).collect();
            let token = context_cache::begin_driver_call(self.ordinal, &generations)?;
            let device =
                context_cache::observe_cuda_result(self.ordinal, &token, self.device_handle_raw())
                    .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
            if !device.is_capturable_stream() {
                return Ok(None);
            }
            let resources = Self::segment_resources_for(&bufs, device.stream())?;
            let gemm = context_cache::observe_cuda_result(
                self.ordinal,
                &token,
                context_cache::cached_gemm(&device),
            )
            .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
            workspace_epoch = gemm.workspace_epoch();
            let key = SegmentKey {
                generation: token.generation(),
                config_key: train_chain_config_key(&plan, workspace_epoch),
                resources,
            };
            drop(token);
            (key, device)
        };
        let (key, device) = key_and_device;
        crate::graph::run_captured_train_chain(
            self,
            self.ordinal,
            &device,
            key,
            workspace_epoch,
            plan,
        )
    }

    fn wait_device_capture_idle(&self, timeout: std::time::Duration) -> Result<(), BackendError> {
        context_cache::wait_foreign_capture_idle(self.ordinal, timeout)
    }

    /// 非 capture の学習チェーンと別スレッドの Graph capture を ordinal 単位で排他する
    /// （イシュー #3596。`docs/backend-cuda-graph-step-capture-design.md` §8.11）。
    ///
    /// チェーンの間 ordinal の `CallToken` を 1 つ持ち続ける。チェーン内の各部品の
    /// `begin_driver_call` は「このスレッドが in-flight を持つ」通過条件で通り、別スレッドの
    /// `begin_capture_session` は `in_flight` ドレインでチェーンの完走を待つ。capture 開始後に来た
    /// チェーンはここ（書き込み前）で `DeviceContextCaptureInProgress` を受ける。
    ///
    /// legacy stream（既定 OFF の利用者）と確定済みの ordinal では capture は起きない
    /// （3 つの capture 経路はいずれも `is_capturable_stream` を前提にする）ため、driver に触れず
    /// 中身のないスコープをすぐ返す（r3）。デバイス未構築の ordinal は fail-closed で下の経路へ進み、
    /// そこでも capture 不可 stream ならトークンを手放して中身のないスコープを返す。
    /// デバイス同期は足さない。`unsafe` は追加しない。
    fn begin_device_chain_scope(
        &self,
    ) -> Result<fandhe_ai_tensor_core::DeviceChainScope, BackendError> {
        // イシュー #3596 r3: ordinal の StreamKind は最初のデバイス構築で固定され変わらない
        // （`device::resolved_stream_kind`）。Legacy と確定済みなら capture session は始まらない
        // （3 つの capture 入口は `is_capturable_stream` 前提）ため、driver にも
        // `begin_driver_call` にも触れず素通りにする。未構築（`None`）は後から Created の
        // デバイスが作られうるので、必ず下の現行経路（トークンを取る）へ倒す（fail-closed）。
        if matches!(
            crate::device::resolved_stream_kind(self.ordinal),
            Some(crate::device::StreamKind::Legacy)
        ) {
            return Ok(fandhe_ai_tensor_core::DeviceChainScope::none());
        }
        let token = context_cache::begin_driver_call(self.ordinal, &[])?;
        let device =
            context_cache::observe_cuda_result(self.ordinal, &token, self.device_handle_raw())
                .map_err(|e| BackendError::CudaUnavailable(e.to_string()))?;
        if !device.is_capturable_stream() {
            return Ok(fandhe_ai_tensor_core::DeviceChainScope::none());
        }
        Ok(fandhe_ai_tensor_core::DeviceChainScope::holding(Box::new(
            token,
        )))
    }

    /// default stream の完了を D2H なしで待つ（イシュー #3254 P7。`BackendOps::synchronize_device`
    /// の CUDA 実装）。`DeviceParamStore::wait_device` から呼ばれる。
    ///
    /// ストリーム順序契約（`*_tracked` の部品は同じ context の default stream へ積まれる）により、
    /// この同期が返った時点で積んだ仕事はすべて完了している。driver に触れるため
    /// `with_sync_point_call`（poison 検査・sticky エラー観測・Graph capture 中の拒否）の内側で
    /// 行い、`device_handle()`（driver 非接触経路専用）は使わない。`unsafe` は追加しない。
    /// 同期は診断カウンタ `stream_syncs` に数える（D2H ではないので `d2h_calls` は増えない）。
    fn synchronize_device(&self) -> Result<(), BackendError> {
        self.with_sync_point_call(
            &[],
            "synchronize_device",
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                device.stream().synchronize()?;
                crate::gemm::diag_count_stream_sync();
                Ok(())
            },
        )
    }

    /// GEMM 本体（f32）。既定は FP32 厳密経路（`run_tiled_f32`）で、
    /// 本イシュー導入前と bit-exact に不変（`crate::precision` モジュール
    /// 冒頭コメントの契約）。`crate::precision::gemm_precision()` が
    /// [`crate::precision::CudaGemmPrecision::Tf32`] の場合は WMMA TF32
    /// Tensor Core 単発経路（[`crate::gemm::CudaGemm::run_wmma_tf32`]。
    /// イシュー #1042）、[`crate::precision::CudaGemmPrecision::Tf32x3`]
    /// の場合は 3×TF32 split-single 経路
    /// （[`crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm::run_tf32x3`]。
    /// イシュー #1355）へそれぞれ分岐する。opt-in 時にモード固有の
    /// カーネルが使用不能（cc<8.0・NVRTC コンパイル失敗・整列制約
    /// 不成立等）な場合は型付きエラーをそのまま `BackendError` へ変換
    /// して伝播し、FP32 への黙示フォールバックはしない（fail-closed。
    /// 明示 opt-in の計測条件を静かに崩さない方針。`crate::precision`
    /// 参照）。
    ///
    /// **注意**: `gemm_bias_act` の `ComposedFallback` および
    /// `gemm_fp32_strict`（学習経路向け入口）からはこのメソッドを
    /// 呼ばない（`gemm_fp32_strict_impl` を使う）。本メソッドは
    /// 精度モードの適用対象である「素の公開 GEMM 入口」専用。
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let mode = crate::precision::gemm_precision();
        if mode == crate::precision::CudaGemmPrecision::Fp32Strict {
            return self.gemm_fp32_strict_impl(a, b);
        }

        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0] as u32, a.shape()[1] as u32);
        let n = b.shape()[1] as u32;

        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let a_slice = a_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: lhs not contiguous".into()))?;
        let b_slice = b_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("gemm: rhs not contiguous".into()))?;

        let out = match mode {
            crate::precision::CudaGemmPrecision::Tf32 => {
                let gemm = self.with_driver_call(
                    &[],
                    |e| BackendError::CudaUnavailable(e.to_string()),
                    || {
                        let device = self.device_handle_raw()?;
                        context_cache::cached_gemm(&device)
                    },
                )?;
                let out = self.with_driver_call(
                    &[],
                    |e| BackendError::KernelLaunchFailed(e.to_string()),
                    || gemm.run_wmma_tf32(a_slice, b_slice, m, n, k),
                )?;
                crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
                out
            }
            crate::precision::CudaGemmPrecision::Tf32x3 => {
                // デバイスハンドル取得（driver 不在等）は他モードと同じ
                // `CudaUnavailable` へ写像し、続くカーネル構築
                // （`cached_mma_tf32x3`。cc<8.0・NVRTC コンパイル失敗等）
                // のみを 3×TF32 固有の fail-closed メッセージ
                // （`KernelLaunchFailed`）へ写像する（`Tf32` 分岐は両者を
                // 区別せず一括で `CudaUnavailable` にしているが、driver
                // そのものが不在の場合に「3xTF32 gemm unavailable」と
                // 誤解を招くメッセージを返さないよう、本分岐では意図的に
                // 分離する）。
                let device = self.with_driver_call(
                    &[],
                    |e| BackendError::CudaUnavailable(e.to_string()),
                    || self.device_handle_raw(),
                )?;
                let gemm = self.with_driver_call(
                    &[],
                    |e| {
                        BackendError::KernelLaunchFailed(format!(
                            "3xTF32 gemm unavailable (fail-closed): {e}"
                        ))
                    },
                    || context_cache::cached_mma_tf32x3(&device),
                )?;
                let out = self.with_driver_call(
                    &[],
                    |e| {
                        BackendError::KernelLaunchFailed(format!(
                            "3xTF32 gemm unavailable (fail-closed): {e}"
                        ))
                    },
                    || gemm.run_tf32x3(a_slice, b_slice, m, n, k),
                )?;
                crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
                out
            }
            // `Fp32Strict` はこの `match` に到達する前に早期 return 済み
            // （関数冒頭）。ここでの唯一の残り経路は理論上到達しないが、
            // `#[non_exhaustive]` の `CudaGemmPrecision`（`precision.rs`
            // 参照。将来モード追加に備える）は同一クレート内でも将来の
            // 変更で列挙し忘れうるため、ワイルドカードで fail-closed に
            // エラーを返す（未知モードへ黙示フォールバックしない）。
            _ => {
                return Err(BackendError::KernelLaunchFailed(format!(
                    "gemm: unsupported CudaGemmPrecision mode {mode:?} (fail-closed; \
                     no implicit fallback to FP32)"
                )));
            }
        };
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_fp32_strict`] のオーバー
    /// ライド。`gemm`（精度モード分岐を持つ公開経路）を経由せず、
    /// `gemm_fp32_strict_impl`（`crate::precision::gemm_precision()` を
    /// 一切見ない FP32 厳密経路）へ直結する。`autodiff::grad` の VJP
    /// （`matmul_vjp`・`Op::LinearResident` の `d_weight`）が `dyn
    /// BackendOps` 経由で呼ぶ入口で、`Tf32`／`Tf32x3` いずれの opt-in
    /// モードが有効な間も backward を暗黙に精度変更しない契約を保証する
    /// （`crate::precision` モジュール冒頭コメントの「学習経路は本
    /// モジュールのスコープ外」契約。codex-review 指摘・イシュー #1211・
    /// PR #1223。3 モード化はイシュー #1355）。
    fn gemm_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm_fp32_strict_impl(a, b)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_batched`] の CUDA
    /// オーバーライド（イシュー #1716）。
    ///
    /// `crate::precision::gemm_precision()` が
    /// [`crate::precision::CudaGemmPrecision::Fp32Strict`]（既定）の
    /// 場合のみ、`gemm_batched_fp32_strict_impl`（H2D 2 回・
    /// 出力確保 1 回・バッチループ起動・D2H 1 回のデバイス常駐バッチ
    /// ループ経路。`gemm_fp32_strict` オーバーライドと bit 同一の
    /// カーネル選択）へ委譲する。`Tf32`／`Tf32x3` opt-in 時は
    /// [`fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm`]（既定
    /// 合成実装への明示的な回帰。各バッチで [`Self::gemm`] を呼ぶため
    /// TF32 系カーネル・カウンタ（`TF32_OPTIN_GEMM_LAUNCH_COUNT`／
    /// `TF32X3_OPTIN_GEMM_LAUNCH_COUNT`）・fail-closed 挙動は #1042／
    /// #1355 のまま不変）を使う——本オーバーライドは `Fp32Strict`
    /// 専用の新設カーネル入口（`run_tiled_f32_batched`）しか持たない
    /// ため、opt-in モードでバッチ版 TF32 カーネルを新設しない限り
    /// per-batch 合成に頼るほかない（#1716 実装計画 §8 スコープ外）。
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        match crate::precision::gemm_precision() {
            crate::precision::CudaGemmPrecision::Fp32Strict => {
                self.gemm_batched_fp32_strict_impl(a, b)
            }
            crate::precision::CudaGemmPrecision::Tf32
            | crate::precision::CudaGemmPrecision::Tf32x3 => {
                fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm(self, a, b)
            }
        }
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_batched_fp32_strict`] の
    /// CUDA オーバーライド（イシュー #1716）。`gemm_fp32_strict` と同じ
    /// 理由（`autodiff::grad::matmul_vjp` の rank≥3 分岐が `dyn
    /// BackendOps` 経由で呼ぶ）で `crate::precision::gemm_precision()`
    /// を一切見ず、常に `gemm_batched_fp32_strict_impl` へ直結
    /// する。
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm_batched_fp32_strict_impl(a, b)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_fp32_strict_into`] の
    /// CUDA オーバーライド（イシュー #1559・親 #1557〜#1558）。
    /// `DeviceParamStore::fill_resident_weight_grad`（`Op::LinearResident`
    /// の d_weight）が、結果をホストへ戻さず（D2H）呼び出し元の
    /// `DeviceBuffer<f32>` へ直接書き込む（`gemm_fp32_strict_into_impl`
    /// の doc コメント参照。NT/TN 経路は #1214 で追加済みの GPU 側 smem
    /// 転置カーネルを再利用し、旧経路〈`gemm_fp32_strict` の D2H →
    /// `DeviceParamStore::step` 内 `upload_into` の H2D〉の往復を解消
    /// する）。実体は `gemm_fp32_strict_into_impl`。
    ///
    /// **`resident_grad_capability` との関係**: `backend-metal::ops::
    /// MetalBackendOps::gemm_fp32_strict_into` の doc と同じ理由により、
    /// 本メソッドは NN・TT・分類不能形状・退化形状を含め
    /// `DeviceMismatch`／`InvalidArgument` 以外では失敗しないため、
    /// `resident_grad_capability` は CUDA でも常に `Some(true)`
    /// （または致命的なデバイスエラー）へ確定する（**例外**:
    /// CUDA Graph capture 中〈本メソッドが `#[cfg(test)]` 外の呼び出しで
    /// 現状到達しない区間。イシュー #1349 のスコープは update 区間限定
    /// で backward〈本メソッドの呼び出し元〉は capture 対象外）は
    /// `context_cache::is_capturing_on_current_thread` により
    /// `BackendError::Unsupported` を返す——本メソッドは NT/TN 経路の
    /// ホスト同期〈`stream.synchronize()`〉に加え、NN・TT・分類不能・
    /// 退化形状のフォールバック〈`gemm_fp32_strict` → `run_tiled_f32`
    /// 系〉も内部で D2H readback（ホスト同期）を伴うため、いずれの
    /// 分岐も capture 不能。`gemm_fp32_strict_into_impl` doc コメント
    /// 参照）。
    fn gemm_fp32_strict_into(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
    ) -> Result<(), BackendError> {
        self.gemm_fp32_strict_into_impl(a, b, out, out_offset, None)
            .map(|_| ())
    }

    /// [`fandhe_ai_tensor_core::BackendOps::
    /// gemm_fp32_strict_into_with_bias_reduce_tracked`] の CUDA
    /// オーバーライド（イシュー #3204）。NT/TN は GEMM と同じ起動内で bias
    /// 勾配をデバイス上で縮約し、それ以外はホスト縮約＋`upload_into` で
    /// 書く。いずれも `bias` が `Some` なら `Ok(true)`。`token` は
    /// [`Self::gemm_fp32_strict_into_tracked`] と同じ理由で使わない。
    fn gemm_fp32_strict_into_with_bias_reduce_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        _token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_impl(a, b, out, out_offset, bias)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_fp32_strict_into_tracked`]
    /// の CUDA オーバーライド（イシュー #1559）。
    ///
    /// **`token` を無視して既定実装と機能的に同一な明示委譲を置く理由**:
    /// トレイト側 doc は「Metal のみ…オーバーライドし…CUDA を名指し
    /// していない＝CPU と同じ扱いが想定されている」と記す。CUDA は
    /// Metal のような「複数スレッドが共有 `MetalContext`／コマンド
    /// バッファをバッチングし、他スレッドの `synchronize()` が自スレッド
    /// の dispatch 登録前にバッチを drain してしまう」問題を持たない
    /// （`context_cache` の poison／世代検査は `begin_driver_call`／
    /// `observe_cuda_result` により各呼び出しごとに同期的に完結し、かつ
    /// `gemm_fp32_strict_into_impl` の NT/TN 経路は設計判断 A
    /// 〈`gemm.rs::CudaGemm::launch_tiled_f32_nt_into` ドキュメンテー
    /// ションコメント参照〉により関数内で `stream.synchronize()` を行う
    /// ため、失敗はこの呼び出しの戻り値へ即座に伝播する）。本メソッドは
    /// デフォルト実装（`self.gemm_fp32_strict_into(a, b, out,
    /// out_offset)` へ委譲するだけ）と機能的に同一の明示オーバーライド
    /// であり、トレイト側 doc の「CUDA は既定 `Unsupported` のまま」と
    /// いう更新漏れの記述（本イシューで doc 側も更新済み）を実体面でも
    /// 解消する。
    fn gemm_fp32_strict_into_tracked(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.gemm_fp32_strict_into(a, b, out, out_offset)
    }

    /// [`BackendOps::gemm_fp32_strict_into_device`] の CUDA 実装（イシュー #3223）。
    /// 本体は `gemm_fp32_strict_into_device_impl`。**CUDA は非 tracked でも同期しない**
    /// （ストリーム順序契約。Metal の「復帰時に完了」とは異なる）。
    fn gemm_fp32_strict_into_device(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_device_impl(a, a_layout, b, b_layout, out, out_offset, bias)
    }

    /// [`Self::gemm_fp32_strict_into_device`] の tracked 版。**`token` を使わず機能的に
    /// 同一な明示 override を置く**（`relu_backward_mask_device_tracked` と同じ理由。
    /// CUDA は共有コマンドバッファのバッチングを持たず、失敗は poison／世代検査で
    /// 観測される。設計 `docs/train-step-resident-parts-design.md` §5）。
    fn gemm_fp32_strict_into_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
        _token: &DispatchFailureCell,
    ) -> Result<bool, BackendError> {
        self.gemm_fp32_strict_into_device_impl(a, a_layout, b, b_layout, out, out_offset, bias)
    }

    /// [`BackendOps::gemm_device`] の CUDA 実装（イシュー #3250 P4）。精度モードが
    /// `Fp32Strict`（既定）のときだけ実装し、`gemm` が contiguous 入力で通る NN 経路
    /// （`run_tiled_f32` → `select_tiled_f32_kernel(0, ..)`）と同じカーネル選択
    /// （`launch_tiled_f32_resident`・`a_offset = 0`）を持つ
    /// `gemm_resident_lhs_device_impl`（`w @ b`、b は `RowMajor`）へ委譲する。
    /// 世代・poison 検査、`u32` 検査、退化形状（m/n = 0 は空、k = 0 は全 0）、起動検証は
    /// 委譲先が行う。`Tf32`／`Tf32x3` はデバイスポインタを受ける核がないため `Unsupported`
    /// （別の精度で黙って計算しない）。同期しない（ストリーム順序。読み出しで同期）。
    fn gemm_device(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if crate::precision::gemm_precision() != crate::precision::CudaGemmPrecision::Fp32Strict {
            return Err(BackendError::Unsupported(
                "gemm_device: only the FP32-strict GEMM precision mode has a device-pointer kernel \
                 (TF32 / 3xTF32 modes are not supported)"
                    .into(),
            ));
        }
        fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let a_view = DeviceBufferView::new(a, 0, a.shape())?;
        let b_view = DeviceBufferView::new(b, 0, b.shape())?;
        self.gemm_resident_lhs_device_impl(
            a_view,
            b_view,
            fandhe_ai_tensor_core::DeviceMatrixLayout::RowMajor,
        )
    }

    /// [`BackendOps::gemm_resident_lhs_device`] の CUDA 実装（イシュー #3223）。
    /// 本体は `gemm_resident_lhs_device_impl`。非 tracked でも同期しない。
    fn gemm_resident_lhs_device(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.gemm_resident_lhs_device_impl(w, b, b_layout)
    }

    /// [`Self::gemm_resident_lhs_device`] の tracked 版（`token` 不使用の明示 override。
    /// [`Self::gemm_fp32_strict_into_device_tracked`] と同じ理由）。
    fn gemm_resident_lhs_device_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.gemm_resident_lhs_device_impl(w, b, b_layout)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_bias_act`] のデフォルト実装（非融合
    /// `gemm` → `add` → `relu` 合成）を、GEMM epilogue に bias 加算・
    /// activation を融合したカーネル
    /// （[`crate::gemm::CudaGemm::run_tiled_bias_act_f32`]）へ差し替える
    /// （イシュー #599・TASK-12.1f）。`backend-cpu::ops::CpuBackendOps` の
    /// オーバーライドと同型の分岐（`gemm_bias_act_route` 参照）を採り、
    /// `bias` が `None` またはブロードキャストの厳密一致形状 `[n]`
    /// の場合にのみ融合カーネルを使う。それ以外（`[1]`・`[1, n]` 等の
    /// ブロードキャスト可能だが `[n]` ちょうどでない shape）はデフォルト
    /// 実装と同じ 3 段合成（`self.gemm_fp32_strict_impl` → `self.add` →
    /// `self.relu`）へフォールバックする。`self.gemm`（TF32 opt-in 分岐
    /// を持つ公開経路）ではなく `gemm_fp32_strict_impl` を使うのは、
    /// `gemm_bias_act` が `crate::precision` モジュール冒頭コメントの
    /// 契約どおり本イシュー（#1042）のスコープ外のまま常に FP32 で
    /// 動作することを保証するため（codex-review 指摘。PR #1091）。
    /// 両バックエンドは本イシュー時点で `add`／`relu`
    /// が実装済みのため CPU と異なり `Unsupported` を透過しない
    /// （モジュール冒頭コメント参照）。
    ///
    /// フォールバック時も CPU 実装と同じ順序契約（GEMM 本体を実行する前に
    /// `fandhe_ai_tensor_core::broadcast_shape` でブロードキャスト可否のみ先に検証。
    /// REQ-8・OWASP A03）を保つ。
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
        let (m, k) = (a.shape()[0] as u32, a.shape()[1] as u32);
        let n = b.shape()[1] as u32;

        let bias_shape = bias.map(|t| t.shape());
        match gemm_bias_act_route(bias_shape, n as usize) {
            GemmBiasActRoute::ComposedFallback => {
                if let Some(bias) = bias {
                    // GEMM 本体を実行する前にブロードキャスト可否を検証
                    // する（CPU 実装 `CpuBackendOps::gemm_bias_act` と同じ
                    // 「カーネル本体アクセス前に検証」の順序契約）。
                    fandhe_ai_tensor_core::broadcast_shape(&out_shape, bias.shape())
                        .map_err(BackendError::ShapeMismatch)?;
                }
                let mut out = self.gemm_fp32_strict_impl(a, b)?;
                if let Some(bias) = bias {
                    out = self.add(&out, bias)?;
                }
                out = match act {
                    Activation::None => out,
                    Activation::Relu => self.relu(&out)?,
                    // `Activation` は `#[non_exhaustive]`。CPU 実装と同じ
                    // 方針で未知 variant を黙って恒等関数として扱わず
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

                let gemm = self.with_driver_call(
                    &[],
                    |e| BackendError::CudaUnavailable(e.to_string()),
                    || {
                        let device = self.device_handle_raw()?;
                        context_cache::cached_gemm(&device)
                    },
                )?;
                let out = self.with_driver_call(
                    &[],
                    |e| BackendError::KernelLaunchFailed(e.to_string()),
                    || gemm.run_tiled_bias_act_f32(a_slice, b_slice, bias_slice, act_relu, m, n, k),
                )?;
                Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
            }
        }
    }

    /// デバイス常駐 `w`（・`bias`）のまま `y = a @ w (+ bias)` を計算する
    /// （イシュー #1022・#1023「R3」）。`a`（活性化値）のみをホストから
    /// アップロードし、`w`／`bias` は [`crate::gemm::CudaGemm::
    /// launch_tiled_bias_act_f32_resident`]（`CudaView` 部分ビュー起動。
    /// #1023 のパラメータ横断連結バッファ化後、`w`／`bias` は連結
    /// バッファ内のオフセット範囲としてしか表現できないため、`w`／
    /// `bias` を `DeviceBufferView`（`offset`／`shape` 付き）で受け取り、
    /// `CudaSlice::slice(offset..offset+numel)` で `CudaView` を構築して
    /// カーネルへ渡す）へそのまま渡すことで、これらの download を
    /// 発生させない（`sgd_step_device` と同じ「転送コストを最小化する」
    /// 方針）。
    ///
    /// ReLU を伴わない経路。本体は `gemm_resident_rhs_impl`
    /// （`act_relu = false`）を共有する（#3202）。
    fn gemm_resident_rhs(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm_resident_rhs_impl(a, w, bias, false)
    }

    /// `gemm_resident_rhs` の ReLU 融合版（イシュー #3202）。
    ///
    /// trait 既定合成（`gemm_resident_rhs` → `relu`）は ReLU 層ごとに
    /// `run_unary` 内で H2D・起動・同期 D2H の往復を 1 回余分に起こす。
    /// 本 override は ReLU を GEMM の epilogue（`act_relu = true`）に
    /// 畳み込み 1 起動にまとめる。呼び出し元は
    /// `DeviceParamStore::linear_forward_with_activation`。
    ///
    /// bit 同一の根拠: GEMM epilogue（`kernels.rs`）は
    /// `v = v > 0.0f ? v : 0.0f`、elementwise relu
    /// （`kernels_elementwise.rs`）は `x > 0.0f ? x : 0.0f` で式が同一
    /// （NaN→0・-0.0→+0.0 も一致）。`act` は実行時引数で累積・bias 加算
    /// の命令列は変わらない。tolerance・FMA 契約は不変。
    /// 未知の `Activation`（`#[non_exhaustive]`）は恒等扱いせず拒否する。
    fn gemm_resident_rhs_act(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        let act_relu = match act {
            Activation::None => false,
            Activation::Relu => true,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "gemm_resident_rhs_act: unsupported activation {act:?}"
                )));
            }
        };
        self.gemm_resident_rhs_impl(a, w, bias, act_relu)
    }

    /// `a`（デバイス常駐）・`w`（デバイス常駐）・`bias`（デバイス常駐・
    /// 任意）から `y = act(a @ w + bias)` を、入力・出力いずれも
    /// ホストへ実体化せずに計算する（イシュー #1216・`docs/inference-
    /// forward-fixed-cost-design.md` §3.2「段階 B」）。[`Self::
    /// gemm_resident_rhs_act`]（`a` を毎回 upload・結果を毎回 download）
    /// と同じ融合カーネル（[`crate::gemm::CudaGemm::
    /// launch_tiled_bias_act_f32_resident`]）を使うが、`a` も呼び出し元が
    /// 既にデバイスへ置いた [`fandhe_ai_tensor_core::buffer::DeviceBuffer`] として受け取り、結果も
    /// `DeviceBuffer` のまま返す点が異なる（`gemm_resident_rhs*` 系は
    /// 「`w`／`bias` のみ常駐」・本メソッドは「`a`／`w`／`bias`／戻り値の
    /// 全てが常駐」）。多層 MLP 推論チェーン
    /// （`fandhe_ai_autodiff::optim::device_store` の呼び出し元）が本
    /// メソッドを連鎖させることで、層間の D2H→H2D を発生させず最終
    /// 出力の 1 回の `download` へ同期点を集約できる（trait 定義側の
    /// doc comment・`tensor-core::backend_ops::BackendOps::
    /// linear_forward_device` 参照）。
    ///
    /// **世代検査の対象に `a` を含む**: `gemm_resident_rhs*` は `a` を
    /// 呼び出し内で毎回 upload するため世代検査の対象外だったが（同
    /// ファイル `gemm_resident_rhs` doc 参照）、本メソッドの `a` は
    /// 呼び出しを跨いで生存するデバイス常駐バッファであるため、`w`・
    /// `bias` と同じく `resident_generations` へ含める。
    ///
    /// **出力バッファの確保元**: 呼び出し元へ escape する戻り値のため
    /// `CudaMemory::new(&device)`（呼び出し内で死ぬ一時 tracker）ではなく
    /// `static_cuda_memory`（`memory_ops()` と同一インスタンス）の
    /// `alloc_zeroed` を使う（REQ-14 の単一計測系列。`docs/device-
    /// resident-update-design.md` §3.3d）。CPU 実装が `shared_cpu_memory()`
    /// を使うのと同じ判断。
    fn linear_forward_device(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>, BackendError> {
        let (m, k, n, act_relu) = self.linear_forward_validate(a, w, bias, act)?;

        // `a` はこのメソッドでは呼び出しを跨いで生存するデバイス常駐
        // バッファのため、`w`・`bias` と同じく世代検査の対象に含める
        // （`gemm_resident_rhs` の doc・本メソッド doc 参照）。
        let resident_generations = [
            Some(a.generation()),
            Some(w.buffer().generation()),
            bias.map(|b| b.buffer().generation()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        if m == 0 || n == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する
            // （`gemm_resident_rhs` の同種分岐と同じ理由。PR #1064 追補）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return mem.alloc_zeroed(&[m, n]);
        }

        let a_handle = a
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_full) = a_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        if a_full.len() != a.numel() {
            // `DeviceBuffer::new` 経由で構築される限り到達しないはずだが、
            // shape とハンドル実体のずれを本番経路で `unwrap`/`expect` に
            // 頼らず検出する（CPU 実装 `linear_forward_device` と同種の
            // 防御。REQ-8・OWASP A03）。
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: a.numel(),
                    actual: a_full.len(),
                },
            ));
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_full) = w_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let w_view = w_full.view(w.offset()..w.offset() + w.numel());
        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<CudaBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset(), b.numel()))
            })
            .transpose()?;
        let bias_view = match &bias_handle {
            Some((h, offset, numel)) => {
                let Some(full) = h.storage.as_ref() else {
                    return Err(BackendError::DeviceAllocationFailed(
                        "linear_forward_device: bias buffer has numel > 0 but no device \
                         allocation"
                            .into(),
                    ));
                };
                Some(full.view(*offset..*offset + *numel))
            }
            None => None,
        };

        // `device_handle_raw`（キャッシュミス時の `CudaDevice::new`）自体も
        // poison 検査・観測の対象に含める（`gemm_resident_rhs` と同じ
        // 理由。PR #1064 追補）。
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // 出力は呼び出し元へ escape するため `static_cuda_memory`（`memory_ops()`
        // と同一インスタンス）で確保する（本メソッド doc「出力バッファの
        // 確保元」参照。`gemm_resident_rhs` の一時 `CudaMemory::new` とは
        // 異なる）。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut c_dev_buf = mem.alloc_zeroed(&[m, n])?;
        let c_handle = c_dev_buf
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_storage) = c_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device: output buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };
        let mut c_arg = c_storage.as_arg_mut();
        let a_arg = a_full.as_arg();

        // キャッシュ構築（`cached_gemm`）自体の driver 呼び出しも同じ
        // 観測対象とする（`gemm_resident_rhs` と同じ理由。PR #1064
        // 追補）。
        let gemm = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                gemm.launch_tiled_bias_act_f32_resident(
                    &a_arg,
                    &w_view,
                    bias_view.as_ref(),
                    act_relu,
                    &mut c_arg,
                    m as u32,
                    n as u32,
                    k as u32,
                )
            },
        )?;

        // `download` しない: 同期点は呼び出し元の `download`（`readback`
        // の `synchronize`）へ集約される（`docs/backend-cuda-async-
        // execution-design.md` の契約どおり。同一ストリーム FIFO により
        // 次層カーネルは前層の出力完了後に実行される）。
        Ok(c_dev_buf)
    }

    /// 常駐チェーンの Conv2d forward（イシュー #4502。親 #4487）。本体は
    /// `Self::conv2d_forward_device_core`（検査順・起動列・bit 一致の根拠・同期しない契約）。
    /// `DispatchFailureCell` は使わない（CUDA は共有コマンドバッファのバッチングを持たない）。
    fn conv2d_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.conv2d_forward_device_core(input, weight, bias, params, act)
    }

    /// 常駐チェーンの Conv2d backward の dW・db（イシュー #4503。親 #4487）。本体は
    /// `Self::conv2d_backward_weight_device_core`。`DispatchFailureCell` は使わない（CUDA は共有コマンド
    /// バッファのバッチングを持たない）。
    fn conv2d_backward_weight_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.conv2d_backward_weight_device_core(input, g, params, grad, offsets)
    }

    /// 常駐チェーンの Conv2d backward の dX（イシュー #4503）。本体は
    /// `Self::conv2d_backward_input_device_core`。
    fn conv2d_backward_input_device_tracked(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.conv2d_backward_input_device_core(weight, g, input_shape, params)
    }

    /// [`Self::linear_forward_device`] と同じ融合カーネルで、呼び出し元が持つ既存の出力バッファ
    /// `out` へ書き込む（イシュー #3205。`DeviceParamStore::predict_device_chain` が層ごとの
    /// 出力を呼び出しを跨いで再利用し、確保・memset・解放の発行を省くための内部経路）。
    ///
    /// **`alloc_zeroed` を使わない根拠（bit 一致）**: `gemm_tiled_bias_act_f32`
    /// （`kernels.rs`）は論理形の全要素（`row < m` かつ `col < n`）へ、アキュムレータ
    /// （0 初期化）＋bias＋活性化の結果を**無条件に代入**する（`c[row * n + col] = v`。
    /// `+=` ではなく、`c` の既存値は読まない）。したがって `out` の前回の内容は結果に
    /// 影響せず、memset 済みバッファと bit 一致する。REQ-8 の手動境界検査（`row < m`・
    /// `col < n`）は変更しない。
    ///
    /// 検査は [`Self::linear_forward_device`] と共通（`linear_forward_validate`）に加え、
    /// `out` のデバイス・shape `[m, n]`・世代（`resident_generations` へ含める。期限切れは
    /// `StaleDeviceGeneration`）・ハンドル長を型付きエラーで拒否する。`m == 0 || n == 0` は
    /// 呼び出し元の確保経路へ任せるため `Unsupported` を返す（空カーネルを起動しない）。
    ///
    /// 同期しない（同期点は呼び出し元の `download`。ストリーム FIFO により `out` の前回
    /// 使用の読み出し〈`download`〉は完了済みで、今回の書き込みと競合しない）。
    fn linear_forward_device_into_tracked(
        &self,
        a: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        out: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        let (m, k, n, act_relu) = self.linear_forward_validate(a, w, bias, act)?;
        if out.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        if out.shape() != [m, n] {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: out.shape().to_vec(),
                rhs: vec![m, n],
            }));
        }
        // イシュー #4463: 型の誤りを空形状の `Unsupported` で隠さない（`check_into_out` と同じ契約）。
        out.downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if m == 0 || n == 0 {
            return Err(BackendError::Unsupported(
            "linear_forward_device_into_tracked: empty output is handled by the allocating path"
                .to_string(),
        ));
        }

        let resident_generations = [
            Some(a.generation()),
            Some(w.buffer().generation()),
            bias.map(|b| b.buffer().generation()),
            Some(out.generation()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        let a_handle = a
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_full) = a_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device_into_tracked: a buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        if a_full.len() != a.numel() {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: a.numel(),
                    actual: a_full.len(),
                },
            ));
        }
        let w_handle = w
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_full) = w_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device_into_tracked: w buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        let w_view = w_full.view(w.offset()..w.offset() + w.numel());
        let bias_handle = bias
            .map(|b| {
                b.buffer()
                    .downcast_handle::<CudaBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)
                    .map(|h| (h, b.offset(), b.numel()))
            })
            .transpose()?;
        let bias_view = match &bias_handle {
            Some((h, offset, numel)) => {
                let Some(full) = h.storage.as_ref() else {
                    return Err(BackendError::DeviceAllocationFailed(
                        "linear_forward_device_into_tracked: bias buffer has numel > 0 but no \
                         device allocation"
                            .into(),
                    ));
                };
                Some(full.view(*offset..*offset + *numel))
            }
            None => None,
        };
        let out_numel = out.numel();
        let c_handle = out
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_storage) = c_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "linear_forward_device_into_tracked: out buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        if c_storage.len() != out_numel {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: out_numel,
                    actual: c_storage.len(),
                },
            ));
        }
        let mut c_arg = c_storage.as_arg_mut();
        let a_arg = a_full.as_arg();

        // `device_handle_raw`・`cached_gemm`・起動の各 driver 呼び出しを
        // `linear_forward_device` と同じく個別に poison 検査・観測の対象とする。
        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let gemm = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                gemm.launch_tiled_bias_act_f32_resident(
                    &a_arg,
                    &w_view,
                    bias_view.as_ref(),
                    act_relu,
                    &mut c_arg,
                    m as u32,
                    n as u32,
                    k as u32,
                )
            },
        )?;
        Ok(())
    }

    /// [`BackendOps::mse_loss_device_into_tracked`] の CUDA 実装（イシュー #3252）。`token` 不使用の
    /// 明示 override（ストリーム順序契約。同期しない）。前回 step の読み出しより今回の書き込みが
    /// ストリーム順で後になるため、ホスト同期なしで再利用しても競合しない。本体は
    /// `mse_loss_device_core`。
    fn mse_loss_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.mse_loss_device_core(pred, target, reduction, Some(out))
            .map(|_| ())
    }

    /// [`BackendOps::mse_loss_backward_device_into_tracked`] の CUDA 実装（イシュー #3252）。
    fn mse_loss_backward_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.mse_loss_backward_device_core(pred, target, scale, Some(out))
            .map(|_| ())
    }

    /// [`BackendOps::relu_backward_mask_device_into_tracked`] の CUDA 実装（イシュー #3252）。
    fn relu_backward_mask_device_into_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.relu_backward_mask_device_core(g, g_layout, mask_src, Some(out))
            .map(|_| ())
    }

    /// [`BackendOps::gemm_resident_lhs_device_into_tracked`] の CUDA 実装（イシュー #3252）。
    fn gemm_resident_lhs_device_into_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.gemm_resident_lhs_device_core(w, b, b_layout, Some(out))
            .map(|_| ())
    }
    /// ページ化 KV プールへのスロット写像どおりの追記（K-3。イシュー #3111）。
    ///
    /// 手順は [`Self::linear_forward_device`] に揃える: デバイス一致検査 → 共通検証
    /// （`tensor-core::validate_paged_kv_append`。FFI より前）→ 世代検査対象
    /// （`k_new`・`v_new`・`k_pool`・`v_pool`）の収集 → **自明な早期 return（0 行）でも
    /// `begin_driver_call` で poison と世代を検査**（PR #1064 の先例）→ ハンドル取り出しと
    /// 長さ検査 → `with_driver_call` 内で起動。同期しない（同期点は呼び出し元の `download`）。
    /// `_tracked` 版は上書きしない（既定の委譲。同一ストリームの FIFO と ordinal 単位 poison で
    /// 表す。`docs/inference-chain-single-sync-design.md` 決定 5 と同型）。
    fn paged_kv_append(
        &self,
        k_new: &DeviceBuffer<f32>,
        v_new: &DeviceBuffer<f32>,
        k_pool: &mut DeviceBuffer<f32>,
        v_pool: &mut DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
    ) -> Result<(), BackendError> {
        let here = Device::Cuda(self.ordinal);
        if [
            k_new.device(),
            v_new.device(),
            k_pool.device(),
            v_pool.device(),
        ]
        .iter()
        .any(|d| *d != here)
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
        let resident_generations = [
            k_new.generation(),
            v_new.generation(),
            k_pool.generation(),
            v_pool.generation(),
        ];
        if rows == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Ok(());
        }

        let kn_len = k_new.numel();
        let vn_len = v_new.numel();
        let kp_len = k_pool.numel();
        let vp_len = v_pool.numel();
        let kn_storage = cuda_storage_ref(k_new, kn_len, "paged_kv_append: k_new")?;
        let vn_storage = cuda_storage_ref(v_new, vn_len, "paged_kv_append: v_new")?;
        let kp_storage = cuda_storage_mut(k_pool, kp_len, "paged_kv_append: k_pool")?;
        let vp_storage = cuda_storage_mut(v_pool, vp_len, "paged_kv_append: v_pool")?;
        let kn_arg = kn_storage.as_arg();
        let vn_arg = vn_storage.as_arg();
        let mut kp_arg = kp_storage.as_arg_mut();
        let mut vp_arg = vp_storage.as_arg_mut();

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // キャッシュ構築（NVRTC コンパイル・モジュールロード）も観測対象にする。
        let paged = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_paged_kv(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                paged.launch_append(
                    &kn_arg,
                    &vn_arg,
                    &mut kp_arg,
                    &mut vp_arg,
                    slot_mapping,
                    layout,
                )
            },
        )
    }

    /// ページ化 KV プールに対する attention（K-3。イシュー #3111）。
    ///
    /// 手順・出力の確保元（`static_cuda_memory`）・poison／世代検査への参加は
    /// [`Self::paged_kv_append`]・[`Self::linear_forward_device`] と同じ。縮約順序は
    /// `kernels_paged_kv.rs` のモジュール doc（`j` 軸・`Dh` 軸とも単一の連続ループ）。
    fn paged_attention_forward(
        &self,
        q: &DeviceBuffer<f32>,
        k_pool: &DeviceBuffer<f32>,
        v_pool: &DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let here = Device::Cuda(self.ordinal);
        if [q.device(), k_pool.device(), v_pool.device()]
            .iter()
            .any(|d| *d != here)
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
        let resident_generations = [q.generation(), k_pool.generation(), v_pool.generation()];
        let out_shape = [args.batch, args.l_new, args.layout.embed_dim];

        if plan.query_rows == 0 || plan.out_numel == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return mem.alloc_zeroed(&out_shape);
        }

        let q_storage = cuda_storage_ref(q, q.numel(), "paged_attention_forward: q")?;
        let kp_storage =
            cuda_storage_ref(k_pool, k_pool.numel(), "paged_attention_forward: k_pool")?;
        let vp_storage =
            cuda_storage_ref(v_pool, v_pool.numel(), "paged_attention_forward: v_pool")?;
        let q_arg = q_storage.as_arg();
        let kp_arg = kp_storage.as_arg();
        let vp_arg = vp_storage.as_arg();

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // 出力は呼び出し元へ escape するため `static_cuda_memory` で確保する。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_buf = mem.alloc_zeroed(&out_shape)?;
        let out_len = out_buf.numel();
        let out_storage = cuda_storage_mut(&mut out_buf, out_len, "paged_attention_forward: out")?;
        let mut out_arg = out_storage.as_arg_mut();

        let paged = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_paged_kv(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                paged.launch_attention(
                    &q_arg,
                    &kp_arg,
                    &vp_arg,
                    block_tables,
                    seq_lens,
                    &mut out_arg,
                    args,
                    &plan,
                )
            },
        )?;
        // `download` しない: 同期点は呼び出し元の `download` へ集約される。
        Ok(out_buf)
    }

    /// `a op b`（`op` は [`BinaryElementwiseOp`]）を `a`／`b`／戻り値
    /// いずれも [`DeviceBuffer`] 常駐のまま計算する（イシュー #1584）。
    /// `linear_forward_device` と同じ手順（世代検査 →
    /// `numel == 0` 早期 return → ハンドル取り出し → `static_cuda_memory`
    /// で出力確保 → `elementwise::CudaElementwise::launch_binary_
    /// resident` → `download` せず返す）を踏襲する。`a`／`b` は shape
    /// 完全一致限定（ブロードキャスト非対応）で、不一致は起動前に
    /// `ShapeMismatch` で拒否する。
    fn binary_elementwise_device(
        &self,
        op: BinaryElementwiseOp,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Cuda(self.ordinal) || b.device() != Device::Cuda(self.ordinal) {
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

        let resident_generations = [a.generation(), b.generation()];

        if numel == 0 {
            // 早期 return でも poison 状態・世代は fail-closed に検査する
            // （`linear_forward_device` の `m == 0 || n == 0` 早期
            // return と同じ理由。PR #1064 追補）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return mem.alloc_zeroed(&shape);
        }

        let a_handle = a
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_full) = a_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let b_handle = b
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_full) = b_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: b buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        // 出力は呼び出し元へ escape するため `static_cuda_memory`
        // （`linear_forward_device` の「出力バッファの確保元」doc と
        // 同じ判断。REQ-14 の単一計測系列）。
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_dev_buf = mem.alloc_zeroed(&shape)?;
        let out_handle = out_dev_buf
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_storage) = out_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "binary_elementwise_device: output buffer has numel > 0 but no device \
                 allocation"
                    .into(),
            ));
        };
        let mut out_arg = out_storage.as_arg_mut();
        let a_arg = a_full.as_arg();
        let b_arg = b_full.as_arg();

        let ew = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_elementwise(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ew.launch_binary_resident(op, &a_arg, &b_arg, &mut out_arg, numel),
        )?;

        // `download` しない: 同期点は呼び出し元の `download` へ集約
        // （`linear_forward_device` と同じ契約）。
        Ok(out_dev_buf)
    }

    /// [`Self::binary_elementwise_device`] の単項版（イシュー #1584）。
    fn unary_elementwise_device(
        &self,
        op: UnaryElementwiseOp,
        a: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let shape = a.shape().to_vec();
        let numel = a.numel();

        let resident_generations = [a.generation()];

        if numel == 0 {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &resident_generations,
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            let device = self.with_driver_call(
                &resident_generations,
                |e| BackendError::CudaUnavailable(e.to_string()),
                || self.device_handle_raw(),
            )?;
            let mem = static_cuda_memory(self.ordinal, &device)?;
            return mem.alloc_zeroed(&shape);
        }

        let a_handle = a
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(a_full) = a_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "unary_elementwise_device: a buffer has numel > 0 but no device allocation".into(),
            ));
        };

        let device = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let mut out_dev_buf = mem.alloc_zeroed(&shape)?;
        let out_handle = out_dev_buf
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(out_storage) = out_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "unary_elementwise_device: output buffer has numel > 0 but no device allocation"
                    .into(),
            ));
        };
        let mut out_arg = out_storage.as_arg_mut();
        let a_arg = a_full.as_arg();

        let ew = self.with_driver_call(
            &resident_generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_elementwise(&device),
        )?;
        self.with_driver_call(
            &resident_generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ew.launch_unary_resident(op, &a_arg, &mut out_arg, numel),
        )?;

        Ok(out_dev_buf)
    }

    /// ReLU マスク選択 `out = (mask_src > 0) ? g : +0.0` をデバイス常駐のまま
    /// 計算する（イシュー #3221。意味論・レイアウト契約は trait doc を正とする。
    /// 本体は `relu_backward_mask_device_impl`）。**CUDA は非 tracked でも
    /// 同期しない**（ストリーム順序契約。Metal の「復帰時に完了」とは異なる。
    /// 起動エラーは次の同期点で poison／世代検査から観測される。
    /// `linear_forward_device` と同じ）。
    fn relu_backward_mask_device(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.relu_backward_mask_device_impl(g, g_layout, mask_src)
    }

    /// [`Self::relu_backward_mask_device`] の tracked 版。**`token` を使わず
    /// 機能的に同一な明示 override を置く**（`gemm_fp32_strict_into_tracked` と
    /// 同じ理由。CUDA は Metal のような共有コマンドバッファのバッチングを持たず、
    /// 失敗は poison／世代検査で観測されるため。設計
    /// `docs/train-step-resident-parts-design.md` §5）。
    fn relu_backward_mask_device_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.relu_backward_mask_device_impl(g, g_layout, mask_src)
    }

    /// 常駐チェーンの中間層活性化 forward（イシュー #4371）。`token` を使わない明示 override
    /// （`relu_backward_mask_device_tracked` と同じ理由。CUDA の失敗は poison／世代検査で観測される）。
    /// 契約は `BackendOps::activation_forward_device_tracked`、実装は
    /// `CudaBackendOps::activation_forward_device_core`。
    fn activation_forward_device_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.activation_forward_device_core(act, src, None)?;
        expect_owned_out(r, "activation_forward_device")
    }

    /// [`Self::activation_forward_device_tracked`] の既存出力版（確保しない。#4371）。
    fn activation_forward_device_into_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.activation_forward_device_core(act, src, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの中間層活性化 backward `out = g * factor(v)`（イシュー #4371。
    /// `v` は forward の出力値）。契約は `BackendOps::activation_backward_device_tracked`。
    fn activation_backward_device_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.activation_backward_device_core(act, g, g_layout, src, None)?;
        expect_owned_out(r, "activation_backward_device")
    }

    /// [`Self::activation_backward_device_tracked`] の既存出力版（確保しない。#4371）。
    fn activation_backward_device_into_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.activation_backward_device_core(act, g, g_layout, src, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの LayerNorm forward（イシュー #4505。契約は `BackendOps::layer_norm_forward_device_tracked`）。
    fn layer_norm_forward_device_tracked(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.layer_norm_forward_device_core(src, weight, bias, eps, None)?;
        expect_owned_out(r, "layer_norm_forward_device")
    }

    /// [`Self::layer_norm_forward_device_tracked`] の既存出力版（確保しない。#4505）。
    fn layer_norm_forward_device_into_tracked(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.layer_norm_forward_device_core(src, weight, bias, eps, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの LayerNorm backward（イシュー #4505。契約は `BackendOps::layer_norm_backward_device_tracked`）。
    #[allow(clippy::too_many_arguments)] // trait と同じ引数列。
    fn layer_norm_backward_device_tracked(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        eps: f32,
        grad: &mut DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.layer_norm_backward_device_core(
            x, weight, g, g_layout, eps, grad, dw_offset, db_offset, None,
        )?;
        expect_owned_out(r, "layer_norm_backward_device")
    }

    /// [`Self::layer_norm_backward_device_tracked`] の `dx` 既存出力版（確保しない。#4505）。
    #[allow(clippy::too_many_arguments)] // trait と同じ引数列。
    fn layer_norm_backward_device_into_tracked(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        eps: f32,
        grad: &mut DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        out_dx: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.layer_norm_backward_device_core(
            x,
            weight,
            g,
            g_layout,
            eps,
            grad,
            dw_offset,
            db_offset,
            Some(out_dx),
        )
        .map(|_| ())
    }

    /// 常駐チェーンの Embedding forward（イシュー #4506。契約は `BackendOps::embedding_forward_device_tracked`）。
    fn embedding_forward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.embedding_forward_device_core(ids, weight, None)?;
        expect_owned_out(r, "embedding_forward_device_tracked")
    }

    /// [`Self::embedding_forward_device_tracked`] の既存出力版（確保しない。#4506）。
    fn embedding_forward_device_into_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.embedding_forward_device_core(ids, weight, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの Embedding backward（イシュー #4506。契約は `BackendOps::embedding_backward_device_tracked`）。
    fn embedding_backward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        g_layout: fandhe_ai_tensor_core::DeviceMatrixLayout,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.embedding_backward_device_core(ids, g, g_layout, target, grad)
    }

    /// デバイス常駐 `w` のまま `c = w @ b` を計算する（イシュー #1022・
    /// #1023「R3」）。`Op::LinearResident` の VJP が `d_input^T = w @ g^T`
    /// を計算するために使う。[`Self::gemm_resident_rhs`] と同じく `w` は
    /// download せず `CudaGemm::launch_tiled_f32_resident`
    /// （`CudaView` 部分ビュー起動。バックエンド crate 内部専用 API のため
    /// intra-doc link ではなくコードスパン表記とする）へそのまま渡す。
    fn gemm_resident_lhs(
        &self,
        w: DeviceBufferView<'_>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Cuda(self.ordinal) {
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
            // 早期 return でも poison 状態は fail-closed に検査する
            // （Cursor Bugbot 指摘・PR #1064 追補: 空入力の早期 return は
            // driver へ触れないため、begin_driver_call の poison 検査を明示的に
            // 経由しないと poison 済み ordinal でも「空 step」相当が黙って
            // 成功してしまう）。世代も通常経路と同じ `w` の generation を
            // 渡す（codex-review P1 指摘・PR #1064 追補: 空スライスの
            // ままだと `invalidate` 後の旧世代 `w` ビューがこの分岐だけ
            // `StaleDeviceGeneration` を経由せず成功してしまう）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &[w.buffer().generation()],
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Tensor::new(Vec::new(), &[p, r]).map_err(BackendError::ShapeMismatch);
        }
        if q == 0 {
            // `w` の縮約次元（`out_features`。`Linear::new` は
            // `out_features == 0` を許容する）が 0 の場合、GEMM の数学的
            // 定義どおり結果は全 0（`gemm`／`run_tiled_f32` の `k == 0`
            // 契約と同じ）。GPU 起動を回避してホスト側で直接構築する。
            // 早期 return でも poison 状態は fail-closed に検査する
            // （Cursor Bugbot 指摘・PR #1064 追補: 空入力の早期 return は
            // driver へ触れないため、begin_driver_call の poison 検査を
            // 明示的に経由しないと poison 済み ordinal でも「空 step」
            // 相当が黙って成功してしまう）。世代も通常経路と同じ `w` の
            // generation を渡す（codex-review P1 指摘・PR #1064 追補）。
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &[w.buffer().generation()],
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Tensor::from_shape_fill(&[p, r], |_| 0.0).map_err(BackendError::ShapeMismatch);
        }

        let w_handle = w
            .buffer()
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(w_full) = w_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: w buffer has numel > 0 but no device allocation".into(),
            ));
        };
        // #4573: ビューと確保先頭からの offset を一体で保持する（`DeviceBufferView::new` が範囲を
        // 検査済みのため `sub` の `Err` は到達しない防御的な分岐。driver 呼び出しより前に拒否する）。
        let w_origin = BasedArg::storage(w_full);
        let w_view = w_origin
            .sub(w.offset(), w.numel())
            .map_err(|e| BackendError::InvalidArgument(format!("gemm_resident_lhs: {e}")))?;

        // `w` のみがデバイス常駐入力（`b` はこの呼び出し内で毎回
        // アップロードし直すため世代を跨がない。イシュー #1013 設計文書
        // §9 item 7）。`device_handle_raw`（キャッシュミス時の
        // `CudaDevice::new`）自体も poison 検査・観測の対象に含める
        // （codex-review P0 指摘・PR #1064 追補・`ops.rs:147` 相当）。
        let device = self.with_driver_call(
            &[w.buffer().generation()],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = CudaMemory::new(&device);

        // キャッシュ構築（`cached_gemm`）自体の driver 呼び出し（NVRTC
        // コンパイル・モジュールロード）も同じ観測対象とする（Cursor
        // Bugbot 指摘・PR #1064 追補: cold-cache 構築中の sticky エラーが
        // 観測なしで消費され fail-open になっていた）。NT 判定
        // （イシュー #1214）に `transpose_smem_f32_available` が要るため
        // `b` のアップロードより前に取得する。
        let gemm = self.with_driver_call(
            &[w.buffer().generation()],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gemm(&device),
        )?;

        // イシュー #1214: `b`（`gᵀ` に相当）が dense な転置 view と判定
        // できる場合、`MemoryOps::upload`（内部で `contiguous()` 実体化
        // する）を経由せず転置元 storage を直接 H2D 転送し
        // `launch_tiled_f32_resident_nt` へ渡す（`gemm_fp32_strict_impl`
        // と同型の判定・fail-soft 方針。転置カーネル使用不能環境は
        // 従来経路へフォールバックする）。`transpose_rows_fit_grid_y_limit(r)`
        // は `launch_tiled_f32_resident_nt` 内の `transpose_to_pooled(
        // bt_dev, r, q)` が構築する grid.y（`r.div_ceil(TRANSPOSE_TILE)`）
        // の事前検査（イシュー #1214 codex-review 指摘。`gemm_fp32_strict_impl`
        // の NT 分岐と同型）。超過する場合は従来経路へフォールバックする。
        if gemm.transpose_smem_f32_available()
            && crate::transpose::transpose_rows_fit_grid_y_limit(r as u32)
            && let Some(bt) = dense_transposed_view(b)
        {
            let out = self.with_driver_call(
                &[w.buffer().generation()],
                |e| BackendError::KernelLaunchFailed(e.to_string()),
                || {
                    // イシュー #1585: `gemm.upload_h2d_new` を経由し
                    // H2D pinned staging（opt-in・既定 OFF）へ参加させる
                    // （`gemm.rs::CudaGemm::upload_h2d_new` ドキュメンテー
                    // ションコメント参照。フラグ OFF 時は `device.stream()
                    // .clone_htod(bt)` と経路・出力とも bit 同一）。
                    let bt_dev = gemm.upload_h2d_new(bt)?;
                    let mut c_dev = device.stream().alloc_zeros::<f32>(p * r)?;
                    // `launch_tiled_f32_resident_nt` が返す転置中間バッファ
                    // （`PooledCudaHandle`）は `readback` 完了まで保持する
                    // 契約（同メソッドのドキュメンテーションコメント
                    // 参照。advisor 指摘: 早期 drop はプール返却・実解放が
                    // GEMM カーネル完了前に走りうる）。`_b_std` として
                    // 束縛し、`readback` 呼び出しが終わるまで生存させる。
                    let _b_std = gemm.launch_tiled_f32_resident_nt(
                        &w_view, &bt_dev, &mut c_dev, p as u32, r as u32, q as u32,
                    )?;
                    crate::memory::readback(device.stream(), &c_dev)
                },
            )?;
            return Tensor::new(out, &[p, r]).map_err(BackendError::ShapeMismatch);
        }

        // フォールバック（TT 相当・判定不能形状・転置カーネル使用不能
        // 環境）: 従来どおり `MemoryOps::upload` を経由する。`b` が
        // 非 contiguous なら `upload` 内部の `contiguous()` が再パック
        // コピーを行うため計上する。
        if !b.is_contiguous() {
            GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        }
        let b_dev_buf = mem.upload(b)?;
        let b_handle = b_dev_buf
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(b_storage) = b_handle.storage.as_ref() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: b buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let b_arg = b_storage.as_arg();

        let mut c_dev_buf = mem.alloc_zeroed(&[p, r])?;
        let c_handle = c_dev_buf
            .downcast_handle_mut::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let Some(c_storage) = c_handle.storage.as_mut() else {
            return Err(BackendError::DeviceAllocationFailed(
                "gemm_resident_lhs: output buffer has numel > 0 but no device allocation".into(),
            ));
        };
        let mut c_arg = c_storage.as_arg_mut();

        self.with_driver_call(
            &[w.buffer().generation()],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                gemm.launch_tiled_f32_resident(
                    &w_view, &b_arg, &mut c_arg, p as u32, r as u32, q as u32,
                )
            },
        )?;

        mem.download(&c_dev_buf)
    }

    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_binary(a, b, |ew, a_s, b_s| ew.run_add_f32(a_s, b_s))
    }

    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_binary(a, b, |ew, a_s, b_s| ew.run_mul_f32(a_s, b_s))
    }

    /// `BackendOps::where_cond` の CUDA 実装（イシュー #1637）。
    /// `elementwise::CudaElementwise::run_where_f32` へ委譲する。
    fn where_cond(
        &self,
        cond: &Tensor<f32>,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_ternary(cond, a, b, |ew, cond_s, a_s, b_s| {
            ew.run_where_f32(cond_s, a_s, b_s)
        })
    }

    /// `BackendOps::masked_fill` の CUDA 実装（イシュー #1637）。
    fn masked_fill(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_binary_scalar(x, mask, value, |ew, x_s, mask_s, v| {
            ew.run_masked_fill_f32(x_s, mask_s, v)
        })
    }

    /// `BackendOps::gather` の CUDA 実装（イシュー #1777）。
    /// [`gather_out_shape`] で `input`／`index` の shape を再検査し、
    /// `index` の値が `[0, input.shape()[dim])` 範囲内であることを
    /// ホスト側で全走査して独立検証（`Var` 側の forward 時点検証と
    /// 重複するが、`CudaBackendOps::gather` を `Var` を経由せず直接
    /// 呼び出す経路でも範囲外 index による無言の誤った結果〈カーネル側
    /// フォールバックが `0.0` を書いて `Ok` を返してしまう〉を防ぐため。
    /// `scatter` の同処理・`backend-cpu::ops::CpuBackendOps::gather` と
    /// 同じ二重検査方針。`.claude/rules/security.md` A08）してから
    /// `gather_scatter::run_gather_f32` へ委譲する。
    fn gather(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = gather_out_shape(input.shape(), index.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;

        // 出力が空（`out_shape` がいずれかの軸で 0）なら、`input`／
        // `index` の shape に依らず結果は必ず空である。`dim` 軸は
        // `gather_out_shape` の等値検査から除外されるため（呼び出し元が
        // 繰り返し gather 用に index 側で自由に軸長を選べる契約）、
        // `input.shape()` だけが `dim` 軸に巨大な値を持ち、かつ非 `dim`
        // 軸のどこかが 0 という組合せ（例: transpose 由来の
        // `[usize::MAX, 2, 0]`）が有効な入力として構築されうる——この
        // とき `out_shape` 自身（`index.shape()` と同一）は `dim` 軸に
        // 小さい値を選べるため素朴な積でもオーバーフローしない一方、
        // 巨大な `input.shape()` へ後段の `checked_shape_numel`／
        // `.contiguous()` を無条件適用すると誤って拒否・panic しうる
        // （PR #1795 Cursor Bugbot 指摘）。空出力を先に確定させ、
        // `input`／`index` の実体化（`.contiguous()`）自体を回避する
        // ことでこの非対称を解消する（`out_shape` 自体が病的な場合は
        // 実際に要素数積オーバーフローの恐れがあるため `Tensor::new` の
        // 検査へ委ね、`ElementCountOverflow` を返す——CPU 側
        // `backend-cpu::gather_scatter` の既存契約〈out_shape 由来の
        // オーバーフローは拒否する〉と同じ扱い）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }

        // `.contiguous()`（内部で `numel()` の無検査乗算を呼ぶ）より前に
        // 各 shape の要素数積をオーバーフロー検査する（PR #1795
        // codex-review 指摘の是正。上記 `checked_shape_numel` doc 参照）。
        // 直上の早期リターンにより、ここへ到達する `input.shape()`／
        // `index.shape()` はいずれも非 `dim` 軸に 0 を含まない
        // （含めば `out_shape` にも同じ 0 が現れ早期リターン済みのため）。
        checked_shape_numel(input.shape()).map_err(BackendError::ShapeMismatch)?;
        checked_shape_numel(index.shape()).map_err(BackendError::ShapeMismatch)?;

        let index_owned = index.contiguous();
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gather: index not contiguous".into())
        })?;
        let dim_size = input.shape()[dim];
        for &v in index_slice {
            if v < 0 || (v as usize) >= dim_size {
                return Err(BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                    dim,
                    index: v as i64,
                    dim_size,
                }));
            }
        }

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("gather: input not contiguous".into())
        })?;

        let gs = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gather_scatter(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_gather_scatter_error, || {
            gs.run_gather_f32(input_slice, index_slice, input.shape(), index.shape(), dim)
        })?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::pad` の CUDA 実装（イシュー #1756）。[`pad_out_shape`]
    /// で `input.shape()`／`pads` を再検査してから
    /// `constant_pad::run_pad_f32` へ委譲する（`gather` と同じ二重検査
    /// 方針。`.claude/rules/security.md` A08）。
    fn pad(
        &self,
        input: &Tensor<f32>,
        pads: &[(usize, usize)],
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = pad_out_shape(input.shape(), pads).map_err(BackendError::ShapeMismatch)?;

        // 出力が空なら `input` の shape に依らず結果は必ず空
        // （`gather` の同型早期リターンと同じ理由: `input.shape()` が
        // 非 `dim`-like 軸で巨大値を持つ病的 shape でも
        // `checked_shape_numel`／`.contiguous()` を無条件適用せずに
        // 済む）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }

        // `.contiguous()` より前に要素数積をオーバーフロー検査する
        // （`gather` と同じ理由）。ただし `input` 自体が空
        // （`input.shape()` がいずれかの軸で 0）の場合は `pad` 特有の
        // 「入力が空でも出力は非空になりうる」契約により `input` を
        // 読まずに済むため、この検査より前に空判定して早期に埋める。
        if input.shape().contains(&0) {
            return Tensor::new(vec![value; out_shape.iter().product()], &out_shape)
                .map_err(BackendError::ShapeMismatch);
        }
        checked_shape_numel(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("pad: input not contiguous".into()))?;

        let cp = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_constant_pad(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_constant_pad_error, || {
            cp.run_pad_f32(input_slice, input.shape(), &out_shape, pads, value)
        })?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::im2col` の CUDA 実装（イシュー #1766）。
    /// [`im2col_out_shape`] で `input.shape()`／`params` を再検査して
    /// から `im2col::CudaIm2col::run_im2col_f32` へ委譲する（`pad` と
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
        // `im2col_out_shape` が事前に拒否する契約）`input` を読む必要が
        // 一切ない（`pad` の空出力早期リターンと同じ理由）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("im2col: input not contiguous".into())
        })?;

        let ic = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_im2col(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_im2col_error, || {
            ic.run_im2col_f32(input_slice, input.shape(), &out_shape, params)
        })?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::col2im` の CUDA 実装（イシュー #1766）。
    /// [`im2col_out_shape`] で `input_shape`／`params` から期待する
    /// `d_col` 形状（`[N, G, Cin_g·kH·kW, Hout·Wout]`）を導出し、
    /// `d_col.shape()` との完全一致を検査したうえで `input_shape`
    /// （＝戻り値として確保する出力 shape）自体のバイトサイズも
    /// `checked_bytes_for::<f32>` で検査してから `im2col::CudaIm2col::
    /// run_col2im_f32` へ委譲する（`im2col` と同じ二重検査方針。
    /// `backend-cpu::ops::CpuBackendOps::col2im` の PR #1862
    /// codex-review 是正〈`input_shape` が `d_col` とは独立に任意の
    /// 巨大値を指定できる攻撃面〉と同じ理由で、本メソッドも `d_col`
    /// のサイズに依らず `input_shape` 自体を確保前検査する）。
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

        let ic = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_im2col(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_im2col_error, || {
            ic.run_col2im_f32(d_col_slice, d_col.shape(), input_shape, params)
        })?;
        Tensor::new(out, input_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::scatter` の CUDA 実装（イシュー #1777）。
    /// [`scatter_out_shape`] で `input`／`index`／`src` の shape を
    /// 再検査し、`index` の値が `[0, input.shape()[dim])` 範囲内である
    /// ことをホスト側で全走査して独立検証（`Var` 側の forward 時点検証と
    /// 重複するが、`CudaBackendOps::scatter` を `Var` を経由せず直接
    /// 呼び出す経路でも誤ったデバイス書き込みを防ぐための判定迂回経路
    /// 排除。`backend-cpu::gather_scatter::scatter` モジュール doc と
    /// 同じ理由。`.claude/rules/security.md` A08）してから
    /// `gather_scatter::run_scatter_f32` へ委譲する。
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

        // `.contiguous()`（内部で `numel()` の無検査乗算を呼ぶ）より前に
        // 各 shape の要素数積をオーバーフロー検査する（PR #1795
        // codex-review 指摘の是正。`checked_shape_numel` doc 参照）。
        checked_shape_numel(input.shape()).map_err(BackendError::ShapeMismatch)?;
        checked_shape_numel(index.shape()).map_err(BackendError::ShapeMismatch)?;
        checked_shape_numel(src.shape()).map_err(BackendError::ShapeMismatch)?;

        let index_owned = index.contiguous();
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: index not contiguous".into())
        })?;
        let dim_size = input.shape()[dim];
        for &v in index_slice {
            if v < 0 || (v as usize) >= dim_size {
                return Err(BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                    dim,
                    index: v as i64,
                    dim_size,
                }));
            }
        }

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: input not contiguous".into())
        })?;
        let src_owned = src.contiguous();
        let src_slice = src_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("scatter: src not contiguous".into())
        })?;

        let gs = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gather_scatter(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_gather_scatter_error, || {
            gs.run_scatter_f32(
                input_slice,
                index_slice,
                src_slice,
                input.shape(),
                index.shape(),
                dim,
                reduce,
            )
        })?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::interpolate` の CUDA 実装（イシュー #1757・#1762）。
    /// [`fandhe_ai_tensor_core::interpolate_out_shape_for_mode`] で
    /// `input`／`size`／`mode` の shape を再検査してから
    /// `interpolate.rs::CudaInterpolate` の各 `mode` 別カーネルへ
    /// 委譲する（`gather`／`scatter` と同じ二重検査方針）。`mode` の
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
                    "CudaBackendOps::interpolate: 未対応の InterpolateMode variant {mode:?}"
                )));
            }
        }
        let out_shape = interpolate_out_shape_for_mode(input.shape(), size, mode)
            .map_err(BackendError::ShapeMismatch)?;

        // 出力が空なら `input` の shape に依らず結果は必ず空
        // （`gather`／`scatter` の同型早期リターンと同じ理由）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }

        // `.contiguous()`（内部で `numel()` の無検査乗算を呼ぶ）より前に
        // 要素数積をオーバーフロー検査する（`gather`／`scatter` と
        // 同じ理由）。加えて `interpolate` は巨大な `broadcast_to`
        // view を小さい `size` へ縮小できてしまう（forward 契約は
        // 出力 shape のみを検査する）ため、要素数積が `usize` に
        // 収まっても `f32` 換算バイト数が `Vec` の確保上限を超える
        // ケースを `checked_bytes_for::<f32>` で追加検査する（イシュー
        // #1834 Cursor Bugbot 指摘）。
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("interpolate: input not contiguous".into())
        })?;

        let ip = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_interpolate(&device)
            },
        )?;
        let out = match mode {
            InterpolateMode::Nearest => {
                let spatial_start = out_shape.len() - size.len();
                self.with_driver_call(&[], map_interpolate_error, || {
                    ip.run_nearest_f32(input_slice, input.shape(), &out_shape, spatial_start)
                })?
            }
            InterpolateMode::Bilinear { align_corners } => {
                self.with_driver_call(&[], map_interpolate_error, || {
                    ip.run_bilinear_f32(input_slice, input.shape(), &out_shape, align_corners)
                })?
            }
            _ => unreachable!("checked above"),
        };
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::one_hot` の CUDA 実装（**非微分演算**。イシュー
    /// #1755）。[`one_hot_out_shape`] で `index.shape()`／`num_classes`
    /// を再検査し、`index` の値が `[0, num_classes)` 範囲内であることを
    /// ホスト側で全走査して独立検証（`gather`／`scatter` と同じ二重
    /// 検査方針。`.claude/rules/security.md` A08）してから
    /// `gather_scatter::run_one_hot_f32` へ委譲する。
    fn one_hot(
        &self,
        index: &Tensor<i32>,
        num_classes: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            one_hot_out_shape(index.shape(), num_classes).map_err(BackendError::ShapeMismatch)?;

        // `gather` の空出力早期リターンと同じ理由: 出力が空であれば
        // `index` の実体化（`.contiguous()`）自体が不要（`checked_shape_
        // numel` 適用前に空を確定させ、病的 shape での誤拒否・panic を
        // 避ける。PR #1795 の教訓）。
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }

        checked_shape_numel(index.shape()).map_err(BackendError::ShapeMismatch)?;

        let index_owned = index.contiguous();
        let index_slice = index_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("one_hot: index not contiguous".into())
        })?;
        for &v in index_slice {
            if v < 0 || (v as usize) >= num_classes {
                return Err(BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                    dim: index.shape().len(),
                    index: v as i64,
                    dim_size: num_classes,
                }));
            }
        }

        let gs = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_gather_scatter(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_gather_scatter_error, || {
            gs.run_one_hot_f32(index_slice, num_classes, &out_shape)
        })?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::unique` の CUDA 実装（イシュー #1734）。
    /// `x.contiguous()` で稠密化してから `unique.rs::CudaUnique::
    /// run_unique_f32`（ビットニックソート方式）へ委譲する。契約
    /// （totalOrder ソート・`==` による重複判定）は
    /// `fandhe_ai_tensor_core::BackendOps::unique` doc を正とする。
    fn unique(&self, x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        // `x.contiguous()`（非 contiguous 時は内部で `numel()` を使い
        // `Vec::with_capacity` を確保する）を呼ぶ前に要素数積の
        // オーバーフローを検査する（`gather`／`scatter` と同じ
        // `checked_shape_numel` 適用方針。PR #1828 codex-review P1
        // 是正: `checked_shape_numel` doc の `[usize::MAX, 2, 0]` 例と
        // 同型の transpose 済み view が `unique` 経由でも到達しうる）。
        checked_shape_numel(x.shape()).map_err(BackendError::ShapeMismatch)?;
        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("unique: input not contiguous".into())
        })?;

        let u = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_unique(&device)
            },
        )?;
        let out = self.with_driver_call(&[], map_unique_error, || u.run_unique_f32(x_slice))?;
        let m = out.len();
        Tensor::new(out, &[m]).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::cumsum` の CUDA 実装（イシュー #1740）。数値契約
    /// （lane ごとの `double` アキュムレータ逐次計算・CPU 参照実装と
    /// bit 完全一致）は `fandhe_ai_tensor_core::BackendOps::cumsum` doc
    /// が正。`dim` を [`reduce_out_shape`] で再検査してから
    /// `.contiguous()`（内部で `numel()` の無検査乗算を呼ぶ）より前に
    /// 要素数積のオーバーフローを検査する（`gather`／`unique` と同じ
    /// `checked_shape_numel` 適用方針。PR #1795／#1828 の教訓と同型）。
    fn cumsum(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        self.run_scan(x, dim, ScanOpKind::Sum)
    }

    /// `BackendOps::cumprod` の CUDA 実装（イシュー #1740）。[`Self::
    /// cumsum`] と同じ検査・委譲構造だが `CudaScan::run_cumprod_f32`
    /// を起動する。
    fn cumprod(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        self.run_scan(x, dim, ScanOpKind::Prod)
    }

    /// `BackendOps::sort` の CUDA 実装（イシュー #1741）。順序契約
    /// （安定性・NaN・±0・決定性）は `fandhe_ai_tensor_core::
    /// BackendOps::sort` doc の 1〜4 を正とし、`sort.rs::CudaSort::
    /// run_sort_f32`（64bit 合成キー方式ビットニックソート。
    /// `sort_model.rs` モジュール doc 参照）が同契約を機構的に満たす。
    /// `dim` を [`sort_out_shape`] で再検査してから `checked_shape_numel`
    /// （`x.contiguous()` 前のオーバーフロー検査。`unique`／`gather` と
    /// 同じ二重検査方針）を適用する。
    fn sort(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        descending: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape = sort_out_shape(input.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        if out_shape.contains(&0) {
            // 空出力早期リターン（`checked_shape_numel`／`contiguous`
            // より前。`sort_topk::sort`〈CPU 参照実装〉と同じ方針）。
            return Ok((
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
                Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch)?,
            ));
        }
        checked_shape_numel(input.shape()).map_err(BackendError::ShapeMismatch)?;
        let dim_size = input.shape()[dim];
        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("sort: input not contiguous".into()))?;

        let s = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_sort(&device)
            },
        )?;
        let (values, index) = self.with_driver_call(&[], map_sort_error, || {
            s.run_sort_f32(input_slice, input.shape(), dim, descending, dim_size)
        })?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(index, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// `BackendOps::topk` の CUDA 実装（`sorted=True` 固定。イシュー
    /// #1741）。[`Self::sort`] と同一エンジン（`sort.rs::CudaSort::
    /// run_sort_f32`）を `out_len = k`・`descending = largest` で呼ぶ
    /// だけの薄いラッパー（順序契約 1〜4 は [`Self::sort`] と共有）。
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
        checked_shape_numel(input.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_owned = input.contiguous();
        let input_slice = input_owned
            .as_slice()
            .ok_or_else(|| BackendError::KernelLaunchFailed("topk: input not contiguous".into()))?;

        let s = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_sort(&device)
            },
        )?;
        let (values, index) = self.with_driver_call(&[], map_sort_error, || {
            s.run_sort_f32(input_slice, input.shape(), dim, largest, k)
        })?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(index, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// `BackendOps::scalar_unary` の CUDA 実装（イシュー #1700・#1702）。
    /// `Sqrt`／`Clamp` のみ実装済み（`kernels_scalar_op` モジュール doc
    /// 「スコープ」参照）で、他 kind は `Unsupported` を返しホスト参照
    /// 実装へフォールバックする（既定トレイト実装と同じ挙動）。
    fn scalar_unary(
        &self,
        op: ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.scalar_unary_dispatch(op, a)
    }

    /// `BackendOps::scalar_binary` の CUDA 実装（イシュー #1700・#1702）。
    /// `Sub`／`Div`／`Pow`／比較 6 種（`Gt`／`Ge`／`Lt`／`Le`／`Eq`／`Ne`）
    /// のみ実装済み。
    fn scalar_binary(
        &self,
        op: ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.scalar_binary_dispatch(op, a, b)
    }

    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, a_s| ew.run_relu_f32(a_s))
    }

    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, a_s| ew.run_exp_f32(a_s))
    }

    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        self.elementwise_unary(a, |ew, a_s| ew.run_tanh_f32(a_s))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::run_fused`] のデフォルト実装
    /// （`Unsupported` fail-safe）を、canonical RMSNorm 融合プラン
    /// （`x * rsqrt(sum(x^2))`。mean 化・eps・weight を含まない厳密形状）
    /// 検出時に [`crate::rmsnorm::CudaRmsNorm`]（イシュー #592）へ、
    /// canonical softmax 融合プラン（`exp(x - max(x)) / sum(exp(x -
    /// max(x)))`。最終軸または全軸縮約の厳密形状）検出時に
    /// [`crate::softmax::CudaSoftmax`]（イシュー #594）へルーティング
    /// する。
    ///
    /// プラン一致判定は `match_rmsnorm_plan`／`match_softmax_plan`
    /// （いずれも純関数。プランの op 列・leaf 数・`row_fusion()` の形状を
    /// 厳密照合する）に委ねる。RMSNorm 判定を先に試し、一致しなければ
    /// softmax 判定を試す（op 列長〈6 vs 8〉が異なるため両方に一致する
    /// プランは存在しない）。どちらにも一致しないプラン
    /// （elementwise-only・中間軸 softmax 等）は本オーバーライドの対象外
    /// としてデフォルト実装（`Unsupported`）へ委ね、呼び出し元
    /// （`fandhe_ai_autodiff::Tape` の実体化経路）の per-op フォールバックへ倒す
    /// （`backend-cpu::fused_elementwise::run_fused_elementwise` の
    /// allowlist 拒否方針と同じ fail-closed。`.claude/rules/security.md`
    /// A08「判定の迂回経路を作らない」）。
    ///
    /// RMSNorm 一致時: プランの意味論 `x * rsqrt(sum(x^2))` に厳密一致
    /// させるため `crate::rmsnorm::CudaRmsNorm::run_rmsnorm_f32_raw`
    /// （`inv_n` を明示できる内部エントリ）を `inv_n = 1.0`・`eps = 0.0`・
    /// `w = None`（`has_weight = 0`）で直接呼ぶ（`mean` 化・`eps` 加算・
    /// `weight` 乗算を勝手に補わない。標準 RMSNorm 用の公開 API
    /// [`crate::rmsnorm::CudaRmsNorm::run_rmsnorm_f32`] は `inv_n =
    /// 1/hidden` を内部導出してしまうため canonical プランには使えない。
    /// `rmsnorm.rs` ドキュメンテーションコメント参照）。`rows = 1` は
    /// canonical プランが `axis: None`（全軸縮約）のみを受理する
    /// （`match_rmsnorm_plan` 参照）ため、行方向融合ではなく単一行として
    /// 扱う。
    ///
    /// softmax 一致時: プランの意味論 `exp(x - max(x)) / sum(...)` に
    /// 厳密一致させるため `crate::softmax::CudaSoftmax::run_softmax_f32_raw`
    /// を `scale = log2(e)` で直接呼ぶ（プランの `Exp` は自然指数だが
    /// カーネルは `exp2(x*log2(e))` を計算する恒等式を用いる。数値的な
    /// 一致判定は per-op 経路と丸めが異なるため REQ-2 複合判定に依る。
    /// `softmax.rs` モジュール冒頭コメント「意味論注記」参照）。
    fn run_fused(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
    ) -> Result<Tensor<f32>, BackendError> {
        if let Some(hidden) = match_rmsnorm_plan(plan) {
            return self.run_fused_rmsnorm(plan, leaves, hidden);
        }
        if let Some((rows, cols)) = match_softmax_plan(plan) {
            return self.run_fused_softmax(plan, leaves, rows, cols);
        }
        // 区分 B-1（イシュー #2085）: GPU elementwise allowlist 融合。
        // ゲートは**デバイスアクセス前**に判定する（`fused_elementwise.rs`
        // モジュール冒頭「opt-in ゲート」の契約: ゲート OFF 時は
        // `device_handle_raw` 等の driver 呼び出しに一切触れず
        // `Unsupported` を返す。CUDA 非搭載環境でも `CudaUnavailable` に
        // ならず、本 PR 導入前と atomic load 1 回を除き bit 同一の挙動を
        // 保つ）。
        if gpu_elementwise_fusion_enabled()
            && let Some(program) = match_elementwise_plan(plan)
        {
            return self.run_fused_elementwise_allowlist(plan, leaves, program);
        }
        Err(BackendError::Unsupported(
            "CudaBackendOps::run_fused: プランが canonical RMSNorm 形状（x * \
             rsqrt(sum(x^2))）・canonical softmax 形状（exp(x-max(x))/sum(...)）・\
             opt-in 有効時の elementwise allowlist 形状（区分 B-1・#2085）の \
             いずれにも一致しないため融合カーネルへルーティングできない \
             （#592／#594／#2085 スコープ。呼び出し元の per-op フォールバックに \
             委ねる）"
                .into(),
        ))
    }

    /// 全軸・単一軸 `sum`（`reduce::CudaReduce::run_sum_all_f32`／
    /// `run_sum_axis_f32` への委譲。イシュー #1584・親イシュー #1571）。
    /// `reduce_out_shape` で `dim` の範囲検査・出力 shape を導出した後、
    /// `a.contiguous()` で密なバッファへ実体化してから渡す（`elementwise_
    /// binary`／`elementwise_unary` と同じ「非 contiguous はここで解消
    /// する」方針）。空縮約の意味論は `reduce.rs` 冒頭コメント参照
    /// （`backend-cpu::reduction::sum` と同一）。
    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.reduce_dispatch(a, dim, ReduceKind::Sum)
    }

    /// [`Self::sum`] と同じ委譲構造（`run_max_all_f32`／
    /// `run_max_axis_f32`）。`fmaxf` による厳密選択（丸めなし。`reduce.rs`
    /// 冒頭コメント「max は厳密選択」参照）で、空縮約は
    /// `BackendError::KernelLaunchFailed("empty reduction for op \"max\"")`
    /// （`backend-cpu::reduction::max` と同一文言。`map_reduce_error`
    /// 参照）を返す。
    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.reduce_dispatch(a, dim, ReduceKind::Max)
    }

    /// [`Self::max`] と同じ委譲構造（`run_min_all_f32`／
    /// `run_min_axis_f32`。イシュー #1720）。`fminf` による厳密選択
    /// （丸めなし・NaN 非伝播）で、空縮約は
    /// `BackendError::KernelLaunchFailed("empty reduction for op \"min\"")`
    /// （`backend-cpu::reduction::min` と同一文言）を返す。
    fn min(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        self.reduce_dispatch(a, dim, ReduceKind::Min)
    }

    /// `argmax`（イシュー #1948。`arg_reduce::CudaArgReduce::
    /// run_argmax_all_f32`／`run_argmax_axis_f32` への委譲）。走査契約
    /// （タイは最初の添字・NaN 無視）は `arg_reduce_dispatch` の doc・
    /// `kernels_arg_reduce.rs` モジュール doc が正。
    fn argmax(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        self.arg_reduce_dispatch(a, dim, ArgKind::Max)
    }

    /// [`Self::argmax`] と同じ委譲構造（`run_argmin_all_f32`／
    /// `run_argmin_axis_f32`。イシュー #1948）。
    fn argmin(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        self.arg_reduce_dispatch(a, dim, ArgKind::Min)
    }

    /// 線形代数 LU 系（`inv`／`solve`／`det`。イシュー #2674・#3135・設計記録
    /// `docs/backend-gpu-linalg-decision.md` §3〜§6）は内部 opt-in ゲート
    /// （`crate::linalg::set_gpu_linalg_enabled`。既定 OFF・facade は 1 行委譲で公開〈#3405〉）
    /// の背後にある。ゲート OFF なら従来どおり `device_handle()`（driver
    /// 初期化）を経由せず `Unsupported` を返し、`Var` 側がホスト `f64` 参照
    /// 実装へフォールバックする（既存契約不変）。ゲート ON では
    /// `lu_gate_prepare`（検証・`n == 0` のホスト返却）→ デバイス初期化 →
    /// `CudaLinalg` の実起動（`linalg.rs` の CU-1／CU-2）の順で進む。特異は
    /// solve／inv が `InvalidArgument`、det が `0.0`（CPU と同じ）。
    fn linalg_inv(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if lu_gate_prepare("linalg_inv", a.shape(), None)? {
            return Tensor::new(Vec::new(), &[0, 0]).map_err(BackendError::ShapeMismatch);
        }
        let n = a.shape()[0];
        let a_owned = a.contiguous();
        let a_slice = lu_input_slice("linalg_inv", &a_owned)?;
        let lin = self.cached_linalg_handle()?;
        let outcome =
            self.with_driver_call(&[], map_cuda_error, || lin.run_lu_inv_f32(a_slice, n))?;
        match outcome {
            crate::linalg::LuSolveOutcome::Solved(x) => {
                Tensor::new(x, &[n, n]).map_err(BackendError::ShapeMismatch)
            }
            crate::linalg::LuSolveOutcome::Singular => Err(lu_singular_error("linalg_inv")),
        }
    }

    fn linalg_solve(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if lu_gate_prepare("linalg_solve", a.shape(), Some(b.shape()))? {
            return Tensor::new(Vec::new(), &[0, b.shape()[1]])
                .map_err(BackendError::ShapeMismatch);
        }
        let (n, k) = (a.shape()[0], b.shape()[1]);
        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let a_slice = lu_input_slice("linalg_solve", &a_owned)?;
        let b_slice = b_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("linalg_solve: b not contiguous".into())
        })?;
        let lin = self.cached_linalg_handle()?;
        let outcome = self.with_driver_call(&[], map_cuda_error, || {
            lin.run_lu_solve_f32(a_slice, b_slice, n, k)
        })?;
        match outcome {
            crate::linalg::LuSolveOutcome::Solved(x) => {
                Tensor::new(x, &[n, k]).map_err(BackendError::ShapeMismatch)
            }
            crate::linalg::LuSolveOutcome::Singular => Err(lu_singular_error("linalg_solve")),
        }
    }

    fn linalg_det(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        if lu_gate_prepare("linalg_det", a.shape(), None)? {
            // 空行列の行列式は空積 1.0（CPU と同じ）。
            return Tensor::new(vec![1.0], &[]).map_err(BackendError::ShapeMismatch);
        }
        let n = a.shape()[0];
        let a_owned = a.contiguous();
        let a_slice = lu_input_slice("linalg_det", &a_owned)?;
        let lin = self.cached_linalg_handle()?;
        let value =
            self.with_driver_call(&[], map_cuda_error, || lin.run_lu_det_f32(a_slice, n))?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// Cholesky 分解（イシュー #2675）。LU 系と同じ内部 opt-in ゲートの背後に
    /// あり、ゲート OFF ならデバイスに触れず `Unsupported`（`Var` がホスト
    /// `f64` へフォールバック）。ゲート ON では `linalg_gate_prepare`→サイズ
    /// 検証→`n == 0` はホストで `[0,0]`→それ以外は `CudaLinalgFactor::
    /// run_cholesky_f32` で GPU 実行（イシュー #3136。非正定値は
    /// `InvalidArgument`）。順序は「ゲート→形状→サイズ検証→空入力の短絡→
    /// デバイス」で固定（監査記録 不変条件 (a)）。
    fn linalg_cholesky(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        linalg_gate_prepare("linalg_cholesky", a.shape(), true)?;
        let n = a.shape()[0];
        crate::linalg::validate_square_factor_dims("linalg_cholesky", n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_cholesky: {e}")))?;
        if n == 0 {
            return Tensor::new(Vec::new(), &[0, 0]).map_err(BackendError::ShapeMismatch);
        }
        let a_c = a.contiguous();
        let a_slice = a_c.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("linalg_cholesky: input not contiguous".into())
        })?;
        let lin = self.linalg_factor_handle()?;
        let out = self.with_driver_call(
            &[],
            |e| map_linalg_factor_error("linalg_cholesky", e),
            || lin.run_cholesky_f32(a_slice, n),
        )?;
        Tensor::new(out, &[n, n]).map_err(BackendError::ShapeMismatch)
    }

    /// reduced QR（イシュー #2675）。入口の流れは [`Self::linalg_cholesky`] と
    /// 同じ（正方性は要求しない）。空入力は CPU と同じ形（`k = min(m,n)`、
    /// `Q: [m,k]`・`R: [k,n]`）をホストで返す。
    fn linalg_qr(&self, a: &Tensor<f32>) -> Result<QrFactors, BackendError> {
        linalg_gate_prepare("linalg_qr", a.shape(), false)?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        crate::linalg::validate_qr_dims(m, n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_qr: {e}")))?;
        if m == 0 || n == 0 {
            let k = m.min(n);
            return Ok(QrFactors {
                q: Tensor::new(Vec::new(), &[m, k]).map_err(BackendError::ShapeMismatch)?,
                r: Tensor::new(Vec::new(), &[k, n]).map_err(BackendError::ShapeMismatch)?,
            });
        }
        let k = m.min(n);
        let a_c = a.contiguous();
        let a_slice = a_c.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("linalg_qr: input not contiguous".into())
        })?;
        let lin = self.linalg_factor_handle()?;
        let (r, q) = self.with_driver_call(
            &[],
            |e| map_linalg_factor_error("linalg_qr", e),
            || lin.run_qr_f32(a_slice, m, n),
        )?;
        Ok(QrFactors {
            q: Tensor::new(q, &[m, k]).map_err(BackendError::ShapeMismatch)?,
            r: Tensor::new(r, &[k, n]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// 対称固有値分解（イシュー #2675。これまで CUDA ではオーバーライドが
    /// なく trait 既定の `Unsupported` に落ちていた）。入口の流れは
    /// [`Self::linalg_cholesky`] と同じ。空入力は `eigenvalues [0]`・
    /// `eigenvectors [0,0]`。
    fn linalg_eigh(&self, a: &Tensor<f32>) -> Result<EighFactors, BackendError> {
        linalg_gate_prepare("linalg_eigh", a.shape(), true)?;
        let n = a.shape()[0];
        crate::linalg::validate_square_factor_dims("linalg_eigh", n)
            .map_err(|e| BackendError::InvalidArgument(format!("linalg_eigh: {e}")))?;
        if n == 0 {
            return Ok(EighFactors {
                eigenvalues: Tensor::new(Vec::new(), &[0]).map_err(BackendError::ShapeMismatch)?,
                eigenvectors: Tensor::new(Vec::new(), &[0, 0])
                    .map_err(BackendError::ShapeMismatch)?,
            });
        }
        let a_c = a.contiguous();
        let a_slice = a_c.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("linalg_eigh: input not contiguous".into())
        })?;
        let lin = self.linalg_factor_handle()?;
        let (evals, vecs) = self.with_driver_call(
            &[],
            |e| map_linalg_factor_error("linalg_eigh", e),
            || lin.run_eigh_f32(a_slice, n),
        )?;
        Ok(EighFactors {
            eigenvalues: Tensor::new(evals, &[n]).map_err(BackendError::ShapeMismatch)?,
            eigenvectors: Tensor::new(vecs, &[n, n]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    fn linalg_svd(&self, _a: &Tensor<f32>) -> Result<SvdFactors, BackendError> {
        Err(BackendError::Unsupported(
            "CudaBackendOps::linalg_svd: CUDA の SVD カーネルは未実装（`Var` はホスト f64 へ\
             フォールバックする。設計記録 `docs/backend-gpu-linalg-decision.md` §8）"
                .into(),
        ))
    }

    fn linalg_matrix_norm(
        &self,
        _a: &Tensor<f32>,
        _ord: MatrixNormOrd,
    ) -> Result<Tensor<f32>, BackendError> {
        Err(BackendError::Unsupported(
            "CudaBackendOps::linalg_matrix_norm: CUDA の行列ノルムカーネルは未実装（`Var` は\
             ホスト f64 へフォールバックする。設計記録 \
             `docs/backend-gpu-linalg-decision.md` §8）"
                .into(),
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss`] の CUDA 実装
    /// （イシュー #1045）。`Self::sum`／`Self::max`（汎用 reduction）とは
    /// 独立した専用融合カーネル（`crate::mse::CudaMse`）へのディスパッチ
    /// であり、`Self::sum` の未実装状態とは無関係にここで実装する
    /// （`backend_ops.rs::BackendOps::mse_loss` doc の設計判断参照:
    /// `Op::MseLoss` は解析形の専用ノードであり融合 IR〈`run_fused`〉を
    /// 経由しない）。
    ///
    /// `reduction` に応じた `factor`（`Mean` は `1.0/n`、`Sum` は `1.0`）は
    /// ここで計算してカーネルへ渡す（`CudaMse::run_mse_loss_f32` は
    /// reduction 種別を知らない。`kernels_mse.rs` 冒頭コメント参照）。
    /// 未知 `MseReduction` variant は `backend-cpu::ops::CpuBackendOps::
    /// mse_loss` と同じく `Unsupported` として拒否する。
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

        let mse = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_mse(&device)
            },
        )?;
        let value = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || mse.run_mse_loss_f32(pred_slice, target_slice, factor),
        )?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss_backward`] の CUDA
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

        let mse = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_mse(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || mse.run_mse_backward_f32(pred_slice, target_slice, scale),
        )?;
        Tensor::new(out, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// MSE forward をデバイス入出力で行う（イシュー #3222。本体は
    /// `mse_loss_device_impl`）。**CUDA は非 tracked でも同期しない**
    /// （ストリーム順序契約。Metal の「復帰時に完了」とは異なる。起動エラーは
    /// 次の同期点で poison／世代検査から観測される。`linear_forward_device` と同じ）。
    fn mse_loss_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_device_impl(pred, target, reduction)
    }

    /// [`Self::mse_loss_device`] の tracked 版。**`token` を使わず機能的に
    /// 同一な明示 override を置く**（設計 `docs/train-step-resident-parts-design.md`
    /// §5。`relu_backward_mask_device_tracked` と同じ理由）。
    fn mse_loss_device_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_device_impl(pred, target, reduction)
    }

    /// CrossEntropy（mean）forward のデバイス入出力版（イシュー #4364）。`token` は使わない
    /// （CUDA はストリーム順序契約で、不正 target はカーネルが NaN で表す多層防御。正規経路は
    /// `upload_class_targets` のホスト検証とチェーンの事前検証が先に止める）。本体は
    /// `cross_entropy_loss_device_core`。
    fn cross_entropy_loss_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.cross_entropy_loss_device_core(logits, targets, None)?;
        expect_owned_out(r, "cross_entropy_loss_device_tracked")
    }

    /// 行ごとの argmax のデバイス入出力版（イシュー #4376。常駐チェーンの検証が予測クラスだけを
    /// 読み出す部品）。同期・`download` はしない（同期点は呼び出し元へ集約）。`token` は使わない
    /// （CUDA はストリーム順序契約。起動エラーは次の同期点の poison／世代検査で観測される）。
    fn argmax_rows_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if logits.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let (m, c) = fandhe_ai_tensor_core::argmax_rows_plan(logits.shape())?;
        let numel = m.checked_mul(c).ok_or(BackendError::ShapeMismatch(
            fandhe_ai_tensor_core::ShapeError::ElementCountOverflow,
        ))?;
        let generations = vec![logits.generation()];
        let device = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mem = static_cuda_memory(self.ordinal, &device)?;
        let logits_arg = cuda_storage_ref(logits, numel, "argmax_rows_device: logits")?.as_arg();
        let mut out_buf = mem.alloc_zeroed(&[m])?;
        let mut out_arg =
            cuda_storage_mut(&mut out_buf, m, "argmax_rows_device: out")?.as_arg_mut();
        let ar = self.with_driver_call(
            &generations,
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_arg_reduce(&device),
        )?;
        self.with_driver_call(
            &generations,
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || ar.launch_argmax_rows_device_f32(&logits_arg, &mut out_arg, m, c),
        )?;
        Ok(out_buf)
    }

    /// CrossEntropy backward のデバイス入出力版（イシュー #4364）。
    /// 非有限の `scale` は検査（device・形状・空形状・out 形状）のあと、driver 接触・encode の前に
    /// `InvalidArgument` で拒否する（契約は `BackendOps::cross_entropy_loss_device_tracked` 参照）。
    fn cross_entropy_loss_backward_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let r = self.cross_entropy_loss_backward_device_core(logits, targets, scale, None)?;
        expect_owned_out(r, "cross_entropy_loss_backward_device_tracked")
    }

    /// [`Self::cross_entropy_loss_device_tracked`] の `_into` 版（イシュー #4364。確保しない）。
    fn cross_entropy_loss_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.cross_entropy_loss_device_core(logits, targets, Some(out))
            .map(|_| ())
    }

    /// [`Self::cross_entropy_loss_backward_device_tracked`] の `_into` 版（イシュー #4364）。
    fn cross_entropy_loss_backward_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        self.cross_entropy_loss_backward_device_core(logits, targets, scale, Some(out))
            .map(|_| ())
    }

    /// MSE backward（`dPred = scale·(pred−target)`）をデバイス入出力で行う
    /// （イシュー #3222。同期契約は [`Self::mse_loss_device`] と同じ）。
    fn mse_loss_backward_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_backward_device_impl(pred, target, scale)
    }

    /// [`Self::mse_loss_backward_device`] の tracked 版（`token` を使わない明示
    /// override。[`Self::mse_loss_device_tracked`] と同じ）。
    fn mse_loss_backward_device_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.mse_loss_backward_device_impl(pred, target, scale)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss`] の CUDA 実装
    /// （イシュー #1739）。[`Self::mse_loss`] と同じ構成（専用融合カーネル
    /// `crate::huber::CudaHuber` へのディスパッチ・`factor` 計算・未知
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

        let huber = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_huber(&device)
            },
        )?;
        let value = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || huber.run_huber_loss_f32(pred_slice, target_slice, kind, delta, factor),
        )?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss_backward`] の CUDA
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

        let huber = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_huber(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || huber.run_huber_backward_f32(pred_slice, target_slice, kind, delta, scale),
        )?;
        Tensor::new(out, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss`] の CUDA 実装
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

        let bce = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_bce(&device)
            },
        )?;
        let value = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || bce.run_bce_loss_f32(input_slice, target_slice, kind, factor),
        )?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss_backward`] の CUDA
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

        let bce = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_bce(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || bce.run_bce_backward_f32(input_slice, target_slice, kind, scale),
        )?;
        Tensor::new(out, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss`] の CUDA 実装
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

        let nll = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_nll(&device)
            },
        )?;
        let value = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || nll.run_nll_loss_f32(input_slice, targets_slice, layout, factor),
        )?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss_backward`] の CUDA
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

        let nll = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_nll(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || nll.run_nll_backward_f32(targets_slice, layout, scale),
        )?;
        Tensor::new(out, input_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss`] の CUDA 実装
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

        let kl_div = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_kl_div(&device)
            },
        )?;
        let value = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || kl_div.run_kl_div_loss_f32(input_slice, target_slice, kind, factor),
        )?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss_backward`] の
    /// CUDA 実装（イシュー #1738）。`dTarget` は呼び出し元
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

        let kl_div = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_kl_div(&device)
            },
        )?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || kl_div.run_kl_div_backward_f32(input_slice, target_slice, kind, scale),
        )?;
        Tensor::new(out, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::rmsnorm`] の CUDA 実装
    /// （イシュー #1596）。既存の [`Self::run_fused`] 経由（`match_
    /// rmsnorm_plan` の canonical プラン一致限定・`mean` 化なし・`eps`
    /// なし・`weight` なし）とは別の独立エントリで、[`row_norm_layout`]
    /// で `(rows, hidden)` を導出してから
    /// `crate::rmsnorm::CudaRmsNorm::run_rmsnorm_f32`（`mean` 化・`eps`・
    /// 任意 `weight` を含む標準 RMSNorm）を直接呼ぶ
    /// （`run_fused_rmsnorm` と同じ `context_cache::cached_rmsnorm`
    /// キャッシュを再利用する）。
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

        let rmsnorm = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_rmsnorm(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rmsnorm.run_rmsnorm_f32(x_slice, w_slice, eps, rows, hidden),
        )?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::layer_norm`] の CUDA 実装
    /// （イシュー #1596）。[`Self::rmsnorm`] と同じ `row_norm_layout`
    /// 導出だが、`run_fused`（canonical 融合プラン一致経路）への
    /// LayerNorm 一致経路は追加しない——LayerNorm は本エントリ経由でのみ
    /// 到達する（`docs/norm-ops-design.md`）。新設カーネル
    /// `crate::layer_norm::CudaLayerNorm::run_layer_norm_f32`・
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

        let layer_norm = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_layer_norm(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || layer_norm.run_layer_norm_f32(x_slice, w_slice, b_slice, eps, rows, hidden),
        )?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::rmsnorm_backward`] の CUDA
    /// 実装（イシュー #1950）。[`Self::rmsnorm`] と同じ `row_norm_layout`
    /// 導出・`contiguous()`／`as_slice()` イディオムで
    /// `crate::norm_backward::CudaNormBackward::run_rmsnorm_backward_f32`
    /// （新設・recompute-in-backward。forward カーネルとは独立）を呼ぶ。
    fn rmsnorm_backward(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        dy: &Tensor<f32>,
        eps: f32,
    ) -> Result<(Tensor<f32>, Option<Tensor<f32>>), BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        if dy.shape() != x.shape() {
            return Err(BackendError::ShapeMismatch(
                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                    lhs: dy.shape().to_vec(),
                    rhs: x.shape().to_vec(),
                },
            ));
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

        let norm_backward = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_norm_backward(&device)
        })?;
        let (dx, dw) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                norm_backward
                    .run_rmsnorm_backward_f32(x_slice, w_slice, dy_slice, eps, rows, hidden)
            },
        )?;
        let dx_t = Tensor::new(dx, x.shape()).map_err(BackendError::ShapeMismatch)?;
        let dw_t = match dw {
            Some(dw) => Some(Tensor::new(dw, &[hidden]).map_err(BackendError::ShapeMismatch)?),
            None => None,
        };
        Ok((dx_t, dw_t))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::layer_norm_backward`] の CUDA
    /// 実装（イシュー #1950）。[`Self::rmsnorm_backward`] と同型。
    fn layer_norm_backward(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        has_bias: bool,
        dy: &Tensor<f32>,
        eps: f32,
    ) -> Result<fandhe_ai_tensor_core::LayerNormBackwardOutput, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        if dy.shape() != x.shape() {
            return Err(BackendError::ShapeMismatch(
                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                    lhs: dy.shape().to_vec(),
                    rhs: x.shape().to_vec(),
                },
            ));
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

        let norm_backward = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_norm_backward(&device)
        })?;
        let shape = crate::norm_backward::NormBackwardShape { rows, hidden };
        let (dx, dw, db) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                norm_backward
                    .run_layer_norm_backward_f32(x_slice, w_slice, has_bias, dy_slice, eps, shape)
            },
        )?;
        let dx_t = Tensor::new(dx, x.shape()).map_err(BackendError::ShapeMismatch)?;
        let dw_t = match dw {
            Some(dw) => Some(Tensor::new(dw, &[hidden]).map_err(BackendError::ShapeMismatch)?),
            None => None,
        };
        let db_t = match db {
            Some(db) => Some(Tensor::new(db, &[hidden]).map_err(BackendError::ShapeMismatch)?),
            None => None,
        };
        Ok((dx_t, dw_t, db_t))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_train`] の CUDA
    /// 実装（イシュー #1735・親 #1608）。[`Self::layer_norm`] と同じ
    /// `contiguous()`→`as_slice()` 取り出し方針だが、チャネル軸の
    /// 導出は `batch_norm_layout`（`row_norm_layout` の BatchNorm 版。
    /// チャネル軸は常に dim 1）。新設カーネル `crate::batch_norm::
    /// CudaBatchNorm::run_batch_norm_train_f32`・`context_cache::
    /// cached_batch_norm` を使う（`docs/batch-norm-ops-design.md`
    /// §3.1「CUDA（1 warp = 1 channel）が再現すべき契約」）。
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

        let batch_norm = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_batch_norm(&device)
        })?;
        let (out, mean, var) = self.with_driver_call(&[], map_batch_norm_error, || {
            batch_norm.run_batch_norm_train_f32(x_slice, w_slice, b_slice, eps, n, c, spatial)
        })?;
        Ok(BatchNormTrainOutput {
            output: Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)?,
            batch_mean: Tensor::new(mean, &[c]).map_err(BackendError::ShapeMismatch)?,
            batch_var: Tensor::new(var, &[c]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_infer`] の CUDA
    /// 実装（イシュー #1735・親 #1608）。[`Self::batch_norm_train`] と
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

        let batch_norm = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_batch_norm(&device)
        })?;
        let out = self.with_driver_call(&[], map_batch_norm_error, || {
            batch_norm.run_batch_norm_infer_f32(
                x_slice, mean_slice, var_slice, w_slice, b_slice, eps, n, c, spatial,
            )
        })?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::max_pool2d` の CUDA 実装（イシュー #1729・
    /// 追従イシュー。#1607 ツリー）。[`pool2d_out_shape`] で
    /// `input.shape()`／`params` を再検査し、さらに `pooling::
    /// check_max_index_range`（非公開）で `H·W <= i32::MAX`（索引は
    /// `i32` のため）を検査してから `pooling::CudaPooling::
    /// run_max_pool2d_f32` へ委譲する（`im2col` と同じ二重検査方針）。
    /// `索引` テンソルの dtype は `i32` 固定
    /// （`crate::pooling::CudaPooling::run_max_pool2d_f32` doc 参照）。
    ///
    /// 索引範囲検査は出力が空（`out_shape.contains(&0)`）かどうかの
    /// 早期 return より前に `input` の `H`／`W` を直接見て行う（`N=0`
    /// でも `H·W` が `i32::MAX` 超なら拒否する契約を CPU・tape 経路と
    /// 揃える。イシュー #2297）。`pooling::CudaPooling::
    /// run_max_pool2d_f32` が内部で呼ぶカーネル API 層の
    /// `validate_index_domain` はそのまま残り多層防御となる
    /// （`pooling::check_max_index_range` doc 参照）。
    ///
    /// `.contiguous()`（内部で無検査の `Vec::with_capacity(numel)` を
    /// 呼ぶ）呼び出し前に `checked_bytes_for::<f32>` で確保前検査する
    /// （`checked_shape_numel` 単体は要素数積が `usize` の範囲に収まる
    /// かしか見ず `Vec` の `isize::MAX` バイト上限を検査しないため、
    /// 単一要素を `[1,1,1usize<<61,1]` へ `broadcast_to` した入力へ
    /// `kernel=stride=[1usize<<61,1]` を渡すと出力形状・要素数検証を
    /// 通過し `.contiguous()` が capacity overflow panic しうる。
    /// codex-review 指摘の是正・PR #1888。`checked_bytes_for` doc
    /// 参照）。
    fn max_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let in_shape_for_index_check = input.shape();
        crate::pooling::check_max_index_range(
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
        let in_shape: [usize; 4] = input.shape().try_into().map_err(|_| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: input.shape().len(),
            })
        })?;

        let p = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_pooling(&device)
            },
        )?;
        let (values, indices, _) = self.with_driver_call(&[], map_pooling_error, || {
            p.run_max_pool2d_f32(
                input_slice,
                in_shape,
                params.kernel_size(),
                params.stride(),
                params.padding(),
                params.dilation(),
            )
        })?;
        Ok((
            Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(indices, &out_shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// `BackendOps::max_pool2d_forward_device_tracked` の CUDA 実装（イシュー #4504）。
    /// 常駐チェーンの MaxPool2d forward を、デバイスバッファのまま起動だけ積んで返す
    /// （H2D・D2H・同期なし。本体は `Self::max_pool2d_device_core`）。
    fn max_pool2d_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let view = DeviceBufferView::new(input, 0, input.shape())?;
        self.max_pool2d_device_core(view, None, params)
    }

    /// `BackendOps::prepare_max_pool2d_device` の CUDA 実装（イシュー #4504）。backward の形状配列を
    /// step の外で 1 回だけ H2D して保持する（冪等。追い出さない）。検査は backward と同じ。
    fn prepare_max_pool2d_device(
        &self,
        input_shape: &[usize],
        params: &Pool2dParams,
    ) -> Result<(), BackendError> {
        pool2d_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
        let in_shape: [usize; 4] = input_shape.try_into().map_err(|_| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: input_shape.len(),
            })
        })?;
        crate::pooling::check_max_index_range(in_shape[2], in_shape[3])
            .map_err(BackendError::ShapeMismatch)?;
        let device = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let pooling = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_pooling(&device),
        )?;
        let gs = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_gather_scatter(&device),
        )?;
        let window = (
            params.kernel_size(),
            params.stride(),
            params.padding(),
            params.dilation(),
        );
        self.with_driver_call(&[], map_max_pool_device_error, || {
            pooling.prepare_max_pool2d_backward_shape(&gs, in_shape, window)
        })
    }

    /// `BackendOps::multihead_attention_forward_device_tracked` の CUDA 実装（イシュー #4507）。
    /// 常駐チェーンの MultiheadAttention forward を、デバイスバッファのまま起動だけ積んで返す
    /// （H2D・D2H・同期なし。本体は `Self::multihead_attention_forward_device_core`）。
    fn multihead_attention_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.multihead_attention_forward_device_core(input, params)
    }

    /// `BackendOps::multihead_attention_backward_device_tracked` の CUDA 実装（イシュー #4579。親 #4508）。
    /// 常駐チェーンの MultiheadAttention backward を、デバイスバッファのまま起動だけ積んで返す
    /// （H2D・D2H・同期なし。本体は `Self::multihead_attention_backward_device_core`）。
    fn multihead_attention_backward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        upstream: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        grads: &mut DeviceBuffer<f32>,
        offsets: &fandhe_ai_tensor_core::MhaBackwardGradOffsets,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.multihead_attention_backward_device_core(input, upstream, params, grads, offsets)
    }

    /// `BackendOps::prepare_multihead_attention_device` の CUDA 実装（イシュー #4507）。forward が使う
    /// `1/sqrt(Dh)` のスケール定数バッファを step の外で 1 回だけ H2D して保持する（冪等。足りないときだけ
    /// 拡張し、旧領域は fence 後に解放する）。検査は forward と同じ（rank 3・head 数・要素数の積）。
    fn prepare_multihead_attention_device(
        &self,
        input_shape: &[usize],
        num_heads: usize,
    ) -> Result<(), BackendError> {
        let [b, l, e] = input_shape else {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 3,
                actual: input_shape.len(),
            }));
        };
        let dims = crate::mha::MhaDims::new(*b, *l, *e, num_heads).map_err(map_mha_device_error)?;
        let device = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;
        let mha = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || context_cache::cached_mha(&device),
        )?;
        self.with_driver_call(&[], map_mha_device_error, || mha.prepare_scale(&dims))
    }

    /// `BackendOps::max_pool2d_backward_device_tracked` の CUDA 実装（イシュー #4504）。
    /// 勝者の索引は `input` から再計算し、ゼロ領域へ `g` を scatter-add する
    /// （本体は `Self::max_pool2d_device_core`）。
    fn max_pool2d_backward_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        self.max_pool2d_device_core(input, Some(g), params)
    }
    /// `BackendOps::avg_pool2d` の CUDA 実装（イシュー #1729・
    /// 追従イシュー）。[`pool2d_out_shape`] で `input.shape()`／
    /// `params` を再検査してから `pooling::CudaPooling::
    /// run_avg_pool2d_f32` へ委譲する。
    ///
    /// **`dilation != [1, 1]` は起動前に `Unsupported` を返す**
    /// （codex-review 指摘・PR #1888）: `pooling::CudaPooling::
    /// run_avg_pool2d_f32`（延いては `kernels_pooling::
    /// AVG_POOL2D_F32`）は `dilation` を引数に持たない構造で常に
    /// `dilation=[1, 1]` として計算する（`kernels_pooling.rs` モジュール
    /// doc「`AvgPool` の `dilation` は設計 doc §3 のとおり常に `1`
    /// 固定のためカーネル引数に持たない」）。一方 `BackendOps::
    /// avg_pool2d` は `Pool2dParams` を通じ任意の `dilation` を受理
    /// できる一般 API であり、`out_shape` 自体は
    /// [`pool2d_out_shape`] が `dilation` を正しく織り込んで計算する
    /// （CPU 参照実装 `backend-cpu::pooling::avg_pool2d` は任意の
    /// `dilation` で正しく動作する一般実装）。両者の乖離を放置すると
    /// `dilation != [1, 1]` の呼び出しに対し CUDA が誤った数値
    /// （またはたまたま一致する `out_shape` の下で誤った値）を返しうる
    /// ため、カーネル側を拡張する代わりに fail-closed に
    /// `Unsupported` へ落としホスト参照実装（`eval::avg_pool2d`）へ
    /// フォールバックさせる（`MaxPool` は `kh_ * dh` を持つ構造で
    /// 既に `dilation` に対応済みのため対象外）。
    ///
    /// `.contiguous()` 呼び出し前の `checked_bytes_for::<f32>` は
    /// [`Self::max_pool2d`] と同じ理由（codex-review 指摘の是正・
    /// PR #1888）。
    fn avg_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
        count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        if params.dilation() != [1, 1] {
            return Err(BackendError::Unsupported(format!(
                "avg_pool2d: CUDA kernel does not support dilation != [1, 1] (got {:?})",
                params.dilation()
            )));
        }
        if out_shape.contains(&0) {
            return Tensor::new(Vec::new(), &out_shape).map_err(BackendError::ShapeMismatch);
        }
        checked_bytes_for::<f32>(input.shape()).map_err(BackendError::ShapeMismatch)?;

        let input_owned = input.contiguous();
        let input_slice = input_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("avg_pool2d: input not contiguous".into())
        })?;
        let in_shape: [usize; 4] = input.shape().try_into().map_err(|_| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: input.shape().len(),
            })
        })?;

        let p = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_pooling(&device)
            },
        )?;
        let (values, _) = self.with_driver_call(&[], map_pooling_error, || {
            p.run_avg_pool2d_f32(
                input_slice,
                in_shape,
                params.kernel_size(),
                params.stride(),
                params.padding(),
                count_include_pad,
            )
        })?;
        Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::adaptive_avg_pool2d` の CUDA 実装（イシュー
    /// #1729・追従イシュー）。[`adaptive_pool2d_out_shape`] で
    /// `input.shape()`／`output_size` を再検査してから
    /// `pooling::CudaPooling::run_adaptive_avg_pool2d_f32` へ委譲する。
    ///
    /// `.contiguous()` 呼び出し前の `checked_bytes_for::<f32>` は
    /// [`Self::max_pool2d`] と同じ理由（codex-review 指摘の是正・
    /// PR #1888）。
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
        let in_shape: [usize; 4] = input.shape().try_into().map_err(|_| {
            BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 4,
                actual: input.shape().len(),
            })
        })?;

        let p = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_pooling(&device)
            },
        )?;
        let (values, _) = self.with_driver_call(&[], map_pooling_error, || {
            p.run_adaptive_avg_pool2d_f32(input_slice, in_shape, output_size)
        })?;
        Tensor::new(values, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_pointwise`] の CUDA
    /// 実装（イシュー #1647）。`hidden` は `c_prev` の列数から導出する。
    fn lstm_pointwise(
        &self,
        pre: &Tensor<f32>,
        c_prev: &Tensor<f32>,
    ) -> Result<LstmPointwiseOutput, BackendError> {
        require_rank2_cell(c_prev.shape())?;
        let hidden = c_prev.shape()[1];
        let b_dim = c_prev.shape()[0];
        // `pre` の rank・shape も検証する（平坦化後の要素数一致だけ
        // では異形状を誤って受理しうる。イシュー #1647 codex-review
        // P2 指摘）。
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

        let rnn = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_rnn_cell(&device)
            },
        )?;
        let (gates, c, h) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rnn.run_lstm_pointwise_f32(pre_slice, c_prev_slice, hidden),
        )?;
        Ok(LstmPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            c: Tensor::new(c, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_hidden_backward`] の
    /// CUDA 実装（イシュー #1647）。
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

        let rnn = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_rnn_cell(&device)
            },
        )?;
        let (d_pre_o, dc) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rnn.run_lstm_hidden_backward_f32(c_slice, gate_o_slice, dh_slice),
        )?;
        Ok((
            Tensor::new(d_pre_o, &shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc, &shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_cell_backward`] の CUDA
    /// 実装（イシュー #1647）。`hidden` は `c_prev` の列数から導出する。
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

        let rnn = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_rnn_cell(&device)
            },
        )?;
        let (d_pre_ifg, dc_prev) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rnn.run_lstm_cell_backward_f32(gates_slice, c_prev_slice, dc_slice, hidden),
        )?;
        Ok((
            Tensor::new(d_pre_ifg, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc_prev, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_pointwise`] の CUDA 実装
    /// （イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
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

        let rnn = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_rnn_cell(&device)
            },
        )?;
        let (gates, q, h) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rnn.run_gru_pointwise_f32(pre_i_slice, pre_h_slice, h_prev_slice, hidden),
        )?;
        Ok(GruPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            q: Tensor::new(q, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_backward`] の CUDA 実装
    /// （イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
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

        let rnn = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || {
                let device = self.device_handle_raw()?;
                context_cache::cached_rnn_cell(&device)
            },
        )?;
        let (d_pre_i, d_pre_h, dh_prev_direct) = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || rnn.run_gru_backward_f32(gates_slice, q_slice, h_prev_slice, dh_slice, hidden),
        )?;
        Ok((
            Tensor::new(d_pre_i, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(d_pre_h, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dh_prev_direct, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::softmax`] の CUDA 実装
    /// （イシュー #1594）。[`row_softmax_layout`] が非最終軸を `Ok(None)`
    /// として区別する契約に従い、その場合はデフォルトの
    /// `Unsupported`（`Var::softmax` がホスト参照実装へフォールバック
    /// する合図）と同じ挙動を返す。最終軸の場合は `run_fused_softmax`
    /// （`run_fused` の softmax 一致経路）と同じ
    /// `context_cache::cached_softmax` キャッシュ・`CudaSoftmax::
    /// run_softmax_f32` を直接呼ぶ（融合プランを経由しない独立入口）。
    fn softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "softmax: CUDA 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）".into(),
            ));
        };

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("softmax: input not contiguous".into())
        })?;

        let softmax = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_softmax(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || softmax.run_softmax_f32(x_slice, rows, cols),
        )?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::log_softmax`] の CUDA 実装
    /// （イシュー #2155）。`Self::softmax` と同型の段取り（
    /// [`row_softmax_layout`] が非最終軸を `Ok(None)` として区別する
    /// 契約に従い、その場合はデフォルトの `Unsupported`〈`Var::
    /// log_softmax` がホスト参照実装
    /// `eval::log_softmax_along` へフォールバックする合図〉を返す）
    /// だが、`context_cache::cached_softmax`・`CudaSoftmax::
    /// run_log_softmax_f32`（`softmax.rs::CudaSoftmax::
    /// run_row_kernel_f32_raw` 共通 helper 経由）を呼ぶ点のみが異なる。
    /// 数値契約は `softmax.rs::CudaSoftmax::run_log_softmax_f32` doc・
    /// `kernels_softmax.rs::LOG_SOFTMAX_F32_ONEPASS`／
    /// `LOG_SOFTMAX_F32_TWOPASS` の doc コメント参照
    /// （REQ-2 統一複合判定。CPU 参照実装との bit 一致は主張しない）。
    fn log_softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "log_softmax: CUDA 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）"
                    .into(),
            ));
        };

        let x_owned = x.contiguous();
        let x_slice = x_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("log_softmax: input not contiguous".into())
        })?;

        let softmax = self.with_driver_call(&[], map_fused_kernel_init_error, || {
            let device = self.device_handle_raw()?;
            context_cache::cached_softmax(&device)
        })?;
        let out = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || softmax.run_log_softmax_f32(x_slice, rows, cols),
        )?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::log_softmax_backward`] の
    /// CUDA 実装（イシュー #1949）。`softmax` オーバーライドと同じ構成:
    /// [`row_softmax_layout`] が非最終軸を `Ok(None)` として区別する
    /// 契約に従い、その場合はデフォルトの `Unsupported`（`grad::vjp` の
    /// `Op::LogSoftmax` 分岐がホスト参照実装
    /// `grad::log_softmax_vjp_along` へフォールバックする合図）と同じ
    /// 挙動を返す。最終軸の場合は `context_cache::
    /// cached_log_softmax_backward`・`CudaLogSoftmaxBackward::
    /// run_log_softmax_backward_f32` を呼ぶ（融合プランを経由しない
    /// 独立入口。`softmax` と同型）。
    fn log_softmax_backward(
        &self,
        out: &Tensor<f32>,
        upstream: &Tensor<f32>,
        dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(out.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "log_softmax_backward: CUDA 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）"
                    .into(),
            ));
        };
        if out.shape() != upstream.shape() {
            return Err(BackendError::ShapeMismatch(
                fandhe_ai_tensor_core::ShapeError::ShapeMismatch {
                    lhs: out.shape().to_vec(),
                    rhs: upstream.shape().to_vec(),
                },
            ));
        }

        let out_owned = out.contiguous();
        let out_slice = out_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("log_softmax_backward: out not contiguous".into())
        })?;
        let upstream_owned = upstream.contiguous();
        let upstream_slice = upstream_owned.as_slice().ok_or_else(|| {
            BackendError::KernelLaunchFailed("log_softmax_backward: upstream not contiguous".into())
        })?;

        let log_softmax_backward =
            self.with_driver_call(&[], map_fused_kernel_init_error, || {
                let device = self.device_handle_raw()?;
                context_cache::cached_log_softmax_backward(&device)
            })?;
        let dx = self.with_driver_call(
            &[],
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || {
                log_softmax_backward.run_log_softmax_backward_f32(
                    out_slice,
                    upstream_slice,
                    rows,
                    cols,
                )
            },
        )?;
        Tensor::new(dx, out.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::release_cached_device_memory`] の CUDA 実装
    /// （イシュー #1020・REQ-14）。`gemm.rs`／`elementwise.rs`／`softmax.rs`
    /// が `context_cache::cached_allocator` 経由で共有する
    /// `(ordinal, 既定 stream)` 単位のサイズクラス別プールを即座に解放する。
    ///
    /// エラー文字列にはフェーズ識別子（`crate::pool::ReleasePhase`。
    /// "pre-free sync"／"handle release"／"post-free sync"／"driver trim"）
    /// を含める（新しい `BackendError` variant は追加しない設計判断。
    /// `docs/backend-cuda-pool-allocator-decision.md` 参照）。
    fn release_cached_device_memory(&self) -> Result<(), BackendError> {
        // イシュー #1349: プール解放は同期（`ctx.synchronize()`）を伴う
        // 明示的な同期点であり、CUDA Graph capture 中に呼ぶと capture
        // の前提（同一ストリーム上の driver 呼び出しのみで完結する
        // こと）を破る。driver に触れる前に拒否する
        // （`context_cache::begin_sync_point_call` と同じ判定）。
        if context_cache::is_capturing_on_current_thread(self.ordinal) {
            return Err(BackendError::Unsupported(
                "cuda graph capture: release_cached_device_memory is a host synchronization \
                 point and cannot be captured"
                    .to_string(),
            ));
        }
        // イシュー #3227（REQ-14）: readback 宛先の背景事前タッチプールは #3227 で既定経路になり
        // 最大 256 MiB の通常ホストメモリを保持しうる。ホスト側のみの操作（CUDA に触れない）で
        // 公開 API の追加でもないため、後続の driver 呼び出し（device handle 取得・
        // `release_cached`）の成否に関わらず先に解放する（失敗・poison 経路でも保持を残さない）。
        // capture 中の拒否だけは「何も実行しない」契約を保つため上で先に返す。
        let _ = crate::memory::release_readback_prefetch();
        // `device_handle_raw`（キャッシュミス時の `CudaDevice::new`）自体も
        // poison 検査・観測の対象に含める（codex-review P0 指摘・PR #1064
        // 追補・`ops.rs:147` 相当）。
        let device = self.with_driver_call(
            &[],
            |e| BackendError::CudaUnavailable(e.to_string()),
            || self.device_handle_raw(),
        )?;

        // `cached_allocator`／`release_cached`（pre/post-free の
        // `stream.synchronize()`・driver トリム）自体も poison 検査・観測
        // の対象に含める（codex-review P0 指摘・PR #1064 追補: これらは
        // 先行する非同期カーネルの sticky エラーを最初に観測しうる同期点
        // であり、`ReleaseCacheError` へ変換されるだけで poison 化されない
        // と、次の演算が Active のまま通ってしまう fail-open 経路になる）。
        // `release_cached` の戻り値型 `ReleaseCacheError` は `CudaError`
        // そのものではないため `with_driver_call` の一律インターフェース
        // には載せず、`begin_driver_call`／`observe_cuda_error_ref` を
        // 直接呼んで分類・poison 化のみを行い、`ReleaseCacheError` が
        // 運ぶフェーズ識別子はそのまま `BackendError` のメッセージへ残す
        // （`pool.rs::ReleaseCacheError` ドキュメンテーションコメント
        // 参照）。
        let token = context_cache::begin_driver_call(self.ordinal, &[])?;
        let allocator = match context_cache::observe_cuda_result(
            self.ordinal,
            &token,
            context_cache::cached_allocator(&device),
        ) {
            Ok(allocator) => allocator,
            Err(e) => return Err(BackendError::CudaUnavailable(e.to_string())),
        };
        match allocator.release_cached() {
            Ok(_freed_bytes) => Ok(()),
            Err(e) => {
                context_cache::observe_cuda_error_ref(self.ordinal, &token, &e.detail);
                Err(BackendError::DeviceAllocationFailed(format!(
                    "release_cached_device_memory: {e}"
                )))
            }
        }
    }

    /// [`fandhe_ai_tensor_core::BackendOps::device_memory_pool_stats`] の CUDA 実装。
    /// driver 不在等で `device_handle()` が失敗した場合は `None` を返す
    /// （`memory_ops` と同じ fail-safe 契約。統計取得の失敗で呼び出し元の
    /// エラー処理を複雑化させない）。
    fn device_memory_pool_stats(&self) -> Option<fandhe_ai_tensor_core::PoolStats> {
        let device = self.device_handle().ok()?;
        let allocator = context_cache::cached_allocator(&device).ok()?;
        Some(allocator.stats())
    }
}

/// 区間 `numel` の合計が `expected` と一致することを driver 接触前に検証する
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

fn sgd_step_device_impl(
    ops: &CudaBackendOps,
    param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    velocity: Option<&mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>>,
    config: &fandhe_ai_tensor_core::SgdStepConfig,
    segments: Option<&[fandhe_ai_tensor_core::SgdStepSegment]>,
) -> Result<(), BackendError> {
    if param.device() != Device::Cuda(ops.ordinal) || grad.device() != Device::Cuda(ops.ordinal) {
        return Err(BackendError::DeviceMismatch);
    }
    if param.shape() != grad.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: grad.shape().to_vec(),
        }));
    }
    if let Some(segs) = segments {
        check_grouped_segment_total(
            segs.iter().map(|s| s.numel),
            param.numel(),
            "sgd_step_device_grouped",
        )?;
    }
    let use_momentum = config.momentum != 0.0;
    if let Some(v) = &velocity {
        // デバイス不一致とテンソル shape 不一致を同一の
        // `ShapeMismatch` に丸めていた（Review 指摘）。
        // `BackendOps::sgd_step_device` の契約（`param`/`grad` と同じ
        // く、デバイス不一致は `DeviceMismatch` を返す）に velocity
        // も揃えるため、判定を分離する。
        if v.device() != Device::Cuda(ops.ordinal) {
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

    // イシュー #1013 設計文書 §9 item 7: `param`／`grad`／`velocity` は
    // 学習ループを跨いで生存するデバイス常駐バッファ（`docs/
    // device-resident-update-design.md` §3.2）であり、`invalidate` に
    // よる回復（poison → 新世代）を跨いで使い回されうる唯一の経路
    // （`gemm`／`elementwise` 等はホスト `Tensor` を都度アップロードし
    // 直すため世代を跨がない）。ハンドルを可変借用する前に、この
    // 時点の世代を収集しておく（`downcast_handle_mut` 後は `param`／
    // `velocity` を再度 `&` で読めないため）。
    let resource_generations: Vec<u64> = std::iter::once(param.generation())
        .chain(std::iter::once(grad.generation()))
        .chain(velocity.as_deref().map(|v| v.generation()))
        .collect();

    let sgd = ops.with_driver_call(&resource_generations, map_cuda_error, || {
        let device = ops.device_handle_raw()?;
        context_cache::cached_sgd(&device)
    })?;

    let grad_handle = grad
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    // `download`（`memory.rs::CudaMemory::download`）と同じ「空バッファ
    // は `storage: None`」契約のため、numel == 0 はカーネル起動前に
    // 早期 return する（`CudaSgd::run` 側の `numel == 0` early-return
    // では `grad_slice` を取り出す前に `param_slice` を要求してしまう
    // ため、ここで先に判定する）。
    let numel = param.numel();
    if numel == 0 {
        return Ok(());
    }
    let Some(grad_storage) = grad_handle.storage.as_ref() else {
        return Err(BackendError::DeviceAllocationFailed(
            "sgd_step_device: grad buffer has numel > 0 but no device allocation".into(),
        ));
    };
    // 配置非依存の読み取り専用引数へ変換する（イシュー #1352。
    // `crate::memory::CudaArg` ドキュメンテーションコメント参照。
    // `launch_builder` の前に名前付きローカルとして宣言する）。

    let velocity_arg = match velocity {
        Some(v) => {
            let handle = v
                .downcast_handle_mut::<CudaBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            let storage = handle.storage.as_mut().ok_or_else(|| {
                BackendError::DeviceAllocationFailed(
                    "sgd_step_device: velocity buffer has numel > 0 but no device allocation"
                        .into(),
                )
            })?;
            Some(storage)
        }
        None => None,
    };

    let param_handle = param
        .downcast_handle_mut::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(param_storage) = param_handle.storage.as_mut() else {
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
    let mut velocity_storage = velocity_arg;
    ops.with_driver_call(&resource_generations, map_cuda_error, || match segments {
        None => sgd.run(
            param_storage.as_arg_mut(),
            grad_storage.as_arg(),
            velocity_storage.as_deref_mut().map(|v| v.as_arg_mut()),
            &kernel_params,
        ),
        // param groups（イシュー #3837）: 区間ごとに既存カーネルを部分ビューへ起動する。
        // カーネル本体・FMA 順序は無変更のため、区間 s の結果は「config の lr／weight_decay
        // を区間値で上書きしたスカラー版を部分範囲へ適用した結果」と構造的に同一になる。
        Some(segs) => {
            let mut off = 0usize;
            for seg in segs {
                if seg.numel == 0 {
                    continue;
                }
                let end = off + seg.numel;
                let kp = crate::sgd::SgdKernelParams {
                    lr: seg.lr,
                    weight_decay: seg.weight_decay,
                    ..kernel_params
                };
                sgd.run(
                    param_storage.view_mut(off..end),
                    grad_storage.view(off..end),
                    velocity_storage
                        .as_deref_mut()
                        .map(|v| v.view_mut(off..end)),
                    &kp,
                )?;
                off = end;
            }
            Ok(())
        }
    })
}

fn adam_step_device_impl(
    ops: &CudaBackendOps,
    param: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    grad: &fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    m: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    v: &mut fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>,
    config: &fandhe_ai_tensor_core::AdamStepConfig,
    segments: Option<&[fandhe_ai_tensor_core::AdamStepSegment]>,
) -> Result<(), BackendError> {
    if param.device() != Device::Cuda(ops.ordinal)
        || grad.device() != Device::Cuda(ops.ordinal)
        || m.device() != Device::Cuda(ops.ordinal)
        || v.device() != Device::Cuda(ops.ordinal)
    {
        return Err(BackendError::DeviceMismatch);
    }
    if param.shape() != grad.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: grad.shape().to_vec(),
        }));
    }
    if param.shape() != m.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: m.shape().to_vec(),
        }));
    }
    if param.shape() != v.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: v.shape().to_vec(),
        }));
    }

    if let Some(segs) = segments {
        check_grouped_segment_total(
            segs.iter().map(|s| s.numel),
            param.numel(),
            "adam_step_device_grouped",
        )?;
    }
    // `#[non_exhaustive]` の `AdamStepKind` は将来 variant が増えうる
    // ため、driver 接触前に fail-closed で拒否する（`backend-cpu::
    // ops::adam_step_device` と同じ「どの要素も更新前」契約。
    // `.claude/rules/security.md` A08）。
    let use_coupled_wd = match config.kind {
        fandhe_ai_tensor_core::AdamStepKind::Coupled => config.weight_decay != 0.0,
        fandhe_ai_tensor_core::AdamStepKind::Decoupled => false,
        _ => {
            return Err(BackendError::Unsupported(
                "adam_step_device: unknown AdamStepKind variant".into(),
            ));
        }
    };
    let decoupled = matches!(config.kind, fandhe_ai_tensor_core::AdamStepKind::Decoupled);

    // `sgd_step_device` と同じ理由（イシュー #1013 設計文書 §9
    // item 7）: `param`／`grad`／`m`／`v` は学習ループを跨いで生存する
    // デバイス常駐バッファであり、ハンドルを可変借用する前にこの
    // 時点の世代を収集しておく。
    let resource_generations: Vec<u64> = vec![
        param.generation(),
        grad.generation(),
        m.generation(),
        v.generation(),
    ];

    let adam = ops.with_driver_call(&resource_generations, map_cuda_error, || {
        let device = ops.device_handle_raw()?;
        context_cache::cached_adam(&device)
    })?;

    let grad_handle = grad
        .downcast_handle::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    // `sgd_step_device` と同じ「空バッファは storage: None」契約の
    // ため、numel == 0 はカーネル起動前に早期 return する。
    let numel = param.numel();
    if numel == 0 {
        return Ok(());
    }
    let Some(grad_storage) = grad_handle.storage.as_ref() else {
        return Err(BackendError::DeviceAllocationFailed(
            "adam_step_device: grad buffer has numel > 0 but no device allocation".into(),
        ));
    };

    let m_handle = m
        .downcast_handle_mut::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(m_storage) = m_handle.storage.as_mut() else {
        return Err(BackendError::DeviceAllocationFailed(
            "adam_step_device: m buffer has numel > 0 but no device allocation".into(),
        ));
    };

    let v_handle = v
        .downcast_handle_mut::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(v_storage) = v_handle.storage.as_mut() else {
        return Err(BackendError::DeviceAllocationFailed(
            "adam_step_device: v buffer has numel > 0 but no device allocation".into(),
        ));
    };

    let param_handle = param
        .downcast_handle_mut::<CudaBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let Some(param_storage) = param_handle.storage.as_mut() else {
        return Err(BackendError::DeviceAllocationFailed(
            "adam_step_device: param buffer has numel > 0 but no device allocation".into(),
        ));
    };

    let kernel_params = crate::adam::AdamKernelParams {
        beta1: config.beta1,
        beta2: config.beta2,
        eps: config.eps,
        weight_decay: config.weight_decay,
        decay_factor: config.decay_factor,
        step_size: config.step_size,
        bias_correction2_sqrt: config.bias_correction2_sqrt,
        decoupled,
        use_coupled_wd,
    };
    ops.with_driver_call(&resource_generations, map_cuda_error, || match segments {
        None => adam.run(
            param_storage.as_arg_mut(),
            grad_storage.as_arg(),
            m_storage.as_arg_mut(),
            v_storage.as_arg_mut(),
            &kernel_params,
        ),
        // param groups（イシュー #3837）: 区間ごとに既存 `adam_step_f32` を部分ビューへ起動する
        // （`sgd_step_device_impl` の grouped 分岐と同方針。coupled の weight decay 有無は
        // 区間の値で再判定する）。
        Some(segs) => {
            let mut off = 0usize;
            for seg in segs {
                if seg.numel == 0 {
                    continue;
                }
                let end = off + seg.numel;
                let kp = crate::adam::AdamKernelParams {
                    step_size: seg.step_size,
                    weight_decay: seg.weight_decay,
                    decay_factor: seg.decay_factor,
                    use_coupled_wd: !decoupled && seg.weight_decay != 0.0,
                    ..kernel_params
                };
                adam.run(
                    param_storage.view_mut(off..end),
                    grad_storage.view(off..end),
                    m_storage.view_mut(off..end),
                    v_storage.view_mut(off..end),
                    &kp,
                )?;
                off = end;
            }
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CudaBackendOps::argmax`／`argmin`（イシュー #1948）が範囲外
    /// `dim` を driver 初期化前（`reduce_out_shape` は `arg_reduce_
    /// dispatch` の driver 取得より前に走る）に `ShapeMismatch` として
    /// fail-closed に拒否することを確認する（CUDA 実機がない CI でも
    /// 実行可能）。
    #[test]
    fn argmax_and_argmin_reject_out_of_range_dim_without_touching_driver() {
        let ops = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();

        assert!(matches!(
            ops.argmax(&a, Some(5)),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ops.argmin(&a, Some(5)),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// `CudaBackendOps::argmax`／`argmin`（イシュー #1948）の環境適応
    /// スモークテスト: CUDA 実機がない CI では driver 初期化失敗
    /// （`CudaUnavailable`）を許容し、実機がある環境では期待どおりの
    /// 添字を返す（`Unsupported` が返らないこと自体が実装済みの証跡。
    /// `rmsnorm_parity.rs` 等の env-adaptive スモークテストと同型）。
    #[test]
    fn argmax_and_argmin_smoke_returns_expected_index_or_cuda_unavailable() {
        let ops = CudaBackendOps::new(0);
        // タイなし・NaN なしの単純な入力（値 [1,3,3,2] の argmax=1,
        // argmin=0）。
        let a = Tensor::new(vec![1.0f32, 3.0, 3.0, 2.0], &[4]).unwrap();

        match ops.argmax(&a, None) {
            Ok(out) => {
                assert_eq!(out.contiguous().as_slice().unwrap(), &[1i32]);
            }
            Err(BackendError::CudaUnavailable(_)) => {
                // CUDA/NVRTC 非搭載環境（通常 CI）。
            }
            Err(other) => panic!("argmax は Unsupported を返してはならない: {other:?}"),
        }

        match ops.argmin(&a, None) {
            Ok(out) => {
                assert_eq!(out.contiguous().as_slice().unwrap(), &[0i32]);
            }
            Err(BackendError::CudaUnavailable(_)) => {}
            Err(other) => panic!("argmin は Unsupported を返してはならない: {other:?}"),
        }
    }

    /// [`map_fused_kernel_init_error`]: `DriverUnavailable`／
    /// `NvrtcUnavailable` は環境不在として `BackendError::CudaUnavailable`
    /// へ変換される（env-adaptive スモークテストの早期 return 判定と
    /// 揃う）。RMSNorm／softmax 両経路で共用する（イシュー #594）。
    #[test]
    fn map_fused_kernel_init_error_treats_known_unavailable_variants_as_cuda_unavailable() {
        assert!(matches!(
            map_fused_kernel_init_error(CudaError::DriverUnavailable {
                detail: "no libcuda".into()
            }),
            BackendError::CudaUnavailable(msg) if msg.contains("no libcuda")
        ));
        assert!(matches!(
            map_fused_kernel_init_error(CudaError::NvrtcUnavailable {
                detail: "no libnvrtc".into()
            }),
            BackendError::CudaUnavailable(msg) if msg.contains("no libnvrtc")
        ));
    }

    /// [`map_fused_kernel_init_error`]: 環境不在以外の失敗（NVRTC
    /// コンパイルエラー・デバイス属性負値検出等）は
    /// `BackendError::KernelLaunchFailed` として実装回帰を検出できる状態を
    /// 保つ（`CudaUnavailable` に丸めて env-adaptive テストの早期 return
    /// に握りつぶされるのを防ぐ。codex-review 指摘・PR #706 レビュー）。
    #[test]
    fn map_fused_kernel_init_error_treats_other_variants_as_kernel_launch_failed() {
        let err = map_fused_kernel_init_error(CudaError::InvalidKernelDescriptor {
            detail: "negative SM count".into(),
        });
        assert!(matches!(
            err,
            BackendError::KernelLaunchFailed(msg) if msg.contains("negative SM count")
        ));
    }

    /// [`map_reduce_error`]: `arg_reduce.rs` 専用の
    /// `CudaError::ArgReduceSizeLimitExceeded`（カーネル引数 `int` 上限
    /// 超過。`arg_reduce.rs::validate_i32_bound` が返す）は
    /// `BackendError::Unsupported` へ写像され、`argext_with_fallback`
    /// のホストフォールバックへ委ねられることを固定する（PR #2005
    /// Cursor Bugbot 指摘の回帰テスト。巨大バッファは確保せず形状
    /// メタデータのみで検証する）。共用する `InvalidReduceShape`
    /// （真の形状不正）は従来どおり `ShapeMismatch` へ写像される。
    #[test]
    fn map_reduce_error_treats_arg_reduce_size_limit_as_unsupported() {
        assert!(matches!(
            map_reduce_error(CudaError::ArgReduceSizeLimitExceeded {
                detail: "numel=3000000000".into()
            }),
            BackendError::Unsupported(msg) if msg.contains("numel=3000000000")
        ));
        assert!(matches!(
            map_reduce_error(CudaError::InvalidReduceShape {
                detail: "outer * axis_len * inner overflow".into()
            }),
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`map_interpolate_error`]: `run_nearest_f32` が
    /// `gather_scatter.rs::{shape_to_i32, row_major_strides_i32}` から
    /// 受け取る `CudaError::InvalidGatherScatterShape`（dim／stride が
    /// `i32::MAX` を超える場合）も `InvalidInterpolateShape` と同じ
    /// `BackendError::ShapeMismatch(ElementCountOverflow)` へ変換される
    /// ことを固定する（イシュー #1834 Cursor Bugbot 指摘の回帰テスト。
    /// 是正前はこの分岐が無く汎用 `map_cuda_error` 経由で
    /// `KernelLaunchFailed` になり、呼び出し元の shape overflow
    /// ハンドリングから漏れていた）。
    #[test]
    fn map_interpolate_error_treats_gather_scatter_shape_overflow_as_shape_mismatch() {
        let err = map_interpolate_error(CudaError::InvalidGatherScatterShape {
            detail: "row_major_strides_i32: stride overflow".into(),
        });
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`checked_shape_numel`]: PR #1795 codex-review 指摘の再現・是正
    /// 確認（イシュー #1777）。`shape=[0, 2, usize::MAX]` を
    /// `transpose(0, 2)` すると `[usize::MAX, 2, 0]` になり、最終的な
    /// 要素数は 0 だが中間積 `usize::MAX * 2` が `usize` の範囲を超える。
    /// `.iter().product()`（`Tensor::numel()` の実装）は無検査のため
    /// `overflow-checks` 有効ビルドで panic しうるが、`checked_mul` の
    /// 畳み込みである本関数は panic せず型付きエラーを返す。
    #[test]
    fn checked_shape_numel_rejects_intermediate_overflow_even_when_final_product_is_zero() {
        let shape = [usize::MAX, 2, 0];
        // 素朴な `.iter().product::<usize>()` は途中で overflow する
        // （このテスト自体は `overflow-checks` の有無に関わらず観測用途
        // でしか使わず、`checked_shape_numel` の型付きエラー化が本旨）。
        let err = checked_shape_numel(&shape).expect_err("intermediate overflow must be rejected");
        assert!(matches!(err, ShapeError::ElementCountOverflow));
    }

    /// [`checked_shape_numel`]: 通常形状は要素数積をそのまま返す。
    #[test]
    fn checked_shape_numel_accepts_ordinary_shape() {
        assert_eq!(checked_shape_numel(&[2, 3, 4]).expect("no overflow"), 24);
    }

    /// [`CudaBackendOps::gather`] の回帰テスト（PR #1795 Cursor Bugbot
    /// 指摘の是正確認・イシュー #1777）。`gather_out_shape` は `dim` 軸を
    /// 等値検査から除外するため、`input.shape()` が `dim` 軸に巨大な値
    /// （`usize::MAX`）を持ちつつ非 `dim` 軸のどこかが `0` という有効な
    /// 形状（`transpose` で構築。`Tensor::new` へ直接 `[usize::MAX, 2,
    /// 0]` を渡すと構築自体がオーバーフロー検査で拒否されるため、
    /// `[0, 2, usize::MAX]` として構築してから軸を入れ替えて再現する
    /// ——`backend-cpu::gather_scatter` の同型回帰テストと同じ手法）を、
    /// `index`（＝`out_shape`）側は `dim` 軸を小さい値に選んで構築できる
    /// （`out_shape` 自体は病的でない）。この入力に対し `CudaBackendOps
    /// ::gather` は空出力を早期リターンし、`input.shape()` へ
    /// `checked_shape_numel`／`.contiguous()` を適用しない（適用すると
    /// 中間積オーバーフローで誤って `Err` を返すか、`overflow-checks`
    /// 有効ビルドで `Tensor::numel()` が panic しうる）。早期リターンは
    /// 実デバイスへ触れる前（`with_driver_call` 呼び出し前）に完了する
    /// ため、GPU 非依存の通常テストとして Linux CI でも実行できる。
    #[test]
    fn gather_returns_empty_for_dim_axis_large_input_with_zero_sized_other_axis() {
        let input_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = input_base.transpose(0, 2).unwrap();
        assert_eq!(input.shape(), &[usize::MAX, 2, 0]);

        // `index`（`out_shape`）は `dim`（=0）軸を小さい値に選べるため
        // 病的にならない: `gather_out_shape` は非 `dim` 軸（1・2）の
        // 等値のみを課し、`dim` 軸（0）は index 側で自由に選べる契約
        // （`ops_shape.rs::gather_out_shape` doc）。
        let index = Tensor::<i32>::new(Vec::new(), &[3usize, 2usize, 0usize]).unwrap();

        let ops = CudaBackendOps::new(0);
        let out = ops
            .gather(&input, 0, &index)
            .expect("empty gather must succeed");
        assert_eq!(out.shape(), &[3, 2, 0]);
        assert_eq!(out.numel(), 0);
    }

    /// [`CudaBackendOps::one_hot`] の GPU 非依存回帰テスト（**非微分
    /// 演算**。イシュー #1755）。空 index（`numel==0`）は `out_shape`
    /// が末尾軸に `0` を含むため実デバイスへ触れる前
    /// （`with_driver_call` 呼び出し前）に空出力を早期リターンする
    /// （`gather` の空出力早期リターンと同じ理由・同じ検証構成）。
    #[test]
    fn one_hot_returns_empty_for_empty_index() {
        let index = Tensor::<i32>::new(Vec::new(), &[0usize]).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops.one_hot(&index, 3).expect("empty one_hot must succeed");
        assert_eq!(out.shape(), &[0, 3]);
        assert_eq!(out.numel(), 0);
    }

    /// [`CudaBackendOps::one_hot`] の GPU 非依存回帰テスト: 範囲外
    /// クラス id（`num_classes` 以上）はホスト側の全走査検査
    /// （`with_driver_call` 呼び出し前）で `BackendError::ShapeMismatch
    /// (IndexOutOfRange)` として拒否され、実デバイスへ触れない。
    #[test]
    fn one_hot_rejects_out_of_range_index_without_touching_device() {
        let index = Tensor::<i32>::new(vec![0, 3], &[2]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.one_hot(&index, 3).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::IndexOutOfRange {
                dim: 1,
                index: 3,
                dim_size: 3,
            })
        ));
    }

    /// [`CudaBackendOps::cumsum`]／[`cumprod`] の GPU 非依存回帰テスト
    /// （イシュー #1740）: `dim` が rank 範囲外なら `reduce_out_shape`
    /// が `with_driver_call` 呼び出し前に拒否し、実デバイスへ触れない。
    #[test]
    fn cumsum_rejects_out_of_range_dim_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.cumsum(&x, 1).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    #[test]
    fn cumprod_rejects_out_of_range_dim_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.cumprod(&x, 1).unwrap_err();
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    /// `shape` がいずれかの軸に `0` を含む場合、`run_scan` は
    /// `with_driver_call` 呼び出し前に空テンソルを早期リターンする
    /// （`gather`／`one_hot` の空出力早期リターンと同じ理由・同じ
    /// 検証構成。GPU 非依存の通常テストとして Linux CI でも実行
    /// できる）。
    #[test]
    fn cumsum_returns_empty_for_zero_sized_shape_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[3usize, 0usize, 2usize]).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops.cumsum(&x, 0).expect("empty cumsum must succeed");
        assert_eq!(out.shape(), &[3, 0, 2]);
        assert_eq!(out.numel(), 0);
    }

    /// 分解系エラー写像（イシュー #3136）: 入力起因は `InvalidArgument`、
    /// status 契約外は成功扱いにせず `KernelLaunchFailed`。
    #[test]
    fn map_linalg_factor_error_classifies_status_failures() {
        let e = map_linalg_factor_error(
            "linalg_cholesky",
            CudaError::LinalgInvalidArgument { detail: "x".into() },
        );
        assert!(matches!(e, BackendError::InvalidArgument(ref m) if m.contains("linalg_cholesky")));
        let e = map_linalg_factor_error(
            "linalg_eigh",
            CudaError::InvalidElementwiseShape { detail: "x".into() },
        );
        assert!(matches!(e, BackendError::InvalidArgument(_)));
        let e = map_linalg_factor_error(
            "linalg_qr",
            CudaError::LinalgKernelStatusInvalid { detail: "x".into() },
        );
        assert!(matches!(e, BackendError::KernelLaunchFailed(_)));
    }

    #[test]
    fn cumprod_returns_empty_for_zero_sized_shape_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[3usize, 0usize, 2usize]).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops.cumprod(&x, 2).expect("empty cumprod must succeed");
        assert_eq!(out.shape(), &[3, 0, 2]);
        assert_eq!(out.numel(), 0);
    }

    /// [`CudaBackendOps::im2col`] の回帰テスト（イシュー #1766）。
    /// `input.shape()` の rank が 4 でなければ `im2col_out_shape` が
    /// `with_driver_call` 呼び出し前に拒否し、実デバイスへ触れない
    /// （`cumsum_rejects_out_of_range_dim_without_touching_device` と
    /// 同型）。
    #[test]
    fn im2col_rejects_rank_mismatch_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.im2col(&x, &params).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch { .. })
        ));
    }

    /// `input` の batch 軸が `0` の場合、`im2col` は空出力を
    /// `with_driver_call` 呼び出し前に早期リターンする（`cumsum_
    /// returns_empty_for_zero_sized_shape_without_touching_device` と
    /// 同じ理由・同じ検証構成）。
    #[test]
    fn im2col_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops.im2col(&x, &params).expect("empty im2col must succeed");
        assert_eq!(out.shape(), &[0, 1, 4, 9]);
        assert_eq!(out.numel(), 0);
    }

    /// [`CudaBackendOps::col2im`] の回帰テスト（イシュー #1766）。
    /// `d_col.shape()` が `input_shape`／`params` から導出した期待
    /// 形状と不一致なら `with_driver_call` 呼び出し前に
    /// `ShapeMismatch` を返す（`backend-cpu::ops::CpuBackendOps::
    /// col2im` の同型テストと対称）。
    #[test]
    fn col2im_rejects_d_col_shape_mismatch_without_touching_device() {
        let d_col = Tensor::<f32>::new(vec![1.0f32], &[1, 1, 1, 1]).unwrap();
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.col2im(&d_col, &[1, 1, 4, 4], &params).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ShapeMismatch { .. })
        ));
    }

    /// `input_shape` がいずれかの軸に `0` を含む場合、`col2im` は
    /// `with_driver_call` 呼び出し前に空出力を早期リターンする
    /// （`d_col` を読まない。`im2col_returns_empty_for_zero_batch_
    /// without_touching_device` と対称）。
    #[test]
    fn col2im_returns_empty_for_zero_batch_without_touching_device() {
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let input_shape = [0usize, 1, 4, 4];
        let expected_col_shape = im2col_out_shape(&input_shape, &params).unwrap();
        let d_col = Tensor::<f32>::new(Vec::new(), &expected_col_shape).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops
            .col2im(&d_col, &input_shape, &params)
            .expect("empty col2im must succeed");
        assert_eq!(out.shape(), &input_shape);
        assert_eq!(out.numel(), 0);
    }

    /// イシュー #1767: `Var::conv1d` が reshape する 1d 形状
    /// （`[N, Cin, 1, L]`・`kernel=[1, k]`）でも batch 軸が `0` なら
    /// `im2col` は `with_driver_call` 呼び出し前に空出力を早期リターン
    /// する（`im2col_returns_empty_for_zero_batch_without_touching_
    /// device` の 1d 版）。
    #[test]
    fn im2col_returns_empty_for_zero_batch_1d_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 1, 4]).unwrap();
        let params = Conv2dParams::new([1, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops.im2col(&x, &params).expect("empty im2col must succeed");
        // out_shape = [N, groups, Cin_g*kh*kw, Hout*Wout] = [0, 1, 1*1*2, 1*3].
        assert_eq!(out.shape(), &[0, 1, 2, 3]);
        assert_eq!(out.numel(), 0);
    }

    /// イシュー #1767: 1d 形状で `input_shape` の batch 軸が `0` なら
    /// `col2im` は `with_driver_call` 呼び出し前に空出力を早期リターン
    /// する（`col2im_returns_empty_for_zero_batch_without_touching_
    /// device` の 1d 版）。
    #[test]
    fn col2im_returns_empty_for_zero_batch_1d_without_touching_device() {
        let params = Conv2dParams::new([1, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let input_shape = [0usize, 1, 1, 4];
        let expected_col_shape = im2col_out_shape(&input_shape, &params).unwrap();
        let d_col = Tensor::<f32>::new(Vec::new(), &expected_col_shape).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops
            .col2im(&d_col, &input_shape, &params)
            .expect("empty col2im must succeed");
        assert_eq!(out.shape(), &input_shape);
        assert_eq!(out.numel(), 0);
    }

    // --- pooling（max_pool2d／avg_pool2d／adaptive_avg_pool2d）の
    // `BackendOps` 配線確認（イシュー #1729・追従イシュー。#1607 ツリー）。
    // 親 #1729 が本体カーネル（`crate::pooling::CudaPooling`）を実装
    // 済みだったが `ops.rs` への override 配線が漏れており本番経路が
    // 既定の `Unsupported`（ホストフォールバック）に落ちてカーネルが
    // デッドコードになっていた事実を回帰させる。`input.shape()` の
    // rank 不一致・batch 軸 0 の早期リターンは `im2col` と同じ理由で
    // 実機非依存に検証できる（`#[ignore]` 不要）。実機〈DGX Spark
    // GB10〉でのカーネル実行自体（数値一致）は未実測のまま申し送る。 ---

    #[test]
    fn max_pool2d_rejects_rank_mismatch_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.max_pool2d(&x, &params).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch { .. })
        ));
    }

    #[test]
    fn max_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
        let (values, indices) = ops
            .max_pool2d(&x, &params)
            .expect("empty max_pool2d must succeed");
        assert_eq!(values.shape(), &[0, 1, 2, 2]);
        assert_eq!(indices.shape(), &[0, 1, 2, 2]);
        assert_eq!(values.numel(), 0);
    }

    /// 空バッチ（`N=0`）でも `H·W`（本テストでは `W` 単独）が
    /// `i32::MAX` を超えていれば、出力が空だからといって索引範囲
    /// 検査（`pooling::check_max_index_range`）をすり抜けてはならない
    /// （CPU・tape 経路と同型の契約是正・イシュー #2297）。`out_shape`
    /// の積は `N=0` のため `0` になり `pool2d_out_shape` の
    /// `checked_numel_for` では検出できない契約違反を、`input` の
    /// `H`／`W` を直接見る検査が拾うことを確認する。データは空
    /// バッチのため確保しない（device 非接触）。
    #[test]
    fn max_pool2d_rejects_index_range_overflow_on_empty_batch_without_touching_device() {
        let w = i32::MAX as usize + 1;
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 1, w]).unwrap();
        let params = Pool2dParams::new([1, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.max_pool2d(&x, &params).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::IndexRangeOverflow { .. })
        ));
    }

    /// codex-review 指摘（PR #1888・スレッド `crates/backend-cuda/src/
    /// ops.rs:4758`）の再現固定: `input=[1,1,4,4]`（値 0〜15）・
    /// `kernel=[2,2]`・`stride=[3,3]`・`padding=[0,0]`・
    /// `dilation=[2,2]` は `pool2d_out_shape` 上は `[1,1,1,1]` を返す
    /// ため（CPU 参照実装は該当ウィンドウ `{0,2}×{0,2}` の平均
    /// `(0+2+8+10)/4=5.0` を返す）、CUDA カーネルが `dilation` を
    /// 無視して誤った値（`stride` 前提の `{0,3}×{0,3}` 相当の
    /// `(0+3+12+15)/4=7.5` 等）を返すのではなく `Unsupported` を
    /// device 非接触のまま返すことを固定する。
    #[test]
    fn avg_pool2d_rejects_non_unit_dilation_without_touching_device() {
        let x = Tensor::<f32>::new((0..16).map(|v| v as f32).collect(), &[1, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], Some([3, 3]), [0, 0], [2, 2]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.avg_pool2d(&x, &params, true).unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "dilation != [1, 1] は Unsupported を返すべき: {err:?}"
        );
    }

    #[test]
    fn avg_pool2d_rejects_rank_mismatch_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.avg_pool2d(&x, &params, true).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch { .. })
        ));
    }

    #[test]
    fn avg_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let params = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops
            .avg_pool2d(&x, &params, true)
            .expect("empty avg_pool2d must succeed");
        assert_eq!(out.shape(), &[0, 1, 2, 2]);
        assert_eq!(out.numel(), 0);
    }

    #[test]
    fn adaptive_avg_pool2d_rejects_rank_mismatch_without_touching_device() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops.adaptive_avg_pool2d(&x, [2, 2]).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::RankMismatch { .. })
        ));
    }

    #[test]
    fn adaptive_avg_pool2d_returns_empty_for_zero_batch_without_touching_device() {
        let x = Tensor::<f32>::new(Vec::new(), &[0, 1, 4, 4]).unwrap();
        let ops = CudaBackendOps::new(0);
        let out = ops
            .adaptive_avg_pool2d(&x, [2, 2])
            .expect("empty adaptive_avg_pool2d must succeed");
        assert_eq!(out.shape(), &[0, 1, 2, 2]);
        assert_eq!(out.numel(), 0);
    }

    // --- pooling（max_pool2d／avg_pool2d／adaptive_avg_pool2d）の
    // `.contiguous()` 呼び出し前の確保前検査（codex-review 指摘・
    // PR #1888。`backend-metal::ops::tests` の同型テストと対称）。
    // `checked_shape_numel` 単体は要素数積が `usize` の範囲に収まる
    // かしか見ず `Vec` の `isize::MAX` バイト上限を検査しないため、
    // 出力 shape を小さく保ったまま入力側だけを巨大にする必要が
    // ある。pooling は出力 N／C が入力 N／C の素通しのため、N 軸を
    // 巨大化すると出力側の `checked_numel_for`（`pool2d_out_shape`／
    // `adaptive_pool2d_out_shape` 内）が先に overflow を検出して
    // しまい `checked_bytes_for` 自体が不到達になる。そこで **H 軸**
    // （N／C=1 のまま）を `broadcast_to` で巨大化し、max／avg は
    // `kernel=stride=H_in` で `hout=1` へ縮約する（adaptive は
    // `output_size` が入力 H に依存しないためそのまま `[2, 2]` で
    // 足りる）ことで出力 shape を小さく保つ。`with_driver_call`
    // 呼び出し前に完了するため GPU 非依存の通常テストとして Linux
    // CI でも実行できる。**`max_pool2d` のみ他 2 関数と異なる fixture**
    // を使う（イシュー #2297。`pooling::check_max_index_range` が
    // `pool2d_out_shape` の直後・確保前検査より前に効くようになった
    // ため、`H_in=2^61` のままだと `H*W=2^61*4=2^63 <= usize::MAX` で
    // `checked_mul` 自体は overflow せず `IndexRangeOverflow` に
    // なってしまい、本来検出したい `checked_bytes_for` の確保前検査
    // （`ElementCountOverflow`）へ到達しない。そこで N・C 軸を
    // `1<<16` ずつに広げつつ H 軸は `1<<30`（`H*W=2^30 <= i32::MAX`
    // で索引域検査は通過）に抑え、入力側の総バイト数
    // （`numel=2^62`・`bytes=2^64` で `usize` overflow）だけを
    // 溢れさせる。出力 shape は `[2^16, 2^16, 1, 1]`（`numel=2^32`）
    // で `pool2d_out_shape` 自体は overflow しない。 ---

    #[test]
    fn max_pool2d_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32], &[1usize, 1, 1, 1]).unwrap();
        let huge = base
            .broadcast_to(&[1usize << 16, 1usize << 16, 1usize << 30, 1])
            .unwrap();
        let params = Pool2dParams::new([1usize << 30, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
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
        let huge = base.broadcast_to(&[1, 1, 1usize << 61, 4]).unwrap();
        let params = Pool2dParams::new([1usize << 61, 1], None, [0, 0], [1, 1]).unwrap();
        let ops = CudaBackendOps::new(0);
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
        let huge = base.broadcast_to(&[1, 1, 1usize << 61, 4]).unwrap();
        let ops = CudaBackendOps::new(0);
        let err = ops
            .adaptive_avg_pool2d(&huge, [2, 2])
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`CudaBackendOps::unique`] の回帰テスト（PR #1828 codex-review
    /// P1 是正確認・イシュー #1734）。`gather_returns_empty_for_dim_
    /// axis_large_input_with_zero_sized_other_axis` と同じ `[0, 2,
    /// usize::MAX]` → `transpose(0, 2)` → `[usize::MAX, 2, 0]` の再現
    /// 手法で、`unique` が `x.contiguous()`（内部で `numel()` を使う）
    /// を呼ぶ前に `checked_shape_numel` で拒否し、`overflow-checks`
    /// 有効ビルドでも panic せず型付きエラーを返すことを確認する。
    /// チェックは `with_driver_call` 呼び出し前に完了するため、GPU
    /// 非依存の通常テストとして Linux CI でも実行できる。
    #[test]
    fn unique_rejects_transposed_shape_with_overflowing_intermediate_product() {
        let input_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = input_base.transpose(0, 2).unwrap();
        assert_eq!(input.shape(), &[usize::MAX, 2, 0]);

        let ops = CudaBackendOps::new(0);
        let err = ops.unique(&input).expect_err("overflow must be rejected");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`CudaBackendOps::sort`] の回帰テスト（イシュー #1741）。
    /// `unique_rejects_transposed_shape_with_overflowing_intermediate_
    /// product` と同じ `[0, 2, usize::MAX]` → `transpose(0, 2)` →
    /// `[usize::MAX, 2, 0]` の再現手法で、CPU 参照実装（`backend-cpu::
    /// sort_topk::sort`）と同じ variant（`out_shape` に `0` を含むため
    /// `Tensor::new(Vec::new(), &out_shape)` 自身が内部の
    /// `checked_numel` で overflow を検出し `ShapeMismatch
    /// (ElementCountOverflow)` を返す——空出力早期リターンの経路でも
    /// driver に触れず・`overflow-checks` 有効ビルドでも panic しない
    /// ことを確認する。実装計画 §2.4「8」の variant 等価性ゲート）。
    #[test]
    fn sort_rejects_transposed_shape_with_overflowing_intermediate_product() {
        let input_base = Tensor::<f32>::new(Vec::new(), &[0usize, 2usize, usize::MAX]).unwrap();
        let input = input_base.transpose(0, 2).unwrap();
        assert_eq!(input.shape(), &[usize::MAX, 2, 0]);

        let ops = CudaBackendOps::new(0);
        let err = BackendOps::sort(&ops, &input, 0, false).expect_err("overflow must be rejected");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// [`CudaBackendOps::sort`]／[`CudaBackendOps::topk`] が `dim` 範囲外・
    /// `k` 超過を driver に触れず `ShapeMismatch` で拒否することを確認
    /// する（イシュー #1741。`sort_out_shape`／`topk_out_shape` の
    /// 再検査が `with_driver_call` 到達前に完結する契約）。
    #[test]
    fn sort_and_topk_reject_out_of_range_dim_and_k_without_driver_call() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
        let ops = CudaBackendOps::new(0);

        let err = BackendOps::sort(&ops, &x, 5, false).expect_err("dim out of range");
        assert!(matches!(err, BackendError::ShapeMismatch(_)));

        let err = BackendOps::topk(&ops, &x, 5, 2, true).expect_err("dim out of range");
        assert!(matches!(err, BackendError::ShapeMismatch(_)));

        let err = BackendOps::topk(&ops, &x, 1, 99, true).expect_err("k exceeds dim size");
        assert!(matches!(err, BackendError::ShapeMismatch(_)));
    }

    /// 空出力（`topk(k=0)`）が GPU 起動なしで早期リターンすることを
    /// 確認する（イシュー #1741。`ops.rs::CudaBackendOps::topk` の
    /// `out_shape.contains(&0)` 早期リターン経路。driver 不在環境でも
    /// green のはず）。
    #[test]
    fn topk_k_zero_returns_empty_without_driver_call() {
        let x = Tensor::<f32>::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
        let ops = CudaBackendOps::new(0);
        let (values, index) = BackendOps::topk(&ops, &x, 1, 0, true).expect("k=0 is valid");
        assert_eq!(values.shape(), &[1, 0]);
        assert_eq!(index.shape(), &[1, 0]);
    }

    /// Cursor Bugbot 指摘（イシュー #1834・PR レビュー）の回帰テスト。
    /// `[1]` を `broadcast_to([1usize << 63])` した巨大な非 contiguous
    /// view を小さい `size=[3]` へ縮小する `interpolate` は、
    /// `interpolate_out_shape` が検査する**出力**側のバイトサイズは
    /// 小さいため通過するが、`.contiguous()`（内部で無検査の
    /// `Vec::with_capacity(numel)` を呼ぶ）が**入力**側の巨大な要素数
    /// （`f32` 換算で `isize::MAX` バイトを超える）で capacity
    /// overflow panic しうる（是正前）。`checked_bytes_for::<f32>` による
    /// `.contiguous()` 呼び出し前の確保前検査（本テストの直前に定義
    /// した `interpolate` 実装参照）は `with_driver_call` 呼び出し前に
    /// 完了するため、GPU 非依存の通常テストとして Linux CI でも
    /// 実行できる。
    #[test]
    fn interpolate_rejects_huge_broadcast_view_input_without_panicking() {
        let base = Tensor::<f32>::new(vec![0.0f32], &[1usize]).unwrap();
        let huge = base.broadcast_to(&[1usize << 63]).unwrap();
        assert_eq!(huge.shape(), &[1usize << 63]);

        let ops = CudaBackendOps::new(0);
        let err = ops
            .interpolate(&huge, &[3], InterpolateMode::Nearest)
            .expect_err("huge broadcast view の実体化は確保前に拒否されるはず");
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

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
        // `[1]` は `[n]` へブロードキャスト可能だが厳密一致ではないため
        // フォールバック（CPU 実装と同じ分岐条件）。
        assert_eq!(
            gemm_bias_act_route(Some(&[1]), 8),
            GemmBiasActRoute::ComposedFallback
        );
        // `[1, n]` も同様（2 次元形状は `[n]` と厳密一致しない）。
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

    /// 環境適応（CUDA 非搭載環境でも実行可能。実機なら本体まで検証）:
    /// `gemm_bias_act`（`bias.shape() == [n]`）が実際に融合カーネル
    /// （`gemm::CudaGemm::run_tiled_bias_act_f32`）へ到達し、
    /// `fandhe_ai_tensor_core::backend_ops::BackendOps::gemm_bias_act` のデフォルト
    /// 実装（非融合 3 段合成）を経由していないことを、
    /// [`crate::gemm::BIAS_ACT_FUSED_LAUNCH_COUNT`] の増加で検証する
    /// （実装計画 3.3 節「フォールバックを経由しないことのテスト機構」）。
    /// CUDA 非搭載環境では `BackendError::CudaUnavailable` を確認して
    /// 早期 return する（`tests/backend_ops_real_device.rs` と同じ
    /// 分岐パターン）。
    ///
    /// カウンタはスレッドローカル（`gemm.rs::BIAS_ACT_FUSED_LAUNCH_COUNT`
    /// のドキュメンテーションコメント参照。codex-review 指摘・PR #688）
    /// のため、`cargo test` の既定並列実行下で他スレッドの別テストが
    /// 同じ融合カーネルを起動しても `before`/`after` の差分には混入しない
    /// （直列化・プロセス全体 Mutex は不要）。
    #[test]
    fn gemm_bias_act_fused_path_increments_launch_counter_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");
        let bias = Tensor::new(vec![1.0, 1.0], &[2]).expect("valid tensor");

        let before = crate::gemm::BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());
        match cuda.gemm_bias_act(&a, &b, Some(&bias), Activation::Relu) {
            Ok(_) => {
                let after = crate::gemm::BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());
                assert!(
                    after > before,
                    "融合カーネルの起動カウンタが増加していない（デフォルト非融合合成へ \
                     フォールバックした疑い）: before={before}, after={after}"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for gemm_bias_act: {other}"),
        }
    }

    /// フラグはプロセスグローバル（`crate::precision`）のため、他の
    /// テストとの競合を避けて直列化・原状復帰する RAII ガード
    /// （`precision.rs::tests::FlagGuard` と同型。イシュー #1042）。
    ///
    /// **enum 保存/復元（イシュー #1355）**: `original` を `bool` ではなく
    /// [`crate::precision::CudaGemmPrecision`] で保存する。`bool` のまま
    /// では `Tf32x3` 状態が `set_tf32_gemm_enabled` の互換ラッパー経由で
    /// `Fp32Strict`／`Tf32` の 2 値へ lossy に丸められて復元され、テスト
    /// 間で `Tf32x3` 状態が意図せず消える干渉を招く（実装計画 §4 ステップ
    /// 1）。
    struct Tf32FlagGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        original: crate::precision::CudaGemmPrecision,
    }

    impl Tf32FlagGuard {
        fn acquire() -> Self {
            // `precision.rs::tests::FlagGuard` と単一ロックを共有する
            // （codex-review P2・Cursor Bugbot Medium 指摘。別々の
            // `static LOCK` を持つと直列化が効かず `GEMM_PRECISION`
            // を巡るレースが起こりうる。PR #1091）。
            let lock = crate::precision::test_support::tf32_flag_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let original = crate::precision::gemm_precision();
            Self {
                _lock: lock,
                original,
            }
        }
    }

    impl Drop for Tf32FlagGuard {
        fn drop(&mut self) {
            crate::precision::set_gemm_precision(self.original);
        }
    }

    /// 環境適応（CUDA 非搭載環境でも実行可能。実機なら本体まで検証）:
    /// `crate::precision::tf32_gemm_enabled()` が既定 `false`（OFF）の
    /// 場合、`gemm` が TF32 経路（[`crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT`]）
    /// へ一切到達しないことを検証する（イシュー #1042 実装計画 §2.1
    /// 「既定は OFF（FP32 厳密）」契約。`gemm_bias_act_fused_path_
    /// increments_launch_counter_env_adaptive` と同じ分岐パターン）。
    #[test]
    fn gemm_stays_on_fp32_path_when_tf32_optin_flag_is_disabled_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_tf32_gemm_enabled(false);

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        let _ = cuda.gemm(&a, &b);
        let after = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "既定 OFF のはずが TF32 opt-in 経路のカウンタが増加した（フラグ OFF 時の \
             bit-exact 不変契約違反の疑い）: before={before}, after={after}"
        );
    }

    /// `gemm_fp32_strict`（`BackendOps` トレイト経由。`autodiff::grad` の
    /// VJP が使う入口。イシュー #1211 codex-review 指摘・PR #1223）は、
    /// TF32 opt-in フラグを **有効化した状態でも** TF32 経路
    /// （[`crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT`]）へ一切到達しない
    /// ことを検証する。`crate::precision` モジュール冒頭コメントの
    /// 「学習経路は本イシューのスコープ外のまま FP32」契約の直接検証で、
    /// backward が opt-in フラグへ暗黙追従しないことを担保する。
    #[test]
    fn gemm_fp32_strict_ignores_tf32_optin_flag_even_when_enabled_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_tf32_gemm_enabled(true);

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        let _ = cuda.gemm_fp32_strict(&a, &b);
        let after = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "TF32 opt-in フラグが有効でも gemm_fp32_strict は FP32 厳密経路のまま \
             であるべきだが、TF32 opt-in 経路のカウンタが増加した（学習経路の \
             FP32 契約違反の疑い）: before={before}, after={after}"
        );
    }

    /// `gemm_batched_fp32_strict`（`BackendOps` トレイト経由。rank≥3 の
    /// `matmul_vjp` が呼ぶ入口。イシュー #1716）は、TF32 opt-in フラグを
    /// **有効化した状態でも** TF32 経路
    /// （[`crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT`]）へ一切到達しない
    /// ことを検証する（`gemm_fp32_strict_ignores_tf32_optin_flag_even_when_enabled_env_adaptive`
    /// のバッチ版）。
    #[test]
    fn gemm_batched_fp32_strict_ignores_tf32_optin_flag_even_when_enabled_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_tf32_gemm_enabled(true);

        let cuda = CudaBackendOps::new(0);
        // rank 3（バッチ 2）: [2,2,2] x [2,2,2]。
        let a = Tensor::new((1..=8).map(|v| v as f32).collect(), &[2, 2, 2]).expect("valid tensor");
        let b = Tensor::new((1..=8).map(|v| v as f32).collect(), &[2, 2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        let _ = cuda.gemm_batched_fp32_strict(&a, &b);
        let after = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "TF32 opt-in フラグが有効でも gemm_batched_fp32_strict は FP32 厳密経路の \
             ままであるべきだが、TF32 opt-in 経路のカウンタが増加した（学習経路の \
             FP32 契約違反の疑い）: before={before}, after={after}"
        );
    }

    /// `gemm_batched`（`BackendOps` トレイト経由。イシュー #1716）は、
    /// TF32 opt-in フラグが有効な間、per-batch の `TF32_OPTIN_GEMM_LAUNCH_COUNT`
    /// へ**バッチ数ぶん**到達する（既定合成実装
    /// `fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm` への
    /// フォールバック経由で `self.gemm` を各バッチ呼ぶため）ことを検証
    /// する。CUDA 非搭載環境・カーネル使用不能環境では型のみ確認する
    /// （`gemm_routes_to_tf32_path_when_optin_flag_is_enabled_env_adaptive`
    /// と同じ分岐パターン）。
    #[test]
    fn gemm_batched_routes_to_per_batch_tf32_when_optin_flag_is_enabled_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_tf32_gemm_enabled(true);

        let cuda = CudaBackendOps::new(0);
        let batch = 3usize;
        let a = Tensor::new(vec![1.0f32; batch * 2 * 2], &[batch, 2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; batch * 2 * 2], &[batch, 2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        match cuda.gemm_batched(&a, &b) {
            Ok(_) => {
                let after = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
                assert_eq!(
                    after - before,
                    batch as u64,
                    "opt-in 時の gemm_batched は per-batch 合成（既定合成実装）へ \
                     フォールバックしバッチ数ぶん TF32 経路を起動するはず: \
                     before={before}, after={after}, batch={batch}"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(BackendError::KernelLaunchFailed(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for tf32 opt-in gemm_batched: {other}"),
        }
    }

    /// `gemm_batched`／`gemm_batched_fp32_strict`（イシュー #1716）が、
    /// driver に一切触れない shape 検証段階（`batched_matmul_plan`）で
    /// 不正な形状を `BackendError::ShapeMismatch` として拒否すること
    /// （GPU なし環境でも `CudaUnavailable` にならず検証できること）を
    /// 確認する。
    #[test]
    fn gemm_batched_rejects_invalid_shapes_before_touching_driver() {
        use fandhe_ai_tensor_core::Tensor;

        let cuda = CudaBackendOps::new(0);

        // rank<2（`batched_matmul_plan` が rank 検査で拒否）。
        let rank1 = Tensor::new(vec![1.0, 2.0], &[2]).expect("valid tensor");
        let rank2 = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        assert!(matches!(
            cuda.gemm_batched(&rank1, &rank2),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cuda.gemm_batched_fp32_strict(&rank1, &rank2),
            Err(BackendError::ShapeMismatch(_))
        ));

        // 内部次元不一致（[2,3] x [2,3]。k=3 と k=2 が食い違う）。
        let a = Tensor::new((1..=6).map(|v| v as f32).collect(), &[2, 3]).expect("valid tensor");
        let b = Tensor::new((1..=6).map(|v| v as f32).collect(), &[2, 3]).expect("valid tensor");
        assert!(matches!(
            cuda.gemm_batched(&a, &b),
            Err(BackendError::ShapeMismatch(_))
        ));

        // batch broadcast 不整合（[2,2,2] x [3,2,2]。バッチ軸 2 と 3 は
        // broadcast 不可）。
        let a3 =
            Tensor::new((1..=8).map(|v| v as f32).collect(), &[2, 2, 2]).expect("valid tensor");
        let b3 =
            Tensor::new((1..=12).map(|v| v as f32).collect(), &[3, 2, 2]).expect("valid tensor");
        assert!(matches!(
            cuda.gemm_batched(&a3, &b3),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cuda.gemm_batched_fp32_strict(&a3, &b3),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// `gemm_batched_fp32_strict`（rank≥3・`m==0` を含む形状）が driver に
    /// 触れずホスト側で空テンソルを直接返すこと（`total == 0` 早期
    /// return。既定合成実装・CPU オーバーライドと同じ契約）を検証する
    /// （GPU なし環境でも成功する）。
    #[test]
    fn gemm_batched_fp32_strict_returns_empty_tensor_for_zero_output_without_driver() {
        use fandhe_ai_tensor_core::Tensor;

        let cuda = CudaBackendOps::new(0);
        // [2, 0, 3] x [2, 3, 4] → 出力 [2, 0, 4]（m=0 のため要素数 0）。
        let a = Tensor::new(Vec::<f32>::new(), &[2, 0, 3]).expect("valid tensor");
        let b =
            Tensor::new((1..=24).map(|v| v as f32).collect(), &[2, 3, 4]).expect("valid tensor");

        let out = cuda
            .gemm_batched_fp32_strict(&a, &b)
            .expect("m==0 な batched gemm は driver に触れずホスト側で空テンソルを返すはず");
        assert_eq!(out.shape(), &[2, 0, 4]);
        assert_eq!(out.numel(), 0);
    }

    /// opt-in（`true`）時、CUDA 実機が利用可能で TF32 カーネルが使用可能な
    /// 環境では `gemm` が [`crate::gemm::CudaGemm::run_wmma_tf32`] 経路へ
    /// 実際にルーティングされる（[`crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT`]
    /// の増加で検証）ことを確認する。CUDA 非搭載環境・TF32 カーネル使用
    /// 不能環境（`CudaError::WmmaUnavailable` 由来の
    /// `BackendError::KernelLaunchFailed`）ではエラーの型のみ確認して
    /// 早期 return する（fail-closed 契約: FP32 への黙示フォールバックを
    /// しないことの裏返しとして、エラーはそのまま伝播される）。
    #[test]
    fn gemm_routes_to_tf32_path_when_optin_flag_is_enabled_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_tf32_gemm_enabled(true);

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        match cuda.gemm(&a, &b) {
            Ok(_) => {
                let after = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
                assert!(
                    after > before,
                    "opt-in 時に TF32 経路の起動カウンタが増加していない（既定 \
                     FP32 経路へ黙示フォールバックした疑い）: before={before}, after={after}"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(BackendError::KernelLaunchFailed(msg)) => {
                // TF32 カーネル使用不能環境（cc<8.0 等）の fail-closed 伝播。
                // FP32 への黙示フォールバックはしない契約（`crate::precision`
                // モジュール冒頭コメント参照）。
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for tf32 opt-in gemm: {other}"),
        }
    }

    /// 環境適応: `crate::precision::gemm_precision()` が
    /// [`crate::precision::CudaGemmPrecision::Tf32x3`] のとき、`gemm` は
    /// 単発 TF32 経路（[`crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT`]）
    /// ではなく 3×TF32 経路
    /// （[`crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT`]）へのみ到達する
    /// ことを検証する（イシュー #1355）。CUDA 非搭載環境・カーネル使用
    /// 不能環境では `BackendError::CudaUnavailable`／
    /// `KernelLaunchFailed`（fail-closed 伝播）の型のみ確認する。
    ///
    /// 入力形状は 4×4（`n`・`k` とも 4 の倍数）を使う。3×TF32 経路は
    /// `gemm_mma_tf32.rs::validate_mma_tf32_alignment` により `n % 4 == 0
    /// && k % 4 == 0`（`cp.async` 16 バイト整列制約）を要求するため、
    /// 2×2 のような非対応形状では対応 GPU 上でも必ず
    /// `BackendError::KernelLaunchFailed`（形状拒否）で早期リターンし、
    /// 起動カウンタ増加を伴う本来の経路検証（成功時分岐）に到達しない
    /// （codex-review 指摘・PR #1400）。非対応形状の拒否自体は別途
    /// `gemm_mma_tf32.rs::tests::validate_mma_tf32_alignment_rejects_*`
    /// が検証する。
    #[test]
    fn gemm_routes_to_tf32x3_path_when_precision_is_tf32x3_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_gemm_precision(crate::precision::CudaGemmPrecision::Tf32x3);

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new((1..=16).map(|v| v as f32).collect(), &[4, 4]).expect("valid tensor");
        let b = Tensor::new((1..=16).map(|v| v as f32).collect(), &[4, 4]).expect("valid tensor");

        let before_tf32 = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        let before_tf32x3 = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        match cuda.gemm(&a, &b) {
            Ok(_) => {
                let after_tf32 = crate::gemm::TF32_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
                let after_tf32x3 = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
                assert_eq!(
                    before_tf32, after_tf32,
                    "Tf32x3 opt-in 時に単発 TF32 経路のカウンタが増加した（誤配線の疑い）"
                );
                assert!(
                    after_tf32x3 > before_tf32x3,
                    "Tf32x3 opt-in 時に 3×TF32 経路の起動カウンタが増加していない: \
                     before={before_tf32x3}, after={after_tf32x3}"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(BackendError::KernelLaunchFailed(msg)) => {
                // 3×TF32 カーネル使用不能環境（cc<8.0 等）の fail-closed
                // 伝播。FP32 への黙示フォールバックはしない契約
                // （`crate::precision` モジュール冒頭コメント参照）。
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for tf32x3 opt-in gemm: {other}"),
        }
    }

    /// `Fp32Strict`／`Tf32` のいずれでも `gemm` が 3×TF32 経路
    /// （[`crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT`]）へ到達しない
    /// ことを検証する（イシュー #1355。3 モード分岐の相互排他性）。
    #[test]
    fn gemm_does_not_route_to_tf32x3_path_for_other_precision_modes_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");
        let cuda = CudaBackendOps::new(0);

        for mode in [
            crate::precision::CudaGemmPrecision::Fp32Strict,
            crate::precision::CudaGemmPrecision::Tf32,
        ] {
            crate::precision::set_gemm_precision(mode);
            let before = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
            let _ = cuda.gemm(&a, &b);
            let after = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
            assert_eq!(
                before, after,
                "mode={mode:?} で 3×TF32 経路のカウンタが増加した（誤配線の疑い）"
            );
        }
    }

    /// `gemm_fp32_strict`（VJP が使う入口）は `Tf32x3` opt-in 時にも
    /// 3×TF32 経路へ到達しない（`gemm_fp32_strict_ignores_tf32_optin_
    /// flag_even_when_enabled_env_adaptive` の Tf32x3 版。学習経路の
    /// FP32 契約は精度モードに関わらず一貫して守られる）。
    #[test]
    fn gemm_fp32_strict_ignores_tf32x3_precision_mode_env_adaptive() {
        use fandhe_ai_tensor_core::Tensor;

        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_gemm_precision(crate::precision::CudaGemmPrecision::Tf32x3);

        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).expect("valid tensor");

        let before = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        let _ = cuda.gemm_fp32_strict(&a, &b);
        let after = crate::gemm::TF32X3_OPTIN_GEMM_LAUNCH_COUNT.with(|c| c.get());
        assert_eq!(
            before, after,
            "Tf32x3 opt-in 時でも gemm_fp32_strict は FP32 厳密経路のままであるべきだが、\
             3×TF32 経路のカウンタが増加した: before={before}, after={after}"
        );
    }

    /// `run_fused` の canonical RMSNorm プラン検出（`rmsnorm.rs::
    /// match_rmsnorm_plan`）の型と同型の 6 op 列を組み立てる（`hidden`
    /// のみ差し替え）。`rmsnorm.rs::tests::build_canonical_rmsnorm_plan`
    /// と同じ op 列（`plan.rs::
    /// from_segment_builds_rmsnorm_plan_with_row_fusion_metadata` 参照）。
    fn build_canonical_rmsnorm_plan(
        hidden: usize,
        dtype: fandhe_ai_tensor_core::DType,
    ) -> FusionPlan {
        let ops = vec![
            fandhe_ai_tensor_core::FusedOpKind::Input { leaf_index: 0 },
            fandhe_ai_tensor_core::FusedOpKind::Mul { lhs: 0, rhs: 0 },
            fandhe_ai_tensor_core::FusedOpKind::Sum {
                input: 1,
                axis: None,
            },
            fandhe_ai_tensor_core::FusedOpKind::Rsqrt { input: 2 },
            fandhe_ai_tensor_core::FusedOpKind::Broadcast {
                input: 3,
                axis: None,
            },
            fandhe_ai_tensor_core::FusedOpKind::Mul { lhs: 4, rhs: 0 },
        ];
        FusionPlan::from_ops(ops, vec![hidden], dtype, 1).unwrap()
    }

    /// `linalg_handle_error` は `CudaError::Driver` を整形せず（`cuGetErrorString` の
    /// 遅延ロードによる panic を避け、ドライバ未搭載環境でも）型付きエラーへ写す。
    #[test]
    fn linalg_handle_error_does_not_format_driver_error() {
        let err = linalg_handle_error(CudaError::Driver(sticky_driver_error()));
        assert!(matches!(err, BackendError::CudaUnavailable(_)), "{err:?}");
        let err = linalg_handle_error(CudaError::DriverUnavailable {
            detail: "no libcuda".to_string(),
        });
        assert!(matches!(err, BackendError::CudaUnavailable(m) if m == "no libcuda"));
    }

    /// `run_fused` はカーネル起動（デバイスアクセス）前に `plan.dtype()
    /// == DType::F32` を検証するため、非 F32 プランは
    /// `BackendError::Unsupported` を返す（CUDA 非搭載環境でも決定的に
    /// 実行可能。`match_rmsnorm_plan` が一致した後の検証であることを
    /// 確認するため canonical op 列をそのまま使う。codex-review 指摘・
    /// PR #706 レビュー「融合プランの dtype と leaf shape を起動前に
    /// 検証する」）。
    #[test]
    fn run_fused_rejects_non_f32_dtype_before_device_access() {
        let plan = build_canonical_rmsnorm_plan(8, fandhe_ai_tensor_core::DType::F16);
        let x = Tensor::new(vec![1.0f32; 8], &[8]).expect("valid tensor");
        let cuda = CudaBackendOps::new(0);

        let err = cuda.run_fused(&plan, &[&x]).unwrap_err();
        assert!(
            matches!(err, BackendError::Unsupported(_)),
            "expected Unsupported for non-F32 dtype, got {err:?}"
        );
    }

    /// `run_fused` は leaf の shape が `plan.output_shape()` と厳密一致
    /// することも起動前に検証する。要素数が `row_len` と一致するだけの
    /// 異なる shape（`[8]` に対する `[2, 4]`）は
    /// `BackendError::ShapeMismatch` で拒否する（codex-review 指摘・
    /// PR #706 レビュー同上）。
    #[test]
    fn run_fused_rejects_leaf_shape_mismatch_before_device_access() {
        let plan = build_canonical_rmsnorm_plan(8, fandhe_ai_tensor_core::DType::F32);
        // 要素数（8）は `row_len` と一致するが shape が異なる。
        let x = Tensor::new(vec![1.0f32; 8], &[2, 4]).expect("valid tensor");
        let cuda = CudaBackendOps::new(0);

        let err = cuda.run_fused(&plan, &[&x]).unwrap_err();
        assert!(
            matches!(err, BackendError::ShapeMismatch(_)),
            "expected ShapeMismatch for leaf shape != output_shape, got {err:?}"
        );
    }

    // ---------------------------------------------------------------
    // Cursor Bugbot 指摘（PR #1064 追補）の回帰テスト。
    //
    // `context_cache` のプロセスワイド static レジストリはテスト間で
    // 共有されるため、他所（`context_cache.rs::poison_state_tests` は
    // 10000 番台、実機依存テストは ordinal 0/1）と衝突しない専用 ordinal
    // を払い出す（`context_cache.rs::poison_state_tests::unique_ordinal`
    // と同方針）。
    // ---------------------------------------------------------------

    fn unique_test_ordinal() -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(30_000);
        NEXT.fetch_add(1, Ordering::SeqCst)
    }

    fn sticky_driver_error() -> cudarc::driver::result::DriverError {
        cudarc::driver::result::DriverError(
            cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
        )
    }

    /// [`CudaBackendOps::with_driver_call`] の回帰テスト（Cursor Bugbot
    /// Medium 指摘・`ops.rs:100` 相当）: cold-cache 構築（`cached_gemm`
    /// 等）を表す最初のクロージャが sticky な driver エラーを返した場合、
    /// 修正前は構築呼び出しが `with_driver_call` の外側で素通しに実行され
    /// 観測されないため ordinal が poison されず、以降の呼び出しも
    /// fail-open のまま成功し続けた。修正後は構築呼び出し自体も
    /// `with_driver_call` で包むため、直後の（実行フェーズ相当の）
    /// 呼び出しが `DeviceContextPoisoned` で拒否されることを確認する。
    #[test]
    fn with_driver_call_poisons_ordinal_when_construction_closure_returns_sticky_error() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);

        // 注意（CI 実機構成差で 1 度落ちた教訓）: `map` クロージャで
        // `CudaError::Driver(e)` を `e.to_string()`／`{e:?}` で整形すると、
        // `cudarc::driver::result::DriverError` の `Debug` 実装が
        // `cuGetErrorString`（driver API 経由。`culib()` の遅延ロードを
        // 要求する）を呼ぶ（cudarc-0.19.8 `src/driver/result.rs`）。
        // CUDA toolkit 非搭載環境（本テストの前提。CI `build-no-cuda-
        // toolkit` ジョブ）ではこのロードが `panic_no_lib_found` で
        // panic するため、poison 化ロジック自体とは無関係にテストが
        // 落ちる。本テストは poison 検査の副作用のみを検証すればよく
        // 実際の driver エラー詳細文字列は不要なため、`map` では
        // `CudaError` を整形せず固定メッセージにする。
        let construction_result: Result<(), BackendError> = cuda.with_driver_call(
            &[],
            |_e| BackendError::CudaUnavailable("simulated sticky driver error (test)".to_string()),
            || Err(CudaError::Driver(sticky_driver_error())),
        );
        assert!(
            construction_result.is_err(),
            "構築失敗はそのまま Err として伝播するはず"
        );

        let run_result: Result<(), BackendError> = cuda.with_driver_call(
            &[],
            |_e| {
                BackendError::KernelLaunchFailed(
                    "unexpected: should be rejected before this                 map is reached"
                        .to_string(),
                )
            },
            || Ok(()),
        );
        assert!(
            matches!(run_result, Err(BackendError::DeviceContextPoisoned(_))),
            "構築呼び出しで観測された sticky エラーにより ordinal は poison され、             以降の呼び出しは fail-closed に拒否されるはず: {run_result:?}"
        );
    }

    /// テスト専用の最小 `BufferHandle`（`tensor-core::backend_ops::
    /// EmptyHandle` と同型。データの実体は持たず、`DeviceBuffer` を
    /// 構築するためだけの空ハンドル）。
    #[derive(Debug)]
    struct EmptyHandle;

    impl fandhe_ai_tensor_core::buffer::BufferHandle for EmptyHandle {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// 正規の空 CUDA バッファ（`storage: None`）を driver に触れず作る（テスト用。
    /// `alloc_zeroed_inner` の `numel == 0` 分岐と同じ構造）。
    fn empty_cuda_buffer(ordinal: usize, shape: &[usize]) -> DeviceBuffer<f32> {
        DeviceBuffer::new(
            Device::Cuda(ordinal),
            shape.to_vec(),
            Box::new(CudaBufferHandle::empty_for_test(ordinal)),
        )
    }

    /// 活性化 forward／backward（#4371）は、空形状でも別型ハンドルの `out` を `DeviceMismatch` で
    /// 拒否する（`Unsupported` で隠さない）。入力側は正規の空ハンドルで、driver に触れる前に
    /// 確定するため CUDA 非搭載 CI でも実行できる（PR #4454 Codex P1・設計 §3）。
    #[test]
    fn activation_into_rejects_foreign_handle_out_even_for_empty_shape() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let src = empty_cuda_buffer(ordinal, &[0, 3]);
        let v = empty_cuda_buffer(ordinal, &[0, 3]);
        for act in [Activation::Sigmoid, Activation::Tanh, Activation::Gelu] {
            let mut foreign =
                DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![0, 3], Box::new(EmptyHandle));
            let src_view = DeviceBufferView::new(&src, 0, &[0, 3]).unwrap();
            let err = cuda
                .activation_forward_device_into_tracked(act, src_view, &mut foreign, &token)
                .unwrap_err();
            assert!(matches!(err, BackendError::DeviceMismatch), "fwd {err:?}");

            let g_view = DeviceBufferView::new(&src, 0, &[0, 3]).unwrap();
            let v_view = DeviceBufferView::new(&v, 0, &[0, 3]).unwrap();
            let err = cuda
                .activation_backward_device_into_tracked(
                    act,
                    g_view,
                    fandhe_ai_tensor_core::DeviceMatrixLayout::RowMajor,
                    v_view,
                    &mut foreign,
                    &token,
                )
                .unwrap_err();
            assert!(matches!(err, BackendError::DeviceMismatch), "bwd {err:?}");

            // 入力側（src・g・v）の別型ハンドルも、空形状の早期 return より前に拒否される。
            let foreign_in =
                DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![0, 3], Box::new(EmptyHandle));
            let mut good_out = empty_cuda_buffer(ordinal, &[0, 3]);
            let fv = DeviceBufferView::new(&foreign_in, 0, &[0, 3]).unwrap();
            let gv = DeviceBufferView::new(&src, 0, &[0, 3]).unwrap();
            let err = cuda
                .activation_forward_device_into_tracked(act, fv, &mut good_out, &token)
                .unwrap_err();
            assert!(
                matches!(err, BackendError::DeviceMismatch),
                "fwd src {err:?}"
            );
            let err = cuda
                .activation_forward_device_tracked(act, fv, &token)
                .unwrap_err();
            assert!(
                matches!(err, BackendError::DeviceMismatch),
                "fwd src alloc {err:?}"
            );
            let rm = fandhe_ai_tensor_core::DeviceMatrixLayout::RowMajor;
            for (g, v, what) in [(fv, gv, "g"), (gv, fv, "v")] {
                let err = cuda
                    .activation_backward_device_into_tracked(act, g, rm, v, &mut good_out, &token)
                    .unwrap_err();
                assert!(
                    matches!(err, BackendError::DeviceMismatch),
                    "bwd {what} {err:?}"
                );
                let err = cuda
                    .activation_backward_device_tracked(act, g, rm, v, &token)
                    .unwrap_err();
                assert!(
                    matches!(err, BackendError::DeviceMismatch),
                    "bwd {what} alloc {err:?}"
                );
            }
        }
    }

    /// イシュー #4463: `*_into_tracked` の共通前検査 `check_into_out`（と linear の個別検査）は、
    /// 空形状でも別型ハンドルの `out` を `DeviceMismatch` で拒否する（`Unsupported` で隠さない。
    /// A03）。陽性対照は正規の空ハンドルの `out` で、従来どおり `Unsupported`。入力は正規の空
    /// バッファで driver に触れる前に確定するため CUDA 非搭載 CI でも実行できる（活性化の #4371 と同型）。
    #[test]
    fn into_tracked_rejects_foreign_handle_out_even_for_empty_shape() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let foreign = |shape: &[usize]| {
            DeviceBuffer::<f32>::new(Device::Cuda(ordinal), shape.to_vec(), Box::new(EmptyHandle))
        };
        let rm = fandhe_ai_tensor_core::DeviceMatrixLayout::RowMajor;
        let is_mismatch = |r: Result<(), BackendError>, what: &str| {
            assert!(
                matches!(r, Err(BackendError::DeviceMismatch)),
                "{what}: {r:?}"
            );
        };
        let is_unsupported = |r: Result<(), BackendError>, what: &str| {
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{what} control: {r:?}"
            );
        };

        // MSE forward（out は shape []）。
        let p = empty_cuda_buffer(ordinal, &[0, 5]);
        let t = empty_cuda_buffer(ordinal, &[0, 5]);
        is_mismatch(
            cuda.mse_loss_device_into_tracked(
                &p,
                &t,
                MseReduction::Mean,
                &mut foreign(&[]),
                &token,
            ),
            "mse fwd",
        );
        is_unsupported(
            cuda.mse_loss_device_into_tracked(
                &p,
                &t,
                MseReduction::Mean,
                &mut empty_cuda_buffer(ordinal, &[]),
                &token,
            ),
            "mse fwd",
        );
        // MSE backward。
        is_mismatch(
            cuda.mse_loss_backward_device_into_tracked(&p, &t, 1.0, &mut foreign(&[0, 5]), &token),
            "mse bwd",
        );
        is_unsupported(
            cuda.mse_loss_backward_device_into_tracked(
                &p,
                &t,
                1.0,
                &mut empty_cuda_buffer(ordinal, &[0, 5]),
                &token,
            ),
            "mse bwd",
        );
        // ReLU マスク。
        let g = empty_cuda_buffer(ordinal, &[0, 3]);
        let gv = DeviceBufferView::new(&g, 0, &[0, 3]).unwrap();
        is_mismatch(
            cuda.relu_backward_mask_device_into_tracked(gv, rm, gv, &mut foreign(&[0, 3]), &token),
            "relu mask",
        );
        is_unsupported(
            cuda.relu_backward_mask_device_into_tracked(
                gv,
                rm,
                gv,
                &mut empty_cuda_buffer(ordinal, &[0, 3]),
                &token,
            ),
            "relu mask",
        );
        // dinput（w [4, 3]・g [0, 3] Transposed → out [4, 0]）。
        let w = empty_cuda_buffer(ordinal, &[4, 3]);
        let wv = DeviceBufferView::new(&w, 0, &[4, 3]).unwrap();
        let dg = DeviceBufferView::new(&g, 0, &[0, 3]).unwrap();
        let tr = fandhe_ai_tensor_core::DeviceMatrixLayout::Transposed;
        is_mismatch(
            cuda.gemm_resident_lhs_device_into_tracked(wv, dg, tr, &mut foreign(&[4, 0]), &token),
            "dinput",
        );
        is_unsupported(
            cuda.gemm_resident_lhs_device_into_tracked(
                wv,
                dg,
                tr,
                &mut empty_cuda_buffer(ordinal, &[4, 0]),
                &token,
            ),
            "dinput",
        );
        // linear（a [0, 4]・w [4, 3] → out [0, 3]）。
        let a = empty_cuda_buffer(ordinal, &[0, 4]);
        let r = cuda.linear_forward_device_into_tracked(
            &a,
            wv,
            None,
            Activation::None,
            &mut foreign(&[0, 3]),
            &token,
        );
        is_mismatch(r, "linear");
        let r = cuda.linear_forward_device_into_tracked(
            &a,
            wv,
            None,
            Activation::None,
            &mut empty_cuda_buffer(ordinal, &[0, 3]),
            &token,
        );
        is_unsupported(r, "linear");
        assert!(!token.is_set());
    }

    /// [`CudaBackendOps::gemm_resident_rhs`] の回帰テスト（Cursor Bugbot
    /// Low 指摘・`ops.rs:468` 相当の一般化）: `n == 0`（空入力）の早期
    /// return 分岐は、修正前は `device_handle()`／driver 呼び出しの手前で
    /// 無条件に `Ok` を返していたため、poison 済み ordinal でも「空
    /// 出力」が黙って成功していた。修正後は早期 return の直前で
    /// `begin_driver_call` の poison 検査を通すため、この分岐は driver
    /// 呼び出し（＝実機）を要求せずに poison 状態のみで再現・検証できる
    /// （`device_handle()` より手前で拒否されるため CUDA 非搭載環境でも
    /// 実行可能）。
    #[test]
    fn gemm_resident_rhs_rejects_on_poisoned_ordinal_even_via_trivial_empty_shape_early_return() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();

        // context_cache の poison 状態機械を直接操作して poison 化する
        // （`context_cache::poison_state_tests` と同じ手法）。
        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(sticky_driver_error())),
        );
        drop(token);

        let cuda = CudaBackendOps::new(ordinal);
        // `a` は `[m, k] = [1, 1]`（k != 0 のため k==0 分岐は通らない）。
        let a = Tensor::new(vec![1.0f32], &[1, 1]).expect("valid tensor");
        // `w` は `[k, n] = [1, 0]`（n == 0 のため対象の早期 return 分岐へ
        // 到達する）。ビュー構築は `buffer.numel() >= offset + numel`
        // のみを検査し、`numel == 0` のビューは任意のバッキングバッファに
        // 対して構築できる。
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let cuda_result = cuda.gemm_resident_rhs(&a, w, None);
        assert!(
            matches!(cuda_result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では n == 0 の早期 return 分岐も fail-closed に              拒否されるはず: {cuda_result:?}"
        );
    }

    /// [`CudaBackendOps::gemm_resident_rhs`] の回帰テスト（codex-review
    /// P1 指摘・`ops.rs:785` 相当・PR #1064 追補）: `m == 0 || n == 0`
    /// の早期 return 分岐は、修正前は `begin_driver_call` を空スライス
    /// （generation 検査なし）で呼んでいたため、`invalidate` 後の旧世代
    /// `w` ビューでもこの分岐だけ `StaleDeviceGeneration` を経由せず
    /// 成功してしまい、「旧世代のバッファは全て拒否する」という公開
    /// エラー契約を経路依存に破っていた。修正後は通常経路と同じ
    /// `w.buffer().generation()` を渡すため、旧世代スタンプ済みの `w`
    /// では空 shape でも `StaleDeviceGeneration` を返す（実機不要。
    /// `current_generation` は新規 ordinal で既定 `0` のため、`w` を
    /// 意図的にそれと異なる世代でスタンプするだけで再現できる）。
    #[test]
    fn gemm_resident_rhs_rejects_stale_generation_even_via_trivial_empty_shape_early_return() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        assert_eq!(
            context_cache::current_generation(ordinal),
            0,
            "新規 ordinal の現行世代は既定 0 のはず"
        );

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0f32], &[1, 1]).expect("valid tensor");
        // `w` を現行世代（0）とは異なる世代（1）でスタンプする
        // （`invalidate` による回復後に取り残された旧世代バッファを
        // 模す）。`m == 0 || n == 0` の早期 return 分岐（`w` は
        // `[k, n] = [1, 0]` で n == 0）へ到達させる。
        let w_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1],
            Box::new(EmptyHandle),
            1,
        );
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.gemm_resident_rhs(&a, w, None);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 w ビューは空 shape の早期 return でも StaleDeviceGeneration で              拒否されるはず: {result:?}"
        );
    }

    /// [`CudaBackendOps::gemm_resident_rhs_act`]（ReLU 融合 override。
    /// #3202）の poison 回帰テスト。`gemm_resident_rhs` と同じ
    /// `gemm_resident_rhs_impl` を通るため、空形状の早期 return でも
    /// fail-closed に拒否される（A08: 融合 override が検査を迂回しない）。
    #[test]
    fn gemm_resident_rhs_act_rejects_on_poisoned_ordinal_even_via_trivial_empty_shape_early_return()
    {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(sticky_driver_error())),
        );
        drop(token);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0f32], &[1, 1]).expect("valid tensor");
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.gemm_resident_rhs_act(&a, w, None, Activation::Relu);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では融合 override も fail-closed に拒否されるはず: {result:?}"
        );
    }

    /// 同 override の旧世代 `w` 拒否回帰テスト（#3202）。
    #[test]
    fn gemm_resident_rhs_act_rejects_stale_generation_even_via_trivial_empty_shape_early_return() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0f32], &[1, 1]).expect("valid tensor");
        let w_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1],
            Box::new(EmptyHandle),
            1,
        );
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.gemm_resident_rhs_act(&a, w, None, Activation::Relu);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 w ビューは融合 override でも拒否されるはず: {result:?}"
        );
    }

    /// [`CudaBackendOps::gemm_resident_lhs`] の同種回帰テスト（`p == 0 ||
    /// r == 0` 分岐）。
    #[test]
    fn gemm_resident_lhs_rejects_stale_generation_even_via_trivial_empty_shape_early_return() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        // `b` は `[q, r] = [1, 0]`（r == 0 のため `p == 0 || r == 0` 分岐へ
        // 到達する）。`w` は `[p, q] = [1, 1]` で世代 1 にスタンプする。
        let b = Tensor::new(Vec::new(), &[1, 0]).expect("valid tensor");
        let w_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1],
            Box::new(EmptyHandle),
            1,
        );
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 1]).expect("view construction succeeds");

        let result = cuda.gemm_resident_lhs(w, &b);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 w ビューは空 shape の早期 return でも StaleDeviceGeneration で              拒否されるはず: {result:?}"
        );
    }

    /// [`CudaBackendOps::gemm_resident_lhs`] の `q == 0` 分岐の同種回帰
    /// テスト。
    #[test]
    fn gemm_resident_lhs_rejects_stale_generation_even_via_trivial_zero_contraction_dim_early_return()
     {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        // `w` は `[p, q] = [1, 0]`（q == 0）・`b` は `[q, r] = [0, 1]`。
        let b = Tensor::new(Vec::new(), &[0, 1]).expect("valid tensor");
        let w_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1],
            Box::new(EmptyHandle),
            1,
        );
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.gemm_resident_lhs(w, &b);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 w ビューは q == 0 の早期 return でも StaleDeviceGeneration で              拒否されるはず: {result:?}"
        );
    }

    /// [`CudaBackendOps::gemm`] の回帰テスト（codex-review P0 指摘・
    /// `ops.rs:147` 相当。PR #1064 追補）: 修正前は `device_handle()`
    /// （キャッシュミス時に `CudaDevice::new` を呼び実際に driver を
    /// 操作する）が `with_driver_call`（`begin_driver_call` による poison
    /// 検査を含む）より前に呼ばれており、poison 済み ordinal でも拒否
    /// される前に driver 初期化が試みられ、その失敗も観測されなかった。
    /// 修正後は `device_handle_raw()` を `with_driver_call` のクロージャ
    /// 内部（poison 検査の後）へ移したため、poison 済み ordinal では
    /// `device_handle_raw()` 自体が一切呼ばれず、`begin_driver_call` の
    /// 拒否がそのまま返る。これは CUDA 非搭載環境でも検証できる: もし
    /// 修正が入っていなければ、この環境では `device_handle_raw()` が
    /// `BackendError::CudaUnavailable` 相当（`CudaError::DriverUnavailable`
    /// 等）を先に返してしまい、`DeviceContextPoisoned` へは到達しない
    /// （＝ poison 状態が観測できないまま別のエラーにすり替わる）。
    #[test]
    fn gemm_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        let ordinal = unique_test_ordinal();

        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(sticky_driver_error())),
        );
        drop(token);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0, 2.0], &[1, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0, 2.0], &[2, 1]).expect("valid tensor");

        let result = cuda.gemm(&a, &b);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では device_handle_raw() が試行される前に              begin_driver_call が拒否するはず（CUDA 非搭載環境でも              CudaUnavailable にすり替わらないことを確認する）: {result:?}"
        );
    }

    /// イシュー #1014（設計文書 §8 T3b: 呼び出し側の拒否経路）: 上記
    /// `gemm_rejects_on_poisoned_ordinal_before_device_handle_is_attempted`・
    /// `gemm_resident_rhs_rejects_on_poisoned_ordinal_even_via_trivial_empty_shape_early_return`
    /// が既にカバーする `gemm`／`gemm_resident_rhs` を除く、残る公開演算
    /// エントリ（`add`〈`mul` は同じ `elementwise_binary` 経路を通るため
    /// 併せて代表する。`relu`〈`exp`／`tanh` は同じ `elementwise_unary`
    /// 経路を通るため併せて代表する〉は下記
    /// `relu_rejects_on_poisoned_ordinal_before_device_handle_is_attempted`
    /// で個別に検証する（codex-review 指摘・PR #1067。`elementwise_binary`
    /// と `elementwise_unary` はディスパッチ関数自体が分かれているため
    /// `add` 側の検証だけでは `elementwise_unary` 経路を通らない）〉・
    /// `sgd_step_device`・`gemm_resident_lhs`・
    /// `release_cached_device_memory`）が、poison 済み ordinal では実処理
    /// （driver 呼び出し）へ一切入らず `BackendError::DeviceContextPoisoned`
    /// を即座に返すことを確認する（GPU 不要・CI 常時実行）。
    ///
    /// 実 CUDA fault 注入は行わず（`.claude/rules/coding-rust.md`
    /// カーネル境界検査の規約に反するため）、`context_cache` の poison
    /// 状態機械を直接セットする方式を採る（設計文書 §8 T3b が明示的に
    /// 許容する代替経路）。`MemoryOps::upload`／`download` は同一の
    /// `with_driver_call` ゲート（`memory.rs` の `CudaMemory::
    /// with_driver_call`）を通るが、そちらは `context_cache::
    /// poison_state_tests`（GPU 非依存モック）で既に等価な検証がある
    /// ため、ordinal 0/1（実機テストが使う共有 ordinal）を汚染してまで
    /// ここで重複検証しない（イシュー #1014 実装計画 §3 方針 2 の判断）。
    fn poison_ordinal(ordinal: usize) {
        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(sticky_driver_error())),
        );
        drop(token);
    }

    #[test]
    fn add_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0, 2.0], &[1, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0, 2.0], &[1, 2]).expect("valid tensor");

        let result = cuda.add(&a, &b);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では add（elementwise_binary 経由。mul も同一経路）は             device_handle_raw() が試行される前に拒否されるはず: {result:?}"
        );
    }

    /// イシュー #1703: `TypedOps<half::f16>::gemm`（`crate::typed_f16`）も
    /// 他の公開演算エントリと同じ `with_driver_call` ゲートを経由する
    /// ため、poison 済み ordinal では `context_cache::cached_gemm_auto`
    /// （driver 呼び出しを伴う構築）へ一切入らず即座に
    /// `DeviceContextPoisoned` を返すことを確認する（GPU 不要・CI 常時
    /// 実行。`poison_ordinal`／`unique_test_ordinal` は上記既存テストと
    /// 共用する）。
    #[test]
    fn typed_f16_gemm_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        use fandhe_ai_tensor_core::TypedOps;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(
            vec![half::f16::from_f32(1.0), half::f16::from_f32(2.0)],
            &[1, 2],
        )
        .expect("valid tensor");
        let b = Tensor::new(
            vec![half::f16::from_f32(1.0), half::f16::from_f32(2.0)],
            &[2, 1],
        )
        .expect("valid tensor");

        let result = TypedOps::<half::f16>::gemm(&cuda, &a, &b);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では typed f16 gemm も device_handle_raw() が \
             試行される前に拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn relu_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        // codex-review 指摘（PR #1067）: 上記 `add_rejects_on_poisoned_
        // ordinal_before_device_handle_is_attempted` は `elementwise_binary`
        // 経路のみを通り、`relu`／`exp`／`tanh` が使う `elementwise_unary`
        // 経路は未検証だった。`elementwise_binary`／`elementwise_unary` は
        // ともに `with_driver_call` を経由する同一のゲート構造だが、
        // ディスパッチ関数自体が分かれているため実際に両方を通しておく。
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0, -2.0], &[1, 2]).expect("valid tensor");

        let result = cuda.relu(&a);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では relu（elementwise_unary 経由。exp／tanh も             同一経路）は device_handle_raw() が試行される前に拒否されるはず:             {result:?}"
        );
    }

    #[test]
    fn mse_loss_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        // イシュー #1045: `mse_loss`／`mse_loss_backward` は `elementwise_
        // binary`／`elementwise_unary` とは別のディスパッチ関数
        // （`context_cache::cached_mse` 経由）のため、`with_driver_call`
        // ゲートが正しく結線されていることを個別に確認する
        // （`relu_rejects_on_poisoned_ordinal...` のコメントと同じ理由）。
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let pred = Tensor::new(vec![1.0, 2.0], &[1, 2]).expect("valid tensor");
        let target = Tensor::new(vec![0.0, 0.0], &[1, 2]).expect("valid tensor");

        let forward = cuda.mse_loss(&pred, &target, MseReduction::Mean);
        assert!(
            matches!(forward, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では mse_loss は device_handle_raw() が試行される前に \
             拒否されるはず: {forward:?}"
        );

        let backward = cuda.mse_loss_backward(&pred, &target, 1.0);
        assert!(
            matches!(backward, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では mse_loss_backward は device_handle_raw() が試行される \
             前に拒否されるはず: {backward:?}"
        );
    }

    #[test]
    fn huber_loss_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        // イシュー #1739: `huber_loss`／`huber_loss_backward` は
        // `context_cache::cached_huber` 経由の独立ディスパッチのため、
        // `with_driver_call` ゲートが正しく結線されていることを個別に
        // 確認する（`mse_loss_rejects_on_poisoned_ordinal...` と同型）。
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let pred = Tensor::new(vec![1.0, 2.0], &[1, 2]).expect("valid tensor");
        let target = Tensor::new(vec![0.0, 0.0], &[1, 2]).expect("valid tensor");

        let forward = cuda.huber_loss(&pred, &target, HuberKind::Huber, 1.0, MseReduction::Mean);
        assert!(
            matches!(forward, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では huber_loss は device_handle_raw() が試行される前に \
             拒否されるはず: {forward:?}"
        );

        let backward = cuda.huber_loss_backward(&pred, &target, HuberKind::Huber, 1.0, 1.0);
        assert!(
            matches!(backward, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では huber_loss_backward は device_handle_raw() が試行される \
             前に拒否されるはず: {backward:?}"
        );
    }

    #[test]
    fn sgd_step_device_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        use fandhe_ai_tensor_core::SgdStepConfig;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let mut param =
            DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let grad = DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let config = SgdStepConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: true,
        };

        // momentum == 0.0 のため velocity は不要（`use_momentum` 分岐を
        // 通らない。`ops.rs::sgd_step_device` 参照）。poison 検査
        // （`cached_sgd` 構築の `with_driver_call`）は device/shape の
        // 事前検証の後・実際のバッファ downcast より前に走る。
        let result = cuda.sgd_step_device(&mut param, &grad, None, &config);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では sgd_step_device は cached_sgd 構築より前に             拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn adam_step_device_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        use fandhe_ai_tensor_core::AdamStepConfig;
        use fandhe_ai_tensor_core::AdamStepKind;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let mut param =
            DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let grad = DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let mut m = DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let mut v = DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let config = AdamStepConfig {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_factor: 1.0,
            step_size: 0.001,
            bias_correction2_sqrt: 1.0,
            kind: AdamStepKind::Coupled,
        };

        // poison 検査（`cached_adam` 構築の `with_driver_call`）は
        // device/shape の事前検証・`AdamStepKind` 分岐評価の後・実際の
        // バッファ downcast より前に走る（`ops.rs::adam_step_device`
        // 参照。`sgd_step_device` 版と同型の検証）。
        let result = cuda.adam_step_device(&mut param, &grad, &mut m, &mut v, &config);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では adam_step_device は cached_adam 構築より前に \
             拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn gemm_resident_lhs_rejects_on_poisoned_ordinal_before_device_handle_is_attempted() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        // `w` は `[p, q] = [1, 0]`（q == 0）の早期 return 分岐（`begin_driver_call`
        // による poison 検査を経由する）へ到達させる。`p`／`r` が非ゼロの
        // 一般経路は poison 検査より先に `w.buffer().downcast_handle::
        // <CudaBufferHandle>()` を呼ぶため、テスト専用の `EmptyHandle`
        // （`CudaBufferHandle` ではない）を渡すと `DeviceContextPoisoned`
        // ではなく `DeviceMismatch` にすり替わってしまう（`gemm_resident_lhs`
        // の実装順序どおり）。早期 return 分岐を使うことでこの問題を回避
        // する（`gemm_resident_lhs_rejects_stale_generation_even_via_trivial_
        // zero_contraction_dim_early_return` と同じ手法）。
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");
        let b = Tensor::new(Vec::new(), &[0, 1]).expect("valid tensor");

        let result = cuda.gemm_resident_lhs(w, &b);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では gemm_resident_lhs は q == 0 の早期 return 分岐でも             拒否されるはず: {result:?}"
        );
    }

    /// `release_cached_device_memory` はプロセス共通の先読みプールを解放するため、これを呼ぶテスト同士を直列化する。
    static RELEASE_PREFETCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn release_cached_device_memory_rejects_on_poisoned_ordinal_before_device_handle_is_attempted()
    {
        let _guard = RELEASE_PREFETCH_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let result = cuda.release_cached_device_memory();
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では release_cached_device_memory は             device_handle_raw() が試行される前に拒否されるはず: {result:?}"
        );
    }
    /// イシュー #3227: `release_cached_device_memory` が背景事前タッチプールを解放する結線の回帰テスト
    /// （実機不要）。poison 済み ordinal の失敗経路でも先読みプールが解放されること（成否非依存）も確認する。
    #[test]
    fn release_cached_device_memory_releases_readback_prefetch_even_on_error_path() {
        let _guard = RELEASE_PREFETCH_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let numel = (1usize << 20) / 4; // PREFETCH_LIMITS.min_bytes ちょうど
        let pf = crate::readback_prefetch::global().expect("prefetcher");
        pf.note_used(numel);
        pf.note_used(numel);
        let t0 = std::time::Instant::now();
        while pf.stats().3 == 0 && t0.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(pf.stats().3 > 0, "先読みバッファが Ready にならなかった");

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let result = CudaBackendOps::new(ordinal).release_cached_device_memory();
        assert!(
            result.is_err(),
            "poison 済み ordinal は Err のはず: {result:?}"
        );
        assert_eq!(pf.stats().3, 0, "Err 経路でも先読みプールは解放される");
    }

    // ---------------------------------------------------------------
    // `CudaBackendOps::paged_kv_append`／`paged_attention_forward`（イシュー
    // #3111）の CI 実行可能な回帰テスト（実機不要）。`linear_forward_device` の
    // 同種テスト（poison／stale generation／DeviceMismatch）と同じ手法・同じ
    // 専用 ordinal 払い出し方針。自明な早期 return（0 行・batch 0）でも poison・
    // 世代検査に参加すること（PR #1064 の先例）と、FFI より前の検証拒否を確認する。
    // ---------------------------------------------------------------

    fn paged_layout() -> PagedKvLayout {
        PagedKvLayout::new(1, 1, 1).expect("layout")
    }

    fn empty_buf(ordinal: usize, shape: Vec<usize>, generation: u64) -> DeviceBuffer<f32> {
        DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            shape,
            Box::new(EmptyHandle),
            generation,
        )
    }

    #[test]
    fn paged_kv_append_rejects_on_poisoned_ordinal_even_via_zero_row_early_return() {
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let k = empty_buf(ordinal, vec![0], 0);
        let v = empty_buf(ordinal, vec![0], 0);
        let mut kp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let mut vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let result = cuda.paged_kv_append(&k, &v, &mut kp, &mut vp, &[], &paged_layout());
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では 0 行の早期 return も fail-closed に拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn paged_kv_append_rejects_stale_generation_of_pool_even_via_zero_row_early_return() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let k = empty_buf(ordinal, vec![0], 0);
        let v = empty_buf(ordinal, vec![0], 0);
        let mut kp = empty_buf(ordinal, vec![1, 1, 1], 1);
        let mut vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let result = cuda.paged_kv_append(&k, &v, &mut kp, &mut vp, &[], &paged_layout());
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代のプールは 0 行の早期 return でも StaleDeviceGeneration で拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn paged_kv_append_rejects_device_mismatch_and_invalid_arguments_before_ffi() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let k = empty_buf(ordinal, vec![1], 0);
        let v = empty_buf(ordinal, vec![1], 0);
        let mut kp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let mut vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        // デバイス不一致（CPU）。
        let cpu_k = DeviceBuffer::new(Device::Cpu, vec![1], Box::new(EmptyHandle));
        let r = cuda.paged_kv_append(&cpu_k, &v, &mut kp, &mut vp, &[0], &paged_layout());
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        // 範囲外スロット・重複スロットは検証関数が FFI より前に拒否する。
        let r = cuda.paged_kv_append(&k, &v, &mut kp, &mut vp, &[1], &paged_layout());
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        let r = cuda.paged_kv_append(&k, &v, &mut kp, &mut vp, &[u32::MAX], &paged_layout());
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
    }

    fn paged_args(batch: usize) -> PagedAttentionArgs {
        PagedAttentionArgs::new(paged_layout(), batch, 1, 1, 1, 1.0).expect("args")
    }

    #[test]
    fn paged_attention_forward_rejects_on_poisoned_ordinal_even_via_empty_batch_early_return() {
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let q = empty_buf(ordinal, vec![0, 1, 1], 0);
        let kp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let result = cuda.paged_attention_forward(&q, &kp, &vp, &[], &[], &paged_args(0));
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では batch 0 の早期 return も fail-closed に拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn paged_attention_forward_rejects_stale_generation_of_q_even_via_empty_batch_early_return() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let q = empty_buf(ordinal, vec![0, 1, 1], 1);
        let kp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let result = cuda.paged_attention_forward(&q, &kp, &vp, &[], &[], &paged_args(0));
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代の q は batch 0 の早期 return でも StaleDeviceGeneration で拒否されるはず: {result:?}"
        );
    }

    #[test]
    fn paged_attention_forward_rejects_device_mismatch_and_invalid_arguments_before_ffi() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let q = empty_buf(ordinal, vec![1, 1, 1], 0);
        let kp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let vp = empty_buf(ordinal, vec![1, 1, 1], 0);
        let cpu_q = DeviceBuffer::new(Device::Cpu, vec![1, 1, 1], Box::new(EmptyHandle));
        let r = cuda.paged_attention_forward(&cpu_q, &kp, &vp, &[0], &[1], &paged_args(1));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        // 番兵・範囲外ブロック ID・範囲外 seq_len は検証関数が FFI より前に拒否する。
        for (tables, lens) in [([u32::MAX], [1u32]), ([1], [1]), ([0], [2])] {
            let r = cuda.paged_attention_forward(&q, &kp, &vp, &tables, &lens, &paged_args(1));
            assert!(
                matches!(r, Err(BackendError::InvalidArgument(_))),
                "{tables:?} {lens:?}: {r:?}"
            );
        }
    }

    // ---------------------------------------------------------------
    // `CudaBackendOps::linear_forward_device`（イシュー #1216）の CI 実行
    // 可能な回帰テスト（実機不要）。`gemm_resident_rhs` の同種テスト
    // （poison／stale generation／DeviceMismatch）と同じ手法・同じ専用
    // ordinal 払い出し方針。
    // ---------------------------------------------------------------

    /// poison 済み ordinal では `m == 0 || n == 0` の早期 return 分岐も
    /// fail-closed に拒否されるはず（`gemm_resident_rhs` の同種テストと
    /// 同じ理由。`a` の世代検査対象追加〈本メソッド固有〉があっても
    /// poison 検査自体は変わらないことを確認する）。
    #[test]
    fn linear_forward_device_rejects_on_poisoned_ordinal_even_via_trivial_empty_shape_early_return()
    {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();

        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(sticky_driver_error())),
        );
        drop(token);

        let cuda = CudaBackendOps::new(ordinal);
        // `a` は `[m, k] = [1, 1]`（k != 0 のため k==0 分岐は通らない）。
        let a_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1, 1], Box::new(EmptyHandle));
        // `w` は `[k, n] = [1, 0]`（n == 0 のため対象の早期 return 分岐へ
        // 到達する）。
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.linear_forward_device(&a_buffer, w, None, Activation::None);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では n == 0 の早期 return 分岐も fail-closed に              拒否されるはず: {result:?}"
        );
    }

    /// 旧世代の `w` ビューは空 shape の早期 return でも
    /// `StaleDeviceGeneration` で拒否されるはず（`gemm_resident_rhs` の
    /// 同種テストと同じ理由）。
    #[test]
    fn linear_forward_device_rejects_stale_generation_of_w_even_via_trivial_empty_shape_early_return()
     {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        assert_eq!(
            context_cache::current_generation(ordinal),
            0,
            "新規 ordinal の現行世代は既定 0 のはず"
        );

        let cuda = CudaBackendOps::new(ordinal);
        let a_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1, 1], Box::new(EmptyHandle));
        // `w` を現行世代（0）とは異なる世代（1）でスタンプする。
        let w_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1],
            Box::new(EmptyHandle),
            1,
        );
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.linear_forward_device(&a_buffer, w, None, Activation::None);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 w ビューは空 shape の早期 return でも StaleDeviceGeneration で              拒否されるはず: {result:?}"
        );
    }

    /// `a` 自体が旧世代（呼び出しを跨いで生存する常駐バッファという本
    /// メソッド固有の性質）でも、空 shape の早期 return で
    /// `StaleDeviceGeneration` により拒否されるはず（`gemm_resident_rhs`
    /// は `a` を世代検査対象にしないため存在しない、本メソッド固有の
    /// 回帰テスト。doc comment「世代検査の対象に `a` を含む」参照）。
    #[test]
    fn linear_forward_device_rejects_stale_generation_of_a_even_via_trivial_empty_shape_early_return()
     {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        assert_eq!(
            context_cache::current_generation(ordinal),
            0,
            "新規 ordinal の現行世代は既定 0 のはず"
        );

        let cuda = CudaBackendOps::new(ordinal);
        // `a` を現行世代（0）とは異なる世代（1）でスタンプする。
        let a_buffer = DeviceBuffer::new_with_generation(
            Device::Cuda(ordinal),
            vec![1, 1],
            Box::new(EmptyHandle),
            1,
        );
        // `w` は `[k, n] = [1, 0]`（n == 0 のため早期 return 分岐へ到達）。
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 0]).expect("view construction succeeds");

        let result = cuda.linear_forward_device(&a_buffer, w, None, Activation::None);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代 a バッファは空 shape の早期 return でも StaleDeviceGeneration で              拒否されるはず: {result:?}"
        );
    }

    /// CPU バッファ（`Device::Cpu`）を `a` に渡すと driver へ触れる前に
    /// `DeviceMismatch` で拒否されるはず（`build-no-cuda-toolkit` ジョブ
    /// でも実行可能。実機不要）。
    #[test]
    fn linear_forward_device_rejects_device_mismatch_on_a() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        // `a` は CPU デバイスのバッファ（driver へ触れる前に拒否される
        // ことを確認するのが目的のため、CudaBufferHandle である必要は
        // ない）。
        let a_buffer = DeviceBuffer::new(Device::Cpu, vec![1, 1], Box::new(EmptyHandle));
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 1]).expect("view construction succeeds");

        let result = cuda.linear_forward_device(&a_buffer, w, None, Activation::None);
        assert!(
            matches!(result, Err(BackendError::DeviceMismatch)),
            "CPU デバイスの a は DeviceMismatch で拒否されるはず: {result:?}"
        );
    }

    // ---------------------------------------------------------------
    // `CudaBackendOps::conv2d_forward_device_tracked`（イシュー #4502）の、driver に触れない
    // 検査のテスト（CI で実行可能。実機の bit 比較は #4509・facade の `#[ignore]` テスト）。
    // ---------------------------------------------------------------

    fn conv_params_2x2() -> Conv2dParams {
        Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap()
    }

    /// 検査は driver へ触れる前に済む。戻り値は `conv2d_forward_device_tracked` の結果。
    fn conv_forward_with(
        ordinal: usize,
        input: &DeviceBuffer<f32>,
        w_shape: &[usize],
        bias_shape: Option<&[usize]>,
        act: Activation,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let cuda = CudaBackendOps::new(ordinal);
        let w_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buf, 0, w_shape).expect("weight view");
        let b_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let bias = bias_shape.map(|s| DeviceBufferView::new(&b_buf, 0, s).expect("bias view"));
        let token = DispatchFailureCell::default();
        cuda.conv2d_forward_device_tracked(input, w, bias, &conv_params_2x2(), act, &token)
    }

    #[test]
    fn conv2d_forward_device_rejects_device_mismatch_before_driver() {
        let ordinal = unique_test_ordinal();
        let cpu_in = DeviceBuffer::new(Device::Cpu, vec![1, 1, 3, 3], Box::new(EmptyHandle));
        let r = conv_forward_with(ordinal, &cpu_in, &[1, 1, 2, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        let other = unique_test_ordinal();
        let x = empty_buf(other, vec![1, 1, 3, 3], 0);
        let r = conv_forward_with(ordinal, &x, &[1, 1, 2, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    #[test]
    fn conv2d_forward_device_rejects_unsupported_activation_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        for act in [Activation::Gelu, Activation::Tanh, Activation::Sigmoid] {
            let r = conv_forward_with(ordinal, &x, &[1, 1, 2, 2], None, act);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "{act:?}: {r:?}"
            );
        }
    }

    /// #4563 R6: `k_g == 0`（cin/groups == 0）で出力が空でないときは、driver に触れる前に `Unsupported`。
    #[test]
    fn conv2d_forward_device_rejects_zero_k_g_before_driver() {
        assert!(conv_k_g_is_zero(&[1, 0, 2, 2], [2, 2]));
        assert!(!conv_k_g_is_zero(&[1, 1, 2, 2], [2, 2]));
        assert!(!conv_k_g_is_zero(&[1, usize::MAX, 2, 2], [2, 2]));
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 0, 3, 3], 0);
        let r = conv_forward_with(ordinal, &x, &[1, 0, 2, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
    }

    #[test]
    fn conv2d_forward_device_rejects_bad_shapes_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        // weight の rank 不一致。
        let r = conv_forward_with(ordinal, &x, &[1, 1, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // weight の kernel が params と不一致。
        let r = conv_forward_with(ordinal, &x, &[1, 1, 3, 3], None, Activation::None);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // weight の入力チャネルが groups と不一致。
        let r = conv_forward_with(ordinal, &x, &[1, 2, 2, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // bias の shape が [Cout] でない。
        let r = conv_forward_with(ordinal, &x, &[2, 1, 2, 2], Some(&[3]), Activation::Relu);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // 入力 rank 不一致。
        let x3 = empty_buf(ordinal, vec![1, 3, 3], 0);
        let r = conv_forward_with(ordinal, &x3, &[1, 1, 2, 2], None, Activation::None);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    }

    /// poison 済み ordinal では出力 0 要素の早期 return も fail-closed に拒否される。
    #[test]
    fn conv2d_forward_device_rejects_on_poisoned_ordinal_even_via_empty_output() {
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let x = empty_buf(ordinal, vec![0, 1, 3, 3], 0);
        let r = conv_forward_with(ordinal, &x, &[1, 1, 2, 2], None, Activation::None);
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
    }

    /// 旧世代の入力バッファは出力 0 要素の早期 return でも `StaleDeviceGeneration` で拒否される。
    #[test]
    fn conv2d_forward_device_rejects_stale_generation_even_via_empty_output() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![0, 1, 3, 3], 1);
        let r = conv_forward_with(ordinal, &x, &[1, 1, 2, 2], None, Activation::None);
        assert!(
            matches!(r, Err(BackendError::StaleDeviceGeneration { .. })),
            "{r:?}"
        );
    }

    // ---------------------------------------------------------------
    // `CudaBackendOps::conv2d_backward_{weight,input}_device_tracked`（イシュー #4503）の、driver に
    // 触れない検査のテスト（CI で実行可能。実機の bit 比較は #4509・`tests/conv2d_backward_device_real_device.rs`）。
    // 検査はいずれも書き込み・driver 呼び出しより前に済む（`Err` のとき grad・出力は変わらない）。
    // ---------------------------------------------------------------

    /// dW・db の入口。`g_off` は `g` の view の offset（`g` の裏のバッファは numel 64）。
    fn conv_bw_weight_with(
        ordinal: usize,
        input: &DeviceBuffer<f32>,
        g_shape: &[usize],
        g_off: usize,
        grad: &mut DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
    ) -> Result<(), BackendError> {
        let cuda = CudaBackendOps::new(ordinal);
        let g_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let g = DeviceBufferView::new(&g_buf, g_off, g_shape).expect("g view");
        let in_view = DeviceBufferView::new(input, 0, input.shape()).expect("input view");
        let token = DispatchFailureCell::default();
        cuda.conv2d_backward_weight_device_tracked(
            in_view,
            g,
            &conv_params_2x2(),
            grad,
            offsets,
            &token,
        )
    }

    /// dX の入口。`w_shape` の重みと `g`（offset `g_off`）から `input_shape` の dX を求める。
    fn conv_bw_input_with(
        ordinal: usize,
        w_shape: &[usize],
        g_shape: &[usize],
        g_off: usize,
        input_shape: &[usize],
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        let cuda = CudaBackendOps::new(ordinal);
        let w_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buf, 0, w_shape).expect("weight view");
        let g_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let g = DeviceBufferView::new(&g_buf, g_off, g_shape).expect("g view");
        let token = DispatchFailureCell::default();
        cuda.conv2d_backward_input_device_tracked(w, g, input_shape, &conv_params_2x2(), &token)
    }

    #[test]
    fn conv2d_backward_weight_device_rejects_device_mismatch_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        let mut cpu_grad = DeviceBuffer::new(Device::Cpu, vec![32], Box::new(EmptyHandle));
        let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 2, 2], 0, &mut cpu_grad, (0, None));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        let cpu_x = DeviceBuffer::new(Device::Cpu, vec![1, 1, 3, 3], Box::new(EmptyHandle));
        let mut grad = empty_buf(ordinal, vec![32], 0);
        let r = conv_bw_weight_with(ordinal, &cpu_x, &[1, 1, 2, 2], 0, &mut grad, (0, None));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    #[test]
    fn conv2d_backward_weight_device_rejects_bad_shapes_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        let mut grad = empty_buf(ordinal, vec![32], 0);
        // g の空間形状が conv の出力と不一致。
        let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 3, 3], 0, &mut grad, (0, None));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // g の rank 不一致。
        let r = conv_bw_weight_with(ordinal, &x, &[1, 4], 0, &mut grad, (0, None));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // 入力 rank 不一致。
        let x3 = empty_buf(ordinal, vec![1, 3, 3], 0);
        let r = conv_bw_weight_with(ordinal, &x3, &[1, 1, 2, 2], 0, &mut grad, (0, None));
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    }

    #[test]
    fn conv2d_backward_weight_device_rejects_bad_grad_ranges_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        let mut grad = empty_buf(ordinal, vec![32], 0);
        // numel(W) = 4・Cout = 1。範囲外・usize overflow・dW と db の重なり。
        for offsets in [
            (30usize, None),
            (usize::MAX, None),
            (0, Some(32)),
            (0, Some(usize::MAX)),
            (0, Some(2)),
            (3, Some(3)),
        ] {
            let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 2, 2], 0, &mut grad, offsets);
            assert!(
                matches!(r, Err(BackendError::InvalidArgument(_))),
                "{offsets:?}: {r:?}"
            );
        }
        // 隣接（重ならない）範囲は検査を通り、次の検査（ハンドル型）で止まる。
        let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 2, 2], 0, &mut grad, (0, Some(4)));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    /// `P`・`K_g` とも 4 の倍数（Pipeline）で `g` の offset が 4 の倍数でない構成は `Unsupported`。
    #[test]
    fn conv2d_backward_weight_device_rejects_unaligned_g_before_driver() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![1, 1, 3, 3], 0);
        let mut grad = empty_buf(ordinal, vec![32], 0);
        for off in [1usize, 2, 3] {
            let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 2, 2], off, &mut grad, (0, None));
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "off={off}: {r:?}"
            );
        }
        // 整列した offset は拒否されず、次の検査（ハンドル型）へ進む。
        let r = conv_bw_weight_with(ordinal, &x, &[1, 1, 2, 2], 4, &mut grad, (0, None));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    /// 空形状（`N == 0`）でも poison・古い世代は fail-closed に拒否される。
    #[test]
    fn conv2d_backward_weight_device_rejects_poison_and_stale_even_via_empty_batch() {
        let ordinal = unique_test_ordinal();
        let x = empty_buf(ordinal, vec![0, 1, 3, 3], 1);
        let mut grad = empty_buf(ordinal, vec![32], 0);
        let r = conv_bw_weight_with(ordinal, &x, &[0, 1, 2, 2], 0, &mut grad, (0, None));
        assert!(
            matches!(r, Err(BackendError::StaleDeviceGeneration { .. })),
            "{r:?}"
        );
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let x = empty_buf(ordinal, vec![0, 1, 3, 3], 0);
        let mut grad = empty_buf(ordinal, vec![32], 0);
        let r = conv_bw_weight_with(ordinal, &x, &[0, 1, 2, 2], 0, &mut grad, (0, None));
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
    }

    #[test]
    fn conv2d_backward_input_device_rejects_device_mismatch_and_bad_shapes_before_driver() {
        let ordinal = unique_test_ordinal();
        let cpu_w = DeviceBuffer::new(Device::Cpu, vec![64], Box::new(EmptyHandle));
        let g_buf = DeviceBuffer::new(Device::Cuda(ordinal), vec![64], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&cpu_w, 0, &[1, 1, 2, 2]).expect("w");
        let g = DeviceBufferView::new(&g_buf, 0, &[1, 1, 2, 2]).expect("g");
        let token = DispatchFailureCell::default();
        let cuda = CudaBackendOps::new(ordinal);
        let r = cuda.conv2d_backward_input_device_tracked(
            w,
            g,
            &[1, 1, 3, 3],
            &conv_params_2x2(),
            &token,
        );
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        // weight の rank 不一致。
        let r = conv_bw_input_with(ordinal, &[1, 1, 2], &[1, 1, 2, 2], 0, &[1, 1, 3, 3]);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // weight の kernel が params と不一致。
        let r = conv_bw_input_with(ordinal, &[1, 1, 3, 3], &[1, 1, 2, 2], 0, &[1, 1, 3, 3]);
        assert!(matches!(r, Err(BackendError::InvalidArgument(_))), "{r:?}");
        // g の空間形状が不一致。
        let r = conv_bw_input_with(ordinal, &[1, 1, 2, 2], &[1, 1, 3, 3], 0, &[1, 1, 3, 3]);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
        // 入力 shape の rank 不一致。
        let r = conv_bw_input_with(ordinal, &[1, 1, 2, 2], &[1, 1, 2, 2], 0, &[1, 3, 3]);
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    }

    /// `P`・`Cout_g` とも 4 の倍数（Pipeline）で `g` の offset が 4 の倍数でない構成は `Unsupported`。
    #[test]
    fn conv2d_backward_input_device_rejects_unaligned_g_before_driver() {
        let ordinal = unique_test_ordinal();
        // Cout = 4・Cin = 4・kernel 2x2・入力 3x3 → g [1, 4, 2, 2]（numel 16。P = 4・Cout_g = 4）。
        for off in [1usize, 2, 3] {
            let r = conv_bw_input_with(ordinal, &[4, 4, 2, 2], &[1, 4, 2, 2], off, &[1, 4, 3, 3]);
            assert!(
                matches!(r, Err(BackendError::Unsupported(_))),
                "off={off}: {r:?}"
            );
        }
        let r = conv_bw_input_with(ordinal, &[4, 4, 2, 2], &[1, 4, 2, 2], 4, &[1, 4, 3, 3]);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    /// 空形状（`N == 0`）でも poison は fail-closed に拒否される。
    #[test]
    fn conv2d_backward_input_device_rejects_poison_even_via_empty_batch() {
        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let r = conv_bw_input_with(ordinal, &[1, 1, 2, 2], &[0, 1, 2, 2], 0, &[0, 1, 3, 3]);
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
    }

    /// `i32` に収まらない形状は `Unsupported`、overflow は `ElementCountOverflow`（ホストへ落とさない）。
    #[test]
    fn conv_backward_check_sizes_maps_limits_to_typed_errors() {
        let ok = conv_backward_check_sizes(
            "t",
            &[1, 1, 3, 3],
            &[1, 1, 2, 2],
            &[1, 1, 2, 2],
            &[1, 1, 4, 4],
        );
        assert_eq!(ok.unwrap(), 4);
        let r = conv_backward_check_sizes(
            "t",
            &[1, 1, 100_000, 100_000],
            &[1, 1, 99_999, 99_999],
            &[1, 1, 2, 2],
            &[1, 1, 4, 99_999 * 99_999],
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        let r = conv_backward_check_sizes(
            "t",
            &[usize::MAX, 2, 3, 3],
            &[1, 1, 2, 2],
            &[1, 1, 2, 2],
            &[1, 1, 4, 4],
        );
        assert!(
            matches!(
                r,
                Err(BackendError::ShapeMismatch(
                    ShapeError::ElementCountOverflow
                ))
            ),
            "{r:?}"
        );
    }

    /// `w` が別 ordinal（別 GPU）のバッファの場合も `DeviceMismatch` で
    /// 拒否されるはず（実機不要）。
    #[test]
    fn linear_forward_device_rejects_device_mismatch_on_w() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let other_ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1, 1], Box::new(EmptyHandle));
        let w_buffer =
            DeviceBuffer::new(Device::Cuda(other_ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 1]).expect("view construction succeeds");

        let result = cuda.linear_forward_device(&a_buffer, w, None, Activation::None);
        assert!(
            matches!(result, Err(BackendError::DeviceMismatch)),
            "別 ordinal の w は DeviceMismatch で拒否されるはず: {result:?}"
        );
    }

    /// イシュー #3205: `linear_forward_device_into_tracked` は `out` が別デバイスなら
    /// driver へ触れる前に `DeviceMismatch` で拒否する（実機不要）。
    #[test]
    fn linear_forward_device_into_rejects_device_mismatch_on_out() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a = DeviceBuffer::new(Device::Cuda(ordinal), vec![1, 1], Box::new(EmptyHandle));
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 1]).expect("view");
        let mut out = DeviceBuffer::new(Device::Cpu, vec![1, 1], Box::new(EmptyHandle));
        let token = DispatchFailureCell::new();
        let r = cuda.linear_forward_device_into_tracked(
            &a,
            w,
            None,
            Activation::None,
            &mut out,
            &token,
        );
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
    }

    /// イシュー #3205: `out` の shape が `[m, n]` と違えば `ShapeMismatch` で拒否する（実機不要）。
    #[test]
    fn linear_forward_device_into_rejects_shape_mismatch_on_out() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a = DeviceBuffer::new(Device::Cuda(ordinal), vec![1, 1], Box::new(EmptyHandle));
        let w_buffer = DeviceBuffer::new(Device::Cuda(ordinal), vec![1], Box::new(EmptyHandle));
        let w = DeviceBufferView::new(&w_buffer, 0, &[1, 1]).expect("view");
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![2, 2], Box::new(EmptyHandle));
        let token = DispatchFailureCell::new();
        let r = cuda.linear_forward_device_into_tracked(
            &a,
            w,
            None,
            Activation::None,
            &mut out,
            &token,
        );
        assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{r:?}");
    }

    // ---------------------------------------------------------------
    // `CudaBackendOps::gemm_fp32_strict_into`／`_tracked`（イシュー
    // #1559）の CI 実行可能な回帰テスト（実機不要）。境界検査
    // （`DeviceMismatch`／`InvalidArgument`）はいずれも driver 呼び出し
    // より前の host-only チェックのため、`EmptyHandle`（`CudaBufferHandle`
    // ではないダミーハンドル）を渡した `out` でも検証できる
    // （`gemm_resident_rhs` 等の同種テストと同じ手法）。
    // ---------------------------------------------------------------

    /// `out.device()` が `self.ordinal` と一致しない場合、shape・offset
    /// 検証やカーネル起動を一切行わず `DeviceMismatch` を返すはず
    /// （driver に一切触れない host-only チェック。`gemm_fp32_strict_into_impl`
    /// 実装順序の先頭。`EmptyHandle` を渡しても downcast まで到達しない
    /// ため安全に検証できる）。
    #[test]
    fn gemm_fp32_strict_into_rejects_wrong_device_out() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let other_ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);

        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out =
            DeviceBuffer::new(Device::Cuda(other_ordinal), vec![4], Box::new(EmptyHandle));

        let result = cuda.gemm_fp32_strict_into(&a, &b, &mut out, 0);
        assert!(
            matches!(result, Err(BackendError::DeviceMismatch)),
            "別 ordinal の out は DeviceMismatch で拒否されるはず: {result:?}"
        );
    }

    /// `out_offset + m*n` が `out.numel()` を超える場合、driver に触れず
    /// `InvalidArgument` を返すはず（REQ-8・OWASP A03。カーネル起動より
    /// 前の境界検査）。
    #[test]
    fn gemm_fp32_strict_into_rejects_out_of_range_offset() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);

        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        // m*n == 4 だが `out` は 3 要素分しか確保しないため
        // `out_offset(0) + 4 > 3` で拒否されるはず。
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![3], Box::new(EmptyHandle));

        let result = cuda.gemm_fp32_strict_into(&a, &b, &mut out, 0);
        assert!(
            matches!(result, Err(BackendError::InvalidArgument(_))),
            "out_offset + m*n が out.numel() を超える場合は InvalidArgument で             拒否されるはず: {result:?}"
        );
    }

    /// `out_offset` が `usize::MAX` 等で `checked_add` オーバーフローする
    /// 場合も、driver に触れず `InvalidArgument` を返すはず。
    #[test]
    fn gemm_fp32_strict_into_rejects_offset_overflow() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);

        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));

        let result = cuda.gemm_fp32_strict_into(&a, &b, &mut out, usize::MAX);
        assert!(
            matches!(result, Err(BackendError::InvalidArgument(_))),
            "out_offset + m*n が usize でオーバーフローする場合は InvalidArgument で             拒否されるはず: {result:?}"
        );
    }

    // -----------------------------------------------------------------
    // bias 勾配縮約の範囲検証・ホスト参照（イシュー #3204。driver 不要）
    // -----------------------------------------------------------------

    fn is_invalid_arg<T: std::fmt::Debug>(r: Result<T, BackendError>) -> bool {
        matches!(r, Err(BackendError::InvalidArgument(_)))
    }

    /// MSE デバイス版（#3222）: device 不一致は driver に触れず拒否（forward・backward）。
    #[test]
    fn mse_device_rejects_wrong_device() {
        use fandhe_ai_tensor_core::MseReduction;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let p = DeviceBuffer::<f32>::new(Device::Cuda(ordinal), vec![4], Box::new(EmptyHandle));
        let t = DeviceBuffer::<f32>::new(
            Device::Cuda(unique_test_ordinal()),
            vec![4],
            Box::new(EmptyHandle),
        );
        assert!(matches!(
            cuda.mse_loss_device(&p, &t, MseReduction::Mean),
            Err(BackendError::DeviceMismatch)
        ));
        assert!(matches!(
            cuda.mse_loss_backward_device(&p, &t, 1.0),
            Err(BackendError::DeviceMismatch)
        ));
    }

    /// shape 不一致と numel の `i32::MAX` 超過は driver 前に型付きエラー。
    #[test]
    fn mse_device_rejects_shape_and_numel_violations_before_driver() {
        use fandhe_ai_tensor_core::MseReduction;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let p = DeviceBuffer::<f32>::new(dev, vec![2, 3], Box::new(EmptyHandle));
        let t = DeviceBuffer::<f32>::new(dev, vec![3, 2], Box::new(EmptyHandle));
        assert!(matches!(
            cuda.mse_loss_device(&p, &t, MseReduction::Sum),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cuda.mse_loss_backward_device(&p, &t, 1.0),
            Err(BackendError::ShapeMismatch(_))
        ));

        let big = (i32::MAX as usize) + 1;
        let p = DeviceBuffer::<f32>::new(dev, vec![big], Box::new(EmptyHandle));
        let t = DeviceBuffer::<f32>::new(dev, vec![big], Box::new(EmptyHandle));
        assert!(is_invalid_arg(cuda.mse_loss_device(
            &p,
            &t,
            MseReduction::Mean
        )));
        assert!(is_invalid_arg(cuda.mse_loss_backward_device(&p, &t, 1.0)));
        // usize を超える shape の積も panic せず拒否する。
        let p = DeviceBuffer::<f32>::new(dev, vec![usize::MAX, 2], Box::new(EmptyHandle));
        let t = DeviceBuffer::<f32>::new(dev, vec![usize::MAX, 2], Box::new(EmptyHandle));
        assert!(is_invalid_arg(cuda.mse_loss_device(
            &p,
            &t,
            MseReduction::Mean
        )));
    }

    /// Embedding デバイス版（#4506）: driver 前の拒否（rank・語彙が空・`padding_idx`・grad 範囲・offset の
    /// overflow・device 不一致・別型ハンドル）。いずれも書き込み・起動より前に型付きエラーになる。
    #[test]
    fn embedding_device_rejects_before_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{DeviceMatrixLayout, EmbeddingGradTarget};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::default();
        let mk = |shape: Vec<usize>| DeviceBuffer::<f32>::new(dev, shape, Box::new(EmptyHandle));
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }
        let tgt = |offset, num_embeddings, padding_idx| EmbeddingGradTarget {
            offset,
            num_embeddings,
            padding_idx,
        };

        // forward: rank。
        let (ids, w) = (mk(vec![3]), mk(vec![4, 2]));
        assert!(matches!(
            cuda.embedding_forward_device_tracked(view(&mk(vec![3, 1])), view(&w), &token),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cuda.embedding_forward_device_tracked(view(&ids), view(&mk(vec![8])), &token),
            Err(BackendError::ShapeMismatch(_))
        ));
        // forward: 語彙が空で行がある（D によらず InvalidArgument）。
        for d in [0usize, 2] {
            assert!(matches!(
                cuda.embedding_forward_device_tracked(view(&ids), view(&mk(vec![0, d])), &token),
                Err(BackendError::InvalidArgument(_))
            ));
        }
        // forward: device 不一致・別型ハンドル（`EmptyHandle` は CUDA のハンドルではない）。
        let other = DeviceBuffer::<f32>::new(
            Device::Cuda(unique_test_ordinal()),
            vec![3],
            Box::new(EmptyHandle),
        );
        assert!(matches!(
            cuda.embedding_forward_device_tracked(view(&other), view(&w), &token),
            Err(BackendError::DeviceMismatch)
        ));
        assert!(matches!(
            cuda.embedding_forward_device_tracked(view(&ids), view(&w), &token),
            Err(BackendError::DeviceMismatch)
        ));

        // backward: grad 範囲の検査（範囲外・offset の overflow・padding_idx）は書き込み前。
        let (g, mut grad) = (mk(vec![3, 2]), mk(vec![8]));
        let rm = DeviceMatrixLayout::RowMajor;
        for (target, what) in [
            (tgt(1, 4, None), "range exceeds"),
            (tgt(usize::MAX, 4, None), "offset overflow"),
            (tgt(0, 4, Some(4)), "padding_idx"),
        ] {
            assert!(
                matches!(
                    cuda.embedding_backward_device_tracked(
                        view(&ids),
                        view(&g),
                        rm,
                        target,
                        &mut grad,
                        &token
                    ),
                    Err(BackendError::InvalidArgument(_))
                ),
                "{what}"
            );
        }
        // backward: 語彙が空で行がある。
        assert!(matches!(
            cuda.embedding_backward_device_tracked(
                view(&ids),
                view(&g),
                rm,
                tgt(0, 0, None),
                &mut grad,
                &token
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        // backward: g の論理形が ids の行数と合わない。
        assert!(matches!(
            cuda.embedding_backward_device_tracked(
                view(&ids),
                view(&mk(vec![4, 2])),
                rm,
                tgt(0, 4, None),
                &mut grad,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        // backward: 別型ハンドル。
        assert!(matches!(
            cuda.embedding_backward_device_tracked(
                view(&ids),
                view(&g),
                rm,
                tgt(0, 4, None),
                &mut grad,
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
    }

    /// CrossEntropy デバイス版（#4364）: driver 前の拒否（device・rank・targets shape・空形状・
    /// overflow・`i32::MAX` 超・`out` shape）。確保版・`_into` 版の 4 入口すべてで型付きエラーになる。
    #[test]
    fn cross_entropy_device_rejects_before_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::default();
        let mk = |shape: Vec<usize>| DeviceBuffer::<f32>::new(dev, shape, Box::new(EmptyHandle));

        // device 不一致。
        let other = DeviceBuffer::<f32>::new(
            Device::Cuda(unique_test_ordinal()),
            vec![2],
            Box::new(EmptyHandle),
        );
        let l = mk(vec![2, 3]);
        assert!(matches!(
            cuda.cross_entropy_loss_device_tracked(&l, &other, &token),
            Err(BackendError::DeviceMismatch)
        ));
        // rank・targets shape。
        let t = mk(vec![2]);
        assert!(matches!(
            cuda.cross_entropy_loss_device_tracked(&mk(vec![6]), &t, &token),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cuda.cross_entropy_loss_backward_device_tracked(&l, &mk(vec![3]), 1.0, &token),
            Err(BackendError::ShapeMismatch(_))
        ));
        // 空形状は確保版・`_into` 版とも Unsupported。
        let empty_l = mk(vec![0, 3]);
        let empty_t = mk(vec![0]);
        let mut out = mk(vec![]);
        let mut dout = mk(vec![0, 3]);
        assert!(matches!(
            cuda.cross_entropy_loss_device_tracked(&empty_l, &empty_t, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            cuda.cross_entropy_loss_device_into_tracked(&empty_l, &empty_t, &mut out, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            cuda.cross_entropy_loss_backward_device_tracked(&empty_l, &empty_t, 1.0, &token),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            cuda.cross_entropy_loss_backward_device_into_tracked(
                &empty_l, &empty_t, 1.0, &mut dout, &token
            ),
            Err(BackendError::Unsupported(_))
        ));
        // overflow・i32::MAX 超。
        let ov_l = mk(vec![usize::MAX, 2]);
        let ov_t = mk(vec![usize::MAX]);
        assert!(matches!(
            cuda.cross_entropy_loss_device_tracked(&ov_l, &ov_t, &token),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // 32 ビット `usize` でも積が収まり `i32::MAX` だけを超える形状。
        let big_l = mk(vec![1, i32::MAX as usize + 1]);
        let big_t = mk(vec![1]);
        assert!(is_invalid_arg(
            cuda.cross_entropy_loss_backward_device_tracked(&big_l, &big_t, 1.0, &token)
        ));
        // `out` の shape 不一致（forward は `[]`、backward は logits と同 shape）。
        let mut bad_out = mk(vec![1]);
        assert!(matches!(
            cuda.cross_entropy_loss_device_into_tracked(&l, &t, &mut bad_out, &token),
            Err(BackendError::ShapeMismatch(_))
        ));
        let mut bad_dout = mk(vec![3, 2]);
        assert!(matches!(
            cuda.cross_entropy_loss_backward_device_into_tracked(
                &l,
                &t,
                1.0,
                &mut bad_dout,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// scale 起因（`scale must be finite`）の `InvalidArgument` だけを真とする（EmptyHandle 起因の
    /// 別の `InvalidArgument` と区別するため）。
    fn is_scale_err<T>(r: Result<T, BackendError>) -> bool {
        matches!(r, Err(BackendError::InvalidArgument(m)) if m.contains("scale must be finite"))
    }

    /// CrossEntropy backward の非有限 `scale`（#4364・契約: #4365）: 既存の検査（空形状・out 形状）が先で、
    /// それらを通った入力だけが driver 前に scale 起因の `InvalidArgument` になる（確保版・`_into` 版）。
    #[test]
    fn cross_entropy_backward_rejects_non_finite_scale_without_touching_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::default();
        let mk = |shape: Vec<usize>| DeviceBuffer::<f32>::new(dev, shape, Box::new(EmptyHandle));
        let l = mk(vec![2, 3]);
        let t = mk(vec![2]);
        // 対照: 有限の scale は scale 検査を通る。driver に触れない純粋関数で確かめる（公開入口は
        // 有限 scale だと driver の動的ロードへ進み、CUDA 非搭載環境で挙動が変わるため呼ばない）。
        for finite in [1.0, 0.0, -0.0, -0.5, f32::from_bits(1), f32::MAX, -f32::MAX] {
            assert!(
                validate_cross_entropy_scale(finite, "t").is_ok(),
                "{finite}"
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                is_scale_err(validate_cross_entropy_scale(bad, "t")),
                "{bad}"
            );
        }
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(is_scale_err(
                cuda.cross_entropy_loss_backward_device_tracked(&l, &t, scale, &token)
            ));
            // out の型検査（#4463）は scale 検査より前になったため、正規の空 CUDA ハンドルを渡す。
            let mut out = empty_cuda_buffer(ordinal, &[2, 3]);
            assert!(is_scale_err(
                cuda.cross_entropy_loss_backward_device_into_tracked(
                    &l, &t, scale, &mut out, &token
                )
            ));
            // 既存の検査が先: 空形状は Unsupported、out 形状違いは ShapeMismatch。
            assert!(matches!(
                cuda.cross_entropy_loss_backward_device_tracked(
                    &mk(vec![0, 3]),
                    &mk(vec![0]),
                    scale,
                    &token
                ),
                Err(BackendError::Unsupported(_))
            ));
            let mut bad_out = mk(vec![3, 2]);
            assert!(matches!(
                cuda.cross_entropy_loss_backward_device_into_tracked(
                    &l,
                    &t,
                    scale,
                    &mut bad_out,
                    &token
                ),
                Err(BackendError::ShapeMismatch(_))
            ));
        }
    }

    /// poison 済み ordinal は空形状でも `DeviceContextPoisoned`（4 通り）。
    #[test]
    fn mse_device_rejects_poisoned_ordinal_on_empty_shape() {
        use fandhe_ai_tensor_core::MseReduction;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let p = DeviceBuffer::<f32>::new(dev, vec![0, 5], Box::new(EmptyHandle));
        let t = DeviceBuffer::<f32>::new(dev, vec![0, 5], Box::new(EmptyHandle));
        let token = DispatchFailureCell::default();
        let poisoned = |r: Result<DeviceBuffer<f32>, BackendError>| {
            matches!(r, Err(BackendError::DeviceContextPoisoned(_)))
        };
        assert!(poisoned(cuda.mse_loss_device(&p, &t, MseReduction::Mean)));
        assert!(poisoned(cuda.mse_loss_device_tracked(
            &p,
            &t,
            MseReduction::Mean,
            &token
        )));
        assert!(poisoned(cuda.mse_loss_backward_device(&p, &t, 1.0)));
        assert!(poisoned(
            cuda.mse_loss_backward_device_tracked(&p, &t, 1.0, &token)
        ));
    }

    /// 未知でない reduction の係数がホスト版の旧式（Mean=1/n・空=1・Sum=1）と bit 一致。
    #[test]
    fn mse_factor_matches_legacy_formula() {
        use fandhe_ai_tensor_core::MseReduction;
        assert_eq!(
            mse_factor(MseReduction::Mean, 0).unwrap().to_bits(),
            1.0f32.to_bits()
        );
        for n in [1usize, 3, 640, 4099] {
            assert_eq!(
                mse_factor(MseReduction::Mean, n).unwrap().to_bits(),
                (1.0 / n as f32).to_bits()
            );
        }
        assert_eq!(
            mse_factor(MseReduction::Sum, 7).unwrap().to_bits(),
            1.0f32.to_bits()
        );
    }

    /// `relu_backward_mask_device`（#3221）: device 不一致は driver に触れず拒否。
    #[test]
    fn relu_backward_mask_device_rejects_wrong_device() {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let g = DeviceBuffer::new(Device::Cuda(ordinal), vec![2, 2], Box::new(EmptyHandle));
        let m = DeviceBuffer::new(
            Device::Cuda(unique_test_ordinal()),
            vec![2, 2],
            Box::new(EmptyHandle),
        );
        let gv = DeviceBufferView::new(&g, 0, g.shape()).expect("view");
        let mv = DeviceBufferView::new(&m, 0, m.shape()).expect("view");
        let r = cuda.relu_backward_mask_device(gv, DeviceMatrixLayout::RowMajor, mv);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)));
    }

    /// `*_into_tracked` 4 部品（#3252）: `out` のデバイス不一致・shape 不一致は driver に触れず
    /// 型付きエラーで拒否する（A03）。空形状は確保経路へ任せる `Unsupported`。
    #[test]
    fn train_chain_into_tracked_reject_bad_out_before_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{DeviceMatrixLayout, MseReduction};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::new();
        let mk = |d: Device, shape: &[usize]| {
            DeviceBuffer::new(d, shape.to_vec(), Box::new(EmptyHandle))
        };
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }

        let pred = mk(dev, &[2, 3]);
        let target = mk(dev, &[2, 3]);
        let wrong_dev = Device::Cuda(unique_test_ordinal());

        // MSE forward: out は shape []。
        let mut out_bad_dev = mk(wrong_dev, &[]);
        assert!(matches!(
            cuda.mse_loss_device_into_tracked(
                &pred,
                &target,
                MseReduction::Mean,
                &mut out_bad_dev,
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
        let mut out_bad_shape = mk(dev, &[1]);
        assert!(matches!(
            cuda.mse_loss_device_into_tracked(
                &pred,
                &target,
                MseReduction::Mean,
                &mut out_bad_shape,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        // MSE backward: out は pred と同 shape。
        let mut out_bad_shape = mk(dev, &[3, 2]);
        assert!(matches!(
            cuda.mse_loss_backward_device_into_tracked(
                &pred,
                &target,
                1.0,
                &mut out_bad_shape,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        let mut out_bad_dev = mk(wrong_dev, &[2, 3]);
        assert!(matches!(
            cuda.mse_loss_backward_device_into_tracked(
                &pred,
                &target,
                1.0,
                &mut out_bad_dev,
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
        // ReLU マスク: out は論理形（Transposed の g [2,3] なら [3,2]）。
        let (g, mask) = (mk(dev, &[2, 3]), mk(dev, &[3, 2]));
        let mut out_bad_shape = mk(dev, &[2, 3]);
        assert!(matches!(
            cuda.relu_backward_mask_device_into_tracked(
                view(&g),
                DeviceMatrixLayout::Transposed,
                view(&mask),
                &mut out_bad_shape,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        let mut out_bad_dev = mk(wrong_dev, &[3, 2]);
        assert!(matches!(
            cuda.relu_backward_mask_device_into_tracked(
                view(&g),
                DeviceMatrixLayout::Transposed,
                view(&mask),
                &mut out_bad_dev,
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
        // d_input: w [k, n] @ gᵀ（g [m, n] Transposed）→ [k, m]。
        let (w, gg) = (mk(dev, &[4, 3]), mk(dev, &[5, 3]));
        let mut out_bad_shape = mk(dev, &[5, 4]);
        assert!(matches!(
            cuda.gemm_resident_lhs_device_into_tracked(
                view(&w),
                view(&gg),
                DeviceMatrixLayout::Transposed,
                &mut out_bad_shape,
                &token
            ),
            Err(BackendError::ShapeMismatch(_))
        ));
        let mut out_bad_dev = mk(wrong_dev, &[4, 5]);
        assert!(matches!(
            cuda.gemm_resident_lhs_device_into_tracked(
                view(&w),
                view(&gg),
                DeviceMatrixLayout::Transposed,
                &mut out_bad_dev,
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
        assert!(!token.is_set());
    }

    /// 形状違反は driver に触れず型付きエラー（rank 違反・論理形不一致）。
    #[test]
    fn relu_backward_mask_device_rejects_shape_violations_before_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{DeviceMatrixLayout, ShapeError};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let g3 = DeviceBuffer::new(dev, vec![2, 2, 2], Box::new(EmptyHandle));
        let m3 = DeviceBuffer::new(dev, vec![2, 2, 2], Box::new(EmptyHandle));
        let r = cuda.relu_backward_mask_device(
            DeviceBufferView::new(&g3, 0, g3.shape()).expect("view"),
            DeviceMatrixLayout::RowMajor,
            DeviceBufferView::new(&m3, 0, m3.shape()).expect("view"),
        );
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));

        let g = DeviceBuffer::new(dev, vec![2, 3], Box::new(EmptyHandle));
        let m = DeviceBuffer::new(dev, vec![2, 3], Box::new(EmptyHandle));
        // Transposed の論理形は [3, 2] なので mask [2, 3] は不一致。
        let r = cuda.relu_backward_mask_device(
            DeviceBufferView::new(&g, 0, g.shape()).expect("view"),
            DeviceMatrixLayout::Transposed,
            DeviceBufferView::new(&m, 0, m.shape()).expect("view"),
        );
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
    }

    /// 常駐 MaxPool2d（#4504）が driver に触れる前に検査で拒否する契約: device 不一致・rank・
    /// `g` の shape 不一致・空窓。`EmptyHandle` の buffer を使うため、driver に触れていれば
    /// ここで期待する型付きエラー以外になる。
    #[test]
    fn max_pool2d_device_rejects_before_driver() {
        use fandhe_ai_tensor_core::ShapeError;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::default();
        let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).expect("params");
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }

        // device 不一致（別 ordinal）。
        let other = DeviceBuffer::new(
            Device::Cuda(ordinal + 1),
            vec![1, 1, 4, 4],
            Box::new(EmptyHandle),
        );
        assert!(matches!(
            cuda.max_pool2d_forward_device_tracked(&other, &p, &token),
            Err(BackendError::DeviceMismatch)
        ));

        // rank 不一致。
        let x3 = DeviceBuffer::new(dev, vec![2, 2, 2], Box::new(EmptyHandle));
        assert!(matches!(
            cuda.max_pool2d_forward_device_tracked(&x3, &p, &token),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        assert!(matches!(
            cuda.max_pool2d_backward_device_tracked(view(&x3), view(&x3), &p, &token),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));

        // g の shape 不一致。
        let x = DeviceBuffer::new(dev, vec![1, 1, 4, 4], Box::new(EmptyHandle));
        let g_bad = DeviceBuffer::new(dev, vec![1, 1, 3, 3], Box::new(EmptyHandle));
        assert!(matches!(
            cuda.max_pool2d_backward_device_tracked(view(&x), view(&g_bad), &p, &token),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));

        // 窓が入力より大きい。
        let p_big = Pool2dParams::new([5, 5], None, [0, 0], [1, 1]).expect("params");
        assert!(matches!(
            cuda.max_pool2d_forward_device_tracked(&x, &p_big, &token),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    /// 常駐 MultiheadAttention forward（#4507）が driver に触れる前に検査で拒否する契約: device 不一致・
    /// 別型ハンドル・rank・head 数・bias の混在・weight の shape・`prepare` の rank／head 数。
    /// `empty_cuda_buffer`（`storage: None`）の入力は、driver に触れていれば期待する型付きエラー以外になる。
    #[test]
    fn mha_forward_device_rejects_before_driver() {
        use fandhe_ai_tensor_core::MhaForwardDeviceParams;
        use fandhe_ai_tensor_core::ShapeError;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let e = 8usize;
        let w = empty_cuda_buffer(ordinal, &[e, e]);
        let b = empty_cuda_buffer(ordinal, &[e]);
        let (w_shape, b_shape, flat_shape) = ([e, e], [e], [e * e]);
        let wv = || DeviceBufferView::new(&w, 0, &w_shape).expect("w view");
        let bv = || DeviceBufferView::new(&b, 0, &b_shape).expect("b view");
        let params = |heads: usize, bias: [bool; 4]| MhaForwardDeviceParams {
            q_weight: wv(),
            q_bias: bias[0].then(bv),
            k_weight: wv(),
            k_bias: bias[1].then(bv),
            v_weight: wv(),
            v_bias: bias[2].then(bv),
            out_weight: wv(),
            out_bias: bias[3].then(bv),
            num_heads: heads,
        };
        let x = empty_cuda_buffer(ordinal, &[2, 3, e]);

        // device 不一致・別型ハンドル。
        let other = DeviceBuffer::new(
            Device::Cuda(ordinal + 1),
            vec![2, 3, e],
            Box::new(EmptyHandle),
        );
        assert!(matches!(
            cuda.multihead_attention_forward_device_tracked(&other, &params(2, [true; 4]), &token),
            Err(BackendError::DeviceMismatch)
        ));
        let foreign =
            DeviceBuffer::new(Device::Cuda(ordinal), vec![2, 3, e], Box::new(EmptyHandle));
        assert!(matches!(
            cuda.multihead_attention_forward_device_tracked(
                &foreign,
                &params(2, [true; 4]),
                &token
            ),
            Err(BackendError::DeviceMismatch)
        ));
        // rank 2。
        let x2 = empty_cuda_buffer(ordinal, &[6, e]);
        assert!(matches!(
            cuda.multihead_attention_forward_device_tracked(&x2, &params(2, [true; 4]), &token),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // head 数が 0・割り切れない。
        for h in [0usize, 3] {
            assert!(matches!(
                cuda.multihead_attention_forward_device_tracked(&x, &params(h, [true; 4]), &token),
                Err(BackendError::InvalidArgument(_))
            ));
        }
        // bias の混在。
        assert!(matches!(
            cuda.multihead_attention_forward_device_tracked(
                &x,
                &params(2, [true, false, true, true]),
                &token
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        // weight の shape 違い。
        let flat = empty_cuda_buffer(ordinal, &[e * e]);
        let mut p = params(2, [true; 4]);
        p.q_weight = DeviceBufferView::new(&flat, 0, &flat_shape).expect("flat view");
        assert!(matches!(
            cuda.multihead_attention_forward_device_tracked(&x, &p, &token),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));

        // prepare: rank・head 数は driver に触れる前に拒否する。
        assert!(matches!(
            cuda.prepare_multihead_attention_device(&[6, e], 2),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        for h in [0usize, 3] {
            assert!(matches!(
                cuda.prepare_multihead_attention_device(&[2, 3, e], h),
                Err(BackendError::InvalidArgument(_))
            ));
        }
    }

    /// 空の系列でも、poison 済み ordinal は `Unsupported` で隠さず拒否する（fail-closed。#4507）。
    #[test]
    fn mha_forward_device_empty_shape_checks_poison_before_unsupported() {
        use fandhe_ai_tensor_core::MhaForwardDeviceParams;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let e = 4usize;
        let w = empty_cuda_buffer(ordinal, &[e, e]);
        let w_shape = [e, e];
        let wv = || DeviceBufferView::new(&w, 0, &w_shape).expect("w view");
        let params = MhaForwardDeviceParams {
            q_weight: wv(),
            q_bias: None,
            k_weight: wv(),
            k_bias: None,
            v_weight: wv(),
            v_bias: None,
            out_weight: wv(),
            out_bias: None,
            num_heads: 1,
        };
        let x = empty_cuda_buffer(ordinal, &[2, 0, e]);
        let r = cuda.multihead_attention_forward_device_tracked(&x, &params, &token);
        assert!(
            !matches!(r, Err(BackendError::Unsupported(_))),
            "poison must not be hidden by Unsupported: {r:?}"
        );
        assert!(r.is_err());
    }

    /// 常駐 MultiheadAttention backward（#4579）が driver に触れる前に検査で拒否する契約（`empty_cuda_buffer`
    /// の入力は driver に触れていれば期待する型付きエラー以外になる）: device 不一致・別型ハンドル・rank・
    /// head 数・bias の混在・upstream の device／shape・bias offset の不一致・8 区間の範囲外／重なり／overflow。
    #[test]
    fn mha_backward_device_rejects_before_driver() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{MhaBackwardGradOffsets, MhaForwardDeviceParams, ShapeError};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let e = 8usize;
        let w = empty_cuda_buffer(ordinal, &[e, e]);
        let b = empty_cuda_buffer(ordinal, &[e]);
        let (w_shape, b_shape) = ([e, e], [e]);
        let wv = || DeviceBufferView::new(&w, 0, &w_shape).expect("w view");
        let bv = || DeviceBufferView::new(&b, 0, &b_shape).expect("b view");
        let params = |heads: usize, bias: [bool; 4]| MhaForwardDeviceParams {
            q_weight: wv(),
            q_bias: bias[0].then(bv),
            k_weight: wv(),
            k_bias: bias[1].then(bv),
            v_weight: wv(),
            v_bias: bias[2].then(bv),
            out_weight: wv(),
            out_bias: bias[3].then(bv),
            num_heads: heads,
        };
        let x = empty_cuda_buffer(ordinal, &[2, 3, e]);
        let up = empty_cuda_buffer(ordinal, &[2, 3, e]);
        let glen = 4 * e * e + 4 * e;
        let mut grads = empty_cuda_buffer(ordinal, &[glen]);
        let good = MhaBackwardGradOffsets {
            q_weight: 0,
            q_bias: Some(4 * e * e),
            k_weight: e * e,
            k_bias: Some(4 * e * e + e),
            v_weight: 2 * e * e,
            v_bias: Some(4 * e * e + 2 * e),
            out_weight: 3 * e * e,
            out_bias: Some(4 * e * e + 3 * e),
        };
        let run = |x: &DeviceBuffer<f32>,
                   up: &DeviceBuffer<f32>,
                   p: &MhaForwardDeviceParams<'_>,
                   grads: &mut DeviceBuffer<f32>,
                   o: &MhaBackwardGradOffsets| {
            cuda.multihead_attention_backward_device_tracked(x, up, p, grads, o, &token)
        };

        // device 不一致（入力・upstream）・別型ハンドル。
        let other = DeviceBuffer::new(
            Device::Cuda(ordinal + 1),
            vec![2, 3, e],
            Box::new(EmptyHandle),
        );
        let p = params(2, [true; 4]);
        assert!(matches!(
            run(&other, &up, &p, &mut grads, &good),
            Err(BackendError::DeviceMismatch)
        ));
        assert!(matches!(
            run(&x, &other, &p, &mut grads, &good),
            Err(BackendError::DeviceMismatch)
        ));
        let foreign =
            DeviceBuffer::new(Device::Cuda(ordinal), vec![2, 3, e], Box::new(EmptyHandle));
        assert!(matches!(
            run(&x, &foreign, &p, &mut grads, &good),
            Err(BackendError::DeviceMismatch)
        ));
        // rank 2。
        let x2 = empty_cuda_buffer(ordinal, &[6, e]);
        assert!(matches!(
            run(&x2, &up, &p, &mut grads, &good),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // head 数が 0・割り切れない。
        for h in [0usize, 3] {
            assert!(matches!(
                run(&x, &up, &params(h, [true; 4]), &mut grads, &good),
                Err(BackendError::InvalidArgument(_))
            ));
        }
        // bias の混在。
        assert!(matches!(
            run(
                &x,
                &up,
                &params(2, [true, false, true, true]),
                &mut grads,
                &good
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        // upstream の shape 不一致。
        let up_bad = empty_cuda_buffer(ordinal, &[6, e]);
        assert!(matches!(
            run(&x, &up_bad, &p, &mut grads, &good),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        // bias offset の有無が params と食い違う・一部欠落。
        let mut no_bias_off = good;
        no_bias_off.q_bias = None;
        no_bias_off.k_bias = None;
        no_bias_off.v_bias = None;
        no_bias_off.out_bias = None;
        assert!(matches!(
            run(&x, &up, &p, &mut grads, &no_bias_off),
            Err(BackendError::InvalidArgument(_))
        ));
        let mut partial = good;
        partial.v_bias = None;
        assert!(matches!(
            run(&x, &up, &p, &mut grads, &partial),
            Err(BackendError::InvalidArgument(_))
        ));
        // 区間: 範囲外・重なり・usize overflow。
        let mut oob = good;
        oob.out_bias = Some(glen - e + 1);
        let mut overlap = good;
        overlap.k_weight = 1;
        let mut overflow = good;
        overflow.q_weight = usize::MAX - 3;
        for bad in [oob, overlap, overflow] {
            assert!(matches!(
                run(&x, &up, &p, &mut grads, &bad),
                Err(BackendError::InvalidArgument(_))
            ));
        }
    }

    /// 空の系列でも、poison 済み ordinal は `Unsupported` で隠さず拒否する（fail-closed。#4579）。
    #[test]
    fn mha_backward_device_empty_shape_checks_poison_before_unsupported() {
        use fandhe_ai_tensor_core::{MhaBackwardGradOffsets, MhaForwardDeviceParams};

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let token = DispatchFailureCell::default();
        let e = 4usize;
        let w = empty_cuda_buffer(ordinal, &[e, e]);
        let w_shape = [e, e];
        let wv = || DeviceBufferView::new(&w, 0, &w_shape).expect("w view");
        let params = MhaForwardDeviceParams {
            q_weight: wv(),
            q_bias: None,
            k_weight: wv(),
            k_bias: None,
            v_weight: wv(),
            v_bias: None,
            out_weight: wv(),
            out_bias: None,
            num_heads: 1,
        };
        let x = empty_cuda_buffer(ordinal, &[2, 0, e]);
        let mut grads = empty_cuda_buffer(ordinal, &[4 * e * e]);
        let offsets = MhaBackwardGradOffsets {
            q_weight: 0,
            q_bias: None,
            k_weight: e * e,
            k_bias: None,
            v_weight: 2 * e * e,
            v_bias: None,
            out_weight: 3 * e * e,
            out_bias: None,
        };
        let r = cuda.multihead_attention_backward_device_tracked(
            &x, &x, &params, &mut grads, &offsets, &token,
        );
        assert!(
            !matches!(r, Err(BackendError::Unsupported(_))),
            "poison must not be hidden by Unsupported: {r:?}"
        );
        assert!(r.is_err());
    }
    /// 空出力（N=0）の早期 return でも poison 済み ordinal は拒否する（fail-closed）。
    #[test]
    fn max_pool2d_device_rejects_poisoned_ordinal_on_empty_output() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let token = DispatchFailureCell::default();
        let p = Pool2dParams::new([2, 2], None, [0, 0], [1, 1]).expect("params");
        let x = DeviceBuffer::new(dev, vec![0, 3, 4, 4], Box::new(EmptyHandle));
        let r = cuda.max_pool2d_forward_device_tracked(&x, &p, &token);
        assert!(matches!(r, Err(BackendError::DeviceContextPoisoned(_))));
        let g = DeviceBuffer::new(dev, vec![0, 3, 2, 2], Box::new(EmptyHandle));
        let r = cuda.max_pool2d_backward_device_tracked(
            DeviceBufferView::new(&x, 0, x.shape()).expect("view"),
            DeviceBufferView::new(&g, 0, g.shape()).expect("view"),
            &p,
            &token,
        );
        assert!(matches!(r, Err(BackendError::DeviceContextPoisoned(_))));
    }

    /// `map_conv_forward_error` は capture 排他・重み整列拒否を `Unsupported` へ、形状系を `InvalidArgument` へ写す。
    #[test]
    fn map_conv_forward_error_maps_rejections_to_typed_errors() {
        assert!(matches!(
            map_conv_forward_error(CudaError::CaptureExclusionRejected { detail: "x".into() }),
            BackendError::Unsupported(_)
        ));
        assert!(matches!(
            map_conv_forward_error(CudaError::UnsupportedLaunchLayout { detail: "x".into() }),
            BackendError::Unsupported(_)
        ));
        assert!(matches!(
            map_conv_forward_error(CudaError::Im2colSizeLimitExceeded { detail: "x".into() }),
            BackendError::Unsupported(_)
        ));
        assert!(matches!(
            map_conv_forward_error(CudaError::InvalidIm2colShape { detail: "x".into() }),
            BackendError::InvalidArgument(_)
        ));
    }

    /// `map_max_pool_device_error` はホストへ落とさず型付きエラーに写す。
    #[test]
    fn map_max_pool_device_error_keeps_typed_errors() {
        assert!(matches!(
            map_max_pool_device_error(CudaError::PoolingSizeLimitExceeded { detail: "x".into() }),
            BackendError::Unsupported(_)
        ));
        assert!(matches!(
            map_max_pool_device_error(CudaError::InvalidPoolingShape { detail: "x".into() }),
            BackendError::InvalidArgument(_)
        ));
        assert!(matches!(
            map_max_pool_device_error(CudaError::CaptureExclusionRejected { detail: "x".into() }),
            BackendError::Unsupported(_)
        ));
    }
    /// poison 済み ordinal は、空形状の早期 return でも `DeviceContextPoisoned`
    /// で拒否する（`numel == 0` でも fail-closed に検査する契約）。tracked 版も同じ。
    #[test]
    fn relu_backward_mask_device_rejects_poisoned_ordinal_on_empty_shape() {
        use fandhe_ai_tensor_core::DeviceMatrixLayout;
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let g = DeviceBuffer::new(dev, vec![0, 5], Box::new(EmptyHandle));
        let m = DeviceBuffer::new(dev, vec![0, 5], Box::new(EmptyHandle));
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }
        let r = cuda.relu_backward_mask_device(view(&g), DeviceMatrixLayout::RowMajor, view(&m));
        assert!(matches!(r, Err(BackendError::DeviceContextPoisoned(_))));
        let token = DispatchFailureCell::default();
        let r = cuda.relu_backward_mask_device_tracked(
            view(&g),
            DeviceMatrixLayout::RowMajor,
            view(&m),
            &token,
        );
        assert!(matches!(r, Err(BackendError::DeviceContextPoisoned(_))));
    }

    /// dW のデバイス入力 GEMM（#3223）が driver に触れる前に検査で拒否する契約:
    /// device 不一致・rank・内側次元・NN/TT・0 次元・書き込み範囲（overflow・範囲超過・
    /// bias の `bn != n`・weight との重複）。`EmptyHandle` の buffer を使うため、
    /// driver に触れていれば `DeviceMismatch` 以外の別エラーになる。
    #[test]
    fn gemm_fp32_strict_into_device_rejects_before_driver() {
        use DeviceMatrixLayout::{RowMajor, Transposed};
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{DeviceMatrixLayout, ShapeError};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let mk = |shape: Vec<usize>| DeviceBuffer::new(dev, shape, Box::new(EmptyHandle));
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }
        // TN: a は格納 [k=6, m=4]・b は [k=6, n=5]・out は 4*5 + 2 + 5 + 3 要素。
        let a = mk(vec![6, 4]);
        let b = mk(vec![6, 5]);
        let mut out = mk(vec![30]);
        let call = |a: &DeviceBuffer<f32>,
                    al,
                    b: &DeviceBuffer<f32>,
                    bl,
                    out: &mut DeviceBuffer<f32>,
                    off,
                    bias| {
            cuda.gemm_fp32_strict_into_device(view(a), al, view(b), bl, out, off, bias)
        };

        // 有効な入力でも、EmptyHandle は driver 前の downcast で DeviceMismatch。
        let r = call(&a, Transposed, &b, RowMajor, &mut out, 0, Some((22, 5)));
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");

        // device 不一致。
        let other = DeviceBuffer::new(
            Device::Cuda(unique_test_ordinal()),
            vec![6, 4],
            Box::new(EmptyHandle),
        );
        let r = call(&other, Transposed, &b, RowMajor, &mut out, 0, None);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");

        // rank 違反。
        let a3 = mk(vec![6, 4, 1]);
        let r = call(&a3, Transposed, &b, RowMajor, &mut out, 0, None);
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        // 内側次元の不一致。
        let a_bad = mk(vec![7, 4]);
        let r = call(&a_bad, Transposed, &b, RowMajor, &mut out, 0, None);
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        // NN / TT は Unsupported。
        let a_nn = mk(vec![4, 6]);
        let r = call(&a_nn, RowMajor, &b, RowMajor, &mut out, 0, None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        let b_tt = mk(vec![5, 6]);
        let r = call(&a, Transposed, &b_tt, Transposed, &mut out, 0, None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 0 次元は Unsupported。
        let a_zero = mk(vec![6, 0]);
        let b_zero = mk(vec![6, 5]);
        let r = call(&a_zero, Transposed, &b_zero, RowMajor, &mut out, 0, None);
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        // 書き込み範囲: overflow・範囲超過・bn != n・weight との重複。
        let r = call(&a, Transposed, &b, RowMajor, &mut out, usize::MAX, None);
        assert!(is_invalid_arg(r.map(|_| ())), "overflow");
        let r = call(&a, Transposed, &b, RowMajor, &mut out, 11, None);
        assert!(is_invalid_arg(r.map(|_| ())), "out of range");
        let r = call(&a, Transposed, &b, RowMajor, &mut out, 0, Some((22, 6)));
        assert!(is_invalid_arg(r.map(|_| ())), "bn != n");
        let r = call(&a, Transposed, &b, RowMajor, &mut out, 0, Some((10, 5)));
        assert!(is_invalid_arg(r.map(|_| ())), "overlap");
        let r = call(&a, Transposed, &b, RowMajor, &mut out, 0, Some((26, 5)));
        assert!(is_invalid_arg(r.map(|_| ())), "bias out of range");

        // tracked 版は同じ検査を通り、同じ種類のエラーを返す。
        let token = DispatchFailureCell::default();
        let direct = call(&a_nn, RowMajor, &b, RowMajor, &mut out, 0, None);
        let tracked = cuda.gemm_fp32_strict_into_device_tracked(
            view(&a_nn),
            RowMajor,
            view(&b),
            RowMajor,
            &mut out,
            0,
            None,
            &token,
        );
        assert!(matches!(direct, Err(BackendError::Unsupported(_))));
        assert!(matches!(tracked, Err(BackendError::Unsupported(_))));
    }

    /// d_input のデバイス入力 GEMM（#3223）: 検査は driver 前。退化形状の早期 return
    /// でも poison 済み ordinal は拒否する（tracked 版も同じ）。
    #[test]
    fn gemm_resident_lhs_device_rejects_before_driver_and_on_poison() {
        use DeviceMatrixLayout::{RowMajor, Transposed};
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;
        use fandhe_ai_tensor_core::{DeviceMatrixLayout, ShapeError};

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let dev = Device::Cuda(ordinal);
        let mk = |shape: Vec<usize>| DeviceBuffer::new(dev, shape, Box::new(EmptyHandle));
        fn view(b: &DeviceBuffer<f32>) -> DeviceBufferView<'_> {
            DeviceBufferView::new(b, 0, b.shape()).expect("view")
        }
        let w = mk(vec![4, 3]);
        let g_t = mk(vec![5, 3]); // 格納 [r, q]（Transposed）
        // 有効でも EmptyHandle は driver 前の downcast で DeviceMismatch。
        let r = cuda.gemm_resident_lhs_device(view(&w), view(&g_t), Transposed);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        // device 不一致。
        let other = DeviceBuffer::new(
            Device::Cuda(unique_test_ordinal()),
            vec![5, 3],
            Box::new(EmptyHandle),
        );
        let r = cuda.gemm_resident_lhs_device(view(&w), view(&other), Transposed);
        assert!(matches!(r, Err(BackendError::DeviceMismatch)), "{r:?}");
        // rank 違反・q の不一致。
        let w1 = mk(vec![12]);
        let r = cuda.gemm_resident_lhs_device(view(&w1), view(&g_t), Transposed);
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        let r = cuda.gemm_resident_lhs_device(view(&w), view(&g_t), RowMajor);
        assert!(matches!(
            r,
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));

        // 退化形状の早期 return でも poison を検査する（p == 0 と q == 0）。
        let poisoned = unique_test_ordinal();
        poison_ordinal(poisoned);
        let pdev = Device::Cuda(poisoned);
        let pmk = |shape: Vec<usize>| DeviceBuffer::new(pdev, shape, Box::new(EmptyHandle));
        let pcuda = CudaBackendOps::new(poisoned);
        let w_p0 = pmk(vec![0, 3]);
        let g_p0 = pmk(vec![5, 3]);
        let r = pcuda.gemm_resident_lhs_device(view(&w_p0), view(&g_p0), Transposed);
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
        let w_q0 = pmk(vec![4, 0]);
        let g_q0 = pmk(vec![5, 0]);
        let token = DispatchFailureCell::default();
        let r =
            pcuda.gemm_resident_lhs_device_tracked(view(&w_q0), view(&g_q0), Transposed, &token);
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
    }

    #[test]
    fn validate_gemm_bias_write_ranges_accepts_disjoint_before_and_after() {
        // weight [2, 6) と bias [6, 10)（後ろ）／ [0, 4)（前）。
        assert!(validate_gemm_bias_write_ranges(2, 2, 2, 12, Some((6, 2))).is_ok());
        assert!(validate_gemm_bias_write_ranges(2, 2, 4, 12, Some((0, 2))).is_ok());
        assert!(validate_gemm_bias_write_ranges(2, 2, 0, 4, None).is_ok());
    }

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_overflow_and_out_of_range() {
        assert!(is_invalid_arg(validate_gemm_bias_write_ranges(
            usize::MAX,
            2,
            0,
            10,
            None
        )));
        assert!(is_invalid_arg(validate_gemm_bias_write_ranges(
            2,
            2,
            usize::MAX,
            10,
            None
        )));
        // bias_offset + n のオーバーフロー・バッファ超過。
        assert!(is_invalid_arg(validate_gemm_bias_write_ranges(
            1,
            2,
            0,
            10,
            Some((usize::MAX, 2))
        )));
        assert!(is_invalid_arg(validate_gemm_bias_write_ranges(
            1,
            2,
            0,
            10,
            Some((9, 2))
        )));
        // bias の n が GEMM の n と異なる。
        assert!(is_invalid_arg(validate_gemm_bias_write_ranges(
            1,
            2,
            0,
            10,
            Some((4, 3))
        )));
    }

    #[test]
    fn validate_gemm_bias_write_ranges_rejects_overlap() {
        // weight [2, 6)。bias が前方一部重なり・後方一部重なり・包含・同一。
        for bias_offset in [1usize, 5, 3, 2] {
            assert!(
                is_invalid_arg(validate_gemm_bias_write_ranges(
                    2,
                    2,
                    2,
                    16,
                    Some((bias_offset, 2))
                )),
                "bias_offset={bias_offset} は weight と重なるため拒否されるはず"
            );
        }
    }

    #[test]
    fn reduce_bias_grad_rows_dense_matches_f64_sequential_sum() {
        // 相殺列: f32 逐次和なら 1.0 が失われるが f64 蓄積では保たれる。
        let data = [1e8f32, 1.0, -1e8];
        assert_eq!(reduce_bias_grad_rows_dense(&data, 3, 1), vec![1.0f32]);
        // 2 列・3 行（行優先）。
        let data = [1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0];
        assert_eq!(reduce_bias_grad_rows_dense(&data, 3, 2), vec![6.0, 60.0]);
    }

    #[test]
    fn reduce_bias_grad_rows_dense_single_row_preserves_negative_zero() {
        let out = reduce_bias_grad_rows_dense(&[-0.0f32, 0.0], 1, 2);
        assert_eq!(out[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(out[1].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn reduce_bias_grad_rows_dense_zero_rows_is_zero() {
        assert_eq!(reduce_bias_grad_rows_dense(&[], 0, 3), vec![0.0f32; 3]);
    }

    /// bias 付き入口も、別 ordinal の `out` は driver に触れず
    /// `DeviceMismatch` で拒否する。
    #[test]
    fn gemm_fp32_strict_into_with_bias_rejects_wrong_device_out() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let other_ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out =
            DeviceBuffer::new(Device::Cuda(other_ordinal), vec![8], Box::new(EmptyHandle));
        let token = DispatchFailureCell::default();
        let result = cuda.gemm_fp32_strict_into_with_bias_reduce_tracked(
            &a,
            &b,
            &mut out,
            0,
            Some((4, 2)),
            &token,
        );
        assert!(matches!(result, Err(BackendError::DeviceMismatch)));
    }

    /// bias 範囲が `out` を超える・weight と重なる場合は driver に触れず
    /// `InvalidArgument`（weight も書かない）。
    #[test]
    fn gemm_fp32_strict_into_with_bias_rejects_invalid_bias_range() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![5], Box::new(EmptyHandle));
        let token = DispatchFailureCell::default();
        // 範囲外（4 + 2 > 5）。
        let r = cuda.gemm_fp32_strict_into_with_bias_reduce_tracked(
            &a,
            &b,
            &mut out,
            0,
            Some((4, 2)),
            &token,
        );
        assert!(is_invalid_arg(r));
        // weight [0, 4) と重なる。
        let r = cuda.gemm_fp32_strict_into_with_bias_reduce_tracked(
            &a,
            &b,
            &mut out,
            0,
            Some((3, 2)),
            &token,
        );
        assert!(is_invalid_arg(r));
    }

    /// poison 済み ordinal では、退化形状（`m == 0`）によりフォールバック
    /// （`self.gemm_fp32_strict(a, b)`）へ直行する経路でも
    /// `DeviceContextPoisoned` で拒否されるはず（`gemm_resident_lhs_
    /// rejects_on_poisoned_ordinal_before_device_handle_is_attempted` と
    /// 同じ手法。`gemm_fp32_strict` 自身の poison 検査を経由することを
    /// 示す）。`out` は `EmptyHandle` のまま（フォールバックの
    /// `gemm_fp32_strict` 呼び出しで拒否されるため downcast まで到達
    /// しない）。
    #[test]
    fn gemm_fp32_strict_into_rejects_on_poisoned_ordinal_via_degenerate_shape_fallback() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        // m == 0 の退化形状。`a`：[0, 2]、`b`：[2, 2] → out shape [0, 2]。
        let a = Tensor::new(Vec::new(), &[0, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![0], Box::new(EmptyHandle));

        let result = cuda.gemm_fp32_strict_into(&a, &b, &mut out, 0);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では gemm_fp32_strict_into は退化形状フォールバック             経由でも拒否されるはず: {result:?}"
        );
    }

    /// [`CudaBackendOps::gemm_fp32_strict_into_tracked`] は `token` を
    /// 無視して [`CudaBackendOps::gemm_fp32_strict_into`] と同一の結果を
    /// 返すはず（`sgd_step_device_tracked_default_delegates_to_
    /// sgd_step_device`〈tensor-core〉と同型の委譲検証。エラーが決定的な
    /// poison 済み ordinal・退化形状の組み合わせで両呼び出しを比較する）。
    #[test]
    fn gemm_fp32_strict_into_tracked_delegates_to_gemm_fp32_strict_into() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        poison_ordinal(ordinal);

        let cuda = CudaBackendOps::new(ordinal);
        let a = Tensor::new(Vec::new(), &[0, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");

        let mut out_direct =
            DeviceBuffer::new(Device::Cuda(ordinal), vec![0], Box::new(EmptyHandle));
        let result_direct = cuda.gemm_fp32_strict_into(&a, &b, &mut out_direct, 0);

        let mut out_tracked =
            DeviceBuffer::new(Device::Cuda(ordinal), vec![0], Box::new(EmptyHandle));
        let token = DispatchFailureCell::new();
        let result_tracked =
            cuda.gemm_fp32_strict_into_tracked(&a, &b, &mut out_tracked, 0, &token);

        assert!(
            matches!(result_direct, Err(BackendError::DeviceContextPoisoned(_))),
            "前提: gemm_fp32_strict_into 自体が poison で拒否されること: {result_direct:?}"
        );
        assert_eq!(
            format!("{result_direct:?}"),
            format!("{result_tracked:?}"),
            "gemm_fp32_strict_into_tracked は token を無視して gemm_fp32_strict_into と             同一の結果を返すはず"
        );
    }

    /// [`CudaBackendOps::with_sync_point_call`]（イシュー #1559。
    /// `gemm_fp32_strict_into` NT/TN 経路が使う capture 対応の同期点
    /// ガード）が、CUDA Graph capture 中は driver に一切触れず
    /// `Unsupported` で拒否することを確認する（`context_cache::
    /// begin_sync_point_call_rejects_before_touching_driver_while_capturing`
    /// と同じ検証を `CudaBackendOps` 側の薄いラッパー経由で行う。GPU 不要
    /// ——`begin_capture_session` 自体は純粋な状態機械操作で driver を
    /// 呼ばない）。
    #[test]
    fn with_sync_point_call_rejects_before_touching_driver_while_capturing() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let _guard = context_cache::begin_capture_session(ordinal).expect(
            "begin_capture_session は driver に触れない純粋な状態機械操作のため \
             GPU 非依存で成功するはず",
        );

        let result: Result<(), BackendError> = cuda.with_sync_point_call(
            &[],
            "gemm_fp32_strict_into",
            |e| BackendError::KernelLaunchFailed(e.to_string()),
            || Ok(()),
        );
        assert!(
            matches!(&result, Err(BackendError::Unsupported(msg)) if msg.contains("gemm_fp32_strict_into")),
            "capture 中の with_sync_point_call は Unsupported で拒否されるはず: {result:?}"
        );
    }

    /// イシュー #3608: `with_driver_call`／`with_sync_point_call` は別スレッドの capture が
    /// 上限内（`cfg(test)` は 30 ms）に終われば待ってから `f` を 1 回だけ実行し、
    /// 上限を超えれば `f` を実行せず `DeviceContextCaptureInProgress` を返す。
    #[test]
    fn ops_wrappers_wait_for_foreign_capture_within_limit_and_reject_after_it() {
        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let map = |e: CudaError| BackendError::KernelLaunchFailed(e.to_string());

        let spawn_holder = || {
            let (tx, rx) = std::sync::mpsc::channel();
            let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
            let holder = std::thread::spawn(move || {
                let guard = context_cache::begin_capture_session(ordinal).expect("capture starts");
                tx.send(()).unwrap();
                go_rx.recv().unwrap();
                drop(guard);
            });
            rx.recv().unwrap();
            (holder, go_tx)
        };

        // 上限内に解放: 待ってから 1 回だけ実行。
        for sync_point in [false, true] {
            let (holder, go_tx) = spawn_holder();
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                go_tx.send(()).unwrap();
            });
            let mut calls = 0;
            let r: Result<(), BackendError> = if sync_point {
                cuda.with_sync_point_call(&[], "download", map, || {
                    calls += 1;
                    Ok(())
                })
            } else {
                cuda.with_driver_call(&[], map, || {
                    calls += 1;
                    Ok(())
                })
            };
            assert!(r.is_ok(), "sync_point={sync_point}: {r:?}");
            assert_eq!(calls, 1);
            holder.join().unwrap();
            releaser.join().unwrap();
        }

        // 上限超過: f を実行せず DeviceContextCaptureInProgress。
        for sync_point in [false, true] {
            let (holder, go_tx) = spawn_holder();
            let mut calls = 0;
            let r: Result<(), BackendError> = if sync_point {
                cuda.with_sync_point_call(&[], "download", map, || {
                    calls += 1;
                    Ok(())
                })
            } else {
                cuda.with_driver_call(&[], map, || {
                    calls += 1;
                    Ok(())
                })
            };
            assert!(
                matches!(r, Err(BackendError::DeviceContextCaptureInProgress { .. })),
                "sync_point={sync_point}: {r:?}"
            );
            assert_eq!(calls, 0);
            go_tx.send(()).unwrap();
            holder.join().unwrap();
        }
    }

    /// codex-review 指摘（PR #1569）の再発防止テスト: `gemm_fp32_strict_
    /// into` の NN 分岐（`dense_transposed_view` がどちらも `None` を
    /// 返す通常 shape）は `with_sync_point_call`（NT/TN 経路限定）を
    /// 経由せずフォールバック（`gemm_fp32_strict` → `run_tiled_f32` 系。
    /// 内部でホスト同期の D2H readback を伴う）へ進むため、修正前は
    /// capture 中でも `cached_gemm` 取得（`with_driver_call`。同一
    /// スレッド capture 中は通過する設計）を経て実際に driver へ触れ
    /// うる欠陥があった。`gemm_fp32_strict_into_impl` 冒頭の共通入口
    /// 検査（`context_cache::is_capturing_on_current_thread`）が
    /// **どの driver 呼び出しよりも前**に `Unsupported` で拒否する
    /// ことを、GPU 不要（`begin_capture_session` は純粋な状態機械
    /// 操作。driver ハンドルを一切取得しない未初期化 ordinal で検証する
    /// ことで「driver に到達する前に拒否された」ことを間接的に確認する）
    /// で検証する。
    #[test]
    fn gemm_fp32_strict_into_rejects_nn_fallback_branch_before_touching_driver_while_capturing() {
        use fandhe_ai_tensor_core::buffer::DeviceBuffer;

        let ordinal = unique_test_ordinal();
        let cuda = CudaBackendOps::new(ordinal);
        let _guard = context_cache::begin_capture_session(ordinal)
            .expect("begin_capture_session は driver 非依存の状態機械操作のため成功するはず");

        // NN（両オペランドとも `dense_transposed_view` が `None` を返す
        // 通常 shape）。転置カーネル可用性照会（`transpose_smem_f32_
        // available`）にすら到達せず、本関数入口で拒否されるはず。
        let a = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let b = Tensor::new(vec![1.0f32; 4], &[2, 2]).expect("valid tensor");
        let mut out = DeviceBuffer::new(Device::Cuda(ordinal), vec![0], Box::new(EmptyHandle));

        let result = cuda.gemm_fp32_strict_into(&a, &b, &mut out, 0);
        assert!(
            matches!(&result, Err(BackendError::Unsupported(msg)) if msg.contains("gemm_fp32_strict_into")),
            "capture 中の gemm_fp32_strict_into（NN フォールバック分岐）は \
             with_sync_point_call を経由せずとも本関数入口で Unsupported を \
             返すはず: {result:?}"
        );
    }
    // ---- イシュー #3260: 学習 step 全体 capture の host-only 検査 ----

    /// `train_chain_plan_fits_capture` の検査用に、全バッファが `Device::Cuda(ordinal)` の
    /// 2 層（`[m, k0] -> [m, n0] -> [m, n1]`）plan 用の素材を作る。
    struct TrainPlanParts {
        x: DeviceBuffer<f32>,
        y: DeviceBuffer<f32>,
        params: DeviceBuffer<f32>,
        grad: DeviceBuffer<f32>,
        dpred: DeviceBuffer<f32>,
        loss: DeviceBuffer<f32>,
        outs: Vec<DeviceBuffer<f32>>,
        d_input: Vec<DeviceBuffer<f32>>,
        masked: Vec<DeviceBuffer<f32>>,
        layers: Vec<fandhe_ai_tensor_core::TrainChainCaptureLayer>,
        token: DispatchFailureCell,
    }

    fn cuda_buf(device: Device, shape: &[usize]) -> DeviceBuffer<f32> {
        DeviceBuffer::new(device, shape.to_vec(), Box::new(EmptyHandle))
    }

    fn train_plan_parts(ordinal: usize) -> TrainPlanParts {
        let dev = Device::Cuda(ordinal);
        let (m, k0, n0, n1) = (4usize, 3usize, 5usize, 2usize);
        TrainPlanParts {
            x: cuda_buf(dev, &[m, k0]),
            y: cuda_buf(dev, &[m, n1]),
            params: cuda_buf(dev, &[k0 * n0 + n0 + n0 * n1 + n1]),
            grad: cuda_buf(dev, &[k0 * n0 + n0 + n0 * n1 + n1]),
            dpred: cuda_buf(dev, &[m, n1]),
            loss: cuda_buf(dev, &[1]),
            outs: vec![cuda_buf(dev, &[m, n0]), cuda_buf(dev, &[m, n1])],
            d_input: vec![cuda_buf(dev, &[n0, m])],
            masked: vec![cuda_buf(dev, &[m, n0])],
            layers: vec![
                fandhe_ai_tensor_core::TrainChainCaptureLayer {
                    w_offset: 0,
                    k: k0,
                    n: n0,
                    bias_offset: Some(k0 * n0),
                    act: Activation::Relu,
                },
                fandhe_ai_tensor_core::TrainChainCaptureLayer {
                    w_offset: k0 * n0 + n0,
                    k: n0,
                    n: n1,
                    bias_offset: Some(k0 * n0 + n0 + n0 * n1),
                    act: Activation::None,
                },
            ],
            token: DispatchFailureCell::default(),
        }
    }

    fn sgd_cfg() -> fandhe_ai_tensor_core::SgdStepConfig {
        fandhe_ai_tensor_core::SgdStepConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: false,
        }
    }

    /// `parts` を借用した plan を組み、`f` に渡す（借用の寿命を 1 関数内に閉じる）。
    fn with_plan<R>(
        parts: &mut TrainPlanParts,
        f: impl FnOnce(fandhe_ai_tensor_core::TrainChainCapturePlan<'_>) -> R,
    ) -> R {
        let plan = fandhe_ai_tensor_core::TrainChainCapturePlan {
            x: &parts.x,
            y: &parts.y,
            params: &mut parts.params,
            layers: &parts.layers,
            grad: &mut parts.grad,
            velocity: None,
            outs: &mut parts.outs,
            dpred: &mut parts.dpred,
            d_input: &mut parts.d_input,
            masked: &mut parts.masked,
            loss: &mut parts.loss,
            mse_scale: 0.125,
            sgd: sgd_cfg(),
            token: &parts.token,
        };
        f(plan)
    }

    #[test]
    fn train_chain_plan_fits_capture_accepts_a_consistent_plan() {
        let ordinal = unique_test_ordinal();
        let mut parts = train_plan_parts(ordinal);
        assert!(with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));
    }

    #[test]
    fn train_chain_plan_fits_capture_rejects_inconsistent_plans() {
        let ordinal = unique_test_ordinal();

        // 別デバイスのバッファ。
        let mut parts = train_plan_parts(ordinal);
        parts.x = cuda_buf(Device::Cpu, &[4, 3]);
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));

        // 別の ordinal の CudaBackendOps に渡した。
        let mut parts = train_plan_parts(ordinal);
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal + 1,
            &p
        )));

        // 配列の本数が層数と合わない。
        let mut parts = train_plan_parts(ordinal);
        parts.masked.clear();
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));

        // 層の幅の連鎖が合わない。
        let mut parts = train_plan_parts(ordinal);
        parts.layers[1].k = 7;
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));

        // x の列数が第 1 層の k と合わない。
        let mut parts = train_plan_parts(ordinal);
        parts.x = cuda_buf(Device::Cuda(ordinal), &[4, 9]);
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));

        // y の形が最終層の出力と合わない。
        let mut parts = train_plan_parts(ordinal);
        parts.y = cuda_buf(Device::Cuda(ordinal), &[4, 3]);
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));

        // 空バッチ。
        let mut parts = train_plan_parts(ordinal);
        parts.x = cuda_buf(Device::Cuda(ordinal), &[0, 3]);
        assert!(!with_plan(&mut parts, |p| train_chain_plan_fits_capture(
            ordinal, &p
        )));
    }

    /// 起動パラメータ（lr・momentum 構成・層のオフセット等）が変わると config_key が変わり、
    /// 同じ plan なら同じ値になる（R5。lr 変更で再 capture になる根拠）。
    #[test]
    fn train_chain_config_key_tracks_baked_parameters() {
        let ordinal = unique_test_ordinal();
        let mut parts = train_plan_parts(ordinal);
        let base = with_plan(&mut parts, |p| train_chain_config_key(&p, 0));
        assert_eq!(
            base,
            with_plan(&mut parts, |p| train_chain_config_key(&p, 0))
        );

        let lr_changed = with_plan(&mut parts, |mut p| {
            p.sgd.lr = 0.2;
            train_chain_config_key(&p, 0)
        });
        assert_ne!(base, lr_changed);
        let scale_changed = with_plan(&mut parts, |mut p| {
            p.mse_scale = 0.25;
            train_chain_config_key(&p, 0)
        });
        assert_ne!(base, scale_changed);
        let nesterov_changed = with_plan(&mut parts, |mut p| {
            p.sgd.nesterov = true;
            train_chain_config_key(&p, 0)
        });
        assert_ne!(base, nesterov_changed);

        // GEMM ワークスペースの grow 世代が進むと旧 Graph は別キーになる（#3260 codex P0）。
        assert_ne!(
            base,
            with_plan(&mut parts, |p| train_chain_config_key(&p, 1))
        );

        parts.layers[0].bias_offset = None;
        assert_ne!(
            base,
            with_plan(&mut parts, |p| train_chain_config_key(&p, 0))
        );
    }

    /// opt-in OFF（既定）では driver に触れず `Ok(None)`（GPU の無い CI でも通る。R1）。
    #[test]
    fn train_chain_captured_is_inapplicable_when_opt_in_is_off() {
        let ordinal = unique_test_ordinal();
        let _off = crate::graph::override_train_graph_for_scope(false);
        let mut parts = train_plan_parts(ordinal);
        let ops = CudaBackendOps::new(ordinal);
        let r = with_plan(&mut parts, |p| ops.train_chain_captured(p));
        assert!(matches!(r, Ok(None)), "{r:?}");
        assert!(!parts.token.is_set());
    }

    /// opt-in ON でも GEMM 精度が `Fp32Strict` 以外なら `Ok(None)`（replay だけ FP32 で走り
    /// 非 graph 経路と食い違うのを防ぐ）。
    #[test]
    fn train_chain_captured_is_inapplicable_for_non_strict_gemm_precision() {
        let ordinal = unique_test_ordinal();
        let _on = crate::graph::override_train_graph_for_scope(true);
        let _guard = Tf32FlagGuard::acquire();
        crate::precision::set_gemm_precision(crate::precision::CudaGemmPrecision::Tf32);
        let mut parts = train_plan_parts(ordinal);
        let ops = CudaBackendOps::new(ordinal);
        let r = with_plan(&mut parts, |p| ops.train_chain_captured(p));
        assert!(matches!(r, Ok(None)), "{r:?}");
    }
}

/// [`dense_transposed_view`]（イシュー #1214）の純ロジック検証（GPU
/// 不要。`backend-cpu::ops::repack_count_tests` と同じ判定条件・入力を
/// 使い、CPU 版と同一の判定結果になることを確認する）。
#[cfg(test)]
mod dense_transposed_view_tests {
    use super::*;

    #[test]
    fn dense_transposed_view_returns_some_for_transpose_2d_of_contiguous_tensor() {
        let w = Tensor::new(vec![1.0f32; 5 * 3], &[5, 3]).expect("valid tensor");
        let w_t = w.transpose_2d().expect("transpose succeeds");
        assert!(
            dense_transposed_view(&w_t).is_some(),
            "行優先連続テンソルの transpose_2d() は dense 転置 view と判定されるはず"
        );
    }

    #[test]
    fn dense_transposed_view_returns_none_for_narrow_then_transpose() {
        // 列方向の narrow は行ストライド（= 元の列数）が narrow 後の
        // 列数より大きくなるため、一般 stride（`ld != rows`）になる
        // （`backend-cpu::ops::repack_count_tests` と同じ理由）。
        let w0 = Tensor::new(vec![1.0f32; 5 * 7], &[5, 7]).expect("valid tensor");
        let w_narrowed = w0.narrow(1, 1, 3).expect("narrow succeeds");
        let w_t = w_narrowed.transpose_2d().expect("transpose succeeds");
        assert!(
            dense_transposed_view(&w_t).is_none(),
            "narrow 後の転置（一般 stride）は None を返すはず"
        );
    }

    #[test]
    fn dense_transposed_view_returns_none_for_rank_mismatch() {
        let t = Tensor::new(vec![1.0f32; 6], &[6]).expect("valid tensor");
        assert!(
            dense_transposed_view(&t).is_none(),
            "rank != 2 は None を返すはず"
        );
    }

    #[test]
    fn dense_transposed_view_returns_none_for_zero_dim_shape() {
        let w = Tensor::new(Vec::new(), &[0, 3]).expect("valid tensor");
        let w_t = w.transpose_2d().expect("transpose succeeds");
        assert!(
            dense_transposed_view(&w_t).is_none(),
            "rows == 0 || cols == 0 は None を返すはず（呼び出し元分岐の単純化）"
        );
    }
}

/// [`GEMM_HOST_REPACK_COUNT`]／[`crate::gemm::GEMM_TRANSPOSED_ENTRY_
/// LAUNCH_COUNT`]（クレート境界外の統合テストから見えない `pub(crate)`
/// カウンタ）が「dense 転置 view（NT/TN）では GPU 側転置カーネルへ到達し
/// `contiguous()` フォールバックを通らない・TT／一般 stride ではフォール
/// バックを通る」ことを検証するクレート内テスト（イシュー #1214。
/// `backend-cpu::ops::repack_count_tests`〈#1213〉と同型）。
///
/// `gemm_fp32_strict_impl` は NT/TN 判定より前に `with_driver_call` で
/// `cached_gemm` を取得するため（実装計画 §4「`gemm` 取得と実行を 1 つの
/// `with_driver_call` クロージャ内に収める」・PR #1064 の fail-open 窓
/// 再開防止と同じ理由でこの順序自体は変えない）、CUDA 非搭載環境では
/// カウンタ計上より前に `BackendError::CudaUnavailable` で早期 return
/// する。そのため本テスト群は環境適応（`gemm_bias_act_fused_path_
/// increments_launch_counter_env_adaptive` と同じ Ok/Err(CudaUnavailable)
/// 分岐パターン）とする。数値一致自体は統合テスト
/// `tests/gemm_transposed_parity.rs` が担当し、本テストはルーティングの
/// 健全性のみを確認する。
#[cfg(test)]
mod repack_count_tests {
    use super::*;

    fn reset_counters() {
        GEMM_HOST_REPACK_COUNT.with(|c| c.set(0));
        crate::gemm::GEMM_TRANSPOSED_ENTRY_LAUNCH_COUNT.with(|c| c.set(0));
    }

    #[test]
    fn gemm_fp32_strict_dense_transposed_view_routes_to_transpose_entry_env_adaptive() {
        reset_counters();
        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0f32; 4 * 3], &[4, 3]).expect("valid tensor");
        let w = Tensor::new(vec![1.0f32; 5 * 3], &[5, 3]).expect("valid tensor");
        let w_t = w.transpose_2d().expect("transpose succeeds");

        let repack_before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        let entry_before = crate::gemm::GEMM_TRANSPOSED_ENTRY_LAUNCH_COUNT.with(|c| c.get());
        match cuda.gemm_fp32_strict_impl(&a, &w_t) {
            Ok(_) => {
                assert_eq!(
                    GEMM_HOST_REPACK_COUNT.with(|c| c.get()),
                    repack_before,
                    "dense な転置 view（NT）は contiguous() フォールバックを通らないはず"
                );
                assert!(
                    crate::gemm::GEMM_TRANSPOSED_ENTRY_LAUNCH_COUNT.with(|c| c.get())
                        > entry_before,
                    "GPU 側転置カーネル（transpose_smem_f32）へ到達していない疑い"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for gemm_fp32_strict_impl: {other}"),
        }
    }

    #[test]
    fn gemm_fp32_strict_narrow_then_transpose_increments_repack_counter_env_adaptive() {
        reset_counters();
        let cuda = CudaBackendOps::new(0);
        let a = Tensor::new(vec![1.0f32; 4 * 3], &[4, 3]).expect("valid tensor");
        let w0 = Tensor::new(vec![1.0f32; 5 * 7], &[5, 7]).expect("valid tensor");
        let w_narrowed = w0.narrow(1, 1, 3).expect("narrow succeeds");
        let w_t = w_narrowed.transpose_2d().expect("transpose succeeds");

        let before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        match cuda.gemm_fp32_strict_impl(&a, &w_t) {
            Ok(_) => {
                assert_eq!(
                    GEMM_HOST_REPACK_COUNT.with(|c| c.get()),
                    before + 1,
                    "narrow 後の転置（一般 stride）は contiguous() フォールバックを通るはず"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for gemm_fp32_strict_impl: {other}"),
        }
    }

    #[test]
    fn gemm_fp32_strict_both_transposed_increments_repack_counter_twice_env_adaptive() {
        reset_counters();
        let cuda = CudaBackendOps::new(0);
        let orig_a = Tensor::new(vec![1.0f32; 3 * 4], &[3, 4]).expect("valid tensor");
        let a_t = orig_a.transpose_2d().expect("transpose succeeds");
        let orig_b = Tensor::new(vec![1.0f32; 5 * 3], &[5, 3]).expect("valid tensor");
        let b_t = orig_b.transpose_2d().expect("transpose succeeds");

        let before = GEMM_HOST_REPACK_COUNT.with(|c| c.get());
        match cuda.gemm_fp32_strict_impl(&a_t, &b_t) {
            Ok(_) => {
                assert_eq!(
                    GEMM_HOST_REPACK_COUNT.with(|c| c.get()),
                    before + 2,
                    "両方転置（TT）は両オペランドとも contiguous() フォールバックを通るはず"
                );
            }
            Err(BackendError::CudaUnavailable(msg)) => {
                assert!(!msg.is_empty(), "error detail message must not be empty");
            }
            Err(other) => panic!("unexpected error variant for gemm_fp32_strict_impl: {other}"),
        }
    }
}

/// 学習チェーン排他スコープの素通り判定（イシュー #3596 r3）の CI テスト（GPU 不要）。
#[cfg(test)]
mod chain_scope_passthrough_tests {
    use super::*;
    use fandhe_ai_tensor_core::BackendOps;

    fn ordinal() -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(31_000);
        NEXT.fetch_add(1, Ordering::SeqCst)
    }

    /// 別スレッドで capture を成立させたまま `f` を実行する。
    fn with_foreign_capture<R>(ordinal: usize, f: impl FnOnce() -> R) -> R {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let guard = context_cache::begin_capture_session(ordinal).expect("capture 成立");
            ready_tx.send(()).expect("send");
            let _ = done_rx.recv();
            drop(guard);
        });
        ready_rx.recv().expect("capture 成立待ち");
        let r = f();
        done_tx.send(()).expect("send");
        handle.join().expect("no panic");
        r
    }

    /// Legacy と確定済みの ordinal は、別スレッドの capture 中でも driver 非接触で素通りする。
    #[test]
    fn chain_scope_skips_driver_call_on_known_legacy_ordinal_even_while_foreign_capture() {
        let o = ordinal();
        #[cfg(not(feature = "internal-diagnostics"))]
        crate::device::seed_legacy_stream_kind_for_test(o);
        let scope = with_foreign_capture(o, || CudaBackendOps::new(o).begin_device_chain_scope());
        let scope = scope.expect("legacy は capture 中でも素通り");
        assert!(!scope.is_holding());
        assert_eq!(context_cache::in_flight_for_test(o), 0);
    }

    /// 未構築（未登録）の ordinal は現行経路（fail-closed）へ入り、capture 中は拒否される。
    #[cfg(not(feature = "internal-diagnostics"))]
    #[test]
    fn chain_scope_falls_back_to_token_path_on_unresolved_ordinal() {
        let o = ordinal();
        let r = with_foreign_capture(o, || CudaBackendOps::new(o).begin_device_chain_scope());
        assert!(
            matches!(r, Err(BackendError::DeviceContextCaptureInProgress { ordinal: x }) if x == o),
            "{r:?}"
        );
        assert_eq!(context_cache::in_flight_for_test(o), 0);
    }

    /// 未登録・capture なしでも現行経路を通り（デバイス取得に失敗して Err）、トークンを残さない。
    #[cfg(not(feature = "internal-diagnostics"))]
    #[test]
    fn chain_scope_falls_back_on_unresolved_ordinal_and_releases_token() {
        let o = ordinal();
        let r = CudaBackendOps::new(o).begin_device_chain_scope();
        assert!(r.is_err(), "存在しない ordinal はデバイス取得で失敗する");
        assert_eq!(context_cache::in_flight_for_test(o), 0);
    }
}
