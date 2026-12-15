//! CPU バックエンドの `BackendOps` 実装（TASK-1.9c・#46）。
//!
//! `fandhe_ai_tensor_core::backend_ops::BackendOps` の CPU 実装。既存カーネル
//! （`gemm_blis::gemm_blis_parallel`・`elementwise::{add,mul,relu,exp,tanh}`・
//! `reduction::{sum,max}`）への薄い委譲に徹し、カーネル本体・許容誤差・
//! 境界検査には一切触れない（`.claude/rules/delegation-impl.md` の
//! 実装フロー標準どおり、本ファイルはディスパッチ層のみを追加する）。
//! CPU は常に利用可能なため（`device::CpuDeviceProvider` と同じ位置付け）
//! 全 8 演算とも `Unsupported` を返す経路は持たない（TASK-1.9c の受け入れ
//! 条件「3 バックエンドが呼び分けられる」の参照実装として、CPU は常に
//! 実カーネルを実行できることを保証する）。

use std::cell::Cell;
use std::sync::OnceLock;

use fandhe_ai_tensor_core::buffer::{DeviceBuffer, DeviceBufferView, MemoryOps};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::{
    Activation, AdagradStepConfig, AdagradStepSegment, AdamStepConfig, AdamStepKind,
    AdamStepSegment, BackendOps, BatchNormTrainOutput, BceKind, BinaryElementwiseOp,
    ChecksumReadout, Conv2dParams, Conv3dParams, DType, DeviceMatrixLayout, DispatchFailureCell,
    EighFactors, FusionPlan, GemmChecksum, GruBackwardOutput, GruPointwiseOutput, HuberKind,
    InterpolateMode, KlDivTarget, LambMoments, LambStepConfig, LambStepSegment,
    LstmPointwiseOutput, MatrixNormOrd, MseReduction, PagedAttentionArgs, PagedKvLayout,
    Pool2dParams, QrFactors, RmsPropOptionalBuffers, RmsPropStepConfig, RmsPropStepSegment,
    ScatterReduce, SgdStepConfig, SgdStepSegment, ShapeError, SlogdetFactors, SvdFactors, Tensor,
    UnaryElementwiseOp, VectorNormOrd, adaptive_pool2d_out_shape, batch_norm_layout,
    gather_out_shape, im2col_out_shape, im2col3d_out_shape, interpolate_out_shape_for_mode,
    one_hot_out_shape, pad_out_shape, pool2d_out_shape, require_same_shape, row_norm_layout,
    row_softmax_layout, scatter_out_shape, sort_out_shape, topk_out_shape,
    validate_paged_attention, validate_paged_kv_append,
};

use crate::batch_norm;
use crate::gemm_blis::prepack::{PrepackSource, RESIDENT_W_PREPACK_ENABLED};
use crate::gemm_blis::{
    GemmTranspose, gemm_blis_bias_act_parallel, gemm_blis_bias_act_parallel_prepacked,
    gemm_blis_parallel, gemm_blis_parallel_nt, gemm_blis_parallel_tn,
    gemm_blis_serial_with_transpose,
};
use crate::kl_div;
use crate::layer_norm;
use crate::linalg::{self, LinalgError};
use crate::memory::{CpuBufferHandle, CpuMemory};
use crate::nll::{self, NllLayout};
use crate::paged_kv;
use crate::pooling;
use crate::rmsnorm::{self, match_rmsnorm_plan};
use crate::scan;
use crate::softmax::{self, match_softmax_plan};
use crate::{
    bce, constant_pad, elementwise, fused_elementwise, gather_scatter, huber, interpolate, mse,
    reduction, rnn_cell, scalar_elementwise, sort_topk, unique,
};

/// `CpuBackendOps` が `MemoryOps` を実装するための、プロセスワイドに共有
/// する単一 `CpuMemory`（イシュー #935・`docs/device-resident-update-design.md`
/// §3.3d「`AllocationTracker` の計測系列単一化」）。
///
/// `CpuBackendOps` は `#[derive(Debug, Default, Clone, Copy)] pub struct
/// CpuBackendOps;`（unit struct）であり、`fandhe-ai-backend-cpu` として
/// crates.io へ公開済みのためフィールド追加は破壊的変更になりうる
/// （実装計画 §3.2「CPU は `CpuBackendOps` が unit struct で公開済みの
/// ためフィールド追加不可」）。そのためプロセスワイド `static` で
/// `AllocationTracker` の計測系列を共有する（`CpuMemory::new()` を毎回
/// 呼ぶと `Arc<AllocationTracker>` が呼び出しごとに新規生成され、
/// `sgd_step_device` の一連の `alloc_zeroed`／`upload`／`download` 呼び出し
/// 間でピーク計測が繋がらなくなるため）。
fn shared_cpu_memory() -> &'static CpuMemory {
    static SHARED: OnceLock<CpuMemory> = OnceLock::new();
    SHARED.get_or_init(CpuMemory::new)
}

/// 共有本体が `None` 出力で `Some(buffer)` を返さなかった場合（実装上到達しない）の型付きエラー。
fn no_output() -> BackendError {
    BackendError::Unsupported("internal: shared core produced no output buffer".into())
}

/// CPU バックエンドの `BackendOps` 実装。状態を持たないゼロサイズ型
/// （CPU カーネルはホストメモリのみを扱い、CUDA `CudaDevice`／Metal
/// `MetalContext` のようなデバイスハンドルを必要としないため）。
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackendOps;

impl CpuBackendOps {
    /// 新規 `CpuBackendOps` を構築する。
    pub fn new() -> Self {
        Self
    }
}

/// `Tensor::contiguous()` 実体化後もなお `as_slice()` が `None` を返す
/// （契約上到達しないはずだが、`Tensor` 実装のバグに対する fail-safe と
/// して型付きエラーで受ける）場合の変換ヘルパー。shape 不一致ではなく
/// 実行時の契約違反であるため `BackendError::KernelLaunchFailed` を返す。
fn gemm_contiguity_fail_safe(msg: impl std::fmt::Display) -> BackendError {
    BackendError::KernelLaunchFailed(msg.to_string())
}

thread_local! {
    /// `gemm`／`gemm_resident_lhs` の呼び出しのうち、片側オペランドが
    /// dense な転置 view（[`dense_transposed_view`] が `Some` を返す
    /// 形状）と判定できず `Tensor::contiguous()` の再パックコピーへ
    /// フォールバックした回数（イシュー #1213）。`backend-metal::ops::
    /// RESIDENT_HOST_REPACK_COUNT` と同型の可観測点で、`#[cfg(test)]`
    /// クレート内テストから「NT/TN 判定が効いてフォールバックを通って
    /// いないこと」を検証するために使う（`pub(crate)`。クレート境界外の
    /// 統合テストからは参照できないため、外部テストファイルは数値一致
    /// のみを検証する契約とする。`RESIDENT_HOST_REPACK_COUNT` ドキュメント
    /// コメントと同じ設計判断）。
    pub(crate) static GEMM_HOST_REPACK_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// `t` が「dense な転置格納」（`Tensor::transpose_2d()` を経た zero-copy
/// view のうち、元テンソルが行優先連続だったもの）であれば、その
/// storage をそのまま借用したフラットスライスを返す（イシュー #1213）。
///
/// 判定条件は `rank() == 2 && strides() == [1, shape()[0]]`。これは
/// `Tensor::transpose_2d`（`transpose(0,1)` の薄い委譲）が行優先連続
/// テンソルへ適用された結果と同値であり、返るスライスは「転置元の
/// テンソル」を行優先で並べたバイト列そのものになる（呼び出し元が
/// `ATPackTile`／`BTPackTile`〈`crate::gemm_blis::pack`〉の `k_total`／
/// `m_total`／`n_total` を正しく解釈する前提。`gemm`／`gemm_resident_lhs`
/// のみが呼ぶ）。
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

/// `CpuBackendOps::gemm` の出力バッファをゼロ確保するしきい値（要素数）。
/// `gemm_reuse_phase_diag_tests` のフェーズ分解実測（`docs/perf/cpu-gemm-candle-gate-remeasurement.md` §15）で、
/// 出力確保 `alloc_c` が実測上意味を持つのは DGX Spark GB10 の N=2048（4,194,304 要素 = 16 MiB）のみで、
/// N=1024 以下は無視できる水準だった。しきい値未満は [`zeroed_output_with_threshold`] 内で
/// `vec![0.0f32; len]`（calloc 相当の逐次ゼロ確保）を使う。
///
/// **本番既定は `usize::MAX`（並列分岐を常に無効化）。** DGX Spark GB10・Apple M4 Max の両実機で、
/// 事前登録した判定規則（`docs/perf/cpu-gemm-candle-gate-remeasurement.md` §20.1・§20.1a）を計測後の緩和なしで
/// 機械適用した結果が verdict=REJECT（§20.7。DGX N=2048 の `alloc_c` が on/off で 2.1199 倍に増加・
/// 対照セル 8 中 3 が 1.05 超過・M4 Max N=512 が 0.9060 < 0.9524）だったため、無効化を確定既定とする。
/// 再検討は同一の事前登録規則を機械適用する将来の再計測に限る
/// （`docs/cpu-matmul-fixed-cost-design.md` §10 参照）。
pub(crate) const GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS: usize = usize::MAX;

/// [`GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS`] 以上の並列ゼロ書き込みにおける
/// rayon チャンク粒度（要素数。イシュー #1299）。`with_min_len` へ渡し
/// 過分割（タスク生成オーバーヘッドがゼロ書き込み自体を上回る）を防ぐ。
/// 256 KiB 分（`1 << 16` 要素 × 4 byte）はページ粒度（4〜16 KiB）より
/// 十分大きく、`gemm_blis` 側の並列粒度（`gemm_blis/mod.rs` の行パネル
/// 分割）と同じオーダーの経験則値。
pub(crate) const GEMM_OUTPUT_PARALLEL_ZERO_MIN_CHUNK_ELEMS: usize = 1 << 16;

/// `CpuBackendOps::gemm` の出力バッファ確保（設計は `docs/cpu-matmul-fixed-cost-design.md` §3.C 案 1a）。
/// [`GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS`] しきい値で分岐する:
///
/// - 未満: `vec![0.0f32; len]`（calloc 相当の逐次ゼロ確保）
/// - 以上: `Vec::with_capacity(len)`（非ゼロ確保）へ rayon で並列に `0.0f32` を書き込む
///   （`RepeatN` を `with_min_len` で粗くチャンク分割し `collect_into_vec` で埋める）。
///   ゼロ書き込みを複数スレッドへ分散し、単一スレッドが `len` 全体を触る経路より `alloc_c` 区間を縮める狙い。
///
/// どちらの分岐も返す `Vec<f32>` は「長さ `len`・全要素 `0.0f32`」で意味的に同一（`zeroed_output_tests` で
/// 全要素 `to_bits() == 0` を固定）。`gemm_blis_parallel` 系カーネルは出力へ蓄積するだけ（読み出さない）契約のため、
/// ゼロ書き込みの順序・並列度は `C = A @ B` の bit 完全一致に影響しない（`tests/gemm_output_alloc_bit_exact.rs`）。
/// `unsafe` は使わない（`set_len`／`alloc_zeroed` 直呼びは不採用。`docs/cpu-matmul-fixed-cost-design.md` §3.C）。
pub(crate) fn zeroed_output_with_threshold(len: usize, min_elems: usize) -> Vec<f32> {
    if len < min_elems {
        return fandhe_ai_tensor_core::alloc::take_zeroed_f32(len);
    }
    use rayon::iter::{IndexedParallelIterator, repeat_n};
    let mut out = Vec::with_capacity(len);
    repeat_n(0.0f32, len)
        .with_min_len(GEMM_OUTPUT_PARALLEL_ZERO_MIN_CHUNK_ELEMS)
        .collect_into_vec(&mut out);
    out
}

/// [`zeroed_output_with_threshold`] を本番既定しきい値
/// （[`GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS`]）で呼ぶ薄いラッパー
/// （`CpuBackendOps::gemm` の唯一の呼び出し口。イシュー #1299）。
pub(crate) fn zeroed_output(len: usize) -> Vec<f32> {
    zeroed_output_with_threshold(len, GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS)
}

/// `gemm`／`gemm_fp32_strict_into` 共通の転置判定付きディスパッチ（`gemm_fp32_strict_into` の staging 直接書き込み経路
/// でも NT/TN 入口を共有する）。`out` は呼び出し元がゼロ初期化済みの `m*n` スライス（累積カーネル契約。`gemm` doc 参照）。
/// `a`／`b` の片側が `dense_transposed_view` で判定できる転置格納なら `contiguous()` の再パックコピーを経由せず
/// [`gemm_blis_parallel_tn`]／[`gemm_blis_parallel_nt`] へ渡し、それ以外は [`gemm_blis_parallel`] へフォールバックする
/// （再パック回数は `GEMM_HOST_REPACK_COUNT` へ計上）。`ctx` はエラーメッセージ先頭の呼び出し元名。
fn gemm_into_slice(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    ctx: &str,
) -> Result<(), BackendError> {
    match (dense_transposed_view(a), dense_transposed_view(b)) {
        (Some(at), None) => {
            // TN: a は転置格納（at: 論理形状 [k,m] 行優先）、b は通常。
            if !b.is_contiguous() {
                GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
            }
            let b_owned = b.contiguous();
            let b_slice = b_owned.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe(format!("{ctx}: rhs not contiguous after contiguous()"))
            })?;
            gemm_blis_parallel_tn(at, b_slice, out, m, n, k)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        }
        (None, Some(bt)) => {
            // NT: b は転置格納（bt: 論理形状 [n,k] 行優先）、a は通常。
            if !a.is_contiguous() {
                GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
            }
            let a_owned = a.contiguous();
            let a_slice = a_owned.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe(format!("{ctx}: lhs not contiguous after contiguous()"))
            })?;
            gemm_blis_parallel_nt(a_slice, bt, out, m, n, k)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        }
        _ => {
            // TT（両方転置）・判定不能（一般 stride・broadcast 等）:
            // 従来どおり両オペランドを contiguous() で実体化する
            // （`Tensor::as_slice` は非 contiguous では `None` を返す
            // 契約。`crates/tensor-core/src/tensor.rs` 参照）。
            if !a.is_contiguous() {
                GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
            }
            if !b.is_contiguous() {
                GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
            }
            let a_owned = a.contiguous();
            let b_owned = b.contiguous();
            let a_slice = a_owned.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe(format!("{ctx}: lhs not contiguous after contiguous()"))
            })?;
            let b_slice = b_owned.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe(format!("{ctx}: rhs not contiguous after contiguous()"))
            })?;
            gemm_blis_parallel(a_slice, b_slice, out, m, n, k)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        }
    }
    Ok(())
}

/// バッチ GEMM の 1 オペランドを実体化せずに指す view（batch 軸の broadcast と末尾 2 軸の転置を許す）。
struct BatchedOperand {
    /// 参照先 storage（view 判定に失敗したときは正規化済みの実体）。
    tensor: Tensor<f32>,
    /// 出力 batch 軸ごとの要素 stride（broadcast 軸は 0）。
    batch_strides: Vec<usize>,
    /// 末尾 2 軸が転置格納（論理 `[rows, cols]` の実体が `[cols, rows]` 行優先）。
    transposed: bool,
}

impl BatchedOperand {
    /// 実体化せずに指せない（一般 stride・負 stride 等）ときは `None`。
    fn view(t: &Tensor<f32>, batch_shape: &[usize], rows: usize, cols: usize) -> Option<Self> {
        let rank = t.rank();
        if rank < 2 || t.shape()[rank - 2..] != [rows, cols] || rows == 0 || cols == 0 {
            return None;
        }
        let tb = &t.shape()[..rank - 2];
        if tb.len() > batch_shape.len() {
            return None;
        }
        let st = t.strides();
        if st.iter().any(|&s| s < 0) {
            return None;
        }
        let (s_r, s_c) = (st[rank - 2], st[rank - 1]);
        let transposed = if s_r == cols as isize && s_c == 1 {
            false
        } else if s_r == 1 && s_c == rows as isize {
            true
        } else {
            return None;
        };
        let lead = batch_shape.len() - tb.len();
        let mut batch_strides = vec![0usize; batch_shape.len()];
        for (i, &d) in tb.iter().enumerate() {
            if d == batch_shape[lead + i] {
                batch_strides[lead + i] = if d == 1 { 0 } else { st[i] as usize };
            } else if d != 1 {
                return None;
            }
        }
        t.as_view_slice()?;
        Some(Self {
            tensor: t.clone(),
            batch_strides,
            transposed,
        })
    }

    /// 実体化経路（従来の `normalize_batched_operand`）。`[B, rows, cols]` 行優先になる。
    fn materialized(
        t: &Tensor<f32>,
        batch_shape: &[usize],
        rows: usize,
        cols: usize,
    ) -> Result<Self, BackendError> {
        GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
        let tensor = fandhe_ai_tensor_core::normalize_batched_operand(t, batch_shape, rows, cols)?;
        Ok(Self {
            tensor,
            batch_strides: vec![rows * cols],
            transposed: false,
        })
    }

    /// 平坦化 batch 添字 `i` の行列を `rows*cols` 要素のスライスで返す。範囲外は fail-safe で `None`。
    fn matrix(&self, i: usize, batch_shape: &[usize], len: usize) -> Option<&[f32]> {
        let data = self.tensor.as_view_slice()?;
        let mut rem = i;
        let mut off = 0usize;
        if self.batch_strides.len() == 1 && batch_shape.len() != 1 {
            off = i.checked_mul(self.batch_strides[0])?;
        } else {
            for (axis, &d) in batch_shape.iter().enumerate().rev() {
                off = off.checked_add((rem % d).checked_mul(self.batch_strides[axis])?)?;
                rem /= d;
            }
        }
        data.get(off..off.checked_add(len)?)
    }
}

/// バッチ GEMM の並列化方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchGemmStrategy {
    /// バッチを直列に回し、各 GEMM を内部の 2D 分配で並列化する（従来経路）。
    PerGemmParallel,
    /// バッチ方向を rayon で分け、各 GEMM は直列で計算する。
    BatchParallel,
}

/// バッチ並列へ切り替える 1 GEMM の仕事量 `m*n*k` の上限（2^24。C3 の 128x448x256 を含む）。
/// x86_64 掃引で 256^3 以下は概ね 1.3 倍以上速く、512^3 は B>=16 で 1 倍前後のため除外する。
pub(crate) const BATCH_PARALLEL_MAX_MNK: usize = 1 << 24;

/// 並列版が SME を選ぶ形をバッチ並列にするときの、ワーカー数あたりの最小バッチ数。
/// 根拠: `docs/perf/logs/gemm-batched-strategy-c3-4899/`（C3 dX の 2 形で約 1.19 ms/回短縮）。
/// SME 領域の格子測定による確定は未実施（`docs/perf/train-c3-step-breakdown.md` 参照）。
const BATCH_PARALLEL_SME_MIN_BATCH_PER_THREAD: usize = 1;

/// SME 選択形をバッチ並列にする仕事量 `m*n*k` の上限（初期値は非 SME と同じ境界）。
const BATCH_PARALLEL_SME_MAX_MNK: usize = 1 << 24;

/// 経路選択（純関数）。バッチ数がワーカー数以上で 1 GEMM が小さい形だけバッチ並列にする。
/// K 方向の縮約順はどちらも同じで、変わるのは M・N の分け方だけ（SME 形は直列側が NEON に
/// なるが、SME 契約上 K 昇順の逐次 FMA で bit 一致する）。m=64 専用経路の形は従来経路に残す。
fn choose_batch_strategy_for(
    batch_len: usize,
    (m, k, n): (usize, usize, usize),
    num_threads: usize,
    transposes: (bool, bool),
    sme_selected: bool,
    thin_selected: bool,
) -> BatchGemmStrategy {
    let work = m.saturating_mul(n).saturating_mul(k);
    if transposes == (true, true) || thin_selected {
        return BatchGemmStrategy::PerGemmParallel;
    }
    let (min_batch, max_work) = if sme_selected {
        (
            num_threads
                .saturating_mul(BATCH_PARALLEL_SME_MIN_BATCH_PER_THREAD)
                .max(2),
            BATCH_PARALLEL_SME_MAX_MNK,
        )
    } else {
        (num_threads.max(2), BATCH_PARALLEL_MAX_MNK)
    };
    if batch_len >= min_batch && work <= max_work {
        BatchGemmStrategy::BatchParallel
    } else {
        BatchGemmStrategy::PerGemmParallel
    }
}

/// [`choose_batch_strategy_for`] へ本番のカーネル選択を渡す。
fn choose_batch_strategy(
    batch_len: usize,
    (m, k, n): (usize, usize, usize),
    num_threads: usize,
    transposes: (bool, bool),
) -> BatchGemmStrategy {
    let transpose = match transposes {
        (false, false) => GemmTranspose::Nn,
        (true, false) => GemmTranspose::Tn,
        (false, true) => GemmTranspose::Nt,
        (true, true) => return BatchGemmStrategy::PerGemmParallel,
    };
    choose_batch_strategy_for(
        batch_len,
        (m, k, n),
        num_threads,
        transposes,
        crate::gemm_blis::production_sme_selected(m, n, k),
        crate::gemm_blis::thin_m64_selected(m, n, k, transpose),
    )
}

/// `a`・`b`（batch 軸は出力 batch 軸へ broadcast 可）の各バッチを `out`（ゼロ初期化済み・`B*m*n`）へ書く。
/// broadcast と転置 view は実体化せず NN／NT／TN を選ぶ。TT と一般 stride は従来どおり実体化する。
fn gemm_batched_into(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    batch_shape: &[usize],
    shape: (usize, usize, usize),
    out: &mut [f32],
) -> Result<(), BackendError> {
    gemm_batched_into_with_strategy(a, b, batch_shape, shape, out, None)
}

/// [`gemm_batched_into`] の本体。`forced` が `Some` なら経路選択を上書きする（テスト・計測用）。
fn gemm_batched_into_with_strategy(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    batch_shape: &[usize],
    (m, k, n): (usize, usize, usize),
    out: &mut [f32],
    forced: Option<BatchGemmStrategy>,
) -> Result<(), BackendError> {
    let batch_len: usize = batch_shape.iter().product();
    let mut av = match BatchedOperand::view(a, batch_shape, m, k) {
        Some(v) => v,
        None => BatchedOperand::materialized(a, batch_shape, m, k)?,
    };
    let bv = match BatchedOperand::view(b, batch_shape, k, n) {
        Some(v) => v,
        None => BatchedOperand::materialized(b, batch_shape, k, n)?,
    };
    if av.transposed && bv.transposed {
        av = BatchedOperand::materialized(a, batch_shape, m, k)?;
    }
    let mn = m * n;
    let fail = |what: &str| gemm_contiguity_fail_safe(format!("gemm_batched: {what} out of range"));
    let transpose = match (av.transposed, bv.transposed) {
        (false, false) => GemmTranspose::Nn,
        (true, false) => GemmTranspose::Tn,
        (false, true) => GemmTranspose::Nt,
        (true, true) => return Err(fail("TT")),
    };
    let strategy = forced.unwrap_or_else(|| {
        choose_batch_strategy(
            batch_len,
            (m, k, n),
            crate::thread_limit::effective_num_threads(rayon::current_num_threads()),
            (av.transposed, bv.transposed),
        )
    });
    if strategy == BatchGemmStrategy::BatchParallel && mn > 0 && batch_len > 0 {
        use rayon::prelude::*;
        let (av, bv) = (&av, &bv);
        return crate::gb10_affinity::with_gb10_affinity_if_applicable(m, n, k, || {
            out.par_chunks_mut(mn).enumerate().try_for_each(|(i, dst)| {
                let a_i = av
                    .matrix(i, batch_shape, m * k)
                    .ok_or_else(|| fail("lhs"))?;
                let b_i = bv
                    .matrix(i, batch_shape, k * n)
                    .ok_or_else(|| fail("rhs"))?;
                gemm_blis_serial_with_transpose(a_i, b_i, dst, m, n, k, transpose)
                    .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))
            })
        });
    }
    for i in 0..batch_len {
        let a_i = av
            .matrix(i, batch_shape, m * k)
            .ok_or_else(|| fail("lhs"))?;
        let b_i = bv
            .matrix(i, batch_shape, k * n)
            .ok_or_else(|| fail("rhs"))?;
        let dst = &mut out[i * mn..(i + 1) * mn];
        let r = match transpose {
            GemmTranspose::Nn => gemm_blis_parallel(a_i, b_i, dst, m, n, k),
            GemmTranspose::Tn => gemm_blis_parallel_tn(a_i, b_i, dst, m, n, k),
            GemmTranspose::Nt => gemm_blis_parallel_nt(a_i, b_i, dst, m, n, k),
        };
        r.map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
    }
    Ok(())
}

/// [`MemoryOps`] の CPU 実装（イシュー #935）。`shared_cpu_memory()`
/// （プロセスワイド共有 `CpuMemory`）へ委譲する薄いラッパー。
impl MemoryOps for CpuBackendOps {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        shared_cpu_memory().alloc_zeroed(shape)
    }

    fn upload(&self, tensor: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        shared_cpu_memory().upload(tensor)
    }

    fn download(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        shared_cpu_memory().download(buffer)
    }

    /// [`MemoryOps::download_owned`] の CPU 実装。委譲しないと既定のコピー版がホットパス
    /// （autodiff・facade が通る `CpuBackendOps`）で使われ効果が失われるため、明示的に転送する
    /// （`with_host_view` と同じ）。
    fn download_owned(&self, buffer: DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        shared_cpu_memory().download_owned(buffer)
    }

    /// [`MemoryOps::upload_into`] の CPU 実装（イシュー #1212）。CPU の
    /// 「デバイス」はホストメモリそのものであるため、実データは
    /// `contiguous()` した `tensor` を `dst` の `CpuBufferHandle::data`
    /// 該当範囲へ `copy_from_slice` するだけで完結する（FFI・実転送
    /// なし。`upload` の CPU 実装と同じ位置付け）。
    fn upload_into(
        &self,
        tensor: &Tensor<f32>,
        dst: &mut DeviceBuffer<f32>,
        dst_offset: usize,
    ) -> Result<(), BackendError> {
        upload_into_cpu_buffer(tensor, dst, dst_offset)
    }

    /// [`MemoryOps::with_host_view`] の CPU 実装。`shared_cpu_memory()` へ委譲しないと既定実装
    /// （`download` 経由のコピー）へフォールバックし、`crate::memory::CpuMemory::with_host_view` の
    /// コピーなし借用の効果が `CpuBackendOps` 経由の呼び出し（`facade`／`autodiff` からの実到達経路）で
    /// 失われるため、他のメソッドと同じ委譲パターンで明示的に転送する。
    fn with_host_view(
        &self,
        buffer: &DeviceBuffer<f32>,
        f: &mut dyn FnMut(&[f32]),
    ) -> Result<(), BackendError> {
        shared_cpu_memory().with_host_view(buffer, f)
    }
}

/// [`MemoryOps::upload_into`] の CPU 実装本体。`CpuBackendOps`・
/// `crate::memory::CpuMemory` の両実装（本ファイルと `memory.rs`）が
/// 同一ロジックを共有する（`impl MemoryOps for CpuBackendOps` doc
/// 「ホットパス」参照。契約は完全に同一のため 1 箇所にまとめる）。
///
/// 範囲検査（REQ-8「カーネル側の手動境界チェックを省略しない」・
/// OWASP A03）: `dst_offset + tensor.numel()` を `checked_add` で検査し、
/// `dst.numel()` を超える場合は書き込み前に `InvalidArgument` で拒否する。
pub(crate) fn upload_into_cpu_buffer(
    tensor: &Tensor<f32>,
    dst: &mut DeviceBuffer<f32>,
    dst_offset: usize,
) -> Result<(), BackendError> {
    if dst.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    let contiguous = tensor.contiguous();
    let src = contiguous.as_slice().ok_or_else(|| {
        gemm_contiguity_fail_safe("upload_into: tensor not contiguous after contiguous()")
    })?;
    let numel = src.len();
    let end = dst_offset.checked_add(numel).ok_or_else(|| {
        BackendError::InvalidArgument(
            "upload_into: dst_offset + tensor.numel() overflowed usize".to_string(),
        )
    })?;
    if end > dst.numel() {
        return Err(BackendError::InvalidArgument(format!(
            "upload_into: write range [{dst_offset}, {end}) exceeds dst buffer length {}",
            dst.numel()
        )));
    }
    let handle = dst
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    handle.data_mut()[dst_offset..end].copy_from_slice(src);
    Ok(())
}

/// `BackendOps::gemm_resident_rhs`／`gemm_resident_rhs_act` の共有本体
/// （イシュー #1044）。両メソッドとも shape 検証・`DeviceBufferView`
/// のゼロコピー読み出し（`downcast_handle` 直読み + オフセット範囲
/// スライス）は同一で、epilogue の `act` のみが異なるため 1 箇所に
/// まとめる（`gemm` 本体を 2 か所に複製しない）。
fn gemm_resident_rhs_impl(
    a: &Tensor<f32>,
    w: DeviceBufferView<'_>,
    bias: Option<DeviceBufferView<'_>>,
    act: Activation,
) -> Result<Tensor<f32>, BackendError> {
    gemm_resident_rhs_impl_with(a, w, bias, act, RESIDENT_W_PREPACK_ENABLED)
}

/// [`gemm_resident_rhs_impl`] の本体。`prepack_enabled` が true のとき、W（B 側）の pack 済み
/// 全幅 panel を W のハンドルのキャッシュから引き当てる（#3200。既定の呼び出しはゲート
/// `RESIDENT_W_PREPACK_ENABLED`〈既定 OFF〉を渡す。単体テストは true を渡して ON 経路を強制する）。
fn gemm_resident_rhs_impl_with(
    a: &Tensor<f32>,
    w: DeviceBufferView<'_>,
    bias: Option<DeviceBufferView<'_>>,
    act: Activation,
    prepack_enabled: bool,
) -> Result<Tensor<f32>, BackendError> {
    if w.device() != Device::Cpu {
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
    let w_handle = w
        .buffer()
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let w_slice = &w_handle.data()[w.offset()..w.offset() + w.numel()];

    let bias_handle = match bias {
        Some(b) => {
            if b.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            if b.shape() != [n] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![n],
                }));
            }
            let handle = b
                .buffer()
                .downcast_handle::<CpuBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            Some(&handle.data()[b.offset()..b.offset() + b.numel()])
        }
        None => None,
    };

    let a_owned = a.contiguous();
    let a_slice = a_owned.as_slice().ok_or_else(|| {
        gemm_contiguity_fail_safe("gemm_resident_rhs: lhs not contiguous after contiguous()")
    })?;

    let mut out = vec![0.0f32; m * n];
    let prepack = prepack_enabled.then(|| PrepackSource {
        cache: w_handle.prepack_cache(),
        offset: w.offset(),
    });
    gemm_blis_bias_act_parallel_prepacked(
        a_slice,
        w_slice,
        &mut out,
        m,
        n,
        k,
        bias_handle,
        act,
        prepack,
    )
    .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
    Tensor::new(out, &[m, n]).map_err(BackendError::ShapeMismatch)
}

/// [`BackendOps::linear_forward_device`] の本体（#3200 で trait 実装から切り出した）。
/// `prepack_enabled` が true のとき、W（B 側）の pack 済み全幅 panel を W のハンドルのキャッシュから
/// 引き当てる。infer チェーン（`predict_device_chain`）が通る forward の B で、train forward の
/// `gemm_resident_rhs_impl_with` と同じく決定記録 §6 の「forward の B」に当たる。
fn linear_forward_device_with(
    a: &DeviceBuffer<f32>,
    w: DeviceBufferView<'_>,
    bias: Option<DeviceBufferView<'_>>,
    act: Activation,
    prepack_enabled: bool,
) -> Result<DeviceBuffer<f32>, BackendError> {
    linear_forward_device_core(a, w, bias, act, prepack_enabled, None)?.ok_or_else(|| {
        BackendError::Unsupported("linear_forward_device: internal: no output produced".into())
    })
}

/// [`linear_forward_device_with`]（確保版）と `linear_forward_device_into_tracked`（`out` 書き込み版・
/// イシュー #3253）が共有する本体。検査とカーネル呼び出しを 1 本にして二重に持たない
/// （CUDA の `*_core` と同じ構成。`docs/compat-resident-train-step-decision.md` §13）。
/// `out` が `None` なら確保して `Some(buffer)` を返し、`Some(out)` なら事前検査の後に 0 埋めして
/// 書き込み `None` を返す（BLIS は C を load して書き戻すため 0 埋めが bit 一致の前提）。
fn linear_forward_device_core(
    a: &DeviceBuffer<f32>,
    w: DeviceBufferView<'_>,
    bias: Option<DeviceBufferView<'_>>,
    act: Activation,
    prepack_enabled: bool,
    out: Option<&mut DeviceBuffer<f32>>,
) -> Result<Option<DeviceBuffer<f32>>, BackendError> {
    if a.device() != Device::Cpu || w.device() != Device::Cpu {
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

    let a_handle = a
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    if a_handle.data().len() != a.numel() {
        // `DeviceBuffer::new` 経由で構築される限り到達しないはずだが、
        // shape とハンドル実体のずれを本番経路で `unwrap`/`expect` に
        // 頼らず検出する（REQ-8・OWASP A03 と同種の防御）。
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch {
                expected: a.numel(),
                actual: a_handle.data().len(),
            },
        ));
    }
    let a_slice = a_handle.data();

    let w_handle = w
        .buffer()
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let w_slice = &w_handle.data()[w.offset()..w.offset() + w.numel()];

    let bias_handle_slice = match bias {
        Some(b) => {
            if b.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            if b.shape() != [n] {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: b.shape().to_vec(),
                    rhs: vec![n],
                }));
            }
            let handle = b
                .buffer()
                .downcast_handle::<CpuBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            Some(&handle.data()[b.offset()..b.offset() + b.numel()])
        }
        None => None,
    };

    // 未対応 act は GEMM の前に `Unsupported` で拒否する（fail-closed。
    // 融合カーネルの `UnsupportedActivation` が `KernelLaunchFailed` へ
    // 変わるとチェーン全体のフォールバック判定が壊れるため）。
    match act {
        Activation::None | Activation::Relu => {}
        _ => {
            return Err(BackendError::Unsupported(format!(
                "linear_forward_device: unsupported activation {act:?}"
            )));
        }
    }

    // `m * n` はホスト入力由来の shape 積であり、アロケーション前に
    // オーバーフロー検査を行う（REQ-8・OWASP A03。`reduction.rs` の
    // `ElementCountOverflow` 使用箇所と同一方針）。
    let out_len = m.checked_mul(n).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let prepack = prepack_enabled.then(|| PrepackSource {
        cache: w_handle.prepack_cache(),
        offset: w.offset(),
    });
    match out {
        None => {
            let mut buf = vec![0.0f32; out_len];
            gemm_blis_bias_act_parallel_prepacked(
                a_slice,
                w_slice,
                &mut buf,
                m,
                n,
                k,
                bias_handle_slice,
                act,
                prepack,
            )
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
            shared_cpu_memory().wrap_vec(buf, vec![m, n]).map(Some)
        }
        Some(out) => {
            // 書き込み前に out の device・shape・実体長をすべて検査する（Err 時は out 不変）。
            train_chain_parts::check_cpu_into_out(out, &[m, n])?;
            let dst = train_chain_parts::out_slice_mut(out, out_len)?;
            dst.fill(0.0);
            gemm_blis_bias_act_parallel_prepacked(
                a_slice,
                w_slice,
                dst,
                m,
                n,
                k,
                bias_handle_slice,
                act,
                prepack,
            )
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
            Ok(None)
        }
    }
}

impl BackendOps for CpuBackendOps {
    fn device(&self) -> Device {
        Device::Cpu
    }

    fn reduce_leading_axis_f64(
        &self,
        data: &[f32],
        n: usize,
        inner: usize,
    ) -> Result<Vec<f32>, BackendError> {
        crate::grad_reduce::reduce_leading_axis_f64_par(data, n, inner)
            .map_err(BackendError::ShapeMismatch)
    }

    fn bias_grad_channels_f64(
        &self,
        data: &[f32],
        n: usize,
        c: usize,
        p: usize,
    ) -> Result<Vec<f32>, BackendError> {
        crate::grad_reduce::bias_grad_channels_f64_par(data, n, c, p)
            .map_err(BackendError::ShapeMismatch)
    }

    /// 形の判定は順伝播と同じ `conv_pool_fused::supports_shapes`。
    fn supports_conv1d_relu_add_max_forward(
        &self,
        x_shape: &[usize],
        w_shape: &[usize],
        b_shape: Option<&[usize]>,
        mask_shape: &[usize],
        padding: usize,
    ) -> bool {
        crate::conv_pool_fused::supports_shapes(x_shape, w_shape, b_shape, mask_shape, padding)
    }

    /// 融合順伝播（等級 1）。eager と同じメソッドの合成で、委譲先は `conv_pool_fused::forward`。
    fn conv1d_relu_add_max_forward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        b: Option<&Tensor<f32>>,
        mask: &Tensor<f32>,
        padding: usize,
    ) -> Result<fandhe_ai_tensor_core::conv_pool_ref::ConvPoolForward, BackendError> {
        crate::conv_pool_fused::forward(self, x, w, b, mask, padding)
    }

    /// 疎な逆伝播。参照核と bit 一致する並列版（`conv_pool_fused::sparse_backward_par`）。
    fn conv1d_relu_add_max_backward(
        &self,
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        arg: &Tensor<i32>,
        g: &Tensor<f32>,
        padding: usize,
        need: fandhe_ai_tensor_core::conv_pool_ref::ConvPoolNeed,
    ) -> Result<fandhe_ai_tensor_core::conv_pool_ref::ConvPoolGrads, BackendError> {
        crate::conv_pool_fused::sparse_backward_par(x, w, arg, g, padding, need)
    }

    fn conv2d_dx_fused(
        &self,
        weight: &Tensor<f32>,
        g4: &Tensor<f32>,
        input_shape: &[usize],
        params: &Conv2dParams,
    ) -> Result<Option<Tensor<f32>>, BackendError> {
        if !crate::conv_bwd_dx_fused::DX_FUSED_ENABLED {
            return Ok(None);
        }
        crate::conv_bwd_dx_fused::dx_fused(weight, g4, input_shape, params, true)
    }

    /// `CpuBackendOps` 自身が [`MemoryOps`] を実装する（上記 `impl
    /// MemoryOps for CpuBackendOps`）ため、`self` をそのまま返す
    /// （イシュー #935）。
    fn memory_ops(&self) -> Option<&dyn MemoryOps> {
        Some(self)
    }

    /// CPU は呼び出しの中で同期実行する（待つべき仕事が無い）ため即 `Ok(())`（イシュー #3254 P7。
    /// `BackendOps::synchronize_device` の CPU 実装）。
    fn synchronize_device(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// `TypedOps<f64>` の CPU 実装（`crate::typed_f64`。イシュー #1697・
    /// 親 #1649）への capability accessor。`CpuBackendOps` 自身が
    /// `impl TypedOps<f64> for CpuBackendOps`（`typed_f64.rs`）を実装する
    /// ため、`memory_ops` と同じパターンで `self` をそのまま返す。
    /// f16（#1698）・bf16（#1699）とも下記アクセサでオーバーライド済み。
    fn typed_ops_f64(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<f64>> {
        Some(self)
    }

    /// `BackendOps::typed_ops_f16` の CPU 実装（イシュー #1698・親 #1649）。
    /// `CpuBackendOps` 自身が [`fandhe_ai_tensor_core::TypedOps<half::f16>`]
    /// を実装する（`crate::typed_f16` 参照。f16 をソフトウェア変換で f32
    /// へ昇格し既存 f32 カーネルへ委譲するラッパー）ため、`memory_ops`
    /// と同じく `self` をそのまま返す。
    fn typed_ops_f16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<half::f16>> {
        Some(self)
    }

    /// `crate::typed_bf16`（イシュー #1699）が `CpuBackendOps` へ
    /// `impl TypedOps<half::bf16>` を実装しているため、`memory_ops` と
    /// 同じ「`Some(self)` を返す capability accessor オーバーライド」
    /// パターンで結線する。
    fn typed_ops_bf16(&self) -> Option<&dyn fandhe_ai_tensor_core::TypedOps<half::bf16>> {
        Some(self)
    }

    /// `crate::cast`（イシュー #1750）が `CpuBackendOps` へ
    /// `impl CastOps` を実装しているため、`typed_ops_bf16` と同じ
    /// `Some(self)` パターンで結線する。
    fn cast_ops(&self) -> Option<&dyn fandhe_ai_tensor_core::CastOps> {
        Some(self)
    }

    /// SGD の 1 パラメータ分の更新を in-place で実行する（設計 `docs/device-resident-update-design.md` §3.2・§5.2）。
    /// CPU は「デバイス」がホストメモリそのものなので、`downcast_handle_mut` で取り出した `Vec<f32>` を
    /// 直接書き換えるだけで完結する（転送コストゼロ）。
    ///
    /// 更新式の項順序は `fandhe_ai_autodiff::optim::sgd::Sgd::step`（ホスト参照実装）と同一
    /// （weight_decay → momentum〈`is_first_step` で `b ← g` 分岐〉→ nesterov → 減算）。
    /// 丸めは `.claude/rules/coding-rust.md` の FMA 契約統一に従い `f32::mul_add` を使う（CUDA `fmaf`／
    /// Metal `fma` と揃えるため。`Sgd::step` 自身は PyTorch 参照 fixture との parity を優先して `mul_add` を
    /// 使わない別契約で、本メソッドは 3 バックエンド間一致が目的のため対象が異なる）。
    ///
    /// 添字ループは境界検査・分岐・早期 return を内包して自動ベクトル化が効かないため、ハンドル実体の長さ
    /// （param・grad・velocity）を書き込み前にすべて検証してから、確定したスライスの zip 反復
    /// （`sgd_step_slices`）へ委ねる。長さ検証が手動境界検査（REQ-8）で、エラー時はどの要素も更新前のまま。
    fn sgd_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        velocity: Option<&mut DeviceBuffer<f32>>,
        config: &SgdStepConfig,
    ) -> Result<(), BackendError> {
        sgd_step_impl(param, grad, velocity, config, None)
    }

    /// `fandhe_ai_autodiff::nn::optim::{adam::Adam::step, adamw::AdamW::
    /// step}` の演算列を逐語再現する CPU 実装（イシュー #1959。
    /// `AdamStepConfig` doc コメント参照）。`sgd_step_device` と同じ
    /// shape・device 検査パターンを踏襲する。
    fn adam_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        m: &mut DeviceBuffer<f32>,
        v: &mut DeviceBuffer<f32>,
        config: &AdamStepConfig,
    ) -> Result<(), BackendError> {
        adam_step_impl(param, grad, m, v, config, None)
    }

    /// `fandhe_ai_autodiff::nn::optim::rmsprop::RmsProp::
    /// step_with_slot_hparams` の内側ループを逐語再現する CPU 実装
    /// （イシュー #2175。`RmsPropStepConfig` doc コメント参照）。
    /// `adam_step_device` と同じ shape・device 検査パターンを踏襲する。
    fn rmsprop_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        square_avg: &mut DeviceBuffer<f32>,
        optional: RmsPropOptionalBuffers<'_>,
        config: &RmsPropStepConfig,
    ) -> Result<(), BackendError> {
        rmsprop_step_impl(param, grad, square_avg, optional, config, None)
    }

    /// `fandhe_ai_autodiff::nn::optim::adagrad::Adagrad::
    /// step_with_slot_hparams` の内側ループを逐語再現する CPU 実装
    /// （イシュー #2175。`AdagradStepConfig` doc コメント参照）。
    fn adagrad_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        state_sum: &mut DeviceBuffer<f32>,
        config: &AdagradStepConfig,
    ) -> Result<(), BackendError> {
        adagrad_step_impl(param, grad, state_sum, config, None)
    }

    /// `fandhe_ai_autodiff::nn::optim::lamb::Lamb::step_with_slot_hparams`
    /// の 3 フェーズ契約（計算 → 全 segment 検証 → コミット）を再現する
    /// CPU 実装（イシュー #2175。`LambStepConfig` doc コメント参照）。
    ///
    /// `segment_numels` は連結バッファ内の各パラメータ（layer）の要素数
    /// を登録順に並べたもの。全 segment の計算・検証が完了してから
    /// 初めて `param`／`m`／`v` を書き戻す（`.claude/rules/security.md`
    /// A08「どの要素も書き込む前に検査する」契約。非有限検出時は
    /// `param`／`m`／`v` を一切変更しない no-op 失敗として
    /// `InvalidArgument` を返す）。
    fn lamb_step_device(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        segment_numels: &[usize],
        config: &LambStepConfig,
    ) -> Result<(), BackendError> {
        lamb_step_impl(param, grad, moments, segment_numels, config, None)
    }

    fn supports_grouped_optimizer_step(&self) -> bool {
        true
    }

    /// 区間テーブル版 SGD（イシュー #3837・`docs/autodiff-param-groups-decision.md`
    /// §19）。スカラー版と同じ `sgd_step_impl` を使い、区間ごとに lr／weight_decay を
    /// 上書きした `sgd_step_slices` を適用する（bit 一致は構造で保証）。
    fn sgd_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        velocity: Option<&mut DeviceBuffer<f32>>,
        config: &SgdStepConfig,
        segments: &[SgdStepSegment],
    ) -> Result<(), BackendError> {
        sgd_step_impl(param, grad, velocity, config, Some(segments))
    }

    /// 区間テーブル版 Adam／AdamW（`sgd_step_device_grouped` と同型）。
    fn adam_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &AdamStepConfig,
        segments: &[AdamStepSegment],
    ) -> Result<(), BackendError> {
        adam_step_impl(param, grad, moments.m, moments.v, config, Some(segments))
    }

    /// 区間テーブル版 RmsProp（`sgd_step_device_grouped` と同型）。
    fn rmsprop_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        square_avg: &mut DeviceBuffer<f32>,
        optional: RmsPropOptionalBuffers<'_>,
        config: &RmsPropStepConfig,
        segments: &[RmsPropStepSegment],
    ) -> Result<(), BackendError> {
        rmsprop_step_impl(param, grad, square_avg, optional, config, Some(segments))
    }

    /// 区間テーブル版 Adagrad（`sgd_step_device_grouped` と同型）。
    fn adagrad_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        state_sum: &mut DeviceBuffer<f32>,
        config: &AdagradStepConfig,
        segments: &[AdagradStepSegment],
    ) -> Result<(), BackendError> {
        adagrad_step_impl(param, grad, state_sum, config, Some(segments))
    }

    /// 区間テーブル版 LAMB。1 層 1 行（`segments[i].numel` が層 i の要素数）。
    fn lamb_step_device_grouped(
        &self,
        param: &mut DeviceBuffer<f32>,
        grad: &DeviceBuffer<f32>,
        moments: LambMoments<'_>,
        config: &LambStepConfig,
        segments: &[LambStepSegment],
    ) -> Result<(), BackendError> {
        let numels: Vec<usize> = segments.iter().map(|s| s.numel).collect();
        lamb_step_impl(param, grad, moments, &numels, config, Some(segments))
    }

    /// VJP 専用 NT/TN 2 パターン入口: `matmul_vjp` の d_input（`g @ Wᵀ`）・d_weight（`Aᵀ @ g`）が渡す片側転置
    /// オペランド（`transpose2d` の zero-copy view）を `dense_transposed_view` で判定できる場合、
    /// `Tensor::contiguous()` の再パックコピーを経由せず [`gemm_blis_parallel_nt`]／[`gemm_blis_parallel_tn`]
    /// （BLIS packing が転置格納から直接吸収する）へ渡す。両方転置（TT）・一般 stride（`narrow` 後の転置等）は
    /// 従来の `contiguous()` 経路（[`gemm_blis_parallel`]）へフォールバックする
    /// （`docs/matmul-vjp-zero-copy-decision.md` §3.2）。フォールバックでオペランドを再パックした回数は
    /// `GEMM_HOST_REPACK_COUNT` へ計上する（`backend-metal::ops::upload_operand_for_resident_gemm` と同型の可観測点）。
    ///
    /// 出力バッファの確保は `zeroed_output` へ委譲する。`m*n` がしきい値以上なら rayon 並列ゼロ書き込みへ
    /// 切り替わるが、カーネル呼び出し契約・累積セマンティクスは不変。
    fn gemm(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        // 確保前に出力のバイトサイズ（`isize::MAX` 上限）まで検証する。要素数が
        // `usize` に収まっても `Vec` 確保が capacity overflow で panic しうる
        // ため（`gemm_batched` と同じ単一情報源。本番経路 panic 禁止規約）。
        let total = fandhe_ai_tensor_core::checked_gemm_batched_output_len(1, m, n)
            .map_err(BackendError::ShapeMismatch)?;
        let mut out = zeroed_output(total);
        gemm_into_slice(a, b, &mut out, m, n, k, "gemm")?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_batched`] の CPU オーバーライド。既定合成実装（バッチごとに
    /// `Tensor` を新規確保して `self.gemm` を呼ぶ）と数値上は bit 同一で、出力バッファを 1 本だけ確保して
    /// 各バッチを直接 `gemm_into_slice`（NT/TN 転置入口・`GEMM_HOST_REPACK_COUNT` 計上込み）へ書き込み、
    /// バッチ数ぶんの `Tensor` 確保・`Vec` コピーを避ける。
    ///
    /// rank 2 同士（`plan.batch_shape` が空）は [`Self::gemm`] へ直接委譲する（同一カーネル呼び出しで bit 同一）。
    /// batch 軸の broadcast と末尾 2 軸の転置は実体化せず slice で渡す（`gemm_batched_into`）。TT と一般 stride だけ
    /// [`fandhe_ai_tensor_core::normalize_batched_operand`] で実体化する。
    ///
    /// 出力要素数の検証は [`fandhe_ai_tensor_core::checked_gemm_batched_output_len`]
    /// （`default_gemm_batched` と共有する単一情報源）へ委譲する。要素数が `usize` に収まっても `f32` 換算の
    /// バイトサイズが `Vec` の allocation 上限（`isize::MAX` バイト）を超えると、`zeroed_output` 内の確保が
    /// capacity overflow で panic する（本番経路 panic 禁止。`.claude/rules/coding-rust.md`）。
    fn gemm_batched(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let plan = fandhe_ai_tensor_core::batched_matmul_plan(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;

        if plan.batch_shape().is_empty() {
            return self.gemm(a, b);
        }

        let (m, k, n) = (plan.m(), plan.k(), plan.n());
        let batch_len: usize = plan.batch_shape().iter().product();

        let total = fandhe_ai_tensor_core::checked_gemm_batched_output_len(batch_len, m, n)
            .map_err(BackendError::ShapeMismatch)?;
        // 出力要素数が 0（`m == 0` または `n == 0`）なら結果は空テンソルで確定するため、バッチループへ
        // 入らずに返す（巨大な `batch_len` と空軸の組合せで no-op GEMM を `batch_len` 回繰り返すハングの回避。
        // 既定合成実装と同型）。0 判定はオペランドの正規化（broadcast の実体化）より前に置き、
        // 空の結果に対して巨大な入力コピーを行わない。
        if total == 0 {
            return Tensor::new(Vec::new(), &plan.out_shape()).map_err(BackendError::ShapeMismatch);
        }

        let mut out = zeroed_output(total);
        gemm_batched_into(a, b, plan.batch_shape(), (m, k, n), &mut out)?;

        let out_shape = plan.out_shape();
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// CPU は `gemm_fp32_strict` と `gemm` が同一カーネルのため [`Self::gemm_batched`] と bit 同一。
    /// 既定合成のバッチごとの `Tensor` 確保・コピーを避けるため同じ実装へ委譲する。
    fn gemm_batched_fp32_strict(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        self.gemm_batched(a, b)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_checksum`] の CPU 実装
    /// （イシュー #1339）。CPU はデバイス常駐バッファを持たず `gemm` 自体
    /// が転送コストを発生させないため、本実装は「GPU バックエンドと同じ
    /// API 面を満たす」意味論的対称の位置づけに留まる（実測上の
    /// 読み戻し削減効果は CUDA／Metal 側が主眼）。
    ///
    /// `C` は [`Self::gemm`]（`gemm_into_slice`）と bit 同一（同一
    /// カーネル呼び出し）。checksum は `C` を先頭から `f64` へ昇格して
    /// 逐次和で求める（`out.iter().map(|&x| x as f64).sum()`。固定順序で
    /// 決定的）。この順序は framework-compare の既存ハーネス側 checksum
    /// 実装（`bench-common` の `checksum_f64`）と同一であり、off/on の
    /// 複合判定で完全一致することを期待する（`docs/perf/device-
    /// checksum-readback-ab.md`）。
    fn gemm_checksum(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        readout: ChecksumReadout,
    ) -> Result<GemmChecksum, BackendError> {
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let mut out = vec![0.0f32; m * n];
        gemm_into_slice(a, b, &mut out, m, n, k, "gemm_checksum")?;
        let checksum: f64 = out.iter().map(|&x| x as f64).sum();
        let output = match readout {
            ChecksumReadout::ChecksumOnly => None,
            ChecksumReadout::WithOutput => {
                Some(Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)?)
            }
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "gemm_checksum: unsupported ChecksumReadout variant {readout:?}"
                )));
            }
        };
        Ok(GemmChecksum { checksum, output })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_fp32_strict_into`] の CPU
    /// 実装（イシュー #1212）。`gemm` と同じ [`gemm_blis_parallel`] を
    /// 使うため数値は `gemm`/`gemm_fp32_strict` と bit 同一だが、結果を
    /// 新規 `Tensor` として返さず `out` の `out_offset` から直接書き込む
    /// （`DeviceParamStore` の grad staging バッファへ、d_weight の D2H を
    /// 経由せず書き込むための入口。TF32 の概念を持たない CPU は元々
    /// `gemm_fp32_strict` と `gemm` が同一実装のため区別を要さない）。
    ///
    /// **累積ではなく上書き契約**: [`gemm_blis_parallel`] は C
    /// （`out[out_offset..out_offset+m*n]`）へ **FMA で累積**する
    /// カーネル（`gemm_blis::mod` の `dispatch_region` doc「累積計算」）
    /// であり、呼び出し元が確保した `Vec` を毎回ゼロ初期化してから渡す
    /// ことで実質的な代入契約を保っている（`gemm` 参照）。`out` は
    /// `DeviceParamStore` が使い回す**永続バッファ**（前ステップの残留値
    /// を保持しうる）ため、`gemm` と異なりここで明示的に対象範囲を
    /// `fill(0.0)` してから同じカーネルへ渡す（トレイト契約「上書き」を
    /// 満たすための CPU 側の対処。CUDA/Metal のカーネルは C を代入で
    /// 書くため対応不要。`docs/device-resident-update-design.md` 追補
    /// 参照）。
    fn gemm_fp32_strict_into(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
    ) -> Result<(), BackendError> {
        if out.device() != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];

        // REQ-8「カーネル側の手動境界チェックを省略しない」・OWASP A03:
        // `out_offset + m*n` を `checked_mul`/`checked_add` で検査し、
        // `out.numel()` を超える書き込みを事前に拒否する（カーネル起動
        // 前・`out` への可変借用取得前）。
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

        let handle = out
            .downcast_handle_mut::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let dst = &mut handle.data_mut()[out_offset..end];
        // 上書き契約（doc 参照）: 永続バッファの残留値を消してから累積カーネルへ渡す。
        // 転置オペランド（`LinearResident` の d_weight が渡す `x_t = transpose2d(x)`）は
        // `gemm` と同じ NT/TN 判定を共有し、`contiguous()` の転置コピーを経由しない。
        dst.fill(0.0);
        gemm_into_slice(a, b, dst, m, n, k, "gemm_fp32_strict_into")?;
        let _ = out_shape; // shape 検証のみに使用（`gemm_out_shape` の失敗検出）
        Ok(())
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gemm_bias_act`] のデフォルト実装（非融合 `gemm` → `add` → `relu` 合成）を、
    /// CPU カーネル内で epilogue を融合する [`gemm_blis_bias_act_parallel`] へ差し替える。
    /// CUDA は同型のオーバーライド（`backend-cuda::ops::CudaBackendOps::gemm_bias_act`）を持ち、Metal は
    /// デフォルト実装（`bias`／`act` 指定時は `Unsupported` を透過）を使う。
    ///
    /// 融合カーネルは bias の行方向複製（shape が厳密に `[n]`）のみ対応する。`bias.shape() == [1]` のような
    /// ブロードキャスト可能だが `[n]` ちょうどでない shape は、`gemm` → `add`（NumPy 互換ブロードキャスト。
    /// `crate::elementwise::add` 経由）→ act の非融合パスへフォールバックする。こうしないと同一メソッドが
    /// CPU では拒否し CUDA／Metal のデフォルト実装では成功するというバックエンド依存の挙動差が生じる。
    /// 非融合パスでも `gemm_blis_bias_act_parallel` の `BiasLenMismatch` 検証（カーネル本体アクセス前。
    /// REQ-8・OWASP A03）と同じ順序契約を保つため、`self.gemm` の前に
    /// `fandhe_ai_tensor_core::broadcast_shape` でブロードキャスト可否だけを先に検証し、
    /// エラーはそのまま返す（独自の `ShapeError` variant を組み立てて診断精度を落とさない）。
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

        if let Some(bias) = bias
            && bias.shape() != [n]
        {
            // 融合カーネルの対応範囲外（行方向複製の厳密一致ではない
            // shape）。デフォルト実装と同じ 3 段合成へフォールバックする。
            // GEMM 本体を実行する前にブロードキャスト可否を検証する
            // （REQ-8・OWASP A03。`gemm_blis` の `BiasLenMismatch` と
            // 同じ「カーネル本体アクセス前に検証」の順序契約）。
            fandhe_ai_tensor_core::broadcast_shape(&out_shape, bias.shape())
                .map_err(BackendError::ShapeMismatch)?;
            let mut out = self.gemm(a, b)?;
            out = self.add(&out, bias)?;
            out = match act {
                Activation::None => out,
                Activation::Relu => self.relu(&out)?,
                // `Activation` は `#[non_exhaustive]`（`tensor-core` 側で
                // 将来 variant 追加を見込む）。融合カーネル側
                // （`gemm_blis_bias_act_parallel` 内 `apply_epilogue`）も
                // `_ =>` で未知 variant を静かに無視せず拒否する方針
                // （同ファイル該当コメント参照）と合わせ、ここでも黙って
                // 恒等関数として扱わず明示的に拒否する。
                _ => {
                    return Err(BackendError::Unsupported(format!(
                        "gemm_bias_act: unsupported activation {act:?} in non-fused fallback path"
                    )));
                }
            };
            return Ok(out);
        }

        let a_owned = a.contiguous();
        let b_owned = b.contiguous();
        let a_slice = a_owned.as_slice().ok_or_else(|| {
            gemm_contiguity_fail_safe("gemm_bias_act: lhs not contiguous after contiguous()")
        })?;
        let b_slice = b_owned.as_slice().ok_or_else(|| {
            gemm_contiguity_fail_safe("gemm_bias_act: rhs not contiguous after contiguous()")
        })?;

        // ここに到達するのは bias が `None`、または shape が厳密に `[n]`
        // の場合のみ（上の早期リターンで他ケースは処理済み）。
        let bias_owned;
        let bias_slice = match bias {
            Some(bias) => {
                bias_owned = bias.contiguous();
                Some(bias_owned.as_slice().ok_or_else(|| {
                    gemm_contiguity_fail_safe(
                        "gemm_bias_act: bias not contiguous after contiguous()",
                    )
                })?)
            }
            None => None,
        };

        let mut out = fandhe_ai_tensor_core::alloc::take_zeroed_f32(m * n);
        gemm_blis_bias_act_parallel(a_slice, b_slice, &mut out, m, n, k, bias_slice, act)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// デバイス常駐 `w`（・`bias`）のまま `y = a @ w (+ bias)` を計算する
    /// （イシュー #1022・#1023「R3」）。CPU は「デバイス」がホストメモリ
    /// そのもの（`CpuBufferHandle.data: Vec<f32>`）であるため、
    /// `downcast_handle` で連結バッファを直接読み、[`DeviceBufferView`]
    /// の `offset()..offset()+numel()` 範囲をスライスするだけでゼロ
    /// コピーに `gemm_blis_bias_act_parallel` へ渡せる（`sgd_step_device`
    /// と同じ「転送コストゼロ」契約）。`bias` は `[n]`（`w` の列数）への
    /// 厳密一致のみ対応する（`gemm_bias_act` の融合カーネル契約と同じ）。
    /// カーネル本体（`gemm_blis_bias_act_parallel`）へ触れる前に shape を
    /// 検証する（REQ-8・OWASP A03）。範囲自体の検査は
    /// `DeviceBufferView::new` が構築時に済ませているため、ここでは
    /// スライスの長さ（`w.numel()`）が shape 由来の期待値と一致する前提で
    /// 直接インデックスする。
    fn gemm_resident_rhs(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
    ) -> Result<Tensor<f32>, BackendError> {
        gemm_resident_rhs_impl(a, w, bias, Activation::None)
    }

    /// [`Self::gemm_resident_rhs`] の activation 融合版（イシュー #1044・
    /// `docs/kernel-fusion.md` §2.2「学習経路への結線」）。`Linear` 層に
    /// 続く `ReLU` を別カーネル起動にせず、bias 加算と同じ epilogue へ
    /// 折り込む（呼び出し元は `fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore::linear_forward_with_activation`）。カーネル本体
    /// （`gemm_blis_bias_act_parallel`）は元々 `act` 引数を受け取れる
    /// ため、本メソッドは shape 検証・ゼロコピー読み出しを共有する
    /// `gemm_resident_rhs_impl` へ `act` をそのまま渡すだけ（`gemm_bias_act`
    /// と同じ「常駐版は `Activation::None` 固定、activation 版は `act`
    /// を透過する」非破壊拡張パターン）。
    fn gemm_resident_rhs_act(
        &self,
        a: &Tensor<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<Tensor<f32>, BackendError> {
        if !matches!(act, Activation::None | Activation::Relu) {
            return Err(BackendError::Unsupported(format!(
                "gemm_resident_rhs_act: unsupported activation {act:?}"
            )));
        }
        gemm_resident_rhs_impl(a, w, bias, act)
    }

    /// デバイス常駐 `w` のまま `c = w @ b` を計算する（イシュー #1022・
    /// #1023「R3」）。`Op::LinearResident` の VJP（`fandhe_ai_autodiff::
    /// grad`）が `d_input^T = w @ g^T` を計算するために使う。[`Self::
    /// gemm_resident_rhs`] と同じくゼロコピー（`downcast_handle` 直読み
    /// + オフセット範囲スライス）。
    ///
    /// `b`（`g^T` に相当。呼び出し元は `Op::LinearResident` d_input）が
    /// `dense_transposed_view` で判定できる dense な転置格納なら
    /// [`gemm_blis_parallel_nt`] へ渡し `contiguous()` の再パックコピー
    /// を経由しない（イシュー #1213）。判定できない場合は従来どおり
    /// `contiguous()` へフォールバックし `GEMM_HOST_REPACK_COUNT` を
    /// 計上する。`w` はデバイス常駐バッファ（`DeviceBufferView`）で
    /// `Tensor` view の転置意味論を持たないため判定対象外（従来どおり
    /// 直読みのみ）。
    fn gemm_resident_lhs(
        &self,
        w: DeviceBufferView<'_>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        if w.device() != Device::Cpu {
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
        let w_handle = w
            .buffer()
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let w_slice = &w_handle.data()[w.offset()..w.offset() + w.numel()];

        let mut out = fandhe_ai_tensor_core::alloc::take_zeroed_f32(p * r);
        if let Some(bt) = dense_transposed_view(b) {
            gemm_blis_parallel_nt(w_slice, bt, &mut out, p, r, q)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        } else {
            if !b.is_contiguous() {
                GEMM_HOST_REPACK_COUNT.with(|c| c.set(c.get() + 1));
            }
            let b_owned = b.contiguous();
            let b_slice = b_owned.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe(
                    "gemm_resident_lhs: rhs not contiguous after contiguous()",
                )
            })?;
            gemm_blis_parallel(w_slice, b_slice, &mut out, p, r, q)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        }
        Tensor::new(out, &[p, r]).map_err(BackendError::ShapeMismatch)
    }

    /// `a`（デバイス常駐）・`w`（デバイス常駐）・`bias`（デバイス常駐・任意）から `y = act(a @ w + bias)` を、
    /// 入出力ともホストへ実体化せずに計算する（設計 `docs/inference-forward-fixed-cost-design.md` §3.2）。
    /// CPU は「デバイス」がホストメモリそのものなので `downcast_handle` の直読みでゼロコピーになる
    /// （`gemm_resident_rhs`／`sgd_step_device` と同じモデル）。
    ///
    /// **bit-exactness 契約**: `gemm_bias_act`／`gemm_resident_rhs_act` と同一の融合カーネル
    /// （[`gemm_blis_bias_act_parallel`]）で bias／act を epilogue 適用する。epilogue は GEMM 本体が K 全域を
    /// 累積し終えた後に要素独立で 1 回だけ適用され、累積順序は [`gemm_blis_parallel`] と同一のため、
    /// 非融合の `gemm` → `add`（bias 行方向複製）→ `relu` と bit 完全一致する
    /// （`tests/linear_forward_device_parity.rs` の `fused_epilogue_*`・`linear_forward_device_matches_*` が
    /// `to_bits` 比較で検証。設計 §3.3 (b)）。
    ///
    /// **エラー契約**: 未対応の `act` は GEMM 実行前に `BackendError::Unsupported` で拒否する
    /// （`predict_device_chain` がチェーン全体のフォールバック判定に使う。
    /// `docs/inference-chain-single-sync-design.md` 決定 7）。融合カーネルの `GemmError` を
    /// `KernelLaunchFailed` へ写すため、この検査は融合カーネル呼び出しの前に置く。
    fn linear_forward_device(
        &self,
        a: &DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        linear_forward_device_with(a, w, bias, act, RESIDENT_W_PREPACK_ENABLED)
    }

    /// 学習チェーンの forward を、呼び出し元の既存出力 `out`（shape `[m, n]`）へ書く版
    /// （イシュー #3253）。確保版 [`BackendOps::linear_forward_device`] と同じ核・同じ prepack 引き当てで、
    /// 出力だけ再利用する（事前に 0 埋め。BLIS は C を load して書き戻すため）。CPU は同期実行のため
    /// `_token` は使わない。
    fn linear_forward_device_into_tracked(
        &self,
        a: &DeviceBuffer<f32>,
        w: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        act: Activation,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        linear_forward_device_core(a, w, bias, act, RESIDENT_W_PREPACK_ENABLED, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの Conv2d forward（イシュー #4380）。Tape 経路 `conv2d_with_fallback` と同じ関数を
    /// 同じ順で呼ぶ（`train_chain_parts::conv2d_forward_device_core`）。CPU は同期実行のため
    /// `_token` は使わない。
    fn conv2d_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        weight: DeviceBufferView<'_>,
        bias: Option<DeviceBufferView<'_>>,
        params: &Conv2dParams,
        act: Activation,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::conv2d_forward_device_core(input, weight, bias, params, act)
    }

    /// 常駐チェーンの Conv2d backward の dW・db（イシュー #4381）。Tape の `Op::Conv2d` VJP と同じ関数を
    /// 同じ順で呼ぶ（`train_chain_parts::conv2d_backward_weight_device_core`）。CPU は同期実行のため
    /// `_token` は使わない。
    fn conv2d_backward_weight_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Conv2dParams,
        grad: &mut DeviceBuffer<f32>,
        offsets: (usize, Option<usize>),
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::conv2d_backward_weight_device_core(input, g, params, grad, offsets)
    }

    /// 常駐チェーンの Conv2d backward の dX（イシュー #4381。上と同じ位置づけ）。
    fn conv2d_backward_input_device_tracked(
        &self,
        weight: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        input_shape: &[usize],
        params: &Conv2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::conv2d_backward_input_device_core(weight, g, input_shape, params)
    }

    /// 常駐チェーンの MaxPool2d forward（イシュー #4384）。Tape 経路と同じ `max_pool2d` を呼ぶ
    /// （`train_chain_parts::max_pool2d_forward_device_core`）。CPU は同期実行のため `_token` は使わない。
    fn max_pool2d_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::max_pool2d_forward_device_core(input, params)
    }

    /// 常駐チェーンの MaxPool2d backward（イシュー #4384。上と同じ位置づけ。
    /// `train_chain_parts::max_pool2d_backward_device_core`）。
    fn max_pool2d_backward_device_tracked(
        &self,
        input: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        params: &Pool2dParams,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::max_pool2d_backward_device_core(input, g, params)
    }

    /// 常駐チェーンの MultiheadAttention forward（イシュー #4389）。Tape 経路
    /// （`MultiheadAttentionVars::forward`）と同じ関数を同じ順で呼ぶ
    /// （`train_chain_mha::multihead_attention_forward_device_core`）。CPU は同期実行のため
    /// `_token` は使わない。
    fn multihead_attention_forward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_mha::multihead_attention_forward_device_core(input, params)
    }

    /// 常駐チェーンの MultiheadAttention backward（イシュー #4390）。forward と同じ関数・同じ順で
    /// 中間値を再計算し、Tape の VJP を逆順に再生する
    /// （`train_chain_mha::multihead_attention_backward_device_core`）。CPU は同期実行のため
    /// `_token` は使わない。
    fn multihead_attention_backward_device_tracked(
        &self,
        input: &DeviceBuffer<f32>,
        upstream: &DeviceBuffer<f32>,
        params: &fandhe_ai_tensor_core::MhaForwardDeviceParams<'_>,
        grads: &mut DeviceBuffer<f32>,
        offsets: &fandhe_ai_tensor_core::MhaBackwardGradOffsets,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_mha::multihead_attention_backward_device_core(
            input, upstream, params, grads, offsets,
        )
    }

    /// MSE forward のデバイス版（イシュー #3253）。ホスト `mse_loss` と同じ縮約核・同じ最終式。
    fn mse_loss_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::mse_loss_device_core(pred, target, reduction, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::mse_loss_device`] の `out` 書き込み版（#3253。`out` は shape `[]`）。
    fn mse_loss_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        reduction: MseReduction,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::mse_loss_device_core(pred, target, reduction, Some(out)).map(|_| ())
    }

    /// MSE backward のデバイス版（#3253）。ホスト `mse_loss_backward` と同じ核。
    fn mse_loss_backward_device(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::mse_loss_backward_device_core(pred, target, scale, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::mse_loss_backward_device`] の `out` 書き込み版（#3253）。
    fn mse_loss_backward_device_into_tracked(
        &self,
        pred: &DeviceBuffer<f32>,
        target: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::mse_loss_backward_device_core(pred, target, scale, Some(out)).map(|_| ())
    }

    /// CrossEntropy（mean）forward のデバイス版（イシュー #4363）。Tape 参照
    /// （`eval::cross_entropy_loss`）と同じ演算順の CPU コアへ委譲する。
    fn cross_entropy_loss_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::cross_entropy_loss_device_core(logits, targets, None)?
            .ok_or_else(no_output)
    }

    /// 行ごとの argmax のデバイス版（イシュー #4376。常駐チェーンの検証が予測クラスだけを読み出す部品）。
    fn argmax_rows_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::argmax_rows_device_core(logits)
    }

    /// [`Self::cross_entropy_loss_device_tracked`] の `out` 書き込み版（#4363。`out` は shape `[]`）。
    fn cross_entropy_loss_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::cross_entropy_loss_device_core(logits, targets, Some(out)).map(|_| ())
    }

    /// CrossEntropy（mean）backward のデバイス版（#4363）。
    fn cross_entropy_loss_backward_device_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::cross_entropy_loss_backward_device_core(logits, targets, scale, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::cross_entropy_loss_backward_device_tracked`] の `out` 書き込み版（#4363）。
    fn cross_entropy_loss_backward_device_into_tracked(
        &self,
        logits: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        scale: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::cross_entropy_loss_backward_device_core(
            logits,
            targets,
            scale,
            Some(out),
        )
        .map(|_| ())
    }
    /// ReLU backward マスク（乗算ではなく選択）のデバイス版（#3253）。
    fn relu_backward_mask_device(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::relu_backward_mask_device_core(g, g_layout, mask_src, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::relu_backward_mask_device`] の `out` 書き込み版（#3253）。
    fn relu_backward_mask_device_into_tracked(
        &self,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        mask_src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::relu_backward_mask_device_core(g, g_layout, mask_src, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの活性化 forward（Sigmoid／Tanh。#4371）。Tape 経路と同じ式で bit 一致。
    fn activation_forward_device_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::activation_forward_device_core(act, src, None)?.ok_or_else(no_output)
    }

    /// [`Self::activation_forward_device_tracked`] の `out` 書き込み版（#4371）。
    fn activation_forward_device_into_tracked(
        &self,
        act: Activation,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::activation_forward_device_core(act, src, Some(out)).map(|_| ())
    }

    /// 常駐チェーンの活性化 backward（`g * factor(v)`。#4371）。
    fn activation_backward_device_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::activation_backward_device_core(act, g, g_layout, src, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::activation_backward_device_tracked`] の `out` 書き込み版（#4371）。
    fn activation_backward_device_into_tracked(
        &self,
        act: Activation,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::activation_backward_device_core(act, g, g_layout, src, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの LayerNorm forward（#4387）。ホスト版 `layer_norm` と同じ核で bit 一致。
    fn layer_norm_forward_device_tracked(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::layer_norm_forward_device_core(src, weight, bias, eps, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::layer_norm_forward_device_tracked`] の `out` 書き込み版（#4387）。
    fn layer_norm_forward_device_into_tracked(
        &self,
        src: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        bias: Option<DeviceBufferView<'_>>,
        eps: f32,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::layer_norm_forward_device_core(src, weight, bias, eps, Some(out))
            .map(|_| ())
    }

    /// 常駐チェーンの系列平均 forward（#4499）。ホストの `mean_dims(&[1], false)` と同じ核で bit 一致。
    fn mean_seq_forward_device_tracked(
        &self,
        x: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::mean_seq_forward_device_core(x)
    }

    /// 常駐チェーンの系列平均 backward（#4499）。Tape の `mean_vjp` と bit 一致。
    fn mean_seq_backward_device_tracked(
        &self,
        g: DeviceBufferView<'_>,
        seq_len: usize,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::mean_seq_backward_device_core(g, seq_len)
    }

    /// 常駐チェーンの LayerNorm backward（dx を返し、dγ・dβ を `grad` の offset へ上書き。#4387）。
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_backward_device_tracked(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        eps: f32,
        grad: &mut DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::layer_norm_backward_device_core(
            x, weight, g, g_layout, eps, grad, dw_offset, db_offset, None,
        )?
        .ok_or_else(no_output)
    }

    /// [`Self::layer_norm_backward_device_tracked`] の dx 書き込み先指定版（#4387）。
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_backward_device_into_tracked(
        &self,
        x: DeviceBufferView<'_>,
        weight: Option<DeviceBufferView<'_>>,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        eps: f32,
        grad: &mut DeviceBuffer<f32>,
        dw_offset: Option<usize>,
        db_offset: Option<usize>,
        out_dx: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::layer_norm_backward_device_core(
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
    /// 常駐チェーンの Embedding forward（#4388）。`Var::embedding` の gather と bit 一致（行コピー）。
    fn embedding_forward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::embedding_forward_device_core(ids, weight, None)?.ok_or_else(no_output)
    }

    /// [`Self::embedding_forward_device_tracked`] の `out` 書き込み版（#4388）。
    fn embedding_forward_device_into_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        weight: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::embedding_forward_device_core(ids, weight, Some(out)).map(|_| ())
    }

    /// 常駐チェーンの残差加算 `out = a + b`（#4496）。`CpuBackendOps::add`（Tape の `Var::add`・勾配合流と
    /// 同じ関数）を呼ぶので bit 一致（`train_chain_parts::residual_add_device_core`）。
    fn residual_add_device_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        _token: &DispatchFailureCell,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::residual_add_device_core(a, a_layout, b, b_layout, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::residual_add_device_tracked`] の `out` 書き込み版（#4496）。
    fn residual_add_device_into_tracked(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::residual_add_device_core(a, a_layout, b, b_layout, Some(out)).map(|_| ())
    }

    /// tape の Embedding 順伝播の専用経路（#4897）。本体は `train_chain_parts::embedding_forward_host`。
    fn embedding_forward(
        &self,
        weight: &Tensor<f32>,
        ids: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        train_chain_parts::embedding_forward_host(weight, ids)
    }

    /// tape の Embedding VJP の専用経路（#4837）。本体は `train_chain_parts::embedding_backward_host`。
    fn embedding_backward(
        &self,
        index: &Tensor<i32>,
        upstream: &Tensor<f32>,
        num_embeddings: usize,
        padding_idx: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        train_chain_parts::embedding_backward_host(index, upstream, num_embeddings, padding_idx)
    }

    /// 常駐チェーンの Embedding backward（重み勾配を `grad` の範囲へ上書き。#4388）。
    fn embedding_backward_device_tracked(
        &self,
        ids: DeviceBufferView<'_>,
        g: DeviceBufferView<'_>,
        g_layout: DeviceMatrixLayout,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::embedding_backward_device_core(ids, g, g_layout, target, grad)
    }

    /// 再生部品 8 個（#5172）。本体は `replay_parts`。CPU は同期実行のため `token` に触れない。
    fn transpose_copy_tracked(
        &self,
        src: DeviceBufferView<'_>,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::transpose_copy(src, out, out_offset)
    }

    fn conv1d_relu_add_max_forward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolForwardDeviceArgs<'_>,
        pooled: &mut DeviceBuffer<f32>,
        arg: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::conv_forward(self, args, pooled, arg)
    }

    fn embed_conv_pool_multi_forward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::EmbedConvPoolMultiForwardArgs<'_>,
        pooled3: &mut DeviceBuffer<f32>,
        info: &mut DeviceBuffer<f32>,
        bits: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::embed_conv_pool_multi_forward(self, args, pooled3, info, bits)
    }

    fn conv_pool_multi_backward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolMultiBackwardArgs<'_>,
        grad: &mut DeviceBuffer<f32>,
        dx: (&mut DeviceBuffer<f32>, usize),
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::conv_pool_multi_backward(args, grad, dx)
    }

    fn concat_dropout_tracked(
        &self,
        src: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: fandhe_ai_tensor_core::replay_parts::ColumnBlock,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::concat_dropout(src, mask, block, out, out_offset)
    }

    fn gemm_nn_auto_tracked(
        &self,
        a: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        dims: fandhe_ai_tensor_core::replay_parts::GemmNnDims,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::gemm_nn_auto(a, b, dims, out, out_offset)
    }

    #[allow(clippy::too_many_arguments)]
    fn split_dropout_backward_tracked(
        &self,
        g: DeviceBufferView<'_>,
        mask: DeviceBufferView<'_>,
        block: fandhe_ai_tensor_core::replay_parts::ColumnBlock,
        width: usize,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::split_dropout_backward(g, mask, block, width, out, out_offset)
    }

    fn conv1d_relu_add_max_backward_tracked(
        &self,
        args: fandhe_ai_tensor_core::replay_parts::ConvPoolBackwardDeviceArgs<'_>,
        grad: &mut DeviceBuffer<f32>,
        dx: Option<(&mut DeviceBuffer<f32>, usize)>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::conv_backward(args, grad, dx)
    }

    fn embedding_backward_csr_tracked(
        &self,
        csr: fandhe_ai_tensor_core::replay_parts::EmbeddingCsr<'_>,
        g: DeviceBufferView<'_>,
        target: fandhe_ai_tensor_core::EmbeddingGradTarget,
        grad: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::embedding_backward_csr(csr, g, target, grad)
    }

    fn fill_rows_tracked(
        &self,
        dst: &mut DeviceBuffer<f32>,
        rows: fandhe_ai_tensor_core::replay_parts::RowFill,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        replay_parts::fill_rows(dst, rows)
    }

    /// dW の GEMM（bias 縮約の融合を含む）のデバイス版（#3253）。bit 一致の比較先はホストの
    /// `gemm_fp32_strict_into`＋`reduce_bias_grad_rows`。`bias` が `Some` なら必ず書いて `true` を返す。
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp32_strict_into_device(
        &self,
        a: DeviceBufferView<'_>,
        a_layout: DeviceMatrixLayout,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        out_offset: usize,
        bias: Option<(usize, usize)>,
    ) -> Result<bool, BackendError> {
        train_chain_parts::gemm_fp32_strict_into_device_core(
            a, a_layout, b, b_layout, out, out_offset, bias,
        )
    }

    /// d_input の GEMM（`W @ op(B)`）のデバイス版（#3253）。ホスト `gemm_resident_lhs` と同じ核。
    fn gemm_resident_lhs_device(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        train_chain_parts::gemm_resident_lhs_device_core(w, b, b_layout, None)?
            .ok_or_else(no_output)
    }

    /// [`Self::gemm_resident_lhs_device`] の `out` 書き込み版（#3253）。
    fn gemm_resident_lhs_device_into_tracked(
        &self,
        w: DeviceBufferView<'_>,
        b: DeviceBufferView<'_>,
        b_layout: DeviceMatrixLayout,
        out: &mut DeviceBuffer<f32>,
        _token: &DispatchFailureCell,
    ) -> Result<(), BackendError> {
        train_chain_parts::gemm_resident_lhs_device_core(w, b, b_layout, Some(out)).map(|_| ())
    }

    /// [`BackendOps::gemm_device`] の CPU 実装（イシュー #3250 P4）。入力は upload 済みの
    /// contiguous 行優先なので、[`Self::gemm`] が転置判定の後に通る汎用分岐と同じ
    /// `gemm_blis_parallel` をスライスのまま呼ぶ（`Tensor` への再コピーなし）。
    /// `gemm` が TN 分岐へ回る `[1,1]` 入力だけは経路が違うが、k = 1 の単一積は
    /// どの経路でも同じ bit になる。
    fn gemm_device(
        &self,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Cpu || b.device() != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
        let out_shape = fandhe_ai_tensor_core::gemm_out_shape(a.shape(), b.shape())
            .map_err(BackendError::ShapeMismatch)?;
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        let a_handle = a
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = b
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        // shape とハンドル実体のずれは本番経路で panic させず拒否する（REQ-8）。
        if a_handle.data().len() != a.numel() || b_handle.data().len() != b.numel() {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: a.numel().max(b.numel()),
                    actual: a_handle.data().len().min(b_handle.data().len()),
                },
            ));
        }
        // 確保前に出力バイトサイズを検証する（`gemm` と同じ。capacity overflow 回避）。
        let total = fandhe_ai_tensor_core::checked_gemm_batched_output_len(1, m, n)
            .map_err(BackendError::ShapeMismatch)?;
        let mut out = zeroed_output(total);
        gemm_blis_parallel(a_handle.data(), b_handle.data(), &mut out, m, n, k)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        shared_cpu_memory().wrap_vec(out, out_shape)
    }

    /// ページ化 KV プールへのスロット写像どおりの追記（K-3。イシュー #3111）。
    /// CPU は「デバイス」がホストメモリそのもので、`paged_kv::append_rows` が
    /// スロット行を `copy_from_slice` する。検証は `tensor-core` の共通関数。
    fn paged_kv_append(
        &self,
        k_new: &DeviceBuffer<f32>,
        v_new: &DeviceBuffer<f32>,
        k_pool: &mut DeviceBuffer<f32>,
        v_pool: &mut DeviceBuffer<f32>,
        slot_mapping: &[u32],
        layout: &PagedKvLayout,
    ) -> Result<(), BackendError> {
        if [
            k_new.device(),
            v_new.device(),
            k_pool.device(),
            v_pool.device(),
        ]
        .iter()
        .any(|d| *d != Device::Cpu)
        {
            return Err(BackendError::DeviceMismatch);
        }
        validate_paged_kv_append(
            k_new.numel(),
            v_new.numel(),
            k_pool.numel(),
            v_pool.numel(),
            slot_mapping,
            layout,
        )?;
        let kn = k_new
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let vn = v_new
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let kp = k_pool
            .downcast_handle_mut::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let vp = v_pool
            .downcast_handle_mut::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        paged_kv::append_rows(
            kn.data(),
            vn.data(),
            &mut kp.data_mut()[..],
            &mut vp.data_mut()[..],
            slot_mapping,
            layout,
        )
    }

    /// ページ化 KV プールに対する attention（K-3。イシュー #3111）。縮約順序は
    /// `paged_kv::attention` のモジュール doc を参照。
    fn paged_attention_forward(
        &self,
        q: &DeviceBuffer<f32>,
        k_pool: &DeviceBuffer<f32>,
        v_pool: &DeviceBuffer<f32>,
        block_tables: &[u32],
        seq_lens: &[u32],
        args: &PagedAttentionArgs,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if [q.device(), k_pool.device(), v_pool.device()]
            .iter()
            .any(|d| *d != Device::Cpu)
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
        let qh = q
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let kh = k_pool
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let vh = v_pool
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let out = paged_kv::attention(
            qh.data(),
            kh.data(),
            vh.data(),
            block_tables,
            seq_lens,
            args,
            &plan,
        )?;
        shared_cpu_memory().wrap_vec(out, vec![args.batch, args.l_new, args.layout.embed_dim])
    }

    /// `a op b`（`op` は [`BinaryElementwiseOp`]）を [`DeviceBuffer`]
    /// 常駐のまま計算する（イシュー #1584）。CPU は「デバイス」が
    /// ホストメモリそのものであるため、H2D／D2H に相当する転送は元々
    /// 発生しない（`linear_forward_device` と同じ位置付け）。`a`・`b`
    /// は shape 完全一致限定（ブロードキャスト非対応。`tensor-core::
    /// BackendOps::binary_elementwise_device` の契約）で、対応する
    /// ホスト版（`Self::add`／`Self::mul`）と同一のスライス関数
    /// （`elementwise::add_slice`／`mul_slice`）を使うため bit 同一。
    fn binary_elementwise_device(
        &self,
        op: BinaryElementwiseOp,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Cpu || b.device() != Device::Cpu {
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

        let a_handle = a
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        let b_handle = b
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if a_handle.data().len() != numel || b_handle.data().len() != numel {
            // `linear_forward_device` の同種防御と同じ理由
            // （`DeviceBuffer::new` 経由で構築される限り到達しないはず
            // だが、shape とハンドル実体のずれを本番経路で `unwrap`/
            // `expect` に頼らず検出する。REQ-8・OWASP A03）。
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: numel,
                    actual: a_handle.data().len().max(b_handle.data().len()),
                },
            ));
        }

        let mut out = vec![0.0f32; numel];
        match op {
            BinaryElementwiseOp::Add => {
                elementwise::add_slice(a_handle.data(), b_handle.data(), &mut out)
            }
            BinaryElementwiseOp::Mul => {
                elementwise::mul_slice(a_handle.data(), b_handle.data(), &mut out)
            }
            // `BinaryElementwiseOp` は `#[non_exhaustive]`。未知 variant
            // は `linear_forward_device` の未知 `Activation` 拒否と同じ
            // 方針で明示的に拒否する（黙って恒等的な値を返さない）。
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "binary_elementwise_device: unsupported op {op:?}"
                )));
            }
        }

        shared_cpu_memory().wrap_vec(out, shape)
    }

    /// [`Self::binary_elementwise_device`] の単項版（イシュー #1584）。
    fn unary_elementwise_device(
        &self,
        op: UnaryElementwiseOp,
        a: &DeviceBuffer<f32>,
    ) -> Result<DeviceBuffer<f32>, BackendError> {
        if a.device() != Device::Cpu {
            return Err(BackendError::DeviceMismatch);
        }
        let shape = a.shape().to_vec();
        let numel = a.numel();

        let a_handle = a
            .downcast_handle::<CpuBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if a_handle.data().len() != numel {
            return Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountMismatch {
                    expected: numel,
                    actual: a_handle.data().len(),
                },
            ));
        }

        let mut out = vec![0.0f32; numel];
        match op {
            UnaryElementwiseOp::Relu => elementwise::relu_slice(a_handle.data(), &mut out),
            UnaryElementwiseOp::Exp => elementwise::exp_slice(a_handle.data(), &mut out),
            UnaryElementwiseOp::Tanh => elementwise::tanh_slice(a_handle.data(), &mut out),
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "unary_elementwise_device: unsupported op {op:?}"
                )));
            }
        }

        shared_cpu_memory().wrap_vec(out, shape)
    }

    fn add(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        elementwise::add(a, b).map_err(BackendError::ShapeMismatch)
    }

    fn mul(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        elementwise::mul(a, b).map_err(BackendError::ShapeMismatch)
    }

    fn relu(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        elementwise::relu(a).map_err(BackendError::ShapeMismatch)
    }

    fn exp(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        elementwise::exp(a).map_err(BackendError::ShapeMismatch)
    }

    fn tanh(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        elementwise::tanh(a).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::scalar_unary` の CPU 実装（イシュー #1634）。
    /// `scalar_elementwise::scalar_unary`（汎用 `rayon` ループ参照実装。
    /// 既存 `add`/`mul`/`relu`/`exp`/`tanh` と bit 同一な理由は
    /// `scalar_elementwise` モジュール doc 参照）へ委譲する。
    fn scalar_unary(
        &self,
        op: fandhe_ai_tensor_core::ScalarUnaryOp,
        a: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        scalar_elementwise::scalar_unary(a, op).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::scalar_binary` の CPU 実装（イシュー #1634）。
    /// `scalar_unary` と同型（`scalar_elementwise::scalar_binary` へ委譲）。
    fn scalar_binary(
        &self,
        op: fandhe_ai_tensor_core::ScalarBinaryOp,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        scalar_elementwise::scalar_binary(a, b, op).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::where_cond` の CPU 実装（イシュー #1637）。
    /// `elementwise::where_cond`（`PARALLEL_THRESHOLD` による rayon
    /// 自動並列化）へ委譲する（`add`／`mul` と同じ位置づけ）。
    fn where_cond(
        &self,
        cond: &Tensor<f32>,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        elementwise::where_cond(cond, a, b).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::masked_fill` の CPU 実装（イシュー #1637）。
    fn masked_fill(
        &self,
        x: &Tensor<f32>,
        mask: &Tensor<f32>,
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        elementwise::masked_fill(x, mask, value).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::gather` の CPU 実装（イシュー #1776）。
    /// [`gather_out_shape`] で `input`／`index` の shape を再検査して
    /// から `gather_scatter::gather` へ委譲する（実装側の二重検査。
    /// `.claude/rules/security.md` A08。呼び出し元 `Var::gather` も
    /// 同じ検査を済ませているが、判定迂回経路を作らないため実装側
    /// でも独立に検査する）。
    fn gather(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = gather_out_shape(input.shape(), index.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        gather_scatter::gather(input, dim, index, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::pad` の CPU 実装（イシュー #1756）。
    /// [`pad_out_shape`] で `input.shape()`／`pads` を再検査してから
    /// `constant_pad::pad` へ委譲する（`gather` と同じ二重検査方針。
    /// `.claude/rules/security.md` A08）。
    fn pad(
        &self,
        input: &Tensor<f32>,
        pads: &[(usize, usize)],
        value: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = pad_out_shape(input.shape(), pads).map_err(BackendError::ShapeMismatch)?;
        constant_pad::pad(input, pads, value, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::im2col` の CPU 実装（イシュー #1764）。
    /// [`im2col_out_shape`] で `input.shape()`／`params` を再検査してから
    /// `im2col::im2col` へ委譲する（`pad` と同じ二重検査方針。
    /// `.claude/rules/security.md` A08）。
    fn im2col(
        &self,
        input: &Tensor<f32>,
        params: &Conv2dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            im2col_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        crate::im2col::im2col(input, params, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::col2im` の CPU 実装。[`im2col_out_shape`] で `input_shape`／`params` から期待する
    /// `d_col` 形状（`[N, G, Cin_g·kH·kW, Hout·Wout]`）を導出し、`d_col.shape()` との完全一致を検査する。
    /// 加えて `input_shape`（戻り値として確保する出力 shape）のバイトサイズも `checked_alloc_numel_f32` で
    /// 検査してから `crate::im2col::col2im` へ委譲する（`im2col` と同じ二重検査方針）。
    ///
    /// - rank が 4 でない `input_shape` は `input_shape[1]` 等の直接添字で panic するため先に拒否する。
    /// - `d_col` が想定より小さいと `Tensor::get` の `unwrap_or(0.0)` が不足要素をゼロ埋めして誤った `Ok` を返す
    ///   ため、形状の完全一致を要求する（`ShapeMismatch` 契約。`.claude/rules/security.md` A08）。
    /// - `input_shape` は `d_col` と独立に指定できる（例: `[1, 1, L, 1]`・`stride=[L, 1]` で `d_col` は
    ///   `[1, 1, 1, 1]`）ため、出力確保（`vec![0f32; out_numel]`）が `isize::MAX` バイトを超えて capacity overflow
    ///   しうる。`checked_shape_product` では検出できないので `nll_loss_backward` と同じ検査を確保前に行う。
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
        checked_alloc_numel_f32(input_shape)?;
        crate::im2col::col2im(d_col, input_shape, params).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::im2col3d` の CPU 実装（イシュー #2158）。
    /// [`im2col3d_out_shape`] で `input.shape()`／`params` を再検査して
    /// から `im2col::im2col3d` へ委譲する（`im2col` と同じ二重検査
    /// 方針）。
    fn im2col3d(
        &self,
        input: &Tensor<f32>,
        params: &Conv3dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            im2col3d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        crate::im2col::im2col3d(input, params, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::col2im3d` の CPU 実装（イシュー #2158）。
    /// [`im2col3d_out_shape`] で `input_shape`／`params` から期待する
    /// `d_col` 形状を導出し完全一致を検査したうえで、`input_shape`
    /// 自体のバイトサイズも `checked_alloc_numel_f32` で検査してから
    /// `im2col::col2im3d` へ委譲する（`col2im` の〈3 段
    /// ゲート: rank 検査 → 期待形状との完全一致 → 確保上限検査〉を
    /// 踏襲する）。
    fn col2im3d(
        &self,
        d_col: &Tensor<f32>,
        input_shape: &[usize],
        params: &Conv3dParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let expected_col_shape =
            im2col3d_out_shape(input_shape, params).map_err(BackendError::ShapeMismatch)?;
        if d_col.shape() != expected_col_shape.as_slice() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: d_col.shape().to_vec(),
                rhs: expected_col_shape,
            }));
        }
        checked_alloc_numel_f32(input_shape)?;
        crate::im2col::col2im3d(d_col, input_shape, params).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::max_pool2d` の CPU 実装（イシュー #1728）。
    /// [`pool2d_out_shape`] で `input.shape()`／`params` を再検査し、
    /// さらに `pooling::check_max_index_range`（非公開）で
    /// `H·W <= i32::MAX`（索引は `i32` のため）を検査してから
    /// `pooling::max_pool2d` へ委譲する（`im2col`／`col2im` と同じ
    /// 二重検査方針）。索引範囲検査は `out_shape`（`N` に依存し
    /// 空バッチで積が `0` になりうる）より前に `input` の `H`／`W`
    /// を直接見て行う（`N=0` でも `H·W` が `i32::MAX` 超なら拒否する
    /// 契約を tape 経路・`adaptive_max_pool2d` と揃える。イシュー
    /// #2297）。`pooling::max_pool2d` 自身も同じ検査を独立に行う
    /// 多層防御（`pooling.rs` モジュール doc 参照）。
    fn max_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let in_shape = input.shape();
        pooling::check_max_index_range(
            in_shape.get(2).copied().unwrap_or(0),
            in_shape.get(3).copied().unwrap_or(0),
        )
        .map_err(BackendError::ShapeMismatch)?;
        pooling::max_pool2d(input, params, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::avg_pool2d` の CPU 実装（イシュー #1728）。
    /// [`pool2d_out_shape`] で `input.shape()`／`params` を再検査して
    /// から `pooling::avg_pool2d` へ委譲する。
    fn avg_pool2d(
        &self,
        input: &Tensor<f32>,
        params: &Pool2dParams,
        count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            pool2d_out_shape(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        pooling::avg_pool2d(input, params, count_include_pad, &out_shape)
            .map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::adaptive_avg_pool2d` の CPU 実装（イシュー
    /// #1728）。[`adaptive_pool2d_out_shape`] で `input.shape()`／
    /// `output_size` を再検査してから `pooling::adaptive_avg_pool2d`
    /// へ委譲する。
    fn adaptive_avg_pool2d(
        &self,
        input: &Tensor<f32>,
        output_size: [usize; 2],
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape = adaptive_pool2d_out_shape(input.shape(), output_size)
            .map_err(BackendError::ShapeMismatch)?;
        pooling::adaptive_avg_pool2d(input, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::adaptive_max_pool2d` の CPU 実装。[`adaptive_pool2d_out_shape`] で `input.shape()`／
    /// `output_size` を再検査し、さらに `pooling::check_max_index_range`（非公開）で `H·W <= i32::MAX`
    /// （索引は `i32` のため）を検査してから `pooling::adaptive_max_pool2d` へ委譲する。
    /// 索引範囲検査は `out_shape`（空バッチで積が `0` になりうる）より前に `input` の `H`／`W` を直接見て行う
    /// （`N=0` でも `H·W` が `i32::MAX` 超なら拒否する契約を tape 経路・host 経路と揃える）。
    /// `pooling::adaptive_max_pool2d` 自身も同じ検査を独立に行う多層防御（`pooling.rs` モジュール doc 参照）。
    fn adaptive_max_pool2d(
        &self,
        input: &Tensor<f32>,
        output_size: [usize; 2],
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape = adaptive_pool2d_out_shape(input.shape(), output_size)
            .map_err(BackendError::ShapeMismatch)?;
        let in_shape = input.shape();
        pooling::check_max_index_range(
            in_shape.get(2).copied().unwrap_or(0),
            in_shape.get(3).copied().unwrap_or(0),
        )
        .map_err(BackendError::ShapeMismatch)?;
        pooling::adaptive_max_pool2d(input, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::scatter` の CPU 実装（イシュー #1776）。
    /// [`scatter_out_shape`] で `input`／`index`／`src` の shape を
    /// 再検査してから `gather_scatter::scatter` へ委譲する（`gather`
    /// と同じ二重検査方針）。
    fn scatter(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
        src: &Tensor<f32>,
        reduce: ScatterReduce,
    ) -> Result<Tensor<f32>, BackendError> {
        scatter_out_shape(input.shape(), index.shape(), src.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        gather_scatter::scatter(input, dim, index, src, reduce).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::interpolate` の CPU 実装（イシュー #1757・
    /// bilinear は #1762・残り 5 モードは #2152）。
    /// [`interpolate_out_shape_for_mode`] で `input`／`size` の shape
    /// を `mode` 別に再検査してから `interpolate::interpolate_*` へ
    /// 委譲する（`gather`／`scatter` と同じ二重検査方針。
    /// `.claude/rules/security.md` A08）。`mode` の未知 variant
    /// （`InterpolateMode` は `#[non_exhaustive]`）は
    /// `BackendError::Unsupported` を返す fail-safe（`ops.rs` 内
    /// 他メソッドの未知 variant 分岐と同型）。
    fn interpolate(
        &self,
        input: &Tensor<f32>,
        size: &[usize],
        mode: InterpolateMode,
    ) -> Result<Tensor<f32>, BackendError> {
        match mode {
            InterpolateMode::Nearest
            | InterpolateMode::Bilinear { .. }
            | InterpolateMode::NearestExact
            | InterpolateMode::Area
            | InterpolateMode::Linear { .. }
            | InterpolateMode::Trilinear { .. }
            | InterpolateMode::Bicubic { .. } => {}
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "CpuBackendOps::interpolate: 未対応の InterpolateMode variant {mode:?}"
                )));
            }
        }
        let out_shape = interpolate_out_shape_for_mode(input.shape(), size, mode)
            .map_err(BackendError::ShapeMismatch)?;
        let spatial_start = out_shape.len() - size.len();
        match mode {
            InterpolateMode::Nearest => {
                interpolate::interpolate_nearest(input, spatial_start, &out_shape)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::Bilinear { align_corners } => {
                interpolate::interpolate_bilinear(input, spatial_start, &out_shape, align_corners)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::NearestExact => {
                interpolate::interpolate_nearest_exact(input, spatial_start, &out_shape)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::Area => {
                interpolate::interpolate_area(input, spatial_start, &out_shape)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::Linear { align_corners } => {
                interpolate::interpolate_linear(input, spatial_start, &out_shape, align_corners)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::Trilinear { align_corners } => {
                interpolate::interpolate_trilinear(input, spatial_start, &out_shape, align_corners)
                    .map_err(BackendError::ShapeMismatch)
            }
            InterpolateMode::Bicubic { align_corners } => {
                interpolate::interpolate_bicubic(input, spatial_start, &out_shape, align_corners)
                    .map_err(BackendError::ShapeMismatch)
            }
            _ => Err(BackendError::Unsupported(format!(
                "CpuBackendOps::interpolate: 未対応の InterpolateMode variant {mode:?}"
            ))),
        }
    }

    /// `BackendOps::sort` の CPU 実装（イシュー #1733）。
    /// [`sort_out_shape`] で `dim` を再検査してから `sort_topk::sort`
    /// へ委譲する（`gather`／`scatter` と同じ二重検査方針。
    /// `.claude/rules/security.md` A08）。
    fn sort(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        descending: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        sort_out_shape(input.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        sort_topk::sort(input, dim, descending).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::topk` の CPU 実装（イシュー #1733）。
    /// [`topk_out_shape`] で `dim`／`k` を再検査してから
    /// `sort_topk::topk` へ委譲する（`sort` と同じ二重検査方針）。
    fn topk(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        k: usize,
        largest: bool,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let out_shape =
            topk_out_shape(input.shape(), dim, k).map_err(BackendError::ShapeMismatch)?;
        sort_topk::topk(input, dim, k, largest, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::one_hot` の CPU 実装（**非微分演算**。イシュー
    /// #1755）。[`one_hot_out_shape`] で `index.shape()`／`num_classes`
    /// を再検査してから `gather_scatter::one_hot` へ委譲する
    /// （`gather`／`scatter`／`sort`／`topk` と同じ二重検査方針。
    /// `.claude/rules/security.md` A08）。
    fn one_hot(
        &self,
        index: &Tensor<i32>,
        num_classes: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        let out_shape =
            one_hot_out_shape(index.shape(), num_classes).map_err(BackendError::ShapeMismatch)?;
        gather_scatter::one_hot(index, num_classes, &out_shape).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::unique` の CPU 実装（イシュー #1734）。
    /// `unique::unique` へ委譲する（shape 検査は不要——入力 shape に
    /// 制約はなく、出力 shape `[m]` は実行結果から一意に定まる）。
    fn unique(&self, x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        unique::unique(x).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::unique_ext` の CPU 実装（イシュー #2153・親
    /// #2131）。`unique::unique_ext` へ委譲する（shape 検査は
    /// `unique::unique_ext` 内部で行う）。
    fn unique_ext(
        &self,
        x: &Tensor<f32>,
        dim: Option<usize>,
        consecutive: bool,
    ) -> Result<fandhe_ai_tensor_core::UniqueExtOutput, BackendError> {
        unique::unique_ext(x, dim, consecutive).map_err(BackendError::ShapeMismatch)
    }

    fn sum(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        reduction::sum(a, dim).map_err(reduce_error_to_backend_error)
    }

    fn max(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        reduction::max(a, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::min`] の CPU 実装（イシュー
    /// #1720）。`reduction::min` へ委譲する。
    fn min(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        reduction::min(a, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::argmax`] の CPU 実装
    /// （イシュー #1720）。`reduction::argmax` へ委譲する。
    fn argmax(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        reduction::argmax(a, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::argmin`] の CPU 実装
    /// （イシュー #1720）。`reduction::argmin` へ委譲する。
    fn argmin(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<i32>, BackendError> {
        reduction::argmin(a, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss`] の CPU 実装
    /// （イシュー #1045）。shape 検証・contiguous 化・`mse::
    /// mse_sum_sq_f32` への委譲・`reduction` に応じた最終変換（`Mean`/
    /// `Sum`）・スカラー `Tensor` への詰め直しを行う（`ops.rs` の既存
    /// 方針。モジュール冒頭コメント参照）。
    ///
    /// `reduction` 分岐をここで解決する理由: `MseReduction` は
    /// `#[non_exhaustive]` であり、`f32` を返す `mse::mse_sum_sq_f32`
    /// 側では未知 variant に対する「安全な既定値」が存在しない
    /// （`mse.rs` モジュール doc 参照）。`BackendError` を返せる本メソッド
    /// でのみ、未知 variant を `Unsupported` として型付きに拒否できる。
    fn mse_loss(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_c = pred.contiguous();
        let target_c = target.contiguous();
        // `contiguous()` の戻り値は常に `as_slice()` が `Some` を返す
        // （`Tensor::contiguous` の契約。`tensor.rs`）ため、`unwrap_or`
        // で空スライスへ後退することはない（shape 一致検証済みで両者
        // 同じ要素数のため、以降のスライス長も一致する）。
        let pred_slice = pred_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let numel = pred_slice.len();
        let sum_sq = mse::mse_sum_sq_f32(pred_slice, target_slice)?;
        // 最終スカラー式はデバイス版（#3253）と共有する（別式だと bit がずれる）。
        let value = train_chain_parts::mse_reduce_value(sum_sq, numel, reduction, "mse_loss")?;
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::mse_loss_backward`] の CPU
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
        let pred_c = pred.contiguous();
        let target_c = target.contiguous();
        let pred_slice = pred_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let mut dpred = fandhe_ai_tensor_core::alloc::take_zeroed_f32(pred_slice.len());
        mse::mse_loss_backward_f32(pred_slice, target_slice, scale, &mut dpred)?;
        Tensor::new(dpred, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss`] の CPU 実装
    /// （イシュー #1739）。[`Self::mse_loss`] と同じ構成（shape 検証・
    /// contiguous 化・`huber::huber_sum_f32` への委譲・`reduction` に
    /// 応じた最終変換〈`Mean`/`Sum`〉・スカラー `Tensor` への詰め直し）。
    /// `reduction` 分岐をここで解決する理由も `mse_loss` と同一
    /// （`MseReduction` は `#[non_exhaustive]`）。
    fn huber_loss(
        &self,
        pred: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: HuberKind,
        delta: f32,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(pred.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let pred_c = pred.contiguous();
        let target_c = target.contiguous();
        let pred_slice = pred_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let numel = pred_slice.len();
        let sum = huber::huber_sum_f32(pred_slice, target_slice, kind, delta)?;
        let value = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    0.0
                } else {
                    sum / numel as f32
                }
            }
            MseReduction::Sum => sum,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "huber_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::huber_loss_backward`] の CPU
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
        let pred_c = pred.contiguous();
        let target_c = target.contiguous();
        let pred_slice = pred_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let mut dpred = fandhe_ai_tensor_core::alloc::take_zeroed_f32(pred_slice.len());
        huber::huber_loss_backward_f32(pred_slice, target_slice, kind, delta, scale, &mut dpred)?;
        Tensor::new(dpred, pred.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss`] の CPU 実装
    /// （イシュー #1737。`mse_loss` と同型の委譲構成）。
    fn bce_loss(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: BceKind,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_c = input.contiguous();
        let target_c = target.contiguous();
        // `contiguous()` の戻り値は常に `as_slice()` が `Some` を返す
        // （`mse_loss` と同じ契約）。
        let input_slice = input_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let numel = input_slice.len();
        let sum = bce::bce_sum_f32(input_slice, target_slice, kind)?;
        let value = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    0.0
                } else {
                    sum / numel as f32
                }
            }
            MseReduction::Sum => sum,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "bce_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::bce_loss_backward`] の CPU
    /// 実装（イシュー #1737）。`dTarget` は呼び出し元（`fandhe_ai_
    /// autodiff::grad::vjp`）がホスト側の逐次 map で計算する契約
    /// のため、本メソッドは `dInput` のみを計算して返す
    /// （`backend_ops.rs::BackendOps::bce_loss_backward` doc 参照）。
    fn bce_loss_backward(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: BceKind,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_c = input.contiguous();
        let target_c = target.contiguous();
        let input_slice = input_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let mut dinput = vec![0.0f32; input_slice.len()];
        bce::bce_loss_backward_f32(input_slice, target_slice, kind, scale, &mut dinput)?;
        Tensor::new(dinput, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss`] の CPU 実装
    /// （イシュー #1738）。`input.shape()` と `class_dim` から
    /// `NllLayout`（`outer`/`num_classes`/`inner`）を導出し
    /// `nll::nll_sum_f32` へ委譲する（`mse_loss` と同じ「`ops.rs` は
    /// shape 分解と reduction 変換のみを担う」薄い委譲層方針）。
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
        let layout = NllLayout {
            outer: checked_shape_product(&shape[..class_dim])?,
            num_classes: shape[class_dim],
            inner: checked_shape_product(&shape[class_dim + 1..])?,
        };
        let input_c = input.contiguous();
        let targets_c = targets.contiguous();
        let input_slice = input_c.as_slice().unwrap_or(&[]);
        let targets_slice = targets_c.as_slice().unwrap_or(&[]);
        let n = layout
            .outer
            .checked_mul(layout.inner)
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
        let sum = nll::nll_sum_f32(input_slice, targets_slice, layout)?;
        let value = match reduction {
            MseReduction::Mean => {
                if n == 0 {
                    0.0
                } else {
                    sum / n as f32
                }
            }
            MseReduction::Sum => sum,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "nll_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::nll_loss_backward`] の CPU
    /// 実装（イシュー #1738）。`targets` は非追跡のため `dInput` のみを
    /// 返す契約（`backend_ops.rs::BackendOps::nll_loss_backward` doc
    /// 参照）。
    ///
    /// `input_shape` は公開 `BackendOps` 経由で利用者が任意に渡す値のため、`numel` の確保前に
    /// `checked_alloc_numel_f32`（`f32` 換算バイトサイズの `isize::MAX` 上限検査込み）で検証する
    /// （`checked_shape_product` 単体では、`vec![0.0f32; numel]` が capacity overflow で panic する
    /// 例: `input_shape=[usize::MAX]` を防げない）。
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
        let layout = NllLayout {
            outer: checked_shape_product(&input_shape[..class_dim])?,
            num_classes: input_shape[class_dim],
            inner: checked_shape_product(&input_shape[class_dim + 1..])?,
        };
        let numel: usize = checked_alloc_numel_f32(input_shape)?;
        let targets_c = targets.contiguous();
        let targets_slice = targets_c.as_slice().unwrap_or(&[]);
        let mut dinput = vec![0.0f32; numel];
        nll::nll_backward_f32(targets_slice, layout, scale, &mut dinput)?;
        Tensor::new(dinput, input_shape).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss`] の CPU 実装
    /// （イシュー #1738）。`kl_div::kl_div_sum_f32` へ委譲する
    /// （`mse_loss` と同じ薄い委譲層方針）。
    fn kl_div_loss(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: KlDivTarget,
        reduction: MseReduction,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_c = input.contiguous();
        let target_c = target.contiguous();
        let input_slice = input_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let numel = input_slice.len();
        let sum = kl_div::kl_div_sum_f32(input_slice, target_slice, kind)?;
        let value = match reduction {
            MseReduction::Mean => {
                if numel == 0 {
                    0.0
                } else {
                    sum / numel as f32
                }
            }
            MseReduction::Sum => sum,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "kl_div_loss: unsupported MseReduction variant {reduction:?}"
                )));
            }
        };
        Tensor::new(vec![value], &[]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::kl_div_loss_backward`] の
    /// CPU 実装（イシュー #1738）。`dTarget = −dInput` のような単純
    /// 合成が成り立たないため `dInput` のみを計算して返す契約
    /// （`backend_ops.rs::BackendOps::kl_div_loss_backward` doc 参照）。
    fn kl_div_loss_backward(
        &self,
        input: &Tensor<f32>,
        target: &Tensor<f32>,
        kind: KlDivTarget,
        scale: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        require_same_shape(input.shape(), target.shape()).map_err(BackendError::ShapeMismatch)?;
        let input_c = input.contiguous();
        let target_c = target.contiguous();
        let input_slice = input_c.as_slice().unwrap_or(&[]);
        let target_slice = target_c.as_slice().unwrap_or(&[]);
        let mut dinput = vec![0.0f32; input_slice.len()];
        kl_div::kl_div_loss_backward_f32(input_slice, target_slice, kind, scale, &mut dinput)?;
        Tensor::new(dinput, input.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::rmsnorm`] の CPU 実装
    /// （イシュー #1596）。既存の [`Self::run_fused`] 経由（`match_
    /// rmsnorm_plan` の canonical プラン一致限定・`mean` 化なし・`eps`
    /// なし・`weight` なし）とは別の独立エントリで、`row_norm_layout`
    /// で `(rows, hidden)` を導出してから [`rmsnorm::run_rmsnorm_f32`]
    /// （`mean` 化・`eps`・任意 `weight` を含む標準 RMSNorm）を直接
    /// 呼ぶ。
    fn rmsnorm(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("rmsnorm: input not contiguous"))?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(
                w.as_slice()
                    .ok_or_else(|| gemm_contiguity_fail_safe("rmsnorm: weight not contiguous"))?,
            ),
            None => None,
        };
        let out = rmsnorm::run_rmsnorm_f32(x_slice, w_slice, eps, rows, hidden)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::layer_norm`] の CPU 実装
    /// （イシュー #1596）。[`Self::rmsnorm`] と同じ `row_norm_layout`
    /// 導出だが、`run_fused`（canonical 融合プラン一致経路）への
    /// LayerNorm 一致経路は追加しない——LayerNorm は本エントリ経由でのみ
    /// 到達する（`docs/norm-ops-design.md`）。新設カーネル
    /// [`layer_norm::run_layer_norm_f32`] を直接呼ぶ。
    fn layer_norm(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        bias: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        let (rows, hidden) = row_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("layer_norm: input not contiguous"))?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice =
            match &w_owned {
                Some(w) => Some(w.as_slice().ok_or_else(|| {
                    gemm_contiguity_fail_safe("layer_norm: weight not contiguous")
                })?),
                None => None,
            };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(
                b.as_slice()
                    .ok_or_else(|| gemm_contiguity_fail_safe("layer_norm: bias not contiguous"))?,
            ),
            None => None,
        };
        let out = layer_norm::run_layer_norm_f32(x_slice, w_slice, b_slice, eps, rows, hidden)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_train`] の CPU
    /// 実装（イシュー #1732・親 #1608）。[`Self::layer_norm`] と同じ
    /// `contiguous()`→`as_slice()` 取り出し・`gemm_contiguity_fail_safe`
    /// エラー変換方針。チャネル軸の導出は `batch_norm_layout`
    /// （`row_norm_layout` の BatchNorm 版。チャネル軸は常に dim 1）。
    fn batch_norm_train(
        &self,
        x: &Tensor<f32>,
        weight: Option<&Tensor<f32>>,
        bias: Option<&Tensor<f32>>,
        eps: f32,
    ) -> Result<BatchNormTrainOutput, BackendError> {
        let (n, c, spatial) = batch_norm_layout(x.shape()).map_err(BackendError::ShapeMismatch)?;
        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("batch_norm_train: input not contiguous"))?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe("batch_norm_train: weight not contiguous")
            })?),
            None => None,
        };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(b.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe("batch_norm_train: bias not contiguous")
            })?),
            None => None,
        };
        let raw =
            batch_norm::run_batch_norm_train_f32(x_slice, w_slice, b_slice, eps, n, c, spatial)
                .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Ok(BatchNormTrainOutput {
            output: Tensor::new(raw.out, x.shape()).map_err(BackendError::ShapeMismatch)?,
            batch_mean: Tensor::new(raw.mean, &[c]).map_err(BackendError::ShapeMismatch)?,
            batch_var: Tensor::new(raw.var, &[c]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::batch_norm_infer`] の CPU
    /// 実装（イシュー #1732・親 #1608）。[`Self::batch_norm_train`] と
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
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("batch_norm_infer: input not contiguous"))?;
        let mean_owned = mean.contiguous();
        let mean_slice = mean_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("batch_norm_infer: mean not contiguous"))?;
        let var_owned = var.contiguous();
        let var_slice = var_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("batch_norm_infer: var not contiguous"))?;
        let w_owned = weight.map(|w| w.contiguous());
        let w_slice = match &w_owned {
            Some(w) => Some(w.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe("batch_norm_infer: weight not contiguous")
            })?),
            None => None,
        };
        let b_owned = bias.map(|b| b.contiguous());
        let b_slice = match &b_owned {
            Some(b) => Some(b.as_slice().ok_or_else(|| {
                gemm_contiguity_fail_safe("batch_norm_infer: bias not contiguous")
            })?),
            None => None,
        };
        let out = batch_norm::run_batch_norm_infer_f32(
            x_slice, mean_slice, var_slice, w_slice, b_slice, eps, n, c, spatial,
        )
        .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_pointwise`] の CPU 実装
    /// （イシュー #1647）。`hidden` は `c_prev` の列数から導出する。
    fn lstm_pointwise(
        &self,
        pre: &Tensor<f32>,
        c_prev: &Tensor<f32>,
    ) -> Result<LstmPointwiseOutput, BackendError> {
        require_rank2(c_prev.shape())?;
        let hidden = c_prev.shape()[1];
        let b_dim = c_prev.shape()[0];
        // `pre` の rank・shape も検証する（平坦化後の要素数一致だけでは、
        // `pre=[4,2]` を `c_prev=[2,1]` に対する `[2,4]` と誤って受理してしまう）。
        let gate_width = checked_gate_width(4, hidden)?;
        require_same_shape(pre.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        let pre_c = pre.contiguous();
        let c_prev_c = c_prev.contiguous();
        let pre_slice = pre_c.as_slice().unwrap_or(&[]);
        let c_prev_slice = c_prev_c.as_slice().unwrap_or(&[]);
        let (gates, c, h) = rnn_cell::lstm_pointwise(pre_slice, c_prev_slice, hidden)?;
        Ok(LstmPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            c: Tensor::new(c, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_hidden_backward`] の
    /// CPU 実装（イシュー #1647）。
    fn lstm_hidden_backward(
        &self,
        c: &Tensor<f32>,
        gate_o: &Tensor<f32>,
        dh: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        require_rank2(c.shape())?;
        require_same_shape(gate_o.shape(), c.shape()).map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dh.shape(), c.shape()).map_err(BackendError::ShapeMismatch)?;
        let shape = c.shape().to_vec();
        let c_c = c.contiguous();
        let gate_o_c = gate_o.contiguous();
        let dh_c = dh.contiguous();
        let (d_pre_o, dc) = rnn_cell::lstm_hidden_backward(
            c_c.as_slice().unwrap_or(&[]),
            gate_o_c.as_slice().unwrap_or(&[]),
            dh_c.as_slice().unwrap_or(&[]),
        )?;
        Ok((
            Tensor::new(d_pre_o, &shape).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc, &shape).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lstm_cell_backward`] の CPU
    /// 実装（イシュー #1647）。`hidden` は `c_prev` の列数から導出する。
    fn lstm_cell_backward(
        &self,
        gates_ifg: &Tensor<f32>,
        c_prev: &Tensor<f32>,
        dc: &Tensor<f32>,
    ) -> Result<(Tensor<f32>, Tensor<f32>), BackendError> {
        require_rank2(c_prev.shape())?;
        let hidden = c_prev.shape()[1];
        let b_dim = c_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(gates_ifg.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dc.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        let gates_c = gates_ifg.contiguous();
        let c_prev_c = c_prev.contiguous();
        let dc_c = dc.contiguous();
        let (d_pre_ifg, dc_prev) = rnn_cell::lstm_cell_backward(
            gates_c.as_slice().unwrap_or(&[]),
            c_prev_c.as_slice().unwrap_or(&[]),
            dc_c.as_slice().unwrap_or(&[]),
            hidden,
        )?;
        Ok((
            Tensor::new(d_pre_ifg, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dc_prev, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_pointwise`] の CPU 実装
    /// （イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
    fn gru_pointwise(
        &self,
        pre_i: &Tensor<f32>,
        pre_h: &Tensor<f32>,
        h_prev: &Tensor<f32>,
    ) -> Result<GruPointwiseOutput, BackendError> {
        require_rank2(h_prev.shape())?;
        let hidden = h_prev.shape()[1];
        let b_dim = h_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(pre_i.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(pre_h.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        let pre_i_c = pre_i.contiguous();
        let pre_h_c = pre_h.contiguous();
        let h_prev_c = h_prev.contiguous();
        let (gates, q, h) = rnn_cell::gru_pointwise(
            pre_i_c.as_slice().unwrap_or(&[]),
            pre_h_c.as_slice().unwrap_or(&[]),
            h_prev_c.as_slice().unwrap_or(&[]),
            hidden,
        )?;
        Ok(GruPointwiseOutput {
            gates: Tensor::new(gates, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            q: Tensor::new(q, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
            h: Tensor::new(h, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::gru_backward`] の CPU 実装
    /// （イシュー #1647）。`hidden` は `h_prev` の列数から導出する。
    fn gru_backward(
        &self,
        gates_rzn: &Tensor<f32>,
        q: &Tensor<f32>,
        h_prev: &Tensor<f32>,
        dh: &Tensor<f32>,
    ) -> Result<GruBackwardOutput, BackendError> {
        require_rank2(h_prev.shape())?;
        let hidden = h_prev.shape()[1];
        let b_dim = h_prev.shape()[0];
        let gate_width = checked_gate_width(3, hidden)?;
        require_same_shape(gates_rzn.shape(), &[b_dim, gate_width])
            .map_err(BackendError::ShapeMismatch)?;
        require_same_shape(q.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        require_same_shape(dh.shape(), &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?;
        let gates_c = gates_rzn.contiguous();
        let q_c = q.contiguous();
        let h_prev_c = h_prev.contiguous();
        let dh_c = dh.contiguous();
        let (d_pre_i, d_pre_h, dh_prev_direct) = rnn_cell::gru_backward(
            gates_c.as_slice().unwrap_or(&[]),
            q_c.as_slice().unwrap_or(&[]),
            h_prev_c.as_slice().unwrap_or(&[]),
            dh_c.as_slice().unwrap_or(&[]),
            hidden,
        )?;
        Ok((
            Tensor::new(d_pre_i, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(d_pre_h, &[b_dim, gate_width]).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(dh_prev_direct, &[b_dim, hidden]).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::softmax`] の CPU 実装
    /// （イシュー #1594）。[`row_softmax_layout`] が非最終軸を `Ok(None)`
    /// で区別する契約に従い、その場合はデフォルトの `Unsupported`
    /// （`Var::softmax` がホスト参照実装 `eval::softmax_along` へ
    /// フォールバックする合図）と同じ挙動を返す。最終軸の場合は
    /// [`softmax::run_softmax_f32`]（`run_fused` の softmax 一致経路
    /// `run_fused_softmax` が使うものと同一カーネル）を直接呼ぶ。
    fn softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "softmax: CPU 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）".into(),
            ));
        };
        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("softmax: input not contiguous"))?;
        let out = softmax::run_softmax_f32(x_slice, rows, cols)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::cumsum` の CPU 実装（イシュー #1731）。
    /// `scan::cumsum`（クレート非公開）へ委譲する（`dim` の再検査は
    /// 同モジュール内で独立に行う契約。`gather`／`scatter` と同じ
    /// 二重検査方針）。
    fn cumsum(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        scan::cumsum(x, dim).map_err(BackendError::ShapeMismatch)
    }

    /// `BackendOps::cumprod` の CPU 実装（イシュー #1731）。
    /// `scan::cumprod`（クレート非公開）へ委譲する。
    fn cumprod(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        scan::cumprod(x, dim).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::log_softmax`] の CPU 実装
    /// （イシュー #1594）。[`Self::softmax`] と同じ最終軸限定契約。
    /// `x − m − ln(Σexp(x − m))` の解析形（[`softmax::
    /// run_log_softmax_f32`]）で計算する（`ln(softmax(x))` にしない
    /// 理由は `BackendOps::log_softmax` doc 参照）。
    fn log_softmax(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let Some((rows, cols)) =
            row_softmax_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?
        else {
            return Err(BackendError::Unsupported(
                "log_softmax: CPU 行カーネルは最終軸限定（非最終軸はホスト参照実装へ委ねる）"
                    .into(),
            ));
        };
        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("log_softmax: input not contiguous"))?;
        let out = softmax::run_log_softmax_f32(x_slice, rows, cols)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, x.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::run_fused`] のデフォルト実装（`Unsupported` fail-safe）を、
    /// CPU 単一パス融合カーネル [`fused_elementwise::run_fused_elementwise`] へ差し替える。
    ///
    /// # ルーティング
    /// `match_rmsnorm_plan`／`match_softmax_plan`（純関数。プランの op 列・leaf 数・`row_fusion()` の形状を
    /// 厳密照合する。`backend-cuda::rmsnorm`／`backend-cuda::softmax` と同一契約の CPU 側ミラー）で
    /// canonical RMSNorm／softmax 融合プランを検出した場合は、それぞれ `rmsnorm::run_rmsnorm_f32_raw`／
    /// [`softmax::run_softmax_f32`] へ回す。どちらにも一致しない場合（elementwise-only・中間軸 softmax 等）は
    /// [`fused_elementwise::run_fused_elementwise`] の allowlist 検査へ委ねる。RMSNorm 判定を先に試す
    /// 理由は CUDA 側と同じ（op 列長が 6 と 8 で、両方に一致するプランは存在しない）。
    ///
    /// # 呼び出し元
    /// `fandhe_ai_autodiff::tape` の遅延評価 2 層（`materialize_fallible`／`materialize_non_fallible`）から
    /// 呼ばれる。CUDA／Metal は独自の融合カーネル実装を持つため独立。
    ///
    /// # 数値契約
    /// `run_fused_elementwise` は per-op 逐次合成と同一のスカラー演算（`f32::mul_add` を用いない）で
    /// 構成されるため数値は不変。REQ-2 複合判定での一致は `crates/backend-cpu/tests/fused_elementwise_parity.rs`、
    /// RMSNorm／softmax 経路は `tests/rmsnorm_parity.rs`・`tests/softmax_parity.rs` で検証する。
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
        fused_elementwise::run_fused_elementwise(plan, leaves)
    }

    /// 線形代数（イシュー #1621・`docs/autodiff-linalg-design.md`）。
    /// `linalg` モジュール（本クレート `src/linalg.rs`。`autodiff::eval::
    /// linalg` と同一アルゴリズム・同一符号規約の意図的複製）への薄い
    /// 委譲。`LinalgError`（特異・非正定値・非収束）はいずれも
    /// `BackendError::InvalidArgument` へ変換する（`linalg_error_to_
    /// backend_error` 参照）。
    fn linalg_inv(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        require_square_2d(a.shape(), "linalg_inv")?;
        linalg::inv(a).map_err(linalg_error_to_backend_error)
    }

    fn linalg_solve(&self, a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        let n = require_square_2d(a.shape(), "linalg_solve")?;
        let b_shape = b.shape();
        if b_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: b_shape.len(),
            }));
        }
        if b_shape[0] != n {
            return Err(BackendError::InvalidArgument(format!(
                "linalg_solve: a の行数 {n} と b の行数 {} が一致しない",
                b_shape[0]
            )));
        }
        linalg::solve(a, b).map_err(linalg_error_to_backend_error)
    }

    fn linalg_det(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        require_square_2d(a.shape(), "linalg_det")?;
        linalg::det(a).map_err(linalg_error_to_backend_error)
    }

    fn linalg_cholesky(&self, a: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        require_square_2d(a.shape(), "linalg_cholesky")?;
        linalg::cholesky(a).map_err(linalg_error_to_backend_error)
    }

    fn linalg_qr(&self, a: &Tensor<f32>) -> Result<QrFactors, BackendError> {
        require_rank2(a.shape())?;
        let (q, r) = linalg::qr(a).map_err(linalg_error_to_backend_error)?;
        Ok(QrFactors { q, r })
    }

    fn linalg_svd(&self, a: &Tensor<f32>) -> Result<SvdFactors, BackendError> {
        require_rank2(a.shape())?;
        let (u, s, vh) = linalg::svd(a).map_err(linalg_error_to_backend_error)?;
        Ok(SvdFactors { u, s, vh })
    }

    fn linalg_matrix_norm(
        &self,
        a: &Tensor<f32>,
        ord: MatrixNormOrd,
    ) -> Result<Tensor<f32>, BackendError> {
        require_rank2(a.shape())?;
        linalg::matrix_norm(a, ord).map_err(linalg_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::linalg_eigh`] の CPU 実装
    /// （イシュー #2150）。`linalg::eigh` へ薄く委譲する
    /// （`linalg_qr`／`linalg_svd` と同型）。
    fn linalg_eigh(&self, a: &Tensor<f32>) -> Result<EighFactors, BackendError> {
        require_square_2d(a.shape(), "linalg_eigh")?;
        let (eigenvalues, eigenvectors) = linalg::eigh(a).map_err(linalg_error_to_backend_error)?;
        Ok(EighFactors {
            eigenvalues,
            eigenvectors,
        })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::linalg_slogdet`] の CPU 実装
    /// （イシュー #2150）。
    fn linalg_slogdet(&self, a: &Tensor<f32>) -> Result<SlogdetFactors, BackendError> {
        require_square_2d(a.shape(), "linalg_slogdet")?;
        let (sign, logabsdet) = linalg::slogdet(a).map_err(linalg_error_to_backend_error)?;
        Ok(SlogdetFactors { sign, logabsdet })
    }

    /// [`fandhe_ai_tensor_core::BackendOps::linalg_pinv`] の CPU 実装
    /// （イシュー #2150）。rank 検査は不要（`pinv` は非正方も受け付ける
    /// ため `require_rank2` のみ）。
    fn linalg_pinv(
        &self,
        a: &Tensor<f32>,
        rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        require_rank2(a.shape())?;
        linalg::pinv(a, rcond).map_err(linalg_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::linalg_lstsq`] の CPU 実装
    /// （イシュー #2150）。`a`・`b` の行数一致は `linalg_solve` と同じ
    /// 規律で `ops.rs` 側で検査する。
    fn linalg_lstsq(
        &self,
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        let m = require_rank2(a.shape())?;
        let b_shape = b.shape();
        if b_shape.len() != 2 {
            return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                expected: 2,
                actual: b_shape.len(),
            }));
        }
        if b_shape[0] != m {
            return Err(BackendError::InvalidArgument(format!(
                "linalg_lstsq: a の行数 {m} と b の行数 {} が一致しない",
                b_shape[0]
            )));
        }
        linalg::lstsq(a, b, rcond).map_err(linalg_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::linalg_matrix_rank`] の CPU
    /// 実装（イシュー #2150）。
    fn linalg_matrix_rank(
        &self,
        a: &Tensor<f32>,
        rcond: Option<f32>,
    ) -> Result<Tensor<f32>, BackendError> {
        require_rank2(a.shape())?;
        linalg::matrix_rank(a, rcond).map_err(linalg_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_rfft`] の CPU 実装（イシュー
    /// #2631）。共有カーネル `fandhe_ai_tensor_core::fft::rfft_host` を呼ぶ
    /// だけで数式は持たない（autodiff のホストフォールバックと単一情報源）。
    /// 解決済みの `n`／`dim` も `rfft_layout` で再検査する（fail-closed）。
    fn fft_rfft(
        &self,
        input: &Tensor<f32>,
        n: usize,
        dim: usize,
        norm: fandhe_ai_tensor_core::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::rfft_layout(input.shape(), Some(n), Some(dim))?;
        let data = fandhe_ai_tensor_core::fft::rfft_host(&input.host_slice(), &layout, norm)?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_irfft`] の CPU 実装（イシュー
    /// #2631）。[`Self::fft_rfft`] と同型。
    fn fft_irfft(
        &self,
        input: &Tensor<f32>,
        n: usize,
        dim: usize,
        norm: fandhe_ai_tensor_core::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::irfft_layout(input.shape(), Some(n), Some(dim))?;
        let data = fandhe_ai_tensor_core::fft::irfft_host(&input.host_slice(), &layout, norm)?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::scan_cummax`] の CPU 実装（イシュー
    /// #2636）。共有カーネル `fandhe_ai_tensor_core::cumulative::cummax_host`
    /// を呼ぶだけで走査規則は持たない（autodiff のホストフォールバックと
    /// 単一情報源）。`dim`・shape は `cumulative_layout` で再検査する
    /// （fail-closed）。
    fn scan_cummax(
        &self,
        x: &Tensor<f32>,
        dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let x = x.contiguous();
        let layout = fandhe_ai_tensor_core::cumulative::cumulative_layout(x.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let (v, i) = fandhe_ai_tensor_core::cumulative::cummax_host(&x.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Ok((
            Tensor::new(v, layout.shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, layout.shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::scan_cummin`] の CPU 実装（イシュー
    /// #2636）。[`Self::scan_cummax`] と同型。
    fn scan_cummin(
        &self,
        x: &Tensor<f32>,
        dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        let x = x.contiguous();
        let layout = fandhe_ai_tensor_core::cumulative::cumulative_layout(x.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let (v, i) = fandhe_ai_tensor_core::cumulative::cummin_host(&x.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Ok((
            Tensor::new(v, layout.shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, layout.shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::scan_logcumsumexp`] の CPU 実装
    /// （イシュー #2636）。[`Self::scan_cummax`] と同型。
    fn scan_logcumsumexp(&self, x: &Tensor<f32>, dim: usize) -> Result<Tensor<f32>, BackendError> {
        let x = x.contiguous();
        let layout = fandhe_ai_tensor_core::cumulative::cumulative_layout(x.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let v = fandhe_ai_tensor_core::cumulative::logcumsumexp_host(&x.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(v, layout.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::pool3d_max`] の CPU 実装（イシュー #2643）。
    /// 共有カーネル `fandhe_ai_tensor_core::pool3d::max_pool3d_host` を呼ぶだけで走査規則は
    /// 持たない（autodiff のホストフォールバックと単一情報源）。形状・パラメータ・索引上限は
    /// `pool3d_layout`／`check_i32_indices` で再検査する（fail-closed）。非連続入力は論理順へ
    /// 実体化する。
    fn pool3d_max(
        &self,
        input: &Tensor<f32>,
        params: &fandhe_ai_tensor_core::pool3d::Pool3dParams,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        use fandhe_ai_tensor_core::pool3d as p3;
        let input = input.contiguous();
        let layout =
            p3::pool3d_layout(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        layout
            .check_i32_indices()
            .map_err(BackendError::ShapeMismatch)?;
        let (v, i) = p3::max_pool3d_host(&input.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Ok((
            Tensor::new(v, &layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, &layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::pool3d_avg`] の CPU 実装（イシュー #2643）。
    /// [`Self::pool3d_max`] と同型。`dilation != [1, 1, 1]` は `InvalidArgument` で拒否する
    /// （PyTorch の `avg_pool3d` に dilation は無い）。
    fn pool3d_avg(
        &self,
        input: &Tensor<f32>,
        params: &fandhe_ai_tensor_core::pool3d::Pool3dParams,
        count_include_pad: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::pool3d as p3;
        if params.dilation() != [1, 1, 1] {
            return Err(BackendError::InvalidArgument(
                "pool3d_avg: dilation は [1, 1, 1] 固定（avg_pool3d に dilation は無い）".into(),
            ));
        }
        let input = input.contiguous();
        let layout =
            p3::pool3d_layout(input.shape(), params).map_err(BackendError::ShapeMismatch)?;
        let v = p3::avg_pool3d_host(&input.host_slice(), &layout, count_include_pad)
            .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(v, &layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::adaptive_pool3d_avg`] の CPU 実装（イシュー #3823）。
    /// 共有カーネル `fandhe_ai_tensor_core::adaptive_pool3d::adaptive_avg_pool3d_host` を呼ぶだけで
    /// 窓規則は持たない（autodiff のホストフォールバックと単一情報源）。形状は
    /// `adaptive_pool3d_layout` で再検査する（fail-closed）。非連続入力は論理順へ実体化する。
    fn adaptive_pool3d_avg(
        &self,
        input: &Tensor<f32>,
        output_size: [usize; 3],
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::adaptive_pool3d as ap3;
        // 実体化（contiguous）は巨大 broadcast view で容量 overflow の panic を起こしうるため、
        // 元の shape で layout（と Max は索引上限）を先に検証してから行う。
        let layout = ap3::adaptive_pool3d_layout(input.shape(), output_size)
            .map_err(BackendError::ShapeMismatch)?;
        let input = input.contiguous();
        let v = ap3::adaptive_avg_pool3d_host(&input.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(v, &layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::adaptive_pool3d_max`] の CPU 実装（イシュー #3823）。
    /// [`Self::adaptive_pool3d_avg`] と同型。索引上限（`D·H·W <= i32::MAX`）も再検査する。
    fn adaptive_pool3d_max(
        &self,
        input: &Tensor<f32>,
        output_size: [usize; 3],
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        use fandhe_ai_tensor_core::adaptive_pool3d as ap3;
        // 実体化（contiguous）は巨大 broadcast view で容量 overflow の panic を起こしうるため、
        // 元の shape で layout（と Max は索引上限）を先に検証してから行う。
        let layout = ap3::adaptive_pool3d_layout(input.shape(), output_size)
            .map_err(BackendError::ShapeMismatch)?;
        layout
            .check_i32_indices()
            .map_err(BackendError::ShapeMismatch)?;
        let input = input.contiguous();
        let (v, i) = ap3::adaptive_max_pool3d_host(&input.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Ok((
            Tensor::new(v, &layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, &layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fractional_max_pool2d_windows`] の CPU 実装（イシュー #3826）。
    /// 共有カーネル `fractional_max_pool_host` を呼ぶだけで窓規則は持たない。
    fn fractional_max_pool2d_windows(
        &self,
        input: &Tensor<f32>,
        windows: &fandhe_ai_tensor_core::fractional_max_pool::FractionalMaxPoolWindows<2>,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        fractional_max_pool_cpu(input, windows)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fractional_max_pool3d_windows`] の CPU 実装（イシュー #3826）。
    fn fractional_max_pool3d_windows(
        &self,
        input: &Tensor<f32>,
        windows: &fandhe_ai_tensor_core::fractional_max_pool::FractionalMaxPoolWindows<3>,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        fractional_max_pool_cpu(input, windows)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::lrn_forward`] の CPU 実装（イシュー #2646）。
    /// 共有カーネル `fandhe_ai_tensor_core::lrn::local_response_norm_host` を呼ぶだけで窓規則は
    /// 持たない（autodiff のホストフォールバックと単一情報源）。形状は `lrn_layout` で再検査する。
    fn lrn_forward(
        &self,
        input: &Tensor<f32>,
        params: &fandhe_ai_tensor_core::lrn::LrnParams,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::lrn;
        let input = input.contiguous();
        let layout = lrn::lrn_layout(input.shape()).map_err(BackendError::ShapeMismatch)?;
        let v = lrn::local_response_norm_host(&input.host_slice(), &layout, params)
            .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(v, layout.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::weight_norm_forward`] の CPU 実装（イシュー #2646）。
    /// [`Self::lrn_forward`] と同型（共有カーネル `weight_norm_host`・レイアウト再検査）。
    fn weight_norm_forward(
        &self,
        v: &Tensor<f32>,
        g: &Tensor<f32>,
        dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::weight_reparam as wr;
        let (v, g) = (v.contiguous(), g.contiguous());
        let layout = wr::weight_norm_layout(v.shape(), g.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let out = wr::weight_norm_host(&v.host_slice(), &g.host_slice(), &layout)
            .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(out, layout.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::spectral_norm_forward`] の CPU 実装（イシュー #2646）。
    /// [`Self::lrn_forward`] と同型（共有カーネル `spectral_norm_host`・レイアウト再検査）。
    fn spectral_norm_forward(
        &self,
        weight: &Tensor<f32>,
        u: &Tensor<f32>,
        v: &Tensor<f32>,
        dim: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::weight_reparam as wr;
        let (weight, u, v) = (weight.contiguous(), u.contiguous(), v.contiguous());
        let layout =
            wr::spectral_norm_layout(weight.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let out = wr::spectral_norm_host(
            &weight.host_slice(),
            &layout,
            &u.host_slice(),
            &v.host_slice(),
        )
        .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(out, layout.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::pad_modes_forward`] の CPU 実装
    /// （イシュー #2642）。共有ホストカーネル
    /// `fandhe_ai_tensor_core::pad_modes::pad_modes_host` を呼ぶだけで添字写像の
    /// 規則は持たない（autodiff のホストフォールバックと単一情報源）。形状・pad 上限は
    /// `pad_modes_layout` で再検査する（fail-closed）。非連続入力は論理順へ実体化する。
    fn pad_modes_forward(
        &self,
        input: &Tensor<f32>,
        pads: &[(usize, usize)],
        mode: fandhe_ai_tensor_core::PadMode,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::pad_modes as pm;
        let input = input.contiguous();
        let layout = pm::pad_modes_layout(input.shape(), pads, mode)?;
        let v = pm::pad_modes_host(&input.host_slice(), &layout)?;
        Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::indexed_scatter_reduce`] の CPU 実装
    /// （イシュー #2641）。共有ホストカーネル
    /// `fandhe_ai_tensor_core::indexed_update::scatter_reduce_host` を呼ぶだけで
    /// 数値規則は持たない（autodiff のホストフォールバックと単一情報源）。
    /// 形状・`index` の値域はカーネル側で再検査する（fail-closed）。
    fn indexed_scatter_reduce(
        &self,
        input: &Tensor<f32>,
        dim: usize,
        index: &Tensor<i32>,
        src: &Tensor<f32>,
        mode: fandhe_ai_tensor_core::ScatterReduceMode,
        include_self: bool,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::indexed_update as iu;
        let (input, index, src) = (input.contiguous(), index.contiguous(), src.contiguous());
        let layout = iu::scatter_reduce_layout(input.shape(), index.shape(), src.shape(), dim)
            .map_err(BackendError::ShapeMismatch)?;
        let v = iu::scatter_reduce_host(
            &input.host_slice(),
            &index.host_slice(),
            &src.host_slice(),
            &layout,
            mode,
            include_self,
        )
        .map_err(BackendError::ShapeMismatch)?;
        Tensor::new(v, layout.shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_kthvalue`] の CPU 実装（イシュー
    /// #2637）。共有カーネル `fandhe_ai_tensor_core::stat_reduce::kthvalue_host` を
    /// 呼ぶだけで順序規則は持たない（autodiff のホストフォールバックと単一情報源）。
    /// `dim`・shape は `stat_layout` で再検査する（fail-closed）。
    fn stat_kthvalue(
        &self,
        x: &Tensor<f32>,
        k: usize,
        dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), Some(dim)).map_err(BackendError::ShapeMismatch)?;
        let (v, i) = sr::kthvalue_host(&x.host_slice(), &layout, k)?;
        Ok((
            Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_median_dim`] の CPU 実装（イシュー
    /// #2637）。[`Self::stat_kthvalue`] と同型。
    fn stat_median_dim(
        &self,
        x: &Tensor<f32>,
        dim: usize,
    ) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), Some(dim)).map_err(BackendError::ShapeMismatch)?;
        let (v, i) = sr::median_dim_host(&x.host_slice(), &layout)?;
        Ok((
            Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
            Tensor::new(i, layout.out_shape()).map_err(BackendError::ShapeMismatch)?,
        ))
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_median_all`] の CPU 実装（イシュー
    /// #2637）。[`Self::stat_kthvalue`] と同型（出力は 0 次元）。
    fn stat_median_all(&self, x: &Tensor<f32>) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), None).map_err(BackendError::ShapeMismatch)?;
        let v = sr::median_all_host(&x.host_slice(), &layout)?;
        Tensor::new(vec![v], layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_quantile`] の CPU 実装（イシュー
    /// #2637）。[`Self::stat_kthvalue`] と同型。
    fn stat_quantile(
        &self,
        x: &Tensor<f32>,
        q: f32,
        dim: Option<usize>,
        interpolation: fandhe_ai_tensor_core::QuantileInterpolation,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let v = sr::quantile_host(&x.host_slice(), &layout, q, interpolation)?;
        Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_nansum`] の CPU 実装（イシュー
    /// #2637）。[`Self::stat_kthvalue`] と同型。
    fn stat_nansum(
        &self,
        x: &Tensor<f32>,
        dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let v = sr::nansum_host(&x.host_slice(), &layout)?;
        Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::stat_nanmean`] の CPU 実装（イシュー
    /// #2637）。[`Self::stat_kthvalue`] と同型。
    fn stat_nanmean(
        &self,
        x: &Tensor<f32>,
        dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::stat_reduce as sr;
        let x = x.contiguous();
        let layout = sr::stat_layout(x.shape(), dim).map_err(BackendError::ShapeMismatch)?;
        let v = sr::nanmean_host(&x.host_slice(), &layout)?;
        Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::binning_histc`] の CPU 実装（イシュー
    /// #2638）。共有カーネル `fandhe_ai_tensor_core::binning::histc_host` を呼ぶだけで
    /// 範囲決定・添字算術は持たない（autodiff のホストフォールバックと単一情報源）。
    /// 引数・形状は `histc_check` で再検査する（fail-closed）。
    fn binning_histc(
        &self,
        x: &Tensor<f32>,
        bins: usize,
        min: f32,
        max: f32,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::binning as bn;
        // 形状検証を実体化（`contiguous`）より前に行う（巨大 broadcast view で型付きエラーより先に
        // 実体化が走らないようにする）。
        bn::histc_check(x.shape(), bins, min, max)?;
        let x = x.contiguous();
        let v = bn::histc_host(&x.host_slice(), bins, min, max)?;
        Tensor::new(v, &[bins]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::binning_bincount`] の CPU 実装（イシュー
    /// #2638）。[`Self::binning_histc`] と同型。
    fn binning_bincount(
        &self,
        input: &Tensor<i32>,
        minlength: usize,
    ) -> Result<Tensor<i32>, BackendError> {
        use fandhe_ai_tensor_core::binning as bn;
        // 形状検証を実体化より前に行う（巨大 broadcast view の先行実体化を避ける）。
        bn::bincount_check(input.shape(), false)?;
        let input = input.contiguous();
        let v = bn::bincount_host(&input.host_slice(), minlength)?;
        let n = v.len();
        Tensor::new(v, &[n]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::binning_bincount_weighted`] の CPU 実装
    /// （イシュー #2638）。[`Self::binning_histc`] と同型。
    fn binning_bincount_weighted(
        &self,
        input: &Tensor<i32>,
        weights: &Tensor<f32>,
        minlength: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        use fandhe_ai_tensor_core::binning as bn;
        // 形状検証を実体化より前に行う（巨大 broadcast view の先行実体化を避ける）。
        let n = bn::bincount_check(input.shape(), true)?;
        if n == 0 {
            // 空入力は重みの rank・長さを見ず、実体化もせず minlength 個の零を返す（PyTorch 同様）。
            let zeros = bn::bincount_zeros_f32(bn::bincount_out_len(&[], minlength)?)?;
            let len = zeros.len();
            return Tensor::new(zeros, &[len]).map_err(BackendError::ShapeMismatch);
        }
        // 重みの rank・入力との同長を実体化より前に検査する（長さ不一致の巨大 broadcast view を
        // `contiguous` で先に確保しない）。
        bn::bincount_weights_check(n, weights.shape())?;
        let input = input.contiguous();
        let weights = weights.contiguous();
        let v = bn::bincount_weighted_host(&input.host_slice(), &weights.host_slice(), minlength)?;
        let n = v.len();
        Tensor::new(v, &[n]).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::binning_searchsorted`] の CPU 実装（イシュー
    /// #2638）。[`Self::binning_histc`] と同型で、`searchsorted_layout` で再検査する。
    fn binning_searchsorted(
        &self,
        sorted_sequence: &Tensor<f32>,
        values: &Tensor<f32>,
        right: bool,
    ) -> Result<Tensor<i32>, BackendError> {
        use fandhe_ai_tensor_core::binning as bn;
        // レイアウト検証を実体化より前に行う（巨大 broadcast view の先行実体化を避ける）。
        let layout = bn::searchsorted_layout(sorted_sequence.shape(), values.shape())?;
        let seq = sorted_sequence.contiguous();
        let values = values.contiguous();
        let v = bn::searchsorted_host(&seq.host_slice(), &values.host_slice(), &layout, right)?;
        Tensor::new(v, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_fft`] の CPU 実装（イシュー
    /// #2632）。[`Self::fft_rfft`] と同型で、`fft_layout` で再検査してから
    /// 共有カーネル `fft_host` を呼ぶ。
    fn fft_fft(
        &self,
        input: &Tensor<f32>,
        n: usize,
        dim: usize,
        norm: fandhe_ai_tensor_core::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::fft_layout(input.shape(), Some(n), Some(dim))?;
        let data = fandhe_ai_tensor_core::fft::fft_host(&input.host_slice(), &layout, norm)?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_ifft`] の CPU 実装（イシュー
    /// #2632）。[`Self::fft_fft`] と同型。
    fn fft_ifft(
        &self,
        input: &Tensor<f32>,
        n: usize,
        dim: usize,
        norm: fandhe_ai_tensor_core::FftNorm,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::fft_layout(input.shape(), Some(n), Some(dim))?;
        let data = fandhe_ai_tensor_core::fft::ifft_host(&input.host_slice(), &layout, norm)?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_stft`] の CPU 実装（イシュー
    /// #2633）。`stft_layout` で再検査してから共有カーネル `stft_host` を
    /// 呼ぶだけで数式は持たない（autodiff のホストフォールバックと単一情報源）。
    fn fft_stft(
        &self,
        input: &Tensor<f32>,
        window: &Tensor<f32>,
        params: &fandhe_ai_tensor_core::fft::StftParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::stft_layout(input.shape(), params)?;
        let data = fandhe_ai_tensor_core::fft::stft_host(
            &input.host_slice(),
            &window.host_slice(),
            &layout,
        )?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::fft_istft`] の CPU 実装（イシュー
    /// #2633）。[`Self::fft_stft`] と同型で、共有カーネル `istft_host` が
    /// NOLA 検査を内包するため検査を迂回できない。
    fn fft_istft(
        &self,
        input: &Tensor<f32>,
        window: &Tensor<f32>,
        params: &fandhe_ai_tensor_core::fft::IstftParams,
    ) -> Result<Tensor<f32>, BackendError> {
        let layout = fandhe_ai_tensor_core::fft::istft_layout(input.shape(), params)?;
        let data = fandhe_ai_tensor_core::fft::istft_host(
            &input.host_slice(),
            &window.host_slice(),
            &layout,
        )?;
        Tensor::new(data, layout.out_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::var`] の CPU 実装（イシュー
    /// #1723）。`reduction::var` へそのまま委譲し、エラーは
    /// `reduce_error_to_backend_error` で `BackendError` へ写像する
    /// （`sum`／`max` と同型）。
    fn var(
        &self,
        a: &Tensor<f32>,
        dim: Option<usize>,
        correction: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        reduction::var(a, dim, correction).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::vector_norm`] の CPU 実装
    /// （イシュー #1723）。`reduction::vector_norm` へそのまま委譲する
    /// （`var` と同型）。
    fn vector_norm(
        &self,
        a: &Tensor<f32>,
        ord: VectorNormOrd,
        dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        reduction::vector_norm(a, ord, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::logsumexp`] の CPU 実装
    /// （イシュー #2147）。`reduction::logsumexp` へそのまま委譲する
    /// （`var`／`vector_norm` と同型）。
    fn logsumexp(&self, a: &Tensor<f32>, dim: Option<usize>) -> Result<Tensor<f32>, BackendError> {
        reduction::logsumexp(a, dim).map_err(reduce_error_to_backend_error)
    }

    /// [`fandhe_ai_tensor_core::BackendOps::vector_norm_p`] の CPU 実装
    /// （イシュー #2147）。`reduction::vector_norm_p` へそのまま委譲する
    /// （`var`／`vector_norm` と同型）。
    fn vector_norm_p(
        &self,
        a: &Tensor<f32>,
        p: f32,
        dim: Option<usize>,
    ) -> Result<Tensor<f32>, BackendError> {
        reduction::vector_norm_p(a, p, dim).map_err(reduce_error_to_backend_error)
    }
}

/// `linalg_*` の公開エントリ（`BackendOps` トレイトメソッド）の shape 検査。呼び出し元は `Var::inv` 等の
/// shape 検査済み経路とは限らず、rank-1 テンソル等の不正形状が `linalg.rs` 内部の `debug_assert` まで
/// 素通りして panic するのを防ぐ境界検査を担う（`.claude/rules/security.md`「本番経路の panic 禁止」）。
/// `fandhe_ai_autodiff::var::require_square` と同じ判定規律: rank ≠ 2 は `ShapeMismatch(RankMismatch)`、
/// 非正方は `InvalidArgument`（`ShapeMismatch` の `lhs`/`rhs` は 2 つの shape の不一致を表すため、
/// 単一 shape の正方性検査には合わない）。成功時は行数（= 列数）を返す。`op_name` はエラーメッセージ用の演算名。
fn require_square_2d(shape: &[usize], op_name: &str) -> Result<usize, BackendError> {
    let n = require_rank2(shape)?;
    if shape[0] != shape[1] {
        return Err(BackendError::InvalidArgument(format!(
            "{op_name}: 正方行列（[n,n]）が必要（形状 {shape:?}）"
        )));
    }
    Ok(n)
}

/// rank-2（`[m,n]`）検査のみ（正方性は要求しない。`qr`／`svd`／
/// `matrix_norm` 用）。上記 [`require_square_2d`] のドキュメント参照。
fn require_rank2(shape: &[usize]) -> Result<usize, BackendError> {
    if shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: shape.len(),
        }));
    }
    Ok(shape[0])
}

/// RNN／LSTM／GRU 系エントリ（`lstm_pointwise`／`lstm_cell_backward`／
/// `gru_pointwise`／`gru_backward`）が形状比較の前に必要とする
/// `gates * hidden`（ゲート幅）を `checked_mul` で検証する。
///
/// 本番経路 panic 禁止（AGENTS.md）: `4 * hidden`／`3 * hidden` を未検証で期待値へ埋め込むと、
/// `hidden` が `usize::MAX` 近傍（要素数 0 の空テンソルなら `shape[1]` を自由に取れる）のとき
/// 乗算が周回して期待幅が小さくなり、不正な `pre`／`gates_ifg` を誤って受理してしまう
/// （受理後は `rnn_cell` 側カーネルが範囲外参照する）。呼び出し元は戻り値を `require_same_shape` の
/// 期待 shape へそのまま使う。
fn checked_gate_width(gates: usize, hidden: usize) -> Result<usize, BackendError> {
    gates.checked_mul(hidden).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountMismatch {
            expected: usize::MAX,
            actual: 0,
        },
    ))
}

/// `shape` の要素積を `checked_mul` の連鎖で求め、`usize` オーバーフロー時は（debug ビルドの
/// `.iter().product()` 乗算 panic ではなく）`ShapeError::ElementCountOverflow` を返す
/// （`nll_loss`／`nll_loss_backward` の `NllLayout` 構築・`numel` 算出で、利用者が渡す任意の `input_shape` に使う）。
fn checked_shape_product(shape: &[usize]) -> Result<usize, BackendError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ))
}

/// `checked_shape_product` で求めた要素数積が、`f32` 換算のバイトサイズとして `Vec` へ確保可能な上限
/// （`isize::MAX`）を超えないことも検査する（`fandhe_ai_tensor_core::tensor::checked_numel_for::<f32>` と
/// 同じ理由。`pub(crate)` のためここでは同型を独立複製する）。
/// `nll_loss_backward` は利用者が渡す任意の `input_shape` から `numel` を導出して `vec![0.0f32; numel]` を
/// 確保するため、積算が成功しても巨大な `numel`（例: `[usize::MAX]`）では capacity overflow で panic しうる。
/// 積算のオーバーフローと確保可能サイズの超過を同一箇所で検査し、検証済みの `numel` を返す。
fn checked_alloc_numel_f32(shape: &[usize]) -> Result<usize, BackendError> {
    let numel = checked_shape_product(shape)?;
    let bytes =
        numel
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow,
            ))?;
    if bytes > isize::MAX as usize {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountOverflow,
        ));
    }
    Ok(numel)
}

/// Fractional max pooling の CPU 実装本体（2d・3d 共通。イシュー #3826）。
/// 窓表の `in_shape` と入力 shape の一致を `contiguous()` より前に検査する
/// （巨大 broadcast view の実体化で容量 overflow の panic を起こさないため。#3823 の教訓）。
fn fractional_max_pool_cpu<const R: usize>(
    input: &Tensor<f32>,
    windows: &fandhe_ai_tensor_core::fractional_max_pool::FractionalMaxPoolWindows<R>,
) -> Result<(Tensor<f32>, Tensor<i32>), BackendError> {
    use fandhe_ai_tensor_core::fractional_max_pool as fmp;
    let in_shape = windows.in_shape();
    if input.shape() != in_shape.as_slice() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: input.shape().to_vec(),
            rhs: in_shape,
        }));
    }
    let input = input.contiguous();
    let (v, i) = fmp::fractional_max_pool_host(&input.host_slice(), windows)
        .map_err(BackendError::ShapeMismatch)?;
    let out_shape = windows.out_shape();
    Ok((
        Tensor::new(v, &out_shape).map_err(BackendError::ShapeMismatch)?,
        Tensor::new(i, &out_shape).map_err(BackendError::ShapeMismatch)?,
    ))
}

#[cfg(test)]
mod checked_alloc_numel_f32_tests {
    use super::*;

    /// `checked_shape_product` 自身は `usize` オーバーフローしない（`usize::MAX` は単一次元なら積算 1 回で
    /// 収まる）が、`f32` 換算バイトサイズが `isize::MAX` を超えて確保不可能な shape を拒否することを確認する。
    #[test]
    fn rejects_single_dim_usize_max() {
        let err = checked_alloc_numel_f32(&[usize::MAX]).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    /// 境界値: `numel * size_of::<f32>() == isize::MAX + 1` ちょうど
    /// （`isize::MAX` を 1 バイトだけ超える）でも拒否することを確認
    /// する（2 GiB 級の確保を伴う「受理側」境界のテストは意図的に
    /// 避け、拒否側のみを固定する）。
    #[test]
    fn rejects_bytes_just_above_isize_max() {
        let numel = (isize::MAX as usize / std::mem::size_of::<f32>()) + 2;
        let err = checked_alloc_numel_f32(&[numel]).unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }

    #[test]
    fn accepts_small_shape() {
        assert_eq!(checked_alloc_numel_f32(&[2, 3]).unwrap(), 6);
    }

    /// 公開 `BackendOps::nll_loss_backward` を `input_shape=[usize::MAX]`・`class_dim=0`・スカラー
    /// `targets=0` で直接呼んでも、`vec![0.0f32; numel]` の capacity overflow panic ではなく
    /// 型付きエラーを返す（`Var::nll_loss` を経由せず本関数自身の検証だけを頼りにする経路）。
    #[test]
    fn nll_loss_backward_rejects_huge_input_shape() {
        let ops = CpuBackendOps::new();
        let targets = Tensor::<i32>::new(vec![0], &[]).unwrap();
        let err = ops
            .nll_loss_backward(&[usize::MAX], &targets, 0, 1.0)
            .unwrap_err();
        assert!(matches!(
            err,
            BackendError::ShapeMismatch(ShapeError::ElementCountOverflow)
        ));
    }
}

impl CpuBackendOps {
    /// [`BackendOps::run_fused`] の RMSNorm 一致経路（イシュー #607）。
    /// `match_rmsnorm_plan` が一致した後の dtype／leaf 数／leaf shape の
    /// 起動前 fail-closed 検証（`backend-cuda::ops::CudaBackendOps::
    /// run_fused_rmsnorm` と同じ検査順序）と、
    /// [`rmsnorm::run_rmsnorm_f32_raw`]（`inv_n = 1.0`・`eps = 0.0`・
    /// `w = None`）への委譲を行う。
    fn run_fused_rmsnorm(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        hidden: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "CpuBackendOps::run_fused: unsupported dtype {:?} (canonical RMSNorm fusion \
                 kernel supports F32 only)",
                plan.dtype()
            )));
        }
        let [x] = leaves else {
            return Err(BackendError::Unsupported(format!(
                "CpuBackendOps::run_fused: canonical RMSNorm プランは leaf 1 個を要求するが \
                 {} 個が渡された",
                leaves.len()
            )));
        };
        if x.shape() != plan.output_shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: plan.output_shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("run_fused: rmsnorm input not contiguous"))?;

        let out = rmsnorm::run_rmsnorm_f32_raw(x_slice, None, 0.0, 1.0, 1, hidden)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }

    /// [`BackendOps::run_fused`] の softmax 一致経路（イシュー #607）。
    /// `run_fused_rmsnorm` と同じ起動前 fail-closed 検証パターンを踏襲し、
    /// [`softmax::run_softmax_f32`] を直接呼ぶ。
    fn run_fused_softmax(
        &self,
        plan: &FusionPlan,
        leaves: &[&Tensor<f32>],
        rows: usize,
        cols: usize,
    ) -> Result<Tensor<f32>, BackendError> {
        if plan.dtype() != DType::F32 {
            return Err(BackendError::Unsupported(format!(
                "CpuBackendOps::run_fused: unsupported dtype {:?} (canonical softmax fusion \
                 kernel supports F32 only)",
                plan.dtype()
            )));
        }
        let [x] = leaves else {
            return Err(BackendError::Unsupported(format!(
                "CpuBackendOps::run_fused: canonical softmax プランは leaf 1 個を要求するが \
                 {} 個が渡された",
                leaves.len()
            )));
        };
        if x.shape() != plan.output_shape() {
            return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                lhs: plan.output_shape().to_vec(),
                rhs: x.shape().to_vec(),
            }));
        }

        let x_owned = x.contiguous();
        let x_slice = x_owned
            .as_slice()
            .ok_or_else(|| gemm_contiguity_fail_safe("run_fused: softmax input not contiguous"))?;

        let out = softmax::run_softmax_f32(x_slice, rows, cols)
            .map_err(|e| BackendError::KernelLaunchFailed(e.to_string()))?;
        Tensor::new(out, plan.output_shape()).map_err(BackendError::ShapeMismatch)
    }
}

/// [`LinalgError`] を `BackendError::InvalidArgument` へ写像する
/// （`reduce_error_to_backend_error` と同じ「専用 variant を設けず既存
/// `InvalidArgument` に寄せる」方針。`BackendOps::linalg_*` doc の
/// 契約「特異／非正定値／非収束は `InvalidArgument`」に対応する）。
fn linalg_error_to_backend_error(err: LinalgError) -> BackendError {
    BackendError::InvalidArgument(err.to_string())
}

/// `reduction::ReduceError`（`Shape`／`EmptyReduction`／`InsufficientDegreesOfFreedom`／
/// `UnsupportedOrd`／`InvalidOrder` の 5 variant）を `BackendError` へ写像する。
///
/// `EmptyReduction` の写像は `op` フィールドで分岐する:
/// - `op == "var"`・`"norm"`・`"logsumexp"`・`"norm_p"`（`reduction::var`／`vector_norm`／`logsumexp`／
///   `vector_norm_p` が返す `op` 文字列と 1 対 1）は、対応する `BackendOps` メソッドの doc「エラー契約」
///   （空縮約は `BackendError::InvalidArgument`）に従い `InvalidArgument` へ写像する。
/// - それ以外（`"max"`。`BackendOps::max` 経由）は shape 由来ではない実行時失敗として `KernelLaunchFailed`
///   に寄せる（`BackendError` に reduction 専用 variant は設けない。既存の `max` の契約を変えない）。
///   `"mean"` は本関数を経由しない（`reduction::mean` を呼ぶ経路は本クレートに存在しない）。
///
/// `InsufficientDegreesOfFreedom`／`UnsupportedOrd`／`InvalidOrder` は呼び出し元の
/// `BackendOps::var`／`vector_norm`／`vector_norm_p` doc「エラー契約」どおり `InvalidArgument`
/// （`linalg_error_to_backend_error` と同じ「引数の組み合わせが不正」分類）に寄せる。
pub(crate) fn reduce_error_to_backend_error(err: reduction::ReduceError) -> BackendError {
    match err {
        reduction::ReduceError::Shape(shape_err) => BackendError::ShapeMismatch(shape_err),
        reduction::ReduceError::EmptyReduction {
            op: op @ ("var" | "norm" | "logsumexp" | "norm_p"),
        } => BackendError::InvalidArgument(format!("empty reduction for op \"{op}\"")),
        reduction::ReduceError::EmptyReduction { op } => {
            BackendError::KernelLaunchFailed(format!("empty reduction for op \"{op}\""))
        }
        reduction::ReduceError::InsufficientDegreesOfFreedom { n, correction } => {
            BackendError::InvalidArgument(format!(
                "var: insufficient degrees of freedom (n={n}, correction={correction})"
            ))
        }
        reduction::ReduceError::UnsupportedOrd(desc) => BackendError::InvalidArgument(format!(
            "vector_norm: unsupported VectorNormOrd variant ({desc})"
        )),
        reduction::ReduceError::InvalidOrder(p) => BackendError::InvalidArgument(format!(
            "vector_norm_p: p must be finite and positive, got {p}"
        )),
    }
}

/// [`GEMM_HOST_REPACK_COUNT`]（クレート境界外の統合テストから見えない
/// `pub(crate)` カウンタ）が「dense 転置 view では増加しない・一般
/// stride／TT では増加する」ことを検証するクレート内テスト（イシュー
/// #1213）。数値一致自体は統合テスト `tests/gemm_transposed_parity.rs`
/// が担当し、本テストはフォールバック経路の健全性（NT/TN 判定が実際に
/// 効いていること）のみを確認する。
#[cfg(test)]
mod repack_count_tests {
    use super::*;

    fn reset_counter() {
        GEMM_HOST_REPACK_COUNT.with(|c| c.set(0));
    }

    fn counter() -> u64 {
        GEMM_HOST_REPACK_COUNT.with(|c| c.get())
    }

    #[test]
    fn gemm_dense_transposed_view_does_not_increment_repack_counter() {
        reset_counter();
        let ops = CpuBackendOps::new();
        let g = Tensor::new(vec![1.0f32; 4 * 3], &[4, 3]).unwrap();
        let w = Tensor::new(vec![1.0f32; 5 * 3], &[5, 3]).unwrap();
        let w_t = w.transpose_2d().unwrap();
        let before = counter();
        ops.gemm(&g, &w_t).unwrap();
        assert_eq!(
            counter(),
            before,
            "dense な転置 view（NT）は contiguous() フォールバックを通らないはず"
        );
    }

    /// `gemm_fp32_strict_into`（#1212 の staging 直接書き込み）でも
    /// `LinearResident` の d_weight が渡す転置 lhs（TN）を再パックせず
    /// `gemm` と bit 同一の結果を書くこと。
    #[test]
    fn gemm_fp32_strict_into_transposed_lhs_shares_tn_entry() {
        use fandhe_ai_tensor_core::MemoryOps;
        reset_counter();
        let ops = CpuBackendOps::new();
        let mem = crate::memory::CpuMemory::new();
        let (m, k, n) = (4usize, 6usize, 5usize);
        let x = Tensor::new((0..k * m).map(|i| i as f32 * 0.5 - 3.0).collect(), &[k, m]).unwrap();
        let g = Tensor::new((0..k * n).map(|i| (i % 7) as f32 - 2.0).collect(), &[k, n]).unwrap();
        let x_t = x.transpose_2d().unwrap();
        let expected = ops.gemm(&x_t, &g).unwrap();
        let seed = Tensor::new(vec![0.0f32; 2 + m * n], &[2 + m * n]).unwrap();
        let mut staging = mem.upload(&seed).unwrap();
        let before = counter();
        ops.gemm_fp32_strict_into(&x_t, &g, &mut staging, 2)
            .unwrap();
        assert_eq!(
            counter(),
            before,
            "dense な転置 lhs（TN）は再パックを通らないはず"
        );
        let host = mem.download(&staging).unwrap().contiguous();
        assert_eq!(&host.as_slice().unwrap()[2..], expected.as_slice().unwrap());
    }

    #[test]
    fn gemm_narrow_then_transpose_increments_repack_counter() {
        reset_counter();
        let ops = CpuBackendOps::new();
        let g = Tensor::new(vec![1.0f32; 4 * 3], &[4, 3]).unwrap();
        // narrow は先頭次元（行）ではなく末尾次元（列）に対して行う必要
        // がある: 行方向の narrow は offset のみでストライドは
        // row_major_strides のまま変わらず、transpose 後も dense 転置
        // 判定に合致してしまう（実際に正しく NT 経路を通せるため誤りでは
        // ないが、本テストが検証したい「一般 stride で判定に落ちる」
        // ケースにならない）。列方向の narrow は行ストライド（= 元の
        // 列数）が narrow 後の列数より大きくなるため、真に一般 stride
        // （`ld != rows`）になる。
        let w0 = Tensor::new(vec![1.0f32; 5 * 7], &[5, 7]).unwrap();
        let w_narrowed = w0.narrow(1, 1, 3).unwrap();
        let w_t = w_narrowed.transpose_2d().unwrap();
        let before = counter();
        ops.gemm(&g, &w_t).unwrap();
        assert_eq!(
            counter(),
            before + 1,
            "narrow 後の転置（一般 stride）は contiguous() フォールバックを通るはず"
        );
    }

    #[test]
    fn gemm_both_transposed_increments_repack_counter_twice() {
        reset_counter();
        let ops = CpuBackendOps::new();
        let orig_a = Tensor::new(vec![1.0f32; 3 * 4], &[3, 4]).unwrap();
        let a_t = orig_a.transpose_2d().unwrap();
        let orig_b = Tensor::new(vec![1.0f32; 5 * 3], &[5, 3]).unwrap();
        let b_t = orig_b.transpose_2d().unwrap();
        let before = counter();
        ops.gemm(&a_t, &b_t).unwrap();
        assert_eq!(
            counter(),
            before + 2,
            "両方転置（TT）は両オペランドとも contiguous() フォールバックを通るはず"
        );
    }

    /// 本番 NN（転置なし）経路では `GEMM_HOST_REPACK_COUNT` が増えない
    /// ことを固定する回帰（イシュー #1299・設計 §3.A「本番 NN 経路で
    /// contiguous コピーは発生していない」の確認。`docs/cpu-matmul-
    /// fixed-cost-design.md` §3.A は変更なしと結論づけたため、この
    /// 結論をテストで固定し将来の意図しない後退を検知する）。
    #[test]
    fn gemm_nn_does_not_increment_repack_counter() {
        reset_counter();
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32; 4 * 3], &[4, 3]).unwrap();
        let b = Tensor::new(vec![1.0f32; 3 * 5], &[3, 5]).unwrap();
        let before = counter();
        ops.gemm(&a, &b).unwrap();
        assert_eq!(
            counter(),
            before,
            "本番 NN 経路（両オペランドとも転置なし・contiguous）は \
             contiguous() フォールバックを通らないはず"
        );
    }
}

/// [`zeroed_output`]／[`zeroed_output_with_threshold`]（イシュー #1299）
/// の意味論を固定するクレート内テスト。実際の bit 完全一致回帰は
/// `tests/gemm_output_alloc_bit_exact.rs`（統合テスト）が担当し、本
/// モジュールはヘルパー自体の契約（長さ・全要素ゼロ・両分岐・境界値）
/// のみを検証する。
#[cfg(test)]
mod zeroed_output_tests {
    use super::*;

    fn assert_all_zero_bits(v: &[f32], len: usize) {
        assert_eq!(v.len(), len);
        assert!(
            v.iter().all(|x| x.to_bits() == 0),
            "全要素が bit 表現で 0.0f32（符号なしゼロ）であるはず"
        );
    }

    #[test]
    fn below_threshold_uses_sequential_path() {
        let len = 1024;
        let out = zeroed_output_with_threshold(len, 2048);
        assert_all_zero_bits(&out, len);
    }

    #[test]
    fn at_threshold_uses_parallel_path() {
        // len == min_elems ちょうど: 「以上」分岐（並列経路）に入る境界。
        let min_elems = 4096;
        let out = zeroed_output_with_threshold(min_elems, min_elems);
        assert_all_zero_bits(&out, min_elems);
    }

    #[test]
    fn above_threshold_uses_parallel_path() {
        let min_elems = 4096;
        let len = min_elems + 1;
        let out = zeroed_output_with_threshold(len, min_elems);
        assert_all_zero_bits(&out, len);
    }

    /// 出力バイトサイズが `isize::MAX` を超える空入力（`[M, 0] @ [0, 1]`）は
    /// 確保前に `ShapeMismatch` で拒否し、`Vec` の capacity overflow で panic
    /// しない（`gemm`・`gemm_device` 共通。本番経路 panic 禁止規約）。
    #[test]
    fn gemm_and_gemm_device_reject_huge_output_bytes_without_panic() {
        use fandhe_ai_tensor_core::BackendOps;
        let huge_m = isize::MAX as usize / 4 + 1;
        let a = Tensor::<f32>::new(Vec::new(), &[huge_m, 0]).unwrap();
        let b = Tensor::<f32>::new(Vec::new(), &[0, 1]).unwrap();
        let ops = CpuBackendOps::new();

        let e = ops.gemm(&a, &b).unwrap_err();
        assert!(matches!(e, BackendError::ShapeMismatch(_)), "{e:?}");

        let ad = ops.upload(&a).unwrap();
        let bd = ops.upload(&b).unwrap();
        let e = ops.gemm_device(&ad, &bd).unwrap_err();
        assert!(matches!(e, BackendError::ShapeMismatch(_)), "{e:?}");
    }

    #[test]
    fn zero_length_both_branches() {
        assert_all_zero_bits(&zeroed_output_with_threshold(0, 0), 0);
        assert_all_zero_bits(&zeroed_output_with_threshold(0, 1), 0);
    }

    #[test]
    fn default_wrapper_matches_production_threshold() {
        // 本番既定しきい値は `usize::MAX`（並列分岐は常に無効。独立の再計測 `docs/perf/
        // cpu-gemm-candle-gate-remeasurement.md` §20.7 で verdict=REJECT が確定）。
        // したがって `zeroed_output` は現実的なサイズでは常に「未満」分岐（逐次経路）へ入る。
        // 並列分岐自体は `above_threshold_uses_parallel_path`／`at_threshold_uses_parallel_path` が
        // 明示的な小さいしきい値を渡して別途カバーする。
        let len = 1usize << 24; // 16M 要素（64 MiB）でも usize::MAX 未満。
        assert_all_zero_bits(&zeroed_output(len), len);
    }

    /// 本番既定しきい値が無効化状態（`usize::MAX`）であることを固定する回帰。
    /// `docs/perf/cpu-gemm-candle-gate-remeasurement.md` §20.7 の独立再計測で verdict=REJECT と確定している。
    #[test]
    fn default_threshold_is_disabled_confirmed_by_independent_remeasurement() {
        assert_eq!(
            GEMM_OUTPUT_PARALLEL_ZERO_MIN_ELEMS,
            usize::MAX,
            "#1481 の独立再計測（§20.7）は事前登録した規則 1〜5 を \
             計測後の緩和なしで機械適用した結果 verdict=REJECT と確定した \
             （規則 2: DGX N=2048 alloc_c が 2.1199 倍に増加／規則 3: \
             対照セル 8 中 3 超過／規則 4: M4 Max N=512 が 0.9060 < \
             0.9524）ため本番既定は並列分岐を無効化した状態であるはず。 \
             同一の事前登録規則を機械適用する将来の再計測で ADOPT へ \
             転じた場合のみ本テストの期待値を更新すること"
        );
    }

    /// 並列ゼロ書き込み分岐（本番既定では `usize::MAX` により到達不能。明示的にしきい値 0 を渡して強制する）を
    /// 実際の GEMM カーネルへ通した結果が、逐次ゼロ確保（`vec![0.0f32; ..]`）経由の結果と bit 完全一致することを
    /// 確認する（統合テスト `tests/gemm_output_alloc_bit_exact.rs` は小さい形状が中心で並列分岐を実走できないため、
    /// クレート内テストで並列分岐自体の正しさを固定する）。
    #[test]
    fn parallel_branch_output_matches_sequential_branch_through_kernel() {
        let (m, k, n) = (37usize, 65usize, 33usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 * 0.5 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 11) as f32 * 0.25 - 1.0).collect();

        // 並列分岐を強制（min_elems=0 は「常に以上」を意味する）。
        let mut parallel_out = zeroed_output_with_threshold(m * n, 0);
        gemm_blis_parallel(&a, &b, &mut parallel_out, m, n, k)
            .expect("gemm_blis_parallel must succeed (parallel branch)");

        // 逐次分岐を強制（min_elems=usize::MAX は「常に未満」を意味する）。
        let mut sequential_out = zeroed_output_with_threshold(m * n, usize::MAX);
        gemm_blis_parallel(&a, &b, &mut sequential_out, m, n, k)
            .expect("gemm_blis_parallel must succeed (sequential branch)");

        let parallel_bits: Vec<u32> = parallel_out.iter().map(|x| x.to_bits()).collect();
        let sequential_bits: Vec<u32> = sequential_out.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            parallel_bits, sequential_bits,
            "並列ゼロ書き込み分岐を通した GEMM 結果は逐次ゼロ確保分岐と \
             bit 完全一致するはず（カーネル入口で C が全要素ゼロである \
             限りゼロ書き込みの並列度は出力に影響しない契約。設計 §4）"
        );
    }
}

/// `CpuBackendOps::with_host_view` が `shared_cpu_memory()` へ実際に転送され、既定実装（`download` 経由の
/// コピー）ではなくコピーなし借用の実装（`CpuMemory::with_host_view`）へ到達することを検証する。
#[cfg(test)]
mod with_host_view_forwarding_tests {
    use super::*;

    #[test]
    fn cpu_backend_ops_with_host_view_matches_download_bit_exact() {
        let ops = CpuBackendOps::new();
        let data = vec![1.0f32, -2.5, 3.25, f32::MIN_POSITIVE, f32::MAX];
        let tensor = Tensor::<f32>::new(data.clone(), &[5]).unwrap();
        let buf = ops.upload(&tensor).unwrap();

        let mut observed = Vec::new();
        ops.with_host_view(&buf, &mut |slice| observed = slice.to_vec())
            .unwrap();

        let downloaded = ops.download(&buf).unwrap();
        assert_eq!(
            observed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            downloaded
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "CpuBackendOps::with_host_view は download() と bit 同一のはず"
        );
    }

    /// `CpuBackendOps::download_owned`（#3672）が `CpuMemory` の Vec 移動版へ転送される
    /// （既定のコピー版へ落ちない）ことをポインタ一致で確かめる。
    #[test]
    fn cpu_backend_ops_download_owned_moves_vec_and_matches_download() {
        let ops = CpuBackendOps::new();
        let data = vec![
            1.0f32,
            -0.0,
            f32::NAN,
            f32::MIN_POSITIVE / 2.0,
            f32::MAX,
            -7.5,
        ];
        let buf = ops
            .upload(&Tensor::<f32>::new(data, &[2, 3]).unwrap())
            .unwrap();
        let copied = ops.download(&buf).unwrap();
        let mut ptr = std::ptr::null();
        ops.with_host_view(&buf, &mut |s| ptr = s.as_ptr()).unwrap();
        let owned = ops.download_owned(buf).unwrap();
        assert_eq!(owned.as_slice().unwrap().as_ptr(), ptr);
        let bits = |t: &Tensor<f32>| -> Vec<u32> {
            t.as_slice().unwrap().iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&owned), bits(&copied));
    }
}

/// [`CpuBackendOps::gemm_checksum`]（イシュー #1339）の回帰テスト。
#[cfg(test)]
mod gemm_checksum_tests {
    use super::*;

    #[test]
    fn gemm_checksum_only_matches_host_f64_sum_of_gemm_and_has_no_output() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![5.0f32, 6.0, 7.0, 8.0], &[2, 2]).unwrap();

        let reference = ops.gemm(&a, &b).unwrap();
        let expected: f64 = reference
            .as_slice()
            .unwrap()
            .iter()
            .map(|&x| x as f64)
            .sum();

        let result = ops
            .gemm_checksum(&a, &b, ChecksumReadout::ChecksumOnly)
            .unwrap();

        assert_eq!(result.checksum, expected);
        assert!(result.output.is_none());
    }

    #[test]
    fn gemm_checksum_with_output_is_bit_identical_to_gemm() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, -2.5, 3.25, 0.5, -1.0, 2.0], &[2, 3]).unwrap();
        let b = Tensor::new(vec![0.5f32, 1.5, -1.0, 2.0, 3.0, -2.0], &[3, 2]).unwrap();

        let reference = ops.gemm(&a, &b).unwrap();
        let result = ops
            .gemm_checksum(&a, &b, ChecksumReadout::WithOutput)
            .unwrap();

        let output = result.output.expect("WithOutput は output を返すはず");
        assert_eq!(
            output
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            reference
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "gemm_checksum(WithOutput).output は gemm と bit 同一のはず"
        );

        let expected: f64 = reference
            .as_slice()
            .unwrap()
            .iter()
            .map(|&x| x as f64)
            .sum();
        assert_eq!(result.checksum, expected);
    }
}

/// `BackendOps::linalg_*`（`CpuBackendOps` の公開エントリ）の shape 検査の回帰テスト。
/// `Var::inv` 等の shape 検査済み経路を経由しない直接呼び出しでも、rank-1 テンソル等の不正形状が
/// `linalg.rs` 内部の `debug_assert`（呼び出し元検査済みの内部契約）まで素通りして panic しないことを確認する。
#[cfg(test)]
mod linalg_shape_validation_tests {
    use super::*;

    #[test]
    fn linalg_inv_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        let result = ops.linalg_inv(&a);
        assert!(matches!(result, Err(BackendError::ShapeMismatch(_))));
    }

    #[test]
    fn linalg_inv_non_square_is_invalid_argument_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let result = ops.linalg_inv(&a);
        assert!(matches!(result, Err(BackendError::InvalidArgument(_))));
    }

    #[test]
    fn linalg_solve_row_count_mismatch_is_invalid_argument_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        // b の行数（3）が a の行数（2）と一致しない。
        let b = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3, 1]).unwrap();
        let result = ops.linalg_solve(&a, &b);
        assert!(matches!(result, Err(BackendError::InvalidArgument(_))));
    }

    #[test]
    fn linalg_solve_b_rank_mismatch_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![1.0f32, 2.0], &[2]).unwrap();
        let result = ops.linalg_solve(&a, &b);
        assert!(matches!(result, Err(BackendError::ShapeMismatch(_))));
    }

    #[test]
    fn linalg_det_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.linalg_det(&a),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn linalg_cholesky_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.linalg_cholesky(&a),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn linalg_qr_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.linalg_qr(&a),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn linalg_svd_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.linalg_svd(&a),
            Err(BackendError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn linalg_matrix_norm_rank1_is_shape_mismatch_not_panic() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        assert!(matches!(
            ops.linalg_matrix_norm(&a, MatrixNormOrd::Fro),
            Err(BackendError::ShapeMismatch(_))
        ));
    }
}

/// [`reduce_error_to_backend_error`] の `EmptyReduction` 写像の回帰テスト。
/// `BackendOps::var`／`vector_norm` は公開トレイト契約上、空縮約時に `InvalidArgument` を返す
/// （`crates/tensor-core/src/backend_ops.rs` 該当 doc「エラー契約」）。一方 `BackendOps::max` は
/// 空縮約時に `KernelLaunchFailed` を返す契約（`crates/backend-cpu/tests/backend_ops_integration.rs` 等）で、
/// これを変えないことを併せて確認する。
#[cfg(test)]
mod reduce_empty_reduction_error_mapping_tests {
    use super::*;

    #[test]
    fn var_empty_reduction_is_invalid_argument_not_kernel_launch_failed() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let result = ops.var(&a, None, 1);
        assert!(
            matches!(result, Err(BackendError::InvalidArgument(_))),
            "expected InvalidArgument, got {result:?}"
        );
    }

    #[test]
    fn vector_norm_empty_reduction_is_invalid_argument_not_kernel_launch_failed() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let result = ops.vector_norm(&a, VectorNormOrd::L2, None);
        assert!(
            matches!(result, Err(BackendError::InvalidArgument(_))),
            "expected InvalidArgument, got {result:?}"
        );
    }

    #[test]
    fn max_empty_reduction_still_kernel_launch_failed() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let result = ops.max(&a, None);
        assert!(
            matches!(result, Err(BackendError::KernelLaunchFailed(_))),
            "expected KernelLaunchFailed (unchanged max contract), got {result:?}"
        );
    }
}

/// [`CpuBackendOps::binary_elementwise_device`]／
/// [`CpuBackendOps::unary_elementwise_device`]（イシュー #1584）の回帰
/// テスト。ホスト版（`Self::add`／`mul`／`relu`／`exp`／`tanh`）と bit
/// 同一であること・空 shape・shape 不一致・device 不一致の fail-closed
/// を確認する。
#[cfg(test)]
mod device_resident_elementwise_tests {
    use super::*;

    fn bits(t: &Tensor<f32>) -> Vec<u32> {
        t.as_slice()
            .expect("test tensor must be contiguous")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    fn bits_buf(ops: &CpuBackendOps, buf: &DeviceBuffer<f32>) -> Vec<u32> {
        let t = ops.download(buf).unwrap();
        bits(&t)
    }

    #[test]
    fn binary_elementwise_device_add_matches_host_add_bit_exact() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, -2.5, 3.25, f32::MIN_POSITIVE], &[4]).unwrap();
        let b = Tensor::new(vec![0.5f32, 1.5, -3.25, 2.0], &[4]).unwrap();

        let a_buf = ops.upload(&a).unwrap();
        let b_buf = ops.upload(&b).unwrap();
        let out_buf = ops
            .binary_elementwise_device(BinaryElementwiseOp::Add, &a_buf, &b_buf)
            .unwrap();

        let host_out = ops.add(&a, &b).unwrap();
        assert_eq!(bits_buf(&ops, &out_buf), bits(&host_out));
    }

    #[test]
    fn binary_elementwise_device_mul_matches_host_mul_bit_exact() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, -2.5, 3.25, 2.0], &[2, 2]).unwrap();
        let b = Tensor::new(vec![0.5f32, 1.5, -3.25, 4.0], &[2, 2]).unwrap();

        let a_buf = ops.upload(&a).unwrap();
        let b_buf = ops.upload(&b).unwrap();
        let out_buf = ops
            .binary_elementwise_device(BinaryElementwiseOp::Mul, &a_buf, &b_buf)
            .unwrap();

        let host_out = ops.mul(&a, &b).unwrap();
        assert_eq!(bits_buf(&ops, &out_buf), bits(&host_out));
    }

    #[test]
    fn unary_elementwise_device_relu_matches_host_relu_bit_exact() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![-1.0f32, 0.0, 2.5, -3.25, f32::NAN], &[5]).unwrap();

        let a_buf = ops.upload(&a).unwrap();
        let out_buf = ops
            .unary_elementwise_device(UnaryElementwiseOp::Relu, &a_buf)
            .unwrap();

        let host_out = ops.relu(&a).unwrap();
        assert_eq!(bits_buf(&ops, &out_buf), bits(&host_out));
    }

    #[test]
    fn unary_elementwise_device_exp_matches_host_exp_bit_exact() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![-1.0f32, 0.0, 2.5, -3.25], &[4]).unwrap();

        let a_buf = ops.upload(&a).unwrap();
        let out_buf = ops
            .unary_elementwise_device(UnaryElementwiseOp::Exp, &a_buf)
            .unwrap();

        let host_out = ops.exp(&a).unwrap();
        assert_eq!(bits_buf(&ops, &out_buf), bits(&host_out));
    }

    #[test]
    fn unary_elementwise_device_tanh_matches_host_tanh_bit_exact() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![-1.0f32, 0.0, 2.5, -3.25], &[4]).unwrap();

        let a_buf = ops.upload(&a).unwrap();
        let out_buf = ops
            .unary_elementwise_device(UnaryElementwiseOp::Tanh, &a_buf)
            .unwrap();

        let host_out = ops.tanh(&a).unwrap();
        assert_eq!(bits_buf(&ops, &out_buf), bits(&host_out));
    }

    #[test]
    fn binary_elementwise_device_handles_empty_numel() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let b = Tensor::new(Vec::<f32>::new(), &[0]).unwrap();
        let a_buf = ops.upload(&a).unwrap();
        let b_buf = ops.upload(&b).unwrap();

        let out_buf = ops
            .binary_elementwise_device(BinaryElementwiseOp::Add, &a_buf, &b_buf)
            .unwrap();
        assert_eq!(out_buf.shape(), &[0]);
        assert_eq!(out_buf.numel(), 0);
    }

    #[test]
    fn binary_elementwise_device_rejects_shape_mismatch() {
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0], &[2]).unwrap();
        let b = Tensor::new(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
        let a_buf = ops.upload(&a).unwrap();
        let b_buf = ops.upload(&b).unwrap();

        let result = ops.binary_elementwise_device(BinaryElementwiseOp::Add, &a_buf, &b_buf);
        assert!(matches!(result, Err(BackendError::ShapeMismatch(_))));
    }

    #[test]
    fn binary_elementwise_device_rejects_device_mismatch() {
        // `Device::Cuda(0)` を名乗る CPU 由来ではないバッファを渡すと
        // `downcast_handle` 前の device 検査で拒否される（`CudaBufferHandle`
        // を構築せずとも `DeviceBuffer::device()` の値だけで判定される
        // ため、CPU クレート内で到達可能な検査）。
        let ops = CpuBackendOps::new();
        let a = Tensor::new(vec![1.0f32, 2.0], &[2]).unwrap();
        let a_buf = ops.upload(&a).unwrap();
        let mismatched = DeviceBuffer::new(Device::Cuda(0), vec![2], Box::new(NotCpuHandle));

        let result = ops.binary_elementwise_device(BinaryElementwiseOp::Add, &a_buf, &mismatched);
        assert!(matches!(result, Err(BackendError::DeviceMismatch)));
    }

    /// [`binary_elementwise_device_rejects_device_mismatch`] 専用のダミー
    /// ハンドル（`CpuBufferHandle` 以外の任意型であればよい。値自体は
    /// 使われない）。
    #[derive(Debug)]
    struct NotCpuHandle;

    impl fandhe_ai_tensor_core::buffer::BufferHandle for NotCpuHandle {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }
}

/// `sgd_step_device` 用: ハンドル実体の長さが shape 要素数と一致するかを
/// 書き込み前に検証する（REQ-8・OWASP A03。zip は短い側へ黙って切り詰め
/// るため、この検証が部分更新を構造的に防ぐ）。
fn check_sgd_handle_len(actual: usize, expected: usize) -> Result<(), BackendError> {
    if actual != expected {
        return Err(BackendError::ShapeMismatch(
            ShapeError::ElementCountMismatch { expected, actual },
        ));
    }
    Ok(())
}

/// `sgd_step_device` の算術本体（イシュー #3193）。`CpuBackendOps::
/// sgd_step_device` から、検証済みスライスだけを受けて呼ばれる。
///
/// bit 同一性の不変条件（#3193 以前の添字ループと出力が bit 一致）:
/// - `p - lr * g` は 2 演算のまま（`mul_add` にしない）
/// - weight_decay・momentum の判定式は `!= 0.0` のまま（-0.0・NaN の扱い）
/// - momentum 経路の式順序は weight_decay → velocity 更新 → nesterov
///
/// 長さ不一致は fail-closed で `Err`（呼び出し元の検証と二重化。コストは
/// ループ外の比較のみ）。
pub(crate) fn sgd_step_slices(
    param: &mut [f32],
    grad: &[f32],
    velocity: Option<&mut [f32]>,
    config: &SgdStepConfig,
) -> Result<(), BackendError> {
    let n = param.len();
    check_sgd_handle_len(grad.len(), n)?;
    let wd = config.weight_decay;
    let lr = config.lr;
    match velocity {
        None => {
            for (p, &g0) in param.iter_mut().zip(grad) {
                let mut g = g0;
                if wd != 0.0 {
                    g = wd.mul_add(*p, g);
                }
                *p -= lr * g;
            }
        }
        Some(velocity) => {
            check_sgd_handle_len(velocity.len(), n)?;
            let momentum = config.momentum;
            let one_minus_damp = 1.0 - config.dampening;
            for ((p, &g0), v) in param.iter_mut().zip(grad).zip(velocity.iter_mut()) {
                let mut g = g0;
                if wd != 0.0 {
                    g = wd.mul_add(*p, g);
                }
                let b = if config.is_first_step {
                    g
                } else {
                    momentum.mul_add(*v, one_minus_damp * g)
                };
                *v = b;
                g = if config.nesterov {
                    momentum.mul_add(b, g)
                } else {
                    b
                };
                *p -= lr * g;
            }
        }
    }
    Ok(())
}

fn sgd_step_impl(
    param: &mut DeviceBuffer<f32>,
    grad: &DeviceBuffer<f32>,
    velocity: Option<&mut DeviceBuffer<f32>>,
    config: &SgdStepConfig,
    segments: Option<&[SgdStepSegment]>,
) -> Result<(), BackendError> {
    if param.device() != Device::Cpu || grad.device() != Device::Cpu {
        return Err(BackendError::DeviceMismatch);
    }
    if param.shape() != grad.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: grad.shape().to_vec(),
        }));
    }
    let numel = param.numel();
    let grad_handle = grad
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    check_sgd_handle_len(grad_handle.data().len(), numel)?;

    let use_momentum = config.momentum != 0.0;
    let velocity_handle = match velocity {
        Some(v) => {
            if v.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            if v.shape() != param.shape() {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: param.shape().to_vec(),
                    rhs: v.shape().to_vec(),
                }));
            }
            let h = v
                .downcast_handle_mut::<CpuBufferHandle>()
                .ok_or(BackendError::DeviceMismatch)?;
            check_sgd_handle_len(h.data().len(), numel)?;
            Some(h)
        }
        None => {
            if use_momentum {
                return Err(BackendError::Unsupported(
                    "sgd_step_device: momentum enabled but no velocity buffer provided".into(),
                ));
            }
            None
        }
    };
    let param_handle = param
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    check_sgd_handle_len(param_handle.data().len(), numel)?;

    // momentum 無効時は velocity を検証だけして触らない（従前挙動）。
    let velocity_slice = if use_momentum {
        velocity_handle.map(|h| &mut h.data_mut()[..numel])
    } else {
        None
    };
    sgd_step_segments(
        &mut param_handle.data_mut()[..numel],
        &grad_handle.data()[..numel],
        velocity_slice,
        config,
        segments,
    )
}

fn adam_step_impl(
    param: &mut DeviceBuffer<f32>,
    grad: &DeviceBuffer<f32>,
    m: &mut DeviceBuffer<f32>,
    v: &mut DeviceBuffer<f32>,
    config: &AdamStepConfig,
    segments: Option<&[AdamStepSegment]>,
) -> Result<(), BackendError> {
    if param.device() != Device::Cpu
        || grad.device() != Device::Cpu
        || m.device() != Device::Cpu
        || v.device() != Device::Cpu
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
    let grad_handle = grad
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let m_handle = m
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let v_handle = v
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let param_handle = param
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;

    // `#[non_exhaustive]` の `AdamStepKind` は将来 variant が増えうる
    // ため、未知の variant は fail-closed に拒否する（`.claude/rules/
    // security.md` A08）。ループ本体ではなくここで 1 回だけ検査する
    // ことで、未知 variant 検出時に `param`／`m`／`v` が部分的に
    // 更新された状態のまま `Err` を返すことを構造的に防ぐ（他の
    // 早期 return〈shape／device 不一致〉と同じ「どの要素も更新前」
    // 契約を維持する）。
    match config.kind {
        AdamStepKind::Coupled | AdamStepKind::Decoupled => {}
        _ => {
            return Err(BackendError::Unsupported(
                "adam_step_device: unknown AdamStepKind variant".into(),
            ));
        }
    }

    let grad_data = grad_handle.data();
    let m_data = m_handle.data_mut();
    let v_data = v_handle.data_mut();
    let param_data = param_handle.data_mut();
    adam_step_segments(param_data, grad_data, m_data, v_data, config, segments)
}

fn rmsprop_step_impl(
    param: &mut DeviceBuffer<f32>,
    grad: &DeviceBuffer<f32>,
    square_avg: &mut DeviceBuffer<f32>,
    optional: RmsPropOptionalBuffers<'_>,
    config: &RmsPropStepConfig,
    segments: Option<&[RmsPropStepSegment]>,
) -> Result<(), BackendError> {
    let RmsPropOptionalBuffers {
        grad_avg,
        momentum_buf,
    } = optional;
    if param.device() != Device::Cpu
        || grad.device() != Device::Cpu
        || square_avg.device() != Device::Cpu
    {
        return Err(BackendError::DeviceMismatch);
    }
    if param.shape() != grad.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: grad.shape().to_vec(),
        }));
    }
    if param.shape() != square_avg.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: square_avg.shape().to_vec(),
        }));
    }

    // `centered`／`momentum > 0.0` の場合に必須となる optional
    // バッファの検査（どの要素も書き込む前に行う。`.claude/rules/
    // security.md` A08「書き込み前にのみ拒否する」契約）。
    if config.centered && grad_avg.is_none() {
        return Err(BackendError::Unsupported(
            "rmsprop_step_device: centered enabled but no grad_avg buffer provided".into(),
        ));
    }
    let use_momentum = config.momentum > 0.0;
    if use_momentum && momentum_buf.is_none() {
        return Err(BackendError::Unsupported(
            "rmsprop_step_device: momentum enabled but no momentum_buf buffer provided".into(),
        ));
    }

    let grad_avg_handle = match grad_avg {
        Some(ga) => {
            if ga.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            if ga.shape() != param.shape() {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: param.shape().to_vec(),
                    rhs: ga.shape().to_vec(),
                }));
            }
            Some(
                ga.downcast_handle_mut::<CpuBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)?,
            )
        }
        None => None,
    };
    let momentum_handle = match momentum_buf {
        Some(mb) => {
            if mb.device() != Device::Cpu {
                return Err(BackendError::DeviceMismatch);
            }
            if mb.shape() != param.shape() {
                return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
                    lhs: param.shape().to_vec(),
                    rhs: mb.shape().to_vec(),
                }));
            }
            Some(
                mb.downcast_handle_mut::<CpuBufferHandle>()
                    .ok_or(BackendError::DeviceMismatch)?,
            )
        }
        None => None,
    };

    let grad_handle = grad
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let square_avg_handle = square_avg
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let param_handle = param
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;

    let grad_data = grad_handle.data();
    let square_avg_data = square_avg_handle.data_mut();
    let param_data = param_handle.data_mut();
    let grad_avg_data: Option<&mut [f32]> = grad_avg_handle.map(|h| h.data_mut());
    let momentum_data: Option<&mut [f32]> = momentum_handle.map(|h| h.data_mut());
    rmsprop_step_segments(
        param_data,
        grad_data,
        square_avg_data,
        grad_avg_data,
        momentum_data,
        config,
        segments,
    )
}

fn adagrad_step_impl(
    param: &mut DeviceBuffer<f32>,
    grad: &DeviceBuffer<f32>,
    state_sum: &mut DeviceBuffer<f32>,
    config: &AdagradStepConfig,
    segments: Option<&[AdagradStepSegment]>,
) -> Result<(), BackendError> {
    if param.device() != Device::Cpu
        || grad.device() != Device::Cpu
        || state_sum.device() != Device::Cpu
    {
        return Err(BackendError::DeviceMismatch);
    }
    if param.shape() != grad.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: grad.shape().to_vec(),
        }));
    }
    if param.shape() != state_sum.shape() {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: param.shape().to_vec(),
            rhs: state_sum.shape().to_vec(),
        }));
    }
    let grad_handle = grad
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let state_sum_handle = state_sum
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let param_handle = param
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;

    let grad_data = grad_handle.data();
    let state_sum_data = state_sum_handle.data_mut();
    let param_data = param_handle.data_mut();
    adagrad_step_segments(param_data, grad_data, state_sum_data, config, segments)
}

fn lamb_step_impl(
    param: &mut DeviceBuffer<f32>,
    grad: &DeviceBuffer<f32>,
    moments: LambMoments<'_>,
    segment_numels: &[usize],
    config: &LambStepConfig,
    layer_overrides: Option<&[LambStepSegment]>,
) -> Result<(), BackendError> {
    let LambMoments { m, v } = moments;
    if param.device() != Device::Cpu
        || grad.device() != Device::Cpu
        || m.device() != Device::Cpu
        || v.device() != Device::Cpu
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

    let grad_handle = grad
        .downcast_handle::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let m_handle = m
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let v_handle = v
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;
    let param_handle = param
        .downcast_handle_mut::<CpuBufferHandle>()
        .ok_or(BackendError::DeviceMismatch)?;

    let total: usize = {
        let mut acc: usize = 0;
        for &n in segment_numels {
            acc = acc.checked_add(n).ok_or_else(|| {
                BackendError::InvalidArgument(
                    "lamb_step_device: segment_numels sum overflowed usize".into(),
                )
            })?;
        }
        acc
    };
    let grad_data = grad_handle.data();
    let m_data = m_handle.data_mut();
    let v_data = v_handle.data_mut();
    let param_data = param_handle.data_mut();
    if total != param_data.len() {
        return Err(BackendError::InvalidArgument(format!(
            "lamb_step_device: segment_numels sum ({total}) does not match param numel ({})",
            param_data.len()
        )));
    }

    if let Some(o) = layer_overrides
        && o.len() != segment_numels.len()
    {
        return Err(BackendError::InvalidArgument(
            "lamb_step_device_grouped: segments and layer numels differ in length".into(),
        ));
    }

    // 計算フェーズ（状態変更なし）: segment ごとに新しい m/v/t と
    // trust ratio を scratch へ積む。
    let mut new_m: Vec<f32> = Vec::with_capacity(param_data.len());
    let mut new_v: Vec<f32> = Vec::with_capacity(param_data.len());
    let mut t: Vec<f32> = Vec::with_capacity(param_data.len());
    let mut trust_ratios: Vec<f32> = Vec::with_capacity(segment_numels.len());

    let mut offset = 0usize;
    for (layer_idx, &seg_len) in segment_numels.iter().enumerate() {
        // 層ごとの lr／step_size／weight_decay（grouped 経路のみ上書き。
        // スカラー経路は `config` そのまま）。
        let seg_cfg = match layer_overrides {
            Some(o) => LambStepConfig {
                lr: o[layer_idx].lr,
                step_size: o[layer_idx].step_size,
                weight_decay: o[layer_idx].weight_decay,
                ..*config
            },
            None => *config,
        };
        let mut norm_x_sq: f64 = 0.0;
        let mut norm_t_sq: f64 = 0.0;
        for j in offset..offset + seg_len {
            let g = grad_data[j];
            let prev_m = m_data[j];
            let prev_v = v_data[j];
            let m_new = f32::mul_add(seg_cfg.beta1, prev_m, (1.0 - seg_cfg.beta1) * g);
            let v_new = f32::mul_add(seg_cfg.beta2, prev_v, (1.0 - seg_cfg.beta2) * g * g);
            if !m_new.is_finite() || !v_new.is_finite() {
                return Err(BackendError::InvalidArgument(format!(
                    "lamb_step_device: non-finite second moment estimate (m={m_new}, \
                     v={v_new}) at element {j}; refusing to commit state"
                )));
            }
            new_m.push(m_new);
            new_v.push(v_new);

            let denom = v_new.sqrt() / seg_cfg.bias_correction2_sqrt + seg_cfg.eps;
            let s = seg_cfg.step_size * m_new / denom;
            let x = param_data[j];
            let ti = if seg_cfg.weight_decay == 0.0 {
                s
            } else {
                f32::mul_add(seg_cfg.lr * seg_cfg.weight_decay, x, s)
            };
            t.push(ti);

            let x64 = x as f64;
            norm_x_sq += x64 * x64;
            let ti64 = ti as f64;
            norm_t_sq += ti64 * ti64;
        }

        let norm_x = norm_x_sq.sqrt();
        let norm_t = norm_t_sq.sqrt();
        if !norm_x.is_finite() || !norm_t.is_finite() {
            return Err(BackendError::InvalidArgument(format!(
                "lamb_step_device: non-finite parameter or update norm (norm_x={norm_x}, \
                 norm_t={norm_t})"
            )));
        }
        let f: f32 = if norm_x == 0.0 || norm_t == 0.0 {
            1.0
        } else {
            (seg_cfg.lr as f64 * norm_x / norm_t) as f32
        };
        if !f.is_finite() {
            return Err(BackendError::InvalidArgument(format!(
                "lamb_step_device: trust ratio is non-finite (norm_x={norm_x}, \
                 norm_t={norm_t})"
            )));
        }
        trust_ratios.push(f);
        offset += seg_len;
    }

    // コミットフェーズ: 全 segment の計算・検証が成功した場合のみ
    // ここへ到達する。
    offset = 0;
    for (seg_idx, &seg_len) in segment_numels.iter().enumerate() {
        let f = trust_ratios[seg_idx];
        for j in offset..offset + seg_len {
            m_data[j] = new_m[j];
            v_data[j] = new_v[j];
            param_data[j] = f32::mul_add(-f, t[j], param_data[j]);
        }
        offset += seg_len;
    }
    Ok(())
}

/// 区間 `numel` の合計が `expected` と一致することを書き込み前に検証する
/// （overflow も `InvalidArgument`。イシュー #3837・REQ-8）。
fn check_segments_total(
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

/// 全スライスの長さが `n` に一致することを書き込み前に検証する。
fn check_all_len(n: usize, others: &[usize]) -> Result<(), BackendError> {
    for &len in others {
        check_sgd_handle_len(len, n)?;
    }
    Ok(())
}

/// SGD の区間適用。`segments == None` は従来のスカラー経路そのまま。
fn sgd_step_segments(
    param: &mut [f32],
    grad: &[f32],
    mut velocity: Option<&mut [f32]>,
    config: &SgdStepConfig,
    segments: Option<&[SgdStepSegment]>,
) -> Result<(), BackendError> {
    let Some(segs) = segments else {
        return sgd_step_slices(param, grad, velocity, config);
    };
    let n = param.len();
    check_segments_total(segs.iter().map(|s| s.numel), n, "sgd_step_device_grouped")?;
    check_all_len(n, &[grad.len(), velocity.as_deref().map_or(n, |v| v.len())])?;
    let mut off = 0usize;
    for s in segs {
        let end = off + s.numel;
        let cfg = SgdStepConfig {
            lr: s.lr,
            weight_decay: s.weight_decay,
            ..*config
        };
        sgd_step_slices(
            &mut param[off..end],
            &grad[off..end],
            velocity.as_deref_mut().map(|v| &mut v[off..end]),
            &cfg,
        )?;
        off = end;
    }
    Ok(())
}

/// Adam／AdamW の要素ループ（スカラー経路・区間経路で共有。演算列は従前のまま）。
fn adam_step_slices(
    param_data: &mut [f32],
    grad_data: &[f32],
    m_data: &mut [f32],
    v_data: &mut [f32],
    config: &AdamStepConfig,
) {
    for j in 0..param_data.len() {
        let p = param_data[j];
        let g = grad_data[j];

        // `Adam::step`（coupled L2）: `weight_decay == 0.0` では decay 項の演算自体を
        // skip する。`AdamW::step`（decoupled）: `g_eff` は常に生の `g`。
        let g_eff = match config.kind {
            AdamStepKind::Coupled if config.weight_decay != 0.0 => {
                f32::mul_add(config.weight_decay, p, g)
            }
            AdamStepKind::Coupled => g,
            AdamStepKind::Decoupled => g,
            _ => g,
        };
        // coupled は decay 適用前の `p`、decoupled は `p * decay_factor`。
        let p_eff = match config.kind {
            AdamStepKind::Decoupled => p * config.decay_factor,
            _ => p,
        };

        let m_new = f32::mul_add(config.beta1, m_data[j], (1.0 - config.beta1) * g_eff);
        let v_new = f32::mul_add(
            config.beta2,
            v_data[j],
            (1.0 - config.beta2) * g_eff * g_eff,
        );
        m_data[j] = m_new;
        v_data[j] = v_new;

        let denom = v_new.sqrt() / config.bias_correction2_sqrt + config.eps;
        param_data[j] = p_eff - config.step_size * m_new / denom;
    }
}

/// Adam の区間適用（`segments == None` はスカラー経路）。
fn adam_step_segments(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    config: &AdamStepConfig,
    segments: Option<&[AdamStepSegment]>,
) -> Result<(), BackendError> {
    let n = param.len();
    check_all_len(n, &[grad.len(), m.len(), v.len()])?;
    let Some(segs) = segments else {
        adam_step_slices(param, grad, m, v, config);
        return Ok(());
    };
    check_segments_total(segs.iter().map(|s| s.numel), n, "adam_step_device_grouped")?;
    let mut off = 0usize;
    for s in segs {
        let end = off + s.numel;
        let cfg = AdamStepConfig {
            step_size: s.step_size,
            weight_decay: s.weight_decay,
            decay_factor: s.decay_factor,
            ..*config
        };
        adam_step_slices(
            &mut param[off..end],
            &grad[off..end],
            &mut m[off..end],
            &mut v[off..end],
            &cfg,
        );
        off = end;
    }
    Ok(())
}

/// RmsProp の要素ループ（スカラー・区間で共有）。`centered`／momentum の
/// optional スライスは呼び出し側が事前検査済み（欠落は `Unsupported`）。
fn rmsprop_step_slices(
    param_data: &mut [f32],
    grad_data: &[f32],
    square_avg_data: &mut [f32],
    mut grad_avg_data: Option<&mut [f32]>,
    mut momentum_data: Option<&mut [f32]>,
    config: &RmsPropStepConfig,
) -> Result<(), BackendError> {
    let use_momentum = config.momentum > 0.0;
    let alpha = config.alpha;
    let one_minus_alpha = 1.0 - alpha;
    for j in 0..param_data.len() {
        let p = param_data[j];
        let mut g = grad_data[j];
        if config.weight_decay != 0.0 {
            g = f32::mul_add(config.weight_decay, p, g);
        }

        square_avg_data[j] = f32::mul_add(alpha, square_avg_data[j], one_minus_alpha * g * g);

        let avg = if config.centered {
            let Some(grad_avg_data) = grad_avg_data.as_deref_mut() else {
                return Err(BackendError::Unsupported(
                    "rmsprop_step_device: centered enabled but no grad_avg buffer provided".into(),
                ));
            };
            let start = grad_avg_data[j];
            let end = g;
            let weight = one_minus_alpha;
            grad_avg_data[j] = if weight.abs() < 0.5 {
                start + weight * (end - start)
            } else {
                end - (end - start) * alpha
            };
            (square_avg_data[j] - grad_avg_data[j] * grad_avg_data[j]).sqrt()
        } else {
            square_avg_data[j].sqrt()
        };
        let avg = avg + config.eps;

        if use_momentum {
            let Some(momentum_data) = momentum_data.as_deref_mut() else {
                return Err(BackendError::Unsupported(
                    "rmsprop_step_device: momentum enabled but no momentum_buf buffer provided"
                        .into(),
                ));
            };
            let buf = f32::mul_add(config.momentum, momentum_data[j], g / avg);
            momentum_data[j] = buf;
            param_data[j] = p - config.lr * buf;
        } else {
            param_data[j] = p - (config.lr * g) / avg;
        }
    }
    Ok(())
}

/// RmsProp の区間適用（`segments == None` はスカラー経路）。
fn rmsprop_step_segments(
    param: &mut [f32],
    grad: &[f32],
    square_avg: &mut [f32],
    mut grad_avg: Option<&mut [f32]>,
    mut momentum: Option<&mut [f32]>,
    config: &RmsPropStepConfig,
    segments: Option<&[RmsPropStepSegment]>,
) -> Result<(), BackendError> {
    let n = param.len();
    check_all_len(
        n,
        &[
            grad.len(),
            square_avg.len(),
            grad_avg.as_deref().map_or(n, |s| s.len()),
            momentum.as_deref().map_or(n, |s| s.len()),
        ],
    )?;
    let Some(segs) = segments else {
        return rmsprop_step_slices(param, grad, square_avg, grad_avg, momentum, config);
    };
    check_segments_total(
        segs.iter().map(|s| s.numel),
        n,
        "rmsprop_step_device_grouped",
    )?;
    let mut off = 0usize;
    for s in segs {
        let end = off + s.numel;
        let cfg = RmsPropStepConfig {
            lr: s.lr,
            weight_decay: s.weight_decay,
            ..*config
        };
        rmsprop_step_slices(
            &mut param[off..end],
            &grad[off..end],
            &mut square_avg[off..end],
            grad_avg.as_deref_mut().map(|x| &mut x[off..end]),
            momentum.as_deref_mut().map(|x| &mut x[off..end]),
            &cfg,
        )?;
        off = end;
    }
    Ok(())
}

/// Adagrad の要素ループ（スカラー・区間で共有）。
fn adagrad_step_slices(
    param_data: &mut [f32],
    grad_data: &[f32],
    state_sum_data: &mut [f32],
    config: &AdagradStepConfig,
) {
    for j in 0..param_data.len() {
        let p = param_data[j];
        let mut g = grad_data[j];
        if config.weight_decay != 0.0 {
            g = f32::mul_add(config.weight_decay, p, g);
        }
        state_sum_data[j] = f32::mul_add(g, g, state_sum_data[j]);
        let std = state_sum_data[j].sqrt() + config.eps;
        param_data[j] = p - (config.clr * g) / std;
    }
}

/// Adagrad の区間適用（`segments == None` はスカラー経路）。
fn adagrad_step_segments(
    param: &mut [f32],
    grad: &[f32],
    state_sum: &mut [f32],
    config: &AdagradStepConfig,
    segments: Option<&[AdagradStepSegment]>,
) -> Result<(), BackendError> {
    let n = param.len();
    check_all_len(n, &[grad.len(), state_sum.len()])?;
    let Some(segs) = segments else {
        adagrad_step_slices(param, grad, state_sum, config);
        return Ok(());
    };
    check_segments_total(
        segs.iter().map(|s| s.numel),
        n,
        "adagrad_step_device_grouped",
    )?;
    let mut off = 0usize;
    for s in segs {
        let end = off + s.numel;
        let cfg = AdagradStepConfig {
            clr: s.clr,
            weight_decay: s.weight_decay,
            ..*config
        };
        adagrad_step_slices(
            &mut param[off..end],
            &grad[off..end],
            &mut state_sum[off..end],
            &cfg,
        );
        off = end;
    }
    Ok(())
}

#[cfg(test)]
mod sgd_step_device_length_tests {
    use super::*;
    use fandhe_ai_tensor_core::buffer::MemoryOps;

    fn cfg(momentum: f32) -> SgdStepConfig {
        SgdStepConfig {
            lr: 0.1,
            momentum,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            is_first_step: false,
        }
    }

    fn upload(ops: &CpuBackendOps, v: Vec<f32>) -> DeviceBuffer<f32> {
        let n = v.len();
        ops.upload(&Tensor::new(v, &[n]).unwrap()).unwrap()
    }

    fn truncate(buf: &mut DeviceBuffer<f32>) {
        buf.downcast_handle_mut::<CpuBufferHandle>()
            .unwrap()
            .pop_for_test();
    }

    fn data(buf: &DeviceBuffer<f32>) -> Vec<f32> {
        buf.downcast_handle::<CpuBufferHandle>()
            .unwrap()
            .data()
            .to_vec()
    }

    fn assert_rejected_untouched(which: &str) {
        let ops = CpuBackendOps::new();
        let mut p = upload(&ops, vec![1.0, 2.0, 3.0]);
        let mut g = upload(&ops, vec![0.5; 3]);
        let mut v = upload(&ops, vec![0.25; 3]);
        match which {
            "param" => truncate(&mut p),
            "grad" => truncate(&mut g),
            _ => truncate(&mut v),
        }
        let (p0, v0) = (data(&p), data(&v));
        let r = ops.sgd_step_device(&mut p, &g, Some(&mut v), &cfg(0.9));
        assert!(
            matches!(
                r,
                Err(BackendError::ShapeMismatch(
                    ShapeError::ElementCountMismatch {
                        expected: 3,
                        actual: 2
                    }
                ))
            ),
            "{which}: {r:?}"
        );
        assert_eq!(data(&p), p0, "{which}: param が更新された");
        assert_eq!(data(&v), v0, "{which}: velocity が更新された");
    }

    #[test]
    fn rejects_short_param_handle() {
        assert_rejected_untouched("param");
    }

    #[test]
    fn rejects_short_grad_handle() {
        assert_rejected_untouched("grad");
    }

    #[test]
    fn rejects_short_velocity_handle() {
        assert_rejected_untouched("velocity");
    }

    #[test]
    fn slices_reject_length_mismatch() {
        let mut p = [1.0f32; 3];
        let r = sgd_step_slices(&mut p, &[0.0; 2], None, &cfg(0.0));
        assert!(r.is_err());
        assert_eq!(p, [1.0; 3]);
    }
}

/// `BackendOps::col2im` の入力形状検査の回帰テスト。`crate::im2col::col2im` へ委譲する前に
/// `im2col_out_shape(input_shape, params)` で期待形状を求め `d_col.shape()` との完全一致を検査する
/// （rank 不正・`d_col` 形状不一致・空要素形状の 3 系統）。
#[cfg(test)]
mod col2im_shape_validation_tests {
    use super::*;

    #[test]
    fn col2im_rejects_rank_mismatched_input_shape() {
        // `input_shape=[1]`（rank 1）を渡しても、`crate::im2col::col2im` 内部の `input_shape[1]` 直接添字で
        // panic せず、`im2col_out_shape` の rank 検査（4 でなければ `ShapeError::RankMismatch`）で型付きエラーを返す。
        let ops = CpuBackendOps::new();
        let params = Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let d_col = Tensor::new(vec![1.0f32], &[1]).unwrap();

        let result = ops.col2im(&d_col, &[1], &params);
        assert!(
            matches!(
                result,
                Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
                    expected: 4,
                    actual: 1,
                }))
            ),
            "rank 不正な input_shape は RankMismatch で拒否されるべき（実際: {result:?}）"
        );
    }

    #[test]
    fn col2im_rejects_d_col_shape_smaller_than_expected() {
        // `input_shape=[1,1,1,1]`・`kernel=1` に対し `d_col.shape()=[1,1,0,1]`（P 軸が期待値 1 ではなく 0）を
        // 渡す。`crate::im2col::col2im` 内部の `Tensor::get(..).unwrap_or(0.0)` が不足要素をゼロ埋めして
        // `Ok` を返してはならない（誤った結果を静かに返さない）。`d_col.shape()` と `im2col_out_shape` の
        // 完全一致検査で `ShapeMismatch` を返す。
        let ops = CpuBackendOps::new();
        let input_shape = [1usize, 1, 1, 1];
        let params = Conv2dParams::new([1, 1], [1, 1], [0, 0], [1, 1], 1).unwrap();
        // 期待形状は im2col_out_shape([1,1,1,1], k=1,s=1,p=0,d=1) ==
        // [1, 1, 1, 1]（K_g=1*1*1=1・P=1*1=1）。P 軸を 0 に破壊する。
        let expected = im2col_out_shape(&input_shape, &params).unwrap();
        assert_eq!(expected, vec![1, 1, 1, 1]);
        let d_col = Tensor::new(Vec::<f32>::new(), &[1, 1, 0, 1]).unwrap();

        let result = ops.col2im(&d_col, &input_shape, &params);
        match result {
            Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch { lhs, rhs })) => {
                assert_eq!(lhs, vec![1, 1, 0, 1]);
                assert_eq!(rhs, expected);
            }
            other => panic!("d_col 形状不一致は ShapeMismatch で拒否されるべき（実際: {other:?}）"),
        }
    }

    #[test]
    fn col2im_rejects_zero_numel_d_col_shape() {
        // 0 要素形状（`N=0` を含まない、K_g もしくは P 軸のみが 0 の
        // 病的な形状）も `d_col.shape() != expected` として一律
        // ShapeMismatch で拒否されることを確認する（早期 return による
        // 特別扱いをしない契約の固定）。
        let ops = CpuBackendOps::new();
        let input_shape = [1usize, 2, 3, 3];
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let expected = im2col_out_shape(&input_shape, &params).unwrap();
        // K_g 軸（cin_g*kh*kw = 2*2*2 = 8）を 0 に破壊した形状。
        let broken_shape = vec![expected[0], expected[1], 0, expected[3]];
        let d_col = Tensor::new(Vec::<f32>::new(), &broken_shape).unwrap();

        let result = ops.col2im(&d_col, &input_shape, &params);
        assert!(
            matches!(
                result,
                Err(BackendError::ShapeMismatch(
                    ShapeError::ShapeMismatch { .. }
                ))
            ),
            "0 要素の d_col 形状不一致も ShapeMismatch で拒否されるべき（実際: {result:?}）"
        );
    }

    #[test]
    fn col2im_rejects_input_shape_that_would_overflow_output_allocation() {
        // L = isize::MAX as usize・input_shape=[1,1,L,1]・kernel=[1,1]・stride=[L,1]・padding=[0,0]・
        // dilation=[1,1]・groups=1 では期待する d_col 形状が [1,1,1,1]（小さい）に縮退するため、
        // d_col 形状検査だけでは input_shape 自体の確保可能性を検査できない。
        // `crate::im2col::col2im` 内部の `vec![0f32; out_numel]` が `isize::MAX` バイトを超えて
        // capacity overflow で panic しないことを確認する。
        let l = isize::MAX as usize;
        let input_shape = [1usize, 1, l, 1];
        let params = Conv2dParams::new([1, 1], [l, 1], [0, 0], [1, 1], 1).unwrap();
        let expected = im2col_out_shape(&input_shape, &params).unwrap();
        assert_eq!(
            expected,
            vec![1, 1, 1, 1],
            "crafted 形状は d_col 側の期待形状が小さいままであることが前提"
        );
        let d_col = Tensor::new(vec![1.0f32], &expected).unwrap();

        let ops = CpuBackendOps::new();
        let result = ops.col2im(&d_col, &input_shape, &params);
        assert!(
            matches!(
                result,
                Err(BackendError::ShapeMismatch(
                    ShapeError::ElementCountOverflow
                ))
            ),
            "出力確保不能な input_shape は ElementCountOverflow で拒否されるべき（実際: {result:?}）"
        );
    }

    #[test]
    fn col2im_accepts_matching_shape_and_matches_direct_call() {
        // 正常系の非後退確認: 期待形状どおりの `d_col` は従来どおり
        // `crate::im2col::col2im` 直接呼び出しと bit 完全一致する
        // （検査追加が正常系の数値契約を変えないことの固定）。
        let ops = CpuBackendOps::new();
        let input_shape = [1usize, 1, 2, 2];
        let params = Conv2dParams::new([2, 2], [1, 1], [0, 0], [1, 1], 1).unwrap();
        let out_shape = im2col_out_shape(&input_shape, &params).unwrap();
        let d_col = Tensor::new(vec![1.0f32; out_shape.iter().product()], &out_shape).unwrap();

        let via_backend_ops = ops.col2im(&d_col, &input_shape, &params).unwrap();
        let via_direct = crate::im2col::col2im(&d_col, &input_shape, &params).unwrap();
        assert_eq!(
            via_backend_ops.contiguous().as_slice().unwrap(),
            via_direct.contiguous().as_slice().unwrap()
        );
    }
}

#[cfg(test)]
#[path = "ops_resident_w_prepack_tests.rs"]
mod resident_w_prepack_tests;

// 学習チェーン（イシュー #3253）の常駐部品。private な `shared_cpu_memory`・
// `linear_forward_device_core` を子モジュールとして参照するため `ops` 配下に置く。
#[path = "ops_train_chain_parts.rs"]
mod train_chain_parts;

// 記録と再生の encode-only 部品（イシュー #5172）。
#[path = "ops_replay_parts.rs"]
mod replay_parts;

// 常駐チェーンの MultiheadAttention forward（イシュー #4389）。`train_chain_parts` の検査ヘルパーを共有する。
#[path = "ops_train_chain_mha.rs"]
mod train_chain_mha;

#[cfg(test)]
mod synchronize_device_tests_3254 {
    use super::*;

    /// CPU は同期実行のため `synchronize_device` が `Ok`（`Unsupported` の既定にならない）
    /// であること（イシュー #3254 P7）。
    #[test]
    fn cpu_synchronize_device_is_ok() {
        assert!(CpuBackendOps::new().synchronize_device().is_ok());
    }
}

#[cfg(test)]
mod batch_strategy_tests {
    use super::*;
    use std::time::Instant;

    /// SME 選択形でも、境界内なら自動の戦略はバッチ並列（C3 dX の 2 形を含む。#4919）。
    #[test]
    fn sme_selected_shapes_go_batch_parallel_within_bounds() {
        use BatchGemmStrategy::*;
        let tn = (true, false);
        for threads in [8usize, 10] {
            for shape in [(320, 128, 256), (448, 128, 256)] {
                assert_eq!(
                    choose_batch_strategy_for(64, shape, threads, tn, true, false),
                    BatchParallel
                );
            }
            // バッチ数がワーカー数未満・仕事量が上限超過・m=64 専用経路・TT は従来経路。
            assert_eq!(
                choose_batch_strategy_for(threads - 1, (320, 128, 256), threads, tn, true, false),
                PerGemmParallel
            );
            assert_eq!(
                choose_batch_strategy_for(64, (512, 512, 512), threads, tn, true, false),
                PerGemmParallel
            );
            assert_eq!(
                choose_batch_strategy_for(64, (320, 128, 256), threads, tn, true, true),
                PerGemmParallel
            );
            assert_eq!(
                choose_batch_strategy_for(64, (320, 128, 256), threads, (true, true), true, false),
                PerGemmParallel
            );
        }
    }

    fn filled(shape: &[usize], seed: usize) -> Tensor<f32> {
        let n: usize = shape.iter().product();
        Tensor::new(
            (0..n)
                .map(|i| (((i * 31 + seed) % 97) as f32) * 0.013 - 0.6)
                .collect(),
            shape,
        )
        .unwrap()
    }

    /// 両戦略を強制して全要素 bit 一致を確認する。`ta`/`tb` は転置 view 入力にする。
    fn check(batch: usize, m: usize, k: usize, n: usize, ta: bool, tb: bool, bcast_b: bool) {
        let a = if ta {
            filled(&[batch, k, m], 1).transpose(1, 2).unwrap()
        } else {
            filled(&[batch, m, k], 1)
        };
        let b = if bcast_b {
            filled(&[1, k, n], 2)
        } else if tb {
            filled(&[batch, n, k], 2).transpose(1, 2).unwrap()
        } else {
            filled(&[batch, k, n], 2)
        };
        let run = |s| {
            let mut out = vec![0.0f32; batch * m * n];
            gemm_batched_into_with_strategy(&a, &b, &[batch], (m, k, n), &mut out, Some(s))
                .unwrap();
            out
        };
        let x = run(BatchGemmStrategy::PerGemmParallel);
        let y = run(BatchGemmStrategy::BatchParallel);
        assert!(
            x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()),
            "mismatch b={batch} m={m} k={k} n={n} ta={ta} tb={tb}"
        );
    }

    #[test]
    fn strategies_are_bit_identical() {
        for (batch, m, k, n) in [
            (64, 128, 192, 256),
            (64, 128, 320, 256),
            (64, 128, 448, 256),
            (1, 33, 17, 29),
            (2, 64, 40, 48),
            (5, 127, 191, 255),
            (7, 1, 50, 33),
            (7, 20, 50, 1),
            (9, 64, 31, 64),
        ] {
            for (ta, tb) in [(false, false), (true, false), (false, true)] {
                check(batch, m, k, n, ta, tb, false);
            }
            check(batch, m, k, n, false, false, true);
        }
    }

    #[test]
    fn strategies_are_bit_identical_across_pool_sizes() {
        for threads in [1usize, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                check(16, 61, 70, 45, false, false, false);
                check(16, 61, 70, 45, true, false, false);
                check(16, 61, 70, 45, false, true, false);
            });
        }
    }

    #[test]
    fn empty_inputs_do_not_panic() {
        let a = filled(&[0, 4, 3], 1);
        let b = filled(&[0, 3, 5], 2);
        let mut out: Vec<f32> = Vec::new();
        gemm_batched_into_with_strategy(
            &a,
            &b,
            &[0],
            (4, 3, 5),
            &mut out,
            Some(BatchGemmStrategy::BatchParallel),
        )
        .unwrap();
        let a = filled(&[3, 0, 3], 1);
        let b = filled(&[3, 3, 5], 2);
        let mut out: Vec<f32> = Vec::new();
        gemm_batched_into_with_strategy(
            &a,
            &b,
            &[3],
            (0, 3, 5),
            &mut out,
            Some(BatchGemmStrategy::BatchParallel),
        )
        .unwrap();
    }

    #[test]
    fn choose_strategy_boundaries() {
        use BatchGemmStrategy::*;
        let nn = (false, false);
        assert_eq!(choose_batch_strategy(1, (8, 8, 8), 1, nn), PerGemmParallel);
        assert_eq!(choose_batch_strategy(2, (8, 8, 8), 1, nn), BatchParallel);
        assert_eq!(choose_batch_strategy(7, (8, 8, 8), 8, nn), PerGemmParallel);
        assert_eq!(choose_batch_strategy(8, (8, 8, 8), 8, nn), BatchParallel);
        let big = (1024, 1024, 1024);
        assert_eq!(choose_batch_strategy(64, big, 8, nn), PerGemmParallel);
        assert_eq!(
            choose_batch_strategy(64, (8, 8, 8), 8, (true, true)),
            PerGemmParallel
        );
    }

    /// 掃引計測器。`--release --ignored --nocapture` で手動実行する。
    #[test]
    #[ignore = "計測器"]
    fn sweep_batch_strategy() {
        let med = |mut f: Box<dyn FnMut()>| {
            f();
            let mut v: Vec<f64> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[2]
        };
        let shapes = [
            (128, 192, 256),
            (128, 320, 256),
            (128, 448, 256),
            (64, 64, 64),
            (128, 256, 256),
            (256, 256, 256),
            (512, 512, 512),
        ];
        for batch in [2usize, 4, 8, 16, 64, 256] {
            for &(m, k, n) in &shapes {
                for (ta, tb) in [(false, false), (true, false), (false, true)] {
                    let a = if ta {
                        filled(&[batch, k, m], 1).transpose(1, 2).unwrap()
                    } else {
                        filled(&[batch, m, k], 1)
                    };
                    let b = if tb {
                        filled(&[batch, n, k], 2).transpose(1, 2).unwrap()
                    } else {
                        filled(&[batch, k, n], 2)
                    };
                    let mut t = [0.0f64; 2];
                    for (j, s) in [
                        BatchGemmStrategy::PerGemmParallel,
                        BatchGemmStrategy::BatchParallel,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (a, b) = (a.clone(), b.clone());
                        let mut out = vec![0.0f32; batch * m * n];
                        t[j] = med(Box::new(move || {
                            out.iter_mut().for_each(|x| *x = 0.0);
                            gemm_batched_into_with_strategy(
                                &a,
                                &b,
                                &[batch],
                                (m, k, n),
                                &mut out,
                                Some(s),
                            )
                            .unwrap();
                        }));
                    }
                    println!(
                        "B={batch} m={m} k={k} n={n} ta={ta} tb={tb} per_gemm={:.3}ms batch_par={:.3}ms ratio={:.2}",
                        t[0],
                        t[1],
                        t[0] / t[1]
                    );
                }
            }
        }
    }
}

// C3 形の `gemm_batched` の戦略選択を形ごとに記録する診断（イシュー #4899）。非公開 API を使うため子モジュールにする。
#[cfg(test)]
#[path = "ops_batch_strategy_c3_diag_tests.rs"]
mod batch_strategy_c3_diag;

// SME 選択形で戦略を替えても出力が bit 一致することの確認（イシュー #4919）。
#[cfg(test)]
#[path = "ops_batch_strategy_sme_bitexact_tests.rs"]
mod batch_strategy_sme_bitexact;
