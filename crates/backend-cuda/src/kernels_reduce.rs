//! 汎用 reduction（`sum`／`max`。全軸・単一軸）の CUDA C カーネルソース（NVRTC 実行時コンパイル用の静的文字列。#1584）。
//!
//! `reduce.rs` が本モジュールの 8 定数を `nvrtc::compile_ptx` に渡す。`nvcc` 事前コンパイルしないのは
//! CUDA toolkit 非搭載環境でも `cargo build --workspace` を成立させるため。
//!
//! - 全軸: `reduce_*_all_partial_f32` → `reduce_*_all_finalize_f32` の 2 段（`kernels_mse.rs` と同型。
//!   ブロック数は `min(ceil_div(numel, REDUCE_BLOCK_DIM), REDUCE_MAX_BLOCKS)` で `partial` 長と一致させる）。
//! - 単一軸: `reduce.rs::reduce_axis_layout` が `(outer, axis_len, inner)` を導出する。`reduce_*_axis_f32`
//!   （`inner != 1`）は 1 スレッドが 1 出力を担当し軸を昇順に逐次累積、`reduce_*_lastaxis_f32`（`inner == 1`）は
//!   1 warp が 1 出力行を担当し stride 32 で縮約後に warp butterfly で結合する（`rows` が多ければ persistent row loop）。
//! - いずれも累積順序が固定で bit 決定的。`atomicAdd`／`atomicMax` は使わない（非決定性回避。`.claude/rules/coding-rust.md`）。
//! - sum は `double acc` で累積し、**最後に 1 回だけ** `(float)` へ downcast する。`reduce_sum_all_partial_f32` の
//!   `partial` も `double` バッファで、D2H は最終 `f32` 出力のみ。
//! - max は `float acc`・`fmaxf`（丸めを伴わない厳密選択。NaN を無視する `f32::max` と同じ意味論）。`Op::Max` の VJP は
//!   forward 記録値と入力の `==` 一致で argmax を決めるため、丸めると勾配が誤って 0 になる。単位元は −inf
//!   （空縮約は呼び出し元が起動前に拒否する。`reduce.rs`）。
//! - NVRTC は `INFINITY` マクロを解決できない（GB10・`compute_121`）。±inf は各カーネル文字列に自己完結する
//!   `#define NEG_INF_F32 (__uint_as_float(0xff800000u))`／`POS_INF_F32` の bit パターンで構成する
//!   （文字列ごとに個別コンパイルされるため共通プレフィックスへ括り出さない）。
//! - REQ-8: 全カーネルで手動境界チェック（`idx < numel`／`idx < num_partials`／`idx < total`／`row < rows`）を維持する。

/// 1 スレッドブロックあたりのスレッド数（全軸縮約・汎用軸縮約カーネル
/// 共通。`kernels_mse::MSE_BLOCK_DIM` と同じ値・同じ理由）。
pub const REDUCE_BLOCK_DIM: u32 = 256;

/// 全軸縮約 2 段目（`reduce_*_all_finalize_f32`）が単一ブロックで処理
/// しきれる `partial` の最大長（＝ 1 段目の起動ブロック数の上限）。
/// `kernels_mse::MSE_MAX_BLOCKS` と同じ値・同じ理由。
pub const REDUCE_MAX_BLOCKS: u32 = 1024;

/// `reduce_*_lastaxis_f32` の 1 ブロックあたりスレッド数（1 warp）。
pub const REDUCE_LASTAXIS_BLOCK_DIM: u32 = 32;

/// sum 全軸縮約 1 段目: 各ブロックが担当区間の `Σ in[i]` を `double`
/// アキュムレータで計算し `partial[blockIdx.x]` へ書く（本ファイル冒頭
/// コメント参照）。
pub const REDUCE_SUM_ALL_PARTIAL_F32: &str = r#"
extern "C" __global__ void reduce_sum_all_partial_f32(
    const float* __restrict__ in,
    double* __restrict__ partial,
    int numel)
{
    __shared__ double warp_sums[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double acc = 0.0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        acc += (double)in[idx];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_sum = (lane < 8) ? warp_sums[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_xor_sync(0xffffffff, block_sum, offset);
        }
        if (lane == 0) {
            partial[blockIdx.x] = block_sum;
        }
    }
}
"#;

/// sum 全軸縮約 2 段目: `partial`（`num_partials` 要素。`double`。1
/// ブロックのみで起動）を再度 `double` で総和し、**最後に 1 回だけ**
/// `(float)` へ downcast して `out[0]` へ書く。
pub const REDUCE_SUM_ALL_FINALIZE_F32: &str = r#"
extern "C" __global__ void reduce_sum_all_finalize_f32(
    const double* __restrict__ partial,
    float* __restrict__ out,
    int num_partials)
{
    __shared__ double warp_sums[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double acc = 0.0;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        acc += partial[idx];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_sum = (lane < 8) ? warp_sums[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_xor_sync(0xffffffff, block_sum, offset);
        }
        if (lane == 0) {
            out[0] = (float)block_sum;
        }
    }
}
"#;

/// sum 単一軸縮約（汎用版。`inner != 1`）: 1 スレッド 1 出力要素
/// （`idx = o * inner + i`）が縮約軸を `0..axis_len` の昇順で `double`
/// アキュムレータで逐次累積し、書き出し時のみ `(float)` へ downcast
/// する。`outer`／`axis_len`／`inner` の積は呼び出し元（`reduce.rs`）が
/// `i32::MAX` 範囲内（`axis_len == i32::MAX` も許容）であることを検証
/// 済み。添字計算は `long long` で行い overflow を避ける
/// （`outer*inner` が `i32` 範囲を超えない一方、中間の
/// `o * axis_len * inner` は超えうるため）。**縮約ループの添字 `a` 自体
/// も `long long`**（`axis_len == i32::MAX` のとき `int` のままだと
/// `a += 1` が範囲上端で符号付き overflow を起こすため）。
pub const REDUCE_SUM_AXIS_F32: &str = r#"
extern "C" __global__ void reduce_sum_axis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        double acc = 0.0;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            acc += (double)in[src];
        }
        out[idx] = (float)acc;
    }
}
"#;

/// sum 単一軸縮約（`inner == 1`。最終軸縮約の coalesced 版）: 1 warp が
/// 1 出力行（`row`）を担当し、`cols`（`axis_len`）を stride 32 で分割
/// して `double` で部分和を求めたのち warp 内 butterfly で結合する。
/// `rows`（`outer`）が `gridDim.x` を超える場合は persistent row loop で
/// ブロックを使い回す（起動ブロック数は `reduce.rs` が
/// `min(rows, REDUCE_MAX_BLOCKS)` で決定）。stride 分割ループの添字
/// `c` は `long long`（`cols == i32::MAX` 付近で `int` のままだと
/// `c += 32` が符号付き overflow を起こすため）。
pub const REDUCE_SUM_LASTAXIS_F32: &str = r#"
extern "C" __global__ void reduce_sum_lastaxis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int cols)
{
    int lane = threadIdx.x;
    long long row_stride = (long long)gridDim.x;
    for (long long row = (long long)blockIdx.x; row < rows; row += row_stride) {
        double acc = 0.0;
        for (long long c = lane; c < cols; c += 32) {
            long long src = row * (long long)cols + c;
            acc += (double)in[src];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xffffffff, acc, offset);
        }
        if (lane == 0) {
            out[row] = (float)acc;
        }
    }
}
"#;

/// max 全軸縮約 1 段目: 各ブロックが担当区間の `max(in[i])` を `float`
/// アキュムレータ（`fmaxf`）で計算し `partial[blockIdx.x]` へ書く。
/// 単位元は −inf（`NEG_INF_F32`）。本ファイル冒頭コメント参照。
pub const REDUCE_MAX_ALL_PARTIAL_F32: &str = r#"
#define NEG_INF_F32 (__uint_as_float(0xff800000u))
extern "C" __global__ void reduce_max_all_partial_f32(
    const float* __restrict__ in,
    float* __restrict__ partial,
    int numel)
{
    __shared__ float warp_maxes[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = NEG_INF_F32;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        acc = fmaxf(acc, in[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fmaxf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_maxes[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_max = (lane < 8) ? warp_maxes[lane] : NEG_INF_F32;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffff, block_max, offset));
        }
        if (lane == 0) {
            partial[blockIdx.x] = block_max;
        }
    }
}
"#;

/// max 全軸縮約 2 段目: `partial`（`num_partials` 要素。`float`。1
/// ブロックのみで起動）を再度 `fmaxf` で結合し `out[0]` へ書く。
pub const REDUCE_MAX_ALL_FINALIZE_F32: &str = r#"
#define NEG_INF_F32 (__uint_as_float(0xff800000u))
extern "C" __global__ void reduce_max_all_finalize_f32(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_partials)
{
    __shared__ float warp_maxes[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = NEG_INF_F32;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        acc = fmaxf(acc, partial[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fmaxf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_maxes[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_max = (lane < 8) ? warp_maxes[lane] : NEG_INF_F32;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffff, block_max, offset));
        }
        if (lane == 0) {
            out[0] = block_max;
        }
    }
}
"#;

/// max 単一軸縮約（汎用版。`inner != 1`）。`REDUCE_SUM_AXIS_F32` と同一
/// 構造（縮約ループの添字 `a` が `long long` である点を含む）だが
/// `float`／`fmaxf` で累積する（丸めなし）。呼び出し元は
/// `axis_len == 0` の起動を行わない契約（空縮約は host 側で拒否済み。
/// `reduce.rs` 参照）。
pub const REDUCE_MAX_AXIS_F32: &str = r#"
#define NEG_INF_F32 (__uint_as_float(0xff800000u))
extern "C" __global__ void reduce_max_axis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        float acc = NEG_INF_F32;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            acc = fmaxf(acc, in[src]);
        }
        out[idx] = acc;
    }
}
"#;

/// max 単一軸縮約（`inner == 1`。最終軸縮約の coalesced 版）。
/// `REDUCE_SUM_LASTAXIS_F32` と同一構造（stride 分割ループの添字 `c`
/// が `long long` である点を含む）だが `float`／`fmaxf` で累積する。
pub const REDUCE_MAX_LASTAXIS_F32: &str = r#"
#define NEG_INF_F32 (__uint_as_float(0xff800000u))
extern "C" __global__ void reduce_max_lastaxis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int cols)
{
    int lane = threadIdx.x;
    long long row_stride = (long long)gridDim.x;
    for (long long row = (long long)blockIdx.x; row < rows; row += row_stride) {
        float acc = NEG_INF_F32;
        for (long long c = lane; c < cols; c += 32) {
            long long src = row * (long long)cols + c;
            acc = fmaxf(acc, in[src]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc = fmaxf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
        }
        if (lane == 0) {
            out[row] = acc;
        }
    }
}
"#;

/// min 全軸縮約 1 段目（イシュー #1720）。`REDUCE_MAX_ALL_PARTIAL_F32`
/// の逐語ミラー（`fmaxf`→`fminf`・単位元 `-INFINITY`→`+INFINITY`。
/// `max` と同じ「厳密選択のため `float` のまま・丸めなし」方針）。
pub const REDUCE_MIN_ALL_PARTIAL_F32: &str = r#"
#define POS_INF_F32 (__uint_as_float(0x7f800000u))
extern "C" __global__ void reduce_min_all_partial_f32(
    const float* __restrict__ in,
    float* __restrict__ partial,
    int numel)
{
    __shared__ float warp_mins[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = POS_INF_F32;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        acc = fminf(acc, in[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fminf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_mins[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_min = (lane < 8) ? warp_mins[lane] : POS_INF_F32;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_min = fminf(block_min, __shfl_xor_sync(0xffffffff, block_min, offset));
        }
        if (lane == 0) {
            partial[blockIdx.x] = block_min;
        }
    }
}
"#;

/// min 全軸縮約 2 段目（イシュー #1720）。
/// `REDUCE_MAX_ALL_FINALIZE_F32` の逐語ミラー。
pub const REDUCE_MIN_ALL_FINALIZE_F32: &str = r#"
#define POS_INF_F32 (__uint_as_float(0x7f800000u))
extern "C" __global__ void reduce_min_all_finalize_f32(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_partials)
{
    __shared__ float warp_mins[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = POS_INF_F32;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        acc = fminf(acc, partial[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fminf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_mins[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_min = (lane < 8) ? warp_mins[lane] : POS_INF_F32;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_min = fminf(block_min, __shfl_xor_sync(0xffffffff, block_min, offset));
        }
        if (lane == 0) {
            out[0] = block_min;
        }
    }
}
"#;

/// min 単一軸縮約（汎用版。`inner != 1`。イシュー #1720）。
/// `REDUCE_MAX_AXIS_F32` の逐語ミラー。
pub const REDUCE_MIN_AXIS_F32: &str = r#"
#define POS_INF_F32 (__uint_as_float(0x7f800000u))
extern "C" __global__ void reduce_min_axis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        float acc = POS_INF_F32;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            acc = fminf(acc, in[src]);
        }
        out[idx] = acc;
    }
}
"#;

/// min 単一軸縮約（`inner == 1`。最終軸縮約の coalesced 版。イシュー
/// #1720）。`REDUCE_MAX_LASTAXIS_F32` の逐語ミラー。
pub const REDUCE_MIN_LASTAXIS_F32: &str = r#"
#define POS_INF_F32 (__uint_as_float(0x7f800000u))
extern "C" __global__ void reduce_min_lastaxis_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int cols)
{
    int lane = threadIdx.x;
    long long row_stride = (long long)gridDim.x;
    for (long long row = (long long)blockIdx.x; row < rows; row += row_stride) {
        float acc = POS_INF_F32;
        for (long long c = lane; c < cols; c += 32) {
            long long src = row * (long long)cols + c;
            acc = fminf(acc, in[src]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc = fminf(acc, __shfl_xor_sync(0xffffffff, acc, offset));
        }
        if (lane == 0) {
            out[row] = acc;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// REQ-8 境界検査・非 atomic 決定性の証跡（`kernels_mse.rs::tests` と
    /// 同型の文字列検査。実際に NVRTC でコンパイル可能かは実機依存だが、
    /// 境界検査・atomicAdd/atomicMax 不使用は文字列検査で機械的に固定
    /// できる）。
    #[test]
    fn reduce_all_partial_kernels_have_grid_stride_bound_check_and_no_atomics() {
        for src in [
            REDUCE_SUM_ALL_PARTIAL_F32,
            REDUCE_MAX_ALL_PARTIAL_F32,
            REDUCE_MIN_ALL_PARTIAL_F32,
        ] {
            assert!(src.contains("idx < numel"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
            assert!(
                src.contains("long long stride = (long long)gridDim.x * blockDim.x;"),
                "stride が long long で宣言されていない: {src}"
            );
        }
    }

    #[test]
    fn reduce_all_finalize_kernels_have_bound_check_and_no_atomics() {
        for src in [
            REDUCE_SUM_ALL_FINALIZE_F32,
            REDUCE_MAX_ALL_FINALIZE_F32,
            REDUCE_MIN_ALL_FINALIZE_F32,
        ] {
            assert!(src.contains("idx < num_partials"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
    }

    #[test]
    fn reduce_axis_kernels_have_bound_check_and_long_long_indices() {
        for src in [
            REDUCE_SUM_AXIS_F32,
            REDUCE_MAX_AXIS_F32,
            REDUCE_MIN_AXIS_F32,
        ] {
            assert!(src.contains("idx < total"));
            assert!(src.contains("long long total = (long long)outer * (long long)inner;"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
    }

    #[test]
    fn reduce_lastaxis_kernels_have_row_bound_check() {
        for src in [
            REDUCE_SUM_LASTAXIS_F32,
            REDUCE_MAX_LASTAXIS_F32,
            REDUCE_MIN_LASTAXIS_F32,
        ] {
            assert!(src.contains("row < rows"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
    }

    #[test]
    fn sum_kernels_use_double_accumulator() {
        assert!(REDUCE_SUM_ALL_PARTIAL_F32.contains("double acc"));
        assert!(REDUCE_SUM_ALL_PARTIAL_F32.contains("double* __restrict__ partial"));
        assert!(REDUCE_SUM_ALL_FINALIZE_F32.contains("double acc"));
        assert!(REDUCE_SUM_ALL_FINALIZE_F32.contains("(float)block_sum"));
        assert!(REDUCE_SUM_AXIS_F32.contains("double acc"));
        assert!(REDUCE_SUM_AXIS_F32.contains("out[idx] = (float)acc;"));
        assert!(REDUCE_SUM_LASTAXIS_F32.contains("double acc"));
        assert!(REDUCE_SUM_LASTAXIS_F32.contains("out[row] = (float)acc;"));
    }

    /// max カーネルが `fmaxf`・単位元 −inf（`NEG_INF_F32`。NVRTC は
    /// `<math.h>` を暗黙に含めないため C マクロ `INFINITY` は使えない。
    /// イシュー #1893）・`double` 非混入という契約を満たすことを固定
    /// する。`#define NEG_INF_F32 (__uint_as_float(0xff800000u))` が
    /// 各カーネル文字列に自己完結していることも検査する（定数は各文字
    /// 列ごと個別に NVRTC コンパイルされるため共通プレフィックスへの
    /// 括り出しはできない）。
    #[test]
    fn max_kernels_use_float_fmaxf_and_neg_inf_bit_pattern_identity() {
        for src in [
            REDUCE_MAX_ALL_PARTIAL_F32,
            REDUCE_MAX_ALL_FINALIZE_F32,
            REDUCE_MAX_AXIS_F32,
            REDUCE_MAX_LASTAXIS_F32,
        ] {
            assert!(src.contains("fmaxf"));
            assert!(src.contains("#define NEG_INF_F32 (__uint_as_float(0xff800000u))"));
            assert!(src.contains("float acc = NEG_INF_F32;"));
            assert!(
                !src.contains("double"),
                "max カーネルに double が混入: {src}"
            );
        }
    }

    /// min カーネル（イシュー #1720）が `fminf`・単位元 +inf
    /// （`POS_INF_F32`）・`double` 非混入という `max` と対称の契約を
    /// 満たすことを固定する（`max_kernels_use_float_fmaxf_and_neg_inf_
    /// bit_pattern_identity` と同型。イシュー #1893）。
    #[test]
    fn min_kernels_use_float_fminf_and_pos_inf_bit_pattern_identity() {
        for src in [
            REDUCE_MIN_ALL_PARTIAL_F32,
            REDUCE_MIN_ALL_FINALIZE_F32,
            REDUCE_MIN_AXIS_F32,
            REDUCE_MIN_LASTAXIS_F32,
        ] {
            assert!(src.contains("fminf"));
            assert!(src.contains("#define POS_INF_F32 (__uint_as_float(0x7f800000u))"));
            assert!(src.contains("float acc = POS_INF_F32;"));
            assert!(
                !src.contains("NEG_INF_F32"),
                "min カーネルの単位元は POS_INF_F32 のはず: {src}"
            );
            assert!(
                !src.contains("double"),
                "min カーネルに double が混入: {src}"
            );
        }
    }

    /// reduce カーネル 12 定数すべてが NVRTC 組み込みヘッダに含まれない
    /// `INFINITY` マクロを参照しないこと（逆戻り防止）・`#include` に
    /// 依存しないこと・`kernels_softmax.rs` で compute_121 未定義と
    /// 実測済みの `__FLT_MAX__`（イシュー #1101）を使わないことを
    /// fail-closed に固定する（NVRTC は `<math.h>` を暗黙に含めない。
    /// イシュー #1893）。
    #[test]
    fn reduce_kernels_do_not_reference_nvrtc_undefined_infinity_macro() {
        for src in [
            REDUCE_SUM_ALL_PARTIAL_F32,
            REDUCE_SUM_ALL_FINALIZE_F32,
            REDUCE_SUM_AXIS_F32,
            REDUCE_SUM_LASTAXIS_F32,
            REDUCE_MAX_ALL_PARTIAL_F32,
            REDUCE_MAX_ALL_FINALIZE_F32,
            REDUCE_MAX_AXIS_F32,
            REDUCE_MAX_LASTAXIS_F32,
            REDUCE_MIN_ALL_PARTIAL_F32,
            REDUCE_MIN_ALL_FINALIZE_F32,
            REDUCE_MIN_AXIS_F32,
            REDUCE_MIN_LASTAXIS_F32,
        ] {
            assert!(
                !src.contains("INFINITY"),
                "NVRTC 未定義の INFINITY マクロが残存: {src}"
            );
            assert!(!src.contains("#include"), "ヘッダ依存を追加しない: {src}");
            assert!(
                !src.contains("__FLT_MAX__"),
                "__FLT_MAX__ は compute_121 で未定義（#1101）: {src}"
            );
        }
    }
}
