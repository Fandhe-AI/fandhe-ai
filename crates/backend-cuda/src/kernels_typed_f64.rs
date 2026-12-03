//! `TypedOps<f64>`（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max`。最小集合 8 演算）の
//! CUDA C カーネルソース（NVRTC 実行時コンパイル用の静的文字列。#2060）。
//!
//! `typed_f64.rs` が本モジュールの 12 定数を `nvrtc::compile_ptx` に渡す。`nvcc` 事前コンパイルしないのは
//! CUDA toolkit 非搭載環境でも `cargo build --workspace` を成立させるため（`.claude/rules/deps-policy.md`）。
//!
//! 数値契約（意味論の正は `crates/backend-cpu/src/typed_f64.rs`。検証は実機 `#[ignore]` の `tests/typed_ops_f64_parity.rs`）:
//!
//! - bit 完全一致: `gemm_naive_f64`（1 スレッド = 1 出力要素で `p` を `0..k` 昇順に `fma` 累積。CPU と同順）・
//!   `ew_add_f64`／`ew_mul_f64`／`ew_relu_f64`（順序非依存）・`reduce_{sum,max}_axis_f64`（縮約軸を昇順に逐次。
//!   CPU `axis_reduce_f64` と同順で、`fmax` は `f64::max` と同じ NaN 非伝播）。
//! - REQ-2 複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満。`.claude/rules/coding-rust.md`）:
//!   `ew_exp_f64`／`ew_tanh_f64`（libm の丸め差）・全軸縮約 `reduce_{sum,max}_all_*_f64`
//!   （CPU は `CHUNK=4096` 分割、GPU は warp シャッフルの 2 段木で結合順が異なる）。
//! - ブロードキャスト: 二項カーネルは同一長の 1 次元化済みバッファのみ扱う。呼び出し元が
//!   `Tensor::broadcast_with` → `contiguous()` で実体化して渡す契約。
//! - NVRTC は `INFINITY` マクロを解決できない（GB10・`compute_121`）。`max` 系の単位元 −inf は各カーネル文字列に
//!   自己完結する `#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))` で構成する。
//! - REQ-8: 全カーネルで手動境界チェック（`row < m && col < n`／`idx < numel`／`idx < num_partials`／`idx < total`）を維持する。

/// elementwise／reduction 系カーネルの 1 次元ブロックあたりスレッド数
/// （`kernels_elementwise::EW_BLOCK_DIM`／`kernels_reduce::
/// REDUCE_BLOCK_DIM` と同じ値だが、本モジュールは f32 実装から独立した
/// 定数として保持する（将来 f32 側の値だけを変更したくなった場合に f64 側が
/// 無関係に追従してしまう結合を避ける）。
pub const TYPED_F64_BLOCK_DIM: u32 = 256;

/// GEMM カーネル起動 1 回あたりのブロック次元（`gemm.rs::
/// NAIVE_BLOCK_DIM` と同じ値。理由は [`TYPED_F64_BLOCK_DIM`] と同様）。
pub const TYPED_F64_GEMM_BLOCK_DIM: (u32, u32, u32) = (16, 16, 1);

/// 全軸縮約 2 段目（`reduce_sum_all_finalize_f64`／
/// `reduce_max_all_finalize_f64`）が単一ブロックで処理しきれる `partial`
/// の最大長（＝ 1 段目の起動ブロック数の上限）。
/// `kernels_reduce::REDUCE_MAX_BLOCKS` と同じ値・同じ理由。
pub const TYPED_F64_REDUCE_MAX_BLOCKS: u32 = 1024;

/// naive GEMM（f64）。1 スレッド = C の 1 要素。縮約軸 `p` を `0..k` の
/// 昇順に走査し `fma(double,double,double)` で累積する（本ファイル
/// 冒頭コメント「bit 完全一致を狙う」節参照。`f64::mul_add` と同じ
/// IEEE 754 correctly-rounded FMA）。
pub const GEMM_NAIVE_F64: &str = r#"
extern "C" __global__ void gemm_naive_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ c,
    int m, int n, int k)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        double acc = 0.0;
        for (int p = 0; p < k; ++p) {
            acc = fma(a[row * k + p], b[p * n + col], acc);
        }
        c[row * n + col] = acc;
    }
}
"#;

/// 二項加算 `out[i] = a[i] + b[i]`（f64）。
pub const EW_ADD_F64: &str = r#"
extern "C" __global__ void ew_add_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = a[idx] + b[idx];
    }
}
"#;

/// 二項乗算 `out[i] = a[i] * b[i]`（f64）。
pub const EW_MUL_F64: &str = r#"
extern "C" __global__ void ew_mul_f64(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = a[idx] * b[idx];
    }
}
"#;

/// ReLU（`max(x, 0)`）。CPU 参照実装（`backend-cpu::typed_f64::
/// relu_slice_f64`。`x.max(0.0)`）と同じ比較演算子の向き（`x > 0.0`）を
/// 用いるため、NaN 入力時は `f64::max` と同様 NaN を無視し
/// `relu(NaN) == 0.0` を返す。
pub const EW_RELU_F64: &str = r#"
extern "C" __global__ void ew_relu_f64(
    const double* __restrict__ a,
    double* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        double x = a[idx];
        out[idx] = x > 0.0 ? x : 0.0;
    }
}
"#;

/// `exp(x)`（倍精度 `exp`。REQ-2 複合判定対象。本ファイル冒頭コメント
/// 参照）。
pub const EW_EXP_F64: &str = r#"
extern "C" __global__ void ew_exp_f64(
    const double* __restrict__ a,
    double* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = exp(a[idx]);
    }
}
"#;

/// `tanh(x)`（倍精度 `tanh`。REQ-2 複合判定対象）。
pub const EW_TANH_F64: &str = r#"
extern "C" __global__ void ew_tanh_f64(
    const double* __restrict__ a,
    double* __restrict__ out,
    int numel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        out[idx] = tanh(a[idx]);
    }
}
"#;

/// sum 全軸縮約 1 段目（REQ-2 複合判定対象。本ファイル冒頭コメント
/// 参照）: 各ブロックが担当区間の `Σ in[i]` を `double` アキュムレータ
/// で計算し `partial[blockIdx.x]` へ書く。`kernels_reduce.rs::
/// REDUCE_SUM_ALL_PARTIAL_F32` と同一構造だが、入力自体が `double` の
/// ため `f32→f64` 昇格を経ない。
pub const REDUCE_SUM_ALL_PARTIAL_F64: &str = r#"
extern "C" __global__ void reduce_sum_all_partial_f64(
    const double* __restrict__ in,
    double* __restrict__ partial,
    int numel)
{
    __shared__ double warp_sums[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double acc = 0.0;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        acc += in[idx];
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

/// sum 全軸縮約 2 段目（REQ-2 複合判定対象）: `partial`（`num_partials`
/// 要素。`double`。1 ブロックのみで起動）を再度 `double` で総和し
/// `out[0]` へ書く（f32 版と異なり downcast は発生しない）。
pub const REDUCE_SUM_ALL_FINALIZE_F64: &str = r#"
extern "C" __global__ void reduce_sum_all_finalize_f64(
    const double* __restrict__ partial,
    double* __restrict__ out,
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
            out[0] = block_sum;
        }
    }
}
"#;

/// sum 単一軸縮約（bit 完全一致を狙う。本ファイル冒頭コメント参照）:
/// 1 スレッドが 1 出力要素を担当し、縮約軸を `0..axis_len` の昇順で
/// `double` アキュムレータへ単純加算する（CPU 参照実装
/// `axis_reduce_f64` と同一順序）。`kernels_reduce.rs::
/// REDUCE_SUM_AXIS_F32` と同型（`long long` 添字による overflow 回避を
/// 含む）だが downcast は発生しない。
pub const REDUCE_SUM_AXIS_F64: &str = r#"
extern "C" __global__ void reduce_sum_axis_f64(
    const double* __restrict__ in,
    double* __restrict__ out,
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
            acc += in[src];
        }
        out[idx] = acc;
    }
}
"#;

/// max 全軸縮約 1 段目（REQ-2 複合判定対象）: 各ブロックが担当区間の
/// `max(in[i])` を `double` アキュムレータ（`fmax`。厳密選択・丸めなし）
/// で計算し `partial[blockIdx.x]` へ書く。単位元は −inf
/// （`NEG_INF_F64`。本ファイル冒頭コメント「NVRTC の `INFINITY` マクロ
/// 非対応」参照）。
pub const REDUCE_MAX_ALL_PARTIAL_F64: &str = r#"
#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))
extern "C" __global__ void reduce_max_all_partial_f64(
    const double* __restrict__ in,
    double* __restrict__ partial,
    int numel)
{
    __shared__ double warp_maxes[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double acc = NEG_INF_F64;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        acc = fmax(acc, in[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fmax(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_maxes[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_max = (lane < 8) ? warp_maxes[lane] : NEG_INF_F64;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_max = fmax(block_max, __shfl_xor_sync(0xffffffff, block_max, offset));
        }
        if (lane == 0) {
            partial[blockIdx.x] = block_max;
        }
    }
}
"#;

/// max 全軸縮約 2 段目（REQ-2 複合判定対象）: `partial`（`num_partials`
/// 要素。`double`。1 ブロックのみで起動）を再度 `fmax` で結合し `out[0]`
/// へ書く。
pub const REDUCE_MAX_ALL_FINALIZE_F64: &str = r#"
#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))
extern "C" __global__ void reduce_max_all_finalize_f64(
    const double* __restrict__ partial,
    double* __restrict__ out,
    int num_partials)
{
    __shared__ double warp_maxes[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    double acc = NEG_INF_F64;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        acc = fmax(acc, partial[idx]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = fmax(acc, __shfl_xor_sync(0xffffffff, acc, offset));
    }
    if (lane == 0) {
        warp_maxes[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        double block_max = (lane < 8) ? warp_maxes[lane] : NEG_INF_F64;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_max = fmax(block_max, __shfl_xor_sync(0xffffffff, block_max, offset));
        }
        if (lane == 0) {
            out[0] = block_max;
        }
    }
}
"#;

/// max 単一軸縮約（bit 完全一致を狙う）: `REDUCE_SUM_AXIS_F64` と同一
/// 構造（`long long` 添字）だが `double`／`fmax` で累積する（丸めなし。
/// CPU 参照実装 `axis_reduce_f64` の `f64::max` 適用順序と一致する）。
pub const REDUCE_MAX_AXIS_F64: &str = r#"
#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))
extern "C" __global__ void reduce_max_axis_f64(
    const double* __restrict__ in,
    double* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        double acc = NEG_INF_F64;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            acc = fmax(acc, in[src]);
        }
        out[idx] = acc;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// REQ-8 境界検査・非 atomic 決定性の証跡（`kernels_reduce.rs::tests`
    /// と同型の文字列検査）。
    #[test]
    fn gemm_kernel_has_bound_check_and_fma() {
        assert!(GEMM_NAIVE_F64.contains("row < m && col < n"));
        assert!(GEMM_NAIVE_F64.contains("fma("));
        assert!(GEMM_NAIVE_F64.contains("double acc"));
    }

    #[test]
    fn elementwise_kernels_have_bound_check() {
        for src in [EW_ADD_F64, EW_MUL_F64, EW_RELU_F64, EW_EXP_F64, EW_TANH_F64] {
            assert!(src.contains("idx < numel"));
        }
    }

    #[test]
    fn reduce_all_partial_kernels_have_grid_stride_bound_check_and_no_atomics() {
        for src in [REDUCE_SUM_ALL_PARTIAL_F64, REDUCE_MAX_ALL_PARTIAL_F64] {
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
        for src in [REDUCE_SUM_ALL_FINALIZE_F64, REDUCE_MAX_ALL_FINALIZE_F64] {
            assert!(src.contains("idx < num_partials"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
    }

    #[test]
    fn reduce_axis_kernels_have_bound_check_and_long_long_indices() {
        for src in [REDUCE_SUM_AXIS_F64, REDUCE_MAX_AXIS_F64] {
            assert!(src.contains("idx < total"));
            assert!(src.contains("long long total = (long long)outer * (long long)inner;"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
    }

    #[test]
    fn sum_kernels_use_double_accumulator_without_downcast() {
        assert!(REDUCE_SUM_ALL_PARTIAL_F64.contains("double acc"));
        assert!(REDUCE_SUM_ALL_PARTIAL_F64.contains("double* __restrict__ partial"));
        assert!(REDUCE_SUM_ALL_FINALIZE_F64.contains("double acc"));
        assert!(REDUCE_SUM_ALL_FINALIZE_F64.contains("out[0] = block_sum;"));
        assert!(!REDUCE_SUM_ALL_FINALIZE_F64.contains("(float)"));
        assert!(REDUCE_SUM_AXIS_F64.contains("double acc"));
        assert!(REDUCE_SUM_AXIS_F64.contains("out[idx] = acc;"));
        assert!(!REDUCE_SUM_AXIS_F64.contains("(float)"));
    }

    /// max カーネルが `fmax`（倍精度）・単位元 −inf（`NEG_INF_F64`。NVRTC
    /// は `<math.h>` を暗黙に含めないため C マクロ `INFINITY` は使えない。
    /// イシュー #1893）という契約を満たすことを固定する。
    /// `#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))`
    /// が各カーネル文字列に自己完結していることも検査する（定数は各
    /// 文字列ごと個別に NVRTC コンパイルされるため共通プレフィックスへの
    /// 括り出しはできない）。`fmaxf`（単精度版）を誤って使っていないこと
    /// も確認する。
    #[test]
    fn max_kernels_use_double_fmax_and_neg_inf_bit_pattern_identity() {
        for src in [
            REDUCE_MAX_ALL_PARTIAL_F64,
            REDUCE_MAX_ALL_FINALIZE_F64,
            REDUCE_MAX_AXIS_F64,
        ] {
            assert!(src.contains("fmax("));
            assert!(!src.contains("fmaxf("), "単精度版 fmaxf が混入: {src}");
            assert!(
                src.contains("#define NEG_INF_F64 (__longlong_as_double(0xfff0000000000000LL))")
            );
            assert!(src.contains("double acc = NEG_INF_F64;"));
        }
    }

    /// カーネル 12 定数すべてが NVRTC 組み込みヘッダに含まれない
    /// `INFINITY` マクロを参照しないこと（逆戻り防止）・`#include` に
    /// 依存しないこと・`__FLT_MAX__`（イシュー #1101 で compute_121
    /// 未定義と実測済み）を使わないことを fail-closed に固定する
    /// （NVRTC は `<math.h>` を暗黙に含めない。イシュー #1893）。
    #[test]
    fn kernels_do_not_reference_nvrtc_undefined_infinity_macro() {
        for src in [
            GEMM_NAIVE_F64,
            EW_ADD_F64,
            EW_MUL_F64,
            EW_RELU_F64,
            EW_EXP_F64,
            EW_TANH_F64,
            REDUCE_SUM_ALL_PARTIAL_F64,
            REDUCE_SUM_ALL_FINALIZE_F64,
            REDUCE_SUM_AXIS_F64,
            REDUCE_MAX_ALL_PARTIAL_F64,
            REDUCE_MAX_ALL_FINALIZE_F64,
            REDUCE_MAX_AXIS_F64,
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
