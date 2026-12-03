//! gather／scatter（`torch.gather`／`torch.scatter`／`torch.scatter_add` 相当）と one-hot の
//! CUDA C カーネルソース（NVRTC 用の静的文字列）。
//!
//! `gather_scatter.rs` が 4 定数を `nvrtc::compile_ptx` へ渡す。`kernels_reduce.rs` と同じく nvcc/CUDA ヘッダを
//! ビルド時に要求しないよう文字列のまま埋め込む（`.claude/rules/deps-policy.md`）。意味論・決定的集約契約は
//! CPU 参照実装（`backend-cpu::gather_scatter`。`fandhe_ai_tensor_core::ScatterReduce` doc が正）に従う。
//!
//! - 共通（gather／scatter 系）: 出力位置 1 個 = 1 スレッドで、`idx`（出力 flat 添字）を `out_shape` の末尾軸から
//!   `%`／`/=` で剥がして即使う。座標配列を持たない（rank 上限なし）。添字演算は `long long`（`i32::MAX` 近傍対策）。
//! - [`GATHER_F32`]: `index[idx]` を読み、`dim` 軸の座標だけをそれに差し替えて `in_strides` へ畳み込み `input` を読む。
//!   範囲外添字は `ops.rs` が起動前に検査済みだが、REQ-8 の縦深防御としてカーネル内でも検査し `0.0f` を書く。
//! - [`SCATTER_OVERWRITE_F32`]／[`SCATTER_ADD_F32`]: 出力 shape は `input.shape()` と恒等で `out[idx]`／`input[idx]` は
//!   同一位置。`dim` 以外の座標が `index_shape[a]` 以上なら寄与なしで `input[idx]` が残る（`scatter_out_shape` の
//!   `idx_s <= in_s` に対応）。`j ∈ [0, index_shape[dim])` を昇順に走査して `dim_coord` に一致する要素を上書き
//!   （最後の一致が残る）または `double` アキュムレータへ逐次加算する（CPU の走査順と一致する根拠は
//!   `gather_scatter.rs` のモジュール doc）。
//! - [`ONE_HOT_F32`]（**非微分演算**）: 座標展開なしで `row = idx / num_classes`・`c = idx % num_classes` だけで決まる。
//! - REQ-8: 全カーネルで `idx < numel` を維持する（末尾ブロック対策。`.claude/rules/coding-rust.md`）。

/// 1 スレッドブロックあたりのスレッド数（4 カーネル共通。
/// `kernels_reduce::REDUCE_BLOCK_DIM`・`kernels_elementwise::EW_BLOCK_DIM`
/// と同じ値・同じ理由）。
pub const GATHER_SCATTER_BLOCK_DIM: u32 = 256;

/// `torch.gather` 相当（本ファイル冒頭コメント参照）。
pub const GATHER_F32: &str = r#"
extern "C" __global__ void gather_f32(
    const float* __restrict__ in,
    const int* __restrict__ index,
    float* __restrict__ out,
    const int* __restrict__ out_shape,
    const int* __restrict__ in_strides,
    int rank,
    int dim,
    int numel,
    int in_dim_size)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        int index_val = index[idx];
        if (index_val >= 0 && index_val < in_dim_size) {
            long long rem = idx;
            long long in_flat = 0;
            for (int a = rank - 1; a >= 0; a--) {
                long long axis_size = (long long)out_shape[a];
                long long c = rem % axis_size;
                rem /= axis_size;
                long long coord = (a == dim) ? (long long)index_val : c;
                in_flat += coord * (long long)in_strides[a];
            }
            out[idx] = in[in_flat];
        } else {
            // 範囲外添字（呼び出し元 `ops.rs` が起動前にホスト側で検査
            // 済みのため通常到達しない。REQ-8 の縦深防御として境界外
            // 読み出しを回避し安全側の値を書く）。
            out[idx] = 0.0f;
        }
    }
}
"#;

/// `torch.scatter`（上書き）相当（本ファイル冒頭コメント参照）。
pub const SCATTER_OVERWRITE_F32: &str = r#"
extern "C" __global__ void scatter_overwrite_f32(
    const float* __restrict__ input,
    const int* __restrict__ index,
    const float* __restrict__ src,
    float* __restrict__ out,
    const int* __restrict__ out_shape,
    const int* __restrict__ index_shape,
    const int* __restrict__ index_strides,
    int rank,
    int dim,
    int numel)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        long long rem = idx;
        long long index_base = 0;
        long long dim_coord = 0;
        bool in_range = true;
        for (int a = rank - 1; a >= 0; a--) {
            long long axis_size = (long long)out_shape[a];
            long long c = rem % axis_size;
            rem /= axis_size;
            if (a == dim) {
                dim_coord = c;
            } else if (c >= (long long)index_shape[a]) {
                in_range = false;
                break;
            } else {
                index_base += c * (long long)index_strides[a];
            }
        }

        float result = input[idx];
        if (in_range) {
            long long dim_len = (long long)index_shape[dim];
            long long dim_stride = (long long)index_strides[dim];
            for (long long j = 0; j < dim_len; j++) {
                long long p = index_base + j * dim_stride;
                if ((long long)index[p] == dim_coord) {
                    result = src[p];
                }
            }
        }
        out[idx] = result;
    }
}
"#;

/// `torch.scatter_add` 相当（`double` アキュムレータ・本ファイル冒頭
/// コメント「決定的集約契約」参照。`.claude/rules/coding-rust.md`
/// 「勾配の長軸縮約」節と同じ精度規律: 要素を `double` へ昇格してから
/// 逐次加算し、最後に 1 回だけ `(float)` へ downcast する）。
pub const SCATTER_ADD_F32: &str = r#"
extern "C" __global__ void scatter_add_f32(
    const float* __restrict__ input,
    const int* __restrict__ index,
    const float* __restrict__ src,
    float* __restrict__ out,
    const int* __restrict__ out_shape,
    const int* __restrict__ index_shape,
    const int* __restrict__ index_strides,
    int rank,
    int dim,
    int numel)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        long long rem = idx;
        long long index_base = 0;
        long long dim_coord = 0;
        bool in_range = true;
        for (int a = rank - 1; a >= 0; a--) {
            long long axis_size = (long long)out_shape[a];
            long long c = rem % axis_size;
            rem /= axis_size;
            if (a == dim) {
                dim_coord = c;
            } else if (c >= (long long)index_shape[a]) {
                in_range = false;
                break;
            } else {
                index_base += c * (long long)index_strides[a];
            }
        }

        double acc = (double)input[idx];
        if (in_range) {
            long long dim_len = (long long)index_shape[dim];
            long long dim_stride = (long long)index_strides[dim];
            for (long long j = 0; j < dim_len; j++) {
                long long p = index_base + j * dim_stride;
                if ((long long)index[p] == dim_coord) {
                    acc += (double)src[p];
                }
            }
        }
        out[idx] = (float)acc;
    }
}
"#;

/// `torch.nn.functional.one_hot`／`tf.one_hot` 相当（**非微分演算**。
/// イシュー #1755）。出力 flat 添字 `idx` から `row = idx / num_classes`・
/// `c = idx % num_classes` を導出し（座標展開・ストライド計算が不要な
/// 単純な整数除算・剰余のみで済む——`gather`／`scatter` と異なり出力の
/// 末尾軸が常に連続 `num_classes` 個の one-hot 行であるため）、
/// `out[idx] = (index[row] == c) ? 1.0f : 0.0f` を書く。`index` の値が
/// `[0, num_classes)` 範囲内であることは呼び出し元（`ops.rs`）がホスト
/// 側で検査済みだが、REQ-8 の縦深防御としてカーネル内でも範囲外添字を
/// 検査し、範囲外なら該当行を全て `0.0f` にする（該当行内のどの `c` に
/// も一致しないため実質的に等価だが、明示的な安全策として記述する）。
pub const ONE_HOT_F32: &str = r#"
extern "C" __global__ void one_hot_f32(
    const int* __restrict__ index,
    float* __restrict__ out,
    int num_classes,
    int numel)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        long long row = idx / num_classes;
        long long c = idx % num_classes;
        int index_val = index[row];
        out[idx] = (index_val >= 0 && index_val < num_classes && (long long)index_val == c)
            ? 1.0f
            : 0.0f;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// 3 ソースいずれも REQ-8 の境界検査（`idx < numel`）を維持している
    /// ことの機械検証（`kernels_reduce.rs`／`kernels_scalar_op.rs` と
    /// 同型の文字列テスト）。
    #[test]
    fn all_kernels_include_bounds_check() {
        for src in [
            GATHER_F32,
            SCATTER_OVERWRITE_F32,
            SCATTER_ADD_F32,
            ONE_HOT_F32,
        ] {
            assert!(
                src.contains("if (idx < numel)"),
                "kernel source must retain the idx < numel bounds check: {src}"
            );
        }
    }

    /// `scatter_add_f32` のみ `double` アキュムレータ・1 回限りの `(float)`
    /// downcast を持つ（`.claude/rules/coding-rust.md` の精度契約）。
    #[test]
    fn scatter_add_uses_double_accumulator_and_single_downcast() {
        assert!(SCATTER_ADD_F32.contains("double acc = (double)input[idx];"));
        assert!(SCATTER_ADD_F32.contains("acc += (double)src[p];"));
        assert!(SCATTER_ADD_F32.contains("out[idx] = (float)acc;"));
        // `scatter_overwrite_f32`／`gather_f32` は丸めを伴わない単純代入
        // のため `double` を使わない。
        assert!(!SCATTER_OVERWRITE_F32.contains("double"));
        assert!(!GATHER_F32.contains("double"));
        assert!(!ONE_HOT_F32.contains("double"));
    }

    /// gather は範囲外 index 値を（REQ-8 の縦深防御として）安全側の
    /// `0.0f` へ書く分岐を持つ。
    #[test]
    fn gather_has_out_of_range_fallback() {
        assert!(GATHER_F32.contains("out[idx] = 0.0f;"));
    }

    /// scatter 系 2 カーネルは非 `dim` 軸の範囲外座標（`scatter_out_shape`
    /// が許容する `idx_s <= in_s` の隙間）を `in_range = false` で検出し、
    /// `input[idx]`（恒等コピー）へフォールバックする。
    #[test]
    fn scatter_kernels_handle_out_of_range_non_dim_axis() {
        for src in [SCATTER_OVERWRITE_F32, SCATTER_ADD_F32] {
            assert!(src.contains("in_range = false"));
        }
    }

    /// 添字演算は `long long`（`i32::MAX` 近傍でのオーバーフロー回避。
    /// イシュー #1675 の教訓を踏襲）。
    #[test]
    fn all_kernels_use_long_long_for_flat_index_arithmetic() {
        for src in [
            GATHER_F32,
            SCATTER_OVERWRITE_F32,
            SCATTER_ADD_F32,
            ONE_HOT_F32,
        ] {
            assert!(src.contains("long long idx"));
        }
    }
}
