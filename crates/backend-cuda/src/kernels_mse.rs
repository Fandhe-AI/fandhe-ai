//! 平均二乗誤差（MSE）融合カーネルの CUDA C ソース（NVRTC 実行時コンパイル用の静的文字列）。
//!
//! `mse.rs` が本モジュールの 3 定数を `nvrtc::compile_ptx` に渡す。`nvcc` 事前コンパイルしないのは CUDA toolkit
//! 非搭載環境でも `cargo build --workspace` を成立させるため（`.claude/rules/deps-policy.md`）。
//!
//! forward は 2 段構成:
//!
//! 1. `mse_partial_f32`: grid-stride ループで各ブロックが `Σ(pred−target)²` を計算し、部分和 1 個を
//!    `partial[blockIdx.x]` へ書く。起動ブロック数（`mse.rs` が `min(ceil_div(numel, MSE_BLOCK_DIM),
//!    MSE_MAX_BLOCKS)` で決定）と `partial` の確保長は一致させる呼び出し元契約。ずれると
//!    `mse_finalize_f32` が無検査で境界外を読む（カーネル内では検査できない）。
//! 2. `mse_finalize_f32`: 1 ブロックで `partial`（高々 `MSE_MAX_BLOCKS` 要素）を同じ butterfly で総和し、
//!    `factor`（`Mean` は `1/n`、`Sum` は `1.0`。ホスト側で決定）を乗じて `out[0]` へ書く。
//!
//! - 決定性: `atomicAdd` は使わない（実行順依存）。同一入力・同一 grid 構成なら bit 決定的で、ブロック間は `blockIdx.x` 昇順、ブロック内は `__shfl_xor_sync` の固定 offset 列（16→1）で結合する。
//! - warp 内 butterfly: 各 warp の代表値を `__shared__ float warp_sums[8]` へ置き、warp 0 の 32 lane が
//!   `lane < 8 ? warp_sums[lane] : 0.0f` からフルマスク（`0xffffffff`）の 5 段 butterfly を行う。
//! - REQ-8: `mse_partial_f32`・`mse_backward_f32` は `idx < numel`、`mse_finalize_f32` は
//!   `idx < num_partials` の手動境界チェックを維持する（`.claude/rules/coding-rust.md`）。
//! - 意味論の正は `backend-cpu::mse`。`diff*diff` の累積に `fmaf` を用いる点は CPU の `f32::mul_add` と同じ
//!   FMA 契約統一方針だが、累積順序（CPU: 固定チャンク逐次 → チャンク間逐次結合／CUDA: grid-stride →
//!   warp butterfly → ブロック間逐次結合）は異なるため、数値突合は統一複合判定（相対誤差 1e-3 未満 または
//!   絶対誤差 1e-5 未満）で検証する（`.claude/rules/coding-rust.md`）。

/// 1 スレッドブロックあたりのスレッド数（1 次元、8 warp 分）。
/// `kernels_sgd::SGD_BLOCK_DIM`・`kernels_elementwise::EW_BLOCK_DIM` と
/// 同じ値・同じ理由（PoC 実測なしの保守的な固定値）。8 warp（256/32）は
/// 下記 `warp_sums[8]` の固定長と対応する。
pub const MSE_BLOCK_DIM: u32 = 256;

/// forward 2 段目（`mse_finalize_f32`）が単一ブロックで処理しきれる
/// `partial` の最大長（＝ forward 1 段目の起動ブロック数の上限）。
/// `mse.rs` が `min(ceil_div(numel, MSE_BLOCK_DIM), MSE_MAX_BLOCKS)` で
/// 実際の起動ブロック数を決定し、`partial` バッファをその長さで確保する
/// （冒頭コメント「forward の 2 段構成」参照）。
pub const MSE_MAX_BLOCKS: u32 = 1024;

/// forward 1 段目: 各ブロックが担当区間の `Σ(pred[i]−target[i])²` を
/// 計算し `partial[blockIdx.x]` へ書く。
///
/// `partial` の長さは呼び出し元がグリッド次元（`gridDim.x`）と一致させて
/// 確保する契約（本ファイル冒頭コメント参照）。`numel` は `pred`／
/// `target` の要素数（`int`。`mse.rs::validate_mse_len` が `i32::MAX` 範囲
/// 検査済み）。
pub const MSE_PARTIAL_F32: &str = r#"
extern "C" __global__ void mse_partial_f32(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ partial,
    int numel)
{
    __shared__ float warp_sums[WARPS_PER_BLOCK];
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    float acc = 0.0f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride) {
        float diff = pred[idx] - target[idx];
        acc = fmaf(diff, diff, acc);
    }

    #pragma unroll
    for (int offset = WARP_HALF; offset > 0; offset >>= 1) {
        acc += WARP_SHFL_XOR(acc, offset);
    }
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < WARPS_PER_BLOCK) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = WARP_HALF; offset > 0; offset >>= 1) {
            block_sum += WARP_SHFL_XOR(block_sum, offset);
        }
        if (lane == 0) {
            partial[blockIdx.x] = block_sum;
        }
    }
}
"#;

/// forward 2 段目: `partial`（`num_partials` 要素。1 ブロックのみで起動）
/// を総和し `factor` を乗じて `out[0]` へ書く。`factor` は `Mean` なら
/// `1.0 / n`、`Sum` なら `1.0`（ホスト側 `mse.rs` が決定する）。
pub const MSE_FINALIZE_F32: &str = r#"
extern "C" __global__ void mse_finalize_f32(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_partials,
    float factor)
{
    __shared__ float warp_sums[WARPS_PER_BLOCK];
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    float acc = 0.0f;
    for (int idx = threadIdx.x; idx < num_partials; idx += blockDim.x) {
        acc += partial[idx];
    }

    #pragma unroll
    for (int offset = WARP_HALF; offset > 0; offset >>= 1) {
        acc += WARP_SHFL_XOR(acc, offset);
    }
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = (lane < WARPS_PER_BLOCK) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = WARP_HALF; offset > 0; offset >>= 1) {
            block_sum += WARP_SHFL_XOR(block_sum, offset);
        }
        if (lane == 0) {
            out[0] = block_sum * factor;
        }
    }
}
"#;

/// backward: `dPred[i] = scale·(pred[i]−target[i])`（1 スレッド 1 要素。
/// `elementwise.rs` の単項カーネルと同じ 1 次元 grid・境界検査）。
/// `dTarget = −dPred` はホスト側（`mse.rs`）が呼び出し元へ計算させない
/// 契約（`backend_ops.rs::BackendOps::mse_loss_backward` doc 参照。CUDA
/// カーネルは `dPred` のみを出力し、追加のカーネル起動・デバイス確保・
/// D2H を発生させない）。
pub const MSE_BACKWARD_F32: &str = r#"
extern "C" __global__ void mse_backward_f32(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ dpred,
    int numel,
    float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dpred[idx] = scale * (pred[idx] - target[idx]);
    }
}
"#;

use crate::error::CudaError;
use crate::warp_geometry::WarpGeometry;

/// MSE forward 1 段目のレンダ済みソース（イシュー #2126）。[`WarpGeometry`] の数値 `#define` を先頭へ連結した
/// NVRTC ソースを返す。幅が CUDA 注入非対応（32 以外）なら文字列を組み立てる前に
/// `InvalidKernelConfig` で拒否する。
pub(crate) fn render_mse_partial_f32(geom: WarpGeometry) -> Result<String, CudaError> {
    Ok(format!(
        "{}{}",
        geom.render_defines(Some(MSE_BLOCK_DIM))?,
        MSE_PARTIAL_F32
    ))
}

/// MSE forward 2 段目のレンダ済みソース（イシュー #2126）。[`WarpGeometry`] の数値 `#define` を先頭へ連結した
/// NVRTC ソースを返す。幅が CUDA 注入非対応（32 以外）なら文字列を組み立てる前に
/// `InvalidKernelConfig` で拒否する。
pub(crate) fn render_mse_finalize_f32(geom: WarpGeometry) -> Result<String, CudaError> {
    Ok(format!(
        "{}{}",
        geom.render_defines(Some(MSE_BLOCK_DIM))?,
        MSE_FINALIZE_F32
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// width 32 のレンダ結果の注入 define・リテラル残存否定・境界検査維持
    /// （イシュー #2126）。`WARPS_PER_BLOCK` は `MSE_BLOCK_DIM / 32 = 8`。
    #[test]
    fn rendered_sources_inject_warp_defines_without_literals() {
        let geom = WarpGeometry::new(32).expect("32");
        assert_eq!(geom.warps_per_block(MSE_BLOCK_DIM), Some(8));
        for src in [
            render_mse_partial_f32(geom).expect("render"),
            render_mse_finalize_f32(geom).expect("render"),
        ] {
            assert!(src.starts_with("#define WARP_SIZE 32\n#define WARP_HALF 16\n"));
            assert!(src.contains("#define WARP_FULL_MASK 0xffffffffu\n"));
            assert!(src.contains("#define WARPS_PER_BLOCK 8\n"));
            let body = &src[src.find("extern \"C\"").expect("kernel")..];
            for lit in [
                "0xffffffff",
                "offset = 16",
                "[8]",
                "lane < 8",
                "% 32",
                "/ 32",
            ] {
                assert!(!body.contains(lit), "残存リテラル: {lit}");
            }
        }
        assert!(
            render_mse_partial_f32(geom)
                .expect("r")
                .contains("idx < numel")
        );
        assert!(
            render_mse_finalize_f32(geom)
                .expect("r")
                .contains("idx < num_partials")
        );
        assert!(render_mse_partial_f32(WarpGeometry::new(64).expect("64")).is_err());
    }

    /// REQ-8 境界検査・非 atomic 決定性の証跡（`backend-metal` の
    /// `mse_source_evidence.rs` と対になる CUDA 側の文字列検査。ソース
    /// が実際に NVRTC でコンパイル可能かは実機依存だが、境界検査・
    /// atomicAdd 不使用は文字列検査で機械的に固定できる）。
    #[test]
    fn mse_partial_f32_has_grid_stride_bound_check() {
        assert!(MSE_PARTIAL_F32.contains("idx < numel"));
        assert!(!MSE_PARTIAL_F32.contains("atomicAdd"));
    }

    /// grid-stride ループの添字（`idx`／`stride`）が `long long` で
    /// 宣言されていることをソース文字列に対して検査する
    /// （`kernels_softmax.rs::tests::
    /// onepass_and_twopass_loop_indices_are_declared_long_long` と同じ
    /// 理由・同じ検査パターン）。`numel` は `i32::MAX` まで許容する
    /// （`mse.rs::validate_mse_len`）ため、`int` 添字のまま `idx += stride`
    /// を続けると `numel` 近傍で signed overflow（UB）により `idx <
    /// numel` の境界チェックを迂回しうる。
    #[test]
    fn mse_partial_f32_grid_stride_loop_index_is_declared_long_long() {
        assert!(
            MSE_PARTIAL_F32.contains("long long stride = (long long)gridDim.x * blockDim.x;"),
            "stride が long long で宣言されていない"
        );
        assert!(
            MSE_PARTIAL_F32.contains(
                "for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < numel; idx += stride)"
            ),
            "idx ループ添字が long long で宣言されていない"
        );
        assert!(
            !MSE_PARTIAL_F32.contains("for (int idx = blockIdx.x * blockDim.x + threadIdx.x"),
            "grid-stride ループ添字が int へ縮退している"
        );
    }

    #[test]
    fn mse_finalize_f32_has_bound_check() {
        assert!(MSE_FINALIZE_F32.contains("idx < num_partials"));
        assert!(!MSE_FINALIZE_F32.contains("atomicAdd"));
    }

    #[test]
    fn mse_backward_f32_has_bound_check() {
        assert!(MSE_BACKWARD_F32.contains("if (idx < numel)"));
        assert!(!MSE_BACKWARD_F32.contains("atomicAdd"));
    }

    #[test]
    fn mse_kernels_use_fma_contract() {
        // `fmaf` は forward の 2 乗和累積のみ（backward は単純な乗減算
        // で FMA を要さない。`mse.rs::mse_loss_backward_f32` の
        // `scale * (p - t)` と同じ意味論）。
        assert!(MSE_PARTIAL_F32.contains("fmaf"));
    }
}
