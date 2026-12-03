//! 負対数尤度損失（`NLLLoss`）融合カーネルの CUDA C カーネルソース（NVRTC 用の静的文字列）。
//!
//! `nll.rs` が 3 定数を `nvrtc::compile_ptx` へ渡す。`kernels_mse.rs` と同じく nvcc/CUDA ヘッダを
//! ビルド時に要求しないよう文字列のまま埋め込む（`.claude/rules/deps-policy.md`）。
//! - forward（`nll_partial_f32` → `nll_finalize_f32`）: `kernels_mse.rs` と同じ 2 段 reduction だが、縮約対象は
//!   要素ではなく**サンプル**（`n_samples = outer*inner`・1 サンプル = 1 スレッド）。各サンプル `s` は
//!   `targets[s]` を読み `−input[(o·C+t)·inner+i]` を加算する（`o = s/inner`, `i = s%inner`）。
//!   `C`・`inner`・`outer` はホストから渡す。
//! - 決定性: `atomicAdd` を使わず、ブロック間は `blockIdx.x` 昇順の逐次結合、ブロック内は `__shfl_xor_sync` の
//!   固定 offset 列（`kernels_mse.rs` と同じ）。
//! - backward（`nll_backward_f32`）: 1 サンプル 1 スレッドで `dinput[(o·C+t)·inner+i] = −scale` を書く。
//!   書き込み添字 `idx = o·C·inner + t·inner + i` は `(o, t, i)` から一意に復元できるため衝突せず `atomicAdd` 不要。
//!   呼び出し元 `nll.rs::run_nll_backward_f32` が `dinput` を `alloc_zeroed_f32` でゼロ初期化してから起動する契約で、ターゲット位置以外は `0.0`。
//! - REQ-8: `nll_partial_f32`・`nll_backward_f32` は `idx < n_samples`、`nll_finalize_f32` は `idx < num_partials` の
//!   手動境界チェックを維持する。`t`（`targets[idx]`）の範囲（`0 <= t < num_classes`）はホスト側
//!   `nll.rs::validate_nll_buffers` が検証するが、カーネルも添字算出の前に自分で検査する（ホスト検証を迂回する経路が
//!   生じても範囲外読み書きへ波及させない縦深防御）。範囲外 `t` は寄与ゼロ（forward はスキップ・backward は書かない）。
//! - 意味論の正: `backend-cpu::nll`（`crates/backend-cpu/src/nll.rs`）・`fandhe_ai_autodiff::eval::nll_loss`。
//!   累積順序が CPU と異なるため、バックエンド間の突合は統一複合判定（相対誤差 1e-3 未満または絶対誤差 1e-5 未満。
//!   `.claude/rules/coding-rust.md`）で行う。

/// 1 スレッドブロックあたりのスレッド数（`kernels_mse::MSE_BLOCK_DIM`
/// と同値・同じ理由）。
pub const NLL_BLOCK_DIM: u32 = 256;

/// forward 2 段目（`nll_finalize_f32`）が単一ブロックで処理しきれる
/// `partial` の最大長（`kernels_mse::MSE_MAX_BLOCKS` と同値・同じ理由）。
pub const NLL_MAX_BLOCKS: u32 = 1024;

/// forward 1 段目: 各ブロックが担当区間の `Σ −input[(o·C+t)·inner+i]`
/// を計算し `partial[blockIdx.x]` へ書く（`kernels_mse::MSE_PARTIAL_F32`
/// のサンプル版。縮約対象は `numel` ではなく `n_samples = outer*inner`）。
pub const NLL_PARTIAL_F32: &str = r#"
extern "C" __global__ void nll_partial_f32(
    const float* __restrict__ input,
    const int* __restrict__ targets,
    float* __restrict__ partial,
    int outer,
    int num_classes,
    int inner,
    int n_samples)
{
    __shared__ float warp_sums[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = 0.0f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n_samples; idx += stride) {
        int o = (int)(idx / inner);
        int i = (int)(idx % inner);
        int t = targets[idx];
        // REQ-8: `t` の手動境界検査（モジュール冒頭コメント参照）。
        // ホスト側 `validate_nll_buffers` が事前拒否する契約のため
        // 通常到達しないが、範囲外 `t` は寄与ゼロとして安全側へ倒す。
        if (t < 0 || t >= num_classes) {
            continue;
        }
        long long input_idx = ((long long)o * num_classes + t) * inner + i;
        acc -= input[input_idx];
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
        float block_sum = (lane < 8) ? warp_sums[lane] : 0.0f;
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

/// forward 2 段目: `partial`（`num_partials` 要素。1 ブロックのみで
/// 起動）を総和し `factor` を乗じて `out[0]` へ書く
/// （`kernels_mse::MSE_FINALIZE_F32` と同一構造）。
pub const NLL_FINALIZE_F32: &str = r#"
extern "C" __global__ void nll_finalize_f32(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int num_partials,
    float factor)
{
    __shared__ float warp_sums[8];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    float acc = 0.0f;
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
        float block_sum = (lane < 8) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_xor_sync(0xffffffff, block_sum, offset);
        }
        if (lane == 0) {
            out[0] = block_sum * factor;
        }
    }
}
"#;

/// backward: `dInput[(o·C+t)·inner+i] = −scale`（1 スレッド 1 サンプル。
/// `dinput` は呼び出し元が `alloc_zeroed_f32` で事前ゼロ初期化済み。
/// モジュール冒頭「backward の書き込み一意性」参照）。
pub const NLL_BACKWARD_F32: &str = r#"
extern "C" __global__ void nll_backward_f32(
    const int* __restrict__ targets,
    float* __restrict__ dinput,
    int outer,
    int num_classes,
    int inner,
    int n_samples,
    float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_samples) {
        int o = idx / inner;
        int i = idx % inner;
        int t = targets[idx];
        // REQ-8: `t` の手動境界検査（モジュール冒頭コメント参照）。
        // ホスト側 `validate_nll_buffers` が事前拒否する契約のため
        // 通常到達しないが、範囲外 `t` は書き込みなしとして安全側へ
        // 倒す（`dinput` はゼロ初期化済みのため当該位置は `0.0` のまま
        // 残る）。
        if (t >= 0 && t < num_classes) {
            long long input_idx = ((long long)o * num_classes + t) * inner + i;
            dinput[input_idx] = -scale;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// REQ-8 境界検査・非 atomic 決定性・`long long` grid-stride 添字の
    /// 証跡（`kernels_mse.rs::tests` と同型の文字列検査）。
    #[test]
    fn nll_partial_f32_has_grid_stride_bound_check() {
        assert!(NLL_PARTIAL_F32.contains("idx < n_samples"));
        assert!(!NLL_PARTIAL_F32.contains("atomicAdd"));
        assert!(NLL_PARTIAL_F32.contains("long long stride = (long long)gridDim.x * blockDim.x;"));
        assert!(NLL_PARTIAL_F32.contains(
            "for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n_samples; idx += stride)"
        ));
    }

    #[test]
    fn nll_finalize_f32_has_bound_check() {
        assert!(NLL_FINALIZE_F32.contains("idx < num_partials"));
        assert!(!NLL_FINALIZE_F32.contains("atomicAdd"));
    }

    #[test]
    fn nll_backward_f32_has_bound_check() {
        assert!(NLL_BACKWARD_F32.contains("if (idx < n_samples)"));
        assert!(!NLL_BACKWARD_F32.contains("atomicAdd"));
    }

    /// `t`（`targets[idx]`）の手動境界検査（`0 <= t < num_classes`）がカーネルソース自身に含まれることを確認する
    /// （`nll_partial_f32_has_grid_stride_bound_check`／`nll_backward_f32_has_bound_check` と同型の文字列検査）。
    #[test]
    fn nll_partial_f32_has_target_bound_check() {
        assert!(NLL_PARTIAL_F32.contains("if (t < 0 || t >= num_classes)"));
    }

    #[test]
    fn nll_backward_f32_has_target_bound_check() {
        assert!(NLL_BACKWARD_F32.contains("if (t >= 0 && t < num_classes)"));
    }
}
