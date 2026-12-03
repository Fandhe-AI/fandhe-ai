//! f16 WMMA GEMM の CUDA C++ カーネルソース（NVRTC 実行時コンパイル用の静的文字列）。
//!
//! 設計は `docs/cuda-tensor-core-design.md`（方式 A: WMMA C++ API・f16 入力 `m16n16k16` fragment・f32 アキュムレート）。
//! `gemm_wmma.rs` が [`WMMA_F16`] を `nvrtc::compile_ptx` に渡す。`nvcc` 事前コンパイルしないのは CUDA toolkit
//! 非搭載環境でもビルドを成立させるため（`.claude/rules/deps-policy.md`）。`<mma.h>` の実行時 include 解決は
//! 実機でのみ確認できる。知見は `docs/cuda-tensor-core-knowledge.md`。
//!
//! - 命令: sm_121（GB10）は WMMA／`mma.sync` を維持し `tcgen05`／`wgmma` を要求しない。`nvcuda::wmma::fragment`／
//!   `load_matrix_sync`／`mma_sync`／`store_matrix_sync` がソース内に実在することを `mod tests` で固定する。
//! - タイル構成: ブロックタイル = warp タイル = fragment タイル = `m16n16k16`（1 ブロック = 1 warp = 32 スレッド、
//!   fragment 1 個）に縮小して索引演算を最小化している。レジスタブロッキング・ダブルバッファ・ベクトル化ロード・
//!   2×2 warp 化は #63 の課題。
//! - 境界検査（REQ-8。省略禁止）: A／B の guarded load は `(gr < m && gc < k)`／`(gr < k && gc < n)` を満たさない要素をゼロ充填し、エピローグの guarded store は
//!   `(gr < m && gc < n)` のみ `c` へ書く。ホスト側 `CudaWmmaGemm::run_f16` は起動前に `gemm::validate_gemm_dims`
//!   （i32 インデックス積ガード含む）を必ず先行させる。
//! - `ldm`: `load_matrix_sync`（half）は 8 の倍数、`store_matrix_sync`（f32）は 4 の倍数が必要。共有メモリタイル行幅を
//!   16 に固定して両方を満たす（バンクコンフリクト低減のパディングは #63）。ベースポインタは 32 バイト境界が必要なため
//!   `as_tile`／`bs_tile`／`cs_tile` に `__align__(32)` を明示する（省略すると misaligned address で起動失敗や誤演算になりうる）。
//! - 数値契約: f16 入出力・f32 アキュムレートで `kernels::NAIVE_F16`／`TILED_F16` と同方針（`.claude/rules/coding-rust.md`）。

/// WMMA fragment 次元（`m16n16k16`。設計メモ 4.1 節）。
///
/// ホスト側（`gemm_wmma.rs`）のブロック次元・グリッド次元計算はこの値を
/// 唯一の真実源として参照する。カーネルソース側の `#define WMMA_M/N/K` と
/// 値が一致することを本ファイル末尾の `mod tests` で検証する
/// （`kernels.rs::tile_constant_matches_kernel_source_define` と同じ方針）。
pub const WMMA_TILE: u32 = 16;

/// f16 WMMA GEMM（f16 入出力・f32 アキュムレート）。
///
/// 1 ブロック = 1 warp（32 スレッド）= C の `WMMA_TILE x WMMA_TILE`
/// 部分行列を 1 個の `m16n16k16` fragment で計算する（本ファイル冒頭
/// ドキュメントコメント「タイル構成」参照。設計メモ 4.2 節候補値からの
/// 意図的な縮小）。
pub const WMMA_F16: &str = r#"
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

extern "C" __global__ void gemm_wmma_f16(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ c,
    int m, int n, int k)
{
    // ブロック = 1 warp（32 スレッド）が C の WMMA_M x WMMA_N タイル 1 個を
    // 担当する（本ファイル冒頭ドキュメントコメント「タイル構成」参照）。
    int tile_row = blockIdx.y;
    int tile_col = blockIdx.x;
    int row0 = tile_row * WMMA_M;
    int col0 = tile_col * WMMA_N;
    int lane = threadIdx.x; // 0..31（1 ブロック = 1 warp）

    // A/B の K タイルを一時保持する共有メモリ。行幅を fragment 次元と
    // 同じ 16 要素に固定するため、load_matrix_sync（half, ldm 8 の倍数
    // 要件）と store_matrix_sync（f32, ldm 4 の倍数要件）を追加パディング
    // なしで同時に満たす（本ファイル冒頭ドキュメントコメント「ldm 制約」）。
    __shared__ __align__(32) __half as_tile[WMMA_M][WMMA_K];
    __shared__ __align__(32) __half bs_tile[WMMA_K][WMMA_N];
    __shared__ __align__(32) float cs_tile[WMMA_M][WMMA_N];

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    // 桁溢れしない num_k_tiles 計算（kernels.rs::TILED_F32 と同じ方針。
    // k==0 の場合はループを回さずアキュムレータ 0 のまま以降へ進む）。
    int num_k_tiles = (k > 0) ? (k - 1) / WMMA_K + 1 : 0;
    for (int t = 0; t < num_k_tiles; ++t) {
        int k0 = t * WMMA_K;

        // REQ-8: A タイルの guarded load（WMMA_M x WMMA_K = 256 要素を
        // 32 スレッドで分担、1 スレッドあたり 8 要素）。範囲外は 0 充填。
        for (int idx = lane; idx < WMMA_M * WMMA_K; idx += 32) {
            int r = idx / WMMA_K;
            int c_ = idx % WMMA_K;
            int gr = row0 + r;
            int gc = k0 + c_;
            as_tile[r][c_] = (gr < m && gc < k) ? a[gr * k + gc] : __float2half(0.0f);
        }
        // REQ-8: B タイルの guarded load（WMMA_K x WMMA_N = 256 要素）。
        for (int idx = lane; idx < WMMA_K * WMMA_N; idx += 32) {
            int r = idx / WMMA_N;
            int c_ = idx % WMMA_N;
            int gr = k0 + r;
            int gc = col0 + c_;
            bs_tile[r][c_] = (gr < k && gc < n) ? b[gr * n + gc] : __float2half(0.0f);
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, &as_tile[0][0], WMMA_K);
        wmma::load_matrix_sync(b_frag, &bs_tile[0][0], WMMA_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        __syncthreads();
    }

    wmma::store_matrix_sync(&cs_tile[0][0], acc_frag, WMMA_N, wmma::mem_row_major);
    __syncthreads();

    // REQ-8: エピローグの guarded store。末尾タイルでは row0+r/col0+c_ が
    // m/n を超える要素が発生しうるため、範囲内の要素のみグローバル C へ
    // 書き戻す（範囲外書き込みを発生させない）。
    for (int idx = lane; idx < WMMA_M * WMMA_N; idx += 32) {
        int r = idx / WMMA_N;
        int c_ = idx % WMMA_N;
        int gr = row0 + r;
        int gc = col0 + c_;
        if (gr < m && gc < n) {
            c[gr * n + gc] = __float2half(cs_tile[r][c_]);
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// `WMMA_TILE`（Rust 側の「唯一の真実源」宣言）が `WMMA_F16` の CUDA
    /// ソース文字列内の `#define WMMA_M/N/K` と食い違わないことを検査する
    /// （`kernels.rs::tile_constant_matches_kernel_source_define` と同じ
    /// 方針。値の不一致はコンパイルエラーにならず誤った積和結果を静かに
    /// 生成しうるため CI 上で機械検出する）。
    #[test]
    fn wmma_tile_constant_matches_kernel_source_defines() {
        for dim in ["M", "N", "K"] {
            let expected = format!("#define WMMA_{dim} {WMMA_TILE}");
            assert!(
                WMMA_F16.contains(&expected),
                "WMMA_F16 の `#define WMMA_{dim}` が Rust 側の WMMA_TILE 定数（{WMMA_TILE}）と一致しません"
            );
        }
    }

    /// TASK-11.3（tensor core 命令使用の証跡）を兼ねる: WMMA C++ API の
    /// 主要識別子（fragment 宣言・ロード／積和／ストア関数）がソース文字列
    /// 内に実在することをロックする。これにより将来の書き換えで tensor
    /// core 命令が誤って除去された場合に検出できる。
    #[test]
    fn wmma_f16_source_uses_wmma_instructions() {
        for needle in [
            "#include <mma.h>",
            "wmma::fragment",
            "wmma::load_matrix_sync",
            "wmma::mma_sync",
            "wmma::store_matrix_sync",
            "wmma::fill_fragment",
        ] {
            assert!(
                WMMA_F16.contains(needle),
                "WMMA_F16 に tensor core 命令 `{needle}` が見つかりません"
            );
        }
    }

    /// REQ-8: A/B タイルロード・エピローグ store の手動境界チェック
    /// （guarded load／guarded store）がソースから除去されていないことを
    /// ロックする（`kernels.rs` の REQ-8 テスト方針と同様、性能最適化を
    /// 理由に境界検査が省略される回帰を防ぐ）。
    #[test]
    fn wmma_f16_source_retains_req8_boundary_guards() {
        for needle in ["gr < m && gc < k", "gr < k && gc < n", "gr < m && gc < n"] {
            assert!(
                WMMA_F16.contains(needle),
                "WMMA_F16 に REQ-8 境界チェック `{needle}` が見つかりません"
            );
        }
    }
}
