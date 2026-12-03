//! 累積和／累積積（`torch.cumsum`／`torch.cumprod` 相当）の CUDA C ソース（NVRTC 実行時
//! コンパイル用の静的文字列）。`scan.rs` が 2 定数を `nvrtc::compile_ptx` に渡す。
//! ソースは `nvcc` 事前コンパイルせず文字列のまま埋め込む（`.claude/rules/deps-policy.md`）。
//!
//! # lane 逐次 scan（ブロック内並列化しない理由）
//!
//! [`fandhe_ai_tensor_core::BackendOps::cumsum`]／`cumprod` の数値契約は、lane（`dim` 以外の
//! 軸の組）ごとに `f64` アキュムレータを持ち `dim` 添字昇順に逐次計算し、各ステップの出力は
//! アキュムレータを `f32` へ downcast したスナップショットとする、というもので、
//! `backend-cpu::scan` と bit 完全一致する必要がある。Hillis–Steele や work-efficient scan は
//! 結合順序が変わるため使えない。「1 スレッド = 1 lane・`axis_len` 方向は当該スレッド内で
//! 逐次」とし、lane 数が少ない形状（1-D 入力等）では並列度が出ない（既知の制約。
//! `.claude/rules/out-of-scope-tracking.md` 対象）。
//!
//! # 数値方式
//!
//! `double acc`（cumsum は 0.0、cumprod は 1.0 から）を `axis_len` 回のループで更新し、各
//! ステップ即座に `out[idx] = (float)acc` を書く（読み戻さない）。native `double` 演算の
//! 加算のみ／乗算のみの連鎖で FMA 縮約の余地がなく、`backend-cpu::scan` と bit 完全一致する。
//!
//! # REQ-8（境界検査）
//!
//! `gid`（lane 番号）が `lanes` 未満かを検査してから処理する。添字計算は `long long`。

/// 1 スレッドブロックあたりのスレッド数（`kernels_gather_scatter::
/// GATHER_SCATTER_BLOCK_DIM` と同じ値・同じ理由）。
pub const SCAN_BLOCK_DIM: u32 = 256;

/// 累積和カーネル（本ファイル冒頭コメント参照）。
///
/// - `x`／`out`: `outer * axis_len * inner` 要素（呼び出し元が
///   `contiguous()` で稠密化した入力）
/// - `lanes = outer * inner`: `gid < lanes` の境界検査対象
/// - `axis_len`: `dim` 軸のサイズ（逐次ループの反復回数）
/// - `inner`: `dim` より後ろの軸の積（lane の flat 添字 `gid` を
///   `o = gid / inner`・`i = gid % inner` へ分解するための除数）
pub const CUMSUM_F32: &str = r#"
extern "C" __global__ void cumsum_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int lanes,
    int axis_len,
    int inner)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)lanes) {
        return;
    }
    long long o = gid / (long long)inner;
    long long i = gid % (long long)inner;
    double acc = 0.0;
    for (int a = 0; a < axis_len; a++) {
        long long idx = (o * (long long)axis_len + (long long)a) * (long long)inner + i;
        acc = acc + (double)x[idx];
        out[idx] = (float)acc;
    }
}
"#;

/// 累積積カーネル（本ファイル冒頭コメント参照）。[`CUMSUM_F32`] と
/// 同じ lane 分解・境界検査だが、アキュムレータは `1.0` から開始し
/// 積を蓄積する。
pub const CUMPROD_F32: &str = r#"
extern "C" __global__ void cumprod_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int lanes,
    int axis_len,
    int inner)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)lanes) {
        return;
    }
    long long o = gid / (long long)inner;
    long long i = gid % (long long)inner;
    double acc = 1.0;
    for (int a = 0; a < axis_len; a++) {
        long long idx = (o * (long long)axis_len + (long long)a) * (long long)inner + i;
        acc = acc * (double)x[idx];
        out[idx] = (float)acc;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// REQ-8: 両カーネルとも `gid >= lanes` の境界検査を持つ。
    #[test]
    fn kernels_have_req8_boundary_check() {
        assert!(CUMSUM_F32.contains("if (gid >= (long long)lanes)"));
        assert!(CUMPROD_F32.contains("if (gid >= (long long)lanes)"));
    }

    /// 数値契約: `double` アキュムレータを使い、`float acc` は使わない
    /// （`f64` 相当の精度規律。`.claude/rules/coding-rust.md`）。
    #[test]
    fn kernels_use_double_accumulator_not_float() {
        assert!(CUMSUM_F32.contains("double acc = 0.0;"));
        assert!(CUMPROD_F32.contains("double acc = 1.0;"));
        assert!(!CUMSUM_F32.contains("float acc"));
        assert!(!CUMPROD_F32.contains("float acc"));
    }

    /// 各ステップで即座に `out[idx]` へ書く（downcast 後の値を読み
    /// 戻さない契約の機械的裏付け: `out[idx]` の代入が各ループ本体に
    /// 1 回ずつ現れる）。
    #[test]
    fn kernels_write_output_every_step() {
        assert_eq!(CUMSUM_F32.matches("out[idx] = (float)acc;").count(), 1);
        assert_eq!(CUMPROD_F32.matches("out[idx] = (float)acc;").count(), 1);
    }

    /// 関数名が `scan.rs::CudaScan::new` の `load_function` 呼び出しと
    /// 一致する。
    #[test]
    fn kernel_function_names_match_expected() {
        assert!(CUMSUM_F32.contains("__global__ void cumsum_f32("));
        assert!(CUMPROD_F32.contains("__global__ void cumprod_f32("));
    }
}
