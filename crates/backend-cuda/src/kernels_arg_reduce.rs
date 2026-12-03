//! `argmax`／`argmin`（`torch.argmax`／`torch.argmin` 相当）の CUDA C カーネルソース（NVRTC 用の静的文字列）。
//! `kernels_reduce.rs` と同じく nvcc/CUDA ヘッダをビルド時に要求しないよう文字列のまま埋め込む
//! （`.claude/rules/deps-policy.md`）。
//!
//! - 走査契約（`BackendOps::argmax`／`argmin` doc が正。`backend-cpu::reduction::axis_arg_reduce` と同一）:
//!   タイ（`+0.0` と `-0.0` も同値）は縮約軸上の最初の添字（argmax は `v > best`、argmin は `v < best` の
//!   厳密比較でのみ更新）。NaN は無視し、`best` 未確定なら最初の非 NaN で確定、全要素 NaN なら添字 0。
//!   走査順は決定的（軸縮約は `0..axis_len` 昇順、全軸縮約はチャンク昇順＋チャンク内昇順）で run-to-run bit 同一。
//! - 並列分割の正当化: 更新規則は浮動小数点演算を含まない純粋な順序選択（`>`／`<` の厳密比較のみ）なので、
//!   区間を分割して結合しても逐次走査と同じ添字になる（本ファイル `tests` と `arg_reduce.rs` のホストモデル
//!   テストが検証）。`sum` 等の `f64` アキュムレータ契約は不要。
//! - 全軸縮約は 2 段: `reduce_arg{max,min}_all_partial_f32` は 1 スレッドが連続チャンクを昇順走査して
//!   `pval[t]`・`pidx[t]`（グローバル添字。非 NaN が無ければ `-1`）を書き、`..._all_finalize_f32` は単一スレッド
//!   （`grid=1, block=1`）が `pidx[c] < 0` を skip して昇順・厳密比較で結合する。タイは最小添字を含むチャンクが勝つ
//!   （チャンク分割は `arg_reduce.rs::arg_all_plan`）。非決定性回避のため `atomicAdd`／`atomicMax` は使わない。
//! - NaN 判定: NVRTC は `<math.h>` を暗黙 include せず `isnan()`・`INFINITY` が未定義になりうるため、
//!   `(__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u` の bit 検査を使い、未確定は明示フラグ
//!   （`has_best`／`pidx[t] = -1`）で表して単位元を持たない。
//! - REQ-8: 手動境界チェック（`idx < total`／`t < num_chunks`／`blockIdx.x == 0 && threadIdx.x == 0`）を維持する。

/// `argmax` 単一軸縮約（`arg_reduce.rs::CudaArgReduce::run_argmax_axis_f32`
/// が起動する。`outer`／`axis_len`／`inner` は呼び出し元
/// `reduce.rs::validate_axis_layout` が `i32::MAX` 収容を検証済み）。
/// 1 スレッド 1 出力要素（`idx = o * inner + i`）が縮約軸を
/// `0..axis_len` の昇順で厳密比較のみ（`v > best`）で走査する
/// （`backend-cpu::reduction::axis_arg_reduce` と同一の決定的順序）。
pub const REDUCE_ARGMAX_AXIS_F32: &str = r#"
extern "C" __global__ void reduce_argmax_axis_f32(
    const float* __restrict__ in,
    int* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = 0;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            float v = in[src];
            if ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (!has_best || v > best_val) {
                has_best = 1;
                best_val = v;
                best_idx = (int)a;
            }
        }
        out[idx] = best_idx;
    }
}
"#;

/// 行ごとの `argmax`（`[m, c]` → `[m]`。イシュー #4376。`BackendOps::argmax_rows_device_tracked` の
/// 本体）。走査は [`REDUCE_ARGMAX_AXIS_F32`] の逐語コピー（`outer = m`・`axis_len = c`・`inner = 1`。
/// `v > best` の厳密比較のみ更新・NaN 無視・全要素 NaN は 0・昇順の逐次走査）で、違いは出力だけ:
/// 添字を `int` ではなく **`float`** で書く（出力が `DeviceBuffer<f32>` のため。`c <= 2^24` は呼び出し元
/// 〈`argmax_rows_plan`〉が保証し `(float)idx` は厳密）。1 スレッド 1 行。`s < m` の手動境界チェックを
/// 維持する（REQ-8）。
pub const REDUCE_ARGMAX_ROWS_F32: &str = r#"
extern "C" __global__ void reduce_argmax_rows_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int m,
    int c)
{
    long long s = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < (long long)m) {
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = 0;
        for (long long a = 0; a < (long long)c; a++) {
            float v = in[s * (long long)c + a];
            if ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (!has_best || v > best_val) {
                has_best = 1;
                best_val = v;
                best_idx = (int)a;
            }
        }
        out[s] = (float)best_idx;
    }
}
"#;

/// `argmin` 単一軸縮約。[`REDUCE_ARGMAX_AXIS_F32`] の逐語ミラー（`v >
/// best` を `v < best` へ反転する以外は完全同一）。
pub const REDUCE_ARGMIN_AXIS_F32: &str = r#"
extern "C" __global__ void reduce_argmin_axis_f32(
    const float* __restrict__ in,
    int* __restrict__ out,
    int outer,
    int axis_len,
    int inner)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)outer * (long long)inner;
    if (idx < total) {
        long long o = idx / inner;
        long long i = idx % inner;
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = 0;
        for (long long a = 0; a < axis_len; a++) {
            long long src = (o * (long long)axis_len + a) * (long long)inner + i;
            float v = in[src];
            if ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (!has_best || v < best_val) {
                has_best = 1;
                best_val = v;
                best_idx = (int)a;
            }
        }
        out[idx] = best_idx;
    }
}
"#;

/// `argmax` 全軸縮約 1 段目: スレッド `t` が連続チャンク `[t*chunk_len,
/// min((t+1)*chunk_len, numel))` を昇順走査し `pval[t]`／`pidx[t]`
/// （非 NaN 要素が無ければ `pidx[t] = -1`）を書く（本ファイル冒頭
/// コメント「全軸縮約の 2 段構成」参照）。`chunk_len`／`num_chunks` は
/// `arg_reduce.rs::arg_all_plan` が起動前に決定する。
pub const REDUCE_ARGMAX_ALL_PARTIAL_F32: &str = r#"
extern "C" __global__ void reduce_argmax_all_partial_f32(
    const float* __restrict__ in,
    float* __restrict__ pval,
    int* __restrict__ pidx,
    int numel,
    int chunk_len,
    int num_chunks)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < num_chunks) {
        long long start = (long long)t * (long long)chunk_len;
        long long end = start + (long long)chunk_len;
        if (end > numel) {
            end = numel;
        }
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = -1;
        for (long long i = start; i < end; i++) {
            float v = in[i];
            if ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (!has_best || v > best_val) {
                has_best = 1;
                best_val = v;
                best_idx = (int)i;
            }
        }
        pval[t] = best_val;
        pidx[t] = best_idx;
    }
}
"#;

/// `argmin` 全軸縮約 1 段目。[`REDUCE_ARGMAX_ALL_PARTIAL_F32`] の逐語
/// ミラー（`v > best` を `v < best` へ反転する以外は完全同一）。
pub const REDUCE_ARGMIN_ALL_PARTIAL_F32: &str = r#"
extern "C" __global__ void reduce_argmin_all_partial_f32(
    const float* __restrict__ in,
    float* __restrict__ pval,
    int* __restrict__ pidx,
    int numel,
    int chunk_len,
    int num_chunks)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < num_chunks) {
        long long start = (long long)t * (long long)chunk_len;
        long long end = start + (long long)chunk_len;
        if (end > numel) {
            end = numel;
        }
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = -1;
        for (long long i = start; i < end; i++) {
            float v = in[i];
            if ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (!has_best || v < best_val) {
                has_best = 1;
                best_val = v;
                best_idx = (int)i;
            }
        }
        pval[t] = best_val;
        pidx[t] = best_idx;
    }
}
"#;

/// `argmax` 全軸縮約 2 段目: 単一スレッド（`grid=1, block=1`）が
/// `pidx[c] < 0`（対応チャンクに非 NaN 要素が無かった）のチャンクを
/// skip しつつ `0..num_chunks` 昇順・厳密比較のみで結合する
/// （チャンク自体が連続・昇順のためタイは必ず最小添字が勝つ。本ファイル
/// 冒頭コメント「全軸縮約の 2 段構成」参照）。全チャンクが非 NaN 要素
/// を持たない（全要素 NaN）場合は添字 0 を書く。
pub const REDUCE_ARGMAX_ALL_FINALIZE_F32: &str = r#"
extern "C" __global__ void reduce_argmax_all_finalize_f32(
    const float* __restrict__ pval,
    const int* __restrict__ pidx,
    int* __restrict__ out,
    int num_chunks)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = 0;
        for (int c = 0; c < num_chunks; c++) {
            int idx = pidx[c];
            if (idx < 0) {
                continue;
            }
            float v = pval[c];
            if (!has_best || v > best_val) {
                has_best = 1;
                best_val = v;
                best_idx = idx;
            }
        }
        out[0] = best_idx;
    }
}
"#;

/// `argmin` 全軸縮約 2 段目。[`REDUCE_ARGMAX_ALL_FINALIZE_F32`] の逐語
/// ミラー（`v > best` を `v < best` へ反転する以外は完全同一）。
pub const REDUCE_ARGMIN_ALL_FINALIZE_F32: &str = r#"
extern "C" __global__ void reduce_argmin_all_finalize_f32(
    const float* __restrict__ pval,
    const int* __restrict__ pidx,
    int* __restrict__ out,
    int num_chunks)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int has_best = 0;
        float best_val = 0.0f;
        int best_idx = 0;
        for (int c = 0; c < num_chunks; c++) {
            int idx = pidx[c];
            if (idx < 0) {
                continue;
            }
            float v = pval[c];
            if (!has_best || v < best_val) {
                has_best = 1;
                best_val = v;
                best_idx = idx;
            }
        }
        out[0] = best_idx;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// 単一軸縮約 2 定数が境界検査・`long long` 添字・NaN bit パターン
    /// 判定を含み、argmax/argmin で厳密比較演算子（`>`／`<`）を取り違え
    /// ていないことを固定する。
    #[test]
    fn axis_kernels_have_bound_check_nan_guard_and_correct_comparator() {
        for src in [REDUCE_ARGMAX_AXIS_F32, REDUCE_ARGMIN_AXIS_F32] {
            assert!(src.contains("idx < total"));
            assert!(src.contains("long long total = (long long)outer * (long long)inner;"));
            assert!(src.contains("(__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
        assert!(REDUCE_ARGMAX_AXIS_F32.contains("v > best_val"));
        assert!(!REDUCE_ARGMAX_AXIS_F32.contains("v < best_val"));
        assert!(REDUCE_ARGMIN_AXIS_F32.contains("v < best_val"));
        assert!(!REDUCE_ARGMIN_AXIS_F32.contains("v > best_val"));
    }

    /// 全軸縮約 1 段目（partial）2 定数が境界検査・チャンク境界の
    /// クランプ・`pidx = -1` の未確定表現を含むことを固定する。
    #[test]
    fn all_partial_kernels_have_bound_check_and_unconfirmed_sentinel() {
        for src in [REDUCE_ARGMAX_ALL_PARTIAL_F32, REDUCE_ARGMIN_ALL_PARTIAL_F32] {
            assert!(src.contains("t < num_chunks"));
            assert!(src.contains("if (end > numel)"));
            assert!(src.contains("int best_idx = -1;"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
        assert!(REDUCE_ARGMAX_ALL_PARTIAL_F32.contains("v > best_val"));
        assert!(REDUCE_ARGMIN_ALL_PARTIAL_F32.contains("v < best_val"));
    }

    /// 全軸縮約 2 段目（finalize）2 定数が単一スレッドガード・`pidx < 0`
    /// skip・全チャンク未確定時の添字 0 既定を含むことを固定する。
    #[test]
    fn all_finalize_kernels_have_single_thread_guard_and_skip_sentinel() {
        for src in [
            REDUCE_ARGMAX_ALL_FINALIZE_F32,
            REDUCE_ARGMIN_ALL_FINALIZE_F32,
        ] {
            assert!(src.contains("blockIdx.x == 0 && threadIdx.x == 0"));
            assert!(src.contains("if (idx < 0)"));
            assert!(src.contains("int best_idx = 0;"));
            assert!(!src.contains("atomicAdd"));
            assert!(!src.contains("atomicMax"));
        }
        assert!(REDUCE_ARGMAX_ALL_FINALIZE_F32.contains("v > best_val"));
        assert!(REDUCE_ARGMIN_ALL_FINALIZE_F32.contains("v < best_val"));
    }

    /// argmax／argmin の 6 定数すべてが `isnan`／`INFINITY`／`#include`／
    /// `__FLT_MAX__`（NVRTC で未定義・イシュー #1893／#1101）・`double`
    /// （本カーネルは丸めを伴わない添字選択のため `f64` アキュムレータ
    /// 契約の対象外）を参照しないことを fail-closed に固定する。
    #[test]
    fn arg_reduce_kernels_avoid_nvrtc_undefined_symbols_and_double() {
        for src in [
            REDUCE_ARGMAX_AXIS_F32,
            REDUCE_ARGMIN_AXIS_F32,
            REDUCE_ARGMAX_ALL_PARTIAL_F32,
            REDUCE_ARGMIN_ALL_PARTIAL_F32,
            REDUCE_ARGMAX_ALL_FINALIZE_F32,
            REDUCE_ARGMIN_ALL_FINALIZE_F32,
        ] {
            assert!(!src.contains("isnan"), "isnan は NVRTC で未定義: {src}");
            assert!(
                !src.contains("INFINITY"),
                "INFINITY は NVRTC で未定義: {src}"
            );
            assert!(!src.contains("#include"), "ヘッダ依存を追加しない: {src}");
            assert!(
                !src.contains("__FLT_MAX__"),
                "__FLT_MAX__ は compute_121 で未定義（#1101）: {src}"
            );
            assert!(!src.contains("double"), "添字選択に double は不要: {src}");
        }
    }
}
