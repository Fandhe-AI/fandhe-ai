//! 常駐チェーンの Embedding（forward・backward）の CUDA C カーネルソース（NVRTC 実行時コンパイル用の
//! 静的文字列。イシュー #4506・親 #4487。承認記録 `docs/backend-cuda-resident-stage23-launch-unsafe-audit.md`
//! §19・設計 `docs/compat-gpu-fit-entry-decision.md` §14・§17）。
//!
//! `elementwise/embedding.rs`（呼び出し元）が本モジュールの 2 定数を `nvrtc::compile_ptx` に渡し、
//! `ops.rs::CudaBackendOps` の `embedding_*_device*_tracked` 3 フックから使われる。
//!
//! # ids の扱い（承認 (ii-a)）
//! ids は f32 符号化の `[m]` で届く。CE の `ce_decode_target` と同じ形でカーネル内で復号する
//! （有限・整数・`0 <= id < V`。範囲は整数同士で比べ、`(float)V` とは比べない）。不正な id は
//! 事前に `InvalidArgument` で止めず、**値の NaN で表す**（CE と同じ前例。正規経路は
//! `upload_embedding_ids` のホスト検証が H2D より前に止める）。
//! - forward: 不正 id の行 `i` の全要素 `out[i, :]` を NaN にする。
//! - backward: ids に 1 つでも不正値があれば、grad の範囲 `[V, D]` **全体**を NaN にする
//!   （`padding_idx` の行も含む）。CUDA には Metal のような status がないため、不正 id を「どの行にも
//!   一致しない」扱いにすると勾配が黙って欠ける（A08）。失敗を値で観測させる。
//!
//! # 演算順（Tape・CPU 部品と bit 一致）
//! - forward は行の純コピー（`out[i, d] = weight[id_i * D + d]`。NaN payload・`-0.0`・inf も保存）。
//! - backward は `Var::embedding` の VJP と同じ: 1 スレッドが grad の 1 要素 `(v, d)` を担い、`f64`
//!   アキュムレータ（初期値 0）へ ids の行（j）の昇順に `g[j, d]` を加え、最後に 1 回だけ `f32` へ
//!   丸める（Tape の CUDA `scatter_add_f32`・CPU の `embedding_backward_device_core` と同順）。
//!   続いて `padding_idx` の行を `+0.0` で上書きする。乗算は現れないが、加算と丸めは非縮約 intrinsic
//!   （`__dadd_rn`・`__double2float_rn`）で明示する。`atomicAdd`・`float4`・`cp.async`・`#include`・
//!   `__trap()` は使わない（スケジューリング順に依存しない決定的な加算にする）。
//!
//! # REQ-8
//! `idx` の上限・`i < m`・`id < V` の手動境界チェックを残す（性能を理由に省略しない）。添字はすべて
//! `long long`。計算量は backward が O(V·D·m) で、性能ゲートは本イシューにない（#4509 の実機計測へ）。

/// 1 スレッドブロックあたりのスレッド数（forward・backward とも 1 スレッド 1 出力要素）。
pub const EMB_BLOCK_DIM: u32 = 256;

/// forward・backward が共有する device 関数（NaN の生成・id の復号）。ヘッダ非依存にするため
/// NaN は `__uint_as_float` で作る。
const EMB_COMMON: &str = r#"
__device__ __forceinline__ float emb_nan() { return __uint_as_float(0x7fc00000u); }

// f32 符号化された行番号の復号。不正（非有限・非整数・負・範囲外）は -1。
// 範囲判定は整数同士の比較（V を float へ変換した比較は丸めで壊れるため使わない）。
__device__ __forceinline__ int emb_decode_id(float f, int V) {
    if (!(f >= 0.0f && f < 2147483648.0f)) { return -1; }
    if (floorf(f) != f) { return -1; }
    int t = (int)f;
    return t < V ? t : -1;
}
"#;

/// forward: `out[i, d] = weight[ids[i], d]`（不正 id の行は全要素 NaN）。1 スレッド 1 出力要素。
const EMB_FWD_F32_BODY: &str = r#"
extern "C" __global__ void embedding_fwd_f32(
    const float* __restrict__ ids,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int m,
    int V,
    int D)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)m * (long long)D) { return; }
    long long i = idx / (long long)D;
    long long d = idx % (long long)D;
    int t = emb_decode_id(ids[i], V);
    if (t < 0) {
        out[idx] = emb_nan();
    } else {
        out[idx] = weight[(long long)t * (long long)D + d];
    }
}
"#;

/// backward: `out[v, d] = Σ_{j: id_j == v} g[j, d]`（f64 で j 昇順に加算し 1 回だけ f32 へ丸める）。
/// `padding_idx` の行は 0、ids に不正値があれば範囲全体が NaN。1 スレッド 1 grad 要素。
const EMB_BWD_F32_BODY: &str = r#"
extern "C" __global__ void embedding_bwd_f32(
    const float* __restrict__ ids,
    const float* __restrict__ g,
    float* __restrict__ out,
    int m,
    int V,
    int D,
    int g_transposed,
    int padding_idx)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)V * (long long)D) { return; }
    int v = (int)(idx / (long long)D);
    long long d = idx % (long long)D;
    double acc = 0.0;
    int bad = 0;
    for (int i = 0; i < m; ++i) {
        int t = emb_decode_id(ids[i], V);
        if (t < 0) { bad = 1; break; }
        if (t == v) {
            float gv = g_transposed ? g[d * (long long)m + (long long)i]
                                    : g[(long long)i * (long long)D + d];
            acc = __dadd_rn(acc, (double)gv);
        }
    }
    if (bad) {
        out[idx] = emb_nan();
    } else if (v == padding_idx) {
        out[idx] = 0.0f;
    } else {
        out[idx] = __double2float_rn(acc);
    }
}
"#;

/// forward カーネルの完全なソース（共通 device 関数 + 本体）。
pub fn render_embedding_fwd_f32() -> String {
    format!("{EMB_COMMON}{EMB_FWD_F32_BODY}")
}

/// backward カーネルの完全なソース（共通 device 関数 + 本体）。
pub fn render_embedding_bwd_f32() -> String {
    format!("{EMB_COMMON}{EMB_BWD_F32_BODY}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_keep_manual_bounds_checks_and_wide_indices() {
        let f = render_embedding_fwd_f32();
        let b = render_embedding_bwd_f32();
        // REQ-8: 手動境界チェックの維持。
        assert!(f.contains("if (idx >= (long long)m * (long long)D) { return; }"));
        assert!(b.contains("if (idx >= (long long)V * (long long)D) { return; }"));
        assert!(b.contains("i < m"));
        assert!(EMB_COMMON.contains("t < V ? t : -1"));
        assert!(!EMB_COMMON.contains("(float)V"));
        // 添字は long long。
        assert!(f.contains("long long idx"));
        assert!(b.contains("long long idx"));
        assert!(f.contains("(long long)t * (long long)D + d"));
    }

    #[test]
    fn sources_follow_deterministic_non_contracted_order() {
        let f = render_embedding_fwd_f32();
        let b = render_embedding_bwd_f32();
        for src in [&f, &b] {
            for banned in [
                "atomicAdd",
                "float4",
                "cp.async",
                "#include",
                "__trap",
                "fmaf",
            ] {
                assert!(!src.contains(banned), "{banned} は使わない");
            }
        }
        // f64 アキュムレータ・非縮約の加算と丸め。
        assert!(b.contains("double acc = 0.0;"));
        assert!(b.contains("__dadd_rn(acc, (double)gv)"));
        assert!(b.contains("__double2float_rn(acc)"));
        // 不正 id は全範囲 NaN（padding 行の 0 より先に判定する）。
        let nan = b.find("if (bad)").expect("bad");
        let pad = b.find("v == padding_idx").expect("padding");
        assert!(nan < pad);
    }
}
