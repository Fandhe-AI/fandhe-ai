//! LayerNorm 順伝播カーネル（NVRTC 実行時コンパイル用の静的文字列）。ソースは `nvcc`
//! 事前コンパイルせず文字列のまま埋め込む（`.claude/rules/deps-policy.md`）。
//!
//! # 設計
//!
//! `kernels_rmsnorm.rs` の persistent block・SMEM 常駐・`float4` ベクトル化は採用しない。
//! 1 CTA = 1 warp（32 レーン）が 1 行を担当し、grid 次元 = `rows` の 1 対 1 マッピングで、
//! 平均 → 分散 → 書き出しの 3 段に分ける（`__shared__` は使わない）。LayerNorm は 2 回の
//! 縮約を要し RMSNorm のような 1 パス化ができないため。persistent grid・occupancy 予算に
//! 基づく最適化は後続の性能課題として `docs/norm-ops-design.md` に切り出している。
//! `rows` は `i32::MAX` 以下（`validate_layer_norm_launch` がホスト側で検証。CUDA の grid.x
//! 上限は `2^31-1` のため 1 対 1 マッピングでも起動できる）。
//!
//! # 縮約精度契約（`.claude/rules/coding-rust.md`）
//!
//! 平均・分散とも `double` アキュムレータ（`__shfl_xor_sync` の warp butterfly reduction。
//! `kernels_rmsnorm.rs` と同じ）。分散は二パス（`Σ(x−μ)²/N`。`E[x²]−μ²` は使わない。
//! `docs/norm-ops-design.md`）。
//!
//! # REQ-8 境界検査
//!
//! `i < hidden`（grid-stride ループの手動ガード）。ループ添字は `long long`（`row_base`）で
//! `rows * hidden` のオーバーフローを避ける。

/// LayerNorm 順伝播カーネル（単一カーネル。冒頭コメント参照）。
///
/// 引数: `x`（`[rows, hidden]` 行優先）・`w`（`has_weight == 0` なら
/// 未参照——ただし呼び出し元は必ず `hidden` 要素のダミーバッファを渡す。
/// Metal 側 `rmsnorm.rs` と同じ理由でコンパイラの条件式最適化に対する
/// fail-closed な境界確保）・`b`（同様）・`out`・`rows`・`hidden`・
/// `eps`・`has_weight`・`has_bias`（`mean`／`var` はカーネル内で
/// `hidden` による直接除算（`double`）で導出する。冒頭コメント
/// 「縮約精度契約」参照）。
pub const LAYER_NORM_F32: &str = r#"
extern "C" __global__ void layer_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows,
    int hidden,
    float eps,
    int has_weight,
    int has_bias)
{
    int lane = threadIdx.x;
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    long long row_base = (long long)row * (long long)hidden;
    const float* x_row = x + row_base;
    float* out_row = out + row_base;

    // `mean`／`var` は `hidden` による直接除算で求める（事前丸めした
    // 逆数 `1/hidden` との積ではない。codex-review 指摘:
    // `x=[1e30f;49]` のような一様行で `sum * (1.0/hidden)` は 2 回の
    // 丸め〈逆数の丸め・乗算の丸め〉が複合し、本来 0 であるべき偏差
    // `x-mean` が巨大な非ゼロ値になり出力を歪める。IEEE 754 の除算は
    // 単一の正しく丸められた演算のため、`sum` が `hidden` 個の同一値の
    // 和である場合に丸め誤差を持ち込まない。CPU 側 `eval::
    // row_ln_stats`／`backend-cpu::layer_norm::layer_norm_row` と同じ
    // 契約）。

    // パス 1: 平均（double アキュムレータ）。
    double sum = 0.0;
    for (long long i = lane; i < hidden; i += 32) {
        sum += (double)x_row[i];
    }
    __syncwarp(0xffffffffu);
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    double mean = sum / (double)hidden;

    // パス 2: 分散（二パス。`(x-mean)^2` を double で蓄積）。
    double sq_acc = 0.0;
    for (long long i = lane; i < hidden; i += 32) {
        double d = (double)x_row[i] - mean;
        sq_acc = fma(d, d, sq_acc);
    }
    __syncwarp(0xffffffffu);
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, offset);
    }
    double var = sq_acc / (double)hidden;
    double rstd = 1.0 / sqrt(var + (double)eps);

    // パス 3: 書き出し（device メモリを再読）。`mean`／`rstd` を double の
    // まま偏差計算に使い、`x̂` を確定する直前の 1 回だけ `float` へ丸める
    // （codex-review 指摘: 事前に `mean` を `float` へ丸めると `x` の値域が
    // `float` 仮数精度限界〈`2^24` 付近〉に達する入力で `x̂` が大きく
    // 歪む）。affine は `fmaf` で明示的に融合する（`.claude/rules/
    // coding-rust.md` の FMA 契約統一。CPU/Metal/ホスト参照実装と揃える）。
    for (long long i = lane; i < hidden; i += 32) {
        float xhat = (float)(((double)x_row[i] - mean) * rstd);
        float wv = (has_weight != 0) ? w[i] : 1.0f;
        float bv = (has_bias != 0) ? b[i] : 0.0f;
        out_row[i] = fmaf(xhat, wv, bv);
    }
}
"#;
