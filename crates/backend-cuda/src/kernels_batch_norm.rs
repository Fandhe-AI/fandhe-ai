//! BatchNorm1d／2d 順伝播カーネル（NVRTC 用の静的文字列）。設計は `docs/batch-norm-ops-design.md` §3.1
//! 「CUDA（1 warp = 1 channel）が再現すべき契約」の逐語実装。
//!
//! `kernels_layer_norm.rs` と同じく nvcc 事前コンパイルせず文字列のまま埋め込む
//! （`.claude/rules/deps-policy.md`）。LayerNorm と同じ単純方針（SMEM 常駐・`float4` ベクトル化なし）だが、
//! 縮約軸が `M = n*spatial`（チャネル方向・ストライドアクセス）である点が異なる。
//!
//! - `batch_norm_train_f32`: 1 CTA = 1 warp（32 レーン）= 1 チャネル（`grid_dim = c` の 1 対 1 マッピング。persistent block ではない）。平均 → 二パス分散 →
//!   書き出しの 3 段走査で `__shared__` を使わない。局所添字 `i in 0..M` は `batch = i/spatial`・
//!   `sp = i%spatial` に分解し `batch*(c*spatial) + ch*spatial + sp` へ写像する。`mean`／`var`（biased ÷M）は lane 0 のみが書く。
//! - `batch_norm_infer_f32`: 縮約不要（grid-stride の elementwise・`block_dim = 256`）。`ch = (idx/spatial) % c`
//!   を求め、呼び出し元保持の running stats の `mean`／`var` をそのまま使う。
//! - 上限: `n`／`c`／`spatial`／`m`／`numel` は `i32::MAX` 以下（`batch_norm.rs::validate_batch_norm_launch` が検証）。
//! - 縮約精度（`.claude/rules/coding-rust.md`）: 平均・分散とも `double` アキュムレータで `__shfl_xor_sync` の
//!   warp butterfly（offset 16→8→4→2→1。`backend-cpu::batch_norm::warp_reduce_f64` と同じ加算順序）。分散は
//!   二パス（`E[x²]−μ²` は使わない）。`mean`／`rstd` は `double` のまま保持し `x̂` 確定直前の 1 回だけ `float` へ丸める。
//!   affine は `fmaf` で明示的に融合する。
//! - REQ-8: train は `if (ch >= c) return;`（通常到達しないが fail-closed で維持）とループ添字 `i < m`、infer は
//!   `idx < numel` を手動ガードする。添字演算と train の縮約ループのカウンタ `i` は `long long`
//!   （`m` が `i32::MAX` まで許されるため `int` の `i += 32` は終端付近で符号付きオーバーフローし負の添字になる）。

/// BatchNorm1d／2d train モードカーネル（冒頭コメント参照）。
///
/// 引数: `x`（`[n, c, spatial]` 行優先平坦化済み）・`w`（`has_weight
/// == 0` なら未参照——ただし呼び出し元は必ず `c` 要素のダミーバッファ
/// を渡す。`kernels_layer_norm.rs` と同じ理由でコンパイラの predicated
/// load に対する fail-closed な境界確保）・`b`（同様）・`out`・
/// `mean_out`／`var_out`（`BatchNormTrainOutput::batch_mean`／
/// `batch_var` 用。長さ `c`）・`n`・`c`・`spatial`・`m`（`n*spatial`。
/// ホスト側で事前計算した縮約要素数）・`eps`・`has_weight`・
/// `has_bias`。
pub const BATCH_NORM_TRAIN_F32: &str = r#"
extern "C" __global__ void batch_norm_train_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    float* __restrict__ mean_out,
    float* __restrict__ var_out,
    int n,
    int c,
    int spatial,
    int m,
    float eps,
    int has_weight,
    int has_bias)
{
    int lane = threadIdx.x;
    int ch = blockIdx.x;
    if (ch >= c) {
        return;
    }

    // チャネル `ch` の局所添字 `i` を実データ添字へ写像する
    // （`backend-cpu::batch_norm::channel_index` の GPU 側複製。
    // モジュール doc comment「設計」参照）。
    #define BN_IDX(i) ((long long)((i) / spatial) * (long long)c * (long long)spatial \
                       + (long long)ch * (long long)spatial + (long long)((i) % spatial))

    // パス 1: 平均（double アキュムレータ・warp butterfly reduction）。
    double sum = 0.0;
    for (long long i = lane; i < m; i += 32) {
        sum += (double)x[BN_IDX(i)];
    }
    __syncwarp(0xffffffffu);
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    double mean = sum / (double)m;

    // パス 2: 分散（二パス。`(x-mean)^2` を double で蓄積）。
    double sq_acc = 0.0;
    for (long long i = lane; i < m; i += 32) {
        double d = (double)x[BN_IDX(i)] - mean;
        sq_acc = fma(d, d, sq_acc);
    }
    __syncwarp(0xffffffffu);
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, offset);
    }
    double var = sq_acc / (double)m;
    double rstd = 1.0 / sqrt(var + (double)eps);

    if (lane == 0) {
        mean_out[ch] = (float)mean;
        var_out[ch] = (float)var;
    }

    // パス 3: 書き出し（device メモリを再読）。`mean`／`rstd` を double
    // のまま偏差計算に使い、`x̂` を確定する直前の 1 回だけ `float` へ
    // 丸める（モジュール doc comment「縮約精度契約」参照）。
    float wv = (has_weight != 0) ? w[ch] : 1.0f;
    float bv = (has_bias != 0) ? b[ch] : 0.0f;
    for (long long i = lane; i < m; i += 32) {
        long long idx = BN_IDX(i);
        float xhat = (float)(((double)x[idx] - mean) * rstd);
        out[idx] = fmaf(xhat, wv, bv);
    }

    #undef BN_IDX
}
"#;

/// BatchNorm1d／2d eval モードカーネル（冒頭コメント参照）。統計を
/// 再計算しないため grid-stride の単純 elementwise とする。
///
/// 引数: `x`（`[n, c, spatial]` 行優先平坦化済み）・`mean`／`var`
/// （呼び出し元が保持する running stats。長さ `c`）・`w`／`b`
/// （`batch_norm_train_f32` と同じダミーバッファ契約）・`out`・`c`・
/// `spatial`・`numel`（`n*c*spatial`。`n` 自体はカーネル内で使わない
/// ため引数に含めない）・`eps`・`has_weight`・`has_bias`。
pub const BATCH_NORM_INFER_F32: &str = r#"
extern "C" __global__ void batch_norm_infer_f32(
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ var,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int c,
    int spatial,
    long long numel,
    float eps,
    int has_weight,
    int has_bias)
{
    long long stride = (long long)blockDim.x * (long long)gridDim.x;
    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < numel;
         idx += stride) {
        int ch = (int)((idx / (long long)spatial) % (long long)c);
        double rstd = 1.0 / sqrt((double)var[ch] + (double)eps);
        float xhat = (float)(((double)x[idx] - (double)mean[ch]) * rstd);
        float wv = (has_weight != 0) ? w[ch] : 1.0f;
        float bv = (has_bias != 0) ? b[ch] : 0.0f;
        out[idx] = fmaf(xhat, wv, bv);
    }
}
"#;
