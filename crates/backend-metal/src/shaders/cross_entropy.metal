// CrossEntropy（mean）部品の MSL ソース（イシュー #4365。常駐学習チェーンの CE を Metal で
// 動かす。CPU 版は `backend-cpu::ops_train_chain_parts`、CUDA 版は #4364）。
//
// `crate::cross_entropy` が `include_str!` で取り込み、`crate::pipeline::compile_options`
// （Safe / Precise。FMA を勝手に作らない）で実行時コンパイルする。
//
// # 演算順（CPU 参照へ逐語で揃える。縮約のひな形にしない理由）
//
// `mse.metal`・`nll.metal`・`softmax.metal` の simdgroup 総和・butterfly・底 2 指数への変換は
// 結合順や演算が CPU 参照と変わる。本カーネルは CPU 部品の順序を 1 スレッド 1 行で写す。
//   - 行最大: 初期値 -inf から NaN 伝播 max の左畳み込み（MSL 組み込みの max 系関数は使わない）
//   - `sum += exp(v - mx)` を列順に f32 で逐次加算、`lse = mx + log(sum)`、行損失 `lse - row[t]`
//   - 行損失を行順に f32 で逐次加算し `/ (float)m`（逆数乗算にしない）
//   - backward: `e = exp(v - mx)` を書きながら逐次和 → 各要素 `/= sum` → `[t] -= 1` → `*= scale`
//     （`v - mx < -80` の非目標要素だけは非正規化数の flush を避ける 2^64 退避経路。下記本体のコメント参照）
// `exp`／`log` がホスト libm と bit 一致する保証はないため、bit 一致は要件にせず REQ-2 複合判定で
// 検証する（`tests/cross_entropy_device_parity.rs`）。
//
// # forward の 2 段構成
//   1. `ce_row_loss_f32`: 1 スレッド 1 行。長さ `m` の作業バッファへ行損失を書く（並列）。
//   2. `ce_finalize_f32`: 1 threadgroup・1 スレッドが行順に加算して `out[0]` を書く（決定的）。
//
// # REQ-8（手動境界チェックを省略しない）
//   - 全カーネルで `s >= m` の早期 return、列ループは `j < c`、行起点は `ulong`。
//   - target はデバイスバッファ由来の外部値。`as_type<uint>` の bit 列だけで復号し、不正値では
//     logits を索引しない。Apple GPU は浮動小数比較で非正規化数を 0 へ潰す（#3218）ため、
//     浮動小数のまま整数判定する形式の比較は使わない。
//
// # 不正 target の失敗通知
// 不正 target の行は `status[0]` へ 1 を relaxed store（atomic は store のみ。fetch 系は不使用）し、
// 出力へ NaN を書く（未書き込みを残さない）。ホスト側は同期完了後に `status` を読み、非 0 なら
// 当該トークンへ `InvalidArgument` を登録する（`context.rs::encode_with_status`）。

#include <metal_stdlib>
using namespace metal;

// 定数は bit 列から作る（NaN／inf のリテラルや `INFINITY` マクロの扱いに依存しない）。
inline float ce_neg_inf() { return as_type<float>(0xFF800000u); }
inline float ce_nan() { return as_type<float>(0x7FC00000u); }

// bit 列で NaN 判定する（浮動小数比較の非正規化数・fast-math 経路に依存しない）。
inline bool ce_is_nan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }

// `autodiff::eval::nan_propagating_max` の写し。
inline float ce_nan_max(float a, float b) {
    if (ce_is_nan(a) || ce_is_nan(b)) {
        return ce_nan();
    }
    return a > b ? a : b;
}

// target（f32 符号化のクラス添字）の復号。有効なら true と `idx`（< c）。
// 規則は CPU 契約（有限・整数・0 <= t < C。-0.0 は 0 として受理）と一致させる。
// 比較は uint 同士（c を float へ丸めて比べない。C > 2^24 の丸め対策）。
// Rust モデル: `cross_entropy_model.rs::decode_target_model`。
inline bool ce_decode_target(float tf, uint c, thread uint &idx) {
    uint b = as_type<uint>(tf);
    if ((b & 0x7FFFFFFFu) == 0u) {
        idx = 0u;
        return c > 0u;
    }
    if ((b & 0x80000000u) != 0u) {
        return false;
    }
    uint e = (b >> 23) & 0xFFu;
    if (e == 255u || e < 127u) {
        return false;
    }
    uint shift = e - 127u;
    if (shift >= 31u) {
        return false;
    }
    uint mant = (b & 0x007FFFFFu) | 0x00800000u;
    uint v;
    if (shift >= 23u) {
        v = mant << (shift - 23u);
    } else {
        uint frac_mask = (1u << (23u - shift)) - 1u;
        if ((mant & frac_mask) != 0u) {
            return false;
        }
        v = mant >> (23u - shift);
    }
    if (v >= c) {
        return false;
    }
    idx = v;
    return true;
}

kernel void ce_row_loss_f32(
    device const float* logits [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* row_loss [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant uint& c [[buffer(5)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= m) {
        return;
    }
    uint t = 0u;
    if (!ce_decode_target(targets[s], c, t)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        row_loss[s] = ce_nan();
        return;
    }
    ulong base = (ulong)s * (ulong)c;
    float mx = ce_neg_inf();
    for (uint j = 0u; j < c; ++j) {
        mx = ce_nan_max(mx, logits[base + (ulong)j]);
    }
    float sum = 0.0f;
    for (uint j = 0u; j < c; ++j) {
        sum += exp(logits[base + (ulong)j] - mx);
    }
    float lse = mx + log(sum);
    row_loss[s] = lse - logits[base + (ulong)t];
}

kernel void ce_finalize_f32(
    device const float* row_loss [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& m [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) {
        return;
    }
    float total = 0.0f;
    for (ulong s = 0; s < (ulong)m; ++s) {
        total += row_loss[s];
    }
    out[0] = total / (float)m;
}

kernel void ce_backward_f32(
    device const float* logits [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* dlogits [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant uint& c [[buffer(5)]],
    constant uint& scale_bits [[buffer(6)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= m) {
        return;
    }
    ulong base = (ulong)s * (ulong)c;
    uint t = 0u;
    if (!ce_decode_target(targets[s], c, t)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        for (uint j = 0u; j < c; ++j) {
            dlogits[base + (ulong)j] = ce_nan();
        }
        return;
    }
    float scale = as_type<float>(scale_bits);
    float mx = ce_neg_inf();
    for (uint j = 0u; j < c; ++j) {
        mx = ce_nan_max(mx, logits[base + (ulong)j]);
    }
    float sum = 0.0f;
    for (uint j = 0u; j < c; ++j) {
        float e = exp(logits[base + (ulong)j] - mx);
        dlogits[base + (ulong)j] = e;
        sum += e;
    }
    // 最終書き出し。`e / sum` が f32 の非正規化数になる要素（`x = v - mx` が約 -87.3 未満）は、
    // 非正規化数を 0 へ潰す環境（Apple GPU。#3218）では大きな有限 `scale`（例 1e38）を掛けても
    // 0 のままになり、CPU の `(e / sum) * scale`（≒ 0.08）と食い違う。そこで `x < -80` の非目標要素は
    // 2^64 を掛けた指数 `exp(x + 64*ln2)` を正規数域で計算し、`scale` を掛けてから 2^-64 を掛けて戻す
    // （中間値を非正規化域へ落とさない。丸めは CPU と bit 一致しないが REQ-2 複合判定の範囲。tolerance は不変）。
    // 目標要素・`x >= -80`・NaN（比較が偽）は従来どおり CPU 参照と同じ演算順。
    // 2^64 = exp(64 * ln 2)。指数側のシフト量は戻す倍率 2^-64 と一致させる（e^64 ではない）。
    float shift_ln2_64 = 44.361419555836500f;  // 64 * ln(2)
    float pow2_m64 = as_type<float>(0x1F800000u);  // 2^-64
    float pow2_p85 = as_type<float>(0x6A000000u);  // 2^85（exp を 2^-149 単位の整数へ換算する倍率）
    for (uint j = 0u; j < c; ++j) {
        float xj = logits[base + (ulong)j] - mx;
        // 退避条件は「指数自体が非正規化域に近い（x < -80）」または「指数は正規数でも `sum` で割った商が
        // 非正規化域に入りうる（e < sum * 1e-30）」。後者は `sum` が大きい行（例 2048 個の 0 と -80）で効く。
        // 退避経路は x <= 0 なら常に安全（exp(x + 64 ln2) <= e^44.4）。NaN は比較が偽で通常経路へ。
        if (j != t && (xj < -80.0f || dlogits[base + (ulong)j] < sum * 1.0e-30f)) {
            float ex = exp(xj + shift_ln2_64);
            float q = ex / sum;
            // CPU は `e = exp(x)` を f32（非正規化域では 2^-149 単位の最近接偶数）へ丸め、`e / sum` をもう一度
            // f32 へ丸める。`n` は丸めた `e` の 2^-149 単位の個数で、商が 0 に丸まる条件は
            // `n * 2^-149 / sum <= 2^-150`（ちょうど半分は偶数丸めで 0）= `n <= sum / 2`。
            float n = rint(ex * pow2_p85);
            if (!isfinite(scale) && n <= 0.5f * sum) {
                // 非有限 `scale`（±inf）では後段の 2^-64 で戻せない。CPU は二段丸めの結果がゼロの要素に
                // `0 * inf = NaN` を出すため、同じ判定を再現して 0 に `scale` を掛ける。
                dlogits[base + (ulong)j] = ce_nan();  // 0 * (±inf／NaN) は常に NaN
            } else if (!isfinite(scale)) {
                dlogits[base + (ulong)j] = q * scale;  // 商は f32 の非ゼロ（±inf または NaN 伝播）
            } else {
                dlogits[base + (ulong)j] = (q * scale) * pow2_m64;
            }
        } else {
            dlogits[base + (ulong)j] /= sum;
            if (j == t) {
                dlogits[base + (ulong)j] -= 1.0f;
            }
            dlogits[base + (ulong)j] *= scale;
        }
    }
}
