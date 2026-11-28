// 常駐学習チェーンの活性化 backward（Sigmoid・Tanh・GELU 誤差関数版。イシュー #4522・親 #4488）。
//
// 承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-15（新設シェーダー・区分 (i)・
// 新規 `unsafe` 0・u32 引数・view 起点は offset 引数で渡す。`ew_relu_mask_select_f32` と同型）。
// 起動側は `activation_chain.rs`。
//
// 契約（§11.1 の (a)〜(d)）:
// - (a) 1 スレッドが出力 1 要素だけを書く。
// - (b) 添字は `ulong`。`gid >= numel` は早期 return し、`g_off + gi < g_end`・`v_off + idx < v_end` を
//   検査する（REQ-8。範囲外は 0 を書く）。
// - (c) barrier・threadgroup memory・simd 演算を使わない。
// - (d) ホストは `numel >= 1` のときだけ起動し、grid を 1 以上にする。
//
// 数値: `out = g * factor(v)`。`factor` を f32 で確定してから 1 回だけ `g` を掛ける（FMA 縮約しない。
// 下の `#pragma clang fp contract(off)`。前例 `adam.metal`・`linalg.metal`）。Tape 側は
// `autodiff::grad` の `sigmoid_grad_factor`／`tanh_grad_factor`（`v*(1-v)`／`1-v*v`）に上流勾配を掛ける。
// Sigmoid・Tanh の `v` は forward の出力値、GELU の `v` は前活性値 `x`。
// GELU の係数は `tensor_core::scalar_op::gelu_erf_grad`（f64 の A-S erf と f64 `exp`）と同じ式構造・
// 同じ係数を f32 で計算する。MSL には `double` が無いため bit 一致しない見込みで、
// 実測後に REQ-2 統一複合判定へ切り替える候補（未実測。判定は緩めない）。
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

// `scalar_op_source.rs::unary_prelude(Gelu)` と同じ本体（crate 境界による意図的複製。
// 一致は `activation_device_model.rs` の単体テスト `backward_erf_helper_matches_scalar_op_source_prelude`が空白を正規化して固定する）。
inline float scalar_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = metal::precise::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t + -1.453152027f) * t + 1.421413741f) * t + -0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * metal::precise::exp(-ax * ax);
    return sign * y;
}

// 論理 `(rows, cols)` の要素 `i` に対応する `g` の格納位置（`g_transposed != 0` なら格納
// `[cols, rows]` を転置して読む）。呼び出し側が `cols != 0u` を検査してから呼ぶ（0 除算の回避）。
inline ulong chain_g_index(ulong i, uint rows, uint cols, uint g_transposed, uint g_off) {
    if (g_transposed != 0u) {
        ulong r_l = i / (ulong)cols;
        ulong c_l = i % (ulong)cols;
        return (ulong)g_off + c_l * (ulong)rows + r_l;
    }
    return (ulong)g_off + i;
}

kernel void chain_sigmoid_bwd_f32(
    device const float* g [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rows_l [[buffer(4)]],
    constant uint& cols_l [[buffer(5)]],
    constant uint& g_transposed [[buffer(6)]],
    constant uint& g_off [[buffer(7)]],
    constant uint& v_off [[buffer(8)]],
    constant uint& g_end [[buffer(9)]],
    constant uint& v_end [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel || cols_l == 0u) {
        return;
    }
    ulong i = (ulong)gid;
    ulong gi = chain_g_index(i, rows_l, cols_l, g_transposed, g_off);
    ulong vi = (ulong)v_off + i;
    if (gi < (ulong)g_end && vi < (ulong)v_end) {
        float vv = v[vi];
        float factor = vv * (1.0f - vv);
        out[i] = g[gi] * factor;
    } else {
        out[i] = 0.0f;
    }
}

kernel void chain_tanh_bwd_f32(
    device const float* g [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rows_l [[buffer(4)]],
    constant uint& cols_l [[buffer(5)]],
    constant uint& g_transposed [[buffer(6)]],
    constant uint& g_off [[buffer(7)]],
    constant uint& v_off [[buffer(8)]],
    constant uint& g_end [[buffer(9)]],
    constant uint& v_end [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel || cols_l == 0u) {
        return;
    }
    ulong i = (ulong)gid;
    ulong gi = chain_g_index(i, rows_l, cols_l, g_transposed, g_off);
    ulong vi = (ulong)v_off + i;
    if (gi < (ulong)g_end && vi < (ulong)v_end) {
        float vv = v[vi];
        float factor = 1.0f - vv * vv;
        out[i] = g[gi] * factor;
    } else {
        out[i] = 0.0f;
    }
}

// `v` は前活性値 `x`。`gelu_erf_grad(x) = Φ(x) + x·φ(x)` を f32 で計算する。
kernel void chain_gelu_bwd_f32(
    device const float* g [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    constant uint& rows_l [[buffer(4)]],
    constant uint& cols_l [[buffer(5)]],
    constant uint& g_transposed [[buffer(6)]],
    constant uint& g_off [[buffer(7)]],
    constant uint& v_off [[buffer(8)]],
    constant uint& g_end [[buffer(9)]],
    constant uint& v_end [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel || cols_l == 0u) {
        return;
    }
    ulong i = (ulong)gid;
    ulong gi = chain_g_index(i, rows_l, cols_l, g_transposed, g_off);
    ulong vi = (ulong)v_off + i;
    if (gi < (ulong)g_end && vi < (ulong)v_end) {
        float x = v[vi];
        float cdf = 0.5f * (1.0f + scalar_erf_f32(x * 0.70710678f));
        float pdf = 0.3989422804f * metal::precise::exp(-0.5f * x * x);
        float factor = cdf + x * pdf;
        out[i] = g[gi] * factor;
    } else {
        out[i] = 0.0f;
    }
}
