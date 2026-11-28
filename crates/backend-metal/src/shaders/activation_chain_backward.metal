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
// 数値（イシュー #4576）: `out = g * factor(v)` を、Tape（ホスト）と **bit 一致**させるため整数演算の
// soft-f64 で再現する（`activation_chain_soft_f64.metal` の `act_*_bwd`。本ファイルの前へ連結される）。
// Tape 側は `autodiff::grad` の `sigmoid_grad_factor`／`tanh_grad_factor`（`v*(1-v)`／`1-v*v`。ホストの
// f32）に上流勾配をホストの f32 で掛け、GELU の係数は `tensor_core::scalar_op::gelu_erf_grad`（f64 の A-S erf
// と f64 `exp`。最後に 1 回 f32 へ丸める）を使う。f32 の演算も f64 の演算も浮動小数点命令を使わないので、
// GPU の flush-to-zero・FMA 縮約・`metal::precise::exp` の最終桁の差に依存しない。Sigmoid・Tanh の `v` は
// forward の出力値、GELU の `v` は前活性値 `x`。bit 一致の確認は Mac 実機（G1・G2。監査記録 §23）で、
// 本変更の時点では未検証。tolerance・判定方式は変えない。
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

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
        out[i] = as_type<float>(act_sigmoid_bwd(as_type<uint>(g[gi]), as_type<uint>(v[vi])));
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
        out[i] = as_type<float>(act_tanh_bwd(as_type<uint>(g[gi]), as_type<uint>(v[vi])));
    } else {
        out[i] = 0.0f;
    }
}

// `v` は前活性値 `x`。`gelu_erf_grad(x) = Φ(x) + x·φ(x)` をホストと同じ f64 の演算列で計算する。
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
        out[i] = as_type<float>(act_gelu_bwd(as_type<uint>(g[gi]), as_type<uint>(v[vi])));
    } else {
        out[i] = 0.0f;
    }
}
