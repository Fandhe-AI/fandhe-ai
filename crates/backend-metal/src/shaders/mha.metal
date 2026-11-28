// 常駐チェーンの MultiheadAttention forward（イシュー #4518・親 #4488。承認記録
// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-18・§17）が使う 2 つの単純カーネル。
// ホスト側の呼び出し元は `crate::mha::MetalMha`（`ops.rs::
// multihead_attention_forward_device_impl` から呼ばれる）。ホストモデルは
// `crate::mha_device_model::permute_0213_model`。
//
// ---- なぜ別ファイルか ----
//
// MSL は `newLibraryWithSource` でファイル単位にコンパイルされる。既存のカーネルファイルへ足すと、
// 本ファイルがコンパイル不能だった場合に既存カーネルまで実行時に壊れる（承認条件 6「既存 MSL カーネルの
// 引数と挙動を変えない」に反する）ため、別ファイル・別パイプライン型にする（`pooling_backward.metal` と同方針）。
//
// ---- カーネル ----
//
// - `mha_scale_f32`: `out[i] = x[i] * scale`。Tape の `Var::mul(スカラー Leaf)`（`ew_mul_f32`）は
//   要素ごとの単一の f32 乗算で、本カーネルも同じ 1 回の乗算（融合しない）。scale は f32 のビット列を
//   `uint` で受ける（結線は `constant uint&` だけにして MT-2 の範囲に収める）。
// - `mha_permute_0213_f32`: `[d0, d1, d2, d3]` → `[d0, d2, d1, d3]` の純コピー（head 結合。
//   `[B, H, L, Dh]` → `[B, L, H, Dh]`）。GEMM の C には leading dimension が無く strided GEMM では
//   表せないため新設する。
//
// ---- REQ-8（境界検査）・競合・一様性 ----
//
// (a) 1 スレッドが出力 1 要素だけを書く（書き込み先が重ならない）。
// (b) 添字は `ulong`。`gid >= numel` の早期 return を維持する。
// (c) バリア・simdgroup 演算を持たないので、早期 return はスレッド単位でよい。
// (d) ホストは `numel >= 1` のときだけ起動し、grid は 1 以上のスレッドグループ。
// 入出力は別バッファ（ホストが重ねない）。

#include <metal_stdlib>
using namespace metal;

kernel void mha_scale_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    constant uint& scale_bits [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel) {
        return;
    }
    float scale = as_type<float>(scale_bits);
    out[(ulong)gid] = x[(ulong)gid] * scale;
}

kernel void mha_permute_0213_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& numel [[buffer(2)]],
    constant uint& d1 [[buffer(3)]],
    constant uint& d2 [[buffer(4)]],
    constant uint& d3 [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel || d1 == 0u || d2 == 0u || d3 == 0u) {
        return;
    }
    // 出力 `[d0, d2, d1, d3]` の線形 index を下位軸から分解する（ホストモデルと同一式）。
    ulong i = (ulong)gid;
    ulong x3 = i % (ulong)d3;
    i /= (ulong)d3;
    ulong x1 = i % (ulong)d1;
    i /= (ulong)d1;
    ulong x2 = i % (ulong)d2;
    i /= (ulong)d2;
    ulong x0 = i;
    ulong s = (((x0 * (ulong)d1 + x1) * (ulong)d2 + x2) * (ulong)d3) + x3;
    dst[(ulong)gid] = src[s];
}
