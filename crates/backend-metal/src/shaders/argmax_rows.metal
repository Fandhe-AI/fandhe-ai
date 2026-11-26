// 行ごとの argmax の MSL ソース（イシュー #4376・PR #4470 レビュー指摘。常駐学習チェーンの検証が
// 分類 metrics の予測クラスだけをホストへ読み出すための部品。CPU 版は
// `backend-cpu::ops_train_chain_parts::argmax_rows_device_core`、CUDA 版は
// `backend-cuda::kernels_arg_reduce::REDUCE_ARGMAX_ROWS_F32`）。
//
// `crate::argmax_rows` が `include_str!` で取り込み、`crate::pipeline::compile_options`
// （Safe / Precise）で実行時コンパイルする。`reduce.metal`・`cross_entropy.metal` とは別ソースにして、
// 本カーネルのコンパイル失敗が既存の縮約・CE を巻き込まないようにする。
//
// # 走査契約（`BackendOps::argmax` の dim = Some(1) と同じ）
// 1 スレッド 1 行・昇順の逐次走査。NaN は除外し、±0 を同値にした単調 `uint` キー（`reduce.metal` の
// `red_arg_key`／`red_arg_is_nan` の逐語コピー）の厳密比較のみで更新する（タイは最初の添字・
// 全要素 NaN の行は添字 0）。Apple GPU は浮動小数比較で非正規化数を 0 へ潰す（#3218）ため、比較は
// 浮動小数ではなく整数キーで行う。出力は添字を `float` で書く（`c <= 2^24` は呼び出し元
// 〈`argmax_rows_plan`〉が保証し、`(float)idx` は厳密）。
//
// # REQ-8
// `s >= m` の早期 return・列ループは `a < c`・行起点は `ulong`。

#include <metal_stdlib>
using namespace metal;

inline bool am_is_nan(uint bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

inline uint am_key(uint bits) {
    uint nbits = (bits == 0x80000000u) ? 0u : bits;
    return (nbits >> 31) == 1u ? ~nbits : (nbits | 0x80000000u);
}

kernel void argmax_rows_f32(
    device const float* logits [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& m [[buffer(2)]],
    constant uint& c [[buffer(3)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= m) {
        return;
    }
    ulong base = (ulong)s * (ulong)c;
    bool has_best = false;
    uint best_key = 0u;
    uint best_idx = 0u;
    for (uint a = 0u; a < c; ++a) {
        uint bits = as_type<uint>(logits[base + (ulong)a]);
        if (am_is_nan(bits)) {
            continue;
        }
        uint key = am_key(bits);
        if (!has_best || key > best_key) {
            has_best = true;
            best_key = key;
            best_idx = a;
        }
    }
    out[s] = (float)best_idx;
}
