// 記録と再生の小カーネル。起動側は `crate::replay_small`、ホスト逐語モデルは `replay_small_model.rs`。
//
// - 配置: 1 スレッド 1 出力要素の 1 次元ディスパッチ。早期 return は `gid >= total` の 1 形だけ。
// - REQ-8: 読み書きの添字は `ulong` で組み、各バッファの終端（`*_end`。要素単位の実長）と比べてから触る。
//   範囲違反は書かずに `status[0]` へ relaxed store（`context.rs::encode_with_status` が token へ回収する）。
// - 数値: コピー系は `uint` のまま運びビットを保つ。dropout 系は乗算 1 回だけ（fma・fast-math なし）。
// - threadgroup memory・barrier・simdgroup は使わない。

#include <metal_stdlib>
using namespace metal;

kernel void replay_transpose_f32(
    device const uint* src [[buffer(0)]],
    device uint* out [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant uint& p [[buffer(4)]],
    constant uint& q [[buffer(5)]],
    constant uint& src_off [[buffer(6)]],
    constant uint& out_off [[buffer(7)]],
    constant uint& src_end [[buffer(8)]],
    constant uint& out_end [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (p == 0u || q == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong qp = (ulong)q * (ulong)p;
    ulong b = (ulong)gid / qp;
    ulong rem = (ulong)gid % qp;
    ulong qi = rem / (ulong)p;
    ulong pi = rem % (ulong)p;
    ulong s = (ulong)src_off + (b * (ulong)p + pi) * (ulong)q + qi;
    ulong o = (ulong)out_off + (ulong)gid;
    if (o >= (ulong)out_end || s >= (ulong)src_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    out[o] = src[s];
}

// mask が 0（-0 を含む）の位置は +0、それ以外は src * mask。
kernel void replay_concat_dropout_f32(
    device const float* src [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& w_total [[buffer(6)]],
    constant uint& col_off [[buffer(7)]],
    constant uint& a_off [[buffer(8)]],
    constant uint& mask_off [[buffer(9)]],
    constant uint& out_off [[buffer(10)]],
    constant uint& a_end [[buffer(11)]],
    constant uint& mask_end [[buffer(12)]],
    constant uint& out_end [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (width == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong n = (ulong)gid / (ulong)width;
    ulong j = (ulong)gid % (ulong)width;
    ulong midx = n * (ulong)w_total + (ulong)col_off + j;
    ulong s = (ulong)a_off + (ulong)gid;
    ulong mi = (ulong)mask_off + midx;
    ulong o = (ulong)out_off + midx;
    if (o >= (ulong)out_end || s >= (ulong)a_end || mi >= (ulong)mask_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    float m = mask[mi];
    float v = 0.0f;
    // 0 判定はビットで行う（浮動小数の比較は非正規化数を 0 とみなし、ホスト側の `m == 0.0` とずれる）。
    if ((as_type<uint>(m) & 0x7fffffffu) != 0u) {
        v = src[s] * m;
    }
    out[o] = v;
}

// g * mask のみ（+0 の上書きはしない）。
kernel void replay_split_dropout_bwd_f32(
    device const float* g [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& w_total [[buffer(6)]],
    constant uint& col_off [[buffer(7)]],
    constant uint& a_off [[buffer(8)]],
    constant uint& mask_off [[buffer(9)]],
    constant uint& out_off [[buffer(10)]],
    constant uint& a_end [[buffer(11)]],
    constant uint& mask_end [[buffer(12)]],
    constant uint& out_end [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (width == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong n = (ulong)gid / (ulong)width;
    ulong j = (ulong)gid % (ulong)width;
    ulong idx = n * (ulong)w_total + (ulong)col_off + j;
    ulong gi = (ulong)a_off + idx;
    ulong mi = (ulong)mask_off + idx;
    ulong o = (ulong)out_off + (ulong)gid;
    if (o >= (ulong)out_end || gi >= (ulong)a_end || mi >= (ulong)mask_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    out[o] = g[gi] * mask[mi];
}

kernel void replay_fill_rows_u32(
    device uint* dst [[buffer(0)]],
    device atomic_uint* status [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    constant uint& start [[buffer(3)]],
    constant uint& dst_end [[buffer(4)]],
    constant uint& value_bits [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    ulong o = (ulong)start + (ulong)gid;
    if (o >= (ulong)dst_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    dst[o] = value_bits;
}

// 出力 [out_rows, out_cols] の先頭 copy_rows x copy_cols を src から写し、残りは 0。
kernel void replay_pad_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* out [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant uint& out_cols [[buffer(4)]],
    constant uint& copy_rows [[buffer(5)]],
    constant uint& copy_cols [[buffer(6)]],
    constant uint& src_ld [[buffer(7)]],
    constant uint& src_off [[buffer(8)]],
    constant uint& out_off [[buffer(9)]],
    constant uint& src_end [[buffer(10)]],
    constant uint& out_end [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (out_cols == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong r = (ulong)gid / (ulong)out_cols;
    ulong c = (ulong)gid % (ulong)out_cols;
    ulong o = (ulong)out_off + (ulong)gid;
    if (o >= (ulong)out_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint v = 0u;
    if (r < (ulong)copy_rows && c < (ulong)copy_cols) {
        ulong s = (ulong)src_off + r * (ulong)src_ld + c;
        if (s >= (ulong)src_end) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
            return;
        }
        v = src[s];
    }
    out[o] = v;
}
