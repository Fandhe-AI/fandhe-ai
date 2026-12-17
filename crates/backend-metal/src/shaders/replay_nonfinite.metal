// 再生の非有限検査。指数部のビットだけで判定する（float の比較は FTZ・MathMode に左右されるため使わない）。
// 区間 s0〜s3 を連結した添字空間の 1 要素を 1 スレッドが読む。非有限なら flags へカテゴリのビットを OR する。
// 区間の位置・長さはホストが検査済みで、`len*` と `total` の範囲外は読まない（REQ-8）。
#include <metal_stdlib>
using namespace metal;

kernel void replay_nonfinite_or_u32(
    device const uint* s0 [[buffer(0)]],
    device const uint* s1 [[buffer(1)]],
    device const uint* s2 [[buffer(2)]],
    device const uint* s3 [[buffer(3)]],
    device atomic_uint* flags [[buffer(4)]],
    constant uint& total [[buffer(5)]],
    constant uint& len0 [[buffer(6)]],
    constant uint& len1 [[buffer(7)]],
    constant uint& len2 [[buffer(8)]],
    constant uint& len3 [[buffer(9)]],
    constant uint& bits0 [[buffer(10)]],
    constant uint& bits1 [[buffer(11)]],
    constant uint& bits2 [[buffer(12)]],
    constant uint& bits3 [[buffer(13)]],
    constant uint& ran_bit [[buffer(14)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    uint v;
    uint b;
    uint i = gid;
    if (i < len0) {
        v = s0[i];
        b = bits0;
    } else {
        i -= len0;
        if (i < len1) {
            v = s1[i];
            b = bits1;
        } else {
            i -= len1;
            if (i < len2) {
                v = s2[i];
                b = bits2;
            } else {
                i -= len2;
                if (i >= len3) {
                    return;
                }
                v = s3[i];
                b = bits3;
            }
        }
    }
    if ((v & 0x7f800000u) == 0x7f800000u) {
        atomic_fetch_or_explicit(flags, b, memory_order_relaxed);
    }
    if (gid == 0u && ran_bit != 0u) {
        atomic_fetch_or_explicit(flags, ran_bit, memory_order_relaxed);
    }
}
