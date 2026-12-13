// conv1d → relu → マスク加算 → 時間軸 max・argmax を 1 dispatch で求める融合カーネル（イシュー #5090）。
//
// 1 threadgroup = 256 スレッド = 8 simdgroup（行 4 × 列 2）が、1 バッチ n の 64 出力チャネル（o）を
// 受け持つ（後段は 32 チャネルずつ 2 回）。時間位置 t は 144 ずつのタイルで回す（1 dispatch のまま任意の T_out を扱う）。
// x は im2col せず窓として直接読む（`kidx = ci * k + j` の昇順 = eager の k-major im2col の行順）。
//
// bit 一致の対象（eager の統合 GEMM 経路。`im2col.metal::conv_cols_to_nchw_f32` と `elementwise.metal`）:
//   - acc: 0 始まりの 8×8 `simdgroup_multiply_accumulate` を K 昇順に積む。K_g は 8 の倍数なので 0 埋めの K は積まない
//   - y = acc（bias があるときだけ `+ bias`。無いとき `+ 0.0f` は足さない）
//   - z = relu(y) + mask（relu は `y > 0 ? y : 0`）
//   - pooled: NaN を読み飛ばし ±0 を区別する全順序キーの max（`reduce.metal` と同じ。全部 NaN なら -inf）
//   - arg: `z == pooled` となる最初の t。その t で `y > 0` でなければ -1
// 境界検査: 読み書きの全アクセスの前に添字と長さを手動で検査する（REQ-8）。早期 return は threadgroup で一様。

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define CPF_BM 64u
#define CPF_TG 256u
#define CPF_BN 144u
#define CPF_BK 16u
#define CPF_LDA 20u
#define CPF_LDB 148u
#define CPF_LDC 148u
#define CPF_NONE 0xFFFFFFFFu

inline bool cpf_is_nan(uint bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

inline uint cpf_key(uint bits) {
    return (bits >> 31) == 1u ? ~bits : (bits | 0x80000000u);
}

inline uint cpf_unkey(uint k) {
    return (k >> 31) == 1u ? (k & 0x7FFFFFFFu) : ~k;
}

kernel void conv1d_relu_add_max_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* mask [[buffer(3)]],
    device float* pooled [[buffer(4)]],
    device int* arg_out [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& c [[buffer(7)]],
    constant uint& t [[buffer(8)]],
    constant uint& o [[buffer(9)]],
    constant uint& k [[buffer(10)]],
    constant uint& pad [[buffer(11)]],
    constant uint& t_out [[buffer(12)]],
    constant uint& mask_o [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    constant uint& x_len [[buffer(15)]],
    constant uint& w_len [[buffer(16)]],
    constant uint& mask_len [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_i = tgid.y;
    uint co0 = tgid.x * CPF_BM;
    if (n_i >= n || co0 >= o || k == 0u) {
        return;
    }
    uint k_g = c * k;

    // A（BM×LDA）→ B（BK×LDB）の順に使い、K ループの後は C（BM×LDC）として使い回す。
    threadgroup float sh[(CPF_BM / 2u) * CPF_LDC];
    threadgroup float* tile_a = sh;
    threadgroup float* tile_b = sh + CPF_BM * CPF_LDA;
    threadgroup float* tile_c = sh;

    uint sg_row = sg / 2u;
    uint sg_col = sg % 2u;

    uint best_key[8];
    uint best_at[8];
    uint best_gate[8];
    for (uint i = 0u; i < 8u; i++) {
        best_key[i] = cpf_key(0xFF800000u);
        best_at[i] = CPF_NONE;
        best_gate[i] = 0u;
    }

    for (uint t0 = 0u; t0 < t_out; t0 += CPF_BN) {
        simdgroup_float8x8 acc[2][9];
        // acc・frag を回すループ（2・9・5 回）は完全展開し、添字を動的参照にしない。
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; r++) {
            #pragma clang loop unroll(full)
            for (uint cc = 0u; cc < 9u; cc++) {
                acc[r][cc] = simdgroup_float8x8(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < k_g; k0 += CPF_BK) {
            // A: w[co, kidx]。範囲外は 0。
            for (uint idx = tid; idx < CPF_BM * CPF_BK; idx += CPF_TG) {
                uint r = idx / CPF_BK;
                uint cc = idx % CPF_BK;
                uint co = co0 + r;
                uint kidx = k0 + cc;
                float v = 0.0f;
                if (kidx < k_g && co < o) {
                    ulong wi = (ulong)co * (ulong)k_g + (ulong)kidx;
                    if (wi < (ulong)w_len) {
                        v = w[wi];
                    }
                }
                tile_a[r * CPF_LDA + cc] = v;
            }
            // B: 窓 x[n, ci, t0 + col + j - pad]。1 行（kidx）= 1 simdgroup で、ci・j は行ごとに 1 回だけ求める。
            for (uint kk = sg; kk < CPF_BK; kk += 8u) {
                uint kidx = k0 + kk;
                bool row_ok = kidx < k_g;
                uint ci = row_ok ? (kidx / k) : 0u;
                uint j = row_ok ? (kidx % k) : 0u;
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 5u; m++) {
                    uint col = lane + 32u * m;
                    if (col < CPF_BN) {
                        float v = 0.0f;
                        uint tt = t0 + col;
                        if (row_ok && tt < t_out) {
                            int s = (int)tt + (int)j - (int)pad;
                            if (s >= 0 && (uint)s < t) {
                                ulong xi = ((ulong)n_i * (ulong)c + (ulong)ci) * (ulong)t + (ulong)s;
                                if (xi < (ulong)x_len) {
                                    v = x[xi];
                                }
                            }
                        }
                        tile_b[kk * CPF_LDB + col] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kf = 0u; kf < 2u; kf++) {
                if (k0 + kf * 8u < k_g) {
                    simdgroup_float8x8 a_frag[2];
                    simdgroup_float8x8 b_frag[9];
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 2u; r++) {
                        simdgroup_load(a_frag[r], tile_a + (sg_row * 16u + r * 8u) * CPF_LDA + kf * 8u, CPF_LDA);
                    }
                    #pragma clang loop unroll(full)
                    for (uint cc = 0u; cc < 9u; cc++) {
                        simdgroup_load(b_frag[cc], tile_b + (kf * 8u) * CPF_LDB + sg_col * 72u + cc * 8u, CPF_LDB);
                    }
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 2u; r++) {
                        #pragma clang loop unroll(full)
                        for (uint cc = 0u; cc < 9u; cc++) {
                            simdgroup_multiply_accumulate(acc[r][cc], a_frag[r], b_frag[cc], acc[r][cc]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // C は 32 行ぶんしか置けないので、行を 32 行ずつ 2 回に分けて後段へ回す（acc は 2 回の間保持する）。
        for (uint pass = 0u; pass < 2u; pass++) {
            if (sg_row / 2u == pass) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; r++) {
                #pragma clang loop unroll(full)
                for (uint cc = 0u; cc < 9u; cc++) {
                    simdgroup_store(acc[r][cc], tile_c + ((sg_row % 2u) * 16u + r * 8u) * CPF_LDC + sg_col * 72u + cc * 8u, CPF_LDC);
                }
            }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 後段: simdgroup が 4 行ずつ受け持ち、lane が t = lane + 32m を担当する。
            for (uint i = 0u; i < 4u; i++) {
                uint row = sg * 4u + i;
                uint co = co0 + pass * 32u + row;
                // co は simdgroup 内で一様なので、simd_* の一様性を壊さない。
                if (co >= o) {
                    continue;
                }
                float bv = 0.0f;
                if (has_bias != 0u) {
                    bv = bias[co];
                }
                uint local_key = cpf_key(0xFF800000u);
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 5u; m++) {
                    uint col = lane + 32u * m;
                    uint tt = t0 + col;
                    if (col < CPF_BN && tt < t_out) {
                        float v = tile_c[row * CPF_LDC + col];
                        if (has_bias != 0u) {
                            v = v + bv;
                        }
                        float r = v > 0.0f ? v : 0.0f;
                        ulong mi = ((ulong)n_i * (ulong)mask_o + (ulong)(mask_o == 1u ? 0u : co)) * (ulong)t_out + (ulong)tt;
                        float mv = (mi < (ulong)mask_len) ? mask[mi] : 0.0f;
                        uint zb = as_type<uint>(r + mv);
                        if (!cpf_is_nan(zb)) {
                            uint kz = cpf_key(zb);
                            if (kz > local_key) {
                                local_key = kz;
                            }
                        }
                    }
                }
                uint tile_key = simd_max(local_key);
                // 厳密な大なりのときだけ差し替える（タイルをまたぐ first-match を保つ）。
                if (tile_key > best_key[pass * 4u + i]) {
                    float mx = as_type<float>(cpf_unkey(tile_key));
                    uint cand = CPF_NONE;
                    uint cand_gate = 0u;
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 5u; m++) {
                        uint col = lane + 32u * m;
                        uint tt = t0 + col;
                        if (col < CPF_BN && tt < t_out && cand == CPF_NONE) {
                            float v = tile_c[row * CPF_LDC + col];
                            if (has_bias != 0u) {
                                v = v + bv;
                            }
                            float r = v > 0.0f ? v : 0.0f;
                            ulong mi = ((ulong)n_i * (ulong)mask_o + (ulong)(mask_o == 1u ? 0u : co)) * (ulong)t_out + (ulong)tt;
                            float mv = (mi < (ulong)mask_len) ? mask[mi] : 0.0f;
                            if (r + mv == mx) {
                                cand = tt;
                                cand_gate = (v > 0.0f) ? 1u : 0u;
                            }
                        }
                    }
                    uint at = simd_min(cand);
                    uint gate = simd_max((cand == at && cand != CPF_NONE) ? cand_gate : 0u);
                    best_key[pass * 4u + i] = tile_key;
                    best_at[pass * 4u + i] = at;
                    best_gate[pass * 4u + i] = gate;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        for (uint i = 0u; i < 8u; i++) {
            uint co = co0 + (i / 4u) * 32u + sg * 4u + (i % 4u);
            ulong oi = (ulong)n_i * (ulong)o + (ulong)co;
            if (co < o && oi < (ulong)n * (ulong)o) {
                pooled[oi] = as_type<float>(cpf_unkey(best_key[i]));
                arg_out[oi] = (best_at[i] != CPF_NONE && best_gate[i] != 0u) ? (int)best_at[i] : -1;
            }
        }
    }
}
