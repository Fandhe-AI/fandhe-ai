// 3 枝の embedding gather 融合順伝播（イシュー #5184）。1 dispatch で、表 `table[V, C]` から ids で直接
// gather した x に対し、最大 3 枝の conv1d → relu → マスク加算 → 時間軸 max・argmax を求める。
//
// 数値の正は `conv_pool_fused.metal::conv1d_relu_add_max_f32`。A タイル・MMA ループ・後段（z・pooled・arg）は
// その逐語の写しで、変えたのは次の 5 点だけ: (1) 枝の選択と枝ごとのパラメータ (2) B タイルを
// `table[decode(ids[n, s]) * C + ci]` から読む（値は bit のコピー） (3) 出力先 (4) 一致数の集計を後段へ追加
// (5) t ループ後の bits（当たり表）の後処理。タイル定数・K の塊の順・first-match・全順序キーは不変。
//
// 出力（配置は tensor-core `multi_forward_layout`）: pooled `[N, ΣO]`、info `[3, N, ΣO]`（u32 のビット列。
// 面 0 = arg、面 1 = 一致数、面 2 = 有効ビット）、bits（語の書き手は (枝, n, 塊) の 1 threadgroup だけ）。
// 境界検査（REQ-8）: 添字は ulong。ids・表・params・出力の読み書きの前に長さと照らす。不正な id と範囲違反は
// status に 1 を立て、その要素を NaN にする（書き込み先が範囲外なら書かない）。早期 return は threadgroup で一様。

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

// 枝ごとのパラメータ表（u32）の並び。`replay_c3_fused_model::PARAM_STRIDE` と一致させる。
#define RC3_PS 13u
#define RC3_P_O 0u
#define RC3_P_K 1u
#define RC3_P_PAD 2u
#define RC3_P_TOUT 3u
#define RC3_P_MASKO 4u
#define RC3_P_HASBIAS 5u
#define RC3_P_WLEN 6u
#define RC3_P_MASKLEN 7u
#define RC3_P_BLK 8u
#define RC3_P_COL 9u
#define RC3_P_BITS 10u
#define RC3_P_WPR 11u
#define RC3_P_BIASLEN 12u

inline bool cpf_is_nan(uint bits) {
    return ((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u;
}

inline uint cpf_key(uint bits) {
    return (bits >> 31) == 1u ? ~bits : (bits | 0x80000000u);
}

inline uint cpf_unkey(uint k) {
    return (k >> 31) == 1u ? (k & 0x7FFFFFFFu) : ~k;
}

inline bool rc3_decode_id(float tf, uint c, thread uint &idx) {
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

kernel void embed_conv_pool_multi_forward(
    device const float* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device const float* w0 [[buffer(2)]],
    device const float* b0 [[buffer(3)]],
    device const float* m0 [[buffer(4)]],
    device const float* w1 [[buffer(5)]],
    device const float* b1 [[buffer(6)]],
    device const float* m1 [[buffer(7)]],
    device const float* w2 [[buffer(8)]],
    device const float* b2 [[buffer(9)]],
    device const float* m2 [[buffer(10)]],
    device float* pooled [[buffer(11)]],
    device uint* info [[buffer(12)]],
    device uint* bits_out [[buffer(13)]],
    device atomic_uint* status [[buffer(14)]],
    device const uint* params [[buffer(15)]],
    constant uint& n [[buffer(16)]],
    constant uint& c [[buffer(17)]],
    constant uint& t [[buffer(18)]],
    constant uint& vocab [[buffer(19)]],
    constant uint& sum_o [[buffer(20)]],
    constant uint& nb [[buffer(21)]],
    constant uint& ids_len [[buffer(22)]],
    constant uint& table_len [[buffer(23)]],
    constant uint& pooled_len [[buffer(24)]],
    constant uint& info_len [[buffer(25)]],
    constant uint& bits_len [[buffer(26)]],
    constant uint& params_len [[buffer(27)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_i = tgid.y;
    // params 表の長さ・枝数を検査する（threadgroup で一様）。
    if (nb == 0u || nb > 3u || (ulong)nb * (ulong)RC3_PS > (ulong)params_len) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    // tgid.x が属する枝を決める。
    uint br = nb;
    uint blk = 0u;
    for (uint bi = 0u; bi < nb; bi++) {
        uint bo = params[bi * RC3_PS + RC3_P_O];
        uint bstart = params[bi * RC3_PS + RC3_P_BLK];
        uint bcount = (bo + CPF_BM - 1u) / CPF_BM;
        if (br == nb && tgid.x >= bstart && tgid.x - bstart < bcount) {
            br = bi;
            blk = tgid.x - bstart;
        }
    }
    if (br >= nb || n_i >= n) {
        return;
    }
    uint pb = br * RC3_PS;
    uint o = params[pb + RC3_P_O];
    uint k = params[pb + RC3_P_K];
    uint pad = params[pb + RC3_P_PAD];
    uint t_out = params[pb + RC3_P_TOUT];
    uint mask_o = params[pb + RC3_P_MASKO];
    uint has_bias = params[pb + RC3_P_HASBIAS];
    uint w_len = params[pb + RC3_P_WLEN];
    uint mask_len = params[pb + RC3_P_MASKLEN];
    uint col_off = params[pb + RC3_P_COL];
    uint bits_off = params[pb + RC3_P_BITS];
    uint wpr = params[pb + RC3_P_WPR];
    uint bias_len = params[pb + RC3_P_BIASLEN];
    device const float* w = br == 0u ? w0 : (br == 1u ? w1 : w2);
    device const float* bias = br == 0u ? b0 : (br == 1u ? b1 : b2);
    device const float* mask = br == 0u ? m0 : (br == 1u ? m1 : m2);
    uint co0 = blk * CPF_BM;
    if (co0 >= o || k == 0u) {
        return;
    }
    if (has_bias != 0u && bias_len < o) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint k_g = c * k;

    // A（BM×LDA）→ B（BK×LDB）の順に使い、K ループの後は C（BM×LDC）として使い回す。
    threadgroup float sh[(CPF_BM / 2u) * CPF_LDC];
    threadgroup int arg_tg[CPF_BM];
    threadgroup float* tile_a = sh;
    threadgroup float* tile_b = sh + CPF_BM * CPF_LDA;
    threadgroup float* tile_c = sh;

    uint sg_row = sg / 2u;
    uint sg_col = sg % 2u;

    uint best_key[8];
    uint best_at[8];
    uint best_gate[8];
    uint best_cnt[8];
    for (uint i = 0u; i < 8u; i++) {
        best_key[i] = cpf_key(0xFF800000u);
        best_at[i] = CPF_NONE;
        best_gate[i] = 0u;
        best_cnt[i] = 0u;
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
            // B: 窓 x[n, ci, t0 + col + j - pad] を表から gather する。1 行（kidx）= 1 simdgroup。
            // 不正な id・範囲外は NaN と status（x の bit コピーなので有効なら実引数の x と同じ値）。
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
                                ulong ii = (ulong)n_i * (ulong)t + (ulong)s;
                                uint row_id = 0u;
                                if (ii < (ulong)ids_len && rc3_decode_id(ids[ii], vocab, row_id)) {
                                    ulong xi = (ulong)row_id * (ulong)c + (ulong)ci;
                                    if (xi < (ulong)table_len) {
                                        v = table[xi];
                                    } else {
                                        v = as_type<float>(0x7FC00000u);
                                        atomic_store_explicit(status, 1u, memory_order_relaxed);
                                    }
                                } else {
                                    v = as_type<float>(0x7FC00000u);
                                    atomic_store_explicit(status, 1u, memory_order_relaxed);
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
                uint prev_key = best_key[pass * 4u + i];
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
                // 一致数: 厳密に大きければ置き換え、同点なら加える（NaN は数えない）。
                if (tile_key >= prev_key) {
                    uint want = cpf_unkey(tile_key);
                    uint local_cnt = 0u;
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
                            if (!cpf_is_nan(zb) && zb == want) {
                                local_cnt += 1u;
                            }
                        }
                    }
                    uint tile_cnt = simd_sum(local_cnt);
                    best_cnt[pass * 4u + i] = (tile_key > prev_key) ? tile_cnt : (best_cnt[pass * 4u + i] + tile_cnt);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        for (uint i = 0u; i < 8u; i++) {
            uint local = (i / 4u) * 32u + sg * 4u + (i % 4u);
            uint co = co0 + local;
            int a = -1;
            if (co < o) {
                ulong oi = (ulong)n_i * (ulong)sum_o + (ulong)col_off + (ulong)co;
                a = (best_at[i] != CPF_NONE && best_gate[i] != 0u) ? (int)best_at[i] : -1;
                ulong plane = (ulong)n * (ulong)sum_o;
                if (oi < (ulong)pooled_len && oi < plane && 3ul * plane <= (ulong)info_len) {
                    pooled[oi] = as_type<float>(cpf_unkey(best_key[i]));
                    info[oi] = as_type<uint>(a);
                    info[plane + oi] = best_cnt[i];
                    info[2ul * plane + oi] = a >= 0 ? 1u : 0u;
                } else {
                    atomic_store_explicit(status, 1u, memory_order_relaxed);
                }
            }
            arg_tg[local] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 当たり表: 語 w は、この塊の o のどれかが arg == 32w + b のとき bit b が立つ。語の書き手はこの threadgroup だけ。
    uint blocks_b = (o + CPF_BM - 1u) / CPF_BM;
    for (uint wd = tid; wd < wpr; wd += CPF_TG) {
        uint word = 0u;
        for (uint l = 0u; l < CPF_BM; l++) {
            int a = arg_tg[l];
            if (a >= 0 && ((uint)a / 32u) == wd) {
                word |= 1u << ((uint)a % 32u);
            }
        }
        ulong bi = (ulong)bits_off + ((ulong)n_i * (ulong)blocks_b + (ulong)blk) * (ulong)wpr + (ulong)wd;
        if (bi < (ulong)bits_len) {
            bits_out[bi] = word;
        } else {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
        }
    }
}
