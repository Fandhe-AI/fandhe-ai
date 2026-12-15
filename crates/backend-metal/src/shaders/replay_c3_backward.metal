// 3 枝の疎な逆伝播と dX の合流の融合カーネル（イシュー #5185）。1 dispatch で、枝ごとの dW・db と、
// 3 枝の dX を合流順に f32 加算で重ねた値を求める。順伝播 `replay_c3_fused.metal`（#5184）の出力
// （info 面 0 = arg、bits = 当たり表）を読む。
//
// 単独ではコンパイルしない。起動側 `replay_c3_backward.rs` が `embedding_backward_csr.metal` の後ろへ連結し、
// `ebc_*`（IEEE 754 binary64 逐次加算の 64bit 整数エミュレーション）を共有する。
//
// 契約（枝ごとの `conv_pool_fused_backward.metal` を流し、eager と同じホストの f32 加算で合流した結果と bit 一致）:
//   dW[o,c,kw]: +0 から n 昇順に、arg[n,o] >= 0 かつ i = arg + kw - pad が [0, t) の項だけ `g[n,o] * x[n,c,i]`
//               （f32 の積）を binary64 へ広げて加算し、1 回だけ f32 へ丸める。x[n,c,i] は表 table から gather した値
//   db[o]     : +0 から n 昇順に arg[n,o] >= 0 の g[n,o] を同様に加算する
//   dX_b[n,s,c]: +0 から kw 昇順に、tp = s + pad - kw が [0, t_out) の項だけ dcol を加算する。dcol は +0 始まりで、
//               arg[n,o] == tp の o を昇順に `fma(w[o,c,kw], g[n,o], dcol)`（f32）。当たりが 0 件でも +0 を足す。
//               bits が立っていない o の塊（64 本）は飛ばす（当たりがないので dcol は変わらない）
//   dX        : 枝を merge_order の順に並べ、先頭の d から始めて `既存 + d`（f32 の加算）を重ねる。加算は
//               binary64 へ広げて足し 1 回だけ f32 へ丸める（f32 + f32 を binary64 で丸めてから f32 へ丸め直しても
//               二重丸めの誤りは起きない。Metal のネイティブ f32 加算は非正規化数を落としうるので使わない）
// 配置:
// - threadgroup [0, sum_o): 出力チャネル 1 本（枝, o）の dW・db。arg・g の列を threadgroup memory へ 1 回だけ読む
// - それ以降: 1 スレッドが (n, s, 連続する RC3B_DX_CPT チャネル) の dX（出力は [N,T,C]）
//
// 境界検査（REQ-8）: 添字はすべて ulong。ids・table・info・bits・w・g・params・grad・dx の各読み書きの前に実長と比べる。
// 違反は status に 1 を立て、その出力を quiet NaN にする（書き込み先が範囲外なら書かない）。
// 早期 return は threadgroup で一様。barrier は dW・db 役の読み込み直後の 1 回だけ。

#define RC3B_PS 14u
#define RC3B_P_O 0u
#define RC3B_P_K 1u
#define RC3B_P_PAD 2u
#define RC3B_P_TOUT 3u
#define RC3B_P_WLEN 4u
#define RC3B_P_GLEN 5u
#define RC3B_P_COL 6u
#define RC3B_P_BITS 7u
#define RC3B_P_BLOCKS 8u
#define RC3B_P_WPR 9u
#define RC3B_P_HASDW 10u
#define RC3B_P_DWOFF 11u
#define RC3B_P_HASDB 12u
#define RC3B_P_DBOFF 13u

#define RC3B_BLOCK 64u
#define RC3B_DX_CPT 4u
#define RC3B_MAX_N 256u
#define RC3B_QNAN 0x7FC00000u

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

kernel void conv_pool_multi_backward(
    device const float* ids [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device const uint* info [[buffer(2)]],
    device const uint* bits [[buffer(3)]],
    device const float* w0 [[buffer(4)]],
    device const float* g0 [[buffer(5)]],
    device const float* w1 [[buffer(6)]],
    device const float* g1 [[buffer(7)]],
    device const float* w2 [[buffer(8)]],
    device const float* g2 [[buffer(9)]],
    device float* grad [[buffer(10)]],
    device float* dx [[buffer(11)]],
    device atomic_uint* status [[buffer(12)]],
    device const uint* params [[buffer(13)]],
    constant uint& n [[buffer(14)]],
    constant uint& c [[buffer(15)]],
    constant uint& t [[buffer(16)]],
    constant uint& vocab [[buffer(17)]],
    constant uint& sum_o [[buffer(18)]],
    constant uint& nb [[buffer(19)]],
    constant uint& ids_len [[buffer(20)]],
    constant uint& table_len [[buffer(21)]],
    constant uint& info_len [[buffer(22)]],
    constant uint& bits_len [[buffer(23)]],
    constant uint& params_len [[buffer(24)]],
    constant uint& grad_len [[buffer(25)]],
    constant uint& dx_len [[buffer(26)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    threadgroup int tg_tp[RC3B_MAX_N];
    threadgroup float tg_g[RC3B_MAX_N];
    // params 表（枝ごとの行 + merge_order）の長さ・枝数を検査する（threadgroup で一様）。
    if (nb == 0u || nb > 3u || (ulong)nb * (ulong)(RC3B_PS + 1u) > (ulong)params_len) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }

    // ids 全要素の検証は dW の要否・arg の値に依存させない（threadgroup 0 が分担して走査する）。
    if (tg == 0u) {
        for (ulong ii = (ulong)lid; ii < (ulong)ids_len; ii += (ulong)tgs) {
            uint row_id = 0u;
            bool oob = ii >= (ulong)ids_len;
            if (!oob && !rc3_decode_id(ids[ii], vocab, row_id)) {
                atomic_store_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }

    if (tg < sum_o) {
        uint br = nb;
        uint oi = 0u;
        for (uint bi = 0u; bi < nb; bi++) {
            uint col = params[bi * RC3B_PS + RC3B_P_COL];
            uint bo = params[bi * RC3B_PS + RC3B_P_O];
            if (br == nb && tg >= col && tg - col < bo) {
                br = bi;
                oi = tg - col;
            }
        }
        if (br >= nb) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
            return;
        }
        uint pb = br * RC3B_PS;
        uint o = params[pb + RC3B_P_O];
        uint k = params[pb + RC3B_P_K];
        uint pad = params[pb + RC3B_P_PAD];
        uint t_out = params[pb + RC3B_P_TOUT];
        uint g_len = params[pb + RC3B_P_GLEN];
        uint col_off = params[pb + RC3B_P_COL];
        uint has_dw = params[pb + RC3B_P_HASDW];
        uint dw_off = params[pb + RC3B_P_DWOFF];
        uint has_db = params[pb + RC3B_P_HASDB];
        uint db_off = params[pb + RC3B_P_DBOFF];
        device const float* g = br == 0u ? g0 : (br == 1u ? g1 : g2);
        // N がこのカーネルの上限を超える形はホストが拒否する。到達したら全出力を quiet NaN にする。
        bool n_over = n > RC3B_MAX_N;
        if (n_over) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
        }
        uint nn = min(n, RC3B_MAX_N);
        for (uint n_i = lid; n_i < nn; n_i += tgs) {
            ulong ai = (ulong)n_i * (ulong)sum_o + (ulong)col_off + (ulong)oi;
            ulong gi = (ulong)n_i * (ulong)o + (ulong)oi;
            int tp = -2;
            float gv = 0.0f;
            if (ai < (ulong)info_len && gi < (ulong)g_len) {
                int a = as_type<int>(info[ai]);
                if (a == -1 || (a >= 0 && (uint)a < t_out)) {
                    tp = a;
                }
                gv = g[gi];
            }
            if (tp == -2) {
                atomic_store_explicit(status, 1u, memory_order_relaxed);
            }
            tg_tp[n_i] = tp;
            tg_g[n_i] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ck = c * k;
        uint dw_n = has_dw != 0u ? ck : 0u;
        uint total = dw_n + (has_db != 0u ? 1u : 0u);
        for (uint e = lid; e < total; e += tgs) {
            EbcXAcc acc = ebc_x_init();
            bool bad = n_over;
            if (e < dw_n) {
                uint ci = e / k;
                uint kw = e % k;
                for (uint n_i = 0u; n_i < nn; ++n_i) {
                    int tp = tg_tp[n_i];
                    if (tp == -1) {
                        continue;
                    }
                    if (tp == -2) {
                        bad = true;
                        continue;
                    }
                    long i = (long)tp + (long)kw - (long)pad;
                    if (i < 0 || i >= (long)t) {
                        continue;
                    }
                    ulong ii = (ulong)n_i * (ulong)t + (ulong)i;
                    uint row_id = 0u;
                    if (ii >= (ulong)ids_len || !rc3_decode_id(ids[ii], vocab, row_id)) {
                        bad = true;
                        continue;
                    }
                    ulong xi = (ulong)row_id * (ulong)c + (ulong)ci;
                    if (xi >= (ulong)table_len) {
                        bad = true;
                        continue;
                    }
                    float term = tg_g[n_i] * table[xi];
                    ebc_x_add(acc, as_type<uint>(term));
                }
                ulong wi = (ulong)dw_off + (ulong)oi * (ulong)ck + (ulong)e;
                if (bad) {
                    atomic_store_explicit(status, 1u, memory_order_relaxed);
                }
                if (wi < (ulong)grad_len) {
                    grad[wi] = bad ? as_type<float>(RC3B_QNAN) : as_type<float>(ebc_f64_narrow(ebc_x_f64(acc)));
                } else {
                    atomic_store_explicit(status, 1u, memory_order_relaxed);
                }
            } else {
                for (uint n_i = 0u; n_i < nn; ++n_i) {
                    int tp = tg_tp[n_i];
                    if (tp == -1) {
                        continue;
                    }
                    if (tp == -2) {
                        bad = true;
                        continue;
                    }
                    ebc_x_add(acc, as_type<uint>(tg_g[n_i]));
                }
                ulong di = (ulong)db_off + (ulong)oi;
                if (bad) {
                    atomic_store_explicit(status, 1u, memory_order_relaxed);
                }
                if (di < (ulong)grad_len) {
                    grad[di] = bad ? as_type<float>(RC3B_QNAN) : as_type<float>(ebc_f64_narrow(ebc_x_f64(acc)));
                } else {
                    atomic_store_explicit(status, 1u, memory_order_relaxed);
                }
            }
        }
        return;
    }

    // dX 役。スレッドは (n, チャネル組, s) の順で、隣のスレッドは隣の s を書く。
    uint groups = (c + RC3B_DX_CPT - 1u) / RC3B_DX_CPT;
    ulong gid = (ulong)(tg - sum_o) * (ulong)tgs + (ulong)lid;
    ulong total_threads = (ulong)n * (ulong)groups * (ulong)t;
    if (gid >= total_threads) {
        return;
    }
    uint s = (uint)(gid % (ulong)t);
    ulong rest = gid / (ulong)t;
    uint c0 = (uint)(rest % (ulong)groups) * RC3B_DX_CPT;
    uint n_i = (uint)(rest / (ulong)groups);
    uint nch = min(RC3B_DX_CPT, c - c0);

    uint cur[RC3B_DX_CPT];
    bool bad[RC3B_DX_CPT];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
        cur[j] = 0u;
        bad[j] = false;
    }
    bool have = false;
    for (uint pos = 0u; pos < nb; ++pos) {
        uint br = params[nb * RC3B_PS + pos];
        if (br >= nb) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                bad[j] = true;
            }
            continue;
        }
        uint pb = br * RC3B_PS;
        uint o = params[pb + RC3B_P_O];
        uint k = params[pb + RC3B_P_K];
        uint pad = params[pb + RC3B_P_PAD];
        uint t_out = params[pb + RC3B_P_TOUT];
        uint w_len = params[pb + RC3B_P_WLEN];
        uint g_len = params[pb + RC3B_P_GLEN];
        uint col_off = params[pb + RC3B_P_COL];
        uint bits_off = params[pb + RC3B_P_BITS];
        uint blocks = params[pb + RC3B_P_BLOCKS];
        uint wpr = params[pb + RC3B_P_WPR];
        device const float* w = br == 0u ? w0 : (br == 1u ? w1 : w2);
        device const float* g = br == 0u ? g0 : (br == 1u ? g1 : g2);
        ulong ck = (ulong)c * (ulong)k;
        EbcXAcc acc[RC3B_DX_CPT];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
            acc[j] = ebc_x_init();
        }
        for (uint kw = 0u; kw < k; ++kw) {
            long tp = (long)s + (long)pad - (long)kw;
            if (tp < 0 || tp >= (long)t_out) {
                continue;
            }
            float dcol[RC3B_DX_CPT];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                dcol[j] = 0.0f;
            }
            for (uint blk = 0u; blk < blocks; ++blk) {
                ulong bi = (ulong)bits_off + ((ulong)n_i * (ulong)blocks + (ulong)blk) * (ulong)wpr + (ulong)((uint)tp / 32u);
                if (bi >= (ulong)bits_len) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                        bad[j] = true;
                    }
                    continue;
                }
                if (((bits[bi] >> ((uint)tp % 32u)) & 1u) == 0u) {
                    continue;
                }
                uint o_lo = blk * RC3B_BLOCK;
                uint o_hi = min(o, o_lo + RC3B_BLOCK);
                for (uint oi = o_lo; oi < o_hi; ++oi) {
                    ulong ai = (ulong)n_i * (ulong)sum_o + (ulong)col_off + (ulong)oi;
                    ulong gi = (ulong)n_i * (ulong)o + (ulong)oi;
                    if (ai >= (ulong)info_len || gi >= (ulong)g_len) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                            bad[j] = true;
                        }
                        continue;
                    }
                    int a = as_type<int>(info[ai]);
                    if (a != (int)tp) {
                        if (a < -1 || a >= (int)t_out) {
                            #pragma clang loop unroll(full)
                            for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                                bad[j] = true;
                            }
                        }
                        continue;
                    }
                    float gv = g[gi];
                    ulong wrow = (ulong)oi * ck + (ulong)c0 * (ulong)k + (ulong)kw;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                        ulong wi = wrow + (ulong)j * (ulong)k;
                        if (j < nch) {
                            if (wi >= (ulong)w_len) {
                                bad[j] = true;
                            } else {
                                dcol[j] = fma(w[wi], gv, dcol[j]);
                            }
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
                ebc_x_add(acc[j], as_type<uint>(dcol[j]));
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
            uint d = ebc_f64_narrow(ebc_x_f64(acc[j]));
            if (!have) {
                cur[j] = d;
            } else {
                cur[j] = ebc_f64_narrow(ebc_f64_add(ebc_f64_widen(cur[j]), ebc_f64_widen(d)));
            }
        }
        have = true;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RC3B_DX_CPT; ++j) {
        ulong di = ((ulong)n_i * (ulong)t + (ulong)s) * (ulong)c + (ulong)c0 + (ulong)j;
        if (j < nch) {
            if (bad[j]) {
                atomic_store_explicit(status, 1u, memory_order_relaxed);
            }
            if (di < (ulong)dx_len) {
                dx[di] = bad[j] ? as_type<float>(RC3B_QNAN) : as_type<float>(cur[j]);
            } else {
                atomic_store_explicit(status, 1u, memory_order_relaxed);
            }
        }
    }
}
