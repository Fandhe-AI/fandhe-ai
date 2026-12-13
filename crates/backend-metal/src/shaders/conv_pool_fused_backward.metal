// 融合 Op `conv1d_relu_add_max` の疎な逆伝播 dX・dW・db（イシュー #5091・#5092）。
//
// 単独ではコンパイルできない。`embedding_backward_csr.metal` の後ろへ連結し、その `ebc_f64_*`
// （IEEE 754 binary64 逐次加算の 64bit 整数エミュレーション）を共有する（起動側 `conv_pool_fused_backward.rs`）。
//
// 契約（参照核 `conv_pool_ref::sparse_backward_ref` と同じ演算列。eager 合成と bit 一致）:
//   dW[o,c,kw]: +0 から n 昇順に、arg[n,o] >= 0 かつ i = arg + kw - pad が [0, t) の項だけ
//               `g[n,o] * x[n,c,i]`（f32 の積）を binary64 へ広げて加算し、最後に 1 回だけ f32 へ丸める
//   db[o]     : +0 から n 昇順に arg[n,o] >= 0 の `g[n,o]` を広げて加算し、1 回だけ丸める
//   dX[n,c,s] : +0 から kw 昇順に、tp = s + pad - kw が [0, t_out) の項だけ
//               `dcol = fma(w[o,c,kw], g[n,o], dcol)`（f32。dcol は +0 始まり、arg[n,o] == tp の o を昇順）を
//               広げて加算し、1 回だけ丸める。当たりが 0 件でも +0 を足す。当たり表はホストの CSR
//               （行 n * t_out + tp、o 昇順）。o 方向を f32 の `fma` にするのは、eager の GEMM と
//               非正規化数の扱いを揃えるため（soft-f64 にすると非正規化数が残る）
// 加算が 1 回だけでも bit コピーへ近道しない（`+0 + (-0) = +0`）。NaN は quiet NaN に正規化する。
// 配置（各出力要素の演算列はどれも同じ）:
// - dW・db: 1 threadgroup が 1 つの出力チャネル o を受け持つ（`_tg_`。arg・g の列を threadgroup memory へ
//   1 回だけ読む。N <= DWT_MAX_N のとき）。収まらない形は 1 スレッド 1 出力要素のカーネルを使う
// - dX: 1 スレッドが同じ (n, s) の連続 DX_CPT チャネルを受け持つ（当たり表と g の読み出しを共有）
// barrier は `_tg_` の読み込み直後の 1 回だけ。atomic・simdgroup は使わない。
//
// 境界検査（REQ-8）: arg・g・x・w・当たり表の各読み出し前に `ulong` で添字を実長と比べる。pad で外れる位置は正常で飛ばす。
// 実長超過・不正な arg はホスト検査済みで到達しない想定で、その出力を quiet NaN にする。

kernel void conv1d_relu_add_max_dw_f32(
    device const float* x [[buffer(0)]],
    device const int* arg [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& c [[buffer(5)]],
    constant uint& t [[buffer(6)]],
    constant uint& o [[buffer(7)]],
    constant uint& k [[buffer(8)]],
    constant uint& pad [[buffer(9)]],
    constant uint& t_out [[buffer(10)]],
    constant uint& x_len [[buffer(11)]],
    constant uint& arg_len [[buffer(12)]],
    constant uint& g_len [[buffer(13)]],
    constant uint& dw_len [[buffer(14)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong ck = (ulong)c * (ulong)k;
    ulong total = (ulong)o * ck;
    if ((ulong)gid >= total || (ulong)gid >= (ulong)dw_len) {
        return;
    }
    uint oi = (uint)((ulong)gid / ck);
    uint rem = (uint)((ulong)gid % ck);
    uint ci = rem / k;
    uint kw = rem % k;
    ulong acc = ebc_f64_widen(0u);
    bool bad = false;
    for (uint n_i = 0u; n_i < n; ++n_i) {
        ulong ai = (ulong)n_i * (ulong)o + (ulong)oi;
        if (ai >= (ulong)arg_len || ai >= (ulong)g_len) {
            bad = true;
            continue;
        }
        int tp = arg[ai];
        if (tp == -1) {
            continue;
        }
        if (tp < 0 || (uint)tp >= t_out) {
            bad = true;
            continue;
        }
        long i = (long)tp + (long)kw - (long)pad;
        if (i < 0 || i >= (long)t) {
            continue;
        }
        ulong xi = ((ulong)n_i * (ulong)c + (ulong)ci) * (ulong)t + (ulong)i;
        if (xi >= (ulong)x_len) {
            bad = true;
            continue;
        }
        float term = g[ai] * x[xi];
        acc = ebc_f64_add(acc, ebc_f64_widen(as_type<uint>(term)));
    }
    dw[gid] = bad ? as_type<float>(0x7FC00000u) : as_type<float>(ebc_f64_narrow(acc));
}

kernel void conv1d_relu_add_max_db_f32(
    device const int* arg [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* db [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& o [[buffer(4)]],
    constant uint& t_out [[buffer(5)]],
    constant uint& arg_len [[buffer(6)]],
    constant uint& g_len [[buffer(7)]],
    constant uint& db_len [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= o || gid >= db_len) {
        return;
    }
    ulong acc = ebc_f64_widen(0u);
    bool bad = false;
    for (uint n_i = 0u; n_i < n; ++n_i) {
        ulong ai = (ulong)n_i * (ulong)o + (ulong)gid;
        if (ai >= (ulong)arg_len || ai >= (ulong)g_len) {
            bad = true;
            continue;
        }
        int tp = arg[ai];
        if (tp == -1) {
            continue;
        }
        if (tp < 0 || (uint)tp >= t_out) {
            bad = true;
            continue;
        }
        acc = ebc_f64_add(acc, ebc_f64_widen(as_type<uint>(g[ai])));
    }
    db[gid] = bad ? as_type<float>(0x7FC00000u) : as_type<float>(ebc_f64_narrow(acc));
}

constant constexpr uint DWT_MAX_N = 256u;

// dW（と want_db のとき db）を出力チャネル o ごとに 1 threadgroup で求める。
// tg_tp は arg を検査済みの値で持つ: -1 は当たりなし、-2 は不正（実長超過・範囲外の arg）。
kernel void conv1d_relu_add_max_dwdb_tg_f32(
    device const float* x [[buffer(0)]],
    device const int* arg [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device float* dw [[buffer(3)]],
    device float* db [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& c [[buffer(6)]],
    constant uint& t [[buffer(7)]],
    constant uint& o [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant uint& pad [[buffer(10)]],
    constant uint& t_out [[buffer(11)]],
    constant uint& x_len [[buffer(12)]],
    constant uint& arg_len [[buffer(13)]],
    constant uint& g_len [[buffer(14)]],
    constant uint& dw_len [[buffer(15)]],
    constant uint& db_len [[buffer(16)]],
    constant uint& want_db [[buffer(17)]],
    uint oi [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]
) {
    threadgroup int tg_tp[DWT_MAX_N];
    threadgroup float tg_g[DWT_MAX_N];
    if (oi >= o) {
        return;
    }
    // N がこのカーネルの上限を超える形はホストが旧カーネルへ回す。到達したら全出力を quiet NaN にする。
    bool n_over = n > DWT_MAX_N;
    uint nn = min(n, DWT_MAX_N);
    for (uint n_i = lid; n_i < nn; n_i += tgs) {
        ulong ai = (ulong)n_i * (ulong)o + (ulong)oi;
        int tp = -2;
        float gv = 0.0f;
        if (ai < (ulong)arg_len && ai < (ulong)g_len) {
            int a = arg[ai];
            if (a == -1 || (a >= 0 && (uint)a < t_out)) {
                tp = a;
            }
            gv = g[ai];
        }
        tg_tp[n_i] = tp;
        tg_g[n_i] = gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ck = c * k;
    uint total = ck + (want_db != 0u ? 1u : 0u);
    for (uint e = lid; e < total; e += tgs) {
        ulong acc = ebc_f64_widen(0u);
        bool bad = n_over;
        if (e < ck) {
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
                ulong xi = ((ulong)n_i * (ulong)c + (ulong)ci) * (ulong)t + (ulong)i;
                if (xi >= (ulong)x_len) {
                    bad = true;
                    continue;
                }
                float term = tg_g[n_i] * x[xi];
                acc = ebc_f64_add(acc, ebc_f64_widen(as_type<uint>(term)));
            }
            ulong wi = (ulong)oi * (ulong)ck + (ulong)e;
            if (wi < (ulong)dw_len) {
                dw[wi] = bad ? as_type<float>(0x7FC00000u) : as_type<float>(ebc_f64_narrow(acc));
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
                acc = ebc_f64_add(acc, ebc_f64_widen(as_type<uint>(tg_g[n_i])));
            }
            if (oi < db_len) {
                db[oi] = bad ? as_type<float>(0x7FC00000u) : as_type<float>(ebc_f64_narrow(acc));
            }
        }
    }
}

constant constexpr uint DX_CPT = 4u;

kernel void conv1d_relu_add_max_dx_f32(
    device const float* w [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const uint* hit_ptr [[buffer(2)]],
    device const uint* hit_o [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& c [[buffer(6)]],
    constant uint& t [[buffer(7)]],
    constant uint& o [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant uint& pad [[buffer(10)]],
    constant uint& t_out [[buffer(11)]],
    constant uint& w_len [[buffer(12)]],
    constant uint& g_len [[buffer(13)]],
    constant uint& ptr_len [[buffer(14)]],
    constant uint& hit_len [[buffer(15)]],
    constant uint& dx_len [[buffer(16)]],
    uint gid [[thread_position_in_grid]]
) {
    // スレッドは (n, チャネル組, s) の順。隣のスレッドは隣の s を書く。
    uint groups = (c + DX_CPT - 1u) / DX_CPT;
    ulong total = (ulong)n * (ulong)groups * (ulong)t;
    if ((ulong)gid >= total) {
        return;
    }
    uint s = gid % t;
    uint rest = gid / t;
    uint c0 = (rest % groups) * DX_CPT;
    uint n_i = rest / groups;
    uint nch = min(DX_CPT, c - c0);
    ulong ck = (ulong)c * (ulong)k;
    ulong acc[DX_CPT];
    bool bad[DX_CPT];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < DX_CPT; ++j) {
        acc[j] = ebc_f64_widen(0u);
        bad[j] = false;
    }
    for (uint kw = 0u; kw < k; ++kw) {
        long tp = (long)s + (long)pad - (long)kw;
        if (tp < 0 || tp >= (long)t_out) {
            continue;
        }
        ulong pi = (ulong)n_i * (ulong)t_out + (ulong)tp;
        bool row_bad = pi + 1ul >= (ulong)ptr_len;
        ulong begin = 0ul;
        ulong end = 0ul;
        if (!row_bad) {
            begin = (ulong)hit_ptr[pi];
            end = (ulong)hit_ptr[pi + 1ul];
            row_bad = begin > end || end > (ulong)hit_len;
        }
        if (row_bad) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < DX_CPT; ++j) {
                bad[j] = true;
            }
            continue;
        }
        ulong wbase = (ulong)c0 * (ulong)k + (ulong)kw;
        ulong gbase = (ulong)n_i * (ulong)o;
        float dcol[DX_CPT];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < DX_CPT; ++j) {
            dcol[j] = 0.0f;
        }
        for (ulong h = begin; h < end; ++h) {
            uint oi = hit_o[h];
            ulong gi = gbase + (ulong)oi;
            if (oi >= o || gi >= (ulong)g_len) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < DX_CPT; ++j) {
                    bad[j] = true;
                }
                continue;
            }
            float gv = g[gi];
            ulong wrow = (ulong)oi * ck + wbase;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < DX_CPT; ++j) {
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
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < DX_CPT; ++j) {
            acc[j] = ebc_f64_add(acc[j], ebc_f64_widen(as_type<uint>(dcol[j])));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < DX_CPT; ++j) {
        ulong di = ((ulong)n_i * (ulong)c + (ulong)c0 + (ulong)j) * (ulong)t + (ulong)s;
        if (j < nch && di < (ulong)dx_len) {
            dx[di] = bad[j] ? as_type<float>(0x7FC00000u) : as_type<float>(ebc_f64_narrow(acc[j]));
        }
    }
}
