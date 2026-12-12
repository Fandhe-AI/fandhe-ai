// 融合 Op `conv1d_relu_add_max` の疎な逆伝播 dW・db（イシュー #5091）。
//
// 単独ではコンパイルできない。`embedding_backward_csr.metal` の後ろへ連結し、その `ebc_f64_*`
// （IEEE 754 binary64 逐次加算の 64bit 整数エミュレーション）を共有する（起動側 `conv_pool_fused_backward.rs`）。
//
// 契約（参照核 `conv_pool_ref::sparse_backward_ref` と同じ演算列。eager 合成と bit 一致）:
//   dW[o,c,kw]: +0 から n 昇順に、arg[n,o] >= 0 かつ i = arg + kw - pad が [0, t) の項だけ
//               `g[n,o] * x[n,c,i]`（f32 の積）を binary64 へ広げて加算し、最後に 1 回だけ f32 へ丸める
//   db[o]     : +0 から n 昇順に arg[n,o] >= 0 の `g[n,o]` を広げて加算し、1 回だけ丸める
// 加算が 1 回だけでも bit コピーへ近道しない（`+0 + (-0) = +0`）。NaN は quiet NaN に正規化する。
// 1 スレッド 1 出力要素。barrier・threadgroup memory・atomic・simdgroup は使わない。
//
// 境界検査（REQ-8）: arg・g・x の各読み出し前に `ulong` で添字を実長と比べる。pad で外れる位置は正常で飛ばす。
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
