// 残差加算 `out = a + b`（イシュー #5206）。起動側 `replay_residual_add.rs` が `embedding_backward_csr.metal` の後ろへ
// 連結し、`ebc_f64_*`（IEEE 754 binary64 加算の 64bit 整数エミュレーション）を共有する。
//
// - `replay_residual_add_f32` は勾配合流用（soft-f64）、`replay_residual_add_native_f32` は forward 用（ネイティブ加算）。
// - 数値: eager の勾配合流はホストの f32 加算で、Metal のネイティブ f32 加算は非正規化数を落としうる。
//   binary64 へ広げて足し 1 回だけ f32 へ丸める（f32 同士の和は二重丸めの誤りを起こさず、ホストの加算と bit 一致する）。
// - 配置: 1 スレッド 1 出力要素の 1 次元ディスパッチ。早期 return は `gid >= total` の 1 形だけ。
// - REQ-8: 添字は `ulong`。各バッファの終端（要素単位の実長）と比べてから触り、違反は書かずに `status[0]` を立てる。
// - 転置（`*_tr != 0`）は格納 `[n, m]` の `(j, i)` を論理 `(i, j)` として読む。

kernel void replay_residual_add_f32(
    device const uint* a [[buffer(0)]],
    device const uint* b [[buffer(1)]],
    device uint* out [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& m [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& a_off [[buffer(7)]],
    constant uint& b_off [[buffer(8)]],
    constant uint& a_tr [[buffer(9)]],
    constant uint& b_tr [[buffer(10)]],
    constant uint& a_end [[buffer(11)]],
    constant uint& b_end [[buffer(12)]],
    constant uint& out_end [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (n == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong i = (ulong)gid / (ulong)n;
    ulong j = (ulong)gid % (ulong)n;
    ulong ai = (ulong)a_off + (a_tr != 0u ? j * (ulong)m + i : (ulong)gid);
    ulong bi = (ulong)b_off + (b_tr != 0u ? j * (ulong)m + i : (ulong)gid);
    if ((ulong)gid >= (ulong)out_end || ai >= (ulong)a_end || bi >= (ulong)b_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    out[gid] = ebc_f64_narrow(ebc_f64_add(ebc_f64_widen(a[ai]), ebc_f64_widen(b[bi])));
}

// forward 用: GPU のネイティブ f32 加算（`BackendOps::add` と同じ演算。非正規化数の扱いも揃う）。
kernel void replay_residual_add_native_f32(
    device const uint* a [[buffer(0)]],
    device const uint* b [[buffer(1)]],
    device uint* out [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    constant uint& m [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& a_off [[buffer(7)]],
    constant uint& b_off [[buffer(8)]],
    constant uint& a_tr [[buffer(9)]],
    constant uint& b_tr [[buffer(10)]],
    constant uint& a_end [[buffer(11)]],
    constant uint& b_end [[buffer(12)]],
    constant uint& out_end [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) {
        return;
    }
    if (n == 0u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    ulong i = (ulong)gid / (ulong)n;
    ulong j = (ulong)gid % (ulong)n;
    ulong ai = (ulong)a_off + (a_tr != 0u ? j * (ulong)m + i : (ulong)gid);
    ulong bi = (ulong)b_off + (b_tr != 0u ? j * (ulong)m + i : (ulong)gid);
    if ((ulong)gid >= (ulong)out_end || ai >= (ulong)a_end || bi >= (ulong)b_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    out[gid] = as_type<uint>(as_type<float>(a[ai]) + as_type<float>(b[bi]));
}
