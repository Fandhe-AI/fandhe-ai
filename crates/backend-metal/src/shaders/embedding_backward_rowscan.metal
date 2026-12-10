// 常駐 Embedding backward の行走査版カーネル（イシュー #5047。`embedding_bwd_f32` と同じ契約）。
// 単体ではコンパイルできない。`embedding_resident.metal` の後ろに連結して 1 ライブラリにする
// （`emb_f64_*`・`emb_decode_id` を共有し、3 つ目の複製を作らない。`embedding_resident.rs::EMB_MSL_SRC`）。
// ホスト逐語モデルは `embedding_device_model.rs::backward_rowscan_model`。
//
// # 構成
// 1 threadgroup = 1 simdgroup（幅 32）。`(行 r, 列ブロック)` を受け持ち、レーン = 列。id を 32 個ずつ
// タイルで読み、各レーンが 1 個の id を 1 回だけ復号する。`simd_ballot` で `id == r` の位置を集め、
// 昇順に `emb_f64_add` で蓄積する（旧カーネルの「出力要素ごとに全 id を復号」を避ける）。
//
// # 数値・失敗通知（旧カーネルと同一）
//   - 各出力要素は同一 id の `g` を `i` の昇順に soft-f64 加算し、最後に 1 回だけ narrow する。
//   - 不正 id が 1 つでもあれば全出力要素（padding 行も）が NaN＋`status = 1`。`g` の終端超過は該当要素だけ
//     NaN＋status。`grad` の書き込み先が終端超過なら書かず status のみ。padding 行は +0。
//
// # REQ-8
//   - `ids_end`・`g_end`・`grad_end` を読み書きの前に `ulong` で検査する。
//   - simd 演算は全レーンが揃って実行する必要があるため、早期 return は threadgroup 一様な 2 形
//     （`tg_threads != (32, 1)`・`r >= v`）だけにする。列範囲外・書き込み先範囲外のレーンも走査へ参加し、
//     g の読み出しと書き込みだけを抑止する。barrier・threadgroup memory は使わない。
//   - グリッド位置の属性（`tg`・`tg_threads`）は MSL の制約で同じ要素数のベクトルにそろえる（`uint2`）。

kernel void embedding_bwd_rowscan_f32(
    device const float* ids [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* grad [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant uint& v [[buffer(6)]],
    constant uint& ids_off [[buffer(7)]],
    constant uint& g_off [[buffer(8)]],
    constant uint& grad_off [[buffer(9)]],
    constant uint& transposed [[buffer(10)]],
    constant uint& has_pad [[buffer(11)]],
    constant uint& pad [[buffer(12)]],
    constant uint& ids_end [[buffer(13)]],
    constant uint& g_end [[buffer(14)]],
    constant uint& grad_end [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_threads [[threads_per_threadgroup]]
) {
    if (tg_threads.x != 32u || tg_threads.y != 1u) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint r = tg.x;
    if (r >= v) {
        return;
    }
    ulong col = (ulong)tg.y * 32ul + (ulong)lane;
    bool col_ok = col < (ulong)d;
    ulong dst = (ulong)grad_off + (ulong)r * (ulong)d + col;
    bool dst_ok = col_ok && dst < (ulong)grad_end;
    if (col_ok && !dst_ok) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
    ulong acc = emb_f64_widen(0u);
    bool bad_ids = false;
    bool bad_g = false;
    for (ulong base = 0ul; base < (ulong)m; base += 32ul) {
        ulong i = base + (ulong)lane;
        bool hit = false;
        if (i < (ulong)m) {
            ulong ids_idx = (ulong)ids_off + i;
            if (ids_idx >= (ulong)ids_end) {
                bad_ids = true;
            } else {
                uint id = 0u;
                if (!emb_decode_id(ids[ids_idx], v, id)) {
                    bad_ids = true;
                } else {
                    hit = (id == r);
                }
            }
        }
        uint mask = (uint)(static_cast<simd_vote::vote_t>(simd_ballot(hit)) & 0xFFFFFFFFul);
        while (mask != 0u) {
            uint j = ctz(mask);
            mask &= mask - 1u;
            if (col_ok) {
                ulong ii = base + (ulong)j;
                ulong gi = (transposed != 0u)
                    ? (col * (ulong)m + ii)
                    : (ii * (ulong)d + col);
                ulong g_idx = (ulong)g_off + gi;
                if (g_idx >= (ulong)g_end) {
                    bad_g = true;
                } else {
                    acc = emb_f64_add(acc, emb_f64_widen(as_type<uint>(g[g_idx])));
                }
            }
        }
    }
    bool bad = simd_any(bad_ids) || bad_g;
    if (bad) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
    if (dst_ok) {
        if (bad) {
            grad[dst] = as_type<float>(0x7FC00000u);
        } else if (has_pad != 0u && r == pad) {
            grad[dst] = as_type<float>(0u);
        } else {
            grad[dst] = as_type<float>(emb_f64_narrow(acc));
        }
    }
}
