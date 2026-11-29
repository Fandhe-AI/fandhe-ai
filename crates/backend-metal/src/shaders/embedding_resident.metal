// 常駐学習チェーンの Embedding 部品（forward・backward）の MSL ソース（イシュー #4517・親 #4488。
// CPU 版は `backend-cpu::ops_train_chain_parts`、CUDA 版は #4506）。
//
// `crate::embedding_resident` が `include_str!` で取り込み、`crate::pipeline::compile_options`
// （Safe / Precise。FMA を勝手に作らない）で実行時コンパイルする。呼び出し元は
// `ops.rs::MetalBackendOps::embedding_{forward,backward}_device_tracked`。新設の MSL で、既存の
// `.metal` は変更しない（監査記録 `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 条件 6・§20）。
// ホスト逐語モデルは `embedding_device_model.rs::{decode_id_model, forward_model, backward_model}`。
//
// # 数値方式（Tape の `Var::embedding` と bit 一致させる）
//   - forward: 行の純コピー（`as_type` で bit を保つ。演算なし）。
//   - backward: 1 スレッドが `grad` の 1 要素を受け持ち、`i` の昇順に `emb_f64_add`（IEEE 754 binary64
//     の逐次加算のソフトウェアエミュレーション）で蓄積し、最後に 1 回だけ `emb_f64_narrow` する。
//     Tape の `scatter_add_f32`（`gather_scatter.metal`）と同じ加算順・精度。加算が 1 回だけでも bit
//     コピーへ近道しない（`+0 + (-0) = +0` を Tape とそろえる）。重複 id があっても各スレッドは自分の
//     1 要素だけを書くので競合しない。padding の行は最後に +0 で上書きする。
//   - 複製元: `emb_f64_*` は `gather_scatter.metal::gs_f64_*`、`emb_decode_id` は
//     `cross_entropy.metal::ce_decode_target` の接頭辞だけを変えた逐語複製
//     （`tests/embedding_resident_source_evidence.rs` がドリフトを検出する）。
//
// # REQ-8（手動境界チェックを省略しない）
//   - 早期 return は `gid >= numel` の 1 形だけ（ほかの return は終端検査の失敗＝status を立てる経路）。id はデバイスバッファ由来の外部値で、`emb_decode_id` が
//     bit 列だけで復号し（Apple GPU は浮動小数比較で非正規化数を 0 へ潰す〈#3218〉ため比較は使わない）、
//     不正値では weight も grad も索引しない。添字は `ulong`。
//   - barrier・simdgroup・threadgroup memory・pragma は使わない。atomic は `status` への relaxed store
//     だけ（`cross_entropy.metal` と同じ。複数スレッドが同じ値 1 を書くだけで競合しない）。
//
// # view 終端の検査（所有者承認 2026-11-29。Codex P1。監査記録 §9・§20.3・§20.8）
// ホストの検査（`plan_*`・`encode_*` の実長検証）に加え、シェーダー側でも手動境界チェックを持つ
// （`elementwise.metal::ew_relu_mask_select_f32` の `g_end`／`mask_end` と同型）。各バッファの終端
// （`*_end`。要素単位の**バッファ実長**）を `constant uint&` で受け、すべての読み出し・書き込みの前に
// `ulong` で `index < end` を比べる。範囲外は不正 id と同じく `status[0] = 1`（relaxed store）を立て、
// 書ける出力要素には NaN（`0x7FC00000`）を書く。書き込み先自体が範囲外なら書かずに status だけ立てる。
// 黙って欠けさせない。ホスト検証を通った起動では発火しない（二重防御）。
//
// # 不正 id の失敗通知（所有者承認 2026-11-28。監査記録 §20）
// forward は該当要素を NaN にして `status[0] = 1`、backward は不正 id が 1 つでもあればそのスレッドの
// 要素を NaN にして `status[0] = 1`（padding 行も。全スレッドが ids を全走査するので全要素が NaN になる。
// CUDA の契約と同じ）。ホストは同期完了後に `status` を読み、非 0 なら `token` へ `InvalidArgument` を登録する
// （`context.rs::encode_with_status`）。

#include <metal_stdlib>
using namespace metal;

// ---- IEEE 754 binary64 逐次加算のソフトウェアエミュレーション（`gather_scatter.metal` の逐語複製）----
#define EMB_F64_SIGN      0x8000000000000000ul
#define EMB_F64_EXP_MASK  0x7FFul
#define EMB_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define EMB_F64_QNAN      0x7FF8000000000000ul
#define EMB_F64_INF       0x7FF0000000000000ul
#define EMB_F32_QNAN      0x7FC00000u
#define EMB_F32_INF       0x7F800000u

// 64bit leading zero count を 32bit `clz` 2 回で構成する（`clz(0u) == 32`
// は MSL 仕様で定義済み。`soft_f64::clz64`／`bias_clz64` と同一構造）。
inline uint emb_f64_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`。
inline ulong emb_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? EMB_F64_QNAN : (sign | EMB_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & EMB_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` と同一手順。
inline ulong emb_f64_add(ulong a, ulong b) {
    ulong sa = a & EMB_F64_SIGN;
    ulong sb = b & EMB_F64_SIGN;
    ulong ea = (a >> 52) & EMB_F64_EXP_MASK;
    ulong eb = (b >> 52) & EMB_F64_EXP_MASK;
    ulong fa = a & EMB_F64_FRAC_MASK;
    ulong fb = b & EMB_F64_FRAC_MASK;

    if (ea == EMB_F64_EXP_MASK || eb == EMB_F64_EXP_MASK) {
        bool a_nan = (ea == EMB_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == EMB_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return EMB_F64_QNAN;
        }
        if (ea == EMB_F64_EXP_MASK && eb == EMB_F64_EXP_MASK) {
            return (sa == sb) ? a : EMB_F64_QNAN;
        }
        return (ea == EMB_F64_EXP_MASK) ? a : b;
    }
    bool a_zero = (ea == 0ul) && (fa == 0ul);
    bool b_zero = (eb == 0ul) && (fb == 0ul);
    if (a_zero && b_zero) {
        return sa & sb;
    }
    if (a_zero) {
        return b;
    }
    if (b_zero) {
        return a;
    }

    ulong ma = (ea == 0ul) ? fa : (fa | (1ul << 52));
    ulong ea_eff = (ea == 0ul) ? 1ul : ea;
    ulong mb = (eb == 0ul) ? fb : (fb | (1ul << 52));
    ulong eb_eff = (eb == 0ul) ? 1ul : eb;
    // `|a| >= |b|` に揃える（指数・仮数の辞書順比較）。
    if (ea_eff < eb_eff || (ea_eff == eb_eff && ma < mb)) {
        ulong t;
        t = ma; ma = mb; mb = t;
        t = ea_eff; ea_eff = eb_eff; eb_eff = t;
        t = sa; sa = sb; sb = t;
    }
    ma <<= 3;
    mb <<= 3;
    // 桁合わせ。64 以上のシフトは UB のため sticky のみへ縮退させる。
    ulong d = ea_eff - eb_eff;
    if (d >= 64ul) {
        mb = (mb != 0ul) ? 1ul : 0ul;
    } else if (d > 0ul) {
        ulong lost = mb & ((1ul << d) - 1ul);
        mb = (mb >> d) | ((lost != 0ul) ? 1ul : 0ul);
    }

    ulong e = ea_eff;
    ulong m;
    if (sa == sb) {
        m = ma + mb;
        if (m >= (1ul << 56)) {
            ulong lost = m & 1ul;
            m = (m >> 1) | lost;
            e += 1ul;
        }
    } else {
        m = ma - mb;
        if (m == 0ul) {
            // 完全相殺は最近接丸めでは `+0`。
            return 0ul;
        }
        ulong sh = (ulong)emb_f64_clz64(m);
        sh = (sh >= 8ul) ? (sh - 8ul) : 0ul;
        if (sh > e - 1ul) {
            sh = e - 1ul;
        }
        m <<= sh;
        e -= sh;
    }

    ulong r = m & 7ul;
    m >>= 3;
    if (r > 4ul || (r == 4ul && (m & 1ul) == 1ul)) {
        m += 1ul;
    }
    if (m >= (1ul << 53)) {
        m >>= 1;
        e += 1ul;
    }
    ulong exp_field = (m >= (1ul << 52)) ? e : 0ul;
    if (exp_field >= EMB_F64_EXP_MASK) {
        return sa | EMB_F64_INF;
    }
    return sa | (exp_field << 52) | (m & EMB_F64_FRAC_MASK);
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・underflow は f32
// subnormal／`±0`。NaN は quiet NaN へ正規化）。`soft_f64::narrow_f64_bits`。
inline uint emb_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & EMB_F64_EXP_MASK;
    ulong f = bits & EMB_F64_FRAC_MASK;
    if (e == EMB_F64_EXP_MASK) {
        return (f != 0ul) ? EMB_F32_QNAN : (sign | EMB_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | EMB_F32_INF;
    }
    long extra = (ef <= 0l) ? (1l - ef) : 0l;
    long shift_l = 29l + extra;
    if (shift_l >= 54l) {
        return sign;
    }
    uint shift = (uint)shift_l;
    ulong q0 = m >> shift;
    ulong rem = m & ((1ul << shift) - 1ul);
    ulong halfway = 1ul << (shift - 1u);
    ulong q = q0;
    if (rem > halfway || (rem == halfway && (q0 & 1ul) == 1ul)) {
        q += 1ul;
    }
    uint exp_field = (ef <= 0l) ? 0u : (uint)ef;
    if (ef <= 0l) {
        if (q >= (1ul << 23)) {
            exp_field = 1u;
            q -= (1ul << 23);
        }
    } else {
        if (q >= (1ul << 24)) {
            q >>= 1;
            exp_field += 1u;
        }
        q -= (1ul << 23);
    }
    if (exp_field >= 255u) {
        return sign | EMB_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}

// ---- id の復号（`cross_entropy.metal::ce_decode_target` の逐語複製。接頭辞のみ変更）----
// 有効なら true と `idx`（< v）。規則は CPU 契約（有限・整数・0 <= id < V。-0.0 は 0 として受理）。
// Rust モデル: `embedding_device_model.rs::decode_id_model`。
inline bool emb_decode_id(float tf, uint c, thread uint &idx) {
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

// forward: 1 スレッド 1 出力要素。`out[i, col] = weight[ids[i], col]`（bit のコピー）。
// REQ-8: `ids_end`・`w_end`・`out_end` は各バッファの要素単位の実長。範囲外は status＋NaN（書き込み先が
// 範囲外なら書かずに status のみ）。ホスト逐語モデル `forward_model` は検証済みプランを前提に終端検査を省く。
kernel void embedding_fwd_f32(
    device const float* ids [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant uint& v [[buffer(6)]],
    constant uint& ids_off [[buffer(7)]],
    constant uint& w_off [[buffer(8)]],
    constant uint& ids_end [[buffer(9)]],
    constant uint& w_end [[buffer(10)]],
    constant uint& out_end [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong numel = (ulong)m * (ulong)d;
    if ((ulong)gid >= numel) {
        return;
    }
    if ((ulong)gid >= (ulong)out_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint i = gid / d;
    uint col = gid % d;
    ulong ids_idx = (ulong)ids_off + (ulong)i;
    if (ids_idx >= (ulong)ids_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    uint id = 0u;
    if (!emb_decode_id(ids[ids_idx], v, id)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    ulong w_idx = (ulong)w_off + (ulong)id * (ulong)d + (ulong)col;
    if (w_idx >= (ulong)w_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    out[gid] = as_type<float>(as_type<uint>(weight[w_idx]));
}

// backward: 1 スレッド `grad` の 1 要素（`gid < v * d`）。`grad` の範囲を上書きする（加算ではない）。
// REQ-8: `ids_end`・`g_end`・`grad_end` は各バッファの要素単位の実長。ids・g の範囲外読み出しは行わず
// `bad` として status＋NaN にする。`grad` の書き込み先が範囲外なら書かずに status のみ。
kernel void embedding_bwd_f32(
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
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)v * (ulong)d;
    if ((ulong)gid >= total) {
        return;
    }
    ulong dst = (ulong)grad_off + (ulong)gid;
    if (dst >= (ulong)grad_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint r = gid / d;
    uint col = gid % d;
    ulong acc = emb_f64_widen(0u);
    bool bad = false;
    for (uint i = 0u; i < m; ++i) {
        ulong ids_idx = (ulong)ids_off + (ulong)i;
        if (ids_idx >= (ulong)ids_end) {
            bad = true;
            continue;
        }
        uint id = 0u;
        if (!emb_decode_id(ids[ids_idx], v, id)) {
            bad = true;
            continue;
        }
        if (id == r) {
            ulong gi = (transposed != 0u)
                ? ((ulong)col * (ulong)m + (ulong)i)
                : ((ulong)i * (ulong)d + (ulong)col);
            ulong g_idx = (ulong)g_off + gi;
            if (g_idx >= (ulong)g_end) {
                bad = true;
                continue;
            }
            acc = emb_f64_add(acc, emb_f64_widen(as_type<uint>(g[g_idx])));
        }
    }
    if (bad) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        grad[dst] = as_type<float>(0x7FC00000u);
        return;
    }
    if (has_pad != 0u && r == pad) {
        grad[dst] = as_type<float>(0u);
        return;
    }
    grad[dst] = as_type<float>(emb_f64_narrow(acc));
}
