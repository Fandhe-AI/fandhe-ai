// tape の Embedding 逆伝播（`BackendOps::embedding_backward`。#4838）の MSL。起動側は
// `crate::embedding_backward_csr`、ホスト逐語モデルは `embedding_backward_csr_model.rs::backward_csr_model`。
// 新設の MSL で既存の `.metal` は変更しない。
//
// # 方式
// 汎用 `scatter_add_f32` は 1 スレッドが出力 1 要素を担当し index を全件走査する（N 回）。本カーネルは
// ホストが作った区間（`offsets[V+1]`・`perm[N]`＝id で安定ソートした元の添字）を使い、各スレッドが
// 自分の行に属する添字だけを `i` の昇順で soft-f64 蓄積する（総加算数 N*D）。加算順・精度は
// `scatter(Add)` と同一で bit 一致する。加算が 1 回だけでも bit コピーへ近道しない（`+0 + (-0) = +0`）。
// padding 行は NaN が蓄積されていても最後に +0 で上書きする。
// `ebc_f64_*` は `gather_scatter.metal::gs_f64_*` の接頭辞だけを変えた逐語複製
// （`tests/embedding_backward_csr_source_evidence.rs` がドリフトを検出する）。
//
// # REQ-8
// 早期 return は `gid >= v * d` の 1 形だけ。`offsets`・`perm`・`g`・`out` の各終端（`*_end`。要素単位の
// バッファ実長）と区間の整合を読み出し前に `ulong` で確かめ、違反は `status[0] = 1`（relaxed store）と
// NaN 出力にする（書き込み先が範囲外なら書かず status のみ）。barrier・threadgroup memory・simdgroup は使わない。

#include <metal_stdlib>
using namespace metal;

// ---- IEEE 754 binary64 逐次加算のソフトウェアエミュレーション（`gather_scatter.metal` の逐語複製）----
#define EBC_F64_SIGN      0x8000000000000000ul
#define EBC_F64_EXP_MASK  0x7FFul
#define EBC_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define EBC_F64_QNAN      0x7FF8000000000000ul
#define EBC_F64_INF       0x7FF0000000000000ul
#define EBC_F32_QNAN      0x7FC00000u
#define EBC_F32_INF       0x7F800000u

// 64bit leading zero count を 32bit `clz` 2 回で構成する（`clz(0u) == 32`
// は MSL 仕様で定義済み。`soft_f64::clz64`／`bias_clz64` と同一構造）。
inline uint ebc_f64_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`。
inline ulong ebc_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? EBC_F64_QNAN : (sign | EBC_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & EBC_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` と同一手順。
inline ulong ebc_f64_add(ulong a, ulong b) {
    ulong sa = a & EBC_F64_SIGN;
    ulong sb = b & EBC_F64_SIGN;
    ulong ea = (a >> 52) & EBC_F64_EXP_MASK;
    ulong eb = (b >> 52) & EBC_F64_EXP_MASK;
    ulong fa = a & EBC_F64_FRAC_MASK;
    ulong fb = b & EBC_F64_FRAC_MASK;

    if (ea == EBC_F64_EXP_MASK || eb == EBC_F64_EXP_MASK) {
        bool a_nan = (ea == EBC_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == EBC_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return EBC_F64_QNAN;
        }
        if (ea == EBC_F64_EXP_MASK && eb == EBC_F64_EXP_MASK) {
            return (sa == sb) ? a : EBC_F64_QNAN;
        }
        return (ea == EBC_F64_EXP_MASK) ? a : b;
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
        ulong sh = (ulong)ebc_f64_clz64(m);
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
    if (exp_field >= EBC_F64_EXP_MASK) {
        return sa | EBC_F64_INF;
    }
    return sa | (exp_field << 52) | (m & EBC_F64_FRAC_MASK);
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・underflow は f32
// subnormal／`±0`。NaN は quiet NaN へ正規化）。`soft_f64::narrow_f64_bits`。
inline uint ebc_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & EBC_F64_EXP_MASK;
    ulong f = bits & EBC_F64_FRAC_MASK;
    if (e == EBC_F64_EXP_MASK) {
        return (f != 0ul) ? EBC_F32_QNAN : (sign | EBC_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | EBC_F32_INF;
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
        return sign | EBC_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}

// 1 スレッド `out` の 1 要素（`gid < v * d`）。`out` は全要素を上書きする（加算ではない）。
// ---- f32 項の binary64 逐次和（途中の和が正確な間は整数で足す）。ホスト逐語モデルは `exact_sum.rs`----
// 和を「奇数 i × 2^e」で正確に持ち、有効桁が 53 bit を超える項か NaN・inf の項でその直前の和を binary64 に
// 直して `ebc_f64_add` へ移る。結果は `ebc_f64_add` だけの逐次和と bit 一致する。
struct EbcXAcc {
    long i;
    int e;
    uint slow;
    ulong f;
};

inline uint ebc_x_bitlen(ulong x) {
    return 64u - ebc_f64_clz64(x);
}

inline uint ebc_x_ctz64(ulong x) {
    uint lo = (uint)x;
    return (lo != 0u) ? ctz(lo) : (32u + ctz((uint)(x >> 32)));
}

inline ulong ebc_x_mag(long v) {
    return (v < 0l) ? (0ul - as_type<ulong>(v)) : as_type<ulong>(v);
}

inline long ebc_x_shl(long v, uint d) {
    return as_type<long>(as_type<ulong>(v) << d);
}

// 奇数 × 2^e（|i| < 2^53）を binary64 の bit 列へ。0 は +0。
inline ulong ebc_x_to_f64(long i, int e) {
    if (i == 0l) {
        return 0ul;
    }
    ulong sign = (i < 0l) ? EBC_F64_SIGN : 0ul;
    ulong a = ebc_x_mag(i);
    uint p = ebc_x_bitlen(a) - 1u;
    ulong exp = (ulong)((int)p + e + 1023);
    ulong frac = (a << (52u - p)) & EBC_F64_FRAC_MASK;
    return sign | (exp << 52) | frac;
}

inline EbcXAcc ebc_x_init() {
    EbcXAcc a;
    a.i = 0l;
    a.e = 0;
    a.slow = 0u;
    a.f = 0ul;
    return a;
}

// 整数経路で足せたら true（a を更新）。足せなければ a を変えず false。
inline bool ebc_x_try(thread EbcXAcc& a, uint bits) {
    uint exp = (bits >> 23) & 0xFFu;
    uint frac = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return false;
    }
    uint m = (exp == 0u) ? frac : (frac | 0x800000u);
    int e = (exp == 0u) ? -149 : ((int)exp - 150);
    if (m == 0u) {
        return true;
    }
    uint tz = ctz(m);
    m >>= tz;
    e += (int)tz;
    long t = ((bits >> 31) != 0u) ? -(long)m : (long)m;
    if (a.i == 0l) {
        a.i = t;
        a.e = e;
        return true;
    }
    long x;
    long y;
    int lo;
    if (e >= a.e) {
        uint d = (uint)(e - a.e);
        if (ebc_x_bitlen((ulong)m) + d > 62u) {
            return false;
        }
        x = a.i;
        y = ebc_x_shl(t, d);
        lo = a.e;
    } else {
        uint d = (uint)(a.e - e);
        if (ebc_x_bitlen(ebc_x_mag(a.i)) + d > 62u) {
            return false;
        }
        x = ebc_x_shl(a.i, d);
        y = t;
        lo = e;
    }
    long s = x + y;
    if (s == 0l) {
        a.i = 0l;
        a.e = 0;
        return true;
    }
    ulong mag = ebc_x_mag(s);
    uint sz = ebc_x_ctz64(mag);
    mag >>= sz;
    if (ebc_x_bitlen(mag) > 53u) {
        return false;
    }
    a.i = (s < 0l) ? -(long)mag : (long)mag;
    a.e = lo + (int)sz;
    return true;
}

inline void ebc_x_add(thread EbcXAcc& a, uint bits) {
    if (a.slow == 0u) {
        if (ebc_x_try(a, bits)) {
            return;
        }
        a.slow = 1u;
        a.f = ebc_x_to_f64(a.i, a.e);
    }
    a.f = ebc_f64_add(a.f, ebc_f64_widen(bits));
}

inline ulong ebc_x_f64(EbcXAcc a) {
    return (a.slow != 0u) ? a.f : ebc_x_to_f64(a.i, a.e);
}

kernel void embedding_bwd_csr_f32(
    device const float* g [[buffer(0)]],
    device const uint* perm [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device float* out [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    constant uint& v [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    constant uint& n [[buffer(7)]],
    constant uint& has_pad [[buffer(8)]],
    constant uint& pad [[buffer(9)]],
    constant uint& g_end [[buffer(10)]],
    constant uint& perm_end [[buffer(11)]],
    constant uint& offsets_end [[buffer(12)]],
    constant uint& out_end [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)v * (ulong)d;
    if ((ulong)gid >= total) {
        return;
    }
    if ((ulong)gid >= (ulong)out_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    uint r = gid / d;
    uint col = gid % d;
    if ((ulong)r + 1ul >= (ulong)offsets_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    uint start = offsets[r];
    uint end = offsets[r + 1u];
    if (start > end || end > n || (ulong)end > (ulong)perm_end) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    // padding 行は出力が +0 固定のため加算だけを省く（範囲検査は残す）。
    bool skip_add = (has_pad != 0u && r == pad);
    EbcXAcc acc = ebc_x_init();
    bool bad = false;
    for (uint k = start; k < end; ++k) {
        uint i = perm[k];
        if (i >= n) {
            bad = true;
            continue;
        }
        ulong g_idx = (ulong)i * (ulong)d + (ulong)col;
        if (g_idx >= (ulong)g_end) {
            bad = true;
            continue;
        }
        if (!skip_add) {
            ebc_x_add(acc, as_type<uint>(g[g_idx]));
        }
    }
    if (bad) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        out[gid] = as_type<float>(0x7FC00000u);
        return;
    }
    if (skip_add) {
        out[gid] = as_type<float>(0u);
        return;
    }
    out[gid] = as_type<float>(ebc_f64_narrow(ebc_x_f64(acc)));
}
