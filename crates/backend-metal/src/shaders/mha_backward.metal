// 常駐チェーンの MultiheadAttention backward（イシュー #4519・親 #4488。承認記録
// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-12・§18）が使う新設カーネル。
// ホスト側の呼び出し元は `crate::mha_backward::MetalMhaBackward`（`ops.rs::
// multihead_attention_backward_device_impl` から呼ばれる）。ホストモデルは
// `crate::mha_device_model`（`softmax_vjp_model`・`add_model`）。
//
// ---- なぜ別ファイルか ----
//
// MSL は `newLibraryWithSource` でファイル単位にコンパイルされる。既存ファイル（`mha.metal` の forward
// カーネルを含む）へ足すと、本ファイルがコンパイル不能だった場合に既存カーネルまで実行時に壊れる
// （承認条件 6）ため、別ファイル・別パイプライン型にする。
//
// ---- カーネル ----
//
// - `mha_softmax_vjp_f32`（MT-12）: softmax の VJP `d = y * (g - Σ(g*y))`。Tape 経路の softmax VJP は
//   ホストの f64 実装（`tensor_core::attention_grad_ref::softmax_vjp_rows`）で、次の演算列を持つ。
//     1. `term = g * y` を f32 の積として確定する
//     2. `dot` を `+0.0f64` から index 昇順に `dot += term as f64` と逐次和する
//     3. `d = (y as f64) * (g as f64 - dot)` を f64 で計算し最後に 1 回だけ f32 へ丸める
//   本カーネルは 1 スレッドが 1 行を担当し、同じ式・同じ順序を binary64 の 64bit 整数ソフトウェア
//   エミュレーション（`log_softmax_backward.metal::lsb_f64_*` の逐語複製。接頭辞だけ `mhab_f64_*`）で
//   行う（MSL は `double` 非対応。`.claude/rules/coding-rust.md` の長軸縮約の方針）。1 の f32 積は、
//   f32 同士の積が f64 で厳密に表せることを使い「widen → f64 積 → narrow（1 回の丸め）」で IEEE の
//   f32 乗算と同じ結果にする（GPU の f32 サブノーマルの扱いに依存しない）。
//   ホストモデルと bit 一致する契約（NaN はクラス一致）。
// - `mha_add_f32`: `out[i] = a[i] + b[i]`。Tape の `ew_add_f32`（x の 3 本の reshape ノードからの
//   勾配合流）と同じ単一の f32 加算で、融合しない。
//
// ---- REQ-8（境界検査）・競合・一様性 ----
//
// (a) 1 スレッドが自分の行（softmax VJP）または 1 要素（add）だけを書く（書き込み先が重ならない）。
// (b) 添字は `ulong`。`gid >= rows`／`gid >= numel` の早期 return を維持する。
// (c) バリア・simdgroup 演算を持たないので、早期 return はスレッド単位でよい。
// (d) ホストは `rows >= 1 && len >= 1`／`numel >= 1` のときだけ起動し、grid は 1 以上のスレッドグループ。
// 入出力は別バッファ（ホストが重ねない）。

#include <metal_stdlib>
using namespace metal;

// ---- IEEE 754 binary64 のソフトウェアエミュレーション ----
// `log_softmax_backward.metal` の `lsb_f64_*` の逐語複製（接頭辞のみ置換）。ホスト側の逐語モデルは
// `crate::soft_f64`。

#define MHAB_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define MHAB_F64_EXP_MASK  0x7FFul
#define MHAB_F64_SIGN      0x8000000000000000ul
#define MHAB_F64_QNAN      0x7FF8000000000000ul
#define MHAB_F64_INF       0x7FF0000000000000ul
#define MHAB_F32_QNAN      0x7FC00000u
#define MHAB_F32_INF       0x7F800000u

// 128bit 値（`hi:lo`）を表現する小さな構造体（MSL に `u128`／タプルが
// ないため。`ln_f64_mul64_wide` 系と同型。[`mhab_f64_mul`] 専用）。
struct MhabU128 {
    ulong hi;
    ulong lo;
};

// 正規化済み仮数 `m`（隠れ 1 を bit52 に立てた 53bit 値）と、
// `value = m * 2^(exp_u - 52)` を満たす unbiased 指数 `exp_u` の対
// （[`mhab_f64_normalize_mantissa`] の戻り値）。
struct MhabNormMantissa {
    ulong m;
    long exp_u;
};

// 64bit leading zero count（`clz(0u) == 32` は MSL 仕様で定義済み。
// `soft_f64::clz64` と同一構造）。
inline uint mhab_f64_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`
// の逐語移植。
inline ulong mhab_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? MHAB_F64_QNAN : (sign | MHAB_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & MHAB_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64` の符号反転。NaN も含め符号 bit を無条件に反転する
// （`soft_f64::neg_f64_bits`）。
inline ulong mhab_f64_neg(ulong a) {
    return a ^ MHAB_F64_SIGN;
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` の逐語移植。
inline ulong mhab_f64_add(ulong a, ulong b) {
    ulong sa = a & MHAB_F64_SIGN;
    ulong sb = b & MHAB_F64_SIGN;
    ulong ea = (a >> 52) & MHAB_F64_EXP_MASK;
    ulong eb = (b >> 52) & MHAB_F64_EXP_MASK;
    ulong fa = a & MHAB_F64_FRAC_MASK;
    ulong fb = b & MHAB_F64_FRAC_MASK;

    if (ea == MHAB_F64_EXP_MASK || eb == MHAB_F64_EXP_MASK) {
        bool a_nan = (ea == MHAB_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == MHAB_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return MHAB_F64_QNAN;
        }
        if (ea == MHAB_F64_EXP_MASK && eb == MHAB_F64_EXP_MASK) {
            return (sa == sb) ? a : MHAB_F64_QNAN;
        }
        return (ea == MHAB_F64_EXP_MASK) ? a : b;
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
    if (ea_eff < eb_eff || (ea_eff == eb_eff && ma < mb)) {
        ulong t;
        t = ma; ma = mb; mb = t;
        t = ea_eff; ea_eff = eb_eff; eb_eff = t;
        t = sa; sa = sb; sb = t;
    }
    ma <<= 3;
    mb <<= 3;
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
            return 0ul;
        }
        ulong sh = (ulong)mhab_f64_clz64(m);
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
    if (exp_field >= MHAB_F64_EXP_MASK) {
        return sa | MHAB_F64_INF;
    }
    return sa | (exp_field << 52) | (m & MHAB_F64_FRAC_MASK);
}

// `a - b` = `mhab_f64_add(a, mhab_f64_neg(b))`（`soft_f64::sub_f64_bits`）。
inline ulong mhab_f64_sub(ulong a, ulong b) {
    return mhab_f64_add(a, mhab_f64_neg(b));
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・NaN は quiet NaN
// へ正規化）。`soft_f64::narrow_f64_bits` の逐語移植。
inline uint mhab_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & MHAB_F64_EXP_MASK;
    ulong f = bits & MHAB_F64_FRAC_MASK;
    if (e == MHAB_F64_EXP_MASK) {
        return (f != 0ul) ? MHAB_F32_QNAN : (sign | MHAB_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | MHAB_F32_INF;
    }
    long extra = (ef <= 0l) ? (1l - ef) : 0l;
    long shift_l = 29l + extra;
    if (shift_l >= 54l) {
        return sign;
    }
    uint shift = (uint)shift_l;
    ulong q0 = m >> shift;
    ulong rem = m & ((1ul << shift) - 1ul);
    ulong half_bit = 1ul << (shift - 1u);
    ulong q = q0;
    if (rem > half_bit || (rem == half_bit && (q0 & 1ul) == 1ul)) {
        q += 1ul;
    }
    uint exp_field = (ef <= 0l) ? 0u : (uint)ef;
    if (ef <= 0l) {
        if (q >= (1ul << 23)) {
            exp_field = 1u;
            q -= 1ul << 23;
        }
    } else {
        if (q >= (1ul << 24)) {
            q >>= 1;
            exp_field += 1u;
        }
        q -= 1ul << 23;
    }
    if (exp_field >= 255u) {
        return sign | MHAB_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}

// `u64 x u64` の厳密な 128bit 積（32bit 分割のスクールブック乗算。
// `soft_f64::mul64_wide`／`ln_f64_mul64_wide` の逐語移植）。
inline MhabU128 mhab_f64_mul64_wide(ulong a, ulong b) {
    ulong a_lo = a & 0xFFFFFFFFul;
    ulong a_hi = a >> 32;
    ulong b_lo = b & 0xFFFFFFFFul;
    ulong b_hi = b >> 32;

    ulong lo_lo = a_lo * b_lo;
    ulong hi_lo = a_hi * b_lo;
    ulong lo_hi = a_lo * b_hi;
    ulong hi_hi = a_hi * b_hi;

    ulong mid = (lo_lo >> 32) + (hi_lo & 0xFFFFFFFFul) + (lo_hi & 0xFFFFFFFFul);
    MhabU128 result;
    result.lo = (lo_lo & 0xFFFFFFFFul) | (mid << 32);
    result.hi = hi_hi + (hi_lo >> 32) + (lo_hi >> 32) + (mid >> 32);
    return result;
}

// `(hi,lo)` を右シフト `s`（`0..=128`）した値（`soft_f64::shr128`）。
inline MhabU128 mhab_f64_shr128(ulong hi, ulong lo, uint s) {
    MhabU128 r;
    if (s == 0u) {
        r.hi = hi; r.lo = lo;
    } else if (s >= 128u) {
        r.hi = 0ul; r.lo = 0ul;
    } else if (s < 64u) {
        r.hi = hi >> s;
        r.lo = (lo >> s) | (hi << (64u - s));
    } else if (s == 64u) {
        r.hi = 0ul; r.lo = hi;
    } else {
        r.hi = 0ul; r.lo = hi >> (s - 64u);
    }
    return r;
}

// `(hi,lo)` の下位 `n` bit（`n <= 128`）（`soft_f64::low_bits128`）。
inline MhabU128 mhab_f64_low_bits128(ulong hi, ulong lo, uint n) {
    MhabU128 r;
    if (n == 0u) {
        r.hi = 0ul; r.lo = 0ul;
    } else if (n >= 128u) {
        r.hi = hi; r.lo = lo;
    } else if (n <= 64u) {
        ulong mask = (n == 64u) ? (~0ul) : ((1ul << n) - 1ul);
        r.hi = 0ul; r.lo = lo & mask;
    } else {
        uint n2 = n - 64u;
        ulong mask = (n2 == 64u) ? (~0ul) : ((1ul << n2) - 1ul);
        r.hi = hi & mask; r.lo = lo;
    }
    return r;
}

// `(ahi,alo)` と `(bhi,blo)` の数値比較（`-1`／`0`／`1`）。
inline int mhab_f64_cmp128(ulong ahi, ulong alo, ulong bhi, ulong blo) {
    if (ahi != bhi) {
        return (ahi < bhi) ? -1 : 1;
    }
    if (alo != blo) {
        return (alo < blo) ? -1 : 1;
    }
    return 0;
}

// `f64` の指数・仮数フィールドから「隠れ 1 を bit52 に立てた 53bit
// 仮数」と `value = m * 2^(exp_u-52)` の unbiased 指数の対を求める
// （`e==0 && f==0` の完全ゼロは呼び出し側で排除済みの前提。
// `soft_f64::normalize_f64_mantissa`）。
inline MhabNormMantissa mhab_f64_normalize_mantissa(ulong e, ulong f) {
    MhabNormMantissa r;
    if (e == 0ul) {
        uint lead = 63u - mhab_f64_clz64(f);
        uint shift = 52u - lead;
        r.m = f << shift;
        r.exp_u = -1022l - (long)shift;
    } else {
        r.m = f | (1ul << 52);
        r.exp_u = (long)e - 1023l;
    }
    return r;
}

// `f64 * f64`（最近接偶数丸め）の bit 表現版（NaN は quiet NaN へ
// 正規化）。仮数同士の厳密 106bit 積を `mhab_f64_mul64_wide` で構成し、
// **1 回だけ**丸める（二重丸め回避）。`soft_f64::mul_f64_bits` の
// 逐語移植（`layer_norm.metal::ln_f64_mul` と同一アルゴリズム）。
inline ulong mhab_f64_mul(ulong a, ulong b) {
    ulong sa = a & MHAB_F64_SIGN;
    ulong sb = b & MHAB_F64_SIGN;
    ulong sign = sa ^ sb;
    ulong ea = (a >> 52) & MHAB_F64_EXP_MASK;
    ulong eb = (b >> 52) & MHAB_F64_EXP_MASK;
    ulong fa = a & MHAB_F64_FRAC_MASK;
    ulong fb = b & MHAB_F64_FRAC_MASK;

    bool a_nan = (ea == MHAB_F64_EXP_MASK) && (fa != 0ul);
    bool b_nan = (eb == MHAB_F64_EXP_MASK) && (fb != 0ul);
    if (a_nan || b_nan) {
        return MHAB_F64_QNAN;
    }
    bool a_inf = (ea == MHAB_F64_EXP_MASK);
    bool b_inf = (eb == MHAB_F64_EXP_MASK);
    bool a_zero = (ea == 0ul) && (fa == 0ul);
    bool b_zero = (eb == 0ul) && (fb == 0ul);
    if ((a_zero && b_inf) || (a_inf && b_zero)) {
        return MHAB_F64_QNAN;
    }
    if (a_inf || b_inf) {
        return sign | MHAB_F64_INF;
    }
    if (a_zero || b_zero) {
        return sign;
    }

    MhabNormMantissa na = mhab_f64_normalize_mantissa(ea, fa);
    MhabNormMantissa nb = mhab_f64_normalize_mantissa(eb, fb);
    MhabU128 p = mhab_f64_mul64_wide(na.m, nb.m);
    // `na.m, nb.m ∈ [2^52, 2^53)` のため積は常に `[2^104, 2^106)`。
    // よって `p.hi` は常に非ゼロ（bit104 以上は `hi` 側〈bit64 以降〉に
    // 属する）。
    uint leadpos = 64u + (63u - mhab_f64_clz64(p.hi));
    long exp_u = na.exp_u + nb.exp_u + ((long)leadpos - 104l);
    long shift_normal = (long)leadpos - 52l; // 52 か 53（常に < 64）。

    long biased_before_round = exp_u + 1023l;
    long final_shift_l;
    bool is_subnormal_target;
    if (biased_before_round >= 1l) {
        final_shift_l = shift_normal;
        is_subnormal_target = false;
    } else {
        final_shift_l = shift_normal + (1l - biased_before_round);
        is_subnormal_target = true;
    }

    if (final_shift_l < 0l || final_shift_l >= 128l) {
        // 到達性: 本カーネルの実用値域（`f32` 由来の `x`／`eps`／
        // `weight` から生じる soft-f64 中間値）では発生しない極端な
        // underflow。安全側として `±0` へ丸める。
        return sign;
    }
    uint final_shift = (uint)final_shift_l;
    MhabU128 q = mhab_f64_shr128(p.hi, p.lo, final_shift);
    ulong m = q.lo; // `q.hi` は常に 0（呼び出し前提の値域より）。
    MhabU128 rem = mhab_f64_low_bits128(p.hi, p.lo, final_shift);
    ulong half_hi = 0ul;
    ulong half_lo = 0ul;
    if (final_shift > 0u) {
        if (final_shift - 1u < 64u) {
            half_lo = 1ul << (final_shift - 1u);
        } else {
            half_hi = 1ul << (final_shift - 1u - 64u);
        }
    }
    int cmp = mhab_f64_cmp128(rem.hi, rem.lo, half_hi, half_lo);
    bool round_up = (cmp > 0) || (cmp == 0 && (m & 1ul) == 1ul);
    if (round_up) {
        m += 1ul;
    }

    if (!is_subnormal_target) {
        long exp_final = exp_u;
        if (m >= (1ul << 53)) {
            m >>= 1;
            exp_final += 1l;
        }
        long biased_final = exp_final + 1023l;
        if (biased_final >= (long)MHAB_F64_EXP_MASK) {
            return sign | MHAB_F64_INF;
        }
        return sign | (((ulong)biased_final) << 52) | (m & MHAB_F64_FRAC_MASK);
    } else {
        if (m >= (1ul << 52)) {
            return sign | (1ul << 52);
        }
        return sign | m;
    }
}

kernel void mha_softmax_vjp_f32(
    device const float* y [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= rows || len == 0u) {
        return;
    }
    ulong base = (ulong)gid * (ulong)len;
    ulong dot = mhab_f64_widen(as_type<uint>(0.0f));
    for (uint a = 0u; a < len; a++) {
        ulong idx = base + (ulong)a;
        ulong prod = mhab_f64_mul(
            mhab_f64_widen(as_type<uint>(g[idx])), mhab_f64_widen(as_type<uint>(y[idx])));
        uint term = mhab_f64_narrow(prod);
        dot = mhab_f64_add(dot, mhab_f64_widen(term));
    }
    for (uint a = 0u; a < len; a++) {
        ulong idx = base + (ulong)a;
        ulong diff = mhab_f64_sub(mhab_f64_widen(as_type<uint>(g[idx])), dot);
        ulong d = mhab_f64_mul(mhab_f64_widen(as_type<uint>(y[idx])), diff);
        out[idx] = as_type<float>(mhab_f64_narrow(d));
    }
}

kernel void mha_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& numel [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= numel) {
        return;
    }
    out[(ulong)gid] = a[(ulong)gid] + b[(ulong)gid];
}
