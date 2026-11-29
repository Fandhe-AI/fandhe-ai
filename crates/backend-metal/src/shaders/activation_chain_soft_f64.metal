// 常駐学習チェーンの活性化部品（Sigmoid forward・Sigmoid／Tanh／GELU backward）を Tape（ホスト）と
// bit 一致させる soft-f64 ヘルパー群（イシュー #4576・親 #4488。承認記録
// `docs/backend-metal-resident-stage23-unsafe-audit.md` §23。行 ID MT-15 の範囲内・新規 `unsafe` 0）。
//
// 役割: 単独ではカーネルを持たない。`activation_device_model.rs` が (1) Sigmoid forward の生成ソースの
// 先頭、(2) `activation_chain_backward.metal` の先頭へ連結する（MSL は `newLibraryWithSource` で個別の
// 翻訳単位になるため、連結して 1 つの翻訳単位にする）。
//
// 背景: Tape は Sigmoid forward をホストの `expf`（f32）、GELU backward の係数をホストの f64 計算で行い、
// 係数と上流勾配の積もホストの f32 で行う。MSL は `double` を持たず `metal::precise::exp` もホスト libm と
// 最終桁がずれ、f32 の演算は flush-to-zero されうる。そこで **f32 の演算も f64 の演算も整数演算の
// soft-f64 で再現する**（浮動小数点命令を使わない）。f32 の `+ - * /` は「f32 → f64（無損失）→ soft-f64
// 演算（最近接偶数丸め）→ f32 へ 1 回丸め」で再現し、53 ≥ 2·24+2 により直接演算と結果が変わらない
// （二重丸めの安全性）。
//
// ホストモデル（逐語対応）: `crates/backend-metal/src/activation_soft_model.rs`。定数 `ACT_C_*` は同ファイルの
// `CONST_TABLE` と同じ bit（`tests/activation_chain_source_evidence.rs` が固定する）。`act_f64_*` の
// 基礎演算は `batch_norm.metal` の `bn_f64_*` の接頭辞違いの逐語複製（同テストがドリフトを検出する）。
//
// 契約（§11.1 の (c)）: barrier・simd 演算・threadgroup memory・atomic・pragma を使わない。ループは
// データ非依存の固定回数のみ（`act_f64_exp` は分岐だけで反復しない）。`act_f64_exp` はホスト libm と
// 全入力で bit 一致するとは主張しない（Mac 実機の全数照合 G1 で決める。監査記録 §23）。
#include <metal_stdlib>
using namespace metal;

#define ACT_F64_SIGN      0x8000000000000000ul
#define ACT_F64_EXP_MASK  0x7FFul
#define ACT_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define ACT_F64_QNAN      0x7FF8000000000000ul
#define ACT_F64_INF       0x7FF0000000000000ul
#define ACT_F32_QNAN      0x7FC00000u
#define ACT_F32_INF       0x7F800000u

// 128bit 値（`hi:lo`）を表現する小さな構造体（MSL に `u128`／タプルが
// ないため。[`act_f64_mul64_wide`]／[`act_f64_shr128`]／
// [`act_f64_low_bits128`] の戻り値に使う）。
struct ActU128 {
    ulong hi;
    ulong lo;
};

// 正規化済み仮数 `m`（隠れ 1 を bit52 に立てた 53bit 値）と、
// `value = m * 2^(exp_u - 52)` を満たす unbiased 指数 `exp_u` の対
// （[`act_f64_normalize_mantissa`] の戻り値）。
struct ActNormMantissa {
    ulong m;
    long exp_u;
};

// 64bit leading zero count を 32bit `clz` 2 回で構成する（`clz(0u) == 32`
// は MSL 仕様で定義済み。`soft_f64::clz64` と同一構造）。
inline uint act_f64_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`。
inline ulong act_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? ACT_F64_QNAN : (sign | ACT_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & ACT_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64` の符号反転。NaN も含め符号 bit を無条件に反転する。
inline ulong act_f64_neg(ulong a) {
    return a ^ ACT_F64_SIGN;
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` と同一手順（特殊値 → ガード 3 bit 付き桁合わせ
// → 加減算 → 正規化 → 丸め）。
inline ulong act_f64_add(ulong a, ulong b) {
    ulong sa = a & ACT_F64_SIGN;
    ulong sb = b & ACT_F64_SIGN;
    ulong ea = (a >> 52) & ACT_F64_EXP_MASK;
    ulong eb = (b >> 52) & ACT_F64_EXP_MASK;
    ulong fa = a & ACT_F64_FRAC_MASK;
    ulong fb = b & ACT_F64_FRAC_MASK;

    if (ea == ACT_F64_EXP_MASK || eb == ACT_F64_EXP_MASK) {
        bool a_nan = (ea == ACT_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == ACT_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return ACT_F64_QNAN;
        }
        if (ea == ACT_F64_EXP_MASK && eb == ACT_F64_EXP_MASK) {
            return (sa == sb) ? a : ACT_F64_QNAN;
        }
        return (ea == ACT_F64_EXP_MASK) ? a : b;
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
        ulong sh = (ulong)act_f64_clz64(m);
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
    if (exp_field >= ACT_F64_EXP_MASK) {
        return sa | ACT_F64_INF;
    }
    return sa | (exp_field << 52) | (m & ACT_F64_FRAC_MASK);
}


// `a - b` = [`act_f64_add`]`(a, `[`act_f64_neg`]`(b))`。
inline ulong act_f64_sub(ulong a, ulong b) {
    return act_f64_add(a, act_f64_neg(b));
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・underflow は f32
// subnormal／`±0`。NaN は quiet NaN へ正規化）。`soft_f64::narrow_f64_bits`。
inline uint act_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & ACT_F64_EXP_MASK;
    ulong f = bits & ACT_F64_FRAC_MASK;
    if (e == ACT_F64_EXP_MASK) {
        return (f != 0ul) ? ACT_F32_QNAN : (sign | ACT_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | ACT_F32_INF;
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
        return sign | ACT_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}

// `u64 x u64` の厳密な 128bit 積（32bit 分割のスクールブック乗算。
// `soft_f64::mul64_wide` の逐語移植）。
inline ActU128 act_f64_mul64_wide(ulong a, ulong b) {
    ulong a_lo = a & 0xFFFFFFFFul;
    ulong a_hi = a >> 32;
    ulong b_lo = b & 0xFFFFFFFFul;
    ulong b_hi = b >> 32;

    ulong lo_lo = a_lo * b_lo;
    ulong hi_lo = a_hi * b_lo;
    ulong lo_hi = a_lo * b_hi;
    ulong hi_hi = a_hi * b_hi;

    ulong mid = (lo_lo >> 32) + (hi_lo & 0xFFFFFFFFul) + (lo_hi & 0xFFFFFFFFul);
    ActU128 result;
    result.lo = (lo_lo & 0xFFFFFFFFul) | (mid << 32);
    result.hi = hi_hi + (hi_lo >> 32) + (lo_hi >> 32) + (mid >> 32);
    return result;
}

// `(hi,lo)` を右シフト `s`（`0..=128`）した値（`soft_f64::shr128`）。
inline ActU128 act_f64_shr128(ulong hi, ulong lo, uint s) {
    ActU128 r;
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
inline ActU128 act_f64_low_bits128(ulong hi, ulong lo, uint n) {
    ActU128 r;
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
inline int act_f64_cmp128(ulong ahi, ulong alo, ulong bhi, ulong blo) {
    if (ahi != bhi) {
        return (ahi < bhi) ? -1 : 1;
    }
    if (alo != blo) {
        return (alo < blo) ? -1 : 1;
    }
    return 0;
}

// `f64` の指数・仮数フィールド（`e`：バイアス済み・`f`：フラクション。
// `e==0 && f==0` の完全ゼロは呼び出し側で排除済みの前提）から
// 「隠れ 1 を bit52 に立てた 53bit 仮数」と `value = m * 2^(exp_u-52)`
// の unbiased 指数の対を求める（`soft_f64::normalize_f64_mantissa`）。
inline ActNormMantissa act_f64_normalize_mantissa(ulong e, ulong f) {
    ActNormMantissa r;
    if (e == 0ul) {
        uint lead = 63u - act_f64_clz64(f);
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
// 正規化）。仮数同士の厳密 106bit 積を [`act_f64_mul64_wide`] で構成し、
// **1 回だけ**丸める（中間で `f32` はもとより暫定 `f64` へも丸めない。
// 二重丸め回避）。`soft_f64::mul_f64_bits` の逐語移植。
inline ulong act_f64_mul(ulong a, ulong b) {
    ulong sa = a & ACT_F64_SIGN;
    ulong sb = b & ACT_F64_SIGN;
    ulong sign = sa ^ sb;
    ulong ea = (a >> 52) & ACT_F64_EXP_MASK;
    ulong eb = (b >> 52) & ACT_F64_EXP_MASK;
    ulong fa = a & ACT_F64_FRAC_MASK;
    ulong fb = b & ACT_F64_FRAC_MASK;

    bool a_nan = (ea == ACT_F64_EXP_MASK) && (fa != 0ul);
    bool b_nan = (eb == ACT_F64_EXP_MASK) && (fb != 0ul);
    if (a_nan || b_nan) {
        return ACT_F64_QNAN;
    }
    bool a_inf = (ea == ACT_F64_EXP_MASK);
    bool b_inf = (eb == ACT_F64_EXP_MASK);
    bool a_zero = (ea == 0ul) && (fa == 0ul);
    bool b_zero = (eb == 0ul) && (fb == 0ul);
    if ((a_zero && b_inf) || (a_inf && b_zero)) {
        return ACT_F64_QNAN;
    }
    if (a_inf || b_inf) {
        return sign | ACT_F64_INF;
    }
    if (a_zero || b_zero) {
        return sign;
    }

    ActNormMantissa na = act_f64_normalize_mantissa(ea, fa);
    ActNormMantissa nb = act_f64_normalize_mantissa(eb, fb);
    ActU128 p = act_f64_mul64_wide(na.m, nb.m);
    // `na.m, nb.m ∈ [2^52, 2^53)` のため積は常に `[2^104, 2^106)`。
    // よって `p.hi` は常に非ゼロ（bit104 以上は `hi` 側〈bit64 以降〉に
    // 属する）。
    uint leadpos = 64u + (63u - act_f64_clz64(p.hi));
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
    ActU128 q = act_f64_shr128(p.hi, p.lo, final_shift);
    ulong m = q.lo; // `q.hi` は常に 0（呼び出し前提の値域より）。
    ActU128 rem = act_f64_low_bits128(p.hi, p.lo, final_shift);
    ulong half_hi = 0ul;
    ulong half_lo = 0ul;
    if (final_shift > 0u) {
        if (final_shift - 1u < 64u) {
            half_lo = 1ul << (final_shift - 1u);
        } else {
            half_hi = 1ul << (final_shift - 1u - 64u);
        }
    }
    int cmp = act_f64_cmp128(rem.hi, rem.lo, half_hi, half_lo);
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
        if (biased_final >= (long)ACT_F64_EXP_MASK) {
            return sign | ACT_F64_INF;
        }
        return sign | (((ulong)biased_final) << 52) | (m & ACT_F64_FRAC_MASK);
    } else {
        if (m >= (1ul << 52)) {
            return sign | (1ul << 52);
        }
        return sign | m;
    }
}

// `(hi,lo)`（128bit・呼び出し前提: 商が 64bit に収まる）を 64bit の
// 非ゼロ除数 `d` で割る筆算除算（2 進 shift-subtract 方式。
// `soft_f64::div64_wide` の逐語移植）。剰余 `rem` は各ステップで `d`
// 未満に保たれるため `d` が 64bit に収まる限り overflow しない。
// [`act_f64_div`] 専用ヘルパー。
inline void act_f64_div64_wide(ulong hi, ulong lo, ulong d, thread ulong &quotient_out, thread ulong &remainder_out) {
    ulong rem = 0ul;
    ulong q = 0ul;
    for (int i = 127; i >= 0; i--) {
        ulong bit = (i >= 64) ? ((hi >> (uint)(i - 64)) & 1ul) : ((lo >> (uint)i) & 1ul);
        rem = (rem << 1) | bit;
        if (rem >= d) {
            rem -= d;
            q = (q << 1) | 1ul;
        } else {
            q = q << 1;
        }
    }
    quotient_out = q;
    remainder_out = rem;
}

// `f64 / f64`（最近接偶数丸め）の bit 表現版（NaN は quiet NaN へ
// 正規化）。`soft_f64::div_f64_bits` の逐語移植——`mean`／`var` を
// `sum * recip(hidden)`（Newton 近似逆数との積）ではなく本関数の
// **正しく丸めた除算**で求めることで、一様行（例 `x=[1e30f32;49]`）
// のような「割り切れる」ケースで Newton 近似特有の 1 ULP 誤差が
// 悪化するのを防ぐ（PR #1671 codex-review・Cursor Bugbot 指摘。
// イシュー #1596）。アルゴリズムのコメントは `soft_f64::div_f64_bits`
// を参照（本関数は逐語移植のため二重に説明しない）。
inline ulong act_f64_div(ulong a, ulong b) {
    ulong sa = a & ACT_F64_SIGN;
    ulong sb = b & ACT_F64_SIGN;
    ulong sign = sa ^ sb;
    ulong ea = (a >> 52) & ACT_F64_EXP_MASK;
    ulong eb = (b >> 52) & ACT_F64_EXP_MASK;
    ulong fa = a & ACT_F64_FRAC_MASK;
    ulong fb = b & ACT_F64_FRAC_MASK;

    bool a_nan = (ea == ACT_F64_EXP_MASK) && (fa != 0ul);
    bool b_nan = (eb == ACT_F64_EXP_MASK) && (fb != 0ul);
    if (a_nan || b_nan) {
        return ACT_F64_QNAN;
    }
    bool a_inf = (ea == ACT_F64_EXP_MASK);
    bool b_inf = (eb == ACT_F64_EXP_MASK);
    bool a_zero = (ea == 0ul) && (fa == 0ul);
    bool b_zero = (eb == 0ul) && (fb == 0ul);
    if ((a_inf && b_inf) || (a_zero && b_zero)) {
        return ACT_F64_QNAN;
    }
    if (a_inf) {
        return sign | ACT_F64_INF;
    }
    if (b_inf) {
        return sign;
    }
    if (b_zero) {
        return sign | ACT_F64_INF;
    }
    if (a_zero) {
        return sign;
    }

    ActNormMantissa na = act_f64_normalize_mantissa(ea, fa);
    ActNormMantissa nb = act_f64_normalize_mantissa(eb, fb);
    // `S = 55`: `ma/mb ∈ (0.5,2)` のため商は `[2^54,2^56)` に収まり、
    // 53bit 仮数 + 2bit（guard/round）の精度が確保できる最小の追加
    // シフト量（`soft_f64::div_f64_bits` と同じ定数）。
    const uint S = 55u;
    ActU128 num = act_f64_mul64_wide(na.m, 1ul << S);
    ulong raw_q;
    ulong rem;
    act_f64_div64_wide(num.hi, num.lo, nb.m, raw_q, rem);
    ulong q = raw_q | (ulong)(rem != 0ul ? 1ul : 0ul);
    // `q` は非ゼロ（呼び出し前提より `na.m`／`nb.m` はいずれも非ゼロ）。
    uint leadpos = 63u - act_f64_clz64(q);
    long exp_u = na.exp_u - nb.exp_u + ((long)leadpos - (long)S);
    long shift_normal = (long)leadpos - 52l; // 2 か 3（`leadpos` が 54 か 55）。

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

    if (final_shift_l < 0l || final_shift_l >= 64l) {
        // 到達性: 本カーネルの実用値域（`f32` 由来の `sum`／`hidden`）
        // では発生しない極端な underflow。安全側として `±0` へ丸める。
        return sign;
    }
    uint final_shift = (uint)final_shift_l;
    ulong m = (final_shift == 0u) ? q : (q >> final_shift);
    ulong low_mask = (final_shift >= 64u) ? ~0ul : ((1ul << final_shift) - 1ul);
    ulong rem_low = (final_shift == 0u) ? 0ul : (q & low_mask);
    // `half`（MSL の予約型 `half` と衝突するため `half_bit` と命名）。
    ulong half_bit = (final_shift == 0u) ? 0ul : (1ul << (final_shift - 1u));
    bool round_up = (rem_low > half_bit) || (rem_low == half_bit && (m & 1ul) == 1ul);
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
        if (biased_final >= (long)ACT_F64_EXP_MASK) {
            return sign | ACT_F64_INF;
        }
        return sign | (((ulong)biased_final) << 52) | (m & ACT_F64_FRAC_MASK);
    } else {
        if (m >= (1ul << 52)) {
            return sign | (1ul << 52);
        }
        return sign | m;
    }
}

// ---- 定数（`activation_soft_model.rs::CONST_TABLE` と同じ bit） ----
#define ACT_C_EXP_LN2_HI 0x3FE62E42FEE00000ul
#define ACT_C_EXP_LN2_LO 0x3DEA39EF35793C76ul
#define ACT_C_EXP_INV_LN2 0x3FF71547652B82FEul
#define ACT_C_EXP_P1 0x3FC555555555553Eul
#define ACT_C_EXP_P2 0xBF66C16C16BEBD93ul
#define ACT_C_EXP_P3 0x3F11566AAF25DE2Cul
#define ACT_C_EXP_P4 0xBEBBBD41C5D26BF1ul
#define ACT_C_EXP_P5 0x3E66376972BEA4D0ul
#define ACT_C_EXP_O_THRESHOLD 0x40862E42FEFA39EFul
#define ACT_C_EXP_U_THRESHOLD 0xC0874910D52D3051ul
#define ACT_C_ERF_A1 0x3FD04F20C6EC5A7Eul
#define ACT_C_ERF_A2 0xBFD23531CC3C1469ul
#define ACT_C_ERF_A3 0x3FF6BE1C55BAE157ul
#define ACT_C_ERF_A4 0xBFF7401C57014C39ul
#define ACT_C_ERF_A5 0x3FF0FB844255A12Dul
#define ACT_C_ERF_P 0x3FD4F740A93D7B8Cul
#define ACT_C_GELU_INV_SQRT2 0x3FE6A09E667F3BCDul
#define ACT_C_GELU_INV_SQRT_2PI 0x3FD9884533D43651ul
#define ACT_C_ONE 0x3FF0000000000000ul
#define ACT_C_TWO 0x4000000000000000ul
#define ACT_C_HALF 0x3FE0000000000000ul
#define ACT_C_NEG_HALF 0xBFE0000000000000ul

// ---- f64 の比較・整数変換（整数演算のみ。ホストモデルの同名関数の逐語移植） ----
inline bool act_f64_is_nan(ulong a) {
    return (a & ~ACT_F64_SIGN) > ACT_F64_INF;
}

// 符号付き大小比較用のキー（`±0` は同値。NaN は呼び出し側で除外済みの前提）。
inline long act_f64_key(ulong a) {
    long mag = (long)(a & ~ACT_F64_SIGN);
    return ((a & ACT_F64_SIGN) != 0ul) ? -mag : mag;
}

inline bool act_f64_lt(ulong a, ulong b) {
    return act_f64_key(a) < act_f64_key(b);
}

// ホストの `x < 0.0`（`-0.0` と NaN は偽）。
inline bool act_f64_lt_zero(ulong a) {
    return !act_f64_is_nan(a) && ((a & ACT_F64_SIGN) != 0ul) && ((a & ~ACT_F64_SIGN) != 0ul);
}

// 有限かつ `|v| < 2^31` の f64 を 0 方向へ切り捨てた整数（呼び出し側が範囲を保証する）。
inline int act_f64_trunc_i32(ulong a) {
    long e = (long)((a >> 52) & ACT_F64_EXP_MASK);
    if (e < 1023) {
        return 0;
    }
    uint sh = (uint)(e - 1023);
    ulong mant = (a & ACT_F64_FRAC_MASK) | (1ul << 52);
    int mag = (int)(mant >> (52u - sh));
    return ((a & ACT_F64_SIGN) != 0ul) ? -mag : mag;
}

// `int` の厳密な f64 変換。
inline ulong act_f64_from_i32(int k) {
    if (k == 0) {
        return 0ul;
    }
    ulong sign = (k < 0) ? ACT_F64_SIGN : 0ul;
    ulong mag = (k < 0) ? (ulong)(-(long)k) : (ulong)k;
    uint p = 63u - act_f64_clz64(mag);
    ulong frac = (mag << (52u - p)) & ACT_F64_FRAC_MASK;
    return sign | (((ulong)p + 1023ul) << 52) | frac;
}

// `y * 2^k`（`y` は `[0.5, 2)` の正の正規数）。結果が subnormal になる範囲は 2 段（厳密な拡大 → 1 回の丸め）。
inline ulong act_f64_scale_pow2(ulong y, int k) {
    long ey = (long)((y >> 52) & ACT_F64_EXP_MASK);
    long field = ey + (long)k;
    ulong ybase = y & ~(ACT_F64_EXP_MASK << 52);
    if (field >= 2047) {
        return ACT_F64_INF;
    }
    if (field >= 1) {
        return ybase | (((ulong)field) << 52);
    }
    ulong up = ybase | (((ulong)(field + 200)) << 52);
    ulong down = ((ulong)(1023 - 200)) << 52;
    return act_f64_mul(up, down);
}

// `exp(x)`（f64。fdlibm `e_exp.c` の演算列。ホストモデル `exp_f64_bits` の逐語移植）。
inline ulong act_f64_exp(ulong x) {
    if (act_f64_is_nan(x)) {
        return ACT_F64_QNAN;
    }
    if (act_f64_lt(ACT_C_EXP_O_THRESHOLD, x)) {
        return ACT_F64_INF;
    }
    if (act_f64_lt(x, ACT_C_EXP_U_THRESHOLD)) {
        return 0ul;
    }
    ulong t = act_f64_mul(x, ACT_C_EXP_INV_LN2);
    ulong half_bit = ((x & ACT_F64_SIGN) != 0ul) ? ACT_C_NEG_HALF : ACT_C_HALF;
    int k = act_f64_trunc_i32(act_f64_add(t, half_bit));
    ulong kf = act_f64_from_i32(k);
    ulong hi = act_f64_sub(x, act_f64_mul(kf, ACT_C_EXP_LN2_HI));
    ulong lo = act_f64_mul(kf, ACT_C_EXP_LN2_LO);
    ulong r = act_f64_sub(hi, lo);
    ulong tt = act_f64_mul(r, r);
    ulong p = act_f64_add(ACT_C_EXP_P4, act_f64_mul(tt, ACT_C_EXP_P5));
    p = act_f64_add(ACT_C_EXP_P3, act_f64_mul(tt, p));
    p = act_f64_add(ACT_C_EXP_P2, act_f64_mul(tt, p));
    p = act_f64_add(ACT_C_EXP_P1, act_f64_mul(tt, p));
    ulong c = act_f64_sub(r, act_f64_mul(tt, p));
    ulong q = act_f64_div(act_f64_mul(r, c), act_f64_sub(ACT_C_TWO, c));
    ulong y = act_f64_sub(ACT_C_ONE, act_f64_sub(act_f64_sub(lo, q), hi));
    return act_f64_scale_pow2(y, k);
}

// ---- f32 演算の再現（ビット列 `uint` で受け渡す。FTZ に依存しない） ----
inline uint act_f32_add(uint a, uint b) {
    return act_f64_narrow(act_f64_add(act_f64_widen(a), act_f64_widen(b)));
}
inline uint act_f32_sub(uint a, uint b) {
    return act_f64_narrow(act_f64_sub(act_f64_widen(a), act_f64_widen(b)));
}
inline uint act_f32_mul(uint a, uint b) {
    return act_f64_narrow(act_f64_mul(act_f64_widen(a), act_f64_widen(b)));
}
inline uint act_f32_div(uint a, uint b) {
    return act_f64_narrow(act_f64_div(act_f64_widen(a), act_f64_widen(b)));
}

// ホストの `x >= 0.0`（NaN は偽。`-0.0` は真）。
inline bool act_f32_ge_zero(uint a) {
    uint mag = a & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return false;
    }
    return (mag == 0u) || ((a & 0x80000000u) == 0u);
}

// `expf` の再現（f64 の `exp` を 1 回の丸めで f32 へ戻す）。
inline uint act_expf(uint x) {
    return act_f64_narrow(act_f64_exp(act_f64_widen(x)));
}

// ---- Sigmoid（`autodiff::eval::sigmoid_scalar` と同じ演算列。ホストモデル `sigmoid_bits`） ----
inline uint act_sigmoid(uint x) {
    uint one = 0x3F800000u;
    if (act_f32_ge_zero(x)) {
        uint e = act_expf(x ^ 0x80000000u);
        return act_f32_div(one, act_f32_add(one, e));
    }
    uint e = act_expf(x);
    return act_f32_div(e, act_f32_add(one, e));
}

// ---- backward（`g * factor`。ホストモデル `*_bwd_bits`） ----
inline uint act_sigmoid_bwd(uint g, uint v) {
    uint one = 0x3F800000u;
    uint factor = act_f32_mul(v, act_f32_sub(one, v));
    return act_f32_mul(g, factor);
}

inline uint act_tanh_bwd(uint g, uint v) {
    uint one = 0x3F800000u;
    uint factor = act_f32_sub(one, act_f32_mul(v, v));
    return act_f32_mul(g, factor);
}

// `tensor_core::scalar_op::erf_f64`（A-S 7.1.26）と同じ演算列。
inline ulong act_erf(ulong arg) {
    ulong sign = act_f64_lt_zero(arg) ? (ACT_C_ONE | ACT_F64_SIGN) : ACT_C_ONE;
    ulong ax = arg & ~ACT_F64_SIGN;
    ulong t = act_f64_div(ACT_C_ONE, act_f64_add(ACT_C_ONE, act_f64_mul(ACT_C_ERF_P, ax)));
    ulong poly = act_f64_add(act_f64_mul(ACT_C_ERF_A5, t), ACT_C_ERF_A4);
    poly = act_f64_add(act_f64_mul(poly, t), ACT_C_ERF_A3);
    poly = act_f64_add(act_f64_mul(poly, t), ACT_C_ERF_A2);
    poly = act_f64_add(act_f64_mul(poly, t), ACT_C_ERF_A1);
    poly = act_f64_mul(poly, t);
    ulong e = act_f64_exp(act_f64_mul(ax ^ ACT_F64_SIGN, ax));
    ulong y = act_f64_sub(ACT_C_ONE, act_f64_mul(poly, e));
    return act_f64_mul(sign, y);
}

// `tensor_core::scalar_op::gelu_erf_grad` と同じ演算列（f64。最後に 1 回 f32 へ丸める）。
inline uint act_gelu_erf_grad(uint x) {
    ulong xf = act_f64_widen(x);
    ulong erf = act_erf(act_f64_mul(xf, ACT_C_GELU_INV_SQRT2));
    ulong cdf = act_f64_mul(ACT_C_HALF, act_f64_add(ACT_C_ONE, erf));
    ulong pdf = act_f64_mul(ACT_C_GELU_INV_SQRT_2PI, act_f64_exp(act_f64_mul(act_f64_mul(ACT_C_NEG_HALF, xf), xf)));
    return act_f64_narrow(act_f64_add(cdf, act_f64_mul(xf, pdf)));
}

inline uint act_gelu_bwd(uint g, uint x) {
    return act_f32_mul(g, act_gelu_erf_grad(x));
}
