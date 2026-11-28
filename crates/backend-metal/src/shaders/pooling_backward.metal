// 常駐チェーンの MaxPool2d backward（イシュー #4515・親 #4488。承認記録
// `docs/backend-metal-resident-stage23-unsafe-audit.md` §12 の MT-7・§15）。
// ホスト側の呼び出し元は `crate::pooling::MetalPoolingBackward`（`ops.rs::
// max_pool2d_backward_device_impl` から呼ばれる）。ホストモデルは
// `crate::max_pool_device_model::max_pool2d_backward_model`。
//
// ---- なぜ `pooling.metal` に足さず別ファイルか ----
//
// MSL は `newLibraryWithSource` でファイル単位にコンパイルされる。`pooling.metal` へ足すと、
// 本カーネルがコンパイル不能だった場合に既存 3 カーネル（ホスト経路の Max／Avg／AdaptiveAvg）
// まで実行時に壊れる（承認条件 6「既存 MSL カーネルの引数と挙動を変えない」に反する）ため、
// パイプラインも別の型で持つ。soft-f64 は `poolb_f64_*` として `pooling.metal::pool_f64_*` の
// 必要最小集合（`clz64`／`widen`／`add`／`narrow`）を接頭辞違いで逐語複製する
// （`tests/pooling_source_evidence.rs` のドリフトガードが固定する）。
//
// ---- 方式（gather 型。1 スレッド = dX の 1 要素）----
//
// 同一デバイスの Tape 経路（`Op::MaxPool2d` の VJP）は `[N*C, H*W]` 上の
// `scatter_add_f32`（`gather_scatter.metal`）で、出力要素ごとに
// `acc = widen(+0)`（Tape が zeros を渡す）から始め、`j = oh*W_out + ow` の昇順に、勝者の索引が
// 自分の位置と一致した `src` を soft-f64 で加算し、最後に 1 回だけ narrow する。本カーネルは
// 同じ順序・同じ初期値・同じ丸めを、索引バッファなしで再現する。
// - 自分の位置 `(h, w)` を含みうる窓 `(oh, ow)` の範囲を保守的に求める（広く取りすぎても
//   勝者は再計算で決まるため害はない。含む窓を取りこぼさないことが必須で、ホストモデルの
//   テストが全窓走査と突き合わせて固定する）。
// - 窓を `(oh, ow)` 昇順（= `j` 昇順）に回し、各窓で勝者を `max_pool2d_f32` と同じ選択式
//   （最初の有効タップで初期化・`v > best || (isnan(v) && !isnan(best))` で更新）で再計算する。
// - 勝者の索引が `h*w_in + w` に一致した窓だけ `g` を加算する。
// - 寄与が 1 つでも bit コピーへ近道しない（`+0 + (-0) = +0` を `scatter_add_f32` と揃える）。
// 索引は外部から受け取らず、カーネル内で入力から再計算して比較にだけ使う（番地には使わない）。
//
// ---- REQ-8（境界検査）----
//
// `gid >= numel_in` の早期 return を維持する（barrier・simd 演算は使わないのでスレッド単位で
// よい）。添字は `ulong`、窓の座標は `long`。`x`・`g` は view の起点（`*_off`）と終端（`*_end`。
// 裏のバッファの論理長を超えない値がホストから渡る）を u32 引数で受け、読む前に検査する。
// 各スレッドは `dx[gid]` だけを書くので書き込みは競合しない。

#include <metal_stdlib>
using namespace metal;

// ---- soft-f64 プリミティブ（`pooling.metal::pool_f64_*` の接頭辞違いの逐語複製）----

#define POOLB_F64_SIGN 0x8000000000000000ul
#define POOLB_F64_EXP_MASK 0x7FFul
#define POOLB_F64_FRAC_MASK 0x000FFFFFFFFFFFFFul
#define POOLB_F64_QNAN 0x7FF8000000000000ul
#define POOLB_F64_INF 0x7FF0000000000000ul
#define POOLB_F32_QNAN 0x7FC00000u
#define POOLB_F32_INF 0x7F800000u

// 64bit leading zero count を 32bit `clz` 2 回で構成する
// （`soft_f64::clz64` と同一構造）。
inline uint poolb_f64_clz64(ulong x) {
    uint hi = (uint)(x >> 32);
    uint lo = (uint)x;
    return (hi != 0u) ? clz(hi) : (32u + clz(lo));
}

// `f64::from(f32)`（NaN は quiet NaN へ正規化）。`soft_f64::widen_f32_bits`。
inline ulong poolb_f64_widen(uint bits) {
    ulong sign = ((ulong)(bits >> 31)) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    ulong frac = (ulong)(bits & 0x7FFFFFu);
    if (exp == 0xFFu) {
        return (frac != 0ul) ? POOLB_F64_QNAN : (sign | POOLB_F64_INF);
    }
    if (exp == 0u) {
        if (frac == 0ul) {
            return sign;
        }
        // f32 subnormal（`frac × 2^-149`）は f64 では正規化数。
        uint p = 31u - clz((uint)frac);
        ulong exp64 = (ulong)((int)p - 149 + 1023);
        ulong frac64 = (frac << (52u - p)) & POOLB_F64_FRAC_MASK;
        return sign | (exp64 << 52) | frac64;
    }
    ulong exp64 = (ulong)exp + (1023ul - 127ul); // 減算を先にすると exp < 127 で下溢れ。
    return sign | (exp64 << 52) | (frac << 29);
}

// `f64 + f64`（最近接偶数丸め。NaN は quiet NaN へ正規化）。
// `soft_f64::add_f64_bits` と同一手順。
inline ulong poolb_f64_add(ulong a, ulong b) {
    ulong sa = a & POOLB_F64_SIGN;
    ulong sb = b & POOLB_F64_SIGN;
    ulong ea = (a >> 52) & POOLB_F64_EXP_MASK;
    ulong eb = (b >> 52) & POOLB_F64_EXP_MASK;
    ulong fa = a & POOLB_F64_FRAC_MASK;
    ulong fb = b & POOLB_F64_FRAC_MASK;

    if (ea == POOLB_F64_EXP_MASK || eb == POOLB_F64_EXP_MASK) {
        bool a_nan = (ea == POOLB_F64_EXP_MASK) && (fa != 0ul);
        bool b_nan = (eb == POOLB_F64_EXP_MASK) && (fb != 0ul);
        if (a_nan || b_nan) {
            return POOLB_F64_QNAN;
        }
        if (ea == POOLB_F64_EXP_MASK && eb == POOLB_F64_EXP_MASK) {
            return (sa == sb) ? a : POOLB_F64_QNAN;
        }
        return (ea == POOLB_F64_EXP_MASK) ? a : b;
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
        ulong sh = (ulong)poolb_f64_clz64(m);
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
    if (exp_field >= POOLB_F64_EXP_MASK) {
        return sa | POOLB_F64_INF;
    }
    return sa | (exp_field << 52) | (m & POOLB_F64_FRAC_MASK);
}

// `f64 as f32`（最近接偶数丸め・overflow は `±inf`・underflow は f32
// subnormal／`±0`。NaN は quiet NaN へ正規化）。`soft_f64::narrow_f64_bits`。
inline uint poolb_f64_narrow(ulong bits) {
    uint sign = ((uint)(bits >> 63)) << 31;
    ulong e = (bits >> 52) & POOLB_F64_EXP_MASK;
    ulong f = bits & POOLB_F64_FRAC_MASK;
    if (e == POOLB_F64_EXP_MASK) {
        return (f != 0ul) ? POOLB_F32_QNAN : (sign | POOLB_F32_INF);
    }
    if (e == 0ul && f == 0ul) {
        return sign;
    }
    ulong m = (e == 0ul) ? f : (f | (1ul << 52));
    long ee = (e == 0ul) ? -1022l : ((long)e - 1023l);
    long ef = ee + 127l;
    if (ef >= 255l) {
        return sign | POOLB_F32_INF;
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
        return sign | POOLB_F32_INF;
    }
    return sign | (exp_field << 23) | (uint)q;
}

// ---- カーネル本体 ----

kernel void max_pool2d_backward_f32(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device uint* dx [[buffer(2)]],
    constant uint& numel_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& h_out [[buffer(6)]],
    constant uint& w_out [[buffer(7)]],
    constant uint& kh [[buffer(8)]],
    constant uint& kw [[buffer(9)]],
    constant uint& sh [[buffer(10)]],
    constant uint& sw [[buffer(11)]],
    constant uint& ph [[buffer(12)]],
    constant uint& pw [[buffer(13)]],
    constant uint& dh [[buffer(14)]],
    constant uint& dw [[buffer(15)]],
    constant uint& x_off [[buffer(16)]],
    constant uint& x_end [[buffer(17)]],
    constant uint& g_off [[buffer(18)]],
    constant uint& g_end [[buffer(19)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= numel_in) {
        return;
    }
    ulong hw_in = (ulong)h_in * (ulong)w_in;
    ulong hw_out = (ulong)h_out * (ulong)w_out;
    ulong plane = (ulong)gid / hw_in;
    ulong rem_in_plane = (ulong)gid % hw_in;
    long h = (long)(rem_in_plane / (ulong)w_in);
    long w = (long)(rem_in_plane % (ulong)w_in);
    long own_idx = h * (long)w_in + w;

    long h_in_l = (long)h_in;
    long w_in_l = (long)w_in;

    // 自分の位置を含みうる窓の範囲（保守的。下限は 0 で下から、上限は出力長で上から抑える）。
    long th = h + (long)ph - ((long)kh - 1) * (long)dh;
    if (th < 0) {
        th = 0;
    }
    long oh_lo = (th + (long)sh - 1) / (long)sh;
    long oh_hi = (h + (long)ph) / (long)sh;
    if (oh_hi > (long)h_out - 1) {
        oh_hi = (long)h_out - 1;
    }
    long tw = w + (long)pw - ((long)kw - 1) * (long)dw;
    if (tw < 0) {
        tw = 0;
    }
    long ow_lo = (tw + (long)sw - 1) / (long)sw;
    long ow_hi = (w + (long)pw) / (long)sw;
    if (ow_hi > (long)w_out - 1) {
        ow_hi = (long)w_out - 1;
    }

    // `scatter_add_f32` と同じ初期値（Tape が渡す zeros の +0）。
    ulong acc = poolb_f64_widen(0u);

    for (long oh = oh_lo; oh <= oh_hi; oh++) {
        for (long ow = ow_lo; ow <= ow_hi; ow++) {
            float best = 0.0f;
            int best_idx = 0;
            bool first = true;
            bool in_range = true;

            for (uint kh_i = 0; kh_i < kh; kh_i++) {
                long ih = oh * (long)sh + (long)kh_i * (long)dh - (long)ph;
                if (ih < 0 || ih >= h_in_l) {
                    continue;
                }
                for (uint kw_i = 0; kw_i < kw; kw_i++) {
                    long iw = ow * (long)sw + (long)kw_i * (long)dw - (long)pw;
                    if (iw < 0 || iw >= w_in_l) {
                        continue;
                    }
                    ulong x_pos = (ulong)x_off + plane * hw_in + (ulong)(ih * w_in_l + iw);
                    if (x_pos >= (ulong)x_end) {
                        in_range = false;
                        continue;
                    }
                    float v = x[x_pos];
                    int this_idx = (int)(ih * w_in_l + iw);
                    if (first) {
                        best = v;
                        best_idx = this_idx;
                        first = false;
                    } else if (v > best || (isnan(v) && !isnan(best))) {
                        best = v;
                        best_idx = this_idx;
                    }
                }
            }

            if (!in_range || (long)best_idx != own_idx) {
                continue;
            }
            ulong g_pos = (ulong)g_off + plane * hw_out + (ulong)(oh * (long)w_out + ow);
            if (g_pos >= (ulong)g_end) {
                continue;
            }
            acc = poolb_f64_add(acc, poolb_f64_widen(as_type<uint>(g[g_pos])));
        }
    }
    dx[gid] = poolb_f64_narrow(acc);
}
