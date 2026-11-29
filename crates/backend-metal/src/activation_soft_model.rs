//! 常駐学習チェーンの活性化部品（Sigmoid forward・Sigmoid／Tanh／GELU backward。イシュー #4576・
//! 親 #4488）を、ホスト（Tape 参照）と bit 一致させるための GPU 非依存ホストモデル。
//!
//! # 役割と呼び出し文脈
//! - `shaders/activation_chain_soft_f64.metal`（`act_f64_*`・`act_f64_exp`・f32 演算の再現 helper）と
//!   `shaders/activation_chain_backward.metal` の**逐語ホストモデル**。MSL は `double` を持たず、
//!   `metal::precise::exp` もホスト libm の `expf` と最終桁がずれるため、Tape が使うホストの演算列
//!   （`autodiff::eval::sigmoid_scalar`・`tensor_core::scalar_op::gelu_erf_grad`・`grad.rs` の
//!   `v*(1-v)`／`1-v*v` と `g * factor`）を、整数演算の soft-f64（[`crate::soft_f64`]）で GPU 上に再現する。
//! - `activation_device_model.rs`（MSL の連結）・`tests/activation_soft_model_exhaustive.rs`（G1 全数照合）・
//!   `tests/activation_device_real_device.rs`（G2 GPU 照合）から使う。`objc2` 系に触れないため
//!   `cfg(target_os)` を付けず Linux（CI）で検証できる。
//!
//! # f32 演算の再現（二重丸めの安全性）
//! f32 の `+ - * /` は「f32 → f64（無損失）→ f64 演算（最近接偶数丸め）→ f32 へ 1 回丸め」で再現する。
//! 仮数 53 bit ≥ 2×24+2 なので、この二重丸めは f32 の直接演算と結果が変わらない（Figueroa の条件。
//! 積は f64 で厳密）。非正規数も [`crate::soft_f64::narrow_f64_bits`] が正しく扱うため、GPU の
//! flush-to-zero に依存しない。
//!
//! # `exp`
//! [`exp_f64_bits`] は fdlibm `e_exp.c` の演算列（引数縮約 + 有理近似。誤差 1 ulp 未満）を soft-f64 だけで
//! 組む。ループ・データ依存分岐の反復を持たない（GPU のハング回避）。**ホスト libm と全入力で bit 一致
//! するとは主張しない**。一致の有無は Mac 実機の全数照合（G1）で決める（監査記録 §23）。
//!
//! # 構成
//! [`F64Ops`] で f64 演算の実体を差し替える。[`Soft`] は GPU と同じ整数実装、[`Native`] は同じ演算列を
//! ハードウェアの IEEE 754 binary64 で実行する（全数照合を速く回すため。`Soft` との bit 一致は単体テストが
//! 固定する）。新規 `unsafe` は持たない。

use crate::soft_f64 as sf;

/// f64 の `+ - * /`（bit 表現）の実体。NaN は quiet NaN とみなし、payload は比較対象外。
pub trait F64Ops {
    fn add(a: u64, b: u64) -> u64;
    fn sub(a: u64, b: u64) -> u64;
    fn mul(a: u64, b: u64) -> u64;
    fn div(a: u64, b: u64) -> u64;
}

/// GPU（`act_f64_*`）と同じ整数実装。
pub struct Soft;

impl F64Ops for Soft {
    fn add(a: u64, b: u64) -> u64 {
        sf::add_f64_bits(a, b)
    }
    fn sub(a: u64, b: u64) -> u64 {
        sf::sub_f64_bits(a, b)
    }
    fn mul(a: u64, b: u64) -> u64 {
        sf::mul_f64_bits(a, b)
    }
    fn div(a: u64, b: u64) -> u64 {
        sf::div_f64_bits(a, b)
    }
}

/// ハードウェア IEEE 754 binary64（FMA 縮約なし）。
pub struct Native;

impl F64Ops for Native {
    fn add(a: u64, b: u64) -> u64 {
        (f64::from_bits(a) + f64::from_bits(b)).to_bits()
    }
    fn sub(a: u64, b: u64) -> u64 {
        (f64::from_bits(a) - f64::from_bits(b)).to_bits()
    }
    fn mul(a: u64, b: u64) -> u64 {
        (f64::from_bits(a) * f64::from_bits(b)).to_bits()
    }
    fn div(a: u64, b: u64) -> u64 {
        (f64::from_bits(a) / f64::from_bits(b)).to_bits()
    }
}

// ---- 定数（`activation_chain_soft_f64.metal` の `ACT_C_*` と同じ bit。テストが MSL 側の一致を固定する）----

pub const F64_SIGN: u64 = 1u64 << 63;
pub const F64_QNAN: u64 = 0x7FF8_0000_0000_0000;
pub const F64_INF: u64 = 0x7FF0_0000_0000_0000;
pub const F64_ONE: u64 = 1.0f64.to_bits();
pub const F64_TWO: u64 = 2.0f64.to_bits();
pub const F64_HALF: u64 = 0.5f64.to_bits();
pub const F64_NEG_HALF: u64 = (-0.5f64).to_bits();
pub const F32_ONE: u32 = 1.0f32.to_bits();
const F32_SIGN: u32 = 1u32 << 31;

/// fdlibm `e_exp.c` の定数（binary64 の bit 表現。十進表記は ln2HI=6.93147180369123816490e-01・
/// ln2LO=1.90821492927058770002e-10・invln2=1.44269504088896338700・P1..P5・o_threshold=709.78..・
/// u_threshold=-745.13..。単体テストが `f64::exp` との 1 ulp 以内を固定する）。
pub const EXP_LN2_HI: u64 = 0x3FE6_2E42_FEE0_0000;
pub const EXP_LN2_LO: u64 = 0x3DEA_39EF_3579_3C76;
pub const EXP_INV_LN2: u64 = 0x3FF7_1547_652B_82FE;
pub const EXP_P1: u64 = 0x3FC5_5555_5555_553E;
pub const EXP_P2: u64 = 0xBF66_C16C_16BE_BD93;
pub const EXP_P3: u64 = 0x3F11_566A_AF25_DE2C;
pub const EXP_P4: u64 = 0xBEBB_BD41_C5D2_6BF1;
pub const EXP_P5: u64 = 0x3E66_3769_72BE_A4D0;
/// `x > O_THRESHOLD` で overflow（`+inf`）。
pub const EXP_O_THRESHOLD: u64 = 0x4086_2E42_FEFA_39EF;
/// `x < U_THRESHOLD` で underflow（`+0`）。
pub const EXP_U_THRESHOLD: u64 = 0xC087_4910_D52D_3051;

/// `tensor_core::scalar_op::erf_f64`／`gelu_erf_grad` の定数（同じ十進リテラル）。
pub const ERF_A1: u64 = 0.254_829_592_f64.to_bits();
pub const ERF_A2: u64 = (-0.284_496_736_f64).to_bits();
pub const ERF_A3: u64 = 1.421_413_741_f64.to_bits();
pub const ERF_A4: u64 = (-1.453_152_027_f64).to_bits();
pub const ERF_A5: u64 = 1.061_405_429_f64.to_bits();
pub const ERF_P: u64 = 0.327_591_1_f64.to_bits();
pub const GELU_INV_SQRT2: u64 = std::f64::consts::FRAC_1_SQRT_2.to_bits();
pub const GELU_INV_SQRT_2PI: u64 = 0.398_942_280_401_432_7_f64.to_bits();

/// 定数を MSL の宣言順に並べた表（`ACT_C_<名前>` として MSL に置く。テストが一致を固定する）。
pub const CONST_TABLE: [(&str, u64); 22] = [
    ("EXP_LN2_HI", EXP_LN2_HI),
    ("EXP_LN2_LO", EXP_LN2_LO),
    ("EXP_INV_LN2", EXP_INV_LN2),
    ("EXP_P1", EXP_P1),
    ("EXP_P2", EXP_P2),
    ("EXP_P3", EXP_P3),
    ("EXP_P4", EXP_P4),
    ("EXP_P5", EXP_P5),
    ("EXP_O_THRESHOLD", EXP_O_THRESHOLD),
    ("EXP_U_THRESHOLD", EXP_U_THRESHOLD),
    ("ERF_A1", ERF_A1),
    ("ERF_A2", ERF_A2),
    ("ERF_A3", ERF_A3),
    ("ERF_A4", ERF_A4),
    ("ERF_A5", ERF_A5),
    ("ERF_P", ERF_P),
    ("GELU_INV_SQRT2", GELU_INV_SQRT2),
    ("GELU_INV_SQRT_2PI", GELU_INV_SQRT_2PI),
    ("ONE", F64_ONE),
    ("TWO", F64_TWO),
    ("HALF", F64_HALF),
    ("NEG_HALF", F64_NEG_HALF),
];

// ---- f64 の比較・整数変換（整数演算のみ。MSL の `act_f64_*` helper と同じ構造）----

fn f64_is_nan(a: u64) -> bool {
    (a & !F64_SIGN) > F64_INF
}

/// 符号付き大小比較用のキー（`±0` は同値。NaN は呼び出し側で除外済みの前提）。
fn f64_key(a: u64) -> i64 {
    let mag = (a & !F64_SIGN) as i64;
    if a & F64_SIGN != 0 { -mag } else { mag }
}

/// `a < b`（NaN 除外済みの前提）。
fn f64_lt(a: u64, b: u64) -> bool {
    f64_key(a) < f64_key(b)
}

/// ホストの `x < 0.0`（`-0.0` と NaN は偽）。
fn f64_lt_zero(a: u64) -> bool {
    !f64_is_nan(a) && (a & F64_SIGN) != 0 && (a & !F64_SIGN) != 0
}

/// 有限かつ `|v| < 2^31` の f64 を 0 方向へ切り捨てた整数。呼び出し側が範囲を保証する。
fn f64_trunc_to_i32(a: u64) -> i32 {
    let e = ((a >> 52) & 0x7FF) as i64;
    if e < 1023 {
        return 0;
    }
    let sh = (e - 1023) as u32; // 0..=30 の前提。
    let mant = (a & ((1u64 << 52) - 1)) | (1u64 << 52);
    let mag = (mant >> (52 - sh)) as i32;
    if a & F64_SIGN != 0 { -mag } else { mag }
}

/// `i32` の厳密な f64 変換。
fn f64_from_i32(k: i32) -> u64 {
    if k == 0 {
        return 0;
    }
    let sign = if k < 0 { F64_SIGN } else { 0 };
    let mag = k.unsigned_abs() as u64;
    let p = 63 - sf::clz64(mag); // 先頭 1 の位置。
    let frac = (mag << (52 - p)) & ((1u64 << 52) - 1);
    sign | (((p as u64) + 1023) << 52) | frac
}

/// `y × 2^k`（`y` は `[0.5, 2)` の正の正規数）。結果が subnormal になる範囲は 2 段（厳密な拡大 → 1 回の丸め）。
fn scale_by_pow2<O: F64Ops>(y: u64, k: i32) -> u64 {
    let ey = ((y >> 52) & 0x7FF) as i64;
    let field = ey + k as i64;
    if field >= 2047 {
        return F64_INF;
    }
    if field >= 1 {
        return (y & !(0x7FFu64 << 52)) | ((field as u64) << 52);
    }
    // field ≤ 0: `y × 2^(k+200)` は正規数で厳密、続く `× 2^-200` が唯一の丸め。
    let up = (y & !(0x7FFu64 << 52)) | (((ey + k as i64 + 200) as u64) << 52);
    let down = ((1023 - 200) as u64) << 52;
    O::mul(up, down)
}

/// `exp(x)`（f64。fdlibm `e_exp.c` の演算列）。NaN は NaN、`+inf` は `+inf`、`-inf` は `+0`。
pub fn exp_f64_bits<O: F64Ops>(x: u64) -> u64 {
    if f64_is_nan(x) {
        return F64_QNAN;
    }
    if f64_lt(EXP_O_THRESHOLD, x) {
        return F64_INF;
    }
    if f64_lt(x, EXP_U_THRESHOLD) {
        return 0;
    }
    // k = round-half-away(x / ln2)。`|k| ≤ 1075`。
    let t = O::mul(x, EXP_INV_LN2);
    let half = if x & F64_SIGN != 0 {
        F64_NEG_HALF
    } else {
        F64_HALF
    };
    let k = f64_trunc_to_i32(O::add(t, half));
    let kf = f64_from_i32(k);
    let hi = O::sub(x, O::mul(kf, EXP_LN2_HI));
    let lo = O::mul(kf, EXP_LN2_LO);
    let r = O::sub(hi, lo);
    let tt = O::mul(r, r);
    // c = r - tt*(P1 + tt*(P2 + tt*(P3 + tt*(P4 + tt*P5))))
    let mut p = O::add(EXP_P4, O::mul(tt, EXP_P5));
    p = O::add(EXP_P3, O::mul(tt, p));
    p = O::add(EXP_P2, O::mul(tt, p));
    p = O::add(EXP_P1, O::mul(tt, p));
    let c = O::sub(r, O::mul(tt, p));
    // y = 1 - ((lo - (r*c)/(2-c)) - hi)
    let q = O::div(O::mul(r, c), O::sub(F64_TWO, c));
    let y = O::sub(F64_ONE, O::sub(O::sub(lo, q), hi));
    scale_by_pow2::<O>(y, k)
}

// ---- f32 演算の再現 ----

fn f32_op(a: u32, b: u32, op: fn(u64, u64) -> u64) -> u32 {
    sf::narrow_f64_bits(op(sf::widen_f32_bits(a), sf::widen_f32_bits(b)))
}

pub fn f32_add<O: F64Ops>(a: u32, b: u32) -> u32 {
    f32_op(a, b, O::add)
}
pub fn f32_sub<O: F64Ops>(a: u32, b: u32) -> u32 {
    f32_op(a, b, O::sub)
}
pub fn f32_mul<O: F64Ops>(a: u32, b: u32) -> u32 {
    f32_op(a, b, O::mul)
}
pub fn f32_div<O: F64Ops>(a: u32, b: u32) -> u32 {
    f32_op(a, b, O::div)
}

/// ホストの `x >= 0.0`（NaN は偽。`-0.0` は真）。
fn f32_ge_zero(a: u32) -> bool {
    let mag = a & !F32_SIGN;
    if mag > 0x7F80_0000 {
        return false;
    }
    mag == 0 || a & F32_SIGN == 0
}

/// `expf` の再現（f32 入力を f64 へ広げ、f64 の `exp` を 1 回の丸めで f32 へ戻す）。
pub fn expf_bits<O: F64Ops>(x: u32) -> u32 {
    sf::narrow_f64_bits(exp_f64_bits::<O>(sf::widen_f32_bits(x)))
}

// ---- Sigmoid ----

/// `autodiff::eval::sigmoid_scalar` と同じ演算列。`expf` を引数で差し替えられる（G0 は host の `expf` を渡す）。
pub fn sigmoid_with<O: F64Ops>(x: u32, expf: &dyn Fn(u32) -> u32) -> u32 {
    if f32_ge_zero(x) {
        // 1.0 / (1.0 + (-x).exp())
        let e = expf(x ^ F32_SIGN);
        f32_div::<O>(F32_ONE, f32_add::<O>(F32_ONE, e))
    } else {
        // e / (1.0 + e)
        let e = expf(x);
        f32_div::<O>(e, f32_add::<O>(F32_ONE, e))
    }
}

/// 新設 `exp` を使う Sigmoid forward（GPU カーネルのモデル）。
pub fn sigmoid_bits<O: F64Ops>(x: u32) -> u32 {
    sigmoid_with::<O>(x, &|b| expf_bits::<O>(b))
}

/// Sigmoid backward。`v` は forward の出力。`g * (v * (1 - v))`。
pub fn sigmoid_bwd_bits<O: F64Ops>(g: u32, v: u32) -> u32 {
    let factor = f32_mul::<O>(v, f32_sub::<O>(F32_ONE, v));
    f32_mul::<O>(g, factor)
}

/// Tanh backward。`v` は forward の出力。`g * (1 - v * v)`。
pub fn tanh_bwd_bits<O: F64Ops>(g: u32, v: u32) -> u32 {
    let factor = f32_sub::<O>(F32_ONE, f32_mul::<O>(v, v));
    f32_mul::<O>(g, factor)
}

// ---- GELU（誤差関数版）----

/// `tensor_core::scalar_op::erf_f64` と同じ演算列（A-S 7.1.26）。
fn erf_with<O: F64Ops>(arg: u64, exp64: &dyn Fn(u64) -> u64) -> u64 {
    let sign = if f64_lt_zero(arg) {
        F64_ONE | F64_SIGN
    } else {
        F64_ONE
    };
    let ax = arg & !F64_SIGN;
    let t = O::div(F64_ONE, O::add(F64_ONE, O::mul(ERF_P, ax)));
    let mut poly = O::add(O::mul(ERF_A5, t), ERF_A4);
    poly = O::add(O::mul(poly, t), ERF_A3);
    poly = O::add(O::mul(poly, t), ERF_A2);
    poly = O::add(O::mul(poly, t), ERF_A1);
    poly = O::mul(poly, t);
    let e = exp64(O::mul(ax ^ F64_SIGN, ax));
    let y = O::sub(F64_ONE, O::mul(poly, e));
    O::mul(sign, y)
}

/// `tensor_core::scalar_op::gelu_erf_grad` と同じ演算列（f64。最後に 1 回 f32 へ丸める）。
/// `exp64` を引数で差し替えられる（G0 は host の `f64::exp` を渡す）。
pub fn gelu_erf_grad_with<O: F64Ops>(x: u32, exp64: &dyn Fn(u64) -> u64) -> u32 {
    let xf = sf::widen_f32_bits(x);
    let erf = erf_with::<O>(O::mul(xf, GELU_INV_SQRT2), exp64);
    let cdf = O::mul(F64_HALF, O::add(F64_ONE, erf));
    let pdf = O::mul(
        GELU_INV_SQRT_2PI,
        exp64(O::mul(O::mul(F64_NEG_HALF, xf), xf)),
    );
    sf::narrow_f64_bits(O::add(cdf, O::mul(xf, pdf)))
}

/// 新設 `exp` を使う GELU の係数（GPU カーネルのモデル）。
pub fn gelu_erf_grad_bits<O: F64Ops>(x: u32) -> u32 {
    gelu_erf_grad_with::<O>(x, &|b| exp_f64_bits::<O>(b))
}

/// GELU backward。`x` は前活性値。`g * gelu_erf_grad(x)`。
pub fn gelu_bwd_bits<O: F64Ops>(g: u32, x: u32) -> u32 {
    f32_mul::<O>(g, gelu_erf_grad_bits::<O>(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::scalar_op::{gelu_erf_grad, sigmoid_scalar};

    /// 決定的な擬似乱数（xorshift64*）。
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn f32_bits(&mut self) -> u32 {
            (self.next() >> 32) as u32
        }
    }

    fn f32_specials() -> Vec<u32> {
        let mut v = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-3,
            20.0,
            -20.0,
            87.0,
            -87.0,
            88.7,
            -88.7,
            -90.0,
            -103.0,
            -104.0,
            90.0,
            1e-45,
            -1e-45,
            f32::MIN_POSITIVE * 0.999,
            6e-39,
        ]
        .into_iter()
        .map(f32::to_bits)
        .collect::<Vec<_>>();
        for b in [0x3F80_0000u32, 0x0000_0001, 0x007F_FFFF, 0x7F7F_FFFF] {
            for d in [-1i64, 0, 1] {
                let n = (b as i64 + d) as u32;
                v.push(n);
                v.push(n | F32_SIGN);
            }
        }
        v
    }

    fn samples(n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        let mut v = f32_specials();
        v.extend((0..n).map(|_| rng.f32_bits()));
        // 実用域（|x| < 128）を厚くする。
        v.extend((0..n).map(|_| {
            let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
            ((u - 0.5) * 256.0).to_bits()
        }));
        v
    }

    fn same_f32(a: u32, b: u32) -> bool {
        a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
    }

    fn same_f64(a: u64, b: u64) -> bool {
        a == b || (f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan())
    }

    #[test]
    fn f32_ops_match_hardware_bits() {
        let xs = samples(60_000, 1);
        let ys = samples(60_000, 2);
        for (&a, &b) in xs.iter().zip(&ys).chain(xs.iter().zip(xs.iter().rev())) {
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            let cases = [
                (
                    "add",
                    (fa + fb).to_bits(),
                    f32_add::<Soft>(a, b),
                    f32_add::<Native>(a, b),
                ),
                (
                    "sub",
                    (fa - fb).to_bits(),
                    f32_sub::<Soft>(a, b),
                    f32_sub::<Native>(a, b),
                ),
                (
                    "mul",
                    (fa * fb).to_bits(),
                    f32_mul::<Soft>(a, b),
                    f32_mul::<Native>(a, b),
                ),
                (
                    "div",
                    (fa / fb).to_bits(),
                    f32_div::<Soft>(a, b),
                    f32_div::<Native>(a, b),
                ),
            ];
            for (name, want, soft, native) in cases {
                assert!(
                    same_f32(want, soft),
                    "{name} soft {a:#x} {b:#x}: {want:#x} {soft:#x}"
                );
                assert!(same_f32(want, native), "{name} native {a:#x} {b:#x}");
            }
        }
    }

    #[test]
    fn f32_ge_zero_matches_host_comparison() {
        for b in samples(20_000, 3) {
            assert_eq!(f32_ge_zero(b), f32::from_bits(b) >= 0.0, "{b:#x}");
        }
    }

    #[test]
    fn f64_helpers_match_host() {
        let mut rng = Rng(7);
        for _ in 0..20_000 {
            let k = (rng.next() >> 40) as i32 - (1 << 23);
            assert_eq!(f64_from_i32(k), (k as f64).to_bits(), "{k}");
            let v = ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 4000.0;
            assert_eq!(f64_trunc_to_i32(v.to_bits()), v as i32, "{v}");
        }
        assert_eq!(f64_from_i32(0), 0);
        assert!(f64_lt_zero((-1.0f64).to_bits()) && !f64_lt_zero((-0.0f64).to_bits()));
        assert!(!f64_lt_zero(f64::NAN.to_bits()));
        assert!(f64_lt((-1.0f64).to_bits(), 0.0f64.to_bits()));
        assert!(!f64_lt((-0.0f64).to_bits(), 0.0f64.to_bits()));
    }

    fn ulp_diff(a: f64, b: f64) -> u64 {
        let ka = f64_key(a.to_bits());
        let kb = f64_key(b.to_bits());
        ka.abs_diff(kb)
    }

    #[test]
    fn exp_f64_is_within_one_ulp_of_host_and_handles_specials() {
        let mut rng = Rng(11);
        let mut worst = 0u64;
        for i in 0..200_000 {
            let x = if i % 2 == 0 {
                ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1500.0
            } else {
                ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 4.0
            };
            let got = f64::from_bits(exp_f64_bits::<Soft>(x.to_bits()));
            let want = x.exp();
            if want < 1e-300 {
                // subnormal 域は 0 / 非 0 の別だけを要求する（最終的に f32 で 0 へ落ちる）。
                assert_eq!(got == 0.0, want == 0.0, "x={x}");
                continue;
            }
            worst = worst.max(ulp_diff(got, want));
        }
        assert!(worst <= 1, "最悪 {worst} ulp");
        for (x, want) in [
            (f64::NAN, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
            (0.0, 1.0),
            (-0.0, 1.0),
            (710.0, f64::INFINITY),
            (-746.0, 0.0),
        ] {
            assert!(
                same_f64(exp_f64_bits::<Soft>(x.to_bits()), want.to_bits()),
                "x={x}"
            );
        }
        // overflow 直前・subnormal 結果の境界は有限・非零。
        assert!(f64::from_bits(exp_f64_bits::<Soft>(709.78f64.to_bits())).is_finite());
        assert!(f64::from_bits(exp_f64_bits::<Soft>((-745.0f64).to_bits())) > 0.0);
    }

    #[test]
    fn soft_and_native_ops_agree_on_whole_models() {
        let mut rng = Rng(21);
        for x in samples(20_000, 4) {
            let g = rng.f32_bits();
            assert!(
                same_f32(sigmoid_bits::<Soft>(x), sigmoid_bits::<Native>(x)),
                "{x:#x}"
            );
            assert!(same_f32(
                gelu_erf_grad_bits::<Soft>(x),
                gelu_erf_grad_bits::<Native>(x)
            ));
            assert!(same_f32(
                sigmoid_bwd_bits::<Soft>(g, x),
                sigmoid_bwd_bits::<Native>(g, x)
            ));
            assert!(same_f32(
                tanh_bwd_bits::<Soft>(g, x),
                tanh_bwd_bits::<Native>(g, x)
            ));
            assert!(same_f32(
                gelu_bwd_bits::<Soft>(g, x),
                gelu_bwd_bits::<Native>(g, x)
            ));
        }
    }

    /// G0 の核心: ホストの `expf`／`f64::exp` を差し込んだモデルは、Tape の関数と bit 一致する
    /// （演算列・演算順・分岐・非正規数の扱いの再現を証明する。新設 `exp` の一致は別問題で G1 が決める）。
    #[test]
    fn model_with_host_exp_matches_tape_functions_bitwise() {
        let host_expf = |b: u32| f32::from_bits(b).exp().to_bits();
        let host_exp64 = |b: u64| f64::from_bits(b).exp().to_bits();
        for x in samples(150_000, 5) {
            let xf = f32::from_bits(x);
            assert!(
                same_f32(
                    sigmoid_with::<Soft>(x, &host_expf),
                    sigmoid_scalar(xf).to_bits()
                ),
                "sigmoid {x:#x}"
            );
            assert!(
                same_f32(
                    gelu_erf_grad_with::<Soft>(x, &host_exp64),
                    gelu_erf_grad(xf).to_bits()
                ),
                "gelu_grad {x:#x}"
            );
        }
    }

    /// backward の係数と上流勾配との積（`grad.rs` の `v*(1-v)`／`1-v*v`／`g*factor`）。
    #[test]
    fn backward_models_match_host_expressions_bitwise() {
        let mut rng = Rng(31);
        let host_exp64 = |b: u64| f64::from_bits(b).exp().to_bits();
        for v in samples(100_000, 6) {
            let g = rng.f32_bits();
            let (fg, fv) = (f32::from_bits(g), f32::from_bits(v));
            assert!(same_f32(
                sigmoid_bwd_bits::<Soft>(g, v),
                (fg * (fv * (1.0 - fv))).to_bits()
            ));
            assert!(same_f32(
                tanh_bwd_bits::<Soft>(g, v),
                (fg * (1.0 - fv * fv)).to_bits()
            ));
            let factor = f32::from_bits(gelu_erf_grad_with::<Soft>(v, &host_exp64));
            assert!(same_f32(
                (fg * factor).to_bits(),
                (fg * gelu_erf_grad(fv)).to_bits()
            ));
        }
    }

    /// 新設 `exp` がホスト `expf` と極端にずれていないことの健全性確認（一致率の記録は G1 の役目で、
    /// ここでは bit 一致を要求しない。ホスト libm が正しく丸めない入力があり得るため）。
    #[test]
    fn new_exp_agrees_with_host_expf_on_almost_all_samples() {
        let xs = samples(100_000, 8);
        let mismatches = xs
            .iter()
            .filter(|&&x| {
                let want = f32::from_bits(x).exp().to_bits();
                !same_f32(expf_bits::<Native>(x), want)
            })
            .count();
        println!("expf mismatches: {mismatches}/{}", xs.len());
        let vs_f64 = xs
            .iter()
            .filter(|&&x| {
                let truth = (f64::from(f32::from_bits(x)).exp() as f32).to_bits();
                !same_f32(expf_bits::<Native>(x), truth)
            })
            .count();
        let host_vs_f64 = xs
            .iter()
            .filter(|&&x| {
                let truth = (f64::from(f32::from_bits(x)).exp() as f32).to_bits();
                !same_f32(f32::from_bits(x).exp().to_bits(), truth)
            })
            .count();
        println!("new-vs-f64exp {vs_f64}, host-vs-f64exp {host_vs_f64}");
        assert!(mismatches * 100 < xs.len(), "mismatches={mismatches}");
    }
}
