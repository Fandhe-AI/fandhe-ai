//! f32 項の binary64 逐次和を、途中の和が正確な間は整数で求める加算器（MSL `ebc_x_*` のホスト側逐語モデル）。
//!
//! - 契約: [`ExactSum::push`] を index 順に呼んだ [`ExactSum::finish_f32_bits`] は
//!   [`crate::soft_f64::sequential_sum_f32_bits`]（= ホスト `f64` 逐次和を 1 回 `f32` へ）と bit 一致する
//!   （NaN は quiet NaN へ畳む）。
//! - 整数経路: 和を「奇数の整数 `i` × 2^`e`」で正確に持つ。和の有効桁が 53 bit 以内なら binary64 も同じ値を
//!   正確に持つので、丸めは起きていない。
//! - 切り替え: 足した後の有効桁が 53 bit を超える項、または NaN・inf の項が来たら、その直前の正確な和を
//!   binary64 に直し、その項から soft-f64 の逐次加算へ移る（以後は整数経路へ戻らない）。
//! - 条件の詳細は `docs/autodiff-conv-pool-fused-op-design.md` §9 の #5153 の項。

use crate::soft_f64::{add_f64_bits, narrow_f64_bits, widen_f32_bits};

/// 整数経路で持てる有効桁の上限（binary64 の仮数 53 bit）。
const SIG_BITS: u32 = 53;
/// シフト後の値をはみ出させない上限（符号付き 64 bit の安全域）。
const SHIFT_LIMIT: u32 = 62;

/// 加算器の状態。MSL の `EbcXAcc` と同じ 4 つの値を持つ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactSum {
    /// 整数経路の和（奇数か 0）。
    i: i64,
    /// `i` の最下位 bit の指数。
    e: i32,
    /// soft-f64 へ移った後か。
    slow: bool,
    /// soft-f64 経路の和（binary64 の bit 列）。
    f: u64,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self::new()
    }
}

fn bit_len(x: u64) -> u32 {
    64 - x.leading_zeros()
}

/// 奇数 × 2^e の正確な値（`|i| < 2^53`）を binary64 の bit 列にする。0 は +0。
fn to_f64_bits(i: i64, e: i32) -> u64 {
    if i == 0 {
        return 0;
    }
    let sign = if i < 0 { 1u64 << 63 } else { 0 };
    let a = i.unsigned_abs();
    let p = bit_len(a) - 1;
    let exp = (p as i32 + e + 1023) as u64;
    let frac = (a << (52 - p)) & ((1u64 << 52) - 1);
    sign | (exp << 52) | frac
}

impl ExactSum {
    /// 和 +0 から始める（`f64` 逐次和の `acc = 0.0`）。
    pub fn new() -> Self {
        Self {
            i: 0,
            e: 0,
            slow: false,
            f: 0,
        }
    }

    /// f32 の項（bit 列）を 1 つ足す。
    pub fn push(&mut self, bits: u32) {
        if !self.slow {
            match self.try_exact(bits) {
                Some((i, e)) => {
                    self.i = i;
                    self.e = e;
                    return;
                }
                None => {
                    self.slow = true;
                    self.f = to_f64_bits(self.i, self.e);
                }
            }
        }
        self.f = add_f64_bits(self.f, widen_f32_bits(bits));
    }

    /// 整数経路で足せれば新しい `(i, e)`、足せなければ `None`。
    fn try_exact(&self, bits: u32) -> Option<(i64, i32)> {
        let exp = (bits >> 23) & 0xFF;
        let frac = bits & 0x7F_FFFF;
        if exp == 0xFF {
            return None;
        }
        let (mut m, mut e) = if exp == 0 {
            (frac, -149)
        } else {
            (frac | 0x80_0000, exp as i32 - 150)
        };
        if m == 0 {
            // ±0 を足しても和は変わらない（和 0 は常に +0）。
            return Some((self.i, self.e));
        }
        let tz = m.trailing_zeros();
        m >>= tz;
        e += tz as i32;
        let t = if (bits >> 31) != 0 {
            -(m as i64)
        } else {
            m as i64
        };
        if self.i == 0 {
            return Some((t, e));
        }
        let (a, b, lo) = if e >= self.e {
            let d = (e - self.e) as u32;
            if bit_len(m as u64) + d > SHIFT_LIMIT {
                return None;
            }
            (self.i, t << d, self.e)
        } else {
            let d = (self.e - e) as u32;
            if bit_len(self.i.unsigned_abs()) + d > SHIFT_LIMIT {
                return None;
            }
            (self.i << d, t, e)
        };
        let s = a + b;
        if s == 0 {
            return Some((0, 0));
        }
        let mut mag = s.unsigned_abs();
        let tz = mag.trailing_zeros();
        mag >>= tz;
        if bit_len(mag) > SIG_BITS {
            return None;
        }
        let v = if s < 0 { -(mag as i64) } else { mag as i64 };
        Some((v, lo + tz as i32))
    }

    /// binary64 の和（bit 列）。
    pub fn f64_bits(&self) -> u64 {
        if self.slow {
            self.f
        } else {
            to_f64_bits(self.i, self.e)
        }
    }

    /// 最後に 1 回 f32 へ丸めた和（bit 列）。
    pub fn finish_f32_bits(&self) -> u32 {
        narrow_f64_bits(self.f64_bits())
    }

    /// soft-f64 経路へ移ったか（試験・診断用）。
    pub fn is_slow(&self) -> bool {
        self.slow
    }
}

/// 項の列を [`ExactSum`] で足した f32 の和（bit 列）。
pub fn exact_sequential_sum_f32_bits<I: IntoIterator<Item = u32>>(xs: I) -> u32 {
    let mut acc = ExactSum::new();
    for x in xs {
        acc.push(x);
    }
    acc.finish_f32_bits()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soft_f64::sequential_sum_f32_bits;

    fn host(xs: &[u32]) -> u32 {
        let mut acc = 0.0f64;
        for &x in xs {
            acc += f64::from(f32::from_bits(x));
        }
        (acc as f32).to_bits()
    }

    fn check(xs: &[u32]) {
        let want = host(xs);
        let got = exact_sequential_sum_f32_bits(xs.iter().copied());
        let soft = sequential_sum_f32_bits(xs.iter().copied());
        if f32::from_bits(want).is_nan() {
            assert!(f32::from_bits(got).is_nan(), "{xs:08x?}");
            assert_eq!(got, 0x7FC0_0000, "NaN は quiet NaN へ畳む");
        } else {
            assert_eq!(got, want, "{xs:08x?}");
        }
        assert_eq!(got, soft, "soft-f64 逐次和と一致");
        // 途中の binary64 の和も各段で一致する。
        let mut acc = ExactSum::new();
        let mut h = 0.0f64;
        for &x in xs {
            acc.push(x);
            h += f64::from(f32::from_bits(x));
            if !h.is_nan() {
                assert_eq!(acc.f64_bits(), h.to_bits(), "途中の和 {xs:08x?}");
            }
        }
    }

    fn b(v: f32) -> u32 {
        v.to_bits()
    }

    #[test]
    fn empty_and_zeros_give_positive_zero() {
        check(&[]);
        check(&[b(0.0)]);
        check(&[b(-0.0)]);
        check(&[b(-0.0), b(-0.0)]);
        check(&[b(1.0), b(-1.0)]);
        check(&[b(-1.5), b(1.5), b(-0.0)]);
    }

    #[test]
    fn cancellation_sequences_match() {
        let p48 = 2f32.powi(48);
        let p24 = 2f32.powi(24);
        check(&[b(p48), b(p24), b(1.0), b(-p48), b(-p24)]);
        check(&[b(1e30), b(1.0), b(-1e30)]);
        check(&[b(1.0), b(1e-30), b(-1.0), b(1e-30)]);
        check(&[b(3.0), b(-1e-38), b(-3.0)]);
    }

    #[test]
    fn switches_mid_sequence_and_stays_in_soft_path() {
        // 1 と 2^-60 の和は 61 bit の幅を要するので切り替わる。
        let xs = [b(1.0), b(2f32.powi(-60)), b(3.0), b(-1.0)];
        check(&xs);
        let mut acc = ExactSum::new();
        acc.push(xs[0]);
        assert!(!acc.is_slow());
        acc.push(xs[1]);
        assert!(acc.is_slow());
        // ちょうど 53 bit に収まる幅では切り替わらない。
        let mut acc = ExactSum::new();
        acc.push(b(1.0));
        acc.push(b(2f32.powi(-52)));
        assert!(!acc.is_slow());
        acc.push(b(2f32.powi(-53)));
        assert!(acc.is_slow());
        check(&[b(1.0), b(2f32.powi(-52)), b(2f32.powi(-53))]);
    }

    #[test]
    fn large_exponent_gaps_match() {
        check(&[b(f32::MAX), b(f32::MAX), b(-f32::MAX)]);
        check(&[b(f32::MAX), b(f32::from_bits(1))]);
        check(&[b(f32::from_bits(1)), b(f32::MAX), b(-f32::MAX)]);
        check(&[
            b(f32::MIN_POSITIVE),
            b(f32::from_bits(1)),
            b(-f32::MIN_POSITIVE),
        ]);
    }

    #[test]
    fn subnormals_match() {
        let s = |k: u32| f32::from_bits(k);
        check(&[b(s(1)), b(s(1)), b(s(3)), b(-s(5))]);
        check(&[b(s(0x7F_FFFF)), b(s(1))]);
        check(&[b(s(0x40_0000)), b(-f32::MIN_POSITIVE)]);
    }

    #[test]
    fn non_finite_match_by_class() {
        check(&[b(1.0), b(f32::INFINITY), b(2.0)]);
        check(&[b(f32::INFINITY), b(f32::NEG_INFINITY)]);
        check(&[b(f32::NEG_INFINITY), b(1.0)]);
        check(&[b(1.0), f32::NAN.to_bits(), b(2.0)]);
        check(&[0x7F80_0001, b(1.0)]);
        check(&[0xFFC0_1234]);
        // 有限の和が binary64 の範囲内で f32 では overflow する。
        check(&[b(f32::MAX), b(f32::MAX)]);
    }

    #[test]
    fn random_sequences_match() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for case in 0..20_000 {
            let len = 1 + (next() % 70) as usize;
            let spread = case % 4;
            let xs: Vec<u32> = (0..len)
                .map(|_| {
                    let r = next();
                    match spread {
                        // 任意の bit 列（NaN・inf・非正規化数を含む）。
                        0 => r as u32,
                        // 指数が近い有限値（整数経路に留まる列）。
                        1 => {
                            let e = 120 + (r >> 40) as u32 % 16;
                            ((r as u32) & 0x807F_FFFF) | (e << 23)
                        }
                        // 勾配に近い幅の有限値。
                        2 => {
                            let e = 90 + (r >> 40) as u32 % 50;
                            ((r as u32) & 0x807F_FFFF) | (e << 23)
                        }
                        // 下位 bit の少ない値（相殺が起きやすい）。
                        _ => {
                            let e = 110 + (r >> 40) as u32 % 30;
                            ((r as u32) & 0x8070_0000) | (e << 23)
                        }
                    }
                })
                .collect();
            check(&xs);
        }
    }
}
