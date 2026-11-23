//! CrossEntropy（mean）部品の cfg 非依存の純関数層（イシュー #4365）。
//!
//! `cross_entropy.rs`（macOS 限定のカーネル起動）と `ops.rs` の 2 フック
//! （`cross_entropy_loss_device_tracked`／`cross_entropy_loss_backward_device_tracked`）が呼ぶ。
//! `objc2` 系 FFI に触れないため [`crate::pad`]・[`crate::row_kernel`] と同じ設計判断で
//! `cfg(target_os = "macos")` を付けず、Linux CI でも検査・復号規則を単体テストできる。
//!
//! 担う責務は 2 つ。
//! 1. [`plan_cross_entropy`]: CPU 部品 `ce_inputs`（`backend-cpu::ops_train_chain_parts`）と同じ順の
//!    shape 検査と、カーネル引数が `u32`／`i32` に収まる上限の検査（REQ-8・OWASP A03）。
//! 2. [`decode_target_model`]: `shaders/cross_entropy.metal::ce_decode_target` の Rust 写し。
//!    Apple GPU は浮動小数比較で非正規化数を 0 へ潰す（#3218 の前例）ため、MSL 側は `as_type<uint>` した
//!    bit 列だけで復号する。本関数は同じ規則を CPU 契約（有限・整数・`0 <= t < C`）と突き合わせる
//!    ための単体テスト用モデルで、本番経路では呼ばれない。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::ShapeError;
use fandhe_ai_tensor_core::device::BackendError;

/// 検査済みの CE 起動プラン。フィールドは非公開で、構築は [`plan_cross_entropy`] だけが行う
/// （`m >= 1`・`c >= 1`・`m * c <= i32::MAX` の不変条件を型で運ぶ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CrossEntropyPlan {
    m: usize,
    c: usize,
    numel: usize,
}

impl CrossEntropyPlan {
    pub(crate) fn m(&self) -> usize {
        self.m
    }
    pub(crate) fn c(&self) -> usize {
        self.c
    }
    pub(crate) fn numel(&self) -> usize {
        self.numel
    }
    /// 不変条件の再検証（起動側が encode 直前に呼ぶ多層防御）。
    pub(crate) fn validate(&self) -> Result<(), BackendError> {
        if self.m == 0 || self.c == 0 || self.m.checked_mul(self.c) != Some(self.numel) {
            return Err(BackendError::InvalidArgument(
                "cross_entropy: plan invariant violated (m, c, numel)".into(),
            ));
        }
        if self.numel > i32::MAX as usize {
            return Err(BackendError::InvalidArgument(format!(
                "cross_entropy: m*C={} exceeds i32::MAX",
                self.numel
            )));
        }
        Ok(())
    }
}

/// logits shape・targets shape の検査（CPU `ce_inputs` と同じ順: rank → targets shape → 空形状 →
/// `checked_mul` → カーネル引数の上限）。device 不一致（`DeviceMismatch`）は呼び出し側が先に見る。
/// `Unsupported` は空形状（`m == 0` または `C == 0`）に限る（呼び出し元へ伝播し、Tape への自動フォールバックはしない）。
pub(crate) fn plan_cross_entropy(
    logits_shape: &[usize],
    targets_shape: &[usize],
) -> Result<CrossEntropyPlan, BackendError> {
    if logits_shape.len() != 2 {
        return Err(BackendError::ShapeMismatch(ShapeError::RankMismatch {
            expected: 2,
            actual: logits_shape.len(),
        }));
    }
    let (m, c) = (logits_shape[0], logits_shape[1]);
    if targets_shape != [m] {
        return Err(BackendError::ShapeMismatch(ShapeError::ShapeMismatch {
            lhs: targets_shape.to_vec(),
            rhs: vec![m],
        }));
    }
    if m == 0 || c == 0 {
        return Err(BackendError::Unsupported(
            "cross_entropy: empty shape (m == 0 or C == 0) is out of scope for both the \
             allocating and the _into entry points of CrossEntropy"
                .into(),
        ));
    }
    let numel = m.checked_mul(c).ok_or(BackendError::ShapeMismatch(
        ShapeError::ElementCountOverflow,
    ))?;
    let plan = CrossEntropyPlan { m, c, numel };
    plan.validate()?;
    Ok(plan)
}

/// `shaders/cross_entropy.metal::ce_decode_target` の Rust 写し（単体テスト用モデル）。
/// 有効なら `Some(index)`、不正なら `None`。比較は `u32` 同士で行い `(float)c` と比べない
/// （`C > 2^24` での丸め対策）。±0 は 0（CPU も `-0.0` を受理する）。
#[cfg(test)]
pub(crate) fn decode_target_model(tf: f32, c: u32) -> Option<u32> {
    let b = tf.to_bits();
    if b & 0x7FFF_FFFF == 0 {
        return if c > 0 { Some(0) } else { None };
    }
    if b & 0x8000_0000 != 0 {
        return None;
    }
    let e = (b >> 23) & 0xFF;
    if e == 255 || e < 127 {
        return None;
    }
    let shift = e - 127;
    if shift >= 31 {
        return None;
    }
    let m = (b & 0x007F_FFFF) | 0x0080_0000;
    let v = if shift >= 23 {
        m << (shift - 23)
    } else {
        let frac_mask = (1u32 << (23 - shift)) - 1;
        if m & frac_mask != 0 {
            return None;
        }
        m >> (23 - shift)
    };
    if v >= c { None } else { Some(v) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU 契約（`ops_train_chain_parts::ce_inputs`）の写し。
    fn cpu_rule(t: f32, c: u64) -> Option<u64> {
        if !t.is_finite() || t.fract() != 0.0 || t < 0.0 {
            return None;
        }
        let ti = t as u64;
        if ti >= c { None } else { Some(ti) }
    }

    #[test]
    fn plan_accepts_normal_shapes() {
        let p = plan_cross_entropy(&[64, 10], &[64]).unwrap();
        assert_eq!((p.m(), p.c(), p.numel()), (64, 10, 640));
        p.validate().unwrap();
    }

    #[test]
    fn plan_rejects_rank_and_targets_shape() {
        assert!(matches!(
            plan_cross_entropy(&[4], &[4]),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        assert!(matches!(
            plan_cross_entropy(&[2, 2, 2], &[2]),
            Err(BackendError::ShapeMismatch(ShapeError::RankMismatch { .. }))
        ));
        assert!(matches!(
            plan_cross_entropy(&[4, 3], &[5]),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
        assert!(matches!(
            plan_cross_entropy(&[4, 3], &[4, 1]),
            Err(BackendError::ShapeMismatch(
                ShapeError::ShapeMismatch { .. }
            ))
        ));
    }

    #[test]
    fn plan_empty_shapes_are_unsupported_only() {
        assert!(matches!(
            plan_cross_entropy(&[0, 3], &[0]),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_cross_entropy(&[3, 0], &[3]),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn plan_overflow_and_i32_limit() {
        assert!(matches!(
            plan_cross_entropy(&[usize::MAX, 2], &[usize::MAX]),
            Err(BackendError::ShapeMismatch(
                ShapeError::ElementCountOverflow
            ))
        ));
        // 32 bit `usize` でも `i32::MAX + 1` は表せるため分岐に届く形。
        let over = i32::MAX as usize + 1;
        assert!(matches!(
            plan_cross_entropy(&[1, over], &[1]),
            Err(BackendError::InvalidArgument(_))
        ));
        let p = plan_cross_entropy(&[1, i32::MAX as usize], &[1]).unwrap();
        assert_eq!(p.numel(), i32::MAX as usize);
    }

    #[test]
    fn decode_matches_cpu_rule_on_all_exponents() {
        let cs: [u32; 5] = [1, 2, 10, 1000, (1 << 24) + 1];
        for e in 0u32..=255 {
            for mant in [0u32, 1, 0x40_0000, 0x7F_FFFF, 0x12_3456] {
                for sign in [0u32, 1] {
                    let tf = f32::from_bits((sign << 31) | (e << 23) | mant);
                    for &c in &cs {
                        let want = cpu_rule(tf, c as u64).map(|v| v as u32);
                        assert_eq!(
                            decode_target_model(tf, c),
                            want,
                            "bits={:#x} c={c}",
                            tf.to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn decode_special_values() {
        for &c in &[1u32, 10] {
            assert_eq!(decode_target_model(0.0, c), Some(0));
            assert_eq!(decode_target_model(-0.0, c), Some(0));
            assert_eq!(decode_target_model(f32::NAN, c), None);
            assert_eq!(decode_target_model(f32::INFINITY, c), None);
            assert_eq!(decode_target_model(f32::NEG_INFINITY, c), None);
            assert_eq!(decode_target_model(-1.0, c), None);
            assert_eq!(decode_target_model(0.5, c), None);
            assert_eq!(decode_target_model(1e30, c), None);
            // 正の非正規化数は GPU の比較で 0 へ潰されるが、bit 復号では不正になる（CPU も不正）。
            assert_eq!(decode_target_model(f32::from_bits(1), c), None);
            assert_eq!(decode_target_model(-f32::from_bits(1), c), None);
        }
        assert_eq!(decode_target_model(9.0, 10), Some(9));
        assert_eq!(decode_target_model(10.0, 10), None);
        // C = 2^24 + 1: 2^24 は有効、(float)c は 2^24 へ丸まるため float 比較だと取り違える境界。
        assert_eq!(
            decode_target_model(16_777_216.0, (1 << 24) + 1),
            Some(1 << 24)
        );
    }
}
