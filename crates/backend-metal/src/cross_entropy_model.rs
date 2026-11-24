//! CrossEntropy（mean）部品の cfg 非依存の純関数層（イシュー #4365）。
//!
//! `cross_entropy.rs`（macOS 限定のカーネル起動）と `ops.rs` の 2 フック
//! （`cross_entropy_loss_device_tracked`／`cross_entropy_loss_backward_device_tracked`）が呼ぶ。
//! `objc2` 系 FFI に触れないため [`crate::pad`]・[`crate::row_kernel`] と同じ設計判断で
//! `cfg(target_os = "macos")` を付けず、Linux CI でも検査・復号規則を単体テストできる。
//!
//! 担う責務は 3 つ。
//! 1. [`plan_cross_entropy`]: CPU 部品 `ce_inputs`（`backend-cpu::ops_train_chain_parts`）と同じ順の
//!    shape 検査と、カーネル引数が `u32`／`i32` に収まる上限の検査（REQ-8・OWASP A03）。
//! 2. [`decode_target_model`]: `shaders/cross_entropy.metal::ce_decode_target` の Rust 写し。
//!    Apple GPU は浮動小数比較で非正規化数を 0 へ潰す（#3218 の前例）ため、MSL 側は `as_type<uint>` した
//!    bit 列だけで復号する。本関数は同じ規則を CPU 契約（有限・整数・`0 <= t < C`）と突き合わせる
//!    ための単体テスト用モデルで、本番経路では呼ばれない。
//! 3. [`require_finite_scale`]: backward の非有限 `scale`（NaN・±inf）を encode の前に拒否する
//!    （契約: `tensor-core::backend_ops` の `cross_entropy_loss_device_tracked` 節・所有者承認 2026-11-24。
//!    #4365 コメント 7125569393）。カーネルは非有限 `scale` の CPU 丸めを再現しない。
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

/// backward の `scale` が有限であることを検査する（NaN・±inf は `InvalidArgument`）。
/// `ops.rs::cross_entropy_loss_backward_device_impl` が device・[`plan_cross_entropy`]（rank・targets
/// shape・空形状の `Unsupported`）・バッファ参照の取得のあと、context 取得・出力確保・encode の前に呼ぶ
/// （CPU 部品の検証順序と同じ位置づけ。出力へは何も書かない）。target 値の検査はカーネル内でしか
/// できないため、「不正 target かつ非有限 `scale`」はこの拒否が同期的に先に返り、encode されず
/// token も立たない（Metal 固有の順序差。ホストで target を読む待ちは作らない）。
/// チェーンが渡す `scale` は常に `1/m`（`m >= 1`）で有限のため通常経路は不変。
pub(crate) fn require_finite_scale(scale: f32) -> Result<(), BackendError> {
    if scale.is_finite() {
        Ok(())
    } else {
        Err(BackendError::InvalidArgument(format!(
            "cross_entropy_loss_backward_device_tracked: scale must be finite (got {scale})"
        )))
    }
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

    // ---- 非有限 scale の拒否（契約）----

    #[test]
    fn non_finite_scale_is_rejected_and_finite_extremes_pass() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN] {
            assert!(
                matches!(
                    require_finite_scale(bad),
                    Err(BackendError::InvalidArgument(_))
                ),
                "{bad}"
            );
        }
        for ok in [
            0.0,
            -0.0,
            1.0,
            -0.5,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ] {
            require_finite_scale(ok).unwrap();
        }
    }

    /// 検査順序: 先に評価される plan の `Unsupported`（空形状）・`ShapeMismatch` が非有限 scale より優先する
    /// （ops 側は plan → scale の順で呼ぶ。ここでは plan が先に Err を返すことで順序の前提を固定する）。
    #[test]
    fn plan_errors_precede_scale_check() {
        assert!(matches!(
            plan_cross_entropy(&[0, 4], &[0]),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_cross_entropy(&[4], &[4]),
            Err(BackendError::ShapeMismatch(_))
        ));
        assert!(matches!(
            require_finite_scale(f32::NAN),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    // ---- 有限 scale の退避経路（2^64 シフト）の数式モデル ----
    //
    // `shaders/cross_entropy.metal::ce_backward_f32` の非目標要素の最終書き出しの逐語モデル。
    // GPU の「非正規化数を 0 へ潰す」挙動は `flush` で再現する（Apple GPU。#3218）。ホストの `exp` は
    // Metal の `exp` ではないため、本テストは「アルゴリズム（退避条件・シフト定数・オーバーフロー余裕・
    // 丸めの絶対誤差上界）の固定」であり、実機 libm の保証ではない（実機は `#[ignore]` の parity テスト）。

    const SHIFT_LN2_64: f32 = 44.361_42;
    const POW2_M64: f32 = f32::from_bits(0x1F80_0000);

    fn ftz(x: f32, flush: bool) -> f32 {
        if flush && x != 0.0 && x.abs() < f32::MIN_POSITIVE {
            0.0f32.copysign(x)
        } else {
            x
        }
    }

    /// CPU 参照: `(e / sum) * scale`（`e = exp(x)` と商を f32 に丸める。非正規化数を保つ）。
    fn cpu_nontarget(x: f32, sum: f32, scale: f32) -> f32 {
        (x.exp() / sum) * scale
    }

    /// GPU モデル。`escape` が偽なら退避なし（negative control）。
    fn gpu_nontarget(x: f32, sum: f32, scale: f32, flush: bool, escape: bool) -> f32 {
        let e = ftz(x.exp(), flush);
        if escape && (x < -80.0 || e < sum * 1.0e-30) {
            let ex = ftz((x + SHIFT_LN2_64).exp(), flush);
            let q = ftz(ex / sum, flush);
            let qs = ftz(q * scale, flush);
            ftz(qs * POW2_M64, flush)
        } else {
            ftz(ftz(e / sum, flush) * scale, flush)
        }
    }

    const SCALES: [f32; 12] = [
        f32::MAX,
        -f32::MAX,
        3.0e38,
        1e38,
        -1e38,
        1e30,
        1.0,
        0.5,
        1.0 / 1025.0,
        1e-30,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
    ];
    // `sum` は [1, C]（最大要素が exp(0) = 1）。C <= i32::MAX。
    const SUMS: [f32; 8] = [
        1.0,
        1.5,
        2.0,
        3.0,
        2048.0,
        1_048_576.0,
        599_914.0,
        i32::MAX as f32,
    ];

    fn x_grid() -> Vec<f32> {
        let mut xs: Vec<f32> = (0..=800).map(|i| -(i as f32) * 0.25).collect(); // 0 .. -200
        xs.extend([
            -80.0,
            -79.999,
            -80.001,
            -87.3,
            -87.33,
            -88.0,
            -90.0,
            -90.667_534,
            -100.0,
            -102.0,
            -103.0,
            -103.97,
            -104.0,
            -105.0,
            -110.0,
            -131.0,
            -131.7,
            -132.0,
            -150.0,
            -1.0e4,
            f32::NEG_INFINITY,
        ]);
        xs
    }

    /// 退避経路を含む GPU モデル（非正規化数を 0 へ潰す）が、全 `x`・`sum`・`scale` の掃引で
    /// CPU 参照と REQ-2 統一複合判定（`composite_close_f32`。tolerance は不変）に収まる。
    /// `q * scale` が有限（`f32::MAX` を超えない）であることも同時に固定する。
    #[test]
    fn escape_matches_cpu_under_req2_with_flush() {
        use fandhe_ai_tensor_core::tolerance::composite_close_f32;
        for &sum in &SUMS {
            for &scale in &SCALES {
                for &x in &x_grid() {
                    let want = cpu_nontarget(x, sum, scale);
                    let got = gpu_nontarget(x, sum, scale, true, true);
                    assert!(
                        composite_close_f32(got, want),
                        "x={x} sum={sum} scale={scale}: gpu={got} cpu={want}"
                    );
                    // 退避に入る要素では `q * scale` が溢れない（x <= 0, sum >= 1 から導く不等式の確認）。
                    let e = x.exp();
                    if x < -80.0 || e < sum * 1.0e-30 {
                        let q = (x + SHIFT_LN2_64).exp() / sum;
                        assert!((q * scale).is_finite(), "x={x} sum={sum} scale={scale}");
                    }
                }
            }
        }
    }

    /// 過去のレビュー指摘の反例（67BW4I・67BmUi・67B1a7。`[0,-90]`・2048 個の 0 と -80 など）を
    /// 明示的に固定する。
    #[test]
    fn escape_regression_cases_from_review() {
        use fandhe_ai_tensor_core::tolerance::composite_close_f32;
        // (x, sum)
        let cases = [
            (-90.0f32, 1.0f32 + 1.0),
            (-90.0, 1.0),
            (-80.0, 2049.0),
            (-110.0, 2.0),
        ];
        for (x, sum) in cases {
            for &scale in &[1e38f32, -1e38, 1e30, 3.0e38] {
                let want = cpu_nontarget(x, sum, scale);
                let got = gpu_nontarget(x, sum, scale, true, true);
                assert!(
                    composite_close_f32(got, want),
                    "x={x} sum={sum} scale={scale}: {got} vs {want}"
                );
            }
        }
        // x = -90, sum = 1, scale = 1e38 の CPU 勾配は約 0.08（67BW4I の数値）。
        let want = cpu_nontarget(-90.0, 1.0, 1e38);
        assert!((0.07..0.09).contains(&want), "{want}");
    }

    /// negative control: 退避を外した GPU モデル（非正規化数を 0 へ潰す）は同じ入力で REQ-2 を外れる。
    /// 上の掃引が「退避がなくても通る」空振りの検査でないことを固定する。
    #[test]
    fn without_escape_flush_breaks_req2() {
        use fandhe_ai_tensor_core::tolerance::composite_close_f32;
        let want = cpu_nontarget(-90.0, 1.0, 1e38);
        let got = gpu_nontarget(-90.0, 1.0, 1e38, true, false);
        assert!(!composite_close_f32(got, want), "{got} vs {want}");
        // `sum` が大きい行（指数は正規数・商だけ非正規化数）。
        let want = cpu_nontarget(-80.0, 2049.0, 1e38);
        let got = gpu_nontarget(-80.0, 2049.0, 1e38, true, false);
        assert!(!composite_close_f32(got, want), "{got} vs {want}");
    }

    /// 退避なしでも flush なし（ホスト f32）では CPU と bit 一致する（通常経路の写しの確認）。
    #[test]
    fn normal_path_is_cpu_order_without_flush() {
        for &sum in &SUMS {
            for &scale in &SCALES {
                for &x in &[-1.0f32, -20.0, -60.0] {
                    let e = x.exp();
                    if e < sum * 1.0e-30 {
                        continue;
                    }
                    let a = gpu_nontarget(x, sum, scale, false, true);
                    let b = cpu_nontarget(x, sum, scale);
                    assert_eq!(a.to_bits(), b.to_bits(), "x={x} sum={sum} scale={scale}");
                }
            }
        }
    }

    /// 解析の前提: シフト定数は 64 ln 2（f32 丸め後の相対誤差 < 1e-6）、戻す倍率は 2^-64。
    /// 退避条件 `e < sum * 1e-30` は商が f32 の最小正規数（約 1.18e-38）より十分大きい側まで覆う。
    #[test]
    fn escape_constants_and_thresholds() {
        let exact = 64.0 * std::f64::consts::LN_2;
        assert!(((SHIFT_LN2_64 as f64 - exact) / exact).abs() < 1.0e-6);
        // MSL リテラル `44.361419555836500f` の f32 丸めと同じ値。
        assert_eq!(SHIFT_LN2_64, 44.361_419_555_836_5_f64 as f32);
        assert_eq!(POW2_M64, 2f32.powi(-64));
        let thr = std::hint::black_box(1.0e-30f32);
        assert!(thr > f32::MIN_POSITIVE * 1.0e6);
        // `q = exp(x + shift) / sum` の最大値: 条件 2 で e/sum < 1e-30 → q < 2^64 * 1e-30、
        // |q * scale| < 1.9e-11 * 3.4e38 ≈ 6.3e27 < f32::MAX。
        let q_max = 2f64.powi(64) * 1.0e-30;
        assert!(q_max * (f32::MAX as f64) < f32::MAX as f64);
        // 条件 1（x < -80）側: sum >= 1 なので q < 2^64 * e^-80。
        let q1 = 2f64.powi(64) * (-80f64).exp();
        assert!(q1 * (f32::MAX as f64) < f32::MAX as f64);
    }
}
