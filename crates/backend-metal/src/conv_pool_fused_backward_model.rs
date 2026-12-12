//! 融合 Op の疎な逆伝播 dW・db（`shaders/conv_pool_fused_backward.metal`。イシュー #5091）の起動計画と、
//! カーネルの逐語ホストモデル。
//!
//! GPU 非依存の純関数（Linux CI で単体テストが回る）。モデルはシェーダの添字・分岐を写し、加算は
//! `soft_f64` で行う。正解は `conv_pool_ref::sparse_backward_ref`（等級 1: eager 合成と bit 一致）。
//! 形・`arg` の範囲の検査は呼び出し元が `sparse_backward_ref` で済ませ、本計画は起動に要る桁あふれと
//! 空の形だけを見る。

// 実際の呼び出し元は macOS 限定のため、非 macOS では未使用になる。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use fandhe_ai_tensor_core::device::BackendError;

#[cfg(test)]
use crate::soft_f64;

/// 検査済みの起動計画。全フィールドは `i32::MAX` 以下（シェーダの `uint` 添字に収まる）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusedBackwardPlan {
    pub n: usize,
    pub c: usize,
    pub t: usize,
    pub o: usize,
    pub k: usize,
    pub pad: usize,
    pub t_out: usize,
    pub x_len: usize,
    pub arg_len: usize,
    pub dw_len: usize,
}

fn unsupported(why: &str) -> BackendError {
    BackendError::Unsupported(format!("conv1d_relu_add_max_backward(metal): {why}"))
}

fn u(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl FusedBackwardPlan {
    /// dW カーネルの `constant uint&`（index 4 から連番）。順序はシェーダの宣言と一致させる。
    pub(crate) fn dw_args(&self) -> [u32; 11] {
        [
            u(self.n),
            u(self.c),
            u(self.t),
            u(self.o),
            u(self.k),
            u(self.pad),
            u(self.t_out),
            u(self.x_len),
            u(self.arg_len),
            u(self.arg_len),
            u(self.dw_len),
        ]
    }

    /// db カーネルの `constant uint&`（index 3 から連番）。
    pub(crate) fn db_args(&self) -> [u32; 6] {
        [
            u(self.n),
            u(self.o),
            u(self.t_out),
            u(self.arg_len),
            u(self.arg_len),
            u(self.o),
        ]
    }
}

/// 起動計画を作る（確保・コンテキスト取得より前に呼ぶ）。
/// - `x`: `[N, C, T]`、`w`: `[O, C, k]`。rank・C の整合は呼び出し元の検査済みを前提に再確認する
/// - `Unsupported`: 空の形、`i32` に収まらない大きさ（呼び出し元は参照核へ戻る）
pub(crate) fn plan_fused_backward(
    x_shape: &[usize],
    w_shape: &[usize],
    padding: usize,
) -> Result<FusedBackwardPlan, BackendError> {
    if x_shape.len() != 3 || w_shape.len() != 3 || x_shape[1] != w_shape[1] {
        return Err(unsupported("rank／C の不整合"));
    }
    let (n, c, t) = (x_shape[0], x_shape[1], x_shape[2]);
    let (o, k) = (w_shape[0], w_shape[2]);
    if [n, c, t, o, k].contains(&0) {
        return Err(unsupported("空の形"));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or_else(|| unsupported("T_out の算出が範囲外"))?;
    let prod = |xs: &[usize]| -> Option<usize> {
        let mut acc = 1usize;
        for &v in xs {
            acc = acc.checked_mul(v)?;
        }
        Some(acc)
    };
    let (x_len, arg_len, dw_len) = (prod(&[n, c, t]), prod(&[n, o]), prod(&[o, c, k]));
    let (Some(x_len), Some(arg_len), Some(dw_len)) = (x_len, arg_len, dw_len) else {
        return Err(unsupported("要素数の桁あふれ"));
    };
    let lim = i32::MAX as usize;
    let fits = [x_len, arg_len, dw_len, t_out, padding, t, k, n, c, o]
        .iter()
        .all(|&v| v <= lim)
        && t_out
            .checked_add(k)
            .and_then(|v| v.checked_add(padding))
            .is_some_and(|sum| sum < lim);
    if !fits {
        return Err(unsupported("i32 に収まらない大きさ"));
    }
    Ok(FusedBackwardPlan {
        n,
        c,
        t,
        o,
        k,
        pad: padding,
        t_out,
        x_len,
        arg_len,
        dw_len,
    })
}

#[cfg(test)]
const QNAN: u32 = 0x7FC0_0000;

#[cfg(test)]
/// `conv1d_relu_add_max_dw_f32` の逐語モデル（1 要素 = 1 スレッド）。
pub(crate) fn dw_model(plan: &FusedBackwardPlan, x: &[f32], arg: &[i32], g: &[f32]) -> Vec<f32> {
    let ck = plan.c * plan.k;
    (0..plan.dw_len)
        .map(|gid| {
            let (oi, rem) = (gid / ck, gid % ck);
            let (ci, kw) = (rem / plan.k, rem % plan.k);
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for n_i in 0..plan.n {
                let ai = n_i * plan.o + oi;
                if ai >= arg.len() || ai >= g.len() {
                    bad = true;
                    continue;
                }
                let tp = arg[ai];
                if tp == -1 {
                    continue;
                }
                if tp < 0 || tp as usize >= plan.t_out {
                    bad = true;
                    continue;
                }
                let i = tp as i64 + kw as i64 - plan.pad as i64;
                if i < 0 || i >= plan.t as i64 {
                    continue;
                }
                let xi = (n_i * plan.c + ci) * plan.t + i as usize;
                if xi >= x.len() {
                    bad = true;
                    continue;
                }
                let term = g[ai] * x[xi];
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(term.to_bits()));
            }
            f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            })
        })
        .collect()
}

#[cfg(test)]
/// `conv1d_relu_add_max_db_f32` の逐語モデル（1 チャネル = 1 スレッド）。
pub(crate) fn db_model(plan: &FusedBackwardPlan, arg: &[i32], g: &[f32]) -> Vec<f32> {
    (0..plan.o)
        .map(|oi| {
            let mut acc = soft_f64::widen_f32_bits(0);
            let mut bad = false;
            for n_i in 0..plan.n {
                let ai = n_i * plan.o + oi;
                if ai >= arg.len() || ai >= g.len() {
                    bad = true;
                    continue;
                }
                let tp = arg[ai];
                if tp == -1 {
                    continue;
                }
                if tp < 0 || tp as usize >= plan.t_out {
                    bad = true;
                    continue;
                }
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(g[ai].to_bits()));
            }
            f32::from_bits(if bad {
                QNAN
            } else {
                soft_f64::narrow_f64_bits(acc)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::Tensor;
    use fandhe_ai_tensor_core::conv_pool_ref::{ConvPoolNeed, sparse_backward_ref};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn val(&mut self) -> f32 {
            let v = (self.next() % 2001) as f32 / 1000.0 - 1.0;
            if v.abs() < 0.05 { 0.0 } else { v }
        }
    }

    fn same(a: &[f32], b: &[f32], ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: 長さ");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let ok = x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
            assert!(ok, "{ctx}[{i}]: {x:?} != {y:?}");
        }
    }

    /// モデルを参照核と突き合わせる。`xs`・`gs` は上書き可能にするため呼び出し側で作る。
    fn check(
        (n, c, t, o, k, pad): (usize, usize, usize, usize, usize, usize),
        xs: Vec<f32>,
        arg: Vec<i32>,
        gs: Vec<f32>,
        tag: &str,
    ) {
        let plan = plan_fused_backward(&[n, c, t], &[o, c, k], pad).unwrap();
        let x = Tensor::new(xs.clone(), &[n, c, t]).unwrap();
        let w = Tensor::new(vec![0.0; o * c * k], &[o, c, k]).unwrap();
        let a = Tensor::new(arg.clone(), &[n, o]).unwrap();
        let g = Tensor::new(gs.clone(), &[n, o]).unwrap();
        let need = ConvPoolNeed {
            dx: false,
            dw: true,
            db: true,
        };
        let r = sparse_backward_ref(&x, &w, &a, &g, pad, need).unwrap();
        let dw = r.dw.unwrap();
        let db = r.db.unwrap();
        same(
            &dw_model(&plan, &xs, &arg, &gs),
            dw.as_slice().unwrap(),
            tag,
        );
        same(&db_model(&plan, &arg, &gs), db.as_slice().unwrap(), tag);
    }

    fn random_case(shape: (usize, usize, usize, usize, usize, usize), seed: u64, tag: &str) {
        let (n, c, t, o, k, pad) = shape;
        let t_out = t + 2 * pad + 1 - k;
        let mut r = Lcg(seed);
        let xs: Vec<f32> = (0..n * c * t).map(|_| r.val()).collect();
        let gs: Vec<f32> = (0..n * o).map(|_| r.val()).collect();
        let arg: Vec<i32> = (0..n * o)
            .map(|_| {
                let v = r.next() as usize % (t_out + 1);
                if v == t_out { -1 } else { v as i32 }
            })
            .collect();
        check(shape, xs, arg, gs, tag);
    }

    #[test]
    fn random_shapes_match_reference() {
        for (i, s) in [
            (4, 3, 20, 5, 3, 1),
            (5, 2, 17, 4, 5, 2),
            (3, 4, 30, 6, 7, 3),
            (2, 1, 5, 3, 3, 0),
            (6, 2, 8, 3, 8, 6),
        ]
        .into_iter()
        .enumerate()
        {
            random_case(s, 11 + i as u64, &format!("random {s:?}"));
        }
    }

    #[test]
    fn all_minus_one_arg_gives_positive_zero() {
        let s = (3, 2, 9, 3, 3, 1);
        let (n, c, t, o, _, _) = s;
        let mut r = Lcg(5);
        let xs: Vec<f32> = (0..n * c * t).map(|_| r.val()).collect();
        let gs: Vec<f32> = (0..n * o).map(|_| r.val()).collect();
        check(s, xs, vec![-1; n * o], gs, "arg 全部 -1");
    }

    #[test]
    fn cancellation_sequence_matches_reference() {
        // n 方向に [2^48, 2^24, 1, -2^48, -2^24] を並べる（x = 1 なので積は g そのもの）。
        let seq = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let n = seq.len();
        check(
            (n, 1, 1, 1, 1, 0),
            vec![1.0; n],
            vec![0; n],
            seq.to_vec(),
            "相殺列",
        );
    }

    #[test]
    fn negative_zero_nan_inf_match_reference() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for (tag, gs) in [
            ("-0 だけ", vec![-0.0f32, -0.0, -0.0]),
            ("inf と -inf", vec![inf, -inf, 1.0]),
            ("inf のみ", vec![inf, 1.0, 2.0]),
            ("NaN", vec![1.0, nan, 2.0]),
            ("積が inf", vec![f32::MAX, f32::MAX, 1.0]),
        ] {
            let xs = vec![if tag == "積が inf" { 4.0 } else { 1.0 }; 3];
            check((3, 1, 1, 1, 1, 0), xs, vec![0, 0, 0], gs, tag);
        }
        // x 側の NaN・-0。
        check(
            (3, 1, 2, 1, 1, 0),
            vec![nan, 1.0, -0.0, 1.0, 1.0, 1.0],
            vec![0, 1, 0],
            vec![1.0, 2.0, 3.0],
            "x の NaN・-0",
        );
    }

    #[test]
    fn c3_like_shapes_match_reference() {
        for k in [3usize, 5, 7] {
            random_case(
                (6, 8, 24, 8, k, k / 2),
                100 + k as u64,
                &format!("c3 k={k}"),
            );
        }
    }

    /// 検出力: n を逆順にした和・f32 で蓄積した和は、モデルと bit が一致しない列が存在する。
    #[test]
    fn negative_controls_detect_order_and_precision() {
        let terms = [1.0f32, 1.0, 2f32.powi(54), -(2f32.powi(54))];
        let fwd = |ts: &[f32]| {
            let mut acc = soft_f64::widen_f32_bits(0);
            for v in ts {
                acc = soft_f64::add_f64_bits(acc, soft_f64::widen_f32_bits(v.to_bits()));
            }
            soft_f64::narrow_f64_bits(acc)
        };
        let rev: Vec<f32> = terms.iter().rev().copied().collect();
        assert_ne!(fwd(&terms), fwd(&rev), "逆順が区別できない");

        let cancel = [
            2f32.powi(48),
            2f32.powi(24),
            1.0,
            -(2f32.powi(48)),
            -(2f32.powi(24)),
        ];
        let f32_sum = cancel.iter().fold(0f32, |a, &v| a + v);
        assert_ne!(fwd(&cancel), f32_sum.to_bits(), "f32 蓄積が区別できない");
    }

    #[test]
    fn plan_rejects_empty_and_oversized() {
        assert!(matches!(
            plan_fused_backward(&[0, 2, 5], &[2, 2, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[0, 2, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[1 << 20, 1 << 8, 1 << 8], &[2, 1 << 8, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[2, 3, 3], 1),
            Err(BackendError::Unsupported(_))
        ));
        assert!(matches!(
            plan_fused_backward(&[2, 2, 5], &[2, 2, 3], usize::MAX),
            Err(BackendError::Unsupported(_))
        ));
    }

    #[test]
    fn u32_args_follow_shader_declaration_order() {
        let p = plan_fused_backward(&[4, 3, 20], &[5, 3, 7], 2).unwrap();
        assert_eq!(p.t_out, 18);
        assert_eq!(p.dw_args(), [4, 3, 20, 5, 7, 2, 18, 240, 20, 20, 105]);
        assert_eq!(p.db_args(), [4, 5, 18, 20, 20, 5]);
    }
}
