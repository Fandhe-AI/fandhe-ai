//! conv1d → relu → マスク加算 → 時間軸 max の融合 Op 向けの共通部品（段 0。`docs/autodiff-conv-pool-fused-op-design.md`）。
//!
//! - 型: 順伝播の結果・逆伝播で要る勾配の指定・逆伝播の結果
//! - [`precheck`]: autodiff が backend を呼ぶ前に 1 回だけ使う入口検査（戻しの層 A）
//! - [`sparse_backward_ref`]: 疎な逆伝播の逐次ホスト参照核。eager 合成の逆伝播と `to_bits` 一致する契約
//!   （N ≥ 2。加算順は各関数の doc）

use crate::device::BackendError;
use crate::element::ScalarDType;
use crate::error::ShapeError;
use crate::tensor::Tensor;

/// 順伝播の結果。
#[derive(Debug)]
pub struct ConvPoolForward {
    /// `[N, O]`。
    pub pooled: Tensor<f32>,
    /// `[N, O]`。first-match の時間位置。relu のゲートが閉じた lane（`y[arg] <= 0` か NaN）は `-1`。
    pub arg: Tensor<i32>,
    /// `pooled` に非有限があるとき `true`（密な逆伝播へ送る合図）。
    pub dense_bwd: bool,
}

/// 逆伝播で必要な勾配の指定。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvPoolNeed {
    pub dx: bool,
    pub dw: bool,
    pub db: bool,
}

/// 逆伝播の結果。要求されなかった量は `None`。
#[derive(Debug)]
pub struct ConvPoolGrads {
    /// `[N, C, T]`。
    pub dx: Option<Tensor<f32>>,
    /// `[O, C, k]`。
    pub dw: Option<Tensor<f32>>,
    /// `[O]`。
    pub db: Option<Tensor<f32>>,
}

/// 融合を使わず eager 合成へ戻す理由。
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvPoolEagerReason {
    /// stride・dilation・groups のいずれかが 1 でない。
    UnsupportedParams,
    /// 計算型が f32 でない。
    ComputeDtype,
    /// mask が勾配を要する。
    MaskRequiresGrad,
    /// x・w・b の形が不整合（rank・C・b の形・`T_out < 1`・要素数 overflow・空テンソルを含む）。
    Shape,
    /// mask の形が `[N,1,T_out]`／`[N,O,T_out]` でない。
    MaskShape,
    /// N == 1（eager の複製経路が保つ `-0` を疎な形で再現できない）。
    BatchOne,
    /// mask に +0.0 でも -1e9 でもない値（-0.0 を含む）がある。
    MaskValue,
    /// mask の 1 行がすべて -1e9。
    AllPadRow,
    /// x・w・b のいずれかに非有限がある。
    NonFiniteInput,
}

impl ConvPoolEagerReason {
    /// カウンタの鍵に使う固定の識別子。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedParams => "params",
            Self::ComputeDtype => "compute_dtype",
            Self::MaskRequiresGrad => "mask_requires_grad",
            Self::Shape => "shape",
            Self::MaskShape => "mask_shape",
            Self::BatchOne => "batch_one",
            Self::MaskValue => "mask_value",
            Self::AllPadRow => "all_pad_row",
            Self::NonFiniteInput => "non_finite",
        }
    }
}

/// [`precheck`] の入力。
#[derive(Clone, Copy, Debug)]
pub struct ConvPoolPrecheckArgs<'a> {
    pub x: &'a Tensor<f32>,
    pub w: &'a Tensor<f32>,
    pub b: Option<&'a Tensor<f32>>,
    pub mask: &'a Tensor<f32>,
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
    pub mask_requires_grad: bool,
    pub compute_dtype: ScalarDType,
}

/// 無効な位置へ足す値。加算マスクは `0.0` とこの値だけを取る。
pub const PAD_FILL: f32 = -1.0e9;

fn values(t: &Tensor<f32>) -> std::borrow::Cow<'_, [f32]> {
    match t.as_slice() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(
            t.contiguous()
                .as_slice()
                .map(<[f32]>::to_vec)
                .unwrap_or_default(),
        ),
    }
}

/// 融合の前提を検査する。`Err` の理由は eager へ戻す理由で、複数該当しても次の評価順の先頭 1 つ:
/// params → compute_dtype → mask_requires_grad → shape → mask_shape → batch_one → mask_value →
/// all_pad_row → non_finite。安いスカラー検査、形の検査、O(numel) の走査の順。panic しない。
pub fn precheck(a: &ConvPoolPrecheckArgs<'_>) -> Result<(), ConvPoolEagerReason> {
    use ConvPoolEagerReason as R;
    if a.stride != 1 || a.dilation != 1 || a.groups != 1 {
        return Err(R::UnsupportedParams);
    }
    if a.compute_dtype != ScalarDType::F32 {
        return Err(R::ComputeDtype);
    }
    if a.mask_requires_grad {
        return Err(R::MaskRequiresGrad);
    }
    let (xs, ws) = (a.x.shape(), a.w.shape());
    if xs.len() != 3 || ws.len() != 3 || xs[1] != ws[1] {
        return Err(R::Shape);
    }
    let (n, c, t) = (xs[0], xs[1], xs[2]);
    let (o, k) = (ws[0], ws[2]);
    if n == 0 || c == 0 || t == 0 || o == 0 || k == 0 {
        return Err(R::Shape);
    }
    if a.b.is_some_and(|b| b.shape() != [o]) {
        return Err(R::Shape);
    }
    let t_out = t
        .checked_add(a.padding.checked_mul(2).ok_or(R::Shape)?)
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or(R::Shape)?;
    let ok = [n.checked_mul(c), n.checked_mul(o), o.checked_mul(c)]
        .into_iter()
        .all(|v| v.and_then(|v| v.checked_mul(t.max(k).max(t_out))).is_some());
    if !ok {
        return Err(R::Shape);
    }
    let ms = a.mask.shape();
    if ms.len() != 3 || ms[0] != n || ms[2] != t_out || (ms[1] != 1 && ms[1] != o) {
        return Err(R::MaskShape);
    }
    if n == 1 {
        return Err(R::BatchOne);
    }
    let mask = values(a.mask);
    let zero = 0.0f32.to_bits();
    let pad = PAD_FILL.to_bits();
    if mask
        .iter()
        .any(|v| v.to_bits() != zero && v.to_bits() != pad)
    {
        return Err(R::MaskValue);
    }
    if mask.len() != ms.iter().product::<usize>() {
        return Err(R::MaskShape);
    }
    if mask
        .chunks_exact(t_out)
        .any(|row| row.iter().all(|v| v.to_bits() == pad))
    {
        return Err(R::AllPadRow);
    }
    // 塊の中は打ち切らずに畳み込む（自動ベクトル化が効く）。判定結果は要素ごとの `all` と同じ。
    let finite = |t: &Tensor<f32>| {
        values(t)
            .chunks(1024)
            .all(|c| c.iter().fold(true, |ok, v| ok & v.is_finite()))
    };
    if !finite(a.x) || !finite(a.w) || a.b.is_some_and(|b| !finite(b)) {
        return Err(R::NonFiniteInput);
    }
    Ok(())
}

fn shape_err(e: ShapeError) -> BackendError {
    BackendError::ShapeMismatch(e)
}

fn rank_check(t: &[usize], expected: usize) -> Result<(), BackendError> {
    if t.len() == expected {
        Ok(())
    } else {
        Err(shape_err(ShapeError::RankMismatch {
            expected,
            actual: t.len(),
        }))
    }
}

/// 疎な逆伝播の逐次ホスト参照核。`arg`（`[N,O]`）が指す時間位置だけが勾配を受ける。
///
/// eager 合成（col2im・n 方向 f64 縮約）と `to_bits` 一致する加算順（アキュムレータは +0 始まり、
/// `arg = -1` の lane は何も足さない）:
/// - dW: n 昇順に積 `g*x`（f32）を `f64` へ上げて加算し、最後に 1 回だけ `f32` へ
/// - db: n 昇順に `g` を `f64` で加算し、最後に 1 回だけ `f32` へ
/// - dX: 時間位置ごとに o 昇順の `mul_add` 連鎖で `dcol` を求め、kw 昇順に有効位置だけ `f64` で加算して 1 回だけ `f32` へ
///
/// N < 2 は `Unsupported`（eager の複製経路が保つ `-0` を再現できないため。契約は N ≥ 2）。
/// 形・`arg` の範囲の不整合は `ShapeMismatch`。panic しない。
pub fn sparse_backward_ref(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    arg: &Tensor<i32>,
    g: &Tensor<f32>,
    padding: usize,
    need: ConvPoolNeed,
) -> Result<ConvPoolGrads, BackendError> {
    rank_check(x.shape(), 3)?;
    rank_check(w.shape(), 3)?;
    let (n, c, t) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let (o, wc, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
    if wc != c {
        return Err(shape_err(ShapeError::ShapeMismatch {
            lhs: x.shape().to_vec(),
            rhs: w.shape().to_vec(),
        }));
    }
    let t_out = padding
        .checked_mul(2)
        .and_then(|p| t.checked_add(p))
        .and_then(|v| v.checked_sub(k))
        .and_then(|v| v.checked_add(1))
        .filter(|&v| v >= 1)
        .ok_or_else(|| shape_err(ShapeError::ElementCountOverflow))?;
    for s in [arg.shape(), g.shape()] {
        if s != [n, o] {
            return Err(shape_err(ShapeError::ShapeMismatch {
                lhs: s.to_vec(),
                rhs: vec![n, o],
            }));
        }
    }
    let ovf = || shape_err(ShapeError::ElementCountOverflow);
    n.checked_mul(c)
        .and_then(|v| v.checked_mul(t))
        .ok_or_else(ovf)?;
    o.checked_mul(c)
        .and_then(|v| v.checked_mul(k))
        .ok_or_else(ovf)?;
    n.checked_mul(c)
        .and_then(|v| v.checked_mul(k))
        .and_then(|v| v.checked_mul(t_out))
        .ok_or_else(ovf)?;
    if n < 2 {
        return Err(BackendError::Unsupported(
            "sparse_backward_ref: N < 2 is outside the contract (eager replicates -0 for N == 1)"
                .into(),
        ));
    }
    let xv = x.contiguous();
    let wv = w.contiguous();
    let gv = g.contiguous();
    let av = arg.contiguous();
    let (xs, ws, gs, ars) = match (xv.as_slice(), wv.as_slice(), gv.as_slice(), av.as_slice()) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => {
            return Err(BackendError::Unsupported(
                "sparse_backward_ref: non-contiguous input".into(),
            ));
        }
    };
    let mut pos = vec![None::<usize>; n * o];
    for (slot, &a) in pos.iter_mut().zip(ars) {
        *slot = match a {
            -1 => None,
            v if v >= 0 && (v as usize) < t_out => Some(v as usize),
            v => {
                return Err(shape_err(ShapeError::IndexOutOfRange {
                    dim: 1,
                    index: i64::from(v),
                    dim_size: t_out,
                }));
            }
        };
    }
    let to_tensor = |data: Vec<f32>, shape: &[usize]| Tensor::new(data, shape).map_err(shape_err);

    let dw = if need.dw {
        let mut out = vec![0f32; o * c * k];
        for oi in 0..o {
            for ci in 0..c {
                for kw in 0..k {
                    let mut acc = 0f64;
                    for ni in 0..n {
                        let Some(tp) = pos[ni * o + oi] else { continue };
                        let Some(i) = (tp + kw).checked_sub(padding).filter(|&i| i < t) else {
                            continue;
                        };
                        let term = gs[ni * o + oi] * xs[(ni * c + ci) * t + i];
                        acc += f64::from(term);
                    }
                    out[(oi * c + ci) * k + kw] = acc as f32;
                }
            }
        }
        Some(to_tensor(out, &[o, c, k])?)
    } else {
        None
    };

    let db = if need.db {
        let mut out = vec![0f32; o];
        for (oi, slot) in out.iter_mut().enumerate() {
            let mut acc = 0f64;
            for ni in 0..n {
                if pos[ni * o + oi].is_some() {
                    acc += f64::from(gs[ni * o + oi]);
                }
            }
            *slot = acc as f32;
        }
        Some(to_tensor(out, &[o])?)
    } else {
        None
    };

    let dx = if need.dx {
        let mut out = vec![0f32; n * c * t];
        let mut hits: Vec<Vec<usize>> = vec![Vec::new(); t_out];
        let mut dcol = vec![0f32; k * t_out];
        for ni in 0..n {
            for h in hits.iter_mut() {
                h.clear();
            }
            for oi in 0..o {
                if let Some(tp) = pos[ni * o + oi] {
                    hits[tp].push(oi);
                }
            }
            for ci in 0..c {
                for kw in 0..k {
                    for (tp, h) in hits.iter().enumerate() {
                        let mut acc = 0f32;
                        for &oi in h {
                            acc = ws[(oi * c + ci) * k + kw].mul_add(gs[ni * o + oi], acc);
                        }
                        dcol[kw * t_out + tp] = acc;
                    }
                }
                for s in 0..t {
                    let mut acc = 0f64;
                    for kw in 0..k {
                        let Some(tp) = (s + padding).checked_sub(kw).filter(|&v| v < t_out) else {
                            continue;
                        };
                        acc += f64::from(dcol[kw * t_out + tp]);
                    }
                    out[(ni * c + ci) * t + s] = acc as f32;
                }
            }
        }
        Some(to_tensor(out, &[n, c, t])?)
    } else {
        None
    };
    Ok(ConvPoolGrads { dx, dw, db })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grad_reduce_ref::{bias_grad_channels_f64, reduce_leading_axis_f64};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((self.0 >> 33) as u32 % 2001) as f32 / 1000.0 - 1.0;
            if v.abs() < 0.05 { 0.0 } else { v }
        }
    }

    fn t3(d: Vec<f32>, s: &[usize]) -> Tensor<f32> {
        Tensor::new(d, s).unwrap()
    }

    /// 素朴な密な式。
    fn oracle(
        x: &Tensor<f32>,
        w: &Tensor<f32>,
        arg: &[i32],
        g: &[f32],
        padding: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (n, c, t) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (o, k) = (w.shape()[0], w.shape()[2]);
        let t_out = t + 2 * padding - k + 1;
        let (xs, ws) = (x.as_slice().unwrap(), w.as_slice().unwrap());
        let mut gconv = vec![0f32; n * o * t_out];
        for ni in 0..n {
            for oi in 0..o {
                let a = arg[ni * o + oi];
                if a >= 0 {
                    gconv[(ni * o + oi) * t_out + a as usize] = g[ni * o + oi];
                }
            }
        }
        let xcol = |ni: usize, ci: usize, kw: usize, tp: usize| -> f32 {
            (tp + kw)
                .checked_sub(padding)
                .filter(|&i| i < t)
                .map_or(0.0, |i| xs[(ni * c + ci) * t + i])
        };
        let mut dw_n = vec![0f32; n * o * c * k];
        for ni in 0..n {
            for oi in 0..o {
                for ci in 0..c {
                    for kw in 0..k {
                        let mut acc = 0f32;
                        for tp in 0..t_out {
                            acc = gconv[(ni * o + oi) * t_out + tp]
                                .mul_add(xcol(ni, ci, kw, tp), acc);
                        }
                        dw_n[((ni * o + oi) * c + ci) * k + kw] = acc;
                    }
                }
            }
        }
        let dw = reduce_leading_axis_f64(&dw_n, n, o * c * k).unwrap();
        let db = bias_grad_channels_f64(&gconv, n, o, t_out).unwrap();
        let mut dx = vec![0f32; n * c * t];
        for ni in 0..n {
            for ci in 0..c {
                let mut dcol = vec![0f32; k * t_out];
                for kw in 0..k {
                    for tp in 0..t_out {
                        let mut acc = 0f32;
                        for oi in 0..o {
                            acc = ws[(oi * c + ci) * k + kw]
                                .mul_add(gconv[(ni * o + oi) * t_out + tp], acc);
                        }
                        dcol[kw * t_out + tp] = acc;
                    }
                }
                for s in 0..t {
                    let mut acc = 0f64;
                    for kw in 0..k {
                        if let Some(tp) = (s + padding).checked_sub(kw).filter(|&v| v < t_out) {
                            acc += f64::from(dcol[kw * t_out + tp]);
                        }
                    }
                    dx[(ni * c + ci) * t + s] = acc as f32;
                }
            }
        }
        (dx, dw, db)
    }

    fn bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (p, q)) in a.iter().zip(b).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "{what}[{i}]: {p} vs {q}");
        }
    }

    fn check(x: Tensor<f32>, w: Tensor<f32>, arg: Vec<i32>, g: Vec<f32>, padding: usize) {
        let (n, o) = (x.shape()[0], w.shape()[0]);
        let (dx0, dw0, db0) = oracle(&x, &w, &arg, &g, padding);
        let at = Tensor::new(arg.clone(), &[n, o]).unwrap();
        let gt = t3(g.clone(), &[n, o]);
        for bits in 0..8u8 {
            let need = ConvPoolNeed {
                dx: bits & 1 != 0,
                dw: bits & 2 != 0,
                db: bits & 4 != 0,
            };
            let r = sparse_backward_ref(&x, &w, &at, &gt, padding, need).unwrap();
            assert_eq!(r.dx.is_some(), need.dx);
            assert_eq!(r.dw.is_some(), need.dw);
            assert_eq!(r.db.is_some(), need.db);
            if let Some(v) = r.dx {
                bits_eq(v.as_slice().unwrap(), &dx0, "dx");
            }
            if let Some(v) = r.dw {
                bits_eq(v.as_slice().unwrap(), &dw0, "dw");
            }
            if let Some(v) = r.db {
                bits_eq(v.as_slice().unwrap(), &db0, "db");
            }
        }
    }

    fn random_case(seed: u64, n: usize, c: usize, t: usize, o: usize, k: usize, p: usize) {
        let mut r = Lcg(seed);
        let t_out = t + 2 * p - k + 1;
        let x = t3((0..n * c * t).map(|_| r.next()).collect(), &[n, c, t]);
        let w = t3((0..o * c * k).map(|_| r.next()).collect(), &[o, c, k]);
        let g: Vec<f32> = (0..n * o).map(|_| r.next()).collect();
        let arg: Vec<i32> = (0..n * o)
            .map(|_| {
                let v = (r.next() * 1000.0).abs() as i32;
                if v % 5 == 0 { -1 } else { v % t_out as i32 }
            })
            .collect();
        check(x, w, arg, g, p);
    }

    #[test]
    fn matches_dense_oracle_random() {
        random_case(1, 2, 3, 9, 4, 3, 1);
        random_case(2, 3, 2, 8, 5, 4, 2);
        random_case(3, 2, 2, 5, 3, 1, 0);
        random_case(4, 4, 3, 16, 6, 3, 0);
        random_case(5, 5, 4, 32, 8, 5, 2);
    }

    #[test]
    fn matches_oracle_with_negative_zero_and_shared_arg() {
        let x = t3(vec![-0.0, 1.5, -0.0, 2.0, 0.0, -3.0, -0.0, 0.5], &[2, 1, 4]);
        let w = t3(vec![-0.0, 2.0, 0.5, -0.0, 1.0, 0.0], &[3, 1, 2]);
        // 2 つの o が同じ arg を共有・両端・ゲート閉じ
        let arg = vec![0, 0, -1, 2, 2, 1];
        let g = vec![-0.0, 0.25, 1.0, 0.0, -2.0, -0.0];
        check(x.clone(), w.clone(), arg, g, 0);
        check(
            x,
            w,
            vec![0, 3, 3, -1, 0, 3],
            vec![-0.0, 1.0, -1.0, 2.0, -0.0, 0.5],
            1,
        );
    }

    #[test]
    fn matches_oracle_all_gates_closed() {
        let x = t3(vec![1.0; 6], &[2, 1, 3]);
        let w = t3(vec![1.0; 2], &[1, 1, 2]);
        check(x, w, vec![-1, -1], vec![1.0, 2.0], 0);
    }

    #[test]
    fn sparse_backward_errors() {
        let x = t3(vec![1.0; 6], &[2, 1, 3]);
        let w = t3(vec![1.0], &[1, 1, 1]);
        let g = t3(vec![1.0; 2], &[2, 1]);
        let need = ConvPoolNeed {
            dx: true,
            dw: true,
            db: true,
        };
        for bad in [-2, 3] {
            let arg = Tensor::new(vec![0, bad], &[2, 1]).unwrap();
            let r = sparse_backward_ref(&x, &w, &arg, &g, 0, need);
            assert!(matches!(r, Err(BackendError::ShapeMismatch(_))), "{bad}");
        }
        let arg = Tensor::new(vec![0, 0], &[2, 1]).unwrap();
        let g_bad = t3(vec![1.0; 3], &[3, 1]);
        assert!(matches!(
            sparse_backward_ref(&x, &w, &arg, &g_bad, 0, need),
            Err(BackendError::ShapeMismatch(_))
        ));
        let arg_bad = Tensor::new(vec![0, 0, 0, 0], &[2, 2]).unwrap();
        assert!(matches!(
            sparse_backward_ref(&x, &w, &arg_bad, &g, 0, need),
            Err(BackendError::ShapeMismatch(_))
        ));
        let w_bad = t3(vec![1.0; 2], &[1, 2, 1]);
        assert!(matches!(
            sparse_backward_ref(&x, &w_bad, &arg, &g, 0, need),
            Err(BackendError::ShapeMismatch(_))
        ));
        let x1 = t3(vec![1.0; 3], &[1, 1, 3]);
        let arg1 = Tensor::new(vec![0], &[1, 1]).unwrap();
        let g1 = t3(vec![1.0], &[1, 1]);
        assert!(matches!(
            sparse_backward_ref(&x1, &w, &arg1, &g1, 0, need),
            Err(BackendError::Unsupported(_))
        ));
    }

    struct Case {
        x: Tensor<f32>,
        w: Tensor<f32>,
        b: Option<Tensor<f32>>,
        mask: Tensor<f32>,
    }

    fn base() -> Case {
        // N=2, C=1, T=4, O=2, k=2, padding 0 → T_out=3
        Case {
            x: t3(vec![1.0; 8], &[2, 1, 4]),
            w: t3(vec![0.5; 4], &[2, 1, 2]),
            b: Some(t3(vec![0.1, 0.2], &[2])),
            mask: t3(vec![0.0, 0.0, -1.0e9, 0.0, 0.0, 0.0], &[2, 1, 3]),
        }
    }

    fn run(
        c: &Case,
        f: impl FnOnce(&mut ConvPoolPrecheckArgs<'_>),
    ) -> Result<(), ConvPoolEagerReason> {
        let mut a = ConvPoolPrecheckArgs {
            x: &c.x,
            w: &c.w,
            b: c.b.as_ref(),
            mask: &c.mask,
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
            mask_requires_grad: false,
            compute_dtype: ScalarDType::F32,
        };
        f(&mut a);
        precheck(&a)
    }

    #[test]
    fn precheck_ok_and_mask_shapes() {
        let c = base();
        assert_eq!(run(&c, |_| {}), Ok(()));
        let mut c2 = base();
        c2.mask = t3(vec![0.0; 12], &[2, 2, 3]);
        assert_eq!(run(&c2, |_| {}), Ok(()));
        let mut c3 = base();
        c3.b = None;
        assert_eq!(run(&c3, |_| {}), Ok(()));
    }

    #[test]
    fn precheck_each_reason() {
        use ConvPoolEagerReason as R;
        let c = base();
        assert_eq!(run(&c, |a| a.stride = 2), Err(R::UnsupportedParams));
        assert_eq!(run(&c, |a| a.dilation = 2), Err(R::UnsupportedParams));
        assert_eq!(run(&c, |a| a.groups = 2), Err(R::UnsupportedParams));
        assert_eq!(
            run(&c, |a| a.compute_dtype = ScalarDType::F64),
            Err(R::ComputeDtype)
        );
        assert_eq!(
            run(&c, |a| a.mask_requires_grad = true),
            Err(R::MaskRequiresGrad)
        );
        assert_eq!(run(&c, |a| a.padding = 1), Err(R::MaskShape));
        let mut s = base();
        s.w = t3(vec![0.5; 8], &[2, 2, 2]);
        assert_eq!(run(&s, |_| {}), Err(R::Shape));
        let mut s = base();
        s.b = Some(t3(vec![0.1; 3], &[3]));
        assert_eq!(run(&s, |_| {}), Err(R::Shape));
        let mut s = base();
        s.w = t3(vec![0.5; 10], &[1, 1, 10]);
        assert_eq!(run(&s, |_| {}), Err(R::Shape));
        let mut s = base();
        s.x = t3(vec![], &[0, 1, 4]);
        assert_eq!(run(&s, |_| {}), Err(R::Shape));
        let mut s = base();
        s.mask = t3(vec![0.0; 6], &[2, 3]);
        assert_eq!(run(&s, |_| {}), Err(R::MaskShape));
        let mut s = base();
        s.mask = t3(vec![0.0; 9], &[3, 1, 3]);
        assert_eq!(run(&s, |_| {}), Err(R::MaskShape));
        let mut s = base();
        s.x = t3(vec![1.0; 4], &[1, 1, 4]);
        s.mask = t3(vec![0.0; 3], &[1, 1, 3]);
        assert_eq!(run(&s, |_| {}), Err(R::BatchOne));
        for bad in [-0.0f32, 1.0, f32::NAN, -1.0e9 + 1000.0] {
            let mut s = base();
            s.mask = t3(vec![0.0, 0.0, bad, 0.0, 0.0, 0.0], &[2, 1, 3]);
            assert_eq!(run(&s, |_| {}), Err(R::MaskValue), "{bad}");
        }
        let mut s = base();
        s.mask = t3(
            vec![-1.0e9; 3].into_iter().chain([0.0; 3]).collect(),
            &[2, 1, 3],
        );
        assert_eq!(run(&s, |_| {}), Err(R::AllPadRow));
        let mut s = base();
        s.x = t3(
            vec![1.0, f32::INFINITY, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            &[2, 1, 4],
        );
        assert_eq!(run(&s, |_| {}), Err(R::NonFiniteInput));
        let mut s = base();
        s.w = t3(vec![0.5, 0.5, f32::NAN, 0.5], &[2, 1, 2]);
        assert_eq!(run(&s, |_| {}), Err(R::NonFiniteInput));
        let mut s = base();
        s.b = Some(t3(vec![0.1, f32::NEG_INFINITY], &[2]));
        assert_eq!(run(&s, |_| {}), Err(R::NonFiniteInput));
    }

    #[test]
    fn precheck_priority_and_noncontiguous_mask() {
        use ConvPoolEagerReason as R;
        let mut s = base();
        s.x = t3(vec![f32::NAN; 8], &[2, 1, 4]);
        s.mask = t3(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &[2, 1, 3]);
        assert_eq!(run(&s, |_| {}), Err(R::MaskValue));
        assert_eq!(run(&s, |a| a.stride = 2), Err(R::UnsupportedParams));
        assert_eq!(
            run(&s, |a| {
                a.mask_requires_grad = true;
                a.compute_dtype = ScalarDType::F64;
            }),
            Err(R::ComputeDtype)
        );
        // 非 contiguous の mask（[2,3,2] の transpose）でも値を正しく読む
        let mut s = base();
        let mut d = vec![0.0; 12];
        d[5] = 1.0;
        let m = t3(d, &[2, 3, 2]).transpose(1, 2).unwrap();
        assert!(!m.is_contiguous());
        s.mask = m;
        assert_eq!(run(&s, |_| {}), Err(R::MaskValue));
        let mut s = base();
        let mut d = vec![0.0; 12];
        d[3] = -1.0e9;
        s.mask = t3(d, &[2, 3, 2]).transpose(1, 2).unwrap();
        assert_eq!(run(&s, |_| {}), Ok(()));
    }

    #[test]
    fn reason_keys_are_unique() {
        use ConvPoolEagerReason as R;
        let all = [
            R::UnsupportedParams,
            R::ComputeDtype,
            R::MaskRequiresGrad,
            R::Shape,
            R::MaskShape,
            R::BatchOne,
            R::MaskValue,
            R::AllPadRow,
            R::NonFiniteInput,
        ];
        let mut keys: Vec<_> = all.iter().map(|r| r.as_str()).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), all.len());
    }
}
