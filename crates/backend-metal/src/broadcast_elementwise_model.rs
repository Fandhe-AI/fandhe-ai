//! 二項要素演算（`add`／`mul`）の broadcast 起動計画（検証・stride 導出）と、
//! `shaders/elementwise.metal::ew_{add,mul}_bcast_f32` の逐語ホストモデル。
//!
//! `crate::relu_mask_model` と同じ設計判断で FFI に触れないため cfg なし
//! （Linux CI でも単体テストが回る）。`crate::ops::MetalBackendOps` が計画を
//! 作り、`crate::elementwise` がカーネル引数へ写す。計画が作れない形は呼び出し側が
//! 従来経路（ホストで実体化）へ倒す。
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

/// カーネルが扱える rank の上限（引数配列の固定長）。
pub const BCAST_MAX_RANK: usize = 8;

/// 二項演算の種別（カーネルの選択に使う）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcastOp {
    Add,
    Mul,
}

/// 検証済みの起動パラメータ。配列は先頭 `rank` 要素のみ有効（残りは 1／0）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BroadcastBinaryPlan {
    pub numel: usize,
    pub rank: usize,
    pub out_shape: [u32; BCAST_MAX_RANK],
    /// 各入力の broadcast stride（要素単位。大きさ 1 の軸と欠けた軸は 0）。
    pub a_strides: [u32; BCAST_MAX_RANK],
    pub b_strides: [u32; BCAST_MAX_RANK],
    /// 各入力の要素数（呼び出し側が渡すスライス長の検査に使う）。
    pub a_len: usize,
    pub b_len: usize,
}

/// 右寄せした 1 入力の broadcast stride と要素数。`None` は broadcast 不能・u32 超過。
fn side_strides(shape: &[usize], out: &[usize]) -> Option<([u32; BCAST_MAX_RANK], usize)> {
    let lead = out.len().checked_sub(shape.len())?;
    let mut strides = [0u32; BCAST_MAX_RANK];
    let mut acc: usize = 1;
    for i in (0..shape.len()).rev() {
        let d = shape[i];
        if d != 1 && d != out[lead + i] {
            return None;
        }
        strides[lead + i] = if d == 1 { 0 } else { u32::try_from(acc).ok()? };
        acc = acc.checked_mul(d)?;
    }
    if acc > u32::MAX as usize {
        return None;
    }
    Some((strides, acc))
}

/// 2 入力の shape から起動計画を作る。rank 上限超過・broadcast 不能・u32 超過は `None`。
pub fn plan_broadcast_binary(a_shape: &[usize], b_shape: &[usize]) -> Option<BroadcastBinaryPlan> {
    let rank = a_shape.len().max(b_shape.len());
    if rank == 0 || rank > BCAST_MAX_RANK {
        return None;
    }
    let mut out = vec![1usize; rank];
    for (i, o) in out.iter_mut().enumerate() {
        let da = (i + a_shape.len())
            .checked_sub(rank)
            .map_or(1, |j| a_shape[j]);
        let db = (i + b_shape.len())
            .checked_sub(rank)
            .map_or(1, |j| b_shape[j]);
        *o = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return None;
        };
    }
    let mut numel: usize = 1;
    let mut out_shape = [1u32; BCAST_MAX_RANK];
    for (i, &d) in out.iter().enumerate() {
        numel = numel.checked_mul(d)?;
        out_shape[i] = u32::try_from(d).ok()?;
    }
    if numel > u32::MAX as usize {
        return None;
    }
    let (a_strides, a_len) = side_strides(a_shape, &out)?;
    let (b_strides, b_len) = side_strides(b_shape, &out)?;
    Some(BroadcastBinaryPlan {
        numel,
        rank,
        out_shape,
        a_strides,
        b_strides,
        a_len,
        b_len,
    })
}

/// カーネルの添字計算（出力添字を最終軸から divmod し stride を掛けて足す）と演算を
/// 逐語再現する。`a`／`b` の長さが計画と一致しない・範囲外参照は `None`。
pub fn broadcast_binary_host_model(
    op: BcastOp,
    a: &[f32],
    b: &[f32],
    plan: &BroadcastBinaryPlan,
) -> Option<Vec<f32>> {
    if a.len() != plan.a_len || b.len() != plan.b_len {
        return None;
    }
    let mut out = Vec::with_capacity(plan.numel);
    for idx in 0..plan.numel {
        let mut rem = idx as u64;
        let (mut ai, mut bi) = (0u64, 0u64);
        for d in (0..plan.rank).rev() {
            let s = plan.out_shape[d] as u64;
            let c = rem % s;
            rem /= s;
            ai += c * plan.a_strides[d] as u64;
            bi += c * plan.b_strides[d] as u64;
        }
        let (x, y) = (*a.get(ai as usize)?, *b.get(bi as usize)?);
        out.push(match op {
            BcastOp::Add => x + y,
            BcastOp::Mul => x * y,
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fandhe_ai_tensor_core::Tensor;

    fn data(n: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 5.0).collect();
        if n > 3 {
            v[0] = f32::NAN;
            v[1] = f32::INFINITY;
            v[2] = -0.0;
            v[3] = f32::NEG_INFINITY;
        }
        v
    }

    fn check(a_shape: &[usize], b_shape: &[usize]) {
        let na: usize = a_shape.iter().product();
        let nb: usize = b_shape.iter().product();
        let (av, bv) = (data(na), data(nb));
        let plan = plan_broadcast_binary(a_shape, b_shape).expect("plan");
        let a = Tensor::new(av.clone(), a_shape).unwrap();
        let b = Tensor::new(bv.clone(), b_shape).unwrap();
        let (ab, bb) = a.broadcast_with(&b).unwrap();
        let (ac, bc) = (ab.contiguous(), bb.contiguous());
        for op in [BcastOp::Add, BcastOp::Mul] {
            let got = broadcast_binary_host_model(op, &av, &bv, &plan).unwrap();
            let want: Vec<f32> = ac
                .as_slice()
                .unwrap()
                .iter()
                .zip(bc.as_slice().unwrap())
                .map(|(x, y)| if op == BcastOp::Add { x + y } else { x * y })
                .collect();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()));
            }
        }
    }

    #[test]
    fn matches_materialized_broadcast() {
        check(&[4, 6, 5], &[4, 1, 5]);
        check(&[3, 4], &[4]);
        check(&[3, 4], &[1, 4]);
        check(&[3, 1], &[1, 5]);
        check(&[], &[7]);
        check(&[2, 3, 4], &[4]);
        check(&[1], &[1, 1]);
        check(&[0, 3], &[3]);
        check(&[2, 0], &[1, 1]);
    }

    #[test]
    fn rejects_invalid() {
        assert!(plan_broadcast_binary(&[2, 3], &[4]).is_none());
        assert!(plan_broadcast_binary(&[1; 9], &[2]).is_none());
        assert!(plan_broadcast_binary(&[65536, 65536], &[1]).is_none());
        assert!(plan_broadcast_binary(&[], &[]).is_none());
    }

    #[test]
    fn rejects_len_mismatch() {
        let plan = plan_broadcast_binary(&[2, 3], &[3]).unwrap();
        assert!(broadcast_binary_host_model(BcastOp::Add, &[0.0; 5], &[0.0; 3], &plan).is_none());
    }
}
