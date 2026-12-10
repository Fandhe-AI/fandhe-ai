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
///
/// フィールドは非公開で、[`plan_broadcast_binary`] 以外から生成・改変できない
/// （公開フィールドだと stride を書き換えて検証をすり抜け、GPU の範囲外読み出しや
/// ホストモデルの panic を起こせるため。REQ-8 境界検査）。不変条件: `rank` は
/// `1..=BCAST_MAX_RANK`、`out_shape` の積が `numel`、各入力の最大参照位置は
/// `a_len`／`b_len` 未満。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BroadcastBinaryPlan {
    numel: usize,
    rank: usize,
    out_shape: [u32; BCAST_MAX_RANK],
    /// 各入力の broadcast stride（要素単位。大きさ 1 の軸と欠けた軸は 0）。
    a_strides: [u32; BCAST_MAX_RANK],
    b_strides: [u32; BCAST_MAX_RANK],
    /// 各入力の要素数（呼び出し側が渡すスライス長の検査に使う）。
    a_len: usize,
    b_len: usize,
}

impl BroadcastBinaryPlan {
    /// 出力の要素数。
    pub fn numel(&self) -> usize {
        self.numel
    }
    /// 出力の rank（`1..=BCAST_MAX_RANK`）。
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// 出力 shape（先頭 `rank` 要素が有効）。
    pub fn out_shape(&self) -> &[u32; BCAST_MAX_RANK] {
        &self.out_shape
    }
    /// 入力 a の broadcast stride。
    pub fn a_strides(&self) -> &[u32; BCAST_MAX_RANK] {
        &self.a_strides
    }
    /// 入力 b の broadcast stride。
    pub fn b_strides(&self) -> &[u32; BCAST_MAX_RANK] {
        &self.b_strides
    }
    /// 入力 a の要素数。
    pub fn a_len(&self) -> usize {
        self.a_len
    }
    /// 入力 b の要素数。
    pub fn b_len(&self) -> usize {
        self.b_len
    }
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

    /// `numel` が `u32` に収まらない形は計画が拒否する（MSL `EW_BCAST_BODY` の 32bit 分解の前提）。
    #[test]
    fn rejects_numel_over_u32() {
        assert!(plan_broadcast_binary(&[65536, 65536], &[1]).is_none());
        assert!(plan_broadcast_binary(&[1], &[65536, 65536]).is_none());
        assert!(plan_broadcast_binary(&[1usize << 32], &[1]).is_none());
        assert!(plan_broadcast_binary(&[1usize << 33, 1], &[1, 2]).is_none());
        // numel が u32::MAX ちょうど（65535 * 65537）は受理される。
        let p = plan_broadcast_binary(&[65535, 65537], &[1]).expect("plan");
        assert_eq!(p.numel(), u32::MAX as usize);
    }

    /// カーネルの 32bit 分解（`u32` の divmod）が 64bit 分解と全 idx で同じ添字を返し、
    /// 添字が入力長未満に収まる。計画後の rank 1〜8 をすべて通ることも確かめる。
    #[test]
    fn u32_decomposition_matches_u64() {
        let cases: [(&[usize], &[usize]); 15] = [
            (&[64, 128, 135], &[64, 1, 135]),
            (&[3, 4, 5, 6], &[4, 1, 6]),
            (&[2, 1, 3, 1, 2, 1, 3, 2], &[1, 5, 1, 4, 1, 3, 1, 1]),
            (&[7, 5], &[7, 1]),
            (&[1], &[1, 1]),
            (&[1, 9], &[9]),
            (&[5, 1], &[1, 9]),
            (&[2, 3, 4], &[3, 1]),
            // rank 1（同形・片側スカラ）
            (&[5], &[5]),
            (&[5], &[1]),
            // rank 5〜7（大きさ 1 の軸を交互に挟み、隣接軸が畳まれない形）
            (&[2, 3, 4, 5, 6], &[1, 3, 1, 5, 1]),
            (&[2, 3, 2, 3, 2, 3], &[1, 3, 1, 3, 1, 3]),
            (&[2, 3, 2, 3, 2, 3, 2], &[1, 3, 1, 3, 1, 3, 1]),
            (&[3, 2, 3, 2, 3], &[3, 1, 3, 1, 3]),
            (&[1, 7], &[7, 1]),
        ];
        let mut seen = [false; BCAST_MAX_RANK + 1];
        for (a, b) in cases {
            let p = plan_broadcast_binary(a, b).expect("plan");
            seen[p.rank()] = true;
            for idx in 0..p.numel() {
                let (mut r32, mut r64) = (idx as u32, idx as u64);
                let (mut a32, mut b32) = (0u64, 0u64);
                let (mut a64, mut b64) = (0u64, 0u64);
                for d in (0..p.rank()).rev() {
                    let s32 = p.out_shape()[d];
                    let c32 = r32 % s32;
                    r32 /= s32;
                    a32 += u64::from(c32) * u64::from(p.a_strides()[d]);
                    b32 += u64::from(c32) * u64::from(p.b_strides()[d]);
                    let s64 = u64::from(p.out_shape()[d]);
                    let c64 = r64 % s64;
                    r64 /= s64;
                    a64 += c64 * u64::from(p.a_strides()[d]);
                    b64 += c64 * u64::from(p.b_strides()[d]);
                }
                assert_eq!((a32, b32), (a64, b64), "a={a:?} b={b:?} idx={idx}");
                assert!(a32 < p.a_len() as u64 && b32 < p.b_len() as u64);
            }
        }
        for (rank, hit) in seen.iter().enumerate().skip(1) {
            assert!(hit, "計画後の rank {rank} のケースがない");
        }
    }

    #[test]
    fn rejects_len_mismatch() {
        let plan = plan_broadcast_binary(&[2, 3], &[3]).unwrap();
        assert!(broadcast_binary_host_model(BcastOp::Add, &[0.0; 5], &[0.0; 3], &plan).is_none());
    }

    /// 計画は `plan_broadcast_binary` からしか作れず、最大参照位置が常に入力長未満であること
    /// （フィールド非公開化の回帰。rank 超過・ゼロ shape は計画自体を拒否する）。
    #[test]
    fn plan_offsets_stay_within_input_lengths() {
        let shapes: [&[usize]; 7] = [&[2], &[1], &[3, 1], &[1, 4], &[2, 3, 4], &[4], &[0]];
        for a in shapes {
            for b in shapes {
                let Some(p) = plan_broadcast_binary(a, b) else {
                    continue;
                };
                assert!((1..=BCAST_MAX_RANK).contains(&p.rank()));
                let (mut ma, mut mb) = (0u64, 0u64);
                for d in 0..p.rank() {
                    let ext = u64::from(p.out_shape()[d]).saturating_sub(1);
                    ma += ext * u64::from(p.a_strides()[d]);
                    mb += ext * u64::from(p.b_strides()[d]);
                }
                if p.numel() > 0 {
                    assert!(ma < p.a_len() as u64 && mb < p.b_len() as u64);
                }
            }
        }
        assert!(plan_broadcast_binary(&[1; BCAST_MAX_RANK + 1], &[1]).is_none());
        assert!(plan_broadcast_binary(&[], &[]).is_none());
    }
}
