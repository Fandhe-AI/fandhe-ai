//! `gemm_tiled_strided_batched`（バッチ軸 `(n, g)` を grid の z に載せた 1 dispatch の GEMM。イシュー #4892）の
//! ホスト側の純関数モデル。FFI に触れないため cfg なしで Linux でも単体テストが回る。
//!
//! - バッチ `z = n * groups + g` の A・B・C の要素 offset は `base + n * *_sn + g * *_sg`。
//! - 検査はすべて encode 前に checked 演算で行う（A03・A04）。`u32` に収まらない形状は呼び出し側が
//!   既存の GEMM ごとの経路へ落とす（数値は同一）。

use crate::layout::MatrixLayout;

/// 1 dispatch の grid z の上限（安全側）。超える分は `batch_base` を進めて分割する。
pub const MAX_BATCH_PER_DISPATCH: usize = 65535;

const OVERFLOW: &str = "strided batched gemm: dimension product overflow";

/// 検査失敗の理由（`gemm.rs` が `MetalError` へ写す）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchError(pub String);

/// バッチ軸の個数と stride（要素単位）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchStrides {
    pub count_n: usize,
    pub groups: usize,
    pub a_sn: usize,
    pub a_sg: usize,
    pub b_sn: usize,
    pub b_sg: usize,
    pub c_sn: usize,
    pub c_sg: usize,
}

/// `encode_strided_batched_prepared_tracked` への引数（GEMM の base offset・layout・形状とバッチ軸）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedBatchedGemmCall {
    pub a_offset: usize,
    pub a_layout: MatrixLayout,
    pub b_offset: usize,
    pub b_layout: MatrixLayout,
    pub c_offset: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: BatchStrides,
}

/// `shaders/gemm.metal` の `GemmBatch` と同一レイアウト（repr(C)・9 × u32）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmBatch {
    pub groups: u32,
    pub a_sn: u32,
    pub a_sg: u32,
    pub b_sn: u32,
    pub b_sg: u32,
    pub c_sn: u32,
    pub c_sg: u32,
    pub batch_base: u32,
    pub batch_count: u32,
}

fn bad(detail: String) -> BatchError {
    BatchError(detail)
}

fn to_u32(what: &str, v: usize) -> Result<u32, BatchError> {
    u32::try_from(v).map_err(|_| bad(format!("strided batched gemm: {what}={v} exceeds u32")))
}

impl BatchStrides {
    /// バッチ総数 `count_n * groups`（オーバーフローは `Err`）。
    pub fn count(&self) -> Result<usize, BatchError> {
        self.count_n
            .checked_mul(self.groups)
            .ok_or(BatchError(OVERFLOW.into()))
    }

    /// 最後のバッチの base からの差分 `(a, b, c)`（stride は非負なので端点が最大）。
    pub fn last_deltas(&self) -> Result<(usize, usize, usize), BatchError> {
        let ln = self.count_n.saturating_sub(1);
        let lg = self.groups.saturating_sub(1);
        let d = |sn: usize, sg: usize| -> Result<usize, BatchError> {
            sn.checked_mul(ln)
                .and_then(|x| sg.checked_mul(lg).and_then(|y| x.checked_add(y)))
                .ok_or(BatchError(OVERFLOW.into()))
        };
        Ok((
            d(self.a_sn, self.a_sg)?,
            d(self.b_sn, self.b_sg)?,
            d(self.c_sn, self.c_sg)?,
        ))
    }

    /// 個数・stride の `u32` 収容と、C の各バッチ領域（`m * n` 要素）が重ならないことを検査する。
    /// 重なりは並列 threadgroup の同時書き込み競合になるため fail-closed で拒否する。
    pub fn check(&self, m: usize, n: usize) -> Result<(), BatchError> {
        let count = self.count()?;
        to_u32("count", count)?;
        for (what, v) in [
            ("groups", self.groups),
            ("a_sn", self.a_sn),
            ("a_sg", self.a_sg),
            ("b_sn", self.b_sn),
            ("b_sg", self.b_sg),
            ("c_sn", self.c_sn),
            ("c_sg", self.c_sg),
        ] {
            to_u32(what, v)?;
        }
        let mn = m.checked_mul(n).ok_or(BatchError(OVERFLOW.into()))?;
        if self.groups > 1 && self.c_sg < mn {
            return Err(bad(format!(
                "strided batched gemm: c_sg={} < m*n={mn} (C regions overlap)",
                self.c_sg
            )));
        }
        if self.count_n > 1 {
            let span = self
                .groups
                .saturating_sub(1)
                .checked_mul(self.c_sg)
                .and_then(|x| x.checked_add(mn))
                .ok_or(BatchError(OVERFLOW.into()))?;
            if self.c_sn < span {
                return Err(bad(format!(
                    "strided batched gemm: c_sn={} < group span {span} (C regions overlap)",
                    self.c_sn
                )));
            }
        }
        Ok(())
    }

    /// `[base, base + len)` を担当する dispatch 用パラメータ。
    pub fn gemm_batch(&self, base: usize, len: usize) -> Result<GemmBatch, BatchError> {
        Ok(GemmBatch {
            groups: to_u32("groups", self.groups)?,
            a_sn: to_u32("a_sn", self.a_sn)?,
            a_sg: to_u32("a_sg", self.a_sg)?,
            b_sn: to_u32("b_sn", self.b_sn)?,
            b_sg: to_u32("b_sg", self.b_sg)?,
            c_sn: to_u32("c_sn", self.c_sn)?,
            c_sg: to_u32("c_sg", self.c_sg)?,
            batch_base: to_u32("batch_base", base)?,
            batch_count: to_u32("batch_count", len)?,
        })
    }
}

/// `[0, count)` を `max` 個以下の連続区間 `(base, len)` へ分ける（過不足なく覆う）。
pub fn batch_chunks(count: usize, max: usize) -> Vec<(usize, usize)> {
    let max = max.max(1);
    let mut v = Vec::new();
    let mut base = 0;
    while base < count {
        let len = (count - base).min(max);
        v.push((base, len));
        base += len;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    fn bs() -> BatchStrides {
        BatchStrides {
            count_n: 4,
            groups: 2,
            a_sn: 100,
            a_sg: 50,
            b_sn: 80,
            b_sg: 40,
            c_sn: 24,
            c_sg: 12,
        }
    }

    #[test]
    fn gemm_batch_layout_matches_msl_struct() {
        assert_eq!(size_of::<GemmBatch>(), 36);
        assert_eq!(offset_of!(GemmBatch, groups), 0);
        assert_eq!(offset_of!(GemmBatch, a_sn), 4);
        assert_eq!(offset_of!(GemmBatch, c_sg), 24);
        assert_eq!(offset_of!(GemmBatch, batch_base), 28);
        assert_eq!(offset_of!(GemmBatch, batch_count), 32);
    }

    #[test]
    fn last_deltas_and_count() {
        let s = bs();
        assert_eq!(s.count().unwrap(), 8);
        assert_eq!(s.last_deltas().unwrap(), (350, 280, 84));
    }

    #[test]
    fn check_accepts_tight_c_and_rejects_overlap() {
        let s = bs();
        s.check(3, 4).unwrap();
        assert!(s.check(4, 4).is_err(), "c_sg < m*n");
        let mut t = s;
        t.c_sn = 23;
        assert!(t.check(3, 4).is_err(), "c_sn < group span");
        let mut one = s;
        one.count_n = 1;
        one.c_sn = 0;
        one.check(3, 4).unwrap();
        let mut empty = s;
        empty.groups = 0;
        let _ = empty.check(3, 4);
    }

    #[test]
    fn check_rejects_u32_and_overflow() {
        let mut s = bs();
        s.a_sn = u32::MAX as usize + 1;
        assert!(s.check(3, 4).is_err());
        let mut s = bs();
        s.count_n = usize::MAX;
        assert!(s.check(3, 4).is_err());
        let mut s = bs();
        s.count_n = 1 << 20;
        s.groups = 1 << 20;
        assert!(s.check(3, 4).is_err());
        let o = BatchStrides {
            a_sn: usize::MAX,
            ..bs()
        };
        assert!(o.last_deltas().is_err());
    }

    #[test]
    fn chunks_cover_range_exactly() {
        for (count, max) in [
            (0, 5),
            (1, 5),
            (5, 5),
            (6, 5),
            (64, 65535),
            (131_071, 65535),
        ] {
            let ch = batch_chunks(count, max);
            let mut next = 0;
            for &(b, l) in &ch {
                assert_eq!(b, next);
                assert!((1..=max).contains(&l));
                next += l;
            }
            assert_eq!(next, count);
        }
        assert_eq!(batch_chunks(64, MAX_BATCH_PER_DISPATCH).len(), 1);
    }

    #[test]
    fn gemm_batch_carries_base_and_len() {
        let g = bs().gemm_batch(5, 3).unwrap();
        assert_eq!((g.groups, g.batch_base, g.batch_count), (2, 5, 3));
    }
}
