//! 再生（`*_tracked`）の encode の削減（R1〜R4）の補助（有界の内容表・診断カウンタ）。
//! 案の中身と根拠は `docs/metal-replay-encode-reduction-design.md` §4・§5。
//!
//! # 契約
//! - 削減は常に有効で、切り替えは持たない。
//! - カウンタは `Relaxed` の加算だけ。経路が実際に切り替わったことを実機テストと計測が確かめるために使う。
//! - `cfg(target_os = "macos")` を付けず Linux でも常時コンパイルする（`conv_simdgroup_runtime` と同じ判断）。

use std::sync::atomic::{AtomicU64, Ordering};

/// 融合カーネルの params 表を内容で引くキャッシュの上限件数（超えたら都度作る）。
pub const PARAMS_CACHE_CAP: usize = 16;

static SMALL_BUFFERS: AtomicU64 = AtomicU64::new(0);
static ADAM_ENCODER_CALLS: AtomicU64 = AtomicU64::new(0);

/// 再生の encode で数える量（[`snapshot`]）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayEncodeCounters {
    /// 再生の部品が呼び出しごとに新しく作った小さな `MTLBuffer`（status・params 表・dummy・CSR・status の束）。
    pub small_buffers: u64,
    /// 区間版 AdamW が encoder へ発行した設定の呼び出し（pipeline・`setBuffer`・`setBytes`）。
    pub adam_encoder_calls: u64,
}

/// 小さな `MTLBuffer` を `n` 個作ったことを数える。
pub fn record_small_buffers(n: u64) {
    SMALL_BUFFERS.fetch_add(n, Ordering::Relaxed);
}

/// AdamW の encoder 設定の呼び出しを `n` 回数える。
pub fn record_adam_encoder_calls(n: u64) {
    ADAM_ENCODER_CALLS.fetch_add(n, Ordering::Relaxed);
}

/// 区間版 AdamW の dispatch が pipeline と `beta1`・`beta2`・`eps`・`bias_correction2_sqrt` を設定し直す要否。
///
/// 直前の dispatch が無い、または直前の 4 値（ビット）と異なるときは真（全設定へ倒す）。
/// pipeline 自体は比べない。呼び出し側が、`last` を同じ encoder・同じ pipeline の dispatch 列
/// （1 回の encode 内）に限って持ち回る前提である。
pub fn adam_needs_full_setup(last: Option<[u32; 4]>, now: [u32; 4]) -> bool {
    last != Some(now)
}

/// 現在のカウンタ値。
pub fn snapshot() -> ReplayEncodeCounters {
    ReplayEncodeCounters {
        small_buffers: SMALL_BUFFERS.load(Ordering::Relaxed),
        adam_encoder_calls: ADAM_ENCODER_CALLS.load(Ordering::Relaxed),
    }
}

/// 内容（`u32` 列）をキーにした有界の表。満杯なら登録せず `make` の結果をそのまま返す。
///
/// - 戻り値: （値, 新しく作ったか）
/// - エラー: `make` の失敗をそのまま返す（表は変えない）
#[derive(Debug)]
pub struct BoundedContentTable<V> {
    entries: Vec<(Vec<u32>, V)>,
    cap: usize,
}

impl<V: Clone> BoundedContentTable<V> {
    pub fn new(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            cap,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_or_make<E>(
        &mut self,
        key: &[u32],
        make: impl FnOnce() -> Result<V, E>,
    ) -> Result<(V, bool), E> {
        if let Some((_, v)) = self.entries.iter().find(|(k, _)| k.as_slice() == key) {
            return Ok((v.clone(), false));
        }
        let v = make()?;
        if self.entries.len() < self.cap {
            self.entries.push((key.to_vec(), v.clone()));
        }
        Ok((v, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_full_setup_unless_bitwise_equal() {
        let a = [1, 2, 3, 4];
        assert!(adam_needs_full_setup(None, a));
        assert!(!adam_needs_full_setup(Some(a), a));
        for i in 0..4 {
            let mut b = a;
            b[i] ^= 1;
            assert!(adam_needs_full_setup(Some(a), b));
        }
    }

    #[test]
    fn table_hits_same_content_and_misses_other_content() {
        let mut t = BoundedContentTable::<u32>::new(2);
        let mut made = 0;
        let mut make = |v: u32| {
            made += 1;
            Ok::<_, ()>(v)
        };
        assert_eq!(t.get_or_make(&[1, 2], || make(10)), Ok((10, true)));
        assert_eq!(t.get_or_make(&[1, 2], || make(99)), Ok((10, false)));
        assert_eq!(t.get_or_make(&[1, 3], || make(11)), Ok((11, true)));
        assert_eq!(t.get_or_make(&[1], || make(12)), Ok((12, true)));
        // 満杯なので 3 件目は登録されず、次も作り直す。
        assert_eq!(t.len(), 2);
        assert_eq!(t.get_or_make(&[1], || make(13)), Ok((13, true)));
        assert_eq!(made, 4);
    }

    #[test]
    fn table_keeps_state_on_make_error() {
        let mut t = BoundedContentTable::<u32>::new(4);
        assert_eq!(t.get_or_make(&[7], || Err::<u32, _>("x")), Err("x"));
        assert!(t.is_empty());
    }
}
