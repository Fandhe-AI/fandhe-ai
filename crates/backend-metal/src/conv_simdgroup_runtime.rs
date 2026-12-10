//! conv の統合 GEMM 経路（イシュー #5040。fwd・dX を k-major im2col → 本番の simdgroup GEMM →
//! 並べ替えで流す新経路）の切り替えと、どの経路を通ったかの診断カウンタ。
//!
//! # 契約
//! - **切り替えの既定は ON**（[`CONV_SIMDGROUP_DEFAULT_ENABLED`]）。プロセスワイドの `AtomicBool`。
//!   `lib.rs` の `#[doc(hidden)] pub fn __set_conv_simdgroup_enabled` が公開する（facade の公開面には含めない）。
//!   並列実行されるテストは呼び出し側で直列化すること。
//! - カウンタは `Relaxed` の加算だけ。実機テストと #5043 の測定が「新経路を通った／従来の経路へ戻った」を
//!   数えて確かめるために使う（融合が一度も通っていなかった見落としを防ぐ）。値は 4 種のルートごとの回数。
//! - `cfg(target_os = "macos")` を付けず Linux でも常時コンパイルする。呼び出し元の `ops.rs` が macOS 限定
//!   のため、dead_code にならないよう項目は `pub`（`#[doc(hidden)]` のモジュール）にしている。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// 切り替えの既定値の単一情報源。
pub const CONV_SIMDGROUP_DEFAULT_ENABLED: bool = true;

static ENABLED: AtomicBool = AtomicBool::new(CONV_SIMDGROUP_DEFAULT_ENABLED);

static FWD_SIMDGROUP: AtomicU64 = AtomicU64::new(0);
static FWD_FALLBACK: AtomicU64 = AtomicU64::new(0);
static DX_SIMDGROUP: AtomicU64 = AtomicU64::new(0);
static DX_FALLBACK: AtomicU64 = AtomicU64::new(0);

/// 通った経路。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvRoute {
    /// fwd: 統合 GEMM 経路。
    FwdSimdgroup,
    /// fwd: 従来の経路（`bias_batch()`／`call(i)`）。
    FwdFallback,
    /// dX: 統合 GEMM 経路。
    DxSimdgroup,
    /// dX: 従来の経路（`batch()`／`call(i)`）。
    DxFallback,
}

/// 経路ごとの回数（[`snapshot`]）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConvRouteCounters {
    pub fwd_simdgroup: u64,
    pub fwd_fallback: u64,
    pub dx_simdgroup: u64,
    pub dx_fallback: u64,
}

/// 現在の切り替え。
pub fn enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

/// 切り替えを書き換える（テスト・A/B 診断専用）。
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::SeqCst);
}

/// 通った経路を 1 回数える。
pub fn record_route(route: ConvRoute) {
    let counter = match route {
        ConvRoute::FwdSimdgroup => &FWD_SIMDGROUP,
        ConvRoute::FwdFallback => &FWD_FALLBACK,
        ConvRoute::DxSimdgroup => &DX_SIMDGROUP,
        ConvRoute::DxFallback => &DX_FALLBACK,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// 現在のカウンタ値。
pub fn snapshot() -> ConvRouteCounters {
    ConvRouteCounters {
        fwd_simdgroup: FWD_SIMDGROUP.load(Ordering::Relaxed),
        fwd_fallback: FWD_FALLBACK.load(Ordering::Relaxed),
        dx_simdgroup: DX_SIMDGROUP.load(Ordering::Relaxed),
        dx_fallback: DX_FALLBACK.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    fn lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// 既定値が `true` であることを固定するドリフト検出。
    #[test]
    fn default_is_on() {
        assert!(std::hint::black_box(CONV_SIMDGROUP_DEFAULT_ENABLED));
    }

    #[test]
    fn set_and_get_round_trip() {
        let _g = lock();
        let original = enabled();
        set_enabled(false);
        assert!(!enabled());
        set_enabled(true);
        assert!(enabled());
        set_enabled(original);
    }

    #[test]
    fn record_route_increments_only_the_named_counter() {
        let _g = lock();
        for route in [
            ConvRoute::FwdSimdgroup,
            ConvRoute::FwdFallback,
            ConvRoute::DxSimdgroup,
            ConvRoute::DxFallback,
        ] {
            let before = snapshot();
            record_route(route);
            let after = snapshot();
            let diff = [
                after.fwd_simdgroup - before.fwd_simdgroup,
                after.fwd_fallback - before.fwd_fallback,
                after.dx_simdgroup - before.dx_simdgroup,
                after.dx_fallback - before.dx_fallback,
            ];
            let want = match route {
                ConvRoute::FwdSimdgroup => [1, 0, 0, 0],
                ConvRoute::FwdFallback => [0, 1, 0, 0],
                ConvRoute::DxSimdgroup => [0, 0, 1, 0],
                ConvRoute::DxFallback => [0, 0, 0, 1],
            };
            assert_eq!(diff, want, "{route:?}");
        }
    }
}
