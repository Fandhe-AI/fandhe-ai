//! 逆伝播の内訳計測用の self-time 計（診断専用・既定 OFF。`#[doc(hidden)]`）。
//!
//! - 種別ごとに ns・回数・バイト数を thread-local へ貯める。内側の計時中は外側の時間から差し引き
//!   （排他時間）、種別間で二重計上しない
//! - 無効時は `start` が `None` を返し `Instant::now()` を呼ばない
//! - thread-local のため、他スレッド（rayon ワーカー等）内の処理は数えない
//! - 有効化はスコープガードのみ（環境変数・設定からの経路はない）。facade からは再公開しない

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::time::Instant;

/// 計時種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagKind {
    /// `Tensor::contiguous` の非 contiguous 経路。
    ContiguousCopy = 0,
    /// autodiff の遅延ノードの再計算。
    DeferredRecompute = 1,
    /// ホスト→デバイス転送。
    HostToDevice = 2,
    /// デバイス→ホスト転送。
    DeviceToHost = 3,
    /// デバイスの完了待ち。
    DeviceWait = 4,
}

/// 種別数。
pub const DIAG_KIND_COUNT: usize = 5;

impl DiagKind {
    /// 全種別（添字順）。
    pub const ALL: [DiagKind; DIAG_KIND_COUNT] = [
        DiagKind::ContiguousCopy,
        DiagKind::DeferredRecompute,
        DiagKind::HostToDevice,
        DiagKind::DeviceToHost,
        DiagKind::DeviceWait,
    ];

    /// 出力用の名前。
    pub fn name(self) -> &'static str {
        match self {
            DiagKind::ContiguousCopy => "contiguous_copy",
            DiagKind::DeferredRecompute => "deferred_recompute",
            DiagKind::HostToDevice => "host_to_device",
            DiagKind::DeviceToHost => "device_to_host",
            DiagKind::DeviceWait => "device_wait",
        }
    }
}

/// 種別ごとの累積（POD）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiagTimerSnapshot {
    /// 排他時間（ns）。
    pub ns: [u64; DIAG_KIND_COUNT],
    /// 回数。
    pub count: [u64; DIAG_KIND_COUNT],
    /// バイト数（記録した場合のみ）。
    pub bytes: [u64; DIAG_KIND_COUNT],
}

impl DiagTimerSnapshot {
    /// `earlier` からの差分（飽和減算）。
    pub fn delta_since(&self, earlier: &Self) -> Self {
        let mut d = Self::default();
        for i in 0..DIAG_KIND_COUNT {
            d.ns[i] = self.ns[i].saturating_sub(earlier.ns[i]);
            d.count[i] = self.count[i].saturating_sub(earlier.count[i]);
            d.bytes[i] = self.bytes[i].saturating_sub(earlier.bytes[i]);
        }
        d
    }
}

/// `start` が返す計時トークン。`finish` へ渡す。
#[must_use = "finish へ渡さないと記録されない"]
pub struct DiagToken {
    kind: DiagKind,
    t0: Instant,
    /// 開始時点の「完了済み区間が消費した ns」の累積（排他時間の差し引き用）。
    consumed_at_start: u64,
}

#[derive(Default)]
struct State {
    snap: DiagTimerSnapshot,
    /// 完了済みの最外計時区間が消費した総 ns（外側から差し引く量）。
    consumed_ns: u64,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// スコープ限定の上書きを元に戻す RAII ガード。
#[must_use = "ガードを drop すると上書きが元に戻る"]
pub struct DiagTimerGuard {
    prev: Option<bool>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for DiagTimerGuard {
    fn drop(&mut self) {
        let _ = OVERRIDE.try_with(|c| c.set(self.prev));
    }
}

/// 現スレッドの有効／無効をスコープ限定で上書きする（ネスト可）。
pub fn override_for_scope(enabled: bool) -> DiagTimerGuard {
    let prev = OVERRIDE.with(|c| c.replace(Some(enabled)));
    DiagTimerGuard {
        prev,
        _not_send: PhantomData,
    }
}

/// 現スレッドで計時が有効か（既定 OFF）。
pub fn is_enabled() -> bool {
    OVERRIDE
        .try_with(|c| c.get())
        .ok()
        .flatten()
        .unwrap_or(false)
}

/// 計時を開始する。無効なら `None`（`Instant::now()` を呼ばない）。
#[inline]
pub fn start(kind: DiagKind) -> Option<DiagToken> {
    if !is_enabled() {
        return None;
    }
    let consumed_at_start = STATE.try_with(|s| s.borrow().consumed_ns).unwrap_or(0);
    Some(DiagToken {
        kind,
        t0: Instant::now(),
        consumed_at_start,
    })
}

/// 計時を終える。`bytes` は転送量など（不明なら 0）。
#[inline]
pub fn finish(token: Option<DiagToken>, bytes: u64) {
    let Some(tok) = token else { return };
    let elapsed = u64::try_from(tok.t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let _ = STATE.try_with(|s| {
        let mut s = s.borrow_mut();
        let inner = s.consumed_ns.saturating_sub(tok.consumed_at_start);
        let own = elapsed.saturating_sub(inner);
        let i = tok.kind as usize;
        s.snap.ns[i] = s.snap.ns[i].saturating_add(own);
        s.snap.count[i] += 1;
        s.snap.bytes[i] = s.snap.bytes[i].saturating_add(bytes);
        // 外側へ渡すのはこの区間の全体（内側分を含む）。
        s.consumed_ns = tok.consumed_at_start.saturating_add(elapsed);
    });
}

/// 現スレッドの累積スナップショット。
pub fn snapshot() -> DiagTimerSnapshot {
    STATE.try_with(|s| s.borrow().snap).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn default_off_records_nothing() {
        let before = snapshot();
        assert!(start(DiagKind::ContiguousCopy).is_none());
        finish(None, 8);
        assert_eq!(snapshot(), before);
    }

    #[test]
    fn on_records_and_guard_nests() {
        let _g = override_for_scope(true);
        {
            let _off = override_for_scope(false);
            assert!(!is_enabled());
        }
        assert!(is_enabled());
        let before = snapshot();
        let t = start(DiagKind::HostToDevice);
        finish(t, 64);
        let d = snapshot().delta_since(&before);
        assert_eq!(d.count[DiagKind::HostToDevice as usize], 1);
        assert_eq!(d.bytes[DiagKind::HostToDevice as usize], 64);
    }

    #[test]
    fn guard_restores_default() {
        {
            let _g = override_for_scope(true);
        }
        assert!(!is_enabled());
    }

    #[test]
    fn self_time_is_exclusive() {
        let _g = override_for_scope(true);
        let before = snapshot();
        let outer = start(DiagKind::DeviceToHost);
        std::thread::sleep(Duration::from_millis(5));
        let inner = start(DiagKind::DeviceWait);
        std::thread::sleep(Duration::from_millis(20));
        finish(inner, 0);
        finish(outer, 0);
        let d = snapshot().delta_since(&before);
        let wait = d.ns[DiagKind::DeviceWait as usize];
        let xfer = d.ns[DiagKind::DeviceToHost as usize];
        assert!(wait >= 20_000_000, "wait={wait}");
        assert!(xfer < 18_000_000, "xfer={xfer}");
    }

    #[test]
    fn delta_saturates() {
        let a = DiagTimerSnapshot::default();
        let mut b = DiagTimerSnapshot::default();
        b.ns[0] = 5;
        assert_eq!(a.delta_since(&b).ns[0], 0);
    }
}
