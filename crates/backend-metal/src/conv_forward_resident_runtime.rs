//! tape の `Op::Conv2d` 順伝播を常駐経路（`conv2d_forward_device_tracked`）へ回す opt-in スイッチ（#4917）。
//!
//! # 契約
//! - **既定は ON**（[`CONV_FORWARD_RESIDENT_DEFAULT_ENABLED`] が `true`）。Mac mini の A/B が事前登録規則の ADOPT
//!   に当たったため（設計 `docs/metal-conv-backward-tape-resident-design.md` §10.3）。本モジュールは定数だけを持つ。
//! - フラグは**プロセスワイド**（`AtomicBool`・`SeqCst`）。facade の公開面・環境変数による切替は設けない。
//! - A/B スクリプトが定数を sed で読むため、宣言の書式（`pub(crate) const ... : bool = <true|false>;` の 1 行）を
//!   変えない。
//!
//! `cfg(target_os = "macos")` を付けず Linux でも常時コンパイルし、既定値のドリフト検出テストを CI で実行する。

use std::sync::atomic::{AtomicBool, Ordering};

/// 常駐経路の既定値の単一情報源（本モジュール冒頭「契約」参照）。
pub(crate) const CONV_FORWARD_RESIDENT_DEFAULT_ENABLED: bool = true;

static CONV_FORWARD_RESIDENT: AtomicBool = AtomicBool::new(CONV_FORWARD_RESIDENT_DEFAULT_ENABLED);

/// 現在の状態を返す（`ops.rs::conv2d_forward_prefers_resident` が呼び出しごとに読む）。
pub(crate) fn conv_forward_resident_enabled() -> bool {
    CONV_FORWARD_RESIDENT.load(Ordering::SeqCst)
}

/// テスト・A/B 診断専用の切替入口（`lib.rs` から `#[doc(hidden)]` で再公開）。
/// プロセスワイドのため、並列実行されるテストは呼び出し側で直列化すること。
pub(crate) fn set_conv_forward_resident_enabled(enabled: bool) {
    CONV_FORWARD_RESIDENT.store(enabled, Ordering::SeqCst);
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
        assert!(
            std::hint::black_box(CONV_FORWARD_RESIDENT_DEFAULT_ENABLED),
            "既定は ON（A/B の事前登録規則で ADOPT。変更は規則の再登録が要る。イシュー #4918）"
        );
    }

    #[test]
    fn set_and_get_round_trip() {
        let _g = lock();
        let original = conv_forward_resident_enabled();
        set_conv_forward_resident_enabled(true);
        assert!(conv_forward_resident_enabled());
        set_conv_forward_resident_enabled(false);
        assert!(!conv_forward_resident_enabled());
        set_conv_forward_resident_enabled(original);
    }
}
