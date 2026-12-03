//! `MetalGemm::dispatch_auto` の split-K 2 パス経路（本番結線・既定有効）を実行時に無効化する
//! opt-out スイッチ（イシュー #1545）。
//!
//! split-K 経路への到達は次の 2 段が揃って成立する（`gemm.rs::dispatch_auto_with_route_impl`）。
//! 1. `MetalGemm::split_k_auto_enabled`（インスタンス単位。`MetalGemm::new` は常に `true`、
//!    `new_with_split_k_auto` で A/B 診断用に指定できる。構築時に固定される）
//! 2. 本モジュールの [`split_k_enabled`]（プロセスワイドな `AtomicBool`。`backend-cuda::precision` と同型）
//!
//! # 契約
//!
//! - 既定値は `true`（本番既定）。`false` の間、`dispatch_auto` は 1. に関わらず常に classic 経路（`GemmRoute::Classic`）へ固定され、
//!   結線前（`fandhe-ai =0.8.0` 相当）と bit 同一の出力を返す（fail-closed に既知の経路へ倒す）。
//! - `true` に戻しても split-K 到達は保証されない（1. が `true` かつ `tile::should_split_k` が
//!   対象形状と判定した場合のみ）。
//! - プロセスワイド（`Device` 単位ではない）。`cached_gemm` のシングルトンは構築コストが重いため
//!   作り直さず、呼び出しの都度本フラグを読む。`Ordering::SeqCst`（変更頻度が低く緩い順序は不要）。
//!
//! `facade::set_metal_split_k_gemm_enabled`／`metal_split_k_gemm_enabled` から委譲される
//! （composition root。`docs/compat-api-scope.md` §0）。
//!
//! # 既定値の単一情報源
//!
//! `SPLIT_K_DEFAULT_ENABLED` は実行時トグルの初期値と `MetalGemm::new` 系が渡す `split_k_auto_enabled` の
//! 既定値（`gemm.rs` の 7 箇所）の両方を seed する契約定数で、seed 値が `false` へドリフトしていないかを
//! Linux でも検出する（ドリフト検出テストは CI で実行される）。

use std::sync::atomic::{AtomicBool, Ordering};

/// split-K 到達の既定値の単一情報源（本モジュール冒頭「既定値の単一情報源」節参照）。
/// `true`（本番既定）。
pub(crate) const SPLIT_K_DEFAULT_ENABLED: bool = true;

/// split-K 実行時トグル本体。既定は `SPLIT_K_DEFAULT_ENABLED`（`true`）。
static SPLIT_K_RUNTIME_ENABLED: AtomicBool = AtomicBool::new(SPLIT_K_DEFAULT_ENABLED);

/// split-K 2 パス経路への実行時分岐を有効化・無効化する。
/// `false` にすると `dispatch_auto` は常に classic 経路へ固定される
/// （本モジュール冒頭コメントの契約参照）。
pub fn set_split_k_enabled(enabled: bool) {
    SPLIT_K_RUNTIME_ENABLED.store(enabled, Ordering::SeqCst);
}

/// 現在の実行時トグル状態を返す（既定 `true`）。
pub fn split_k_enabled() -> bool {
    SPLIT_K_RUNTIME_ENABLED.load(Ordering::SeqCst)
}

/// `SPLIT_K_RUNTIME_ENABLED` を操作するテスト間で共有する直列化ロック
/// （`cfg(test)` 限定）。`precision.rs::test_support` と同じ理由:
/// 複数のテストファイル（＝複数のテストバイナリ）が同一のプロセス
/// グローバルフラグを書き換え合うと `cargo test` の既定並列実行下で
/// レースしうるため、単一の `Mutex` を経由して直列化する。
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    /// フラグ操作テスト全体で共有する単一ロックを返す。
    pub(crate) fn split_k_runtime_test_lock() -> &'static Mutex<()> {
        static LOCK: Mutex<()> = Mutex::new(());
        &LOCK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// フラグはプロセスグローバルのため、他のテストとの競合を避けて
    /// 直列化・原状復帰する RAII ガード（`precision.rs::tests::FlagGuard`
    /// と同型）。
    pub(crate) struct FlagGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        original: bool,
    }

    impl FlagGuard {
        pub(crate) fn acquire() -> Self {
            // 直前のテストが panic してポイズンされていても、原状復帰の
            // ためだけに使うロックなので握り潰して継続する。
            let lock = test_support::split_k_runtime_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let original = split_k_enabled();
            Self {
                _lock: lock,
                original,
            }
        }
    }

    impl Drop for FlagGuard {
        fn drop(&mut self) {
            set_split_k_enabled(self.original);
        }
    }

    /// `SPLIT_K_DEFAULT_ENABLED` 自体が `true` にコミットされていることをロックする
    /// （Linux でも実行される契約テスト）。本番コンストラクタの既定値（`gemm.rs` の 7 箇所の参照）と
    /// 実行時トグル初期値はいずれも本定数から seed されるため、本定数のドリフト検出だけで両方を
    /// カバーする。`black_box` は定数評価の最適化による握り潰しを避けるため。
    #[test]
    fn split_k_default_enabled_is_true() {
        assert!(
            std::hint::black_box(SPLIT_K_DEFAULT_ENABLED),
            "SPLIT_K_DEFAULT_ENABLED が false のままコミットされている疑いがあります。\
             本番既定は true（#1515 §10.4 の ADOPT 確定〈2026-09-11〉・#1544 の本番既定と\
             同一）です。本定数は crate::gemm::MetalGemm::new 系コンストラクタが渡す\
             per-instance フィールド split_k_auto_enabled の既定・本モジュールの実行時\
             トグル初期値の両方の単一情報源です（本モジュール冒頭「既定値の単一\
             情報源」節参照）。"
        );
    }

    /// [`split_k_enabled`] の現在値が `SPLIT_K_DEFAULT_ENABLED` と一致することを、
    /// `set_split_k_enabled` を一切呼ばずに検証する（setter 呼び出し後の往復だけでは既定値の
    /// ドリフトを検出できないため）。
    ///
    /// 安全である根拠: 本ファイル内の他の全テストは [`FlagGuard`] を経由し、`Drop`（panic 時の
    /// unwind を含む）が `acquire()` 時点の値へ必ず復元する。ロック未取得のままフラグを書き換える
    /// テストは本クレートに存在しないため、プロセス起動直後の初期値が既定値である限り、
    /// どのテストの後に実行しても観測値は `SPLIT_K_DEFAULT_ENABLED` のままになる。
    #[test]
    fn current_value_matches_default_without_prior_setter_call() {
        let _guard = FlagGuard::acquire();
        assert_eq!(
            split_k_enabled(),
            SPLIT_K_DEFAULT_ENABLED,
            "setter 未呼び出しの現在値が SPLIT_K_DEFAULT_ENABLED と一致しません。\
             他のテストが FlagGuard を経由せずフラグを書き換えた可能性があります。"
        );
    }

    #[test]
    fn set_true_then_false_round_trips() {
        let _guard = FlagGuard::acquire();
        set_split_k_enabled(true);
        assert!(split_k_enabled());
        set_split_k_enabled(false);
        assert!(!split_k_enabled());
        set_split_k_enabled(true);
        assert!(split_k_enabled());
    }

    #[test]
    fn disabling_then_restoring_round_trips_via_guard() {
        // 初期値の捕捉・書き換え・復元の検証をすべて `guard` が生存する同一ロック区間内で行う
        // （保護区間外で読むと、並列実行される他テストがその隙間でフラグを書き換えて
        // 偽陰性・偽陽性になりうる）。
        let guard = FlagGuard::acquire();
        let original = guard.original;
        set_split_k_enabled(false);
        assert!(!split_k_enabled());
        // `Drop for FlagGuard` が行う復元処理と同じ操作をロック保持中に直接検証する
        // （`guard` をここで drop してロック解放後に確認すると保護区間外の読み取りになるため）。
        set_split_k_enabled(original);
        assert_eq!(split_k_enabled(), original);
        // スコープ末尾で `guard` が drop され、同じ復元処理が冪等に
        // もう一度走る（ロック保持中に既に検証済みのため実害なし）。
    }
}
