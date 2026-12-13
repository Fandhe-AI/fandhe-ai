//! lib の単体テスト専用の GPU 排他ロック。
//! プロセス共有の回数カウンタ・完了バッチのラベル記録・実行時切り替えを読むテストは [`exclusive`]、
//! それ以外の GPU を使うテストは [`shared`] を、テスト関数の先頭から最後まで保持する
//! （前者の実行中は他の GPU テストが走らず、計数に混ざらない）。
//! 結合テスト（tests/）は別プロセスで cargo が 1 本ずつ実行するため、このロックの対象外。
//! poison は吸収する（失敗したテストの後も残りのテストを走らせ、失敗はそのテスト自身が報告する）。

use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

static GPU_TEST_LOCK: RwLock<()> = RwLock::new(());

/// 共有状態を数える・切り替えるテスト用（他の GPU テストを締め出す）。
pub(crate) fn exclusive() -> RwLockWriteGuard<'static, ()> {
    GPU_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

/// 共有状態に触れない GPU テスト用（同士は並列のまま。`exclusive` とだけ排他）。
pub(crate) fn shared() -> RwLockReadGuard<'static, ()> {
    GPU_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}
