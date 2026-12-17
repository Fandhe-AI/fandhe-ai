//! 次 step の準備の前倒し（先読み・submit/finish）を有効にする、プロセス全体の診断用スイッチ（既定は無効）。
//!
//! - 読むのは `ReplaySet` の構築時だけで、これから作る集合にだけ効く（既存の集合には効かない）。
//! - 並列に走るテストは呼び出し側で直列化する。環境変数は読まない。

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

pub(crate) fn on() -> bool {
    ON.load(Ordering::SeqCst)
}

pub(crate) fn set_on(on: bool) {
    ON.store(on, Ordering::SeqCst);
}
