//! 再生の待ち方（wait｜spin）を選ぶ、プロセス全体の診断用スイッチ（既定は wait）。
//!
//! - 読むのは `ReplaySet` の構築時だけで、これから作る集合にだけ効く（既存の集合には効かない）。
//! - 並列に走るテストは呼び出し側で直列化する。環境変数は読まない。

use std::sync::atomic::{AtomicBool, Ordering};

static SPIN: AtomicBool = AtomicBool::new(false);

pub(crate) fn spin() -> bool {
    SPIN.load(Ordering::SeqCst)
}

pub(crate) fn set_spin(on: bool) {
    SPIN.store(on, Ordering::SeqCst);
}
