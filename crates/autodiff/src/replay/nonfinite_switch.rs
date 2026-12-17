//! 再生の非有限検査の置き場を選ぶ、プロセス全体の診断用スイッチ（既定はホスト検査）。
//!
//! - 読むのは `ReplayRunner::new` の 1 か所だけで、計画ごとに構築時に確定する（実行中の切り替えは既存の runner に効かない）。
//! - 並列に走るテストは呼び出し側で直列化する。環境変数は読まない。

use std::sync::atomic::{AtomicBool, Ordering};

static GPU: AtomicBool = AtomicBool::new(false);

pub(crate) fn gpu() -> bool {
    GPU.load(Ordering::SeqCst)
}

pub(crate) fn set_gpu(on: bool) {
    GPU.store(on, Ordering::SeqCst);
}
