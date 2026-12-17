//! 再生の非有限検査の置き場を選ぶ、プロセス全体の診断用スイッチ。
//!
//! - 既定（未指定）は記録時のバックエンドで決める。Metal は GPU 側、ほかはホスト。`set_gpu` は明示指定で、未指定へ戻すのは `reset`。
//! - 読むのは `ReplayRunner::new` の 1 か所だけで、計画ごとに構築時に確定する（実行中の切り替えは既存の runner に効かない）。
//! - 並列に走るテストは呼び出し側で直列化する。環境変数は読まない。

use std::sync::atomic::{AtomicU8, Ordering};

use fandhe_ai_tensor_core::Device;

use super::run::NonFiniteMode;

const AUTO: u8 = 0;
const HOST: u8 = 1;
const GPU: u8 = 2;

static CHOICE: AtomicU8 = AtomicU8::new(AUTO);

/// 非有限検査の選び方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NonFiniteChoice {
    /// 構築時の `ops` で決める。Metal は GPU 側、ほかはホスト。
    Auto,
    /// 明示した置き場だけを使う。
    Fixed(NonFiniteMode),
}

impl NonFiniteChoice {
    /// 構築時に使う置き場。GPU 検査に対応すると分かる Metal だけが自動で GPU 側になる。
    pub(crate) fn resolve(self, device: Device) -> NonFiniteMode {
        match self {
            Self::Fixed(m) => m,
            #[cfg(target_os = "macos")]
            Self::Auto if device == Device::Metal => NonFiniteMode::Gpu,
            Self::Auto => {
                let _ = device;
                NonFiniteMode::Host
            }
        }
    }
}

pub(crate) fn choice() -> NonFiniteChoice {
    match CHOICE.load(Ordering::SeqCst) {
        HOST => NonFiniteChoice::Fixed(NonFiniteMode::Host),
        GPU => NonFiniteChoice::Fixed(NonFiniteMode::Gpu),
        _ => NonFiniteChoice::Auto,
    }
}

/// 明示指定する（`true` は GPU 検査、`false` はホスト検査）。
pub(crate) fn set_gpu(on: bool) {
    CHOICE.store(if on { GPU } else { HOST }, Ordering::SeqCst);
}

/// 明示指定を外し、既定（バックエンドで決める）へ戻す。
pub(crate) fn reset() {
    CHOICE.store(AUTO, Ordering::SeqCst);
}
