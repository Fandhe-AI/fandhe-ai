//! 常駐チェーンの LayerNorm（イシュー #4505）が使う scratch の grow-only 管理
//! （承認条件 5(g)。`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §3 (g)・§18）。
//!
//! # 役割と呼び出し文脈
//! `layer_norm.rs::LnFwdWorkspace`・`norm_backward.rs::LnBwdWorkspace` が保持する f32／f64 の
//! scratch を、**同期なしの起動**で安全に拡張するための状態機械。拡張で外した旧領域は
//! [`FencedRetire`] へ退避し、退避直後に記録した fence（`CudaEvent`）の完了を確認できたときだけ
//! 解放する（旧領域を読む起動がストリームに積まれている間に解放しない）。fence を記録できない
//! ときは `synchronize` に成功した場合だけ解放し、同期も失敗なら保持し続ける。
//! `pooling.rs::PoolDeviceWorkspace` と同じ規律だが、その型には依存しない（別の scratch 種別を
//! 持つため。共通化は本 issue の範囲外）。
//!
//! 本モジュールに `unsafe` はない（確保・event 記録は cudarc の safe API）。

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaSlice, CudaStream};

use crate::error::CudaError;

/// 退避対象（旧領域。drop が解放になるため、fence 完了まで値として保持する）。
pub(crate) enum Retired {
    F32(#[allow(dead_code)] CudaSlice<f32>),
    F64(#[allow(dead_code)] CudaSlice<f64>),
}

/// 退避した scratch を「同期点の後にだけ」解放するキュー（純粋な状態機械。GPU なしでテストできる）。
/// `release_if(true)` は、退避時に積んだ全ての起動が完了したと確認できたときだけ呼ぶ。
pub(crate) struct RetireQueue<T> {
    items: Vec<T>,
}

impl<T> RetireQueue<T> {
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub(crate) fn retire(&mut self, item: T) {
        self.items.push(item);
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    pub(crate) fn release_if(&mut self, completed: bool) {
        if completed {
            self.items.clear();
        }
    }
}

/// 退避キューと fence の組。呼び出しの冒頭で [`Self::begin_call`]、scratch の確保・拡張の後・
/// 起動を積む前に [`Self::finish_retire`] を呼ぶ。
pub(crate) struct FencedRetire {
    retired: RetireQueue<Retired>,
    fence: Option<CudaEvent>,
    /// 今回の呼び出しで新たに退避したか（fence の再記録が要る）。`finish_retire` に到達せず true の
    /// まま次の `begin_call` を迎えた場合は、既存 fence を stale とみなす。
    retired_this_call: bool,
}

impl FencedRetire {
    pub(crate) fn new() -> Self {
        Self {
            retired: RetireQueue::new(),
            fence: None,
            retired_this_call: false,
        }
    }

    /// 呼び出しの冒頭: 前回までに退避した領域を、fence の完了（または同期の成功）を確認できれば解放する。
    pub(crate) fn begin_call(&mut self, stream: &Arc<CudaStream>) {
        // 前回が確保の途中エラーで finish_retire に到達しなかった場合、既存 fence は新たに退避した
        // 領域を覆わない。古い fence を信用せず破棄し、同期に成功したときだけ解放する。
        let fence_stale = self.retired_this_call;
        self.retired_this_call = false;
        if self.retired.len() == 0 {
            self.fence = None;
            return;
        }
        if fence_stale {
            self.fence = None;
        }
        let completed = match self.fence.as_ref() {
            Some(f) => f.is_complete(),
            None => stream.synchronize().is_ok(),
        };
        self.retired.release_if(completed);
        if completed {
            self.fence = None;
        }
    }

    /// 今回の呼び出しで退避した領域があれば、起動を積む前に fence を記録する。
    pub(crate) fn finish_retire(&mut self, stream: &Arc<CudaStream>) {
        if !self.retired_this_call || self.retired.len() == 0 {
            return;
        }
        self.retired_this_call = false;
        match stream.record_event(None) {
            Ok(ev) => self.fence = Some(ev),
            Err(_) => {
                self.fence = None;
                let ok = stream.synchronize().is_ok();
                self.retired.release_if(ok);
            }
        }
    }

    /// `slot` を `n` 要素以上にする（grow-only。`alloc_zeros` のため新領域は 0 初期化）。旧領域は退避する。
    pub(crate) fn grow_f32(
        &mut self,
        stream: &Arc<CudaStream>,
        slot: &mut Option<CudaSlice<f32>>,
        n: usize,
    ) -> Result<(), CudaError> {
        if slot.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = stream.alloc_zeros::<f32>(n)?;
        if let Some(old) = slot.replace(fresh) {
            self.retired.retire(Retired::F32(old));
            self.retired_this_call = true;
        }
        Ok(())
    }

    /// 置き換えで外した f32 領域 `old` を、fence の完了を確認できるまで退避する（`mha.rs` のスケール定数の
    /// ように、`grow_f32` の slot 形式に収まらない保持構造が領域を差し替えるときに使う。#4507）。
    pub(crate) fn retire_f32(&mut self, old: CudaSlice<f32>) {
        self.retired.retire(Retired::F32(old));
        self.retired_this_call = true;
    }

    /// [`Self::grow_f32`] の f64 版（LayerNorm backward の `mean`／`rstd`）。
    pub(crate) fn grow_f64(
        &mut self,
        stream: &Arc<CudaStream>,
        slot: &mut Option<CudaSlice<f64>>,
        n: usize,
    ) -> Result<(), CudaError> {
        if slot.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        let fresh = stream.alloc_zeros::<f64>(n)?;
        if let Some(old) = slot.replace(fresh) {
            self.retired.retire(Retired::F64(old));
            self.retired_this_call = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retire_queue_releases_only_when_completed() {
        let mut q = RetireQueue::new();
        q.retire(1u8);
        q.retire(2u8);
        assert_eq!(q.len(), 2);
        q.release_if(false);
        assert_eq!(q.len(), 2, "完了未確認なら解放しない");
        q.release_if(true);
        assert_eq!(q.len(), 0);
    }
}
