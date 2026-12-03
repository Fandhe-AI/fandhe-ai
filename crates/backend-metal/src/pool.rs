//! Metal のサイズクラス別プールアロケータ（設計は `docs/device-memory-pool-design.md` §3.1〜3.6）。
//!
//! `fandhe_ai_tensor_core::pool_core::SizeClassPool<H>`（ハンドル型非依存の汎用プール本体）を、
//! Metal 固有の生ハンドル型（[`RawMetalBuffer`]）で具体化する。`tensor-core` の公開 trait
//! （`BackendOps`／`MemoryOps`）に属さない `pub(crate)` 面で、`crate::buffer::MetalBuffer`
//! （`alloc_zeroed_pooled`／`alloc_uninit_pooled`）からのみ到達する。
//!
//! 生ハンドル型を [`RawMetalBuffer`] と命名するのは、`memory.rs` の `pub(crate) struct MetalBufferHandle`
//! （`DeviceBuffer` の中身）との衝突を避けるため。
//!
//! # GPU 完了待ち返却（設計文書 §3.3「Metal」）
//!
//! [`PooledMetalHandle::drop`] は `crate::context::MetalContext::defer_pool_return` へ委譲する。
//! 同メソッドが `BatchSlots` の同一ロック区間内で `open`／`committed` バッチの有無を検査し、in-flight なら
//! `crate::pool_pending::PendingReturns` へ返却を委譲する（即座に `SizeClassPool::put` しない）。
//! 判定ロジックは FFI に触れない `pool_pending.rs` の純粋ロジックで、本モジュールは配線のみを担う。

use std::sync::Arc;

use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use fandhe_ai_tensor_core::memory_stats::{AllocationTracker, TrackedAllocation};
use fandhe_ai_tensor_core::pool_core::{
    PoolStats, SizeClassPool, SizeClassPoolConfig, size_class_for,
};

use crate::buffer::MtlBuffer;
use crate::context::MetalContext;
use crate::error::MetalError;
use crate::pool_pending::PendingReturn;

/// [`SizeClassPool`] のフリーリストに格納される Metal の生ハンドル型（設計文書 §3.1）。
/// `tensor-core` のどの公開シグネチャにも現れない。
///
/// `capacity_bytes`（サイズクラス丸め後の実確保量）は `crate::buffer::MetalBuffer` が持つ論理長 `len`
/// とは別物で、[`crate::buffer::MetalBuffer::raw`]／`read_to_vec`／`zero_fill` は常に論理長 `len`
/// だけを使う（設計文書 §3.1「capacity と論理長の分離」）。
///
/// `_alloc`（[`TrackedAllocation`]）は物理確保（`capacity_bytes`。フリーリスト保持中も含む）を
/// [`MetalAllocator::tracker`] へ計測する。これは `memory.rs::MetalMemory::tracker` とは別の
/// `Arc<AllocationTracker>` で、後者は論理要求バイト数を常に計上する
/// （`memory.rs::alloc_zeroed_inner` 参照）。異なる量を別系列で計るため合算経路は無く二重計上は生じない。
pub(crate) struct RawMetalBuffer {
    buffer: Retained<MtlBuffer>,
    capacity_bytes: u64,
    _alloc: TrackedAllocation,
}

impl RawMetalBuffer {
    fn raw(&self) -> &MtlBuffer {
        &self.buffer
    }

    /// サイズクラス丸め後の実確保バイト数（`crate::buffer::MetalBuffer`
    /// 側の論理長 `len` の上限チェック用。設計文書 §3.1「capacity と
    /// 論理長の分離」）。
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// 論理要素数 `logical_len`（capacity 以下であることは呼び出し元
    /// `MetalAllocator::alloc_inner` が保証する）分だけをゼロで上書き
    /// する（`buffer.rs::MetalBuffer::zero_fill` の capacity 対応版。
    /// 再利用ヒット時の「全要素 0」契約再適用に使う。設計文書 §6「A02」
    /// 参照: 再利用バッファに前利用者のデータが残留するのを防ぐ）。
    ///
    /// # Safety 境界
    /// `contents()` は `StorageModeShared` バッファの CPU 可視アドレスを
    /// 返す。書き込む要素数 `logical_len` は `capacity_bytes /
    /// size_of::<f32>()` 以下であることを呼び出し元が保証する
    /// （`MetalAllocator::alloc_inner` が `class_bytes >= logical_bytes`
    /// を `size_class_for` の丸め規則により常に満たす）ため、確保
    /// バイト数を超えて書くことはない。
    fn zero_fill_logical(&self, logical_len: usize) {
        let ptr = self.buffer.contents();
        // SAFETY: 上記コメント参照。
        let slice: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr() as *mut f32, logical_len) };
        slice.fill(0.0);
    }
}

// SAFETY（`Send` の証明に必要なのは、移動後の全操作が直列化された前提で安全なこと）:
// - 移動後に行う操作は、`contents()`（`zero_fill_logical`）・`raw()` 経由のメソッド呼び出し（`&self` のみ）・
//   `buffer` の drop に伴う ObjC `release` に尽きる（本型は `Drop` 実装を持たない）。
// - Apple がスレッド制約を課すのは command buffer／encoder のみで、`MTLBuffer` に生成スレッド束縛の契約は
//   無い（Metal Programming Guide "Command Organization and Execution Model"）。ただしこれは thread-safe の
//   保証ではないため、同時アクセスの防止は下記の本プールの排他制御が担う。
// - `retain`／`release` は ObjC ランタイムがアトミックに処理するため、別スレッドでの `release` も安全。
// - アクセス経路は (a) `SizeClassPool<H>` のフリーリスト（`Mutex<PoolCore<H>>` が直列化）、
//   (b) `PooledMetalHandle`（`Drop` まで単一スレッドが排他所有）、(c) `BatchSlots::pending_pool_returns`
//   （`Mutex<BatchSlots>` が直列化）に限られ、並行アクセスは起きない。よって `Sync` は付けず `Send` のみ付与する。
// - objc2-metal 0.3.2 は `MTLBuffer` に `Send`/`Sync` を課さない（`contents()` が生ポインタを露出するため。
//   `MTLDevice` 等とは異なり、直列化の責務は利用側が負う。設計文書 §3.5 の記述と異なる点は
//   `docs/device-memory-pool-design.md` §9 に記録）。
// - 同じ根拠構造の前例: `context.rs::Batch` の `unsafe impl Send`（`in_flight` に `Retained<MtlBuffer>` を保持。
//   `docs/backend-metal-command-batching-design.md` §0）。`RawMetalBuffer` は `Retained<MtlBuffer>` を
//   1 個持つだけで、それより弱いケース。
unsafe impl Send for RawMetalBuffer {}

/// 貸出中のハンドルを RAII で管理するラッパー型（設計文書 §3.1「RAII 貸出ラッパー型」）。
/// `crate::buffer::MetalBuffer::Backing::Pooled` が保持し、`raw()`／`len()`／`read_to_vec()`／
/// `zero_fill()` の実体は `MetalBuffer` が論理長 `len` を使って提供する（本型は生バッファへの到達経路のみ）。
///
/// 二重返却・use-after-return は `ManuallyDrop<RawMetalBuffer>`（`Option` を経由しない）で構造的に防ぐ
/// （設計文書 §3.1「解放時の所有権遷移」・§8）。`raw()`／`capacity_bytes()` は `&self.handle` への
/// 直接アクセスで `unreachable!()` 分岐が無く、`ManuallyDrop::take` は `Drop::drop`（インスタンスごとに
/// ちょうど 1 回）内でのみ呼ぶ。`crates/backend-cuda/src/pool.rs::PooledCudaHandle` と同型。
pub(crate) struct PooledMetalHandle {
    handle: std::mem::ManuallyDrop<RawMetalBuffer>,
    class_bytes: u64,
    logical_bytes: u64,
    pool: Arc<SizeClassPool<RawMetalBuffer>>,
    ctx: Arc<MetalContext>,
}

impl PooledMetalHandle {
    /// `crate::buffer::MetalBuffer::raw`（`Backing::Pooled` 分岐）から
    /// 呼ばれる。`handle` が `ManuallyDrop` のため `Drop::drop` が
    /// `ManuallyDrop::take` で所有権を奪うまで常に有効であり、
    /// （旧稿が必要としていた）`None` 分岐・`unreachable!()` は存在
    /// しない。
    pub(crate) fn raw(&self) -> &MtlBuffer {
        self.handle.raw()
    }

    /// `crate::buffer::MetalBuffer` が構築直後に「論理長が capacity を
    /// 超えていない」不変条件を `debug_assert!` で固定するためのアクセサ
    /// （設計文書 §3.1「capacity と論理長の分離」）。
    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.handle.capacity_bytes()
    }
}

impl Drop for PooledMetalHandle {
    /// 設計文書 §3.1「RAII 貸出ラッパー型」・§3.3「Metal」。
    ///
    /// SAFETY: `ManuallyDrop::take` は `Drop::drop` 内のこの 1 箇所
    /// でのみ呼ばれる。`Drop::drop` は言語仕様上インスタンスごとに
    /// ちょうど 1 回だけ呼ばれ、`drop` 完了後は `self`（`PooledMetalHandle`
    /// 自体）へのいかなるアクセスも言語仕様上不可能（値は既に破棄
    /// 済み）であるため、`self.handle` への二重 `take`・`take` 後の
    /// アクセス（use-after-take）はいずれも構造的に発生しない
    /// （`raw()`／`capacity_bytes()` は `&self` を要求するため、
    /// `drop` 完了後の `self` が存在しない以上これらのメソッドが
    /// `take` 後に呼ばれることもあり得ない）。
    fn drop(&mut self) {
        let handle = unsafe { std::mem::ManuallyDrop::take(&mut self.handle) };
        // `record_loan_end` は `put()` の呼び出しタイミングとは独立に、
        // `Drop` の時点で常に即座に呼ぶ（CUDA・Metal 共通。設計文書
        // §3.1「フィールド更新契約」`capacity_waste_bytes` 行）。
        self.pool
            .record_loan_end(self.logical_bytes, self.class_bytes);
        self.ctx.defer_pool_return(PendingReturn {
            class_bytes: self.class_bytes,
            handle,
            pool: Arc::clone(&self.pool),
        });
    }
}

/// `f32` 要素数から論理バイト数を検査付きで算出する（`buffer.rs::
/// checked_byte_len` と同じ意図の防御だが、本モジュールは `len == 0` を
/// 拒否しない: 呼び出し元 `buffer.rs::alloc_zeroed_pooled`／
/// `alloc_uninit_pooled` が `len == 0` の拒否を既に担っているため
/// 二重検証にせず、ここではオーバーフロー検査のみ行う）。
fn logical_bytes_for(len: usize) -> Result<u64, MetalError> {
    len.checked_mul(std::mem::size_of::<f32>())
        .map(|bytes| bytes as u64)
        .ok_or(MetalError::AllocationSizeOverflow { len })
}

/// device 単位のプロセスワイド singleton アロケータ本体（設計文書
/// §3.1「プールは device 単位のプロセスワイド singleton とする」）。
/// `crate::context_cache::cached_allocator` から取得する。
pub(crate) struct MetalAllocator {
    context: Arc<MetalContext>,
    pool: Arc<SizeClassPool<RawMetalBuffer>>,
    tracker: Arc<AllocationTracker>,
}

impl MetalAllocator {
    pub(crate) fn new(context: Arc<MetalContext>) -> Self {
        Self {
            context,
            pool: Arc::new(SizeClassPool::new(SizeClassPoolConfig::default())),
            tracker: Arc::new(AllocationTracker::new()),
        }
    }

    /// `len` 要素分（ゼロ初期化）の Metal バッファを確保する
    /// （`crate::buffer::MetalBuffer::alloc_zeroed_pooled` から呼ばれる。
    /// `MetalBuffer::new_zeroed` の pooled 版）。
    pub(crate) fn alloc_zeroed(&self, len: usize) -> Result<PooledMetalHandle, MetalError> {
        self.alloc_inner(len, true)
    }

    /// `len` 要素分（未初期化）の Metal バッファを確保する
    /// （`crate::buffer::MetalBuffer::alloc_uninit_pooled` から呼ばれる。
    /// カーネルが全要素を書き切る出力専用の確保に限定して使う契約は
    /// 呼び出し元〈`gemm.rs`〉のコメントが担う。設計文書 §6「A02」）。
    pub(crate) fn alloc_uninit(&self, len: usize) -> Result<PooledMetalHandle, MetalError> {
        self.alloc_inner(len, false)
    }

    fn alloc_inner(
        &self,
        len: usize,
        zero_on_reuse: bool,
    ) -> Result<PooledMetalHandle, MetalError> {
        let logical_bytes = logical_bytes_for(len)?;
        let cfg = self.pool.config();
        let class_bytes = size_class_for(logical_bytes, &cfg)
            .map_err(|_| MetalError::AllocationSizeOverflow { len })?;

        if let Some(raw) = self.pool.take(class_bytes) {
            // 再利用貸出の統計記帳。`pool_core.rs::SizeClassPool::take` の契約として、`Some` を
            // 受け取った直後に必ず `record_reuse` を呼ぶ（新規確保経路の `record_allocation`〈`wrap_fresh`〉と
            // 対）。怠ると `Drop` 時の `record_loan_end` の減算に対応する加算が無く、
            // `capacity_waste_bytes` が過小表示され `debug_assert!` が失敗する。
            self.pool.record_reuse(logical_bytes, class_bytes);
            if zero_on_reuse {
                // 再利用時のゼロ初期化契約（設計文書 §3.3「ゼロ初期化はホスト書き込み」・§6「A02」）:
                // 前利用者のバイト残留を防ぐため `zero_fill_logical` で明示ゼロクリアする。
                //
                // ここで `self.context.synchronize()` は不要。フリーリスト上のバッファは常に GPU 未参照である:
                // 1. 返却経路は `PooledMetalHandle::Drop` → `defer_pool_return` のみ。`BatchSlots` の同一ロック
                //    区間で `open`／`committed` バッチの有無を検査し、in-flight なら `pending_pool_returns` へ退避する。
                // 2. 退避分の合流（`put_all_merged`）は `MetalContext::synchronize` の `waitUntilCompleted()` 完了後、
                //    同一ロック保持のまま行う（待機中も `BatchSlots` ロックを保持するため TOCTOU 窓は無い）。
                // 3. 即時返却が成立するのは open/committed バッチが無い時点だけで、全 GPU work は完了済み。
                //
                // よって `take()` した再利用バッファへのホスト書き込みに同期は不要
                // （`StorageModeShared` が要求するのは commit 前の CPU 書き込みが GPU から可視なことだけ）。
                // 同期を入れると直前 step の未 flush バッチが確保のたびに flush され、バッチングが無効化される
                // （`docs/backend-metal-command-batching-design.md` §8）。前バッチの実行時エラーは確保時点では
                // 検出されず、次のホスト実体化（`dispatch_sync`／`download`／`Drop` の `synchronize()`）で
                // `DispatchFailureCell` 経由で登録済みトークンへ伝播する。
                raw.zero_fill_logical(len);
            }
            return Ok(PooledMetalHandle {
                handle: std::mem::ManuallyDrop::new(raw),
                class_bytes,
                logical_bytes,
                pool: Arc::clone(&self.pool),
                ctx: Arc::clone(&self.context),
            });
        }

        match self.alloc_fresh(class_bytes, logical_bytes) {
            Ok(raw) => {
                // フレッシュ確保時のゼロ初期化契約（設計文書 §3.3／§6「A02」）:
                // `newBufferWithLength_options` の内容がゼロであることは Metal の API 契約として
                // 保証されないため、`zero_on_reuse == true`（`alloc_zeroed` 系）なら fresh 経路でも
                // 明示的にゼロクリアする。fresh バッファは GPU 未使用のため `synchronize()` は不要。
                if zero_on_reuse {
                    raw.zero_fill_logical(len);
                }
                Ok(self.wrap_fresh(raw, class_bytes, logical_bytes))
            }
            Err(MetalError::BufferAllocation { .. }) => {
                // OOM フォールバック（設計文書 §3.4）: `release_cached()`
                // を 1 回実行してから再試行する。それでも失敗すれば
                // fail-closed に `Err` を返す（無限リトライしない）。
                self.release_cached()?;
                let raw = self.alloc_fresh(class_bytes, logical_bytes)?;
                if zero_on_reuse {
                    raw.zero_fill_logical(len);
                }
                Ok(self.wrap_fresh(raw, class_bytes, logical_bytes))
            }
            Err(other) => Err(other),
        }
    }

    fn wrap_fresh(
        &self,
        raw: RawMetalBuffer,
        class_bytes: u64,
        logical_bytes: u64,
    ) -> PooledMetalHandle {
        self.pool.record_allocation(logical_bytes, class_bytes);
        PooledMetalHandle {
            handle: std::mem::ManuallyDrop::new(raw),
            class_bytes,
            logical_bytes,
            pool: Arc::clone(&self.pool),
            ctx: Arc::clone(&self.context),
        }
    }

    /// 新規物理確保（`newBufferWithLength_options`）を行う。統計
    /// （`record_allocation`）は成功後に呼び出し元が更新する（確保が
    /// 失敗しうる箇所より後で計上する順序契約は `memory.rs::
    /// alloc_zeroed_inner` と同じ）。
    fn alloc_fresh(
        &self,
        class_bytes: u64,
        logical_bytes: u64,
    ) -> Result<RawMetalBuffer, MetalError> {
        let capacity = class_bytes as usize;
        let buffer = self
            .context
            .device()
            .newBufferWithLength_options(capacity, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocation { bytes: capacity })?;
        let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), class_bytes);
        debug_assert!(class_bytes >= logical_bytes);
        Ok(RawMetalBuffer {
            buffer,
            capacity_bytes: class_bytes,
            _alloc: alloc,
        })
    }

    /// REQ-14 の解放 API 本体（内部メソッド。公開 `BackendOps::
    /// release_cached_device_memory()` から `crate::ops` 経由で呼ばれる。
    /// 設計文書 §3.6 (2)「バックエンド別の該当フェーズ」表の Metal 行）。
    ///
    /// フェーズ (i): `MetalContext::synchronize()`（`pending_pool_
    /// returns` の全件合流を含む。成否に関わらず合流する契約は
    /// `context.rs::synchronize` 側が担う）。失敗時はここで打ち切り、
    /// `take_one_for_release` を一切呼ばない（フリーリストへ触れない。
    /// 設計文書 §3.6 (2)「フェーズ (i) 失敗」）。
    ///
    /// フェーズ (ii): フリーリストを走査し `take_one_for_release` で
    /// 1 件ずつ取り出して drop する（`Retained` の ObjC 参照カウント
    /// 減算。解放 FFI が存在せず失敗しない設計。設計文書の表「Metal」
    /// 列）。Metal には driver トリム相当の機構がないためフェーズ
    /// (iii)/(iv) は存在しない（同表参照）。
    pub(crate) fn release_cached(&self) -> Result<u64, MetalError> {
        self.context.synchronize()?;

        let mut released = 0u64;
        while let Some((class_bytes, handle)) = self.pool.take_one_for_release() {
            drop(handle);
            self.pool.record_release(class_bytes);
            released = released.saturating_add(class_bytes);
        }
        Ok(released)
    }

    /// 統計スナップショット（`crate::ops::MetalBackendOps::
    /// device_memory_pool_stats` から呼ばれる）。
    pub(crate) fn stats(&self) -> PoolStats {
        self.pool.stats()
    }
}

#[cfg(test)]
mod tests {
    // Metal 実機（`MetalContext::new`）が必要なテストは
    // `tests/pool_real_device.rs`（`#[ignore]`）へ分離する（本モジュールの
    // 純粋ロジック部分〈丸め・所有権遷移〉は `fandhe_ai_tensor_core::
    // pool_core` 側と `pool_pending.rs`（Linux 実行可能）が既にカバー
    // 済みのため、ここでは `MetalAllocator` 固有の配線
    // 〈`logical_bytes_for`〉のみを Linux で検証する）。
    use super::*;

    #[test]
    fn logical_bytes_for_computes_f32_byte_length() {
        assert_eq!(logical_bytes_for(1024).unwrap(), 4096);
        assert_eq!(logical_bytes_for(0).unwrap(), 0);
    }

    #[test]
    fn logical_bytes_for_rejects_overflow() {
        let err = logical_bytes_for(usize::MAX).unwrap_err();
        assert!(matches!(err, MetalError::AllocationSizeOverflow { .. }));
    }
}
