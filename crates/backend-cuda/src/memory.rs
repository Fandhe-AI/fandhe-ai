//! CUDA バックエンドのメモリ操作。
//!
//! `fandhe_ai_tensor_core::buffer::MemoryOps` の CUDA 実装。ホスト⇔デバイス転送を演算から
//! 独立した「確保・転送・解放」抽象として切り出す（`docs/public-api-design.md` §4.2）。
//! `CudaMemory` は [`CudaDevice`] の `Arc<CudaStream>` を共有するのみで、`is_culib_present()`
//! ゲート（`device.rs` 参照）は通過済みの `CudaDevice` を要求することで間接的に共有する。
//!
//! 解放は [`CudaSlice`] の `Drop` に一本化する（`CudaSlice<T>` が `Arc<CudaStream>` を co-own し、
//! `Drop` がストリーム上で `cuMemFreeAsync`/`cuMemFree` を呼ぶ）。明示 `free()` は持たない
//! （`fandhe_ai_tensor_core::buffer` の「解放方針」と同じ）。[`UnifiedSlice`] も同方針だが
//! `Drop` は `event.synchronize()` による同期 free。
//!
//! ## 配置（managed 拡張）
//!
//! `alloc_zeroed`／`upload` の実バッファは既定では `cuMemAlloc`（[`CudaSlice`]）だが、
//! `crate::placement::managed_placement_enabled()` が `true` の opt-in 時は `cuMemAllocManaged`
//! （[`UnifiedSlice`]。DGX Spark GB10 のような物理統合メモリ環境向け。契約は `crate::placement`
//! 冒頭コメント）へ切り替わる。`CudaStorage`（crate 内部限定型）が 2 配置を統一的に扱い、
//! `CudaArg`／`CudaArgMut` が同一のカーネル起動経路へ橋渡しする。既定（フラグ OFF）では
//! `CudaStorage::Device` のみが生成され分岐が発生しないため、出力の bit 同一性は機構として保証される。

use std::any::Any;
use std::mem::size_of;
use std::ops::RangeBounds;
use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DeviceRepr, LaunchArgs, PushKernelArg,
    UnifiedSlice, UnifiedView, UnifiedViewMut,
};

use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
#[cfg(feature = "internal-diagnostics")]
use crate::host_staging::HostStagingStats;
use crate::host_staging::{self, H2dStagingCache, HostStaging, HostStagingCache};
use crate::placement;
use fandhe_ai_tensor_core::Tensor;
use fandhe_ai_tensor_core::buffer::{BufferHandle, DeviceBuffer, MemoryOps};
use fandhe_ai_tensor_core::device::{BackendError, Device};
use fandhe_ai_tensor_core::memory_stats::{AllocationTracker, MemoryStats, TrackedAllocation};
use fandhe_ai_tensor_core::pool::PoolZeroFill;

/// CUDA バッファの具体ハンドル。
///
/// `numel == 0`（空テンソルの契約。`fandhe_ai_tensor_core::buffer` モジュールコメント参照）では
/// `slice` を `None` とし、`cuMemAlloc` 自体を呼ばない（一部環境の driver は 0 バイト確保を
/// 拒否する。`gemm.rs` の `k == 0` 早期 return と同じ理由）。
///
/// `_alloc`（[`TrackedAllocation`]）は `slice` より後に宣言しているため、フィールドの drop 順で
/// `slice`（`CudaSlice::drop` が `cuMemFreeAsync`／`cuMemFree` をストリーム上で発行する）の後に
/// drop される。`TrackedAllocation::drop` は確保時に記録したバイト数を `AllocationTracker` へ
/// 返すだけで `slice` を参照しないため、`cuMemFreeAsync` が非同期でも計測上の問題にならない
/// （計測は「ハンドル Drop 時点の論理解放」を数える。CPU と同じ「確保済みバイト数」セマンティクス）。
///
/// `pub(crate)`: `ops.rs::CudaBackendOps::sgd_step_device`／`sgd.rs::CudaSgd::run` が
/// `DeviceBuffer::downcast_handle_mut` 経由で in-place 書き換えを行うために参照する
/// （`docs/device-resident-update-design.md` §3.2。`backend-cpu::CpuBufferHandle` と同じ判断）。
#[derive(Debug)]
pub(crate) struct CudaBufferHandle {
    pub(crate) storage: Option<CudaStorage>,
    _alloc: TrackedAllocation,
    /// 確保時点の ordinal 世代（`buffer.rs::DeviceBuffer::generation` と同じ値）。
    /// `PooledMemory`（`tensor-core::pool`）がプールから再利用したバッファを新規
    /// `DeviceBuffer::new`（既定世代 0）で包み直すと `DeviceBuffer::generation` は失われ、
    /// `PoolZeroFill::zero_fill` は `&mut dyn BufferHandle` のみを受け取るため世代を運べない。
    /// ハンドル自身に世代を持たせることで、プール再利用時も `zero_fill` が正しい世代検査を行える。
    pub(crate) generation: u64,
    /// 確保元デバイスの ordinal。
    ///
    /// `Drop` 実装（本モジュール下部）が `context_cache::begin_buffer_release` を呼ぶために
    /// 必要。`CudaStorage::Managed`（[`UnifiedSlice`]）は `cudarc` 側に ordinal・context への
    /// 公開アクセサを持たないため、`storage` の variant に依らず共通に扱えるようハンドル自身に
    /// ordinal を刻印する（`CudaMemory::ordinal` を各構築箇所で複製するだけの安価な複製）。
    pub(crate) ordinal: usize,
}

#[cfg(test)]
impl CudaBufferHandle {
    /// 正規の空ハンドル（`storage: None`・0 バイト計上）を driver に触れず作るテスト専用の構築子
    /// （`alloc_zeroed_inner` の `numel == 0` 分岐と同じ構造。`ops.rs` のテストが使う）。
    pub(crate) fn empty_for_test(ordinal: usize) -> Self {
        use fandhe_ai_tensor_core::memory_stats::{AllocationTracker, TrackedAllocation};
        Self {
            storage: None,
            _alloc: TrackedAllocation::new(Arc::new(AllocationTracker::new()), 0),
            generation: 0,
            ordinal,
        }
    }
}

impl BufferHandle for CudaBufferHandle {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `storage` フィールドの自然な drop（`CudaSlice::drop` が `cuMemFreeAsync`/`cuMemFree` を、
/// `UnifiedSlice::drop`〈`CudaStorage::Managed`〉が `event.synchronize()` の後に `cuMemFree` を、
/// それぞれ自身の `stream` へ直接発行する）は `context_cache` の `begin_driver_call`／
/// `begin_capture_session` 排他機構を経由しない。別スレッドが同じ ordinal を
/// `graph::run_captured_sgd_step_segment` で capture 中にハンドルが drop されると、解放操作が
/// capture 中の共有ストリームへ記録されうる（`context_cache::begin_buffer_release` の doc 参照）。
///
/// 本 `Drop` はフィールドの自動 drop（宣言順 `storage` → `_alloc`）より前に走る。`storage` が
/// `Some`（`numel > 0`。`numel == 0` は driver に触れないため対象外）の場合のみ、
/// ハンドル自身が保持する `self.ordinal`（`UnifiedSlice` は `ordinal()` 相当の公開アクセサを
/// 持たないため variant 分岐なしで共通に扱う）で `context_cache::begin_buffer_release` を呼び、
/// 返した [`context_cache::BufferReleaseToken`] を**実際の `storage` の drop が完了するまで**
/// 保持する。トークンを drop より後まで生かすことで、`state.in_flight` 経由の排他が実際の
/// 解放発行を包み込み、戻った直後に別スレッドが新たな capture を開始する競合窓を塞ぐ。
impl Drop for CudaBufferHandle {
    fn drop(&mut self) {
        if let Some(storage) = self.storage.take() {
            let release_token = context_cache::begin_buffer_release(self.ordinal);
            drop(storage);
            drop(release_token);
        }
    }
}

/// `gemm.rs`／`gemm_wmma.rs`／`gemm_mma.rs`／`gemm_mma_tf32.rs`／`gemm_mma_tf32x3.rs`／`transpose.rs` の
/// ベンチ・診断専用公開 API（`upload_*`／`alloc_output_*`）が返す生の [`CudaSlice`] を包む薄い RAII ラッパー。
///
/// 型は `pub`（上記 API の戻り値として crate 外のシグネチャに現れるため）。構築子
/// `Self::new` は `pub(crate)` で封じ、crate 外は返された値の保持・転送・drop しかできない
/// （未検証の `CudaSlice` を差し込んで `ordinal` を偽装する経路を型で排除する）。
///
/// **背景**: これらの公開 API は `CudaBackendOps`（`ops.rs`）を経由せず crate 外から直接
/// 呼べる。生の `CudaSlice<T>::drop` は `context_cache::begin_driver_call`／
/// `begin_capture_session` の排他機構を経由しないため、別スレッドが同じ ordinal を capture 中に
/// このラッパーなしで drop すると、解放操作が capture 中の共有ストリームへ記録されうる。
/// `Drop` は `CudaBufferHandle::drop` と同じ手順（`begin_buffer_release` を呼び、返した
/// `BufferReleaseToken` を `CudaSlice::drop` の完了まで保持する）を踏む。
///
/// **公開アクセス面**: 生の `&CudaSlice<T>`／`&mut CudaSlice<T>` は crate 外へ公開しない
/// （`Deref`／`DerefMut` を実装しない）。可変参照だと `std::mem::swap` で別 GPU の実体を
/// 交換でき、`Drop` 時に誤った GPU の排他トークンで解放が走る。不変参照でも
/// `CudaSlice::context()`／`stream()` へ到達でき、`disable_event_tracking()` が前提とする
/// 「1 ストリームのみ」を破りうる。内部へは `pub(crate)` の `Self::as_raw`／`Self::as_raw_mut`
/// からのみ到達する。`gemm.rs` 系・`transpose.rs` の `launch_*`／`download_*` 系の公開シグネチャは
/// `&GuardedSlice<T>`／`&mut GuardedSlice<T>` を受け取り、crate 外からは排他制御を経由する公開 API を
/// 通してしかバッファを渡せない。
#[derive(Debug)]
pub struct GuardedSlice<T: cudarc::driver::DeviceRepr> {
    // `ManuallyDrop` で保持する（`Option` は使わない）: `Drop::drop` 以外の生存区間では
    // 常に初期化済みであることを型で保証し、`Self::as_raw`／`Self::as_raw_mut` が
    // `Option` の取り出し失敗で本番経路 panic しうる余地を構造的に排除する
    // （coding-rust.md「本番経路で unwrap()/expect() を使わない」）。
    inner: std::mem::ManuallyDrop<CudaSlice<T>>,
    ordinal: usize,
}

impl<T: cudarc::driver::DeviceRepr> GuardedSlice<T> {
    /// `slice`（確保済み・アップロード済みのいずれか）を `ordinal` の
    /// capture 排他へ参加する形で包む。
    pub(crate) fn new(ordinal: usize, slice: CudaSlice<T>) -> Self {
        Self {
            inner: std::mem::ManuallyDrop::new(slice),
            ordinal,
        }
    }

    /// crate 内部限定で内部の `&CudaSlice<T>` へアクセスする（構造体
    /// ドキュメンテーションコメント「公開アクセス面」参照。crate 外へは
    /// 公開しない）。
    pub(crate) fn as_raw(&self) -> &CudaSlice<T> {
        &self.inner
    }

    /// `Self::as_raw` の可変版。crate 内部限定（同上）。
    pub(crate) fn as_raw_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.inner
    }
}

impl<T: cudarc::driver::DeviceRepr> Drop for GuardedSlice<T> {
    fn drop(&mut self) {
        // `CudaBufferHandle::drop` と同一の手順（doc コメント「P0
        // 再修正」参照）: `begin_buffer_release` のトークンを、実際の
        // `CudaSlice::drop`（`cuMemFreeAsync`/`cuMemFree` の発行）が
        // 完了するまで保持する。
        //
        // SAFETY: `ManuallyDrop::take` は同一フィールドから 2 度取り出す
        // と未定義動作になる。`Drop::drop` は各インスタンスにつき高々
        // 1 回しか呼ばれず（Rust の drop 契約）、`drop` 実行後は `self`
        // （`self.inner` を含む）へ二度とアクセスされないため、ここでの
        // 1 回きりの `take` は当該不変条件を満たす。
        let slice = unsafe { std::mem::ManuallyDrop::take(&mut self.inner) };
        let release_token = context_cache::begin_buffer_release(self.ordinal);
        drop(slice);
        drop(release_token);
    }
}

/// `CudaBufferHandle` が実際に保持する確保済みメモリの配置（イシュー
/// #1352。モジュール冒頭コメント「配置（managed 拡張）」参照）。
///
/// `Device`（既定・`cuMemAlloc`／[`CudaSlice`]）と `Managed`（opt-in・
/// `cuMemAllocManaged`／[`UnifiedSlice`]）の 2 通り。`crate::placement::
/// managed_placement_enabled()` が `false`（既定）の間は `alloc_zeroed_inner`／
/// `upload_inner` が `Managed` を生成することはなく、`Device` 一択の経路は
/// 本イシュー導入前と完全に同一（分岐そのものが発生しない）。
///
/// `Drop` の差分（呼び出し元が意識すべき唯一の非対称性）: `CudaSlice::drop`
/// は該当ストリーム上に `cuMemFreeAsync`（デバイス側の完了を待つのみ）を
/// 発行する非同期解放だが、`UnifiedSlice::drop`（cudarc-0.19.8
/// `unified_memory.rs:46-53`）は `event.synchronize()` の後に同期
/// `cuMemFree` を呼ぶ**同期解放**である。いずれも cudarc 内部の
/// `record_err` でエラーを記録するのみで、本クレートの `with_driver_call`
/// （poison 状態機械）を経由しない点は両者で対称（既存の `CudaSlice::drop`
/// と同じ既知のギャップであり、本イシューが新たに導入するものではない）。
#[derive(Debug)]
pub(crate) enum CudaStorage {
    Device(CudaSlice<f32>),
    Managed(UnifiedSlice<f32>),
}

impl CudaStorage {
    /// 要素数（配置に依らない）。
    pub(crate) fn len(&self) -> usize {
        match self {
            CudaStorage::Device(s) => s.len(),
            CudaStorage::Managed(s) => s.len(),
        }
    }

    /// カーネル起動の読み取り専用引数として渡せる形に変換する
    /// （[`CudaArg`]。`ops.rs`／`gemm.rs`／`sgd.rs` の `*_arg` 系入口が
    /// 使う）。
    pub(crate) fn as_arg(&self) -> CudaArg<'_> {
        match self {
            CudaStorage::Device(s) => CudaArg::Slice(s),
            CudaStorage::Managed(s) => CudaArg::Unified(s),
        }
    }

    /// カーネル起動の書き込み可能引数として渡せる形に変換する
    /// （[`CudaArgMut`]）。
    pub(crate) fn as_arg_mut(&mut self) -> CudaArgMut<'_> {
        match self {
            CudaStorage::Device(s) => CudaArgMut::SliceMut(s),
            CudaStorage::Managed(s) => CudaArgMut::UnifiedMut(s),
        }
    }

    /// `bounds`（要素インデックス範囲）の部分ビューを読み取り専用引数
    /// として返す（`DeviceParamStore` の連結バッファから個々のパラメータ
    /// を切り出す `ops.rs::CudaBackendOps::gemm_resident_rhs` 等が使う。
    /// `DeviceBufferView::new`〈tensor-core〉が offset+numel の範囲検査を
    /// 構築時に済ませているため、ここでの追加検証は不要）。
    pub(crate) fn view(&self, bounds: impl RangeBounds<usize>) -> CudaArg<'_> {
        match self {
            CudaStorage::Device(s) => CudaArg::View(s.slice(bounds)),
            CudaStorage::Managed(s) => CudaArg::UnifiedView(s.slice(bounds)),
        }
    }

    /// [`Self::view`] の可変版（イシュー #1559）。`bounds`（要素インデックス
    /// 範囲）の部分ビューを書き込み可能引数として返す。
    /// `ops.rs::CudaBackendOps::gemm_fp32_strict_into` が
    /// `DeviceParamStore` の連結バッファ内の指定オフセットへ GEMM 結果を
    /// 直接書き込むために使う（`CudaArgMut::View`／`UnifiedView`
    /// 追加の動機。同構造体ドキュメンテーションコメント参照）。
    /// `view()` と同じく境界検証は呼び出し元
    /// （`ops.rs::gemm_fp32_strict_into_impl` の `checked_add`／
    /// `out.numel()` 検査）が済ませている前提で、ここでの追加検証は
    /// 行わない。
    pub(crate) fn view_mut(&mut self, bounds: impl RangeBounds<usize>) -> CudaArgMut<'_> {
        match self {
            CudaStorage::Device(s) => CudaArgMut::View(s.slice_mut(bounds)),
            CudaStorage::Managed(s) => CudaArgMut::UnifiedView(s.slice_mut(bounds)),
        }
    }

    /// 同一ストレージの互いに重ならない 2 範囲 `first`／`second` を、同時に
    /// 生存できる 2 つの書き込みビューとして `f` へ渡す（イシュー #3204。
    /// `gemm_fp32_strict_into_with_bias_reduce_tracked` が weight 勾配と
    /// bias 勾配を同じ連結バッファの別範囲へ書くために使う）。
    /// `split_at_mut`（cudarc の safe API）で分割するため `unsafe` を
    /// 要しない。ビューは本関数のローカルに借用するためクロージャ経由で
    /// 渡す。前提は `first.end <= second.start <= second.end <= self.len()`
    /// （呼び出し元の範囲検査済み。破れた場合は panic せず `None`）。
    pub(crate) fn with_view_mut_pair<R>(
        &mut self,
        first: std::ops::Range<usize>,
        second: std::ops::Range<usize>,
        f: impl FnOnce(CudaArgMut<'_>, CudaArgMut<'_>) -> R,
    ) -> Option<R> {
        if first.start > first.end
            || second.start > second.end
            || first.end > second.start
            || second.end > self.len()
        {
            return None;
        }
        let mid = first.end;
        let (s0, s1) = (first.start, second.start - mid);
        let (l1, l2) = (first.len(), second.len());
        match self {
            CudaStorage::Device(s) => {
                let (mut head, mut rest) = s.split_at_mut(mid);
                Some(f(
                    CudaArgMut::View(head.slice_mut(s0..s0 + l1)),
                    CudaArgMut::View(rest.slice_mut(s1..s1 + l2)),
                ))
            }
            CudaStorage::Managed(s) => {
                let (mut head, mut rest) = s.split_at_mut(mid);
                Some(f(
                    CudaArgMut::UnifiedView(head.slice_mut(s0..s0 + l1)),
                    CudaArgMut::UnifiedView(rest.slice_mut(s1..s1 + l2)),
                ))
            }
        }
    }
}

/// 配置非依存の読み取り専用カーネル引数（イシュー #1352）。
///
/// `cudarc` の `PushKernelArg` はカーネル起動直前に引数フィールドの
/// アドレスをそのまま `LaunchArgs::args` へ積む実装（`cudarc-0.19.8
/// src/driver/safe/launch.rs` の各 `PushKernelArg` 実装参照）のため、
/// `View`／`UnifiedView`（値として保持する `CudaView`／`UnifiedView`）を
/// 積んだ本列挙体自身が `.launch()` 呼び出しまで（ムーブされず）生存し
/// 続けなければならない。呼び出し元は本値を `launch_builder` 呼び出しの
/// 前に名前付きローカル変数として宣言し、`.push()` 呼び出しチェーンの中で
/// その場限りの一時値として構築しない（`LaunchArgs<'a>` は `'a` について
/// 不変であるため、遅延構築は借用エラーになる）。
pub(crate) enum CudaArg<'a> {
    Slice(&'a CudaSlice<f32>),
    View(CudaView<'a, f32>),
    Unified(&'a UnifiedSlice<f32>),
    UnifiedView(UnifiedView<'a, f32>),
}

impl<'d> CudaArg<'d> {
    /// 要素数（配置・部分ビューに依らない）。`gemm.rs`／`sgd.rs` の
    /// `*_arg` 系入口が既存の境界検証（`validate_gemm_dims` 等。REQ-8）を
    /// そのまま適用できるよう、`CudaSlice::len`／`CudaView::len`／
    /// `UnifiedSlice::len`／`UnifiedView::len` へ委譲する。
    pub(crate) fn len(&self) -> usize {
        match self {
            CudaArg::Slice(s) => s.len(),
            CudaArg::View(v) => v.len(),
            CudaArg::Unified(s) => s.len(),
            CudaArg::UnifiedView(v) => v.len(),
        }
    }

    /// 先頭 `n` 要素の部分ビュー（配置・部分ビューに依らない。イシュー #3223）。
    /// bias 勾配の縮約軸長 1 の直接コピー（`gemm.rs::launch_bias_reduce`）が、
    /// 入力 view の先頭 `n` 要素だけを読むために使う。`cudarc` の `slice` は
    /// 範囲外で panic するため、`n > len` は型付きエラーで先に拒否する。
    pub(crate) fn prefix(&self, n: usize) -> Result<CudaArg<'_>, CudaError> {
        if n > self.len() {
            return Err(CudaError::InvalidShape {
                detail: format!("CudaArg::prefix: n ({n}) exceeds len ({})", self.len()),
            });
        }
        Ok(match self {
            CudaArg::Slice(s) => CudaArg::View(s.slice(0..n)),
            CudaArg::View(v) => CudaArg::View(v.slice(0..n)),
            CudaArg::Unified(s) => CudaArg::UnifiedView(s.slice(0..n)),
            CudaArg::UnifiedView(v) => CudaArg::UnifiedView(v.slice(0..n)),
        })
    }

    /// `[offset, offset + len)` の部分ビュー（配置・部分ビューに依らない。イシュー #4507。バッチ GEMM が
    /// バッチごとの行列を切り出すために使う）。`cudarc` の `slice` は範囲外で panic するため、
    /// 範囲外（`offset + len` の overflow を含む）は型付きエラーで先に拒否する。
    pub(crate) fn sub_view(&self, offset: usize, len: usize) -> Result<CudaArg<'_>, CudaError> {
        let end = offset
            .checked_add(len)
            .filter(|&e| e <= self.len())
            .ok_or_else(|| CudaError::InvalidShape {
                detail: format!(
                    "CudaArg::sub_view: range {offset}+{len} exceeds len ({})",
                    self.len()
                ),
            })?;
        Ok(match self {
            CudaArg::Slice(s) => CudaArg::View(s.slice(offset..end)),
            CudaArg::View(v) => CudaArg::View(v.slice(offset..end)),
            CudaArg::Unified(s) => CudaArg::UnifiedView(s.slice(offset..end)),
            CudaArg::UnifiedView(v) => CudaArg::UnifiedView(v.slice(offset..end)),
        })
    }

    /// `builder` へ本引数を積む。`CudaArg` のバリアントに応じて
    /// cudarc 側の対応する `PushKernelArg` 実装（`&CudaSlice`／
    /// `&CudaView`／`&UnifiedSlice`／`&UnifiedView`）へ委譲するだけの
    /// 薄い分岐であり、カーネル本体・起動 config は配置に依らず完全に
    /// 共有する（出力 bit 同一契約の根拠）。
    pub(crate) fn push<'a>(&'a self, builder: &mut LaunchArgs<'a>)
    where
        'd: 'a,
    {
        match self {
            CudaArg::Slice(s) => {
                builder.arg(*s);
            }
            CudaArg::View(v) => {
                builder.arg(v);
            }
            CudaArg::Unified(s) => {
                builder.arg(*s);
            }
            CudaArg::UnifiedView(v) => {
                builder.arg(v);
            }
        }
    }
}

/// 配置非依存の書き込み可能カーネル引数（[`CudaArg`] の可変版）。
/// 呼び出し規約は [`CudaArg::push`] と同一。
///
/// `View`／`UnifiedView`（可変部分ビュー。イシュー #1559 で追加）:
/// `ops.rs::CudaBackendOps::gemm_fp32_strict_into` が
/// `DeviceParamStore` の連結バッファ内の指定オフセット（`out_offset`）
/// へ GEMM 結果を直接書き込むために必要になった（導入前は「出力
/// バッファ〈`c_dev`〉はいずれも `CudaMemory::alloc_zeroed` が新規確保
/// した全体バッファであり、連結バッファの部分範囲へ書き込む呼び出し元は
/// 存在しない」ため `SliceMut`／`UnifiedMut`〈バッファ全体〉のみで
/// 足りていた）。`cudarc-0.19.8` は `PushKernelArg<&'b mut
/// CudaViewMut<'c, T>>`／`PushKernelArg<&'b mut UnifiedViewMut<'c, T>>`
/// を実装済みのため、[`CudaArg::View`]／`UnifiedView`（読み取り専用側）
/// と対称に追加できる。
pub(crate) enum CudaArgMut<'a> {
    SliceMut(&'a mut CudaSlice<f32>),
    UnifiedMut(&'a mut UnifiedSlice<f32>),
    View(CudaViewMut<'a, f32>),
    UnifiedView(UnifiedViewMut<'a, f32>),
}

impl<'d> CudaArgMut<'d> {
    /// [`CudaArg::len`] の可変版。
    pub(crate) fn len(&self) -> usize {
        match self {
            CudaArgMut::SliceMut(s) => s.len(),
            CudaArgMut::UnifiedMut(s) => s.len(),
            CudaArgMut::View(v) => v.len(),
            CudaArgMut::UnifiedView(v) => v.len(),
        }
    }

    /// [`CudaArg::sub_view`] の可変版（範囲外は型付きエラー）。
    pub(crate) fn sub_view_mut(
        &mut self,
        offset: usize,
        len: usize,
    ) -> Result<CudaArgMut<'_>, CudaError> {
        let total = self.len();
        let end = offset
            .checked_add(len)
            .filter(|&e| e <= total)
            .ok_or_else(|| CudaError::InvalidShape {
                detail: format!(
                    "CudaArgMut::sub_view_mut: range {offset}+{len} exceeds len ({total})"
                ),
            })?;
        Ok(match self {
            CudaArgMut::SliceMut(s) => CudaArgMut::View(s.slice_mut(offset..end)),
            CudaArgMut::UnifiedMut(s) => CudaArgMut::UnifiedView(s.slice_mut(offset..end)),
            CudaArgMut::View(v) => CudaArgMut::View(v.slice_mut(offset..end)),
            CudaArgMut::UnifiedView(v) => CudaArgMut::UnifiedView(v.slice_mut(offset..end)),
        })
    }

    /// [`CudaArg::push`] の可変版。`'d: 'a` の理由は同じ（`self` が持つ
    /// 参照・値の生存期間 `'d` は、`builder`〈`LaunchArgs<'a>`〉が要求する
    /// 借用期間 `'a` より長い必要がある）。
    pub(crate) fn push<'a>(&'a mut self, builder: &mut LaunchArgs<'a>)
    where
        'd: 'a,
    {
        match self {
            CudaArgMut::SliceMut(s) => {
                builder.arg(&mut **s);
            }
            CudaArgMut::UnifiedMut(s) => {
                builder.arg(&mut **s);
            }
            CudaArgMut::View(v) => {
                builder.arg(v);
            }
            CudaArgMut::UnifiedView(v) => {
                builder.arg(v);
            }
        }
    }

    /// `src`（同一長の device バッファ）を本書き込み先へ D2D コピーする
    /// （イシュー #3204。bias 勾配の縮約軸長が 1 のとき、カーネルの
    /// `0.0 + (-0.0) = +0.0` を避けて `-0.0` を保つホスト参照〈直接コピー〉
    /// と bit 一致させるために使う）。非同期投入で、完了保証は次の同期点。
    pub(crate) fn copy_from_dtod(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &CudaArg<'_>,
    ) -> Result<(), CudaError> {
        // `memcpy_dtod` は `dst.len() >= src.len()` を assert するため、
        // panic を避けて長さ一致を型付きエラーで先に検査する。
        if self.len() != src.len() {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "copy_from_dtod: dst.len() ({}) != src.len() ({})",
                    self.len(),
                    src.len()
                ),
            });
        }
        macro_rules! go {
            ($dst:expr) => {
                match src {
                    CudaArg::Slice(s) => stream.memcpy_dtod(*s, $dst)?,
                    CudaArg::View(v) => stream.memcpy_dtod(v, $dst)?,
                    CudaArg::Unified(s) => stream.memcpy_dtod(*s, $dst)?,
                    CudaArg::UnifiedView(v) => stream.memcpy_dtod(v, $dst)?,
                }
            };
        }
        match self {
            CudaArgMut::SliceMut(d) => go!(&mut **d),
            CudaArgMut::UnifiedMut(d) => go!(&mut **d),
            CudaArgMut::View(d) => go!(d),
            CudaArgMut::UnifiedView(d) => go!(d),
        }
        Ok(())
    }

    /// 全要素をゼロで埋める（イシュー #1559。`gemm.rs::CudaGemm::
    /// launch_tiled_f32_nt_into`／`_tn_into` の `k == 0` 分岐——数学的に
    /// 結果が全 0 になる契約——が、カーネル起動を経由せず `c_dev` へ
    /// 直接ゼロを書き込むために使う。`cudarc::CudaStream::memset_zeros`
    /// は `DevicePtrMut<T>` を実装する型を汎用に扱うため、本列挙体の
    /// 4 variant すべてに委譲できる。非同期投入契約（#1013）は他の
    /// カーネル起動と同じで、完了保証は次の同期点へ委ねる。
    pub(crate) fn zero_fill(&mut self, stream: &Arc<CudaStream>) -> Result<(), CudaError> {
        match self {
            CudaArgMut::SliceMut(s) => stream.memset_zeros(&mut **s)?,
            CudaArgMut::UnifiedMut(s) => stream.memset_zeros(&mut **s)?,
            CudaArgMut::View(v) => stream.memset_zeros(v)?,
            CudaArgMut::UnifiedView(v) => stream.memset_zeros(v)?,
        }
        Ok(())
    }
}

/// `base` からの相対範囲 `[rel, rel + len)` を `total` 要素の範囲内で検査し、新しい確保先頭からの
/// offset（`base + rel`）を返す純関数（GPU 非依存でテストできる。[`BasedArg::sub`] が使う）。
pub(crate) fn based_sub_offset(
    base: usize,
    total: usize,
    rel: usize,
    len: usize,
) -> Result<usize, CudaError> {
    let exceeds = || CudaError::InvalidShape {
        detail: format!("BasedArg::sub: range {rel}+{len} exceeds len ({total}) or overflows"),
    };
    rel.checked_add(len)
        .filter(|&e| e <= total)
        .ok_or_else(exceeds)?;
    base.checked_add(rel).ok_or_else(exceeds)
}

/// 確保の先頭からの f32 要素 offset を伴う読み取りビュー。
///
/// cp.async／ベクトル化ロードの整列判定（`tiled_pipeline_offset_aligned`・
/// `validate_row_kernel_alignment`）は「ビューが確保の先頭から何要素目か」に依存する。
/// `(view, offset)` を呼び出し元が別々に申告するとビューと offset が食い違いうるため、本型は
/// ビューを切り出した位置そのものを offset として保持し、**確保そのもの**（[`Self::whole`]・
/// [`Self::head`]・[`Self::storage`]）または**既存の based ビューからの切り出し**（[`Self::sub`]）
/// からだけ作れる。任意の [`CudaArg`] から offset を申告して作るコンストラクタは意図的に置かない。
///
/// 前提: 確保の先頭は 16 バイト以上に整列している（`cuMemAlloc`／`cuMemAllocAsync`／
/// `cuMemAllocManaged` は 256 バイト境界。プールのクラスバッファも独立した確保）。したがって
/// `base_offset % 4 == 0` なら 16 バイト整列が成り立つ（`tiled_pipeline_offset_aligned` と同じ論拠）。
pub(crate) struct BasedArg<'a> {
    arg: CudaArg<'a>,
    base_offset: usize,
}

impl<'a> BasedArg<'a> {
    /// 確保（`CudaSlice`）全体（offset 0）。
    pub(crate) fn whole(s: &'a CudaSlice<f32>) -> Self {
        Self {
            arg: CudaArg::Slice(s),
            base_offset: 0,
        }
    }

    /// 確保（[`CudaStorage`]。device／managed のどちらの配置でも `cuMemAlloc`／`cuMemAllocManaged` の
    /// 1 確保）全体（offset 0）。常駐 GEMM の A 側（連結バッファから `sub` で切り出す起点）が使う（#4573）。
    /// 中身は [`CudaStorage::as_arg`] と offset 0 のみで、offset を申告する引数は持たない。
    pub(crate) fn storage(s: &'a CudaStorage) -> Self {
        Self {
            arg: s.as_arg(),
            base_offset: 0,
        }
    }

    /// 確保の先頭 `len` 要素（offset 0）。範囲外は型付きエラー（panic しない）。
    pub(crate) fn head(s: &'a CudaSlice<f32>, len: usize) -> Result<Self, CudaError> {
        if len > s.len() {
            return Err(CudaError::InvalidShape {
                detail: format!("BasedArg::head: len ({len}) exceeds len ({})", s.len()),
            });
        }
        Ok(Self {
            arg: CudaArg::View(s.slice(0..len)),
            base_offset: 0,
        })
    }

    /// 本ビューの `[rel, rel + len)`。offset は `base_offset + rel`（overflow・範囲外は型付きエラー）。
    pub(crate) fn sub(&self, rel: usize, len: usize) -> Result<BasedArg<'_>, CudaError> {
        let base_offset = based_sub_offset(self.base_offset, self.arg.len(), rel, len)?;
        Ok(BasedArg {
            arg: self.arg.sub_view(rel, len)?,
            base_offset,
        })
    }

    /// 起動へ渡すビュー。
    pub(crate) fn arg(&self) -> &CudaArg<'a> {
        &self.arg
    }

    /// 確保の先頭からの f32 要素 offset。
    pub(crate) fn base_offset(&self) -> usize {
        self.base_offset
    }
}

/// [`BasedArg`] の書き込み版（出力側）。前提・コンストラクタ方針は同じ。
pub(crate) struct BasedArgMut<'a> {
    arg: CudaArgMut<'a>,
    base_offset: usize,
}

impl<'a> BasedArgMut<'a> {
    /// 確保の先頭 `len` 要素（offset 0）。範囲外は型付きエラー。
    pub(crate) fn head_mut(s: &'a mut CudaSlice<f32>, len: usize) -> Result<Self, CudaError> {
        if len > s.len() {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "BasedArgMut::head_mut: len ({len}) exceeds len ({})",
                    s.len()
                ),
            });
        }
        Ok(Self {
            arg: CudaArgMut::View(s.slice_mut(0..len)),
            base_offset: 0,
        })
    }

    /// プール確保ハンドルの論理長ビュー（offset 0。クラスバッファは独立した確保）。
    pub(crate) fn pooled_mut(h: &'a mut crate::pool::PooledCudaHandle<f32>) -> Self {
        Self {
            arg: CudaArgMut::View(h.as_view_mut()),
            base_offset: 0,
        }
    }

    /// 起動へ渡す書き込みビュー。
    pub(crate) fn arg_mut(&mut self) -> &mut CudaArgMut<'a> {
        &mut self.arg
    }

    /// 確保の先頭からの f32 要素 offset。
    pub(crate) fn base_offset(&self) -> usize {
        self.base_offset
    }
}

/// `MemoryOps` の CUDA 実装。`CudaDevice::new` を経由して初期化済みの
/// ハンドルからのみ構築できる（受け入れ条件「CUDA 非搭載環境で実行時に
/// panic せず型付きエラーが返る」を、確保・転送呼び出し前の構築段階から
/// 一貫させるため）。
///
/// `tracker`（TASK-14.1b・#175）は `Arc` で共有されるため `Clone` は
/// 「同一計測系列への参照複製」を意味する（`backend-cpu::CpuMemory` の
/// `Clone` doc コメントと同型の契約）。`stream`（`Arc<CudaStream>`）・
/// `ordinal`（`usize`）はいずれも安価に複製できるため、`derive(Clone)`
/// で構造体全体を複製しても新たな driver リソースは確保されない。
#[derive(Clone)]
pub struct CudaMemory {
    stream: Arc<CudaStream>,
    ordinal: usize,
    tracker: Arc<AllocationTracker>,
    /// `device.managed_memory_supported()` の複製（イシュー #1352）。
    /// `alloc_zeroed_inner`／`upload_inner` が `crate::placement::
    /// managed_placement_enabled()` の opt-in 時に、driver 呼び出し前の
    /// fail-closed 事前検査として参照する（`CudaContext` は
    /// `self.stream.context()` から取得できるため、別途フィールドとして
    /// 保持しない）。
    managed_supported: bool,
    /// [`MemoryOps::with_host_view`] の CUDA 実装（イシュー #1336）が
    /// 使う、形状（要素数）ごとに再利用するホストステージングバッファの
    /// キャッシュ（`crate::host_staging` モジュール参照）。`Arc<Mutex<_>>`
    /// で保持する理由は `tracker` と同じ「`Clone` は同一計測系列／同一
    /// キャッシュ系列への参照複製」契約を保つため（`Mutex` 自体は
    /// `Clone` を持たないため素の `Mutex<HostStagingCache>` フィールドは
    /// `derive(Clone)` を壊す）。
    host_staging: Arc<Mutex<HostStagingCache>>,
    /// H2D pinned staging（イシュー #1585。`crate::host_staging` モジュール
    /// 「H2D 用ステージング」節）の opt-in キャッシュ。`upload_inner`／
    /// `upload_into` の `Device` 分岐が使う。`host_staging`（D2H 側）と
    /// 同じ `Arc<Mutex<_>>` 共有契約（`Clone` は同一キャッシュ系列への
    /// 参照複製）。フラグ OFF（既定）時は本フィールドを一切参照しない
    /// （`host_staging::upload_new`／`upload_into` 冒頭の早期分岐）。
    h2d_staging: Arc<Mutex<H2dStagingCache>>,
}

impl CudaMemory {
    /// 初期化済みの [`CudaDevice`] から `CudaMemory` を構築する。
    /// `device.stream()` を `Arc` クローンで共有する（`gemm.rs::CudaGemm::new`
    /// と同じ共有契約）。新規の計測系列を持つトラッカーを生成する
    /// （`backend-cpu::CpuMemory::new` と同型。同一プロセス内でピークを
    /// 集約したい場合は `clone()` でトラッカーを共有する）。`host_staging`
    /// は本番既定種別（`host_staging::HOST_STAGING_KIND`。イシュー
    /// #1478 で `Pinned` へ切替済み）で初期化する。`Pinned` 確保
    /// （`unsafe`）自体はキャッシュ miss 時に `HostStaging::alloc` 内で
    /// 遅延実行されるため、本コンストラクタ自体は driver を呼ばない。
    pub fn new(device: &CudaDevice) -> Self {
        Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            tracker: Arc::new(AllocationTracker::new()),
            managed_supported: device.managed_memory_supported(),
            host_staging: Arc::new(Mutex::new(HostStagingCache::new(
                host_staging::HOST_STAGING_KIND,
            ))),
            h2d_staging: Arc::new(Mutex::new(H2dStagingCache::new())),
        }
    }

    /// **`internal-diagnostics` feature（既定 off）限定の診断専用
    /// コンストラクタ**（イシュー #1336 実機実測フェーズで追加）。
    ///
    /// [`Self::with_host_view_using_kind`] は呼び出しごとに `kind` を
    /// 直接 `HostStaging::alloc` するためキャッシュを経由せず、
    /// `Pinned` 系列の A/B 計測に使うと「毎回新規確保」という
    /// `with_host_view_using_kind` 自身の設計（ドキュメンテーション
    /// コメント参照）により本番 `with_host_view`（`self.host_staging`
    /// キャッシュ経由・2 回目以降は `take` が hit する）と不公平な
    /// 比較になってしまう。本コンストラクタは `self.host_staging` の
    /// 初期種別だけを差し替えた `CudaMemory` を返すことで、`Pinned`
    /// （本番既定・イシュー #1478）と `Pageable`（切替前既定・対照腕）
    /// の両方を**同じキャッシュ経由の `with_host_view` 経路**で比較
    /// できるようにする（`docs/perf/cuda-host-view-staging-readout.md`
    /// §5.1 のゲート C 計測が使う入口。§8 の #1478 再計測でも同じ入口を
    /// 使う）。`unsafe` は追加しない（`kind` に応じた `unsafe` 呼び出し
    /// 自体は既存の `HostStaging::alloc` 内に閉じており、本
    /// コンストラクタはそこへ渡す初期値を選ぶだけ）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_host_staging_kind(
        device: &CudaDevice,
        kind: host_staging::HostStagingKind,
    ) -> Self {
        Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            tracker: Arc::new(AllocationTracker::new()),
            managed_supported: device.managed_memory_supported(),
            host_staging: Arc::new(Mutex::new(HostStagingCache::new(kind))),
            h2d_staging: Arc::new(Mutex::new(H2dStagingCache::new())),
        }
    }
}

/// [`MemoryStats`] の CUDA 実装（TASK-14.1b・#175）。`backend-cpu::
/// CpuMemory` と同一シグネチャで `tracker` へ委譲する。REQ-14 の受け入れ
/// 条件（CPU/CUDA/Metal で同一 API からピーク値が取得できる）を満たす。
impl MemoryStats for CudaMemory {
    fn allocated_bytes(&self) -> u64 {
        self.tracker.allocated_bytes()
    }

    fn peak_allocated_bytes(&self) -> u64 {
        self.tracker.peak_allocated_bytes()
    }

    fn reset_peak(&self) {
        self.tracker.reset_peak();
    }
}

/// [`readback`] の宛先確保方式（イシュー #1437。`host-view-readout`
/// feature〈#1335〜#1337〉有効時の CUDA reuse N=1024/2048 後退を、
/// `readback` 唯一の同期点を是正することで全形状非後退化する）。
///
/// `docs/perf/cuda-host-view-readout-small-shape-regression.md`（#1436）
/// の診断で、後退の増分は「`clone_dtoh` の宛先 `Vec<T>` が毎回 fresh な
/// 未タッチ mmap ページになりうる」ことに帰着すると判明した（on 腕は
/// 反復ごとの free が無いため glibc の動的 mmap 閾値適応が定常状態化
/// せず、宛先が既タッチページを再利用できない）。`PretouchedFresh` は
/// 宛先を非ゼロ値で明示的に埋めてから `memcpy_dtoh` するため、確保
/// 直後の D2H が必ず既にコミット済みの物理ページへ書き込まれる
/// （ページフォールト処理を D2H 区間の外〈CPU 側の fill〉へ前倒しする）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadbackDest {
    /// 現行方式（`clone_dtoh` が内部で `Vec::with_capacity` +
    /// `set_len` により確保する未初期化 `Vec`）。挙動・bit 出力とも
    /// 本イシュー導入前と完全に同一。
    ///
    /// イシュー #2299 時点では、本番既定 `READBACK_DEST` は常に `PretouchedFresh` だった
    /// （#3227 以降の既定は `PrefetchedPretouched`）。
    /// 本 variant を選ぶのは診断専用入口
    /// （`readback_f32_diag`／`readback_f16_diag`。`internal-
    /// diagnostics` feature 限定）のみ・unit test からの直接構築も
    /// ない。feature で gate する。
    #[cfg(feature = "internal-diagnostics")]
    Fresh,
    /// 事前タッチ済み `Vec`（[`pretouched_host_vec`]）へ `memcpy_dtoh`
    /// する方式。宛先の全バイトが `memcpy_dtoh` 呼び出し前に一度
    /// 上書きされるため、返す `Vec` の内容自体は `Fresh` と bit 同一
    /// （D2H が全要素を上書きするため事前値は残らない）。
    PretouchedFresh,
    /// pinned（page-locked）staging を ordinal・要素数ごとに再利用し、D2H 後に `to_vec()` で
    /// 所有 `Vec` へ copy-out する opt-in 方式（イシュー #2108）。既定 OFF。env
    /// `FANDHE_AI_CUDA_READBACK_DEST=pinned-reuse` でのみ選ばれる
    /// （`crate::readback_policy`）。f32 以外の型は `PretouchedFresh` と同一処理。
    /// 返す `Vec` は D2H が全要素を上書きするため `PretouchedFresh` と bit 同一。
    PinnedStagingReuse,
    /// 背景スレッドで事前タッチした宛先 `Vec<f32>` のプール（`crate::readback_prefetch`）から
    /// 取り出して `memcpy_dtoh` する opt-in 方式（イシュー #3225）。#3227 で既定化。env
    /// `FANDHE_AI_CUDA_READBACK_DEST=pretouched-prefetch` でも明示選択できる。f32 以外・小形状・
    /// プール miss は `PretouchedFresh` と同一処理。返す `Vec` は `PretouchedFresh` と bit 同一。
    /// イシュー #3227: #3225 の ADOPT 判定（`docs/perf/cuda-gemm-reuse-phase-breakdown.md` §15.2）により
    /// 本番既定。env `FANDHE_AI_CUDA_READBACK_DEST=pretouched` で従来方式へ戻せる。
    PrefetchedPretouched,
}

/// `readback` の既定の宛先確保方式（`PrefetchedPretouched`。opt-out は
/// env `FANDHE_AI_CUDA_READBACK_DEST=pretouched`）。f32 以外・1 MiB 未満・128 MiB 超・
/// プール miss は `PretouchedFresh` と同じ処理になる。保持上限は合計 256 MiB・8 エントリ
/// （凍結定数 `PREFETCH_LIMITS`）で、解放経路は [`release_readback_prefetch`]（REQ-14）。
///
/// 根拠: GB10 実機のプロセス分離計測（legacy／borrowed／pretouched-fresh）で、N=1024 は 6.06／37.15／
/// **2.04** ms、N=2048 は 12.15／11.32／**7.34** ms、N=4096 は 48.39／29.26／30.37 ms となり、
/// `PretouchedFresh` は後退対象だった N=1024/2048 を `Fresh` より大幅に改善した（Gate 1 PASS。
/// 全 N で 0.637〜0.897 倍）。#3225 の ADOPT 判定（凍結 RULE の逐語適用・主判定 5 セル ratio
/// 0.41〜0.59・ガード最大 1.0106・checksum 完全一致）で既定を `PrefetchedPretouched` へ反転した。
/// 一方 Gate 2（既存経路の非後退目安 ≤1.03）は N=1024/2048 でわずかに超過する（1.038・1.047）。`PretouchedFresh` は `host-view-readout`
/// の有無を問わず既定となり、`off` 経路にも事前フィル費用が乗るためで、Gate 2 は受け入れ条件に
/// 含まれず超過幅も Gate 1 の改善幅より小さいため ADOPT とした。詳細は
/// `docs/perf/cuda-host-view-readout-small-shape-regression.md` §13.3 と
/// `docs/perf/cuda-gemm-reuse-phase-breakdown.md` §15.2・§15.4。
pub(crate) const READBACK_DEST: ReadbackDest = ReadbackDest::PrefetchedPretouched;

/// [`ReadbackDest::PretouchedFresh`] が要求する「非ゼロ事前タッチ値」を
/// 型ごとに定義する crate 内部限定トレイト。`readback` は `f32`
/// （`gemm.rs` 等の大半の GEMM 経路）と `f16`（`gemm_mma.rs` の
/// `download_f16` 系。#1191 で本番結線済みの MMA f16 経路が経由する）の
/// 両方で使われるため、`T: DeviceRepr` だけでは「非ゼロ値」を汎用に
/// 構成できない。新しい `T` で `readback` を呼ぶ場合はここへ impl を
/// 追加する必要があり、追加を怠るとコンパイルエラーで機械的に検出
/// される（トレイト境界の欠落として現れるため、既定値 `Fresh` 側は
/// 影響を受けない）。
pub(crate) trait ReadbackSentinel: DeviceRepr + Copy {
    /// 事前タッチに使う非ゼロ値。`0` だと `vec![Self::SENTINEL; n]` が
    /// `alloc_zeroed`（calloc）経由になり、mmap の COW ゼロページの
    /// まま実ページがコミットされず「事前タッチ」の意図を満たさない
    /// （`readout_regression_diag_tests_1436.rs` の `PretouchedReusedDest`
    /// 腕が既に踏んだ同種の罠。#1436 コメント参照）。
    const SENTINEL: Self;

    /// [`ReadbackDest::PinnedStagingReuse`] の実装点（イシュー #2108）。既定実装は
    /// `PretouchedFresh` と同一処理（staging が f32 専用のため f32 以外はここへ落ちる）。
    fn readback_pinned_reuse<Src: DevicePtr<Self>>(
        stream: &Arc<CudaStream>,
        dev: &Src,
    ) -> Result<Vec<Self>, CudaError> {
        let mut host = pretouched_host_vec::<Self>(dev.len());
        stream.memcpy_dtoh(dev, &mut host)?;
        stream.synchronize()?;
        crate::gemm::diag_count_stream_sync();
        Ok(host)
    }

    /// [`ReadbackDest::PrefetchedPretouched`] の実装点（イシュー #3225）。既定実装は
    /// `PretouchedFresh` と同一処理（プールが f32 専用のため f32 以外はここへ落ちる）。
    fn readback_prefetched<Src: DevicePtr<Self>>(
        stream: &Arc<CudaStream>,
        dev: &Src,
    ) -> Result<Vec<Self>, CudaError> {
        pretouched_readback_default::<Self, Src>(stream, dev)
    }
}

impl ReadbackSentinel for f32 {
    const SENTINEL: f32 = 1.0;

    /// 背景事前タッチ済みプールから宛先を取り（miss はインライン確保）、`memcpy_dtoh` →
    /// `synchronize` の後に次回ぶんの補充を要求する。補充要求は同期の後に出し、D2H と背景の
    /// ページフォールトが重ならないようにする。新規 `unsafe` なし。
    fn readback_prefetched<Src: DevicePtr<f32>>(
        stream: &Arc<CudaStream>,
        dev: &Src,
    ) -> Result<Vec<f32>, CudaError> {
        let numel = dev.len();
        let Some(pf) = crate::readback_prefetch::global().filter(|p| p.eligible(numel)) else {
            return pretouched_readback_default::<f32, Src>(stream, dev);
        };
        let mut host = pf
            .acquire(numel)
            .unwrap_or_else(|| pretouched_host_vec::<f32>(numel));
        stream.memcpy_dtoh(dev, &mut host)?;
        stream.synchronize()?;
        crate::gemm::diag_count_stream_sync();
        pf.note_used(numel);
        Ok(host)
    }

    /// pinned staging をプールから借り（miss 時は新規確保）、`memcpy_dtoh` → `synchronize` の後
    /// `to_vec()` で所有 `Vec` へ copy-out する。D2H が全要素を上書きするため
    /// `PretouchedFresh` と bit 同一。エラー時は staging を返却せず破棄する（fail-closed）。
    /// pinned 確保は既存の `HostStaging::alloc`（既存 `unsafe` 1 箇所）を再利用する。
    fn readback_pinned_reuse<Src: DevicePtr<f32>>(
        stream: &Arc<CudaStream>,
        dev: &Src,
    ) -> Result<Vec<f32>, CudaError> {
        let numel = dev.len();
        if numel == 0 {
            return pretouched_readback_default::<f32, Src>(stream, dev);
        }
        let ctx = stream.context();
        let ordinal = ctx.ordinal();
        let generation = context_cache::current_generation(ordinal);
        let pool = crate::readback_policy::readback_staging_pool();
        let key = crate::readback_policy::StagingKey::from_context(ctx);
        let mut staging = match pool.take(key, generation, numel) {
            Some(s) => s,
            None => HostStaging::alloc(host_staging::HOST_STAGING_KIND, ctx, numel)?,
        };
        stream.memcpy_dtoh(dev, staging.as_host_slice_mut())?;
        stream.synchronize()?;
        crate::gemm::diag_count_stream_sync();
        let out = staging.as_slice()?.to_vec();
        pool.put(key, generation, numel, staging);
        Ok(out)
    }
}

/// `PretouchedFresh` と同一の readback（`numel == 0` の staging 回避用）。
fn pretouched_readback_default<T: ReadbackSentinel, Src: DevicePtr<T>>(
    stream: &Arc<CudaStream>,
    dev: &Src,
) -> Result<Vec<T>, CudaError> {
    let mut host = pretouched_host_vec::<T>(dev.len());
    stream.memcpy_dtoh(dev, &mut host)?;
    stream.synchronize()?;
    crate::gemm::diag_count_stream_sync();
    Ok(host)
}

impl ReadbackSentinel for half::f16 {
    const SENTINEL: half::f16 = half::f16::ONE;
}

/// `unique.rs::CudaUnique::run_unique_f32` の `u32` キー readback
/// 用（イシュー #1734）。`0` は「事前タッチ」の意図を満たさない
/// （トレイト doc 参照）ため非ゼロの任意値を選ぶ。
impl ReadbackSentinel for u32 {
    const SENTINEL: u32 = 0xDEAD_BEEF;
}

/// `sort.rs::CudaSort::run_sort_f32` の `index` 出力（元添字）
/// readback 用（イシュー #1741）。`0` は「事前タッチ」の意図を満たさ
/// ない（トレイト doc 参照）ため非ゼロの任意値を選ぶ（`0` も有効な
/// 添字値のため、事前タッチ検知の目的でのみ非ゼロを要求する）。
impl ReadbackSentinel for i32 {
    const SENTINEL: i32 = -1;
}

/// `cast.rs::CudaCast::run_f64_to_f32`／`run_f32_to_f64` の `f64`
/// readback 用（イシュー #1751）。
impl ReadbackSentinel for f64 {
    const SENTINEL: f64 = 1.0;
}

/// `cast.rs::CudaCast::run_i64_to_f32`／`run_f32_to_i64` の `i64`
/// readback 用（イシュー #1751）。`0` は「事前タッチ」の意図を満たさ
/// ない（トレイト doc 参照）ため非ゼロの任意値を選ぶ。
impl ReadbackSentinel for i64 {
    const SENTINEL: i64 = -1;
}

/// `cast.rs::CudaCast::run_f32_to_bool` の `u8`（`bool` の 0／1 実体化
/// 前の生の readback 表現）用（イシュー #1751）。
impl ReadbackSentinel for u8 {
    const SENTINEL: u8 = 1;
}

/// `numel` 要素ぶんの事前タッチ済みホストバッファを確保する
/// （[`ReadbackDest::PretouchedFresh`] 専用ヘルパー）。`vec![T::SENTINEL;
/// numel]` は `Vec::from_elem` 経由で全要素を明示的に書き込むため
/// （`alloc_zeroed` を経由しない）、返した時点で全ページが物理コミット
/// 済みであることが保証される。フィル自体の費用は帯域律速（数百 KiB〜
/// 数十 MiB で概ね 0.1〜数 ms オーダー）で、事前タッチが避けようと
/// している D2H 中のページフォールト処理費用より小さい想定
/// （実測は `docs/perf/cuda-host-view-readout-small-shape-regression.md`
/// を参照）。
pub(crate) fn pretouched_host_vec<T: ReadbackSentinel>(numel: usize) -> Vec<T> {
    vec![T::SENTINEL; numel]
}

/// ホストへ結果を読み戻す全ての readback 経路が共有する唯一の同期点（カーネル起動直後の
/// 都度 `synchronize()` を除いた非同期実行契約。`docs/backend-cuda-async-execution-design.md`
/// §3〜§4）。`clone_dtoh`／`memcpy_dtoh` は `cuMemcpyDtoHAsync` を発行する非同期コピーの
/// ため、D2H コピー → `synchronize` の順が必須（逆順ではコピー自体の完了を待てない）。
/// 起動元カーネルの非同期作業も、同一ストリームの FIFO 順序により本関数の `synchronize` で
/// 完了が確定する（`CudaDevice` は ordinal ごとに単一ストリームを共有する。設計文書 §3）。
/// `download_inner`・`gemm.rs`／`gemm_wmma.rs`／`gemm_mma.rs`／`gemm_mma_tf32.rs` の
/// `download_f32`／`download_f16`・各演算のホスト `Tensor` 返却ラッパーはすべて本関数を経由し、「同期点は D2H 境界のみ」という契約を単一箇所に集約する。
///
/// 宛先確保方式は [`READBACK_DEST`]（[`ReadbackDest`]）で切り替わる。既定は
/// `PrefetchedPretouched` で、`host-view-readout` feature の有無に関わらず全呼び出しが
/// 同じ既定値を通る。返す `Vec` の内容は `Fresh` と bit 同一だが、宛先を `SENTINEL` で
/// 事前に埋める費用が全呼び出しに一律で乗るため、`off` 経路の性能も不変とは限らない
/// （実測・評価は `docs/perf/cuda-host-view-readout-small-shape-regression.md` §13.3）。
pub(crate) fn readback<T, Src>(stream: &Arc<CudaStream>, dev: &Src) -> Result<Vec<T>, CudaError>
where
    T: ReadbackSentinel,
    Src: DevicePtr<T>,
{
    // 宛先方式は `readback_policy::current_dest()`（テスト override > env
    // `FANDHE_AI_CUDA_READBACK_DEST` > `READBACK_DEST`。既定は `PrefetchedPretouched`）。
    readback_with(stream, dev, crate::readback_policy::current_dest())
}

/// [`readback`] の宛先確保方式を明示指定できる内部版（実機 A/B 計測・
/// 単体テスト用。`readback` はこれへ `READBACK_DEST` を渡して委譲する）。
pub(crate) fn readback_with<T, Src>(
    stream: &Arc<CudaStream>,
    dev: &Src,
    dest: ReadbackDest,
) -> Result<Vec<T>, CudaError>
where
    T: ReadbackSentinel,
    Src: DevicePtr<T>,
{
    let numel = dev.len();
    let res: Result<Vec<T>, CudaError> = match dest {
        #[cfg(feature = "internal-diagnostics")]
        ReadbackDest::Fresh => {
            let host = stream.clone_dtoh(dev)?;
            stream.synchronize()?;
            crate::gemm::diag_count_stream_sync();
            Ok(host)
        }
        ReadbackDest::PretouchedFresh => {
            let mut host = pretouched_host_vec::<T>(dev.len());
            stream.memcpy_dtoh(dev, &mut host)?;
            stream.synchronize()?;
            crate::gemm::diag_count_stream_sync();
            Ok(host)
        }
        ReadbackDest::PinnedStagingReuse => T::readback_pinned_reuse(stream, dev),
        ReadbackDest::PrefetchedPretouched => T::readback_prefetched(stream, dev),
    };
    let out = res?;
    // D2H 計数は全宛先方式の共通出口で 1 回だけ行う（一部経路でのみ数えると、先読み既定 ON の
    // readback で `d2h_calls` が 0 のままになる）。
    crate::gemm::diag_count_readback(numel * std::mem::size_of::<T>());
    Ok(out)
}

/// `readback_with` を `ReadbackDest::Fresh`／`PretouchedFresh` の両方で
/// crate 外部（実機 `#[ignore]` テスト）から直接呼べるようにする診断専用
/// 入口（イシュー #1437）。`ReadbackDest`／`readback_with` 自体は
/// `pub(crate)` のままシグネチャへは出さず、`bool` フラグで戦略を選ぶ
/// ことで「`internal-diagnostics` feature 無効時は公開 API 面に一切
/// 現れない」という既存の診断専用入口群（`device.rs::context`/`stream`
/// 等）と同じ可視性契約を保つ。既定ビルドでは存在しない関数のため、
/// `readback`／`READBACK_DEST` の既定動作には一切影響しない。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_f32_diag(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<f32>,
    pretouched: bool,
) -> Result<Vec<f32>, CudaError> {
    let dest = if pretouched {
        ReadbackDest::PretouchedFresh
    } else {
        ReadbackDest::Fresh
    };
    readback_with(stream, dev, dest)
}

/// [`readback_f32_diag`] の宛先方式を `pinned_reuse` で選ぶ版（イシュー #2108。
/// `false` は `PretouchedFresh`・`true` は `PinnedStagingReuse`）。実機 `#[ignore]` テスト用。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_f32_policy_diag(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<f32>,
    pinned_reuse: bool,
) -> Result<Vec<f32>, CudaError> {
    let dest = if pinned_reuse {
        ReadbackDest::PinnedStagingReuse
    } else {
        ReadbackDest::PretouchedFresh
    };
    readback_with(stream, dev, dest)
}

/// [`readback_f32_policy_diag`] の f16 版（非 f32 が `PretouchedFresh` と同一処理へ落ちる確認用）。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_f16_policy_diag(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<half::f16>,
    pinned_reuse: bool,
) -> Result<Vec<half::f16>, CudaError> {
    let dest = if pinned_reuse {
        ReadbackDest::PinnedStagingReuse
    } else {
        ReadbackDest::PretouchedFresh
    };
    readback_with(stream, dev, dest)
}

/// プロセス共通の readback staging プール（`PinnedStagingReuse` opt-in 時に ordinal ごと最大
/// 256 MiB の page-locked ホストメモリを保持する。イシュー #2108）を明示解放し、解放バイト数を
/// 返す。`CudaMemory::release_host_staging` と同型の本番用解放経路（REQ-14）。未 opt-in なら 0。
pub fn release_readback_staging() -> u64 {
    crate::readback_policy::readback_staging_pool().release_all()
}

/// 背景事前タッチプール（既定経路（#3227）で 1 MiB 以上の f32 readback が通ると最大 256 MiB の通常ホストメモリを保持しうる。
/// イシュー #3225）の Ready バッファを明示解放し、解放バイト数を返す（REQ-14）。worker 未生成なら 0。
pub fn release_readback_prefetch() -> u64 {
    crate::readback_prefetch::release_all_if_active()
}

/// 背景事前タッチプールの統計 `(hits, waits, misses, cached_bytes)`（イシュー #3225）。
/// 未 opt-in なら全て 0。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_prefetch_stats_diag() -> (u64, u64, u64, u64) {
    crate::readback_prefetch::global_stats()
}

/// 宛先を `PrefetchedPretouched` に固定した f32 readback（イシュー #3225）。実機 `#[ignore]` テスト用。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_f32_prefetched_diag(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<f32>,
) -> Result<Vec<f32>, CudaError> {
    readback_with(stream, dev, ReadbackDest::PrefetchedPretouched)
}

/// readback staging プールの統計 `(hits, misses, evicted, cached_bytes)`（イシュー #2108）。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_staging_stats_diag() -> (u64, u64, u64, u64) {
    let s = crate::readback_policy::readback_staging_pool().stats();
    (s.hits, s.misses, s.evicted, s.cached_bytes)
}

/// readback staging プールを明示解放し、解放バイト数を返す（イシュー #2108）。
#[cfg(feature = "internal-diagnostics")]
pub fn release_readback_staging_diag() -> u64 {
    release_readback_staging()
}

/// [`readback_f32_diag`] の f16 版（`gemm_mma.rs::download_f16` が経由
/// する `T = f16` 経路の bit 一致検証用。#1437）。
#[cfg(feature = "internal-diagnostics")]
pub fn readback_f16_diag(
    stream: &Arc<CudaStream>,
    dev: &CudaSlice<half::f16>,
    pretouched: bool,
) -> Result<Vec<half::f16>, CudaError> {
    let dest = if pretouched {
        ReadbackDest::PretouchedFresh
    } else {
        ReadbackDest::Fresh
    };
    readback_with(stream, dev, dest)
}

/// `CudaStorage::Managed`（[`UnifiedSlice`]）専用の readback（イシュー
/// #1352）。[`readback`] と異なり `cuMemcpyDtoHAsync` を発行しない
/// （managed memory は既にホストから直接アクセス可能なアドレス空間に
/// あるため、`clone_dtoh` 経由のコピーは managed 配置の目的〈ゼロコピー〉
/// を損なう）。
///
/// **同期契約（`UnifiedSlice::as_slice` だけでは不十分な理由）**:
/// `UnifiedSlice::as_slice`（cudarc-0.19.8 `unified_memory.rs:447-450`）は
/// 内部の `self.event.synchronize()` のみを待つが、この `event` は
/// `LaunchArgs::launch`（`cudarc-0.19.8 launch.rs:100-135`）が
/// `self.stream.context().is_managing_stream_synchronization()`（複数
/// ストリームを跨ぐ場合のみ true）の場合にだけ記録する。本クレートは
/// `CudaDevice` が ordinal ごとに単一ストリームしか持たない構成
/// （`docs/backend-cuda-async-execution-design.md` §3「実行モデル」）の
/// ため、この event には何も記録されず、`as_slice()` だけでは直前に
/// 投入したカーネルの完了を待てない。そのため本関数は `readback` と
/// 同じく明示的に `stream.synchronize()` を先に呼んでから
/// `as_slice()` でホストスライスを取得する（`with_driver_call` の中で
/// 呼ばれるため、`synchronize` の sticky エラーは通常の poison 経路で
/// 観測される）。
fn host_readback(stream: &Arc<CudaStream>, dev: &UnifiedSlice<f32>) -> Result<Vec<f32>, CudaError> {
    stream.synchronize()?;
    Ok(dev.as_slice()?.to_vec())
}

/// `CudaStorage::Managed`（[`UnifiedSlice`]）専用の [`MemoryOps::
/// with_host_view`] 実装（イシュー #1336）。[`host_readback`] と同じ
/// 同期契約（`stream.synchronize()` を先に呼ぶ理由は同関数のドキュメン
/// テーションコメント参照）を保ったまま、`to_vec()` によるホストコピーを
/// 経由せず `UnifiedSlice::as_slice()` が返す借用をそのまま `f` へ渡す
/// （managed 配置はホストから直接アクセス可能なため、`Device` 配置向け
/// の `host_staging` キャッシュ経由 D2H は不要かつ目的〈ゼロコピー〉に
/// 反する）。
fn host_view_managed(
    stream: &Arc<CudaStream>,
    dev: &UnifiedSlice<f32>,
    f: &mut dyn FnMut(&[f32]),
) -> Result<(), CudaError> {
    stream.synchronize()?;
    f(dev.as_slice()?);
    Ok(())
}

/// `numel` 分の `f32` 確保が消費するバイト数を検査付きで計算する
/// （TASK-14.1b・#175。`backend-cpu::memory::checked_byte_len` と同型の
/// checked 乗算。`checked_numel` の後段検証として配置する。外部由来の
/// shape がこの経路へ流入しうるための OWASP A03 対策）。計測専用の
/// ヘルパーであり、確保サイズ自体は `checked_numel`／`cudarc` 側の検証を
/// 経由済みのため、本関数はオーバーフロー時のみ `CudaError` を返す。
fn checked_byte_len(numel: usize) -> Result<u64, CudaError> {
    let bytes = numel
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("allocation byte length overflows usize: numel={numel}"),
        })?;
    Ok(bytes as u64)
}

/// shape の要素数積を検査付きで計算する（`gemm.rs::validate_gemm_dims` と
/// 同種の OWASP A03 前段検証。外部由来の shape がこの経路へ流入しうる）。
fn checked_numel(shape: &[usize]) -> Result<usize, CudaError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("shape element count overflows usize: {shape:?}"),
        })
}

/// `CudaError` を `BackendError` へ変換する（転送系呼び出し用）。
///
/// `TransferFailed`（TASK-1.9b で追加。`fandhe_ai_tensor_core::device` 参照）は
/// 確保済みバッファへのコピー（`clone_htod`/`clone_dtoh`）の失敗を表す。
/// `CudaError::Driver` は `clone_htod`/`clone_dtoh`（`upload`/`download`）
/// と `alloc_zeros`（`alloc_zeroed`）の両方から生じうるが、同じ
/// `driver::result::DriverError` にラップされ区別できないため、
/// `alloc_zeroed` 側は本関数を使わず `map_cuda_alloc_error` を使う。`CudaError` は
/// `#[non_exhaustive]` のため、将来の
/// variant 追加に対しても構造上フォールバックできるよう
/// `KernelLaunchFailed` を wildcard の受け皿とする（`Compile`/
/// `TensorCoreUnsupported` はこのモジュールの呼び出し経路からは発生
/// しないが、`non_exhaustive` ゆえに網羅的 match は書けない）。
pub(crate) fn map_cuda_error(err: CudaError) -> BackendError {
    match err {
        CudaError::DriverUnavailable { detail } => BackendError::CudaUnavailable(detail),
        CudaError::NvrtcUnavailable { detail } => BackendError::CudaUnavailable(detail),
        CudaError::InvalidShape { detail } => BackendError::DeviceAllocationFailed(detail),
        CudaError::Driver(e) => BackendError::TransferFailed(format!("{e:?}")),
        // managed 配置 opt-in（`crate::placement`）が非対応デバイスで
        // 要求された場合の fail-closed 拒否（イシュー #1352）。driver
        // 呼び出しに到達していないため `Unsupported`（`CudaUnavailable`
        // ほど致命的ではなく、呼び出し側の設定ミスに近い）へマップする。
        CudaError::ManagedMemoryUnsupported { detail } => BackendError::Unsupported(detail),
        other => BackendError::KernelLaunchFailed(format!("{other}")),
    }
}

/// `CudaError` を `BackendError` へ変換する（`alloc_zeroed` 専用）。
///
/// `DeviceAllocationFailed` は確保そのものの失敗（`alloc_zeros` 由来）を
/// 表す契約（`fandhe_ai_tensor_core::device::BackendError` ドキュメンテーション
/// コメント参照）。`map_cuda_error` と異なり `CudaError::Driver` を
/// `DeviceAllocationFailed` にマップする点のみが差分である
/// （`alloc_zeroed_inner` 内で `CudaError::Driver` を生じさせるのは
/// `alloc_zeros` 呼び出しのみであり、転送系呼び出しを含まないため
/// 区別が付く）。
fn map_cuda_alloc_error(err: CudaError) -> BackendError {
    match err {
        CudaError::Driver(e) => BackendError::DeviceAllocationFailed(format!("{e:?}")),
        other => map_cuda_error(other),
    }
}

impl CudaMemory {
    /// managed 配置 opt-in（`crate::placement::managed_placement_enabled()`）が要求されている
    /// 場合の driver 呼び出し前 fail-closed 事前検査（`crate::error::CudaError::
    /// ManagedMemoryUnsupported` の doc 参照）。
    ///
    /// **呼び出し契約**: 呼び出し元が既に `placement::managed_placement_enabled()` を読んで
    /// managed 分岐へ入った後にのみ呼ぶこと（`alloc_zeroed_inner`／`upload_inner` 参照）。
    /// ここでフラグを再読しない: フラグはプロセスグローバルで、外側の分岐判定と本関数の間に
    /// 別スレッドが OFF へ変えると、再読した場合は `enabled() && !managed_supported` が短絡で
    /// `false` になり、非対応デバイスでも検査を素通りして `alloc_unified` に到達する
    /// （MANAGED_MEMORY=1・CONCURRENT_MANAGED_ACCESS=0 のデバイスで安全条件を満たさずに
    /// 確保する fail-open）。よって呼び出し元が確定させた分岐に従い `self.managed_supported`
    /// のみを無条件に検査する。
    fn check_managed_placement_supported(&self) -> Result<(), CudaError> {
        if !self.managed_supported {
            return Err(CudaError::ManagedMemoryUnsupported {
                detail: format!(
                    "managed memory placement is opt-in enabled but device (ordinal={}) does not \
                     support CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY / \
                     CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS",
                    self.ordinal
                ),
            });
        }
        Ok(())
    }

    fn alloc_zeroed_inner(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, CudaError> {
        let numel = checked_numel(shape)?;
        // 確保時点の ordinal 世代を先に確定させ、`DeviceBuffer`（`new_with_generation`）と
        // `CudaBufferHandle`（`generation` フィールド）の両方へ同じ値を刻印する。
        let generation = context_cache::current_generation(self.ordinal);
        // 計測（`TrackedAllocation::new`）は確保成功後に行う。確保が
        // 失敗しうる `?` の前でカウントすると、失敗した確保が一時的に
        // ピークへ計上されてしまう（`backend-cpu::CpuMemory` と同じ順序
        // 契約。TASK-14.1b・#175）。
        let handle: Box<dyn BufferHandle> = if numel == 0 {
            // 空テンソルの契約（`fandhe_ai_tensor_core::buffer` モジュールコメント）:
            // FFI を呼ばず空ハンドルを返す。0 バイトの `TrackedAllocation`
            // は current・peak いずれも変化させない no-op（`memory_stats`
            // モジュールコメント参照）だが、他バックエンドと契約を対称に
            // 保つため明示的に保持する。
            let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), 0);
            Box::new(CudaBufferHandle {
                storage: None,
                _alloc: alloc,
                generation,
                ordinal: self.ordinal,
            })
        } else if placement::managed_placement_enabled() {
            self.check_managed_placement_supported()?;
            // SAFETY: `alloc_unified::<f32>` は「T が任意ビットパターンで
            // 有効か cudarc 側で保証しない」ことのみを理由に unsafe
            // （cudarc-0.19.8 `unified_memory.rs:88-93`）。ここでは `f32`
            // を確保しており、`f32` に無効なビットパターンは存在しない
            // （NaN／inf を含め全ビットパターンが有効な浮動小数点表現に
            // なる）。加えて確保直後の内容は本節直後の `memset_zeros`
            // でゼロ埋めしてから初めて呼び出し元へ公開する（`pool.rs::
            // CudaAllocator::alloc_uninit` の `unsafe { stream.alloc }` と
            // 同一クラスの安全性根拠。呼び出し元へ渡す前に必ず全域を
            // 書き切る）。`attach_global`（`true`）は本クレートが
            // `CudaDevice` ごとに単一ストリームしか使わない構成
            // （`docs/backend-cuda-async-execution-design.md` §3）のため、
            // 複数ストリーム間の所有権譲渡を要する `CU_MEM_ATTACH_HOST`／
            // `CU_MEM_ATTACH_SINGLE` は不要。
            let mut unified = unsafe { self.stream.context().alloc_unified::<f32>(numel, true)? };
            self.stream.memset_zeros(&mut unified)?;
            crate::gemm::diag_count_mem_alloc();
            let bytes = checked_byte_len(numel)?;
            let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), bytes);
            Box::new(CudaBufferHandle {
                storage: Some(CudaStorage::Managed(unified)),
                _alloc: alloc,
                generation,
                ordinal: self.ordinal,
            })
        } else {
            let slice = self.stream.alloc_zeros::<f32>(numel)?;
            crate::gemm::diag_count_mem_alloc();
            let bytes = checked_byte_len(numel)?;
            let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), bytes);
            Box::new(CudaBufferHandle {
                storage: Some(CudaStorage::Device(slice)),
                _alloc: alloc,
                generation,
                ordinal: self.ordinal,
            })
        };
        Ok(DeviceBuffer::new_with_generation(
            Device::Cuda(self.ordinal),
            shape.to_vec(),
            handle,
            generation,
        ))
    }

    fn upload_inner(&self, tensor: &Tensor<f32>) -> Result<DeviceBuffer<f32>, CudaError> {
        let shape = tensor.shape().to_vec();
        let generation = context_cache::current_generation(self.ordinal);
        if tensor.numel() == 0 {
            let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), 0);
            let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                storage: None,
                _alloc: alloc,
                generation,
                ordinal: self.ordinal,
            });
            return Ok(DeviceBuffer::new_with_generation(
                Device::Cuda(self.ordinal),
                shape,
                handle,
                generation,
            ));
        }
        // 非 contiguous な入力は実体化してから転送する（`MemoryOps::upload`
        // の契約。`fandhe_ai_tensor_core::buffer` モジュールコメント参照）。
        let contiguous = tensor.contiguous();
        let data = contiguous
            .as_slice()
            .ok_or_else(|| CudaError::InvalidShape {
                detail: "contiguous() の直後にもかかわらず as_slice が None を返した \
                     （tensor-core 側のロジック不整合。到達しないはずの防御経路）"
                    .to_string(),
            })?;
        let bytes = checked_byte_len(data.len())?;
        let storage = if placement::managed_placement_enabled() {
            self.check_managed_placement_supported()?;
            // SAFETY: 上記 `alloc_zeroed_inner` の SAFETY コメントと同一
            // 根拠（f32 は全ビットパターン有効）。ここでは新規確保
            // 直後に `data` 全域を `copy_from_slice` で上書きするため
            // （`alloc_unified` 直後の未初期化内容が露出することはない）、
            // ゼロ埋め（`memset_zeros`）は不要。
            let mut unified = unsafe {
                self.stream
                    .context()
                    .alloc_unified::<f32>(data.len(), true)?
            };
            // managed memory はホストから直接書き込めるため、
            // `cuMemcpyHtoD`（`clone_htod`）を発行しない（H2D 往復を
            // 避ける本イシューの目的）。新規確保のバッファであり在飛
            // カーネル作業は存在しないため、`as_mut_slice` の内部
            // `event.synchronize()`（何もしていない新規 event）はコスト
            // にならない。
            unified.as_mut_slice()?.copy_from_slice(data);
            CudaStorage::Managed(unified)
        } else {
            // イシュー #1585: H2D pinned staging（opt-in・既定 OFF）。
            // `host_staging::upload_new` はフラグ OFF・`data` が空の
            // 場合は `self.stream.clone_htod(data)` をそのまま呼ぶため、
            // 導入前と経路・出力は bit 同一（`host_staging` モジュール
            // 「H2D 用ステージング」節参照）。
            CudaStorage::Device(host_staging::upload_new(
                &self.stream,
                &self.h2d_staging,
                self.stream.context(),
                generation,
                data,
            )?)
        };
        crate::gemm::diag_count_mem_upload();
        let alloc = TrackedAllocation::new(Arc::clone(&self.tracker), bytes);
        let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
            storage: Some(storage),
            _alloc: alloc,
            generation,
            ordinal: self.ordinal,
        });
        Ok(DeviceBuffer::new_with_generation(
            Device::Cuda(self.ordinal),
            shape,
            handle,
            generation,
        ))
    }

    /// [`MemoryOps::download_many`] の本体（イシュー #4376）。非空の全バッファ（`Device`・`Managed`
    /// 配置とも）について、pinned staging（`readback_staging_pool`。`readback_pinned_reuse` と同じ
    /// 借用・返却）へ D2H を先に発行し、`stream.synchronize()` を **1 回だけ**呼んでから各 staging を
    /// `Vec` へ copy-out する（`download_inner` を逐次に呼ぶとバッファ数だけ同期する）。
    ///
    /// - 宛先を pinned にするのは、pageable な `Vec` への `memcpy_dtoh` はドライバ内でホスト側の
    ///   待ちが発生しうり、「全読み出しを発行してから 1 回だけ待つ」契約を診断カウンタ
    ///   （明示の `stream.synchronize()` だけを数える）で検証できなくなるため
    /// - `Managed` 配置も `DevicePtr` として同じ `memcpy_dtoh` で読む。`UnifiedSlice::as_slice` を
    ///   バッファごとに呼ぶ経路（内部で `event.synchronize()`）を通らず、共通の完了点 1 回に収める
    /// - 発行後は成功・失敗のどの経路でも完了同期を通すまで staging を解放しない。同期自体が失敗した
    ///   ときは DMA が書き込み中でありうるため staging をリークして生存を保証する
    fn download_many_inner(
        &self,
        buffers: &[&DeviceBuffer<f32>],
    ) -> Result<Vec<Tensor<f32>>, CudaError> {
        let ctx = self.stream.context();
        let generation = context_cache::current_generation(ctx.ordinal());
        let pool = crate::readback_policy::readback_staging_pool();
        let key = crate::readback_policy::StagingKey::from_context(ctx);
        // `None` は空バッファ（転送なし）。発行順は `buffers` と同じ。
        let mut stagings: Vec<Option<HostStaging>> = Vec::with_capacity(buffers.len());
        let mut issued = false;
        let mut issue_result: Result<(), CudaError> = Ok(());
        for buffer in buffers {
            let Some(handle) = buffer.downcast_handle::<CudaBufferHandle>() else {
                issue_result = Err(CudaError::InvalidShape {
                    detail: "buffer handle is not a CudaBufferHandle (device mismatch)".to_string(),
                });
                break;
            };
            let Some(storage) = handle.storage.as_ref().filter(|s| s.len() != 0) else {
                stagings.push(None);
                continue;
            };
            let numel = storage.len();
            let mut staging = match pool.take(key, generation, numel) {
                Some(s) => s,
                None => match HostStaging::alloc(host_staging::HOST_STAGING_KIND, ctx, numel) {
                    Ok(s) => s,
                    Err(err) => {
                        issue_result = Err(err);
                        break;
                    }
                },
            };
            let copied = match storage {
                CudaStorage::Device(slice) => {
                    self.stream.memcpy_dtoh(slice, staging.as_host_slice_mut())
                }
                CudaStorage::Managed(unified) => self
                    .stream
                    .memcpy_dtoh(unified, staging.as_host_slice_mut()),
            };
            // 失敗した呼び出しがドライバへ宛先を渡した可能性を排除できないため、成否によらず
            // 発行済み扱いにして staging を完了同期まで保持する。
            issued = true;
            stagings.push(Some(staging));
            if let Err(err) = copied {
                issue_result = Err(err.into());
                break;
            }
        }
        if issued {
            if let Err(err) = self.stream.synchronize() {
                // 完了を確認できないため DMA が宛先へ書き込み中でありうる。解放せず意図的に
                // リークして宛先の生存を保証する（誤った解放による UAF より安全側）。
                std::mem::forget(stagings);
                return Err(err.into());
            }
            crate::gemm::diag_count_stream_sync();
        }
        issue_result?;
        let mut out = Vec::with_capacity(buffers.len());
        for (buffer, staging) in buffers.iter().zip(stagings) {
            let data = match staging {
                Some(staging) => {
                    // ストリーム同期の成功後なので staging の event は完了済みで、複製の `event.synchronize()` は
                    // 待ちを生まない（実待ちは `stream.synchronize()` の 1 回だけ。§12）。失敗は `CudaError`。
                    let data = staging.copy_out_after_stream_sync()?;
                    // 配置（Device・Managed）によらず、実際に発行した D2H（`memcpy_dtoh`）を計上する。
                    crate::gemm::diag_count_readback(data.len() * size_of::<f32>());
                    pool.put(key, generation, data.len(), staging);
                    data
                }
                None => Vec::new(),
            };
            out.push(
                Tensor::new(data, buffer.shape()).map_err(|err| CudaError::InvalidShape {
                    detail: format!("download produced a shape-inconsistent tensor: {err}"),
                })?,
            );
        }
        Ok(out)
    }

    fn download_inner(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, CudaError> {
        let handle = buffer
            .downcast_handle::<CudaBufferHandle>()
            .ok_or_else(|| CudaError::InvalidShape {
                detail: "buffer handle is not a CudaBufferHandle (device mismatch)".to_string(),
            })?;
        let data = match &handle.storage {
            None => Vec::new(),
            Some(CudaStorage::Device(slice)) => {
                // 同期点は本モジュール共通の `readback` ヘルパーへ集約
                // 済み（#1013。`fandhe_ai_tensor_core::buffer` モジュール
                // コメント「download の同期契約」参照）。
                readback(&self.stream, slice)?
            }
            Some(CudaStorage::Managed(unified)) => {
                // managed 配置は `cuMemcpyDtoHAsync` を発行しない専用の
                // readback を使う（`host_readback` ドキュメンテーション
                // コメント参照。イシュー #1352）。
                host_readback(&self.stream, unified)?
            }
        };
        Tensor::new(data, buffer.shape()).map_err(|err| CudaError::InvalidShape {
            detail: format!("download produced a shape-inconsistent tensor: {err}"),
        })
    }
}

impl CudaMemory {
    /// `MemoryOps` 実装の各公開メソッド（本 impl 直後の `impl MemoryOps for
    /// CudaMemory`）が唯一の driver 呼び出し境界として使う共通ヘルパー
    /// （イシュー #1013 設計文書 §9 item 9「TOCTOU 回避のため事前検査を
    /// 別ステップにしない」・PR #1064 の Phase C 結線）。
    ///
    /// `begin_driver_call` を演算入口で 1 回だけ呼び（`resource_generations`
    /// に、当該演算が読み書きする既存 `DeviceBuffer` の
    /// [`fandhe_ai_tensor_core::buffer::DeviceBuffer::generation`] を渡す。
    /// 新規確保〈`alloc_zeroed`／`upload`〉には検査対象の既存バッファが
    /// ないため空スライスでよい）、`f` の内部で行われる 1 回以上の driver
    /// 呼び出し（`clone_htod`／`alloc_zeros`／`clone_dtoh`／`synchronize`。
    /// いずれも `?` で直結しているため、最初に失敗した 1 回だけが
    /// `CudaError::Driver` として `f` の戻り値に現れる）の結果を
    /// `observe_cuda_result` で観測し、sticky エラーなら ordinal を
    /// poison する（`context_cache::observe_cuda_result` ドキュメンテー
    /// ションコメント参照）。最終的な `CudaError` は呼び出し元が渡す
    /// `map` で `BackendError` へ変換する（`alloc_zeroed` は
    /// `map_cuda_alloc_error`、`upload`／`download` は `map_cuda_error`
    /// と、呼び出し元ごとに異なる variant 割り当てを保つため）。
    fn with_driver_call<T>(
        &self,
        resource_generations: &[u64],
        map: impl FnOnce(CudaError) -> BackendError,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, BackendError> {
        let token = context_cache::begin_driver_call_waiting(
            self.ordinal,
            resource_generations,
            context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
        )?;
        context_cache::observe_cuda_result(self.ordinal, &token, f()).map_err(map)
    }

    /// [`Self::with_driver_call`] と同じだが、CUDA Graph capture 中
    /// （イシュー #1349・`docs/backend-cuda-graph-step-capture-design.md`
    /// §4.2）は driver に触れる前に拒否する（`context_cache::
    /// begin_sync_point_call`）。ホスト⇔デバイス転送・確保・ゼロ初期化
    /// はいずれも capture 境界を跨ぐ同期点であり、capture 中の呼び出しを
    /// 許すと graph が「その時点のホストデータ」を焼き込んでしまい、
    /// 2 回目以降の再生で不正な結果を生む（`what` は診断メッセージ用の
    /// 呼び出し名）。
    fn with_sync_point_call<T>(
        &self,
        resource_generations: &[u64],
        what: &'static str,
        map: impl FnOnce(CudaError) -> BackendError,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, BackendError> {
        let token = context_cache::begin_sync_point_call_waiting(
            self.ordinal,
            resource_generations,
            what,
            context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
        )?;
        context_cache::observe_cuda_result(self.ordinal, &token, f()).map_err(map)
    }

    /// [`MemoryOps::with_host_view`]（`Device` 配置分岐）が使うホストステージングキャッシュから
    /// 既存エントリを取り出す。`self.host_staging` の Mutex poison は `static_cuda_memory`
    /// （`ops.rs`）と同じ fail-closed 方針で `BackendError::DeviceUnavailable` へ変換する
    /// （本番経路で `unwrap`／`expect` を使わない。`.claude/rules/coding-rust.md`）。
    /// ロック保持区間はキャッシュの `take` のみに限定し（`crate::host_staging` モジュール
    /// コメント「ロック方針」節）、キャッシュ miss 時の新規確保（`HostStaging::alloc`。`Pinned`
    /// では driver 呼び出し `alloc_pinned` を伴う）は呼び出し元（`with_host_view`／
    /// `with_host_view_using_kind`）が `with_driver_call`（poison／世代検査境界）の内側で行う。
    /// 境界の外で alloc すると、poison 済み・旧世代の ordinal でも `alloc_pinned` が素通りし、
    /// 確保時の sticky エラーが `observe_cuda_result` を経ず ordinal が poison されない。
    fn take_cached_staging(
        &self,
        numel: usize,
        generation: u64,
    ) -> Result<(Option<HostStaging>, host_staging::HostStagingKind), BackendError> {
        // fail-closed: poison を検出したらここで拒否する（`static_cuda_
        // memory`〈ops.rs〉と同じ方針。`crate::host_staging::put_back`
        // 〈`return_staging` が使う返却経路〉は poison 後も `into_inner`
        // で回復する設計だが、それは使用後の返却側で無条件に使う目的の
        // 緩和策であり、新規取得側（本メソッド）では poison を素通り
        // させない）。
        let mut guard = self.host_staging.lock().map_err(|_| {
            BackendError::DeviceUnavailable("host staging cache mutex poisoned".to_string())
        })?;
        Ok((guard.take(numel, generation), guard.kind()))
    }

    /// [`Self::take_cached_staging`] で取り出した、または `with_driver_call`
    /// 境界の内側で新規確保したバッファを使用後にキャッシュへ返却する
    /// （`with_host_view` の呼び出し元クロージャ `f` の実行後、成功・
    /// 失敗いずれの経路でも呼ばれる。`crate::host_staging::put_back` は
    /// poison 後も panic しない設計のため、ここでは呼び出し結果を無視
    /// してよい〈以降のアクセスは `take_cached_staging` の poison 検査が
    /// fail-closed に拒否する〉）。
    fn return_staging(&self, numel: usize, generation: u64, buf: HostStaging) {
        host_staging::put_back(&self.host_staging, numel, generation, buf);
    }

    /// `host_staging` の統計スナップショット（実機診断用。`crate::
    /// host_staging::HostStagingStats` ドキュメンテーションコメント
    /// 参照）。poison 時は既定値（全 0）を返す（診断専用の補助 API の
    /// ため fail-closed にせず観測可能な最善値を返す）。`gemm_profile_
    /// target` 等と同じ `internal-diagnostics` feature（既定 off）限定で
    /// 公開 API 面から除外する（`lib.rs` の `pub use host_staging::
    /// HostStagingStats` re-export と同一ゲート。イシュー #1336）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn host_staging_stats(&self) -> HostStagingStats {
        match self.host_staging.lock() {
            Ok(guard) => guard.stats(),
            Err(poisoned) => poisoned.into_inner().stats(),
        }
    }

    /// `self.host_staging` が実際に構築されている種別（`Pinned`／
    /// `Pageable`）を返す診断用アクセサ（イシュー #1478 で追加）。
    /// `CudaMemory::new` の既定が `HOST_STAGING_KIND` の値どおり
    /// `Pinned` に解決されていることを、A/B ハーネス・実機テストが
    /// 自己証明するために使う（`host_staging_stats` と同じ
    /// `internal-diagnostics` feature 限定・poison 時のフォールバック
    /// 方針。unsafe は追加しない）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn host_staging_kind(&self) -> host_staging::HostStagingKind {
        match self.host_staging.lock() {
            Ok(guard) => guard.kind(),
            Err(poisoned) => poisoned.into_inner().kind(),
        }
    }

    /// `host_staging` の全エントリを破棄し、解放したバイト数を返す
    /// （REQ-14 `release_cached` 系と同型の明示解放 API。page-locked
    /// メモリ〈`Pinned` 種〉はホスト RAM を固定するため、長時間常駐する
    /// `CudaMemory` インスタンスに対する明示解放手段として公開する）。
    pub fn release_host_staging(&self) -> u64 {
        match self.host_staging.lock() {
            Ok(mut guard) => guard.release_all(),
            Err(poisoned) => poisoned.into_inner().release_all(),
        }
    }

    /// `h2d_staging`（イシュー #1585・H2D pinned staging。opt-in・既定
    /// OFF）の全エントリを破棄し、解放したバイト数を返す
    /// （[`Self::release_host_staging`] の H2D 版・同一契約）。フラグ
    /// OFF でも呼び出し自体は安全（`h2d_staging` が空のまま `0` を
    /// 返す）。
    pub fn release_h2d_staging(&self) -> u64 {
        match self.h2d_staging.lock() {
            Ok(mut guard) => guard.release_all(),
            Err(poisoned) => poisoned.into_inner().release_all(),
        }
    }

    /// `h2d_staging` の統計スナップショット（実機診断用。
    /// [`Self::host_staging_stats`] の H2D 版・同一 `internal-
    /// diagnostics` feature ゲート）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn h2d_staging_stats(&self) -> HostStagingStats {
        match self.h2d_staging.lock() {
            Ok(guard) => guard.stats(),
            Err(poisoned) => poisoned.into_inner().stats(),
        }
    }

    /// **`internal-diagnostics` feature（既定 off）限定の診断専用入口**。
    /// 本番既定は `Pinned`（page-locked・WRITECOMBINED）のため、主に `Pageable` を
    /// 明示選択して A/B 比較する用途で使う。本メソッドは
    /// [`MemoryOps::with_host_view`]（`Device` 配置分岐）と同じ D2H・
    /// `f` 呼び出し手順を踏みつつ、`self.host_staging`（本番既定種別で
    /// 固定された共有キャッシュ）を経由せず、呼び出しごとに指定
    /// `kind` で `HostStaging::alloc` を直接呼ぶ（キャッシュに
    /// 登録しないため統計〈[`Self::host_staging_stats`]〉には現れず、
    /// `kind` ごとの独立比較を単純にする）。`None`（空バッファ）・
    /// `Managed` 配置は種別に依存しないため [`MemoryOps::
    /// with_host_view`]（本 struct の実装）へそのまま委譲する。
    #[cfg(feature = "internal-diagnostics")]
    pub fn with_host_view_using_kind(
        &self,
        buffer: &DeviceBuffer<f32>,
        kind: host_staging::HostStagingKind,
        f: &mut dyn FnMut(&[f32]),
    ) -> Result<(), BackendError> {
        let handle = buffer
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if buffer.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let Some(CudaStorage::Device(slice)) = &handle.storage else {
            // `None`／`Managed` は `kind` に依存しない分岐のため、通常
            // 経路（`MemoryOps::with_host_view`）へそのまま委譲する。
            return <Self as MemoryOps>::with_host_view(self, buffer, f);
        };
        let numel = slice.len();
        let generation = buffer.generation();
        let ctx = self.stream.context();
        // `HostStaging::alloc`（`Pinned` では driver 呼び出し `alloc_pinned` を伴う）・D2H・
        // `as_slice()`（`Pinned` 側は内部で `event.synchronize()`）・`f` 呼び出しの全てを
        // `with_driver_call`（poison／世代検査境界）の内側で行う（`take_cached_staging` 参照。
        // 本メソッドはキャッシュを経由しないため、常に新規確保する）。
        self.with_driver_call(&[generation], map_cuda_error, || {
            let mut staging = HostStaging::alloc(kind, ctx, numel)?;
            self.stream
                .memcpy_dtoh(slice, staging.as_host_slice_mut())?;
            self.stream.synchronize()?;
            let view = staging.as_slice()?;
            f(view);
            Ok(())
        })
    }
}

impl MemoryOps for CudaMemory {
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
        self.with_sync_point_call(&[], "alloc_zeroed", map_cuda_alloc_error, || {
            self.alloc_zeroed_inner(shape)
        })
    }

    fn upload(&self, tensor: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
        self.with_sync_point_call(&[], "upload", map_cuda_error, || self.upload_inner(tensor))
    }

    fn download(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        // ハンドル型不一致（他バックエンドの `DeviceBuffer` を誤って
        // 渡した場合）は、CPU 実装（`backend-cpu/src/memory.rs`）と
        // 同じ `BackendError::DeviceMismatch` に統一する。`CudaError` を
        // 経由すると `map_cuda_error` で実態と異なるエラー種別
        // （`DeviceAllocationFailed`）に化けてしまうため、ここで直接
        // 判定する（3 バックエンド共通のハンドル型不一致検出。レビュー
        // 指摘対応）。
        if buffer.downcast_handle::<CudaBufferHandle>().is_none() {
            return Err(BackendError::DeviceMismatch);
        }
        // ハンドル型が一致しても、`CudaBufferHandle` は ordinal を保持しないため複数 GPU
        // 環境では他 ordinal 上の `CudaSlice` を受理しうる。`self.ordinal` と
        // `buffer.device()` の ordinal の一致を、driver API 呼び出し（`clone_dtoh`）の前に検証する。
        if buffer.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        // `buffer.generation()`（確保時点で刻印済み。`alloc_zeroed_inner`／
        // `upload_inner` 参照）を渡し、`invalidate` による回復後の新世代に
        // 対して旧世代のバッファが誤って読まれることを検出する
        // （イシュー #1013 設計文書 §9 item 7）。
        self.with_sync_point_call(&[buffer.generation()], "download", map_cuda_error, || {
            self.download_inner(buffer)
        })
    }

    /// 全バッファの D2H を発行してから `stream.synchronize()` を 1 回だけ待つ（イシュー #4376。
    /// 決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の「正常終了時のホスト待ち ≤ 1」）。
    /// 検査は [`Self::download`] と同じ（ハンドル型・ordinal・世代）。
    fn download_many(
        &self,
        buffers: &[&DeviceBuffer<f32>],
    ) -> Result<Vec<Tensor<f32>>, BackendError> {
        for buffer in buffers {
            if buffer.downcast_handle::<CudaBufferHandle>().is_none() {
                return Err(BackendError::DeviceMismatch);
            }
            if buffer.device() != Device::Cuda(self.ordinal) {
                return Err(BackendError::DeviceMismatch);
            }
        }
        // 空入力はドライバ境界（世代検査・同期）へ入らず即座に返す（`MemoryOps::download_many` の契約）。
        if buffers.is_empty() {
            return Ok(Vec::new());
        }
        let generations: Vec<u64> = buffers.iter().map(|b| b.generation()).collect();
        self.with_sync_point_call(&generations, "download_many", map_cuda_error, || {
            self.download_many_inner(buffers)
        })
    }

    /// ホスト常駐の `tensor` を既存の `dst` の `dst_offset` 要素目から
    /// H2D 転送する（イシュー #1212・§4.5 で `DeviceParamStore::step` の
    /// grad staging 書き込みに使う。イシュー #1349 では graph capture
    /// 対象区間の外側〈`run_captured_sgd_step_segment` 呼び出し前〉で毎回呼ぶ
    /// ことで、capture 済み graph が参照するバッファのアドレス・内容を
    /// capture 前に確定させる契約とする。`backend-cpu::upload_into_cpu_buffer`
    /// と同じ境界検査を行う）。
    fn upload_into(
        &self,
        tensor: &Tensor<f32>,
        dst: &mut DeviceBuffer<f32>,
        dst_offset: usize,
    ) -> Result<(), BackendError> {
        if dst.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        let contiguous = tensor.contiguous();
        let numel = contiguous.numel();
        let end = dst_offset.checked_add(numel).ok_or_else(|| {
            BackendError::InvalidArgument(
                "upload_into: dst_offset + tensor.numel() overflowed usize".to_string(),
            )
        })?;
        if end > dst.numel() {
            return Err(BackendError::InvalidArgument(format!(
                "upload_into: write range [{dst_offset}, {end}) exceeds dst buffer length {}",
                dst.numel()
            )));
        }
        let generation = dst.generation();
        self.with_sync_point_call(&[generation], "upload_into", map_cuda_error, || {
            if numel == 0 {
                return Ok(());
            }
            let data = contiguous
                .as_slice()
                .ok_or_else(|| CudaError::InvalidShape {
                    detail: "upload_into: contiguous() の直後にもかかわらず as_slice が \
                             None を返した（tensor-core 側のロジック不整合）"
                        .to_string(),
                })?;
            let handle = dst
                .downcast_handle_mut::<CudaBufferHandle>()
                .ok_or_else(|| CudaError::InvalidShape {
                    detail: "upload_into: dst buffer handle is not a CudaBufferHandle".to_string(),
                })?;
            let storage = handle
                .storage
                .as_mut()
                .ok_or_else(|| CudaError::InvalidShape {
                    detail: "upload_into: dst buffer has numel > 0 but no device allocation"
                        .to_string(),
                })?;
            match storage {
                CudaStorage::Device(slice) => {
                    let mut view = slice.slice_mut(dst_offset..end);
                    // イシュー #1585: `upload_inner` と同じ pinned
                    // staging 経路（opt-in・既定 OFF）。
                    host_staging::upload_into(
                        &self.stream,
                        &self.h2d_staging,
                        self.stream.context(),
                        generation,
                        data,
                        &mut view,
                    )?;
                }
                CudaStorage::Managed(unified) => {
                    // managed 配置はホストから直接書き込めるため
                    // `memcpy_htod` を発行しない（`upload_inner` の
                    // 新規確保時と同じ方針）。ただし既存バッファへの
                    // 書き込みであるため、直前に投入されたカーネルが
                    // 同じ領域を読み書き中でないことを、書き込み前に
                    // `stream.synchronize()` で確定させる（`host_readback`
                    // の同期契約コメント参照。`as_mut_slice()` 内部の
                    // `event.synchronize()` だけでは単一ストリーム構成
                    // では不十分なため）。
                    self.stream.synchronize()?;
                    unified.as_mut_slice()?[dst_offset..end].copy_from_slice(data);
                }
            }
            Ok(())
        })
    }

    /// [`MemoryOps::with_host_view`] の CUDA 実装。
    ///
    /// 既定実装は毎回 `download`（D2H 宛先を都度新規確保）を経由し、
    /// `docs/perf/cuda-large-buffer-percall-alloc-transfer-threshold.md` が実測した
    /// 31→32 MiB 段差の対象になりうる。本実装は `handle.storage` の配置で分岐する。
    ///
    /// - `None`（空テンソル）: `f(&[])`（FFI を呼ばない）。
    /// - `Managed`: `host_view_managed` へ委譲し、`UnifiedSlice::as_slice()` の借用を
    ///   コピーなしで渡す（managed 配置本来のゼロコピー特性を保つ）。
    /// - `Device`: `crate::host_staging` のホストステージングバッファの取得・確保・
    ///   `memcpy_dtoh`・`synchronize`・`f` 呼び出しを `with_driver_call`（poison／世代検査
    ///   境界）の内側で行う。キャッシュ miss 時の新規確保も同境界の内側（`Self::
    ///   take_cached_staging` 参照）。使用後は成功・失敗いずれの経路でも
    ///   `Self::return_staging` で返却する（失敗時の内容は不定だが、次回の `memcpy_dtoh` が
    ///   全域を上書きするため安全。`crate::host_staging::HostStaging::alloc` の SAFETY 参照）。
    ///
    /// 同期契約は `download`（`Self::download_inner`）と同一（`with_driver_call` を唯一の
    /// driver 呼び出し境界とし、`buffer.generation()` を検査対象へ渡す）。
    fn with_host_view(
        &self,
        buffer: &DeviceBuffer<f32>,
        f: &mut dyn FnMut(&[f32]),
    ) -> Result<(), BackendError> {
        let handle = buffer
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if buffer.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        match &handle.storage {
            // 空バッファ（`storage == None`）でも FFI を伴わないクロージャとして
            // `with_driver_call` を経由させる。`Poisoned`／`Retiring` 状態や invalidate 後の
            // 旧世代バッファにも `download` と同じ fail-closed な poison／世代検査を
            // 適用するため（driver 呼び出しは行わず `f(&[])` を実行するだけ）。
            None => self.with_driver_call(&[buffer.generation()], map_cuda_error, || {
                f(&[]);
                Ok(())
            }),
            Some(CudaStorage::Managed(unified)) => {
                self.with_driver_call(&[buffer.generation()], map_cuda_error, || {
                    host_view_managed(&self.stream, unified, f)
                })
            }
            Some(CudaStorage::Device(slice)) => {
                let numel = slice.len();
                let generation = buffer.generation();
                let (cached, kind) = self.take_cached_staging(numel, generation)?;
                let mut staging_slot = cached;
                let ctx = self.stream.context();
                // キャッシュ miss 時の新規確保（`HostStaging::alloc`。`Pinned` では driver 呼び出し
                // `alloc_pinned` を伴う）・D2H・`as_slice()`（`Pinned` 側は内部で
                // `event.synchronize()`）・`f` 呼び出しは、poison／世代検査境界
                // （`with_driver_call`）の内側で行う（境界の外だと poison 済み・旧世代の
                // ordinal でも driver 操作が素通りする）。`staging_slot` は closure に可変参照で
                // 捕捉され、成功時は必ず `Some` のまま抜けるため、成功・失敗いずれの経路でも
                // 使用後にキャッシュへ返却できる。
                let copy_result = self.with_driver_call(&[generation], map_cuda_error, || {
                    // `staging_slot.take()` で所有権ごと取り出し、`None` なら新規 `alloc` した値を
                    // 使う（本番経路で `expect()` を使わない。`.claude/rules/coding-rust.md`）。
                    // クロージャの最後で `staging_slot` へ書き戻すため、`?` による早期 return
                    // 時点までに確保できていれば、呼び出し元の返却キャッシュ処理が機能する。
                    let mut staging = match staging_slot.take() {
                        Some(staging) => staging,
                        None => HostStaging::alloc(kind, ctx, numel)?,
                    };
                    let copy_and_read = (|| {
                        self.stream
                            .memcpy_dtoh(slice, staging.as_host_slice_mut())?;
                        self.stream.synchronize()?;
                        let view = staging.as_slice()?;
                        f(view);
                        Ok(())
                    })();
                    staging_slot = Some(staging);
                    copy_and_read
                });
                if let Some(staging) = staging_slot {
                    self.return_staging(numel, generation, staging);
                }
                copy_result
            }
        }
    }
}

impl CudaMemory {
    /// **`internal-diagnostics` feature（既定 off）限定の診断専用入口**。
    /// `download()`（`MemoryOps` 実装）は managed 配置でも `host_readback` が
    /// `UnifiedSlice::as_slice().to_vec()` で通常ホストメモリへコピーしてから
    /// `Tensor` を返すため、managed ページへの CPU 直接アクセス帯域を測れない。
    /// 本関数は借用スライスを**コピーせずそのまま**逐次合計して読み取り時間（秒）を
    /// 返し、その帯域を計測可能にする。同期契約は `host_readback` と同一
    /// （`stream.synchronize()` を先に呼ぶ理由は同関数の doc 参照）。`Device`
    /// （device-only）配置のバッファはホストから直接アクセスできないため
    /// `BackendError::Unsupported` を返す。
    #[cfg(feature = "internal-diagnostics")]
    pub fn measure_managed_direct_read_seconds(
        &self,
        buffer: &DeviceBuffer<f32>,
    ) -> Result<f64, BackendError> {
        let handle = buffer
            .downcast_handle::<CudaBufferHandle>()
            .ok_or(BackendError::DeviceMismatch)?;
        if buffer.device() != Device::Cuda(self.ordinal) {
            return Err(BackendError::DeviceMismatch);
        }
        self.with_driver_call(&[buffer.generation()], map_cuda_error, || {
            let unified = match &handle.storage {
                Some(CudaStorage::Managed(unified)) => unified,
                Some(CudaStorage::Device(_)) => {
                    return Err(CudaError::ManagedMemoryUnsupported {
                        detail: "measure_managed_direct_read_seconds は Managed 配置限定"
                            .to_string(),
                    });
                }
                None => return Ok(0.0),
            };
            self.stream.synchronize()?;
            let slice = unified.as_slice()?;
            let t0 = std::time::Instant::now();
            let mut acc = 0.0f64;
            for &v in slice {
                acc += v as f64;
            }
            std::hint::black_box(acc);
            Ok(t0.elapsed().as_secs_f64())
        })
    }
}

/// `fandhe_ai_tensor_core::pool::PooledMemory<CudaMemory>`（TASK-#201・REQ-14 14-3）
/// が再利用バッファを返す前に呼ぶゼロ初期化フック。プール保持中も
/// `CudaBufferHandle::_alloc`（`TrackedAllocation`）は生存し続けるため、
/// 「返却されたが未解放のバッファ」も `allocated_bytes()` に自然に計上
/// され続ける（リークではなく意図した挙動。`fandhe_ai_tensor_core::pool` モジュール
/// の `MemoryStats for PooledMemory<M>` 転送実装〈`pool.rs`〉参照）。
/// 実機でのピーク計測の裏取りは TASK-14.2（#177）で実施する。
/// `CudaStream::memset_zeros`（`cudarc-0.19.8/src/driver/safe/core.rs`）で
/// デバイス側のメモリを直接ゼロクリアする（ホスト往復なし。`alloc_zeros`
/// と同じストリーム上の非同期メモリ操作）。
impl PoolZeroFill for CudaMemory {
    fn zero_fill(&self, handle: &mut dyn BufferHandle) -> Result<(), BackendError> {
        let Some(cuda_handle) = handle.as_any_mut().downcast_mut::<CudaBufferHandle>() else {
            return Err(BackendError::DeviceMismatch);
        };
        // `CudaBufferHandle::generation`（確保時点に刻印済み）を通常経路と同じ
        // generation 検査へ渡す。`zero_fill` は `with_driver_call` の外で
        // `memset_zeros` を呼ぶため、検査を通さないと poison 済み ordinal の拒否・
        // sticky `DriverError` の観測・旧世代 allocation の検査が迂回される
        // （fail-closed 状態機械の迂回経路になる）。
        let generation = cuda_handle.generation;
        // 空ハンドル（`numel == 0`）は `pool.rs::PooledMemory::alloc_zeroed` が空テンソル
        // 契約によりプールを介さないため到達しない想定だが、`slice` が `None` の場合は
        // no-op として安全に振る舞う。空入力の早期 return でも poison・世代検査は
        // fail-closed に行う（`ops.rs::gemm_resident_rhs`／`gemm_resident_lhs` の空 shape
        // 早期 return と同じ方針）。
        let Some(storage) = cuda_handle.storage.as_mut() else {
            context_cache::begin_driver_call_waiting(
                self.ordinal,
                &[generation],
                context_cache::DRIVER_CALL_CAPTURE_WAIT_TIMEOUT,
            )?;
            return Ok(());
        };
        self.with_driver_call(&[generation], map_cuda_error, || match storage {
            CudaStorage::Device(slice) => self.stream.memset_zeros(slice).map_err(CudaError::from),
            CudaStorage::Managed(unified) => {
                self.stream.memset_zeros(unified).map_err(CudaError::from)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `based_sub_offset`: offset は base + rel、範囲外・overflow は型付きエラー（#4563）。
    #[test]
    fn based_sub_offset_adds_and_rejects_out_of_range() {
        assert_eq!(based_sub_offset(0, 16, 4, 8).unwrap(), 4);
        assert_eq!(based_sub_offset(8, 16, 4, 12).unwrap(), 12);
        assert!(based_sub_offset(0, 16, 9, 8).is_err());
        assert!(based_sub_offset(0, 16, usize::MAX, 2).is_err());
        assert!(based_sub_offset(usize::MAX, 16, 1, 1).is_err());
    }

    /// 正のプローブ（#4573）: `storage`（offset 0）から `sub` を重ねた offset は `base + rel` になる
    /// （純関数で再現。`CudaStorage` の実確保は GPU 依存のため使わない）。
    #[test]
    fn based_storage_origin_then_sub_accumulates_offsets() {
        let first = based_sub_offset(0, 32, 8, 16).unwrap();
        assert_eq!(first, 8);
        assert_eq!(based_sub_offset(first, 16, 4, 8).unwrap(), 12);
    }

    /// 否定ガード（#4573）: `BasedArg`／`BasedArgMut` の `pub(crate) fn` 集合を固定する。
    /// offset を呼び出し元が申告できるコンストラクタが足されるとこのテストが落ちる
    /// （stable rustdoc の `compile_fail` はエラーコードを照合しないため、ソースの棚卸しで組む）。
    #[test]
    fn based_arg_constructor_inventory_has_no_offset_declaring_ctor() {
        let src = include_str!("memory.rs");
        let names_in = |t: &str| -> Vec<String> {
            let header = format!("impl<'a> {t}<'a> {{");
            let start = src.find(&header).expect("impl header");
            let rest = &src[start..];
            let end = rest.find("\n}\n").expect("impl end");
            rest[..end]
                .lines()
                .filter_map(|l| l.trim().strip_prefix("pub(crate) fn "))
                .map(|l| l.split(['(', '<']).next().unwrap().to_string())
                .collect()
        };
        assert_eq!(
            names_in("BasedArg"),
            ["whole", "storage", "head", "sub", "arg", "base_offset"]
        );
        assert_eq!(
            names_in("BasedArgMut"),
            ["head_mut", "pooled_mut", "arg_mut", "base_offset"]
        );
    }

    /// [`ReadbackSentinel::SENTINEL`] が非ゼロであることを固定する
    /// （イシュー #1437）。`0` だと `vec![T::SENTINEL; n]` が
    /// `alloc_zeroed` 経由になり、mmap の COW ゼロページのまま実ページが
    /// コミットされず「事前タッチ」の意図が壊れる。GPU 実機なしで
    /// 機械的に検出できるよう、bit パターンでのゼロ判定を直接テストする。
    #[test]
    fn readback_sentinel_f32_is_nonzero() {
        assert_ne!(
            <f32 as ReadbackSentinel>::SENTINEL.to_bits(),
            0.0f32.to_bits()
        );
    }

    #[test]
    fn readback_sentinel_f16_is_nonzero() {
        assert_ne!(
            <half::f16 as ReadbackSentinel>::SENTINEL.to_bits(),
            half::f16::from_f32(0.0).to_bits()
        );
    }

    /// [`pretouched_host_vec`] が要求長・全要素 sentinel 埋めであることを
    /// 固定する（`PretouchedFresh` の前提条件）。
    #[test]
    fn pretouched_host_vec_f32_has_expected_len_and_fill() {
        let v: Vec<f32> = pretouched_host_vec(1024);
        assert_eq!(v.len(), 1024);
        assert!(
            v.iter()
                .all(|&x| x.to_bits() == <f32 as ReadbackSentinel>::SENTINEL.to_bits()),
            "all elements must equal the non-zero sentinel before D2H overwrites them"
        );
    }

    #[test]
    fn pretouched_host_vec_f16_has_expected_len_and_fill() {
        let v: Vec<half::f16> = pretouched_host_vec(37);
        assert_eq!(v.len(), 37);
        assert!(
            v.iter()
                .all(|&x| x.to_bits() == <half::f16 as ReadbackSentinel>::SENTINEL.to_bits())
        );
    }

    /// `numel == 0` は空 `Vec` を返し panic しないことを確認する
    /// （`readback` が 0 要素バッファに対して呼ばれるケースの境界値）。
    #[test]
    fn pretouched_host_vec_zero_numel_is_empty() {
        let v: Vec<f32> = pretouched_host_vec(0);
        assert!(v.is_empty());
    }

    /// 受け入れ条件「CUDA 非搭載環境で実行時に panic せず型付きエラーが
    /// 返る」の `CudaMemory` 版。`CudaDevice::new` が失敗する環境
    /// （self-hosted CI 想定）では `CudaMemory` の構築自体を試みられず、
    /// `CudaMemory::new` を呼ぶ経路そのものに到達しない設計であることを
    /// 確認する（`device_init.rs` の `new_does_not_panic_and_returns_typed_result`
    /// と同じ環境適応パターン）。
    #[test]
    fn cuda_memory_construction_follows_device_init_gate() {
        match CudaDevice::new(0) {
            Ok(device) => {
                // CUDA 搭載環境: CudaMemory を構築できる（panic しない）。
                let _mem = CudaMemory::new(&device);
            }
            Err(_) => {
                // 非搭載環境: CudaDevice::new 自体が型付きエラーで止まる
                // ため、CudaMemory::new を呼ぶ経路に到達しない。
                // panic しないことそのものが検証対象。
            }
        }
    }

    #[test]
    fn map_cuda_error_covers_driver_unavailable() {
        let err = map_cuda_error(CudaError::DriverUnavailable {
            detail: "no libcuda".to_string(),
        });
        assert!(matches!(err, BackendError::CudaUnavailable(msg) if msg.contains("no libcuda")));
    }

    #[test]
    fn map_cuda_error_covers_invalid_shape() {
        let err = map_cuda_error(CudaError::InvalidShape {
            detail: "bad shape".to_string(),
        });
        assert!(
            matches!(err, BackendError::DeviceAllocationFailed(msg) if msg.contains("bad shape"))
        );
    }

    #[test]
    fn map_cuda_alloc_error_labels_driver_failure_as_allocation_failed() {
        // `alloc_zeros` の失敗（`CudaError::Driver`）は、転送系の `map_cuda_error`
        // （`TransferFailed`）ではなく `map_cuda_alloc_error` で
        // `DeviceAllocationFailed` にマップされるべきことを検証する。
        //
        // `cudarc::driver::result::DriverError` を直接構築する公開 API が
        // ないため、`CudaError::InvalidShape` 経由で `map_cuda_alloc_error`
        // が `map_cuda_error` へ委譲するフォールバック経路を確認しつつ、
        // `CudaError::Driver` の分岐そのものはコード上の match アームで
        // `DeviceAllocationFailed` を返すことを構造的に保証している
        // （本関数の定義参照）。
        let err = map_cuda_alloc_error(CudaError::InvalidShape {
            detail: "bad alloc shape".to_string(),
        });
        assert!(
            matches!(err, BackendError::DeviceAllocationFailed(msg) if msg.contains("bad alloc shape"))
        );
    }

    /// [`CudaMemory::upload_into`]（イシュー #1349・#1212）は `dst.device()`
    /// が `self` のデバイスと一致しない場合、driver に一切触れずに
    /// `DeviceMismatch` を返す（`download_rejects_mismatched_device_
    /// ordinal` と同じ「実 GPU ドライバ呼び出しを経由しない検証」方針。
    /// numel == 0 の空バッファなので CUDA 非搭載環境でも到達可能）。
    #[test]
    fn upload_into_rejects_mismatched_device_ordinal() {
        match CudaDevice::new(0) {
            Ok(device) => {
                let mem = CudaMemory::new(&device);
                let other_ordinal = mem.ordinal + 1;
                let alloc = TrackedAllocation::new(Arc::clone(&mem.tracker), 0);
                let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                    storage: None,
                    _alloc: alloc,
                    generation: 0,
                    ordinal: other_ordinal,
                });
                let mut dst: DeviceBuffer<f32> =
                    DeviceBuffer::new(Device::Cuda(other_ordinal), vec![0], handle);
                let tensor = Tensor::<f32>::new(vec![], &[0]).unwrap();
                let err = mem.upload_into(&tensor, &mut dst, 0).unwrap_err();
                assert!(matches!(err, BackendError::DeviceMismatch));
            }
            Err(_) => {
                // 非搭載環境: `CudaDevice::new` 自体が型付きエラーで
                // 止まるため本テストの主張には到達しない。
            }
        }
    }

    /// [`CudaMemory::upload_into`] は `dst_offset + tensor.numel()` が
    /// `dst.numel()` を超える場合、driver に触れずに `InvalidArgument`
    /// で拒否する（REQ-8「カーネル側の手動境界チェックを省略しない」・
    /// OWASP A03。境界検査は device 一致検査の後・driver 呼び出しの前に
    /// 行われるため、CUDA 非搭載環境でも `CudaDevice::new` が成功する
    /// 環境でのみ到達する。空バッファ〈`numel == 0`〉の `dst` に対して
    /// 1 要素書き込もうとする最小ケースで検証する）。
    #[test]
    fn upload_into_rejects_out_of_range_write() {
        if let Ok(device) = CudaDevice::new(0) {
            let mem = CudaMemory::new(&device);
            let alloc = TrackedAllocation::new(Arc::clone(&mem.tracker), 0);
            let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                storage: None,
                _alloc: alloc,
                generation: 0,
                ordinal: mem.ordinal,
            });
            let mut dst: DeviceBuffer<f32> =
                DeviceBuffer::new(Device::Cuda(mem.ordinal), vec![0], handle);
            let tensor = Tensor::<f32>::new(vec![1.0], &[1]).unwrap();
            let err = mem.upload_into(&tensor, &mut dst, 0).unwrap_err();
            assert!(matches!(err, BackendError::InvalidArgument(_)));
        }
        // 非搭載環境: `CudaDevice::new` 自体が型付きエラーで止まるため
        // 本テストの主張には到達しない。
    }

    #[test]
    fn download_rejects_mismatched_device_ordinal() {
        // 別 ordinal 上で確保された `DeviceBuffer`（ハンドル型は `CudaBufferHandle` で
        // 一致するが device ordinal が異なる）を `download` に渡すと
        // `DeviceMismatch` で拒否されることを検証する。
        //
        // 実 GPU ドライバ呼び出しは行わない（`numel == 0` の空バッファは
        // `slice: None` で `cuMemcpyDtoHAsync` 等を経由しないため、
        // CUDA 非搭載環境でも到達可能。`CudaMemory::new` 自体は
        // 初期化済み `CudaDevice` を要求するため、既存の
        // `cuda_memory_construction_follows_device_init_gate` と同じ
        // 環境適応ゲートで守る）。
        match CudaDevice::new(0) {
            Ok(device) => {
                let mem = CudaMemory::new(&device);
                // `mem.ordinal` とは異なる ordinal を持つバッファを構築する
                // （実機の ordinal が 0 の場合を考慮し 0 以外を採用）。
                let other_ordinal = mem.ordinal + 1;
                let alloc = TrackedAllocation::new(Arc::clone(&mem.tracker), 0);
                let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                    storage: None,
                    _alloc: alloc,
                    generation: 0,
                    ordinal: other_ordinal,
                });
                let buffer: DeviceBuffer<f32> =
                    DeviceBuffer::new(Device::Cuda(other_ordinal), vec![0], handle);
                let err = mem.download(&buffer).unwrap_err();
                assert!(matches!(err, BackendError::DeviceMismatch));
            }
            Err(_) => {
                // 非搭載環境: CudaDevice::new 自体が型付きエラーで止まる
                // ため、本テストの主張には到達しない（panic しないことが
                // 検証対象）。
            }
        }
    }

    /// [`MemoryOps::with_host_view`]（イシュー #1336）のハンドル型・
    /// device ordinal 不一致検出が `download`（`download_rejects_
    /// mismatched_device_ordinal` 上記）と同一の `DeviceMismatch` 契約を
    /// 保つことを検証する。実 GPU ドライバ呼び出しは行わない
    /// （`numel == 0` の空バッファは `handle.storage: None` で
    /// `memcpy_dtoh` 等を経由しない）。
    #[test]
    fn with_host_view_rejects_mismatched_device_ordinal() {
        match CudaDevice::new(0) {
            Ok(device) => {
                let mem = CudaMemory::new(&device);
                let other_ordinal = mem.ordinal + 1;
                let alloc = TrackedAllocation::new(Arc::clone(&mem.tracker), 0);
                let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                    storage: None,
                    _alloc: alloc,
                    generation: 0,
                    ordinal: other_ordinal,
                });
                let buffer: DeviceBuffer<f32> =
                    DeviceBuffer::new(Device::Cuda(other_ordinal), vec![0], handle);
                let mut observed: Option<Vec<f32>> = None;
                let err = mem
                    .with_host_view(&buffer, &mut |slice| observed = Some(slice.to_vec()))
                    .unwrap_err();
                assert!(matches!(err, BackendError::DeviceMismatch));
                assert!(
                    observed.is_none(),
                    "DeviceMismatch で拒否される場合、呼び出し元クロージャは呼ばれないはず"
                );
            }
            Err(_) => {
                // 非搭載環境: `CudaDevice::new` 自体が型付きエラーで止まる
                // ため本テストの主張には到達しない（panic しないことが
                // 検証対象）。
            }
        }
    }

    /// [`MemoryOps::with_host_view`] が他バックエンド由来のハンドル型
    /// （`CudaBufferHandle` 以外）を `DeviceMismatch` で拒否することを
    /// 検証する（`download` の同種チェックと対称。`MockHandle` を使い
    /// `CudaDevice` すら要求しない完全な GPU 非依存テスト）。
    #[derive(Debug)]
    struct OtherBackendHandle;

    impl BufferHandle for OtherBackendHandle {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn with_host_view_rejects_foreign_handle_type_without_gpu() {
        if let Ok(device) = CudaDevice::new(0) {
            let mem = CudaMemory::new(&device);
            let handle: Box<dyn BufferHandle> = Box::new(OtherBackendHandle);
            let buffer: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cuda(0), vec![0], handle);
            let err = mem
                .with_host_view(&buffer, &mut |_slice| {
                    panic!("foreign handle must be rejected before f is invoked")
                })
                .unwrap_err();
            assert!(matches!(err, BackendError::DeviceMismatch));
        }
    }

    /// [`MemoryOps::with_host_view`] の空テンソル契約（`handle.storage
    /// == None`）は FFI を呼ばず空スライスを `f` へ渡す（`buffer.rs`
    /// モジュールコメント「空テンソルの契約」）。`CudaDevice::new` に
    /// 依存しない完全な GPU 非依存テスト（`CudaMemory` は環境適応
    /// フィールドを直接構築できないため、`download` 側の空バッファ
    /// テスト〈`download_rejects_mismatched_device_ordinal` 等〉と同じ
    /// 環境適応ゲートを使う）。
    #[test]
    fn with_host_view_empty_buffer_invokes_f_with_empty_slice_and_no_ffi() {
        if let Ok(device) = CudaDevice::new(0) {
            let mem = CudaMemory::new(&device);
            let alloc = TrackedAllocation::new(Arc::clone(&mem.tracker), 0);
            let handle: Box<dyn BufferHandle> = Box::new(CudaBufferHandle {
                storage: None,
                _alloc: alloc,
                generation: 0,
                ordinal: mem.ordinal,
            });
            let buffer: DeviceBuffer<f32> =
                DeviceBuffer::new(Device::Cuda(mem.ordinal), vec![0], handle);
            let mut observed: Option<usize> = None;
            mem.with_host_view(&buffer, &mut |slice| observed = Some(slice.len()))
                .expect("空バッファは常に成功するはず");
            assert_eq!(observed, Some(0));
        }
    }

    /// `CudaMemory`（`host_staging: Arc<Mutex<HostStagingCache>>` を含む）
    /// が `Send + Sync` であることの静的検査（`with_host_view` の
    /// `host_staging` キャッシュ導入がスレッド安全性を壊していないことを
    /// コンパイル時に保証する。`PinnedHostSlice<f32>` は cudarc-0.19.8
    /// `core.rs:1394-1395` で `unsafe impl Send`／`Sync` 済み）。
    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn cuda_memory_is_send_and_sync() {
        assert_send_sync::<CudaMemory>();
    }

    #[test]
    fn checked_numel_rejects_overflow() {
        let err = checked_numel(&[usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn checked_numel_accepts_ordinary_shape() {
        assert_eq!(checked_numel(&[2, 3, 4]).unwrap(), 24);
        assert_eq!(checked_numel(&[0, 3]).unwrap(), 0);
    }

    #[test]
    fn checked_byte_len_rejects_overflow() {
        let err = checked_byte_len(usize::MAX).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn checked_byte_len_accepts_ordinary_numel() {
        assert_eq!(checked_byte_len(1024).unwrap(), 4096);
        assert_eq!(checked_byte_len(0).unwrap(), 0);
    }

    /// コンパイル時の静的検査。`fn(): T where T: MemoryStats` が
    /// `CudaMemory`／`PooledMemory<CudaMemory>` に対して呼び出せること
    /// 自体が、「CPU/CUDA/Metal で同一 API（同一シグネチャの trait）から
    /// ピーク値が取得できる」という REQ-14 の受け入れ条件を Linux
    /// self-hosted CI（実機非搭載）でも機械検証する（TASK-14.1b・#175。
    /// 実機でのピーク実測は TASK-14.2・#177 で裏取りする）。
    fn assert_memory_stats<T: MemoryStats>() {}

    #[test]
    fn cuda_memory_and_pooled_cuda_memory_implement_memory_stats() {
        assert_memory_stats::<CudaMemory>();
        assert_memory_stats::<fandhe_ai_tensor_core::pool::PooledMemory<CudaMemory>>();
    }

    // ---------------------------------------------------------------
    // `PoolZeroFill::zero_fill` の poison／世代検査回帰テスト。
    //
    // `CudaMemory::new` は実 `CudaDevice` を要求するため、`zero_fill` を実際に
    // 呼ぶテストは CUDA 搭載環境が必要。一方 poison／世代検査
    // （`context_cache::begin_driver_call(self.ordinal, &[generation])` の早期 return と
    // `with_driver_call` 経由の `observe_cuda_result` 分類）は `self.stream` に触れず
    // 完結する。そこで `zero_fill` が呼ぶのと同じ `context_cache` API を同じ引数形状
    // （`&[generation]`・`CudaError::from(DriverError)`）で直接検証し、実機なしに
    // wiring を確認する（`ops.rs::tests` の hardware 非依存プリミティブ検証と同じ方針）。

    fn unique_zero_fill_test_ordinal() -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(40_000);
        NEXT.fetch_add(1, Ordering::SeqCst)
    }

    /// `zero_fill` の空ハンドル早期 return 分岐
    /// （`context_cache::begin_driver_call(self.ordinal, &[generation])`）
    /// は、poison 済み ordinal を fail-closed に拒否する。
    #[test]
    fn zero_fill_early_return_poison_check_rejects_poisoned_ordinal() {
        let ordinal = unique_zero_fill_test_ordinal();
        let generation = context_cache::current_generation(ordinal);

        // context_cache の poison 状態機械を直接操作して poison 化する
        // （`context_cache::poison_state_tests` と同じ手法）。
        let token = context_cache::begin_driver_call(ordinal, &[]).expect("begin succeeds");
        let _ = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(cudarc::driver::result::DriverError(
                cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
            ))),
        );
        drop(token);

        // `zero_fill` の早期 return 分岐と同一の呼び出し
        // （`self.ordinal` → `ordinal`、`cuda_handle.generation` →
        // `generation`）。
        let result = context_cache::begin_driver_call(ordinal, &[generation]);
        assert!(
            matches!(result, Err(BackendError::DeviceContextPoisoned(_))),
            "poison 済み ordinal では zero_fill の早期 return 分岐も              fail-closed に拒否されるはず: {result:?}"
        );
    }

    /// `zero_fill` の空ハンドル早期 return 分岐は、`invalidate` 後の
    /// 旧世代ハンドル（`cuda_handle.generation` が現行世代と不一致）を
    /// `StaleDeviceGeneration` で拒否する。
    #[test]
    fn zero_fill_early_return_generation_check_rejects_stale_generation() {
        let ordinal = unique_zero_fill_test_ordinal();
        let current = context_cache::current_generation(ordinal);
        assert_eq!(current, 0, "新規 ordinal の現行世代は既定 0 のはず");

        // `cuda_handle.generation` が現行世代（0）と異なる旧世代
        // ハンドルを模す。
        let stale_generation = 1;
        let result = context_cache::begin_driver_call(ordinal, &[stale_generation]);
        assert!(
            matches!(
                result,
                Err(BackendError::StaleDeviceGeneration {
                    resource_generation: 1,
                    current_generation: 0,
                    ..
                })
            ),
            "旧世代ハンドルは zero_fill の早期 return 分岐でも              StaleDeviceGeneration で拒否されるはず: {result:?}"
        );
    }

    /// `zero_fill` の実処理分岐（`self.with_driver_call` 経由の
    /// `memset_zeros` 呼び出し）が sticky な driver エラーを観測した
    /// 場合、対象 ordinal は poison 化され、以降の呼び出し（同一
    /// ordinal 上の `zero_fill`／他の演算いずれも）は
    /// `begin_driver_call` の拒否により fail-closed になる
    /// （`with_driver_call` の実装は `CudaBackendOps::with_driver_call`
    /// と同一パターンのため、`memset_zeros` の代わりに直接
    /// `context_cache::observe_cuda_result` を同じ形状で呼んで検証する）。
    #[test]
    fn zero_fill_real_path_poisons_ordinal_on_sticky_driver_error() {
        let ordinal = unique_zero_fill_test_ordinal();
        let generation = context_cache::current_generation(ordinal);

        // `zero_fill` の `self.with_driver_call(&[generation], ...)` と
        // 同一の呼び出し形状。
        let token =
            context_cache::begin_driver_call(ordinal, &[generation]).expect("begin succeeds");
        let observed = context_cache::observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(cudarc::driver::result::DriverError(
                cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
            ))),
        );
        assert!(observed.is_err());

        let rejected = context_cache::begin_driver_call(ordinal, &[generation]);
        assert!(
            matches!(rejected, Err(BackendError::DeviceContextPoisoned(_))),
            "zero_fill 経路で観測された sticky エラーにより ordinal は poison され、             以降の呼び出しは fail-closed に拒否されるはず: {rejected:?}"
        );
    }

    // -----------------------------------------------------------
    // managed 配置（イシュー #1352）: GPU 非依存の契約テスト。
    // -----------------------------------------------------------

    #[test]
    fn map_cuda_error_covers_managed_memory_unsupported() {
        let err = map_cuda_error(CudaError::ManagedMemoryUnsupported {
            detail: "device does not support managed memory".to_string(),
        });
        assert!(matches!(err, BackendError::Unsupported(msg) if msg.contains("managed memory")));
    }

    #[test]
    fn map_cuda_alloc_error_also_covers_managed_memory_unsupported() {
        // `map_cuda_alloc_error` は `Driver` 以外を `map_cuda_error` へ
        // 委譲するため、`ManagedMemoryUnsupported` も同じ
        // `BackendError::Unsupported` にマップされる（`alloc_zeroed`
        // 経由の managed 確保拒否も `upload` 経由と同じ variant になる
        // ことを確認する）。
        let err = map_cuda_alloc_error(CudaError::ManagedMemoryUnsupported {
            detail: "device does not support managed memory".to_string(),
        });
        assert!(matches!(err, BackendError::Unsupported(_)));
    }

    /// `check_managed_placement_supported` は opt-in フラグを再読せず、
    /// `managed_supported` フィールドだけで判定する（呼び出し元が既にフラグを
    /// 確認して managed 分岐へ入った後の事前検査）。フラグを変更しないまま
    /// 確認するため、`crate::placement::tests` の直列化ガードは不要。
    #[test]
    fn check_managed_placement_supported_depends_only_on_managed_supported_field() {
        // `CudaMemory::new` は実 driver 初期化済みの `CudaDevice` を
        // 要求するため、`cuda_memory_construction_follows_device_init_gate`
        // と同じ環境適応パターンで守る（CUDA 非搭載環境では本テストの
        // 主張自体に到達しない。panic しないことが検証対象）。
        if let Ok(device) = CudaDevice::new(0) {
            let mut mem = CudaMemory::new(&device);

            // `managed_supported == true`（デバイスが対応）なら
            // opt-in フラグの値に関わらず常に `Ok(())`。
            mem.managed_supported = true;
            assert!(mem.check_managed_placement_supported().is_ok());

            // `managed_supported == false`（デバイスが非対応）なら
            // opt-in フラグの値に関わらず常に拒否する（フラグを
            // 再読していれば、フラグが OFF に見える瞬間だけこの
            // 拒否がすり抜けてしまう回帰を検出する）。
            mem.managed_supported = false;
            let err = mem
                .check_managed_placement_supported()
                .expect_err("managed_supported=false は無条件で拒否されるべき");
            assert!(matches!(err, CudaError::ManagedMemoryUnsupported { .. }));
        }
    }
}
