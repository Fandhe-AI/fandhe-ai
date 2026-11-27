//! デバイス常駐バッファとメモリ操作抽象（TASK-1.9b・#45）。
//!
//! TASK-1.9a（#44）で `device::DeviceProvider`（デバイス列挙・選択）を
//! 追加したのに続き、本モジュールは「確保・アップロード・ダウンロード・
//! 解放」の共通抽象を提供する。`docs/public-api-design.md` §4.2 が指摘する
//! 課題（各バックエンドの GEMM 実装内部（`backend-cuda/src/gemm.rs` の
//! `clone_htod`/`alloc_zeros`/`clone_dtoh`、`backend-metal/src/buffer.rs` の
//! `MetalBuffer`）にホスト⇔デバイス転送が埋め込まれ、演算ごとにホスト
//! 往復が発生する構造）を解消する土台として、`backend-cpu`/`backend-cuda`/
//! `backend-metal` が共通実装する [`MemoryOps`] トレイトと、その戻り値
//! である [`DeviceBuffer`] を定義する。カーネルディスパッチ本体
//! （`BackendOps`。§4.2）は TASK-1.9c（#46）のスコープ。当初 `MemoryOps` は
//! `BackendOps` の supertrait にする想定だったが、`BackendOps` は
//! crates.io 公開済み trait（`fandhe-ai-tensor-core`）であり supertrait 化は
//! 既存実装のコンパイルを壊す破壊的変更となるため不採用と確定した
//! （イシュー #935・`docs/device-resident-update-design.md` §3.1）。代わりに
//! `BackendOps::memory_ops(&self) -> Option<&dyn MemoryOps>`
//! （デフォルト実装 `None`）という非破壊拡張（デフォルトメソッド追加）で
//! 結線する（`backend_ops.rs` 参照）。
//!
//! # 依存逆転構成
//!
//! `device.rs`（#44）と同じ理由（`tensor-core` → `backend-*` の逆依存は
//! 作れない）により、[`DeviceBuffer`] は実データ（CUDA デバイスポインタ・
//! Metal `MTLBuffer` 等）への不透明ハンドルを `Box<dyn BufferHandle>` で
//! 保持する。具体型は各バックエンドクレートが定義し、`downcast_handle`
//! （`Any` ダウンキャスト）経由でのみ自分自身の具体型を取り出す。
//!
//! `BufferHandle: Debug + 'static`（`Any` を直接 supertrait にしない）
//! とし、`as_any()` を明示メソッドとして要求する設計にしている理由:
//! `&dyn BufferHandle` から `&dyn Any` への trait-upcasting coercion は
//! 対応 Rust バージョンに依存する機能であり、ツールチェーンのバージョン
//! ガンブルを避けるため（`Any` を supertrait にすると
//! `downcast_ref::<H>()` を呼ぶ前に `&dyn BufferHandle` → `&dyn Any` の
//! 暗黙変換が必要になり、これは 2024 年時点の安定 Rust では
//! `#[feature(trait_upcasting)]` なしには保証されない）。`as_any()` を
//! 経由すれば変換は各バックエンド実装が持つ具体型のメソッド呼び出しで
//! 完結し、ツールチェーン非依存でダウンキャストできる。
//!
//! # 解放方針（RAII 一本化）
//!
//! 明示 `free()` API は設けない（二重解放・解放漏れの構造的排除）。
//! 各バックエンドの具体ハンドル型が `Drop` で実データを解放する
//! （CUDA: `CudaSlice<f32>` の `Drop` がストリーム上で解放、Metal:
//! `Retained<MTLBuffer>` の `Drop`、CPU: `Vec<f32>` の `Drop`）。
//! `DeviceBuffer` 自体は `Box<dyn BufferHandle>` を所有するのみで、
//! `Drop` を独自実装しない（`Box` の既定 drop 実装が中身の `Drop` を
//! 正しく呼ぶ）。
//!
//! # 空テンソル（numel == 0）の契約
//!
//! `numel() == 0` のバッファは FFI を呼ばず「空ハンドル」（デバイス確保
//! なし）で表現する契約とする。Metal の `MetalBuffer` は zero-length
//! 確保を `MetalError::ZeroLengthAllocation` として拒否し（`buffer.rs`
//! 参照）、CUDA も 0 バイトの `cuMemAlloc` を一部環境の driver が拒否
//! しうる（`backend-cuda/src/gemm.rs` の `k == 0` 早期 return コメント
//! 参照）。この統一契約により、各バックエンドの `MemoryOps` 実装は
//! `numel == 0` を確保・転送呼び出し前の早期 return として扱い、
//! `download` は空 `Tensor` を返す（FFI 経路には一切触れない）。
//!
//! # download の同期契約
//!
//! `download` は復帰時点でホストデータが確定していることを全バックエンド
//! 共通の契約とする。CUDA の `cuMemcpyDtoHAsync`（`clone_dtoh` が内部で
//! 使う。`cudarc-0.19.8/src/driver/safe/core.rs` の `memcpy_dtoh` 実装
//! 参照）は非同期であるため、`backend-cuda::CudaMemory::download` は
//! `clone_dtoh` の直後に `stream.synchronize()` を挟む（既存
//! `backend-cuda/src/gemm.rs` がカーネル起動後の readback で行っている
//! 同期パターンと同じ手順を `download` にも適用する）。
//!
//! # Send/Sync 境界
//!
//! v1 では `DeviceBuffer`/`BufferHandle` に `Send`/`Sync` 境界を要求しない
//! （Metal `Retained<MTLBuffer>` のスレッド安全性を過剰に約束しないため）。
//! 必要になった時点（TASK-1.9c 以降）で再検討する。

use std::any::Any;
use std::fmt;

use crate::device::{BackendError, Device};
use crate::element::Element;
use crate::tensor::Tensor;

/// 各バックエンドが定義する不透明バッファハンドルの共通境界。
///
/// `Debug` を要求するのは診断用（`DeviceBuffer` の `Debug` 導出・エラー
/// メッセージ）。`as_any` はモジュール冒頭コメントのとおり
/// trait-upcasting に依存しないダウンキャスト経路を提供する
/// （実装は各バックエンドの具体型で `fn as_any(&self) -> &dyn Any { self }`
/// の 1 行で済む）。
pub trait BufferHandle: fmt::Debug + 'static {
    /// `downcast_handle` から呼ばれる。実装は常に `self` を返すだけでよい。
    fn as_any(&self) -> &dyn Any;

    /// `as_any` の可変版。`pool::PoolZeroFill::zero_fill`（TASK-#201）が
    /// プールから再利用した直後（まだ他に共有されていない排他所有の
    /// 段階）のバッファへ書き込むために使う。実装は `as_any` と同じく
    /// 常に `self` を返すだけでよい（この可変アクセス経路のみで
    /// ゼロ初期化を行い、FFI 境界以外での新規 `unsafe` 追加を避ける。
    /// `.claude/rules/coding-rust.md`「`unsafe` は FFI 境界等の必要
    /// 最小限に留める」方針）。
    ///
    /// # 破壊的変更（TASK-#201・workspace 0.2.0 → 0.3.0）
    ///
    /// 本メソッドは workspace 内 3 バックエンド（`backend-cpu`／
    /// `backend-cuda`／`backend-metal`）向けに追加した必須メソッドだが、
    /// `BufferHandle` はワークスペース外の実装者にも公開されている
    /// trait であるため、追加自体は SemVer 上の破壊的変更
    /// （既存の `as_any` のみの実装はこのままではコンパイル不能になる）。
    /// 移行を強制せず既存実装のビルドを継続させるため、下記の既定実装
    /// （`unimplemented!` で panic）を用意した。既定実装のままだと
    /// プールのゼロ初期化経路（`pool::PoolZeroFill::zero_fill` 経由の
    /// `PooledMemory`）を通した瞬間に panic するため、プール機構を
    /// 使うバックエンド実装者は必ず `self` を返す 1 行実装で上書きする
    /// こと（`crates/backend-cpu/src/memory.rs`／`backend-cuda/src/memory.rs`／
    /// `backend-metal/src/memory.rs` の実装を参照）。
    fn as_any_mut(&mut self) -> &mut dyn Any {
        unimplemented!(
            "BufferHandle::as_any_mut に既定実装（panic）以外の実装がありません。\
             このバッファ型をプール経由（pool::PooledMemory）で使う場合は、\
             `fn as_any_mut(&mut self) -> &mut dyn Any {{ self }}` を実装してください \
             （tensor-core 0.2.0 → 0.3.0 の破壊的変更。crates/tensor-core/src/buffer.rs 参照）。"
        )
    }

    /// プール（`pool::PooledMemory`）が drop 時に内部ハンドルを回収するハンドルなら `true`
    /// （イシュー #3672・codex P1）。`PooledBufferHandle` は `as_any_mut` を内部ハンドルへ
    /// 転送するため、`download_owned` が Vec を移すと抜け殻がプールへ戻り、次の同サイズ
    /// `alloc_zeroed` が空の実体を返してしまう。所有権を奪う最適化はこれが `false` の
    /// ハンドルに限る。既定は `false`（既存実装への非破壊拡張）。
    fn is_pool_owned(&self) -> bool {
        false
    }
}

/// デバイス上に確保されたバッファへのハンドル。
///
/// `device`/`shape` はメタデータとして `tensor-core`/backend 入口から
/// 直接参照できるが、実データは `handle`（`Box<dyn BufferHandle>`）の
/// 内部に閉じ込められ、具体型は `downcast_handle` を呼んだバックエンド
/// 自身のみが取り出せる。`T: Element` は `docs/public-api-design.md`
/// §4.2 のシグネチャをそのまま維持するための型パラメータであり、
/// `handle` 自体は要素型を持たない（`PhantomData<T>` で型情報のみ保持）。
#[derive(Debug)]
pub struct DeviceBuffer<T: Element> {
    device: Device,
    shape: Vec<usize>,
    handle: Box<dyn BufferHandle>,
    /// このバッファを確保した時点の、対象デバイス（`device`）の世代
    /// （イシュー #1013・`docs/backend-cuda-async-execution-design.md`
    /// §9 item 7）。CUDA の `context_cache` が ordinal ごとに管理する
    /// 世代カウンタと突き合わせ、`invalidate`（poison からの復旧）で
    /// 再生成された後の新世代に対して旧世代のバッファが誤って使われる
    /// ことを演算入口で検出するために使う。CPU／Metal は poison/
    /// invalidate の概念を持たないため常に `0`（`new()` の既定）のままで
    /// 意味を持たず、検査自体も CUDA 経路でのみ行われる
    /// （`DeviceMismatch` 検査が先行するため他バックエンドの `DeviceBuffer`
    /// が誤って世代検査に到達することはない）。
    generation: u64,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Element> DeviceBuffer<T> {
    /// 新規 `DeviceBuffer` を構築する。バックエンド実装（`CpuMemory`／
    /// `CudaMemory`／`MetalMemory` の `MemoryOps` 実装）の `alloc_zeroed`／
    /// `upload` から呼ばれる、具体ハンドルを持つバックエンド専用の構築
    /// 入口（`tensor-core`/backend 入口の他コードから直接構築しない）。
    ///
    /// `generation` は `0`（世代検査を行わないバックエンド向けの既定値。
    /// CUDA は世代追従が必要な構築経路で [`Self::new_with_generation`]
    /// を使う）。
    pub fn new(device: Device, shape: Vec<usize>, handle: Box<dyn BufferHandle>) -> Self {
        Self {
            device,
            shape,
            handle,
            generation: 0,
            _marker: std::marker::PhantomData,
        }
    }

    /// `generation` を明示指定して構築する（イシュー #1013）。
    ///
    /// CUDA の `CudaMemory::upload_inner`／`alloc_zeroed_inner` が、構築
    /// 時点の `context_cache::current_generation(ordinal)` を刻印するために
    /// 使う。他バックエンドは世代検査を行わないため通常 [`Self::new`]
    /// （`generation = 0`）で足りる。
    pub fn new_with_generation(
        device: Device,
        shape: Vec<usize>,
        handle: Box<dyn BufferHandle>,
        generation: u64,
    ) -> Self {
        Self {
            device,
            shape,
            handle,
            generation,
            _marker: std::marker::PhantomData,
        }
    }

    /// このバッファが刻印している世代（[`Self::new_with_generation`]
    /// 参照）。
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// このバッファが属するデバイス。
    pub fn device(&self) -> Device {
        self.device
    }

    /// shape（各軸のサイズ）。
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// 全要素数。
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// 要素数を変えずに shape のメタデータだけを付け替える（イシュー #4491）。
    ///
    /// 常駐学習チェーン（`autodiff::optim::device_store::train_chain`）が、系列入力 `[B, L, d]` を
    /// 行空間 `[B*L, d]` へ平坦化して通す際、shape 完全一致を要求する部品（MSE の `pred`／`target`）へ
    /// 所有バッファを渡す間だけ使う。データの移動・コピーはなく、handle・device・generation は不変
    /// （行優先なので `[B, L, d]` と `[B*L, d]` は同じメモリ配置）。要素数（`checked_mul`）が現在の
    /// 要素数と一致しないとき、または overflow したときは [`BackendError::InvalidArgument`] を返し、
    /// `self` を変えない。
    pub fn reshape_in_place(&mut self, shape: &[usize]) -> Result<(), BackendError> {
        let new_numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "DeviceBuffer::reshape_in_place: element count of shape {shape:?} overflows usize"
                ))
            })?;
        if new_numel != self.numel() {
            return Err(BackendError::InvalidArgument(format!(
                "DeviceBuffer::reshape_in_place: shape {shape:?} has {new_numel} elements but the \
                 buffer (shape {:?}) has {}",
                self.shape,
                self.numel()
            )));
        }
        self.shape = shape.to_vec();
        Ok(())
    }

    /// 要素数が 0 か判定する（モジュール冒頭「空テンソルの契約」参照。
    /// `clippy::len_without_is_empty` 対応として `numel`/`is_empty` の
    /// ペアで公開する。`MetalBuffer::is_empty`（`backend-metal/src/buffer.rs`）
    /// と同じ設計判断）。
    pub fn is_empty(&self) -> bool {
        self.numel() == 0
    }

    /// バックエンド自身の具体ハンドル型 `H` へダウンキャストする。
    ///
    /// `H` が `handle` の実型と一致しない場合（他バックエンドの
    /// `DeviceBuffer` を誤って渡した等）は `None` を返す（`unwrap`/
    /// `expect` を要求しない。呼び出し元は `BackendError::DeviceMismatch`
    /// 等へ変換する想定）。
    pub fn downcast_handle<H: BufferHandle>(&self) -> Option<&H> {
        self.handle.as_any().downcast_ref::<H>()
    }

    /// `downcast_handle` の可変版（イシュー #935・
    /// `docs/device-resident-update-design.md` §3.1）。
    ///
    /// `BackendOps::sgd_step_device`（`backend_ops.rs`）の 3 バックエンド
    /// 実装が、呼び出し元から渡された `&mut DeviceBuffer<f32>`（param・
    /// velocity）を自分自身の具体ハンドル型（`CpuBufferHandle`／
    /// `CudaBufferHandle`／`MetalBufferHandle`）へ可変ダウンキャストし、
    /// 中身を in-place で書き換えるために使う唯一の経路。`H` が `handle`
    /// の実型と一致しない場合は `None`（他バックエンドの `DeviceBuffer`
    /// を誤って渡した等。`downcast_handle` と同じ契約）。
    pub fn downcast_handle_mut<H: BufferHandle>(&mut self) -> Option<&mut H> {
        self.handle.as_any_mut().downcast_mut::<H>()
    }

    /// 内部ハンドルがプール回収対象か（[`BufferHandle::is_pool_owned`]）。
    /// 所有権を奪う `download_owned` 実装が、プール付きバッファではコピーへ退くための判定。
    pub fn is_pool_owned(&self) -> bool {
        self.handle.is_pool_owned()
    }

    /// 内部ハンドルの所有権を取り出す（`downcast_handle` は参照しか返さない）。
    ///
    /// `pool`（TASK-#201）が確保直後の `DeviceBuffer` を `PooledBufferHandle`
    /// で包み直す（返却時にプールへ戻せるようにする）ために所有権移転が
    /// 必要であり、そのための唯一の入口として `pub(crate)` 限定で追加する。
    /// `tensor-core` の外からハンドルの所有権を直接奪える一般公開 API には
    /// しない（本モジュール冒頭「解放方針（RAII 一本化）」を壊さないため、
    /// 呼び出し元は取り出した `Box<dyn BufferHandle>` を必ず別の
    /// `DeviceBuffer`／`BufferHandle` 実装（`PooledBufferHandle` 等）に
    /// 移し替え、解放責務を引き継ぐことを前提とする）。
    pub(crate) fn into_handle(self) -> Box<dyn BufferHandle> {
        self.handle
    }
}

/// 連結（フラット）デバイスバッファ内の 1 パラメータ分を指す、コピー
/// なしの軽量ビュー（イシュー #1022／#1023「R3: 要素オフセット付き
/// 常駐ビュー」設計。`docs/device-resident-update-design.md` 追補
/// 参照。candle の `Storage` + `Layout`（offset 保持）と同じ発想）。
///
/// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore` は全
/// パラメータを 1 本の連結 `DeviceBuffer<f32>`（イシュー #1023）として
/// 常駐させる。`BackendOps::gemm_resident_rhs`／`gemm_resident_lhs`
/// （常駐 weight／bias を forward/backward の VJP へ渡す）はパラメータ
/// 単位の shape を必要とするため、連結バッファのどの要素範囲が
/// 当該パラメータかを表す本ビュー型を介して受け渡す。実データは一切
/// コピーしない（`buffer` への参照のみを保持する）。
///
/// `offset`／`shape` は要素単位（バイト単位ではない）。バイト単位への
/// 変換はバックエンド実装側の責務（例: Metal の `setBuffer:offset:` は
/// バイトオフセットを要求するため `offset * size_of::<f32>()` へ変換
/// する。`backend-metal::ops` 参照）。
#[derive(Debug, Clone, Copy)]
pub struct DeviceBufferView<'a> {
    buffer: &'a DeviceBuffer<f32>,
    offset: usize,
    shape: &'a [usize],
    /// 構築時に `checked_mul` で検証済みの `shape` の積。`numel()` はこれを
    /// 返し、未検査の積を再計算しない（release ビルドでの折り返しによる
    /// 境界検査迂回の再発防止。PR #1059 codex-review P0）。
    numel: usize,
}

impl<'a> DeviceBufferView<'a> {
    /// `buffer` の `[offset, offset + shape.iter().product())` 範囲を
    /// 指すビューを構築する。範囲が `buffer` の要素数を超える場合は
    /// 本番経路で panic させず [`BackendError::InvalidArgument`] を返す
    /// （fail-closed。`.claude/rules/coding-rust.md`「本番経路で
    /// `unwrap()`/`expect()` を使わない」・REQ-8 の境界検査契約）。
    pub fn new(
        buffer: &'a DeviceBuffer<f32>,
        offset: usize,
        shape: &'a [usize],
    ) -> Result<Self, BackendError> {
        // shape の積は `checked_mul` で求める。未検査の `product()` は release
        // ビルドで折り返し、巨大な論理 shape と小さな実バッファのビューが
        // 境界検査を通過してしまう（REQ-8 手動境界チェックの欠落。
        // PR #1059 codex-review P0）。
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidArgument(format!(
                    "DeviceBufferView::new: shape {shape:?} の要素数が usize を超える"
                ))
            })?;
        let end = offset.checked_add(numel).ok_or_else(|| {
            BackendError::InvalidArgument(
                "DeviceBufferView::new: offset + numel overflows usize".to_string(),
            )
        })?;
        if end > buffer.numel() {
            return Err(BackendError::InvalidArgument(format!(
                "DeviceBufferView::new: view range [{offset}, {end}) exceeds backing buffer \
                 length ({})",
                buffer.numel()
            )));
        }
        Ok(Self {
            buffer,
            offset,
            shape,
            numel,
        })
    }

    /// 元となる連結バッファへの参照。バックエンド実装が具体ハンドル型へ
    /// `downcast_handle` するために使う。
    pub fn buffer(&self) -> &'a DeviceBuffer<f32> {
        self.buffer
    }

    /// 連結バッファ内での先頭要素位置（要素単位）。
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// このビューが表すパラメータの shape。
    pub fn shape(&self) -> &'a [usize] {
        self.shape
    }

    /// このビューの要素数（構築時に検証済みの `shape` の積）。
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// このビューが属するデバイス（元バッファと同一）。
    pub fn device(&self) -> Device {
        self.buffer.device()
    }
}

/// 各バックエンド（CPU/CUDA/Metal）が実装するメモリ操作の共通入口
/// （`docs/public-api-design.md` §4.2 の `upload`/`download` を土台に、
/// `alloc_zeroed` を追加した v1・f32 固定版）。
///
/// object-safe に設計している（`device::DeviceProvider` と同じく `&dyn
/// MemoryOps` として扱える）。TASK-1.9c（#46）の `BackendOps` はこれを
/// supertrait として拡張し、カーネルディスパッチ（`gemm`/`add`/... ）を
/// 追加する想定。
///
/// f32 固定である理由: `docs/public-api-design.md` §4.2「`BackendOps` が
/// f32 専用である理由」と同じ（PoC-v2-5 実測 API が f32 のみ）。GPU 推論
/// で使う `half::f16` 経路の入口設計は TASK-1.9 実装時の決定事項として
/// 未決（§6-8）であり、本イシューのスコープ外として記録する
/// （`.claude/rules/out-of-scope-tracking.md`）。
pub trait MemoryOps {
    /// `shape` 分のゼロ初期化されたデバイスバッファを確保する。
    /// `numel() == 0` の場合は FFI を呼ばず空ハンドルを返す
    /// （モジュール冒頭「空テンソルの契約」参照）。
    fn alloc_zeroed(&self, shape: &[usize]) -> Result<DeviceBuffer<f32>, BackendError>;

    /// ホスト常駐の `tensor` をデバイスへアップロードする。
    ///
    /// 非 contiguous な `tensor`（`transpose`/`narrow` 後の view）は
    /// 内部で `tensor.contiguous()` により実体化してから転送する
    /// （`upload` はそもそもコピーを伴う明示 API であり、
    /// `docs/public-api-design.md` §2.2.1 の「暗黙コピー禁止」論点
    /// （`reshape` の非 contiguous ケース）とは別枠。`reshape` は
    /// zero-copy が期待される API のため暗黙コピーを避けるが、`upload`
    /// はホスト→デバイスの実データ転送そのものであるため、この契約とは
    /// 衝突しない）。
    fn upload(&self, tensor: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError>;

    /// デバイス常駐の `buffer` をホストへダウンロードする。
    ///
    /// 復帰時点でホストデータが確定していることを全バックエンド共通の
    /// 契約とする（モジュール冒頭「download の同期契約」参照）。
    /// `numel() == 0` の場合は FFI を呼ばず空 `Tensor` を返す。
    fn download(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError>;

    /// 複数の `buffers` を、**可能なら 1 回の同期**でまとめてホストへダウンロードする
    /// （イシュー #4376。決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の「正常終了時の
    /// ホスト待ち ≤ 1」。`fit_on` の終了時にパラメータと Adam の `m`・`v` を取り出すために使う）。
    ///
    /// 戻り値は `buffers` と同じ順序・同じ個数で、各要素は [`Self::download`] と同じ内容。
    /// 復帰時点でホストデータが確定している契約も同じ。空スライスは空の `Vec`。
    ///
    /// # デフォルト実装
    ///
    /// `download` の逐次呼び出し（後方互換。同期点の数は `buffers.len()` になりうる）。
    /// 「全バッファの読み出しを発行してから 1 回だけ待つ」ことができるバックエンドが上書きする
    /// （object-safe な非破壊拡張。`download_owned` と同じ流儀）。
    fn download_many(
        &self,
        buffers: &[&DeviceBuffer<f32>],
    ) -> Result<Vec<Tensor<f32>>, BackendError> {
        buffers.iter().map(|b| self.download(b)).collect()
    }

    /// `buffer` を所有権ごと受け取ってホストへダウンロードする（イシュー #3672）。
    ///
    /// 呼び出し元が以後バッファを使わないとき、コピーを省けるバックエンド（CPU は
    /// ホストの `Vec` をそのまま `Tensor` へ移せる）が上書きする入口。同期契約は
    /// [`Self::download`] と同じで、復帰時点でホストデータが確定している。
    /// 呼び出し元は autodiff の `matmul_resident`（#3646 §9.7 で `download` の
    /// コピーが N=4096 の reuse 逆転の主因と帰属。所有者判断は §9.5）。
    ///
    /// # デフォルト実装
    ///
    /// `self.download(&buffer)` へ委譲し、その後 `buffer` を drop する。
    /// 「download → バッファの drop」という従来の順序と同じため、CUDA・Metal 等の
    /// 挙動は変わらない（`upload_into`・`with_host_view` と同じ既定実装つきの
    /// 非破壊拡張。object-safe）。
    fn download_owned(&self, buffer: DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
        self.download(&buffer)
    }

    /// ホスト常駐の `tensor` を、既存の `dst`（呼び出し元が既に確保済みの
    /// デバイスバッファ）の `dst_offset` 要素目から H2D 転送する（イシュー
    /// #1212・`docs/device-resident-update-design.md` 追補）。
    ///
    /// [`Self::upload`] が毎回新規 `DeviceBuffer` を確保するのに対し、
    /// 本メソッドは `fandhe_ai_autodiff::optim::device_store::
    /// DeviceParamStore` が保持する grad staging バッファ（全パラメータ
    /// 連結。イシュー #1023）へ、host 常駐の 1 パラメータぶんの勾配だけを
    /// 直接書き込むために使う（bias 等、デバイス側で直接計算できない
    /// 勾配の分だけ upload すればよく、`step()` が全パラメータぶんを
    /// 都度 1 個の巨大バッファへ再確保・再 upload する必要がなくなる）。
    ///
    /// 非 contiguous な `tensor` は [`Self::upload`] と同じく内部で
    /// `tensor.contiguous()` してから転送する。`dst_offset + tensor.numel()`
    /// は `dst.numel()` 以内であることを検査し（`checked_add` による
    /// オーバーフロー検査を含む）、範囲外は [`BackendError::InvalidArgument`]
    /// （REQ-8「カーネル側の手動境界チェックを省略しない」・OWASP A03。
    /// `dst.device()` が `self` のデバイスと一致しない場合は
    /// [`BackendError::DeviceMismatch`]）。
    ///
    /// # デフォルト実装
    ///
    /// 非破壊拡張（`BackendOps::gemm_fp32_strict_into` と同じパターン）。
    /// 既定は [`BackendError::Unsupported`] を返す fail-safe とし、呼び
    /// 出し元は `Unsupported` のときのみ既存の `upload`（新規確保）＋
    /// 個別カーネル起動の経路へフォールバックする。
    fn upload_into(
        &self,
        _tensor: &Tensor<f32>,
        _dst: &mut DeviceBuffer<f32>,
        _dst_offset: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "upload_into: default fail-safe (no in-place H2D transfer available for this \
             backend)"
                .into(),
        ))
    }

    /// `buffer` の内容をホスト可視の `&[f32]` として `f` に借用させる
    /// （イシュー #1335・`docs/public-api-design.md` §4.2）。
    ///
    /// `Var::host_view`／`Tensor::host_slice`（`autodiff`／`facade`
    /// レイヤーの borrowed view API。本メソッドは backend レイヤーの
    /// 対応物）の内部実装で使う想定の非破壊拡張。**復帰時点でデバイス側
    /// の書き込みが完了していることを全バックエンド共通の契約とする**
    /// （[`Self::download`] の同期契約と同一。Metal 実装は
    /// `synchronize()` 後に `contents()` を直接借用しコピーを介さない
    /// ことで `download` 経由の既定実装よりホストコピーを 1 回省く。
    /// CPU 実装は既存ホストバッファをそのまま借用する。CUDA は本
    /// メソッドを上書きしない限り既定実装のまま——pinned host バッファ
    /// 経由の借用化はイシュー #1336 のスコープ）。
    ///
    /// **呼び出し元契約（P0 是正・codex-review 指摘・イシュー #1335）**:
    /// `f` は `buffer` への借用が生存する区間そのものであるため、`f`
    /// の内部で同じ `buffer`（またはそのハンドルが指す同一デバイス
    /// メモリ）へ書き込みを行う操作（GPU dispatch の再発行・`upload`
    /// 等）を呼び出してはならない。呼ぶと実装（Metal は
    /// `MetalBuffer::as_host_slice` の `unsafe fn` 契約、CPU は
    /// `CpuBufferHandle::data` への同時書き込み）の前提が破れ、共有
    /// 参照の不変条件違反（未定義動作）になりうる。
    ///
    /// # なぜクロージャ方式か（`R` を返さず `FnMut(&[f32])` を渡す形）
    ///
    /// 借用の寿命をクロージャ実行区間に閉じることで、CUDA pinned
    /// キャッシュのように内部で `Mutex` 等のガードを取る実装が
    /// 自己参照 guard 型を新設せずに済む（イシュー #1336 で解消予定の
    /// 制約を先取りして本トレイトの形を決めている）。また、ジェネリック
    /// 戻り値 `R` を持つメソッドは object-safe でなく
    /// `BackendOps::memory_ops(&self) -> Option<&dyn MemoryOps>`
    /// （モジュール冒頭コメント参照）が返す `&dyn MemoryOps` から呼び
    /// 出せなくなるため、戻り値なし（結果はクロージャ側で外部変数へ
    /// 書き出す形で捕捉する）にして object-safety を保つ。
    ///
    /// # デフォルト実装
    ///
    /// [`Self::download`] を経由するフェイルセーフ実装（`download` は
    /// 常に contiguous な `Tensor` を返す契約のため `as_slice()` は
    /// 必ず `Some` になるが、防御的に `unwrap_or(&[])` で空スライスへ
    /// フォールバックする）。
    fn with_host_view(
        &self,
        buffer: &DeviceBuffer<f32>,
        f: &mut dyn FnMut(&[f32]),
    ) -> Result<(), BackendError> {
        let tensor = self.download(buffer)?;
        f(tensor.as_slice().unwrap_or(&[]));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    /// テスト専用のモックハンドル。`drop_count` を通じて `Drop` が
    /// 何回呼ばれたかを検証する（RAII 一本化方針の受け入れ条件検証。
    /// `Rc<Cell<usize>>` はシングルスレッドテストで十分なため
    /// `Send`/`Sync` を要求しない設計判断（モジュール冒頭コメント）と
    /// 整合する）。
    #[derive(Debug)]
    struct MockHandle {
        drop_count: Rc<Cell<usize>>,
        payload: Vec<f32>,
    }

    impl BufferHandle for MockHandle {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    impl Drop for MockHandle {
        fn drop(&mut self) {
            self.drop_count.set(self.drop_count.get() + 1);
        }
    }

    /// 他バックエンドを模した無関係なハンドル型（downcast 失敗系の検証用）。
    #[derive(Debug)]
    struct OtherHandle;

    impl BufferHandle for OtherHandle {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn mock_buf(shape: Vec<usize>, generation: u64) -> DeviceBuffer<f32> {
        let n: usize = shape.iter().product();
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: vec![1.0; n],
        });
        DeviceBuffer::new_with_generation(Device::Cpu, shape, handle, generation)
    }

    #[test]
    fn reshape_in_place_changes_only_the_shape_metadata() {
        let mut buf = mock_buf(vec![2, 3, 4], 7);
        buf.reshape_in_place(&[6, 4]).unwrap();
        assert_eq!(buf.shape(), &[6, 4]);
        assert_eq!(buf.numel(), 24);
        assert_eq!(buf.generation(), 7);
        assert_eq!(buf.device(), Device::Cpu);
        let h = buf.downcast_handle::<MockHandle>().unwrap();
        assert_eq!(h.payload.len(), 24);
        // 戻す方向と rank 0 / [1] の往復。
        buf.reshape_in_place(&[2, 3, 4]).unwrap();
        assert_eq!(buf.shape(), &[2, 3, 4]);
        let mut scalar = mock_buf(vec![], 0);
        scalar.reshape_in_place(&[1]).unwrap();
        assert_eq!(scalar.shape(), &[1]);
        scalar.reshape_in_place(&[]).unwrap();
        assert_eq!(scalar.shape(), &[] as &[usize]);
    }

    #[test]
    fn reshape_in_place_rejects_numel_mismatch_and_overflow_without_changing_self() {
        let mut buf = mock_buf(vec![2, 3], 0);
        assert!(matches!(
            buf.reshape_in_place(&[7]),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            buf.reshape_in_place(&[usize::MAX, 2]),
            Err(BackendError::InvalidArgument(_))
        ));
        assert_eq!(buf.shape(), &[2, 3]);
    }

    #[test]
    fn shape_numel_and_device_accessors() {
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![2, 3], handle);

        assert_eq!(buf.device(), Device::Cpu);
        assert_eq!(buf.shape(), &[2, 3]);
        assert_eq!(buf.numel(), 6);
        assert!(!buf.is_empty());
    }

    #[test]
    fn device_buffer_view_rejects_shape_numel_overflow() {
        // shape の積が usize を超える場合、未検査の product() は release
        // ビルドで折り返して境界検査を迂回しうる（PR #1059 codex-review P0）。
        // checked_mul により InvalidArgument で拒否されることを確認する。
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: vec![0.0; 4],
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![4], handle);
        // usize::MAX × 2 は必ずオーバーフローし、折り返せば偶数の小さな値になりうる
        let shape = [usize::MAX, 2];
        let err = DeviceBufferView::new(&buf, 0, &shape).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
        // 折り返しが 0 になる組合せ（2^32 × 2^32 = 2^64 → 0）も拒否する
        let shape = [1usize << 32, 1usize << 32];
        let err = DeviceBufferView::new(&buf, 0, &shape).unwrap_err();
        assert!(matches!(err, BackendError::InvalidArgument(_)), "{err:?}");
    }

    #[test]
    fn device_buffer_view_numel_matches_validated_product() {
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: vec![0.0; 6],
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![6], handle);
        let shape = [2usize, 2];
        let view = DeviceBufferView::new(&buf, 2, &shape).unwrap();
        assert_eq!(view.numel(), 4);
        assert_eq!(view.offset(), 2);
        // 範囲超過（2 + 5 > 6）は拒否
        let shape = [5usize];
        assert!(DeviceBufferView::new(&buf, 2, &shape).is_err());
    }

    #[test]
    fn empty_shape_buffer_reports_zero_numel() {
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: Vec::new(),
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![0, 3], handle);

        assert_eq!(buf.numel(), 0);
        assert!(buf.is_empty());
    }

    #[test]
    fn downcast_handle_succeeds_for_matching_type() {
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::new(Cell::new(0)),
            payload: vec![42.0],
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![1], handle);

        let downcast = buf.downcast_handle::<MockHandle>();
        assert!(downcast.is_some());
        assert_eq!(downcast.unwrap().payload, vec![42.0]);
    }

    #[test]
    fn downcast_handle_fails_for_mismatched_type() {
        let handle: Box<dyn BufferHandle> = Box::new(OtherHandle);
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![1], handle);

        assert!(buf.downcast_handle::<MockHandle>().is_none());
    }

    #[test]
    fn drop_releases_handle_exactly_once() {
        let counter = Rc::new(Cell::new(0));
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::clone(&counter),
            payload: vec![1.0; 16],
        });
        let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, vec![16], handle);

        assert_eq!(counter.get(), 0, "構築直後はまだ drop されていない");
        drop(buf);
        assert_eq!(
            counter.get(),
            1,
            "DeviceBuffer の drop は内部ハンドルを 1 回だけ解放する"
        );
    }

    /// 受け入れ条件「各バックエンドで確保・転送・解放がリークなく動作する」
    /// の tensor-core 側の受け皿: N 回の確保→解放サイクル（空テンソルを
    /// 含む）で、都度ちょうど 1 回だけ `Drop` が呼ばれ、カウンタが
    /// 単調に増加することを検証する（実機依存の CUDA/Metal リーク検証
    /// （`#[ignore]` 分離。計画 §6 参照）を補う、環境非依存の解放回数検証）。
    #[test]
    fn repeated_alloc_drop_cycles_release_every_handle_exactly_once() {
        let counter = Rc::new(Cell::new(0));
        for i in 0..50 {
            // 偶数回は空テンソル（numel == 0）の解放経路も同じ counter で
            // 検証する（モジュール冒頭「空テンソルの契約」の解放側カバー）。
            let (shape, payload) = if i % 2 == 0 {
                (vec![0], Vec::new())
            } else {
                (vec![4], vec![0.0f32; 4])
            };
            let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
                drop_count: Rc::clone(&counter),
                payload,
            });
            let buf: DeviceBuffer<f32> = DeviceBuffer::new(Device::Cpu, shape, handle);
            drop(buf);
            assert_eq!(counter.get(), i + 1, "サイクル {i} 回目で解放回数がずれた");
        }
        assert_eq!(counter.get(), 50);
    }

    /// `download_owned` の既定実装が `download` へ委譲し、その後バッファを drop する（#3672）。
    #[test]
    fn download_owned_default_delegates_to_download_then_drops() {
        struct Mem {
            calls: Cell<usize>,
        }
        impl MemoryOps for Mem {
            fn alloc_zeroed(&self, _: &[usize]) -> Result<DeviceBuffer<f32>, BackendError> {
                Err(BackendError::Unsupported("test".into()))
            }
            fn upload(&self, _: &Tensor<f32>) -> Result<DeviceBuffer<f32>, BackendError> {
                Err(BackendError::Unsupported("test".into()))
            }
            fn download(&self, buffer: &DeviceBuffer<f32>) -> Result<Tensor<f32>, BackendError> {
                self.calls.set(self.calls.get() + 1);
                let h = buffer
                    .downcast_handle::<MockHandle>()
                    .ok_or(BackendError::DeviceMismatch)?;
                Tensor::new(h.payload.clone(), buffer.shape()).map_err(BackendError::ShapeMismatch)
            }
        }
        let counter = Rc::new(Cell::new(0));
        let handle: Box<dyn BufferHandle> = Box::new(MockHandle {
            drop_count: Rc::clone(&counter),
            payload: vec![1.0, -0.0, 3.5, f32::NAN],
        });
        let buf = DeviceBuffer::<f32>::new(Device::Cpu, vec![2, 2], handle);
        let mem = Mem {
            calls: Cell::new(0),
        };
        let t = mem.download_owned(buf).unwrap();
        assert_eq!(mem.calls.get(), 1);
        assert_eq!(counter.get(), 1, "復帰時にバッファが drop されているはず");
        let bits: Vec<u32> = t.as_slice().unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits,
            [1.0f32, -0.0, 3.5, f32::NAN]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}
