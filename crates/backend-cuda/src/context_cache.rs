//! CUDA コンテキスト／カーネルスイートのプロセス内キャッシュ
//! （イシュー #929。親: フレームワーク横並びベンチ `docs/perf/
//! oss-gemm-comparison-baseline.md` 等が指摘する「2 回目以降の
//! `tape_for(Device::Cuda(_))` も初期化コストを毎回支払う」固定
//! オーバーヘッドの解消）。
//!
//! # 何をキャッシュするか
//!
//! デバイス層は [`cached_device`] が `ordinal` をキーに
//! [`crate::device::CudaDevice`]（`CudaContext::new`・`default_stream`・
//! name/CC 取得を内包する。`device.rs` 参照）をプロセスワイドに共有する。
//!
//! カーネルスイート層は [`cached_gemm`]／[`cached_elementwise`]／
//! [`cached_rmsnorm`]／[`cached_softmax`] が、それぞれ
//! [`crate::gemm::CudaGemm`]／[`crate::elementwise::CudaElementwise`]／
//! [`crate::rmsnorm::CudaRmsNorm`]／[`crate::softmax::CudaSoftmax`]
//! （いずれも `new` 内で NVRTC コンパイル + `load_module` を複数
//! カーネル分行う。`ops.rs` 冒頭コメント参照）を [`ContextKey`]
//! （ordinal + `CudaContext` の同一性）キーで共有する（`cached_allocator`
//! も同様。単純な `ordinal` キーでは異なる `CudaContext` 間で allocator／
//! スイートを誤って共有しうる欠陥があった。理由は [`ContextKey`] の
//! ドキュメントコメント参照。codex-review 指摘。イシュー #1020 PR
//! #1061）。
//!
//! `ops::CudaBackendOps` は演算メソッド呼び出しごとにこれらを都度構築
//! していた（イシュー #929 実装計画 §2「現状分析」）。本モジュールを
//! 経由させることで、同一プロセス内の 2 回目以降の呼び出しは
//! コンテキスト生成・NVRTC コンパイルを再度支払わない。
//!
//! # fail-fast 契約（エラーはキャッシュしない）
//!
//! ミス時の構築が失敗した場合（driver 不在・範囲外 ordinal・NVRTC
//! コンパイル失敗等）、その `Err` はキャッシュへ格納しない。次回呼び出しは
//! 再度構築を試みる。これにより「driver が後から利用可能になった環境」
//! でも `tape_for(Device::Cuda(_))` は正しく回復する（`device.rs` の
//! panic 回避ゲート方針・REQ-1 の fail-fast 契約と整合）。`CudaDevice::new`
//! 冒頭の `is_culib_present()` プローブは軽量であり、失敗経路の再試行
//! コストは許容範囲（実装計画 §3.1）。
//!
//! # 所有モデル・生存期間
//!
//! `cached_device` は `ordinal`（`usize`）を、それ以外の `cached_gemm`／
//! `cached_elementwise`／`cached_rmsnorm`／`cached_softmax`／`cached_sgd`／
//! `cached_adam`／`cached_allocator` は [`ContextKey`]（ordinal +
//! `CudaContext` の同一性。
//! 理由は [`ContextKey`] のドキュメントコメント参照）をキーとする。
//! `ops::CudaBackendOps` は演算メソッドごとに `Self::device_handle()`
//! （`cached_device` 経由）を毎回取得し直し、呼び出し終了時にローカル
//! 変数を drop する（`ops.rs` 参照）。つまり `cached_device`／
//! `cached_gemm` 等の値を呼び出しをまたいで生かし続けているのは
//! **このキャッシュ自身の `Arc` 保持だけ**であり、これは #929 受け入れ
//! 条件 1（2 回目以降の呼び出しが `CudaContext::new`／NVRTC 初期化を
//! 再度支払わない）を成立させるための意図した設計である。
//!
//! ## eternal 組（`cached_device`／`cached_gemm`／`cached_elementwise`／
//! `cached_rmsnorm`／`cached_softmax`／`cached_sgd`／`cached_adam`）
//!
//! `HashMap<K, Arc<Mutex<Option<Arc<T>>>>>`（外側はエントリ登録専用の
//! 短命ロック、内側はキー単位の single-flight ロック。[`get_or_build`]
//! 参照）を `OnceLock<Mutex<_>>` で保持するプロセスワイド static。エントリは
//! プロセスの生存期間中 evict されない（キーは物理デバイス ordinal
//! （＋実務上ほぼ 1 個に収まる `CudaContext` インスタンス数）で
//! 有界であり、`module_cache.rs::KernelModuleCache`〈shape 特化コンパイル
//! キャッシュ。無限に増えうる key 空間のため LRU 容量上限を持つ〉とは
//! 前提が異なる。本モジュールは常駐させてよい「デバイス数 ×
//! スイート数」個程度の有界エントリのみを扱うため、容量制御・LRU は
//! 不要）。`CudaGemm`／`CudaElementwise`／`CudaRmsNorm`／`CudaSoftmax`／
//! `CudaSgd` の `Arc` はいずれも内部で `Arc<CudaStream>`（延いては
//! `Arc<CudaContext>`）を強参照するため、スイートキャッシュのエントリが
//! 1 つでも生存する限り対応する `CudaContext` は解放されない
//! （`module_cache.rs` の ABA 考察と同型の所有モデル）。この eternal な
//! 保持は「`cached_device` を経由する正準な呼び出し（`ops.rs` が
//! 唯一の呼び出し元）」を前提にしており、その前提の下では有界である。
//!
//! ## `cached_allocator` のみ Weak 参照＋刈り取り
//!
//! [`CudaAllocator`] は上記 eternal 組と異なり、`pub(crate)` な
//! `CudaGemm::new`／`CudaElementwise::new` 等（`gemm.rs`・`elementwise.rs`
//! 参照）の**内部**から `device` を受け取って構築される。これらのコンス
//! トラクタ自体は `context_cache` を経由しない直接呼び出しにも開かれて
//! いるため（`ContextKey` ドキュメントコメントが指す「公開関数の誤用
//! パターン」）、`cached_device` に anchor されない `CudaContext`（＝
//! `CudaDevice::new` を直接呼んで得た使い捨ての context）に対しても
//! `cached_allocator` は呼ばれうる。旧実装は他の eternal 組と同じく
//! `Arc<CudaAllocator>` を永久保持していたため、利用者が
//! `CudaDevice::new`／`CudaGemm::new` を直接繰り返し呼ぶたびに
//! `ContextKey`（ordinal + context ポインタ）が毎回変わり、
//! エントリが際限なく積み上がって当該 `CudaContext`・stream・プール内
//! GPU メモリ（既定最大 128 MiB。`fandhe_ai_tensor_core::pool_core::SizeClassPoolConfig::default()`）が
//! 全ハンドル drop 後も解放されない欠陥があった（codex-review 指摘。
//! イシュー #1020 PR #1061）。
//!
//! このため `cached_allocator` のみ [`get_or_build_weak`] を使い、
//! `HashMap<ContextKey, Arc<Mutex<Option<Weak<CudaAllocator>>>>>` として
//! **`Weak` を保持する**（[`get_or_build`] の `Arc` 保持版とはキャッシュ
//! 本体の型が異なる。[`WeakSingleFlightCache`] 参照）。呼び出し元
//! （`CudaGemm`／`CudaElementwise`／`CudaSoftmax` の `allocator`
//! フィールド〈`CudaRmsNorm`／`CudaSgd` は `allocator` を持たず本キャッシュ
//! を呼ばない。`gemm.rs`／`elementwise.rs`／`softmax.rs` 参照〉、または
//! `ops::CudaBackendOps::
//! release_cached_device_memory`／`device_memory_pool_stats` のローカル
//! 変数）が `Arc<CudaAllocator>` を保持し続ける限りキャッシュヒットし
//! 続ける（正準経路では eternal 組の `CudaGemm` 等が `allocator` を
//! 内部保持し続けるため、実質的に従来同様キャッシュが効き続ける）。
//! 一方、`Arc<CudaAllocator>` を保持する全ハンドルが drop されれば
//! `Weak::upgrade()` が失敗し、次回 `get_or_build_weak` 呼び出し時に
//! 当該エントリを刈り取る（`try_lock` で他スレッドが構築中のエントリを
//! 誤って刈り取らない。[`get_or_build_weak`] 参照）。これにより
//! 「利用者が `CudaAllocator` への全参照を drop すれば対応する
//! `CudaContext`・プールメモリも解放される」ライフサイクル契約になる。
//!
//! # `Mutex` poison
//!
//! `KernelModuleCache`（`module_cache.rs`）と同じ方針で、`Mutex` の
//! poison を [`CudaError::ContextCacheUnavailable`] へ変換し panic
//! させない（本モジュールの臨界区間自体は `unwrap`/`expect` を持たない
//! ため通常到達しない）。呼び出し元（`ops::CudaBackendOps`）はこの
//! エラーをそのまま `BackendError` へ伝播してよい（本キャッシュは純粋な
//! 最適化ではあるが、ロック不能は環境異常を示すため、既存 GEMM 経路
//! 同様に型付きエラーとして呼び出し元へ伝える。キャッシュなしへの
//! 縮退運転は行わない — 縮退させると「毎回フレッシュ構築」に戻り
//! 受け入れ条件 1〈2 回目以降が初期化コストを支払わない〉自体が崩れる
//! ため）。

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use cudarc::driver::CudaFunction;
use fandhe_ai_tensor_core::{ScalarBinaryOp, ScalarOpKind, ScalarUnaryOp};

use crate::device::CudaDevice;
use crate::elementwise::CudaElementwise;
use crate::error::CudaError;
use crate::gemm::CudaGemm;
use crate::nvrtc::compile_ptx;
use crate::pool::CudaAllocator;
use crate::rmsnorm::CudaRmsNorm;
use crate::softmax::CudaSoftmax;

/// コンパイル時アサーション: 本モジュールがキャッシュする全ハンドル型が
/// `Send + Sync` であることを固定する。`OnceLock<Mutex<HashMap<usize,
/// Arc<T>>>>` static 経由で複数スレッドから共有する前提（`Arc<T>` を他
/// スレッドへ渡す・複数スレッドから同時に `&T` で参照する）が成立するには
/// `T: Send + Sync` が必須。`module_cache.rs` が `Arc<CudaModule>` を
/// 同型の static へ既に格納できている実績（cudarc 側の型が Send+Sync で
/// あること）から、本モジュールが束ねる各ハンドル型（内部に
/// `Arc<CudaContext>`／`Arc<CudaStream>`／`CudaFunction` を保持するのみ）
/// も同様に Send+Sync であるはずだが、将来のフィールド追加でこの前提が
/// 崩れた場合にここでコンパイルエラーとして検出する。
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CudaDevice>();
    assert_send_sync::<CudaGemm>();
    assert_send_sync::<CudaElementwise>();
    assert_send_sync::<CudaRmsNorm>();
    assert_send_sync::<CudaSoftmax>();
    assert_send_sync::<CudaAllocator>();
    // イシュー #3203: `CudaMse` は target キャッシュ（`Mutex`）を持つ。
    assert_send_sync::<crate::mse::CudaMse>();
    assert_send_sync::<crate::elementwise::cross_entropy::CudaCrossEntropy>();
    assert_send_sync::<crate::elementwise::softmax_vjp::CudaSoftmaxVjp>();
    assert_send_sync::<crate::elementwise::embedding::CudaEmbedding>();
    assert_send_sync::<crate::linalg::CudaLinalg>();
    assert_send_sync::<crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm>();
    // イシュー #1700: `cached_scalar_unary_kernel`／`cached_scalar_binary_kernel`
    // が `Arc<Mutex<Option<Arc<CudaFunction>>>>` として直接キャッシュする値の
    // Send/Sync をコンパイル時に固定する（既存エントリと同じ意図）。
    assert_send_sync::<CudaFunction>();
};

/// キャッシュキー単位の single-flight ロック。`None` は未構築（または
/// ミスのまま失敗して片付いた状態）、`Some` は構築済みハンドルの共有
/// `Arc`。[`get_or_build`] 参照。
type Slot<T> = Arc<Mutex<Option<Arc<T>>>>;

/// キー `K` をキーとする [`Slot<T>`] のプロセスワイドキャッシュ本体の型
/// エイリアス（clippy `type_complexity` 回避。実体は [`get_or_build`] 冒頭
/// のドキュメント参照）。
///
/// `K` は [`cached_device`] では `usize`（物理デバイス ordinal。この
/// 関数はまだ `CudaContext` が存在しない段階で呼ばれるため ordinal しか
/// キーにできない）、それ以外の `cached_gemm`／`cached_elementwise`／
/// `cached_rmsnorm`／`cached_softmax`／`cached_sgd` では [`ContextKey`]
/// （ordinal + context の同一性）を使う（codex-review 指摘。イシュー
/// #1020 PR #1061。理由は [`ContextKey`] のドキュメントコメント参照）。
/// `cached_allocator` のみ本型ではなく [`WeakSingleFlightCache`] を使う
/// （モジュール冒頭「所有モデル・生存期間」参照）。
type SingleFlightCache<K, T> = Mutex<HashMap<K, Slot<T>>>;

/// `device` を受け取る各 `cached_*` 関数のキャッシュキー。
///
/// `CudaDevice::new`／`CudaGemm::new` 等は `pub` な公開関数であり、
/// `context_cache::cached_device` を経由しない呼び出し元は同一
/// `ordinal` に対して複数の `CudaContext` を生成できてしまう
/// （`ops::CudaBackendOps` は内部で必ず `cached_device` 経由の単一
/// `CudaContext` を使うが、それはこのモジュールの利用者に強制できる
/// 制約ではない）。ordinal のみをキーにすると、後から作られた
/// `CudaContext`／`CudaStream` に基づく演算（カーネル起動）へ、
/// 別の（より先に構築された）`CudaContext` の `CudaAllocator` が
/// 確保した出力バッファを渡してしまい、CUDA context 不一致による
/// 起動失敗・invalid device pointer を招きうる（codex-review 指摘。
/// イシュー #1020 PR #1061 の `context_cache.rs:251` 相当）。
///
/// これを防ぐため、ordinal に加えて `Arc<CudaContext>` の同一性
/// （`Arc::as_ptr` によるポインタ比較。`CudaContext` 自体は `Eq` を
/// 実装しないため、確保元 `Arc` の生存期間中は不変なアドレスを識別子
/// として使う）をキーへ含める。同一 `CudaContext`（＝同一 `Arc` の
/// clone）を共有する呼び出しはヒットし、異なる `CudaContext`（同じ
/// ordinal でも別インスタンス）はミスとして扱われ、それぞれ自分の
/// context に紐づく allocator／スイートを個別に持つ。
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ContextKey {
    ordinal: usize,
    context_ptr: usize,
}

impl ContextKey {
    fn from_device(device: &CudaDevice) -> Self {
        Self {
            ordinal: device.ordinal(),
            context_ptr: Arc::as_ptr(device.context()) as usize,
        }
    }
}

/// `Mutex` guard 取得の共通ヘルパー。poison を
/// [`CudaError::ContextCacheUnavailable`] へ変換する（`module_cache.rs::
/// KernelModuleCache::get`/`insert` と同じ変換方針。panic 経路を持たない
/// `.claude/rules/coding-rust.md`）。
fn lock_cache<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, CudaError> {
    mutex
        .lock()
        .map_err(|e| CudaError::ContextCacheUnavailable {
            detail: format!("context cache mutex poisoned: {e}"),
        })
}

/// `K` キーのプロセスワイド `HashMap<K, Arc<Mutex<Option<Arc<T>>>>>`
/// に対する「ヒットなら clone・ミスなら `build` で構築して登録」の
/// single-flight ロジック（codex-review 指摘。イシュー #929 PR #946）。
/// `K` は呼び出し元により `usize`（ordinal。[`cached_device`]）または
/// [`ContextKey`]（ordinal + context の同一性。それ以外の `cached_*`）
/// を渡す（イシュー #1020 PR #1061 で `usize` 固定からジェネリック化）。
///
/// ロックを 2 階層に分ける: 外側の `cache` Mutex は「`key` に対応する
/// キー単位ロック（`Arc<Mutex<Option<Arc<T>>>>`）を取得・登録する」だけの
/// ごく短い臨界区間に限定し、コストの高い `build`（NVRTC コンパイル等を
/// 含みうる）を実行している間は保持しない（他キーへの同時アクセスを
/// 妨げない）。実際の構築は内側のキー単位 `Mutex` を保持したまま行う
/// ため、同一キーへの並行呼び出しは 2 つ目以降がこのキー単位
/// ロックの取得で待機し、`build` を二重実行しない（旧実装は「先にロック外
/// で `build` し、登録は先着 1 件のみ採用・後着は破棄」という楽観的方式
/// だったため、同一キーへの並行初回呼び出しで `CudaDevice::new`／
/// `CudaGemm::new` 等の NVRTC コンパイルが重複実行されうる欠陥があった。
/// 本方式はキー単位ロックで構築区間そのものを直列化することでこれを防ぐ）。
///
/// `build` の失敗（`Err`）はスロットへ格納せず（`None` のまま）、そのまま
/// 呼び出し元へ伝播する（モジュール冒頭「fail-fast 契約」参照）。次回
/// 呼び出しはキー単位ロックを再度取得できるため `build` を再試行できる。
fn get_or_build<K, T>(
    cache: &SingleFlightCache<K, T>,
    key: K,
    build: impl FnOnce() -> Result<T, CudaError>,
) -> Result<Arc<T>, CudaError>
where
    K: Eq + std::hash::Hash,
{
    let slot = {
        let mut guard = lock_cache(cache)?;
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(None))),
        )
    };

    let mut slot_guard = lock_cache(&slot)?;
    if let Some(existing) = slot_guard.as_ref() {
        return Ok(Arc::clone(existing));
    }
    let built = Arc::new(build()?);
    *slot_guard = Some(Arc::clone(&built));
    Ok(built)
}

/// [`get_or_build_weak`] 用のキー単位 single-flight スロット。`None` は
/// 未構築、`Some` は「直近に構築したハンドルへの `Weak`」（[`get_or_build`]
/// の `Slot<T>` と異なり `Arc` ではなく `Weak` を保持する。モジュール冒頭
/// 「`cached_allocator` のみ Weak 参照＋刈り取り」参照）。
type WeakSlot<T> = Arc<Mutex<Option<Weak<T>>>>;

/// [`cached_allocator`] 専用のプロセスワイドキャッシュ本体の型エイリアス
/// （`SingleFlightCache<K, T>` の `Weak` 保持版）。他の `cached_*` が使う
/// eternal な [`SingleFlightCache`] とは異なり、値を強参照しない
/// （モジュール冒頭「所有モデル・生存期間」参照）。
type WeakSingleFlightCache<K, T> = Mutex<HashMap<K, WeakSlot<T>>>;

/// `cached_allocator` 専用の「ヒットなら `Weak::upgrade`・ミスまたは
/// 死んだエントリなら `build` で再構築」の single-flight ロジック。
/// [`get_or_build`] と 2 階層ロック構成（外側は登録専用の短命ロック、
/// 内側はキー単位ロックで構築区間を直列化）は同一だが、以下 2 点が
/// 異なる:
///
/// - スロットが保持するのは `Arc<T>` ではなく `Weak<T>`（[`WeakSlot`]）
///   であり、呼び出し元が返り値の `Arc<T>`（および内部で `Arc<T>` を
///   保持する `CudaGemm` 等）をすべて drop すれば `T` はキャッシュとは
///   無関係に破棄される。
/// - 外側ロック取得時に「死んだエントリ」（`Weak::upgrade()` が失敗する
///   エントリ）を刈り取る。刈り取りは `try_lock` のみで行い、他スレッドが
///   `build` 実行中で内側ロックを保持しているエントリ（`try_lock` 失敗）
///   は無条件に残す（構築中のエントリを誤って刈り取ると、その構築の
///   `single-flight` 契約〈`get_or_build_single_flights_concurrent_misses`
///   と同型〉が壊れ、並行呼び出しが `build` を二重実行しうる）。走査対象は
///   このキャッシュが実際に持つエントリ数のみであり、モジュール冒頭
///   「所有モデル・生存期間」の想定どおり「デバイス数 × 直接構築の
///   バイパス呼び出し延べ回数」に閉じる（正準経路ではエントリは 1 個の
///   まま増えない）。
///
/// `None`（未構築 or 構築失敗直後）のエントリは刈り取り対象にしない
/// （[`get_or_build`] の同種コメント参照: 外側ロックと内側ロックの間の
/// 短い区間でスロットが `None` のまま他スレッドから観測されうるため、
/// ここで刈り取ると two-thread が同時に `build` を実行する退行になる）。
fn get_or_build_weak<K, T>(
    cache: &WeakSingleFlightCache<K, T>,
    key: K,
    build: impl FnOnce() -> Result<T, CudaError>,
) -> Result<Arc<T>, CudaError>
where
    K: Eq + std::hash::Hash,
{
    let slot = {
        let mut guard = lock_cache(cache)?;
        guard.retain(|_, slot| match slot.try_lock() {
            Ok(inner) => inner
                .as_ref()
                .map(|weak| weak.strong_count() > 0)
                .unwrap_or(true),
            Err(_) => true,
        });
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(None))),
        )
    };

    let mut slot_guard = lock_cache(&slot)?;
    if let Some(existing) = slot_guard.as_ref().and_then(Weak::upgrade) {
        return Ok(existing);
    }
    let built = Arc::new(build()?);
    *slot_guard = Some(Arc::downgrade(&built));
    Ok(built)
}

/// `ordinal` 番目の GPU に対応する [`CudaDevice`] をプロセス内キャッシュ
/// から取得する。ヒット時は `CudaContext::new`／NVRTC 初期化を再実行
/// しない（受け入れ条件 1）。
///
/// [`crate::device::CudaDeviceProvider::probe`]（`enumerate`／`select` の
/// 内部経路）・[`crate::ops::CudaBackendOps::device_handle`] の唯一の
/// 呼び出し先とする。
pub(crate) fn cached_device(ordinal: usize) -> Result<Arc<CudaDevice>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<usize, CudaDevice>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ordinal, || CudaDevice::new(ordinal))
}

/// `device` の `CudaContext` に対応する [`CudaGemm`] スイートを
/// プロセス内キャッシュから取得する。キーは [`ContextKey::from_device`]
/// （ordinal + context の同一性）であり、同じ ordinal でも別
/// `CudaContext` の `device` を渡せば別スイートを構築する
/// （[`ContextKey`] のドキュメントコメント参照）。
///
/// `ops::CudaBackendOps::gemm`／`gemm_bias_act` の唯一の呼び出し先。
pub(crate) fn cached_gemm(device: &CudaDevice) -> Result<Arc<CudaGemm>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, CudaGemm>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        CudaGemm::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`CudaElementwise`] スイートを
/// プロセス内キャッシュから取得する（キーは [`ContextKey`]。
/// `cached_gemm` 冒頭コメント参照）。`ops::CudaBackendOps::
/// elementwise_binary`／`elementwise_unary` の唯一の呼び出し先。
pub(crate) fn cached_elementwise(device: &CudaDevice) -> Result<Arc<CudaElementwise>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, CudaElementwise>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        CudaElementwise::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`CudaRmsNorm`] スイートを
/// プロセス内キャッシュから取得する（キーは [`ContextKey`]。
/// `cached_gemm` 冒頭コメント参照）。`ops::CudaBackendOps::
/// run_fused_rmsnorm` の唯一の呼び出し先。
pub(crate) fn cached_rmsnorm(device: &CudaDevice) -> Result<Arc<CudaRmsNorm>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, CudaRmsNorm>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        CudaRmsNorm::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`CudaSoftmax`] スイートを
/// プロセス内キャッシュから取得する（キーは [`ContextKey`]。
/// `cached_gemm` 冒頭コメント参照）。`ops::CudaBackendOps::
/// run_fused_softmax` の唯一の呼び出し先。
pub(crate) fn cached_softmax(device: &CudaDevice) -> Result<Arc<CudaSoftmax>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, CudaSoftmax>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        CudaSoftmax::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`CudaSgd`] スイートを
/// プロセス内キャッシュから取得する（イシュー #935。キーは
/// [`ContextKey`]。`cached_gemm` 冒頭コメント参照）。
/// `ops::CudaBackendOps::sgd_step_device` の唯一の呼び出し先。
/// デバイス常駐パラメータ更新は学習ループの毎ステップ呼ばれるため、
/// NVRTC 再コンパイルを避けるキャッシュの効果が `cached_gemm`／
/// `cached_elementwise` 以上に重要（`docs/
/// device-resident-update-design.md` §3.3d「Cross-tape 契約」: `XMemory` が
/// 持つ stream/context は必ず既存 `context_cache` 経由で取得する）。
pub(crate) fn cached_sgd(device: &CudaDevice) -> Result<Arc<crate::sgd::CudaSgd>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::sgd::CudaSgd>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::sgd::CudaSgd::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::adam::CudaAdam`] スイート
/// をプロセス内キャッシュから取得する（イシュー #2069。キーは
/// [`ContextKey`]。`cached_sgd` と同じ理由・同じ構成）。
/// `ops::CudaBackendOps::adam_step_device` の唯一の呼び出し先。デバイス
/// 常駐パラメータ更新は学習ループの毎ステップ呼ばれるため、NVRTC
/// 再コンパイルを避けるキャッシュの効果が `cached_gemm`／
/// `cached_elementwise` 以上に重要（`cached_sgd` コメント参照）。
pub(crate) fn cached_adam(device: &CudaDevice) -> Result<Arc<crate::adam::CudaAdam>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::adam::CudaAdam>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::adam::CudaAdam::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::mse::CudaMse`] スイートを
/// プロセス内キャッシュから取得する（イシュー #1045。キーは
/// [`ContextKey`]。`cached_gemm` 冒頭コメント参照）。
/// `ops::CudaBackendOps::mse_loss`／`mse_loss_backward` の唯一の呼び出し
/// 先。`CudaMse` は context ごとに 1 つなので、内部の target デバイス再利用
/// キャッシュ（#3203）も context 単位で共有され、別 context とは混ざらない。
pub(crate) fn cached_mse(device: &CudaDevice) -> Result<Arc<crate::mse::CudaMse>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::mse::CudaMse>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::mse::CudaMse::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::elementwise::cross_entropy::CudaCrossEntropy`]
/// （常駐チェーンの CE 2 カーネル）をプロセス内キャッシュから取得する（イシュー #4364。キーは
/// [`ContextKey`]。`cached_mse` と同型で、初回利用時に遅延構築するため CE を使わない既存ユーザーの
/// 初期化コストは増えない）。`ops::CudaBackendOps::cross_entropy_loss*_device*_tracked` の唯一の呼び出し先。
pub(crate) fn cached_cross_entropy(
    device: &CudaDevice,
) -> Result<Arc<crate::elementwise::cross_entropy::CudaCrossEntropy>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::elementwise::cross_entropy::CudaCrossEntropy>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::elementwise::cross_entropy::CudaCrossEntropy::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::elementwise::embedding::CudaEmbedding`]（常駐チェーンの
/// Embedding 2 カーネル）をプロセス内キャッシュから取得する（イシュー #4506。`cached_cross_entropy` と同型で、
/// 初回利用時に遅延構築する）。`ops::CudaBackendOps::embedding_*_device*_tracked` の唯一の呼び出し先。
pub(crate) fn cached_embedding(
    device: &CudaDevice,
) -> Result<Arc<crate::elementwise::embedding::CudaEmbedding>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::elementwise::embedding::CudaEmbedding>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::elementwise::embedding::CudaEmbedding::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::linalg::CudaLinalg`]（LU 系
/// 2 カーネル）をプロセス内キャッシュから取得する（イシュー #3135。キーは
/// [`ContextKey`]。`cached_mse` と同型）。`ops::CudaBackendOps::{linalg_inv,
/// linalg_solve, linalg_det}` の唯一の呼び出し先（ゲート ON・`n > 0` のみ）。
pub(crate) fn cached_linalg(
    device: &CudaDevice,
) -> Result<Arc<crate::linalg::CudaLinalg>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::linalg::CudaLinalg>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::linalg::CudaLinalg::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::nll::CudaNll`] スイート
/// をプロセス内キャッシュから取得する（イシュー #1738。キーは
/// [`ContextKey`]。`cached_mse` と同型）。`ops::CudaBackendOps::
/// nll_loss`／`nll_loss_backward` の唯一の呼び出し先。
pub(crate) fn cached_nll(device: &CudaDevice) -> Result<Arc<crate::nll::CudaNll>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::nll::CudaNll>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::nll::CudaNll::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::kl_div::CudaKlDiv`]
/// スイートをプロセス内キャッシュから取得する（イシュー #1738。キーは
/// [`ContextKey`]。`cached_mse` と同型）。`ops::CudaBackendOps::
/// kl_div_loss`／`kl_div_loss_backward` の唯一の呼び出し先。
pub(crate) fn cached_kl_div(
    device: &CudaDevice,
) -> Result<Arc<crate::kl_div::CudaKlDiv>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::kl_div::CudaKlDiv>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::kl_div::CudaKlDiv::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::paged_kv::CudaPagedKv`]
/// スイートをプロセス内キャッシュから取得する（イシュー #3111。キーは
/// [`ContextKey`]。`cached_kl_div` と同型）。`ops::CudaBackendOps::
/// paged_kv_append`／`paged_attention_forward` の唯一の呼び出し先。
pub(crate) fn cached_paged_kv(
    device: &CudaDevice,
) -> Result<Arc<crate::paged_kv::CudaPagedKv>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::paged_kv::CudaPagedKv>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::paged_kv::CudaPagedKv::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::huber::CudaHuber`]
/// スイートをプロセス内キャッシュから取得する（イシュー #1739。キーは
/// [`ContextKey`]。`cached_mse` と同型）。
/// `ops::CudaBackendOps::huber_loss`／`huber_loss_backward` の唯一の
/// 呼び出し先。
pub(crate) fn cached_huber(device: &CudaDevice) -> Result<Arc<crate::huber::CudaHuber>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::huber::CudaHuber>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::huber::CudaHuber::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::bce::CudaBce`] スイート
/// をプロセス内キャッシュから取得する（イシュー #1737。キーは
/// [`ContextKey`]。`cached_mse` と同型）。`ops::CudaBackendOps::
/// bce_loss`／`bce_loss_backward` の唯一の呼び出し先。
pub(crate) fn cached_bce(device: &CudaDevice) -> Result<Arc<crate::bce::CudaBce>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::bce::CudaBce>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::bce::CudaBce::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::layer_norm::
/// CudaLayerNorm`] スイートをプロセス内キャッシュから取得する
/// （イシュー #1596。キーは [`ContextKey`]。`cached_gemm` 冒頭コメント
/// 参照）。`ops::CudaBackendOps::layer_norm` の唯一の呼び出し先。
pub(crate) fn cached_layer_norm(
    device: &CudaDevice,
) -> Result<Arc<crate::layer_norm::CudaLayerNorm>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::layer_norm::CudaLayerNorm>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::layer_norm::CudaLayerNorm::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::mha::CudaMha`]（常駐チェーンの MultiheadAttention の
/// scratch・スケール定数を持つ。イシュー #4507）をプロセス内キャッシュから取得する
/// （キーは [`ContextKey`]。`cached_layer_norm` と同型）。
pub(crate) fn cached_mha(device: &CudaDevice) -> Result<Arc<crate::mha::CudaMha>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::mha::CudaMha>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::mha::CudaMha::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::elementwise::softmax_vjp::CudaSoftmaxVjp`]
/// （MHA backward の softmax VJP カーネル）をプロセス内キャッシュから取得する（イシュー #4579。キーは
/// [`ContextKey`]。`cached_cross_entropy` と同型）。`ops::CudaBackendOps::multihead_attention_backward_device_tracked`
/// の唯一の呼び出し先。
pub(crate) fn cached_softmax_vjp(
    device: &CudaDevice,
) -> Result<Arc<crate::elementwise::softmax_vjp::CudaSoftmaxVjp>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::elementwise::softmax_vjp::CudaSoftmaxVjp>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::elementwise::softmax_vjp::CudaSoftmaxVjp::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::norm_backward::
/// CudaNormBackward`] スイートをプロセス内キャッシュから取得する
/// （イシュー #1950。キーは [`ContextKey`]。`cached_layer_norm` と
/// 同型）。`ops::CudaBackendOps::rmsnorm_backward`／`layer_norm_backward`
/// の唯一の呼び出し先。
pub(crate) fn cached_norm_backward(
    device: &CudaDevice,
) -> Result<Arc<crate::norm_backward::CudaNormBackward>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::norm_backward::CudaNormBackward>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::norm_backward::CudaNormBackward::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::log_softmax_backward::
/// CudaLogSoftmaxBackward`] スイートをプロセス内キャッシュから取得する
/// （イシュー #1949。キーは [`ContextKey`]。`cached_layer_norm` と
/// 同型）。`ops::CudaBackendOps::log_softmax_backward` の唯一の呼び出し
/// 先。
pub(crate) fn cached_log_softmax_backward(
    device: &CudaDevice,
) -> Result<Arc<crate::log_softmax_backward::CudaLogSoftmaxBackward>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::log_softmax_backward::CudaLogSoftmaxBackward>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::log_softmax_backward::CudaLogSoftmaxBackward::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::batch_norm::
/// CudaBatchNorm`] スイートをプロセス内キャッシュから取得する
/// （イシュー #1735。キーは [`ContextKey`]。`cached_layer_norm` と
/// 同型）。`ops::CudaBackendOps::batch_norm_train`／`batch_norm_infer`
/// の唯一の呼び出し先。
pub(crate) fn cached_batch_norm(
    device: &CudaDevice,
) -> Result<Arc<crate::batch_norm::CudaBatchNorm>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::batch_norm::CudaBatchNorm>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::batch_norm::CudaBatchNorm::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::rnn_cell::CudaRnnCell`]
/// スイートをプロセス内キャッシュから取得する（イシュー #1647。キーは
/// [`ContextKey`]。`cached_gemm` 冒頭コメント参照）。
/// `ops::CudaBackendOps::{lstm_pointwise, lstm_hidden_backward,
/// lstm_cell_backward, gru_pointwise, gru_backward}` の唯一の呼び出し
/// 先。
pub(crate) fn cached_rnn_cell(
    device: &CudaDevice,
) -> Result<Arc<crate::rnn_cell::CudaRnnCell>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::rnn_cell::CudaRnnCell>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::rnn_cell::CudaRnnCell::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::reduce::CudaReduce`]
/// スイートをプロセス内キャッシュから取得する（イシュー #1584。キーは
/// [`ContextKey`]。`cached_mse` と同型）。`ops::CudaBackendOps::sum`／
/// `max` の唯一の呼び出し先。
pub(crate) fn cached_reduce(
    device: &CudaDevice,
) -> Result<Arc<crate::reduce::CudaReduce>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::reduce::CudaReduce>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::reduce::CudaReduce::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::typed_f64::CudaTypedF64`]
/// スイート（`TypedOps<f64>` の 8 演算・12 カーネル）をプロセス内
/// キャッシュから取得する（イシュー #2060。キーは [`ContextKey`]。
/// `cached_reduce` と同型）。`typed_f64::CudaBackendOps` の
/// `TypedOps<f64>` 実装の唯一の呼び出し先。
pub(crate) fn cached_typed_f64(
    device: &CudaDevice,
) -> Result<Arc<crate::typed_f64::CudaTypedF64>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::typed_f64::CudaTypedF64>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::typed_f64::CudaTypedF64::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::arg_reduce::
/// CudaArgReduce`] スイートをプロセス内キャッシュから取得する（イシュー
/// #1948。キーは [`ContextKey`]。`cached_reduce` と同型。`sum`／`max`／
/// `min` の初回コンパイルコストに argmax/argmin 6 カーネルを相乗り
/// させないため独立キャッシュに分離する）。`ops::CudaBackendOps::
/// argmax`／`argmin` の唯一の呼び出し先。
pub(crate) fn cached_arg_reduce(
    device: &CudaDevice,
) -> Result<Arc<crate::arg_reduce::CudaArgReduce>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::arg_reduce::CudaArgReduce>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::arg_reduce::CudaArgReduce::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::gather_scatter::
/// CudaGatherScatter`] スイートをプロセス内キャッシュから取得する
/// （イシュー #1777。キーは [`ContextKey`]。`cached_reduce` と同型）。
/// `ops::CudaBackendOps::gather`／`scatter` の唯一の呼び出し先。
pub(crate) fn cached_gather_scatter(
    device: &CudaDevice,
) -> Result<Arc<crate::gather_scatter::CudaGatherScatter>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::gather_scatter::CudaGatherScatter>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::gather_scatter::CudaGatherScatter::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::constant_pad::
/// CudaConstantPad`] をプロセス内キャッシュから取得する（イシュー
/// #1756。キーは [`ContextKey`]。`cached_gather_scatter` と同型）。
/// `ops::CudaBackendOps::pad` の唯一の呼び出し先。
pub(crate) fn cached_constant_pad(
    device: &CudaDevice,
) -> Result<Arc<crate::constant_pad::CudaConstantPad>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::constant_pad::CudaConstantPad>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::constant_pad::CudaConstantPad::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::im2col::CudaIm2col`]
/// をプロセス内キャッシュから取得する（イシュー #1766。キーは
/// [`ContextKey`]。`cached_gather_scatter` と同型）。
/// `ops::CudaBackendOps::im2col`／`col2im` の唯一の呼び出し先。
pub(crate) fn cached_im2col(
    device: &CudaDevice,
) -> Result<Arc<crate::im2col::CudaIm2col>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::im2col::CudaIm2col>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::im2col::CudaIm2col::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::pooling::
/// CudaPooling`] をプロセス内キャッシュから取得する（イシュー #1729・
/// 追従イシュー。`cached_im2col` と同型）。`ops::CudaBackendOps::
/// max_pool2d`／`avg_pool2d`／`adaptive_avg_pool2d` の唯一の呼び出し先。
pub(crate) fn cached_pooling(
    device: &CudaDevice,
) -> Result<Arc<crate::pooling::CudaPooling>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::pooling::CudaPooling>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::pooling::CudaPooling::new(device)
    })
}

/// `device` の `CudaContext` に対応する `unique` カーネル
/// （`unique.rs::CudaUnique`）のコンパイル済みハンドルをプロセス内
/// キャッシュから取得する（イシュー #1734。`cached_gather_scatter` と
/// 同型）。
pub(crate) fn cached_unique(
    device: &CudaDevice,
) -> Result<Arc<crate::unique::CudaUnique>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::unique::CudaUnique>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::unique::CudaUnique::new(device)
    })
}

/// `device` の `CudaContext` に対応する `cast`（`fandhe_ai_tensor_core::
/// cast::CastOps` の CUDA 実装本体。`cast.rs::CudaCast`）のコンパイル
/// 済みハンドルをプロセス内キャッシュから取得する（イシュー #1751。
/// `cached_unique` と同型）。
pub(crate) fn cached_cast(device: &CudaDevice) -> Result<Arc<crate::cast::CudaCast>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::cast::CudaCast>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::cast::CudaCast::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::interpolate::
/// CudaInterpolate`] をプロセス内キャッシュから取得する（イシュー
/// #1757。キーは [`ContextKey`]。`cached_gather_scatter` と同型）。
/// `ops::CudaBackendOps::interpolate` の唯一の呼び出し先。
pub(crate) fn cached_interpolate(
    device: &CudaDevice,
) -> Result<Arc<crate::interpolate::CudaInterpolate>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::interpolate::CudaInterpolate>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::interpolate::CudaInterpolate::new(device)
    })
}

/// `device` の `CudaContext` に対応する scan（累積和／累積積）カーネル
/// スイート（`scan.rs::CudaScan`）のコンパイル済みハンドルをプロセス内
/// キャッシュから取得する（イシュー #1740。`cached_gather_scatter` と
/// 同型）。`ops::CudaBackendOps::cumsum`／`cumprod` の唯一の呼び出し先。
pub(crate) fn cached_scan(device: &CudaDevice) -> Result<Arc<crate::scan::CudaScan>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::scan::CudaScan>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::scan::CudaScan::new(device)
    })
}

/// `device` の `CudaContext` に対応する分解系線形代数 3 カーネル
/// （`linalg.rs::CudaLinalgFactor`: cholesky・QR・eigh）のコンパイル済み
/// ハンドルをプロセス内キャッシュから取得する（イシュー #3136。
/// `cached_scan` と同型）。`ops::CudaBackendOps::linalg_cholesky`／
/// `linalg_qr`／`linalg_eigh` の唯一の呼び出し先。NVRTC コンパイルを伴う
/// ため、呼び出し側は `with_driver_call` の内側で呼ぶ（監査記録
/// `docs/gpu-linalg-kernel-launch-unsafe-audit.md` 不変条件 (d)）。
pub(crate) fn cached_linalg_factor(
    device: &CudaDevice,
) -> Result<Arc<crate::linalg::CudaLinalgFactor>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::linalg::CudaLinalgFactor>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::linalg::CudaLinalgFactor::new(device)
    })
}

/// `device` の `CudaContext` に対応する `sort`／`topk` カーネル
/// （`sort.rs::CudaSort`）のコンパイル済みハンドルをプロセス内
/// キャッシュから取得する（イシュー #1741。`cached_unique` と同型）。
pub(crate) fn cached_sort(device: &CudaDevice) -> Result<Arc<crate::sort::CudaSort>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::sort::CudaSort>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::sort::CudaSort::new(device)
    })
}

/// `device` の `CudaContext` に対応する `op`（[`ScalarUnaryOp`]）の
/// テンプレート生成カーネルをプロセス内キャッシュから取得する
/// （イシュー #1700。キーは [`ContextKey`]。`cached_gemm` 冒頭コメント
/// 参照）。
///
/// キーは `(ContextKey, op.kind_name())`（[`ScalarOpKind::kind_name`]。
/// ペイロード値〈`f32`〉はキャッシュキーに含めない — `tensor-core::
/// scalar_op` モジュール doc「#1635 への申し送り」の契約どおり。#1700
/// が対象とする kind はいずれもペイロードなしだが、#1702 が追加した
/// `ScalarUnaryOp::Clamp`（`min`／`max` の 2 引数ペイロード）は同じキー
/// 方式のまま拡張できている（`kernels_scalar_op::unary_payload` がキー
/// に触れずカーネル起動引数として payload を渡す設計。同モジュール doc
/// 「スコープ」参照）。
///
/// [`crate::kernels_scalar_op::unary_kernel_source`] が `None`（未実装
/// kind）を返す場合はキャッシュへ触れずに `Ok(None)` を返す（呼び出し元
/// `ops::CudaBackendOps::scalar_unary` が `BackendError::Unsupported`
/// へ変換しホスト参照実装へフォールバックする）。
pub(crate) fn cached_scalar_unary_kernel(
    device: &CudaDevice,
    op: ScalarUnaryOp,
) -> Result<Option<Arc<CudaFunction>>, CudaError> {
    let Some(source) = crate::kernels_scalar_op::unary_kernel_source(op) else {
        return Ok(None);
    };
    static CACHE: OnceLock<SingleFlightCache<(ContextKey, &'static str), CudaFunction>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (ContextKey::from_device(device), op.kind_name());
    let func = get_or_build(cache, key, || {
        let ptx = compile_ptx(&source, device.arch())?;
        let name = crate::kernels_scalar_op::unary_function_name(op);
        Ok(device.context().load_module(ptx)?.load_function(&name)?)
    })?;
    Ok(Some(func))
}

/// [`cached_scalar_unary_kernel`] の 2 項版（[`ScalarBinaryOp`]。
/// イシュー #1700）。
pub(crate) fn cached_scalar_binary_kernel(
    device: &CudaDevice,
    op: ScalarBinaryOp,
) -> Result<Option<Arc<CudaFunction>>, CudaError> {
    let Some(source) = crate::kernels_scalar_op::binary_kernel_source(op) else {
        return Ok(None);
    };
    static CACHE: OnceLock<SingleFlightCache<(ContextKey, &'static str), CudaFunction>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (ContextKey::from_device(device), op.kind_name());
    let func = get_or_build(cache, key, || {
        let ptx = compile_ptx(&source, device.arch())?;
        let name = crate::kernels_scalar_op::binary_function_name(op);
        Ok(device.context().load_module(ptx)?.load_function(&name)?)
    })?;
    Ok(Some(func))
}

/// [`cached_fused_elementwise_kernel`] のプロセス内キャッシュ上限
/// （区分 B-1・イシュー #2085 実装計画 §2.5）。融合プランごとに個別
/// コンパイルされるカーネルは `cached_scalar_unary_kernel` 等の固定
/// kind 数とは異なり理論上無制限に異なるキーを生成しうるため、
/// エントリ数の上限を設けメモリ・NVRTC コンパイル時間の際限ない増大を
/// 防ぐ（OWASP A04・`.claude/rules/security.md`）。実測に基づく
/// チューニング値ではなく安全側の初期値（`kernels_fused_elementwise
/// .rs::FUSED_EW_BLOCK_DIM` 等と同様、将来ベンチで見直す余地あり）。
const FUSED_ELEMENTWISE_CACHE_CAP: usize = 256;

/// `device` の `CudaContext` に対応する、GPU `run_fused` の elementwise
/// allowlist 融合カーネル（[`crate::fused_elementwise::ElementwiseProgram`]
/// 単位で動的生成・コンパイルされる。区分 B-1・イシュー #2085）の
/// コンパイル済みハンドルをプロセス内キャッシュから取得する。
///
/// `cached_scalar_unary_kernel`／`cached_scalar_binary_kernel` と同型の
/// `(ContextKey, キー文字列)` キー方式だが、キーは固定の kind 名では
/// なく [`crate::kernels_fused_elementwise::cache_key`] が融合プランの
/// op 列から都度導出する正準文字列（`String`）である。**上限到達時は
/// 新規コンパイルを行わず `Ok(None)` を返す**（呼び出し元
/// `ops::CudaBackendOps::run_fused` の融合分岐は `BackendError::
/// Unsupported` へ変換し per-op フォールバックへ委ねる。fail-closed。
/// 実装計画 §2.5「キャッシュ上限」）。
///
/// 上限チェックと枠確保（`HashMap` へのキー登録）は同一の外側ロック
/// 区間内で原子的に行う（codex-review P2 是正・PR #2232。以前の実装は
/// 「チェック → guard 解放 → `get_or_build` が再度ロックして登録」の
/// 2 段構成だったため、チェックと登録の間に異なるキーへの並行呼び出し
/// が割り込むと、複数の呼び出しが同時に「上限未満」を観測してそれぞれ
/// 新規エントリを登録でき、並行呼び出し数に応じて上限を任意に超過し
/// うる欠陥があった〈OWASP A04〉）。本関数は `get_or_build` を呼ばず、
/// 同型の 2 階層ロック手続き（外側: キー単位ロックの取得・登録専用の
/// 短命ロック／内側: キー単位ロックで構築区間を直列化）を、上限チェック
/// を外側ロックの臨界区間へ含めた形でインライン実装する。これにより
/// 「上限未満の確認」と「エントリ登録（＝枠確保）」が単一の `Mutex`
/// 取得の間で完結し、他呼び出しの割り込みを許さない。`SingleFlightCache`
/// 自体の単一飛行契約（同一キーへの並行呼び出しが構築を二重実行しない）
/// は内側のキー単位ロックにより従来どおり維持する。
///
/// コンパイル失敗時はスロットの登録自体を取り消す（codex-review P2 是正・
/// PR #2232）。以前の実装は空スロットを外側 `HashMap` へ登録した後に
/// コンパイルしていたが、`compile_ptx`／`load_module`／`load_function`
/// のいずれかが失敗しても登録済みスロットを削除しなかったため、一時的な
/// コンパイル失敗（NVRTC の環境依存の失敗等）が累積すると `guard.len()`
/// が [`FUSED_ELEMENTWISE_CACHE_CAP`] へ達し、以後の正常な融合プランまで
/// 恒久的に `Ok(None)`（呼び出し元フォールバック）へ落ちる欠陥があった。
/// 本関数は構築に失敗した場合、他スレッドが同じキーで構築に成功して
/// いない（スロットが `None` のまま）ことを確認したうえでエントリを
/// 削除し、次回呼び出しが枠を再利用して再試行できるようにする。
pub(crate) fn cached_fused_elementwise_kernel(
    device: &CudaDevice,
    key: &str,
    source: &str,
    function_name: &'static str,
) -> Result<Option<Arc<CudaFunction>>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<(ContextKey, String), CudaFunction>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cache_key = (ContextKey::from_device(device), key.to_string());

    let slot = {
        let mut guard = lock_cache(cache)?;
        if !guard.contains_key(&cache_key) && guard.len() >= FUSED_ELEMENTWISE_CACHE_CAP {
            return Ok(None);
        }
        Arc::clone(
            guard
                .entry(cache_key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(None))),
        )
    };

    let mut slot_guard = lock_cache(&slot)?;
    if let Some(existing) = slot_guard.as_ref() {
        return Ok(Some(Arc::clone(existing)));
    }
    let build_result: Result<Arc<CudaFunction>, CudaError> = (|| {
        let ptx = compile_ptx(source, device.arch())?;
        Ok(Arc::new(
            device
                .context()
                .load_module(ptx)?
                .load_function(function_name)?,
        ))
    })();
    match build_result {
        Ok(built) => {
            *slot_guard = Some(Arc::clone(&built));
            Ok(Some(built))
        }
        Err(err) => {
            // コンパイル失敗（`compile_ptx`／`load_module`／`load_function`
            // のいずれか）時は、枠だけ確保して中身が空のまま残るスロット
            // が `FUSED_ELEMENTWISE_CACHE_CAP` の枠を恒久的に消費するのを
            // 防ぐため、外側 `HashMap` からエントリ自体を取り消す
            // （codex-review 指摘・PR #2232。以前の実装は失敗時もスロット
            // を登録済みのまま放置していたため、一時的なコンパイル失敗が
            // 累積すると `guard.len()` が上限へ達し、以後の正常なプランも
            // 恒久的に `Ok(None)`〈呼び出し元は `Unsupported` フォール
            // バック〉へ落ちる欠陥があった）。本関数内のロック順序は常に
            // 外側 → 内側（[`get_or_build`] と同型）のため、内側
            // `slot_guard` を保持したまま外側ロックを取ると逆順になり
            // 他呼び出しの通常経路とデッドロックしうる。よって一旦内側
            // ロックを解放してから外側ロックを取得する。
            //
            // 内側ロックの再取得は非ブロッキングの `try_lock` に限定する
            // （Cursor Bugbot 指摘・PR #2232）。当初の実装はここで
            // `lock_cache(&slot)`（ブロッキング）を呼んでいたが、外側
            // `guard` を保持したまま内側ロックの獲得を待つ構成のため、
            // 同じキーで並行 retry が既にコンパイル中（内側ロックを
            // 保持）だと、そのコンパイルが終わるまで外側ロック全体が
            // 占有され、無関係な別キーの lookup まで停止してしまう。
            // `try_lock` が失敗する（＝他スレッドが構築中）場合は削除を
            // 見送る。そのスレッドがのちに失敗すれば、そのスレッド自身の
            // クリーンアップが同じ経路で削除を再試行するため安全側に
            // 倒れる。`try_lock` が成功した場合は内側ロックを保持した
            // まま「まだ未構築のまま」を確認し、確認と削除の間に他
            // スレッドの成功した書き込みが割り込む TOCTOU を排除する
            // （内側ロックを保持したまま `guard.remove` まで行うため、
            // 確認後に他スレッドが割り込んで書き込む余地がない）。
            drop(slot_guard);
            if let Ok(mut guard) = lock_cache(cache)
                && guard
                    .get(&cache_key)
                    .is_some_and(|existing| Arc::ptr_eq(existing, &slot))
                && let Ok(inner_guard) = slot.try_lock()
                && inner_guard.is_none()
                // 待機中の同一キー retry を孤立スロットへ追い出さない
                // （codex-review 指摘・PR #2232）。ここまでの `try_lock`
                // + `is_none()` 確認だけでは、`slot_guard` を解放してから
                // 本節の外側ロック再取得までの短い区間に、既に `slot` の
                // `Arc` clone を持って `lock_cache(&slot)`（ブロッキング）
                // で待機していた別スレッドの retry が先に内側ロックへ
                // 滑り込む競合を排除できない: その retry は「削除された
                // 後の（map から見えなくなった）孤立 `slot`」上で
                // ビルドし直し、たとえ成功しても以後の呼び出しからは
                // 二度と観測できず single-flight 契約が崩れる。この
                // ウィンドウで A（このスレッド）が先に外側ロック＋
                // `try_lock` を獲得できてしまう可能性を防ぐため、
                // 「他に誰も `slot` を参照していない」ことを
                // `Arc::strong_count` で確認してから削除する。外側
                // `cache` ロックを保持している間は新規の clone（マップ
                // 経由の登録）が発生し得ないため、ここでの `strong_count`
                // は「マップの 1 参照＋このスレッドのローカル `slot`
                // 変数の 1 参照」の 2 のみで済むはずであり、それを超える
                // 場合は他スレッドが既に `slot` を clone 済み（＝退避
                // すべき待機 retry が存在する）と判定できる。retry 側が
                // 後で自分自身の構築に失敗すれば、そのスレッド自身が
                // 同じ経路でこの削除を再試行するため、削除を見送っても
                // 恒久的なスロット枠の浪費にはならない（本コメント冒頭
                // 「コンパイル失敗時はスロットの登録自体を取り消す」の
                // 意図はそのスレッドのうち最後に確認できたスレッドが
                // 担保する）。
                //
                // 残存する安全側の縮退: 同一キーへの並行呼び出しが
                // いずれも構築に失敗し、かつ双方がこの `strong_count`
                // 判定へほぼ同時に到達した場合、互いを「待機 retry が
                // 存在する」と誤認して双方が削除を見送りうる（各々の
                // ローカル `slot` 変数自体が相手から見た `+1` になる
                // ため）。この場合エントリは `None` のまま `HashMap` に
                // 残り、次回同一キー呼び出しはこのスロットを再利用
                // できる（孤立はしない）が、恒久的に失敗し続けるキー
                // では `FUSED_ELEMENTWISE_CACHE_CAP` の枠を 1 個分
                // 消費し続ける狭い窓が生じうる。これは「待機 retry を
                // 孤立スロットへ追い出さない」という safety 側の性質を
                // 保つための許容される trade-off であり、孤立
                // （single-flight 契約破り）は起きない。
                && Arc::strong_count(&slot) <= 2
            {
                guard.remove(&cache_key);
            }
            Err(err)
        }
    }
}

/// `device` の `CudaContext` に対応する [`crate::gemm_mma_tf32x3::
/// CudaMmaTf32x3Gemm`]（3×TF32 split-single 法 GEMM。イシュー #1355。
/// キーは [`ContextKey`]。`cached_gemm` 冒頭コメント参照）を
/// プロセス内キャッシュから取得する。`ops::CudaBackendOps::gemm` が
/// `crate::precision::CudaGemmPrecision::Tf32x3` opt-in 時にのみ呼ぶ
/// （既定 `Fp32Strict`・単発 `Tf32` の経路には一切影響しない）。opt-in
/// 時に初めて構築されるため、cc<8.0・NVRTC 不在・コンパイル失敗は
/// opt-in 時のみ表面化する（fail-closed。`precision.rs` モジュール冒頭
/// コメント参照）。
pub(crate) fn cached_mma_tf32x3(
    device: &CudaDevice,
) -> Result<Arc<crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm>, CudaError> {
    static CACHE: OnceLock<
        SingleFlightCache<ContextKey, crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`crate::gemm_auto::CudaGemmAuto`]
/// （naive／tiled／WMMA／`mma.sync` 全 f16/f32 GEMM カーネルを保持する
/// 自動経路選択スイート）をプロセス内キャッシュから取得する（イシュー
/// #1703。キーは [`ContextKey`]。`cached_gemm` 冒頭コメント参照）。
///
/// `crate::typed_f16::TypedOps<half::f16>::gemm`（`ops::CudaBackendOps`
/// の `typed_ops_f16()` accessor 経由）の唯一の呼び出し先。
/// `CudaGemmAuto::new` は naive/tiled に加え WMMA・`mma.sync`（cc ゲート
/// 非対応・NVRTC コンパイル失敗時は fail-soft に `None` 保持）を NVRTC
/// コンパイルするため `cached_gemm` 単体より構築コストが大きい。本関数
/// 経由でキャッシュすることで、`TypedOps<f16>::gemm` の 2 回目以降の
/// 呼び出しはこの構築コストを再度支払わない（`cached_gemm`／
/// `cached_mma_tf32x3` と同じ受け入れ条件）。`f32` 側 `BackendOps::gemm`
/// （`cached_gemm` 経由）の起動コストには一切影響しない
/// （`gemm_auto.rs::CudaGemmAuto::new` doc comment 参照:
/// `TypedOps<f16>::gemm` を初めて呼んだときにのみ遅延構築される）。
pub(crate) fn cached_gemm_auto(
    device: &CudaDevice,
) -> Result<Arc<crate::gemm_auto::CudaGemmAuto>, CudaError> {
    static CACHE: OnceLock<SingleFlightCache<ContextKey, crate::gemm_auto::CudaGemmAuto>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build(cache, ContextKey::from_device(device), || {
        crate::gemm_auto::CudaGemmAuto::new(device)
    })
}

/// `device` の `CudaContext` に対応する [`CudaAllocator`]（出力バッファの
/// サイズクラス別プール。イシュー #1020・REQ-14）をプロセス内キャッシュ
/// から取得する。キーは [`ContextKey`]（ordinal + context の同一性）
/// であり、同じ ordinal でも異なる `CudaContext`（`cached_device` を
/// 経由しない `CudaDevice::new` の直接呼び出し等）には別々の
/// `CudaAllocator`（＝別々の `stream`）を割り当てる。ordinal のみを
/// キーにすると、後から構築された `CudaContext`／`CudaStream` 上の
/// 演算へ、別 `CudaContext` の `CudaAllocator` が確保した出力バッファを
/// 渡してしまい、CUDA context 不一致による起動失敗・invalid device
/// pointer を招く欠陥があった（codex-review 指摘。イシュー #1020
/// PR #1061。[`ContextKey`] のドキュメントコメント参照）。
///
/// `crate::ops::CudaBackendOps::release_cached_device_memory`／
/// `device_memory_pool_stats` の唯一の呼び出し先であり、`gemm.rs`・
/// `elementwise.rs`・`softmax.rs`（各 `CudaXxx::new` が本関数を呼び、
/// `allocator` フィールドとして保持する。`CudaRmsNorm`／`CudaSgd` は
/// `allocator` を持たず本関数を呼ばない）からも参照される。
/// `CudaAllocator::new` はカーネルコンパイルを伴わず失敗しない
/// （`Result` を返さない）ため、`build` クロージャは常に `Ok` を返す。
///
/// 他の `cached_*` と異なり [`get_or_build_weak`]（`Weak` 保持・死んだ
/// エントリの刈り取りあり）を使う。理由はモジュール冒頭「所有モデル・
/// 生存期間」§「`cached_allocator` のみ Weak 参照＋刈り取り」を参照
/// （codex-review 指摘。イシュー #1020 PR #1061）。正準経路（`ops.rs`
/// 経由）では `CudaGemm` 等の eternal キャッシュが `allocator` を内部
/// 保持し続けるため、キャッシュ効果（2 回目以降が確保をやり直さない）は
/// 従来と変わらない。
pub(crate) fn cached_allocator(device: &CudaDevice) -> Result<Arc<CudaAllocator>, CudaError> {
    static CACHE: OnceLock<WeakSingleFlightCache<ContextKey, CudaAllocator>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    get_or_build_weak(cache, ContextKey::from_device(device), || {
        Ok(CudaAllocator::new(device))
    })
}

// =========================================================================
// 非同期実行の遅延エラー伝播（イシュー #1013・
// `docs/backend-cuda-async-execution-design.md` §5「エラー伝播」）
// =========================================================================
//
// カーネル起動直後の都度 `synchronize()` を除去した非同期実行契約の下では、
// ある演算の実行時エラー（sticky な driver エラー）の発覚が後続の別演算
// まで遅延しうる。本節は ordinal 単位の状態機械（[`Phase`]）で sticky
// エラーを検出した ordinal を fail-closed に poison し、以降の演算入口
// （[`begin_driver_call`]）で拒否することで、poison 後も気づかずに処理を
// 継続する fail-open を防ぐ。
//
// 各 ordinal の状態は [`OrdinalState`]（`generation`・`phase`・
// `in_flight`）として `Mutex` + `Condvar` で保護する。単一の
// `Mutex<HashMap<usize, ...>>` ではなく ordinal ごとに独立した
// `Mutex`/`Condvar` ペアを持たせることで、ある ordinal の `invalidate`
// （drain 待ち。`Condvar::wait` でブロックしうる）が他 ordinal の
// `begin_driver_call` を妨げない（`get_or_build` の 2 階層ロック設計と
// 同じ「他 ordinal への同時アクセスを妨げない」判断）。
//
// state 遷移:
//   Active（世代 g） --sticky エラー観測--> Poisoned{unrecoverable:false}
//   Poisoned{false} --invalidate 開始--> Retiring
//   Retiring --drain 完了 + stream sync 成功 + プローブ成功--> Active（世代 g+1）
//   Retiring --stream sync 失敗 / プローブが sticky・不一致--> Poisoned{true}
//   Retiring --プローブが operation-local・再試行余地あり--> Poisoned{false}（同一世代）
//   Poisoned{true} は恒久状態（プロセス内に回復手段なし）

use std::cell::RefCell;
use std::sync::Condvar;

use fandhe_ai_tensor_core::device::BackendError;

thread_local! {
    /// このスレッドが現在保持している ordinal ごとの未解放 [`CallToken`]
    /// 数（ネスト深度。Cursor Bugbot High 指摘対応・PR #1390 再々修正）。
    ///
    /// **背景**: `ops.rs::CudaBackendOps::with_driver_call` が確立した
    /// 排他区間の内側から、`gemm.rs::CudaGemm::with_driver_call`（本 PR
    /// で追加した sub-struct 側の排他区間。`gemm_wmma.rs` 等も同型）が
    /// 二重に [`begin_driver_call`] を呼ぶネスト経路が実在する
    /// （`ops.rs::CudaBackendOps::gemm` の `Tf32`／`Tf32x3` 分岐が
    /// 外側の `with_driver_call` の中で `gemm.run_wmma_tf32`／
    /// `gemm.run_tf32x3` を呼び、その内部が今度は自分自身の
    /// `with_driver_call` を呼ぶ）。この状態で**別スレッド**が
    /// [`begin_capture_session`] を呼ぶと、`state.capture` はドレイン
    /// 完了前（＝この外側呼び出しの `in_flight` がまだ残っている段階）
    /// に設定されるため、内側のネスト呼び出しが「別スレッドが capture
    /// 中」の判定に該当し [`BackendError::DeviceContextCaptureInProgress`]
    /// で拒否されてしまう。しかしこの内側呼び出しは**外側の呼び出しが
    /// 既に `in_flight` へ計上済みの、まさに `begin_capture_session` の
    /// drain が完了を待っている作業そのもの**であり、ここで拒否すると
    /// 外側の呼び出しがエラーで異常終了し、capture 開始より前に始まって
    /// いた正当な非 capture 処理が失敗する（Cursor Bugbot 指摘）。
    ///
    /// **対策**: このスレッドがこの ordinal で既に 1 つ以上
    /// [`CallToken`] を保持している（＝外側の `begin_driver_call` を
    /// 通過済みで `in_flight` に計上済み）場合に限り、[`begin_driver_call`]
    /// の capture-in-progress 拒否検査をスキップする（poison／世代検査は
    /// 引き続き通す。fail-closed の他の判定を弱めない）。`state.capture
    /// == Some(current thread)`（capture 開始スレッド自身）の既存の通過
    /// 条件とは独立で、こちらは「別スレッドが capture 中でも、このスレッド
    /// 自身が capture 開始より前から続けている作業は継続を許す」という
    /// 補完条件。`begin_driver_call` 冒頭コメント参照。
    static DRIVER_CALL_DEPTH: RefCell<HashMap<usize, u32>> = RefCell::new(HashMap::new());
}

/// このスレッドが `ordinal` 上で既に 1 つ以上 [`CallToken`] を保持して
/// いるか（[`DRIVER_CALL_DEPTH`] 参照）。
///
/// イシュー #2115: `try_with` を使う。thread_local に `DeviceBuffer` を
/// 保持するキャッシュ（`graph.rs::INFER_GRAPHS`）が TLS 破棄時に
/// `CudaBufferHandle::Drop` → `begin_buffer_release` 経由で本関数を呼ぶ際、
/// `DRIVER_CALL_DEPTH` が先に破棄済みだと `.with` は panic し、破棄中の
/// panic は abort になりうる。破棄後は「保持なし（false）」の安全側に倒す。
fn has_in_flight_call_on_this_thread(ordinal: usize) -> bool {
    DRIVER_CALL_DEPTH
        .try_with(|depth| depth.borrow().get(&ordinal).copied().unwrap_or(0) > 0)
        .unwrap_or(false)
}

/// このスレッドが**どれかの ordinal で**未解放の [`CallToken`] を 1 つでも保持しているか
/// （イシュー #3608・`docs/backend-cuda-graph-step-capture-design.md` §8.12.5.3）。
///
/// 待ち型の入口（[`begin_driver_call_waiting`]）が「ordinal をまたぐ待ちの輪」を作らない
/// ための判定で、どの ordinal のトークンも持たないときだけ待つ。
///
/// [`has_in_flight_call_on_this_thread`]（TLS 破棄後は「保持なし」）とは意図が逆で、
/// TLS 破棄後は**「保持あり（true）」**を返し、待たずに従来どおり即時拒否へ倒す
/// （破棄中の `Drop` 経路から呼ばれて待つ側へ倒すと、終了処理が上限分だけ止まりうるため）。
fn has_any_in_flight_call_on_this_thread() -> bool {
    DRIVER_CALL_DEPTH
        .try_with(|depth| depth.borrow().values().any(|&n| n > 0))
        .unwrap_or(true)
}

/// [`DRIVER_CALL_DEPTH`] のこのスレッド・`ordinal` の値を 1 増やす
/// （[`begin_driver_call`] が [`CallToken`] を発行する直前に呼ぶ）。
///
/// TLS 破棄後は no-op（[`has_in_flight_call_on_this_thread`] 参照。
/// イシュー #2115）。
fn increment_driver_call_depth(ordinal: usize) {
    let _ = DRIVER_CALL_DEPTH.try_with(|depth| {
        *depth.borrow_mut().entry(ordinal).or_insert(0) += 1;
    });
}

/// [`DRIVER_CALL_DEPTH`] のこのスレッド・`ordinal` の値を 1 減らす
/// （[`CallToken::drop`] から呼ぶ。`saturating_sub` で下振れを防ぐ）。
///
/// TLS 破棄後は no-op（[`has_in_flight_call_on_this_thread`] 参照。
/// イシュー #2115）。
fn decrement_driver_call_depth(ordinal: usize) {
    let _ = DRIVER_CALL_DEPTH.try_with(|depth| {
        if let Some(count) = depth.borrow_mut().get_mut(&ordinal) {
            *count = count.saturating_sub(1);
        }
    });
}

/// [`OrdinalState::phase`] の値。ordinal 単位の poison 状態機械
/// （モジュール冒頭「非同期実行の遅延エラー伝播」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// 通常運用中。`generation` は現行世代。
    Active,
    /// [`invalidate`] が復旧処理（drain → stream 完了同期 → 実処理
    /// プローブ）を実行中。この間の [`begin_driver_call`] は
    /// `BackendError::DeviceContextRetiring` で一時拒否する。
    Retiring,
    /// sticky エラーにより poison 済み。`unrecoverable == true` は
    /// [`invalidate`] 自体が失敗した恒久状態（回復手段なし）、`false` は
    /// [`invalidate`] で再生成しうる状態。
    Poisoned { unrecoverable: bool },
}

/// ordinal 単位の poison 状態機械の本体（モジュール冒頭コメント参照）。
struct OrdinalState {
    /// `invalidate` が成功するたびに 1 増える世代カウンタ。
    /// [`fandhe_ai_tensor_core::buffer::DeviceBuffer::generation`] と
    /// 比較し、旧世代のハンドル・バッファの使用を検出する。
    generation: u64,
    phase: Phase,
    /// 現在この ordinal 上で実行中（`begin_driver_call` 済み・
    /// `CallToken` 未 drop）の演算数。[`invalidate`] の drain フェーズは
    /// これが 0 になるまで待つ。
    in_flight: u64,
    /// `invalidate` の実処理プローブが operation-local エラーで失敗した
    /// 連続回数。[`LIMIT_PROBE_RETRIES`] に達すると恒久 poison へ確定する
    /// （無限リトライを避ける fail-closed な上限）。
    probe_retry_count: u32,
    /// 現在 `invalidate_with` の retire ループで `Phase::Retiring` を
    /// 観測し `Condvar::wait` により駐機中（parked）のスレッド数。
    /// `Condvar` 自体は「現在待機中のスレッド数」を問い合わせる API を
    /// 持たないため、`invalidate_with` 内で明示的にカウントする
    /// （`became_waiter` の判定と対で 1 回だけ増減する）。並行 `invalidate`
    /// の統合テスト（`invalidate_with_concurrent_waiter_does_not_become_a_new_owner`）
    /// が「waiter が実際に `Condvar::wait` で駐機した後で初めて owner を
    /// 完了させる」という決定的な同期点を得るために使う（この値が 0 から
    /// 1 になった時点を観測すれば、waiter 自身の `invalidate_with` 呼び
    /// 出しが `Phase::Retiring` を観測し `wait` へ入ったことを保証できる。
    /// テストの外側から `Phase::Retiring` を別途ポーリングするだけでは
    /// 「waiter がまだ呼び出しさえ始めていない」状態と区別できず、
    /// owner を早期に完了させてしまうレースが起きうる）。将来的な
    /// 診断（「現在この ordinal の回復待ちで停止しているスレッド数」）
    /// にも転用できる。
    retiring_waiters: u64,
    /// CUDA Graph stream capture 中の区間（イシュー #1349・`docs/
    /// backend-cuda-graph-step-capture-design.md` §4.2）。`Some` の間は
    /// `begin_capture_session` が同一 ordinal への再入・別スレッドからの
    /// capture 開始を拒否し、`is_capturing_on_current_thread` が
    /// 同期点呼び出し（`memory.rs`／`ops.rs` の各ガード。`gemm.rs::
    /// synchronize()` は診断専用・本番ディスパッチから呼ばれないため
    /// 個別のガードを追加していない。`docs/backend-cuda-graph-step-
    /// capture-design.md` §3.2）の判定に使う。**さらに `begin_driver_call`
    /// 自身も本フィールドを検査し（codex-review P0 指摘対応）、capture
    /// を開始したスレッド以外からの driver 呼び出し全般を一律拒否する**
    /// （`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` は「capture を乱しうる
    /// driver API 呼び出し」の判定をスレッドローカルにする目的のモード
    /// であり、別スレッドが共有ストリームへ直接カーネル起動すること
    /// 自体を driver 側が防いでくれる保証ではないため、ホスト側で
    /// 明示的に排他する。`begin_driver_call` doc コメント参照）。
    capture: Option<std::thread::ThreadId>,
    /// `capture` が `Some` の区間のうち、**in_flight ドレインが完了した
    /// 後**だけ `true` になるサブフラグ（Cursor Bugbot High 指摘対応・
    /// PR #1390 再修正）。[`begin_capture_session`] がドレイン完了と
    /// **同一ロック区間内**で立てる（ロックを一旦手放してから別関数で
    /// 立てる設計は、drain 完了から本フラグ設定までの間に他スレッドの
    /// `begin_buffer_release` が素通りしてしまう競合窓を生むため不採用。
    /// `begin_capture_session` doc コメント「P0 再修正」参照）。
    ///
    /// **この区別が必要な理由（デッドロック回避）**: [`begin_buffer_release`]
    /// （`memory.rs::CudaBufferHandle::Drop` が使う）は「別スレッドが
    /// 実際に driver capture 中」の間だけ駐機し、`capture` が
    /// `Some`（ドレイン待機中を含む）というだけでは駐機しない。もし
    /// ドレイン待機中も駐機してしまうと、あるスレッド B が既に
    /// [`CallToken`] を保持したまま（＝ `in_flight` に計上済みのまま）
    /// 一時バッファを drop し、その `Drop` が `begin_buffer_release` 経由で
    /// 別スレッド A の capture 完了を待つ一方、A は
    /// `begin_capture_session` の drain で B の `in_flight` が 0 になるのを
    /// 待ち続ける——という相互待機（AB-BA デッドロック）が生じる。
    /// ドレイン中（`capturing_active == false`）は driver 側で実際に
    /// capture が始まっていないため、この間に他スレッドの
    /// `cuMemFreeAsync` が共有ストリームへ発行されても捕獲対象の graph を
    /// 汚染しない（捕獲はまだ始まっていない）。よってこの間は
    /// [`begin_buffer_release`] を通し、B の `in_flight` が速やかに
    /// 減ってドレインが完了できるようにする。真に危険な区間
    /// （driver capture が実際に進行中）でのみ [`begin_buffer_release`]
    /// を駐機させれば、`memory.rs` P0 の脆弱性（capture 中の共有
    /// ストリームへの無関係な解放混入）は防げる。
    capturing_active: bool,
}

impl Default for OrdinalState {
    fn default() -> Self {
        Self {
            generation: 0,
            phase: Phase::Active,
            in_flight: 0,
            probe_retry_count: 0,
            retiring_waiters: 0,
            capture: None,
            capturing_active: false,
        }
    }
}

/// CUDA Graph stream capture の区間を表す RAII ガード（イシュー #1349）。
/// `Drop` で `capture` を必ず解放する（`body()` が `?` による早期
/// return・panic のいずれで抜けても、capture フラグが残留して以降の
/// 全 driver 呼び出しが `begin_sync_point_call` に拒否され続ける事態を
/// 防ぐ。`CallToken` と同じ RAII 一本化方針。`.claude/rules/
/// coding-rust.md`）。
#[derive(Debug)]
pub(crate) struct CaptureGuard {
    ordinal: usize,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        // レジストリ取得・ロック取得が失敗しても（プロセス末期等）
        // panic できないため、失敗時は静かに諦める（`CallToken::drop`
        // と同じ方針）。
        if let Ok(cell) = ordinal_registry().entry(self.ordinal)
            && let Ok(mut state) = cell.0.lock()
        {
            state.capture = None;
            // codex-review P0 再指摘対応（PR #1390 再修正）: `capturing_active`
            // も必ず false へ戻す（`begin_capture_session` が drain 完了と
            // 同一ロック区間で立てる。`OrdinalState::capturing_active` doc
            // コメント参照。`stream.begin_capture` 自体が失敗した早期
            // return 経路でも `capturing_active` は既に true になって
            // いるため、ここで確実に戻す必要がある）。
            state.capturing_active = false;
            // `begin_buffer_release`（`memory.rs::CudaBufferHandle::Drop`
            // が使う）が `capturing_active` の解除を待って駐機している
            // 可能性がある（`begin_buffer_release` doc コメント参照）ため、
            // `in_flight` の drain 待ちと同じ `Condvar` で起こす。
            cell.1.notify_all();
        }
    }
}

/// 別スレッドの CUDA Graph capture が終わるまで、上限付きで待つ
/// （イシュー #3205・`docs/perf/infer-chain-graphcapture-cuda-ab.md` §3 の
/// R1(b) 是正）。
///
/// 役割: 推論チェーン（`DeviceParamStore::predict_device_chain`）の入口が
/// `DeviceContextCaptureInProgress` を受けたとき、`BackendOps::
/// wait_device_capture_idle` 経由で 1 回だけ呼ばれる。`begin_driver_call` 自体は
/// 待ち型にしない（学習 step 側は同エラーで直接実行へ落ちる契約のため）。
///
/// 契約（fail-closed）:
/// - このスレッドが `ordinal` 上で [`CallToken`] を保持している場合は待たず
///   `DeviceContextCaptureInProgress` を返す（`begin_capture_session` の
///   in_flight ドレインとの相互待ち＝自己デッドロックを防ぐ）。
/// - 待つのは `state.capture` が別スレッドのときだけ。`timeout` を過ぎたら
///   `DeviceContextCaptureInProgress` を返す（無限待ちしない）。
/// - phase が `Active` でない場合・capture が無い場合は待たず `Ok(())` を返す
///   （poison／Retiring の検査は呼び直された `begin_driver_call` が従来どおり行い、
///   本関数はそれらを弱めない）。
/// - `Ok(())` は「再試行してよい」であって「成功を保証する」ではない。
pub(crate) fn wait_foreign_capture_idle(
    ordinal: usize,
    timeout: std::time::Duration,
) -> Result<(), BackendError> {
    if has_in_flight_call_on_this_thread(ordinal) {
        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
    }
    let cell = ordinal_registry().entry(ordinal)?;
    let poisoned = |e: &dyn std::fmt::Display| {
        BackendError::DeviceContextPoisoned(format!(
            "context_cache::OrdinalState の Mutex が poison しました（ordinal={ordinal}）: {e}"
        ))
    };
    let deadline = std::time::Instant::now() + timeout;
    let me = std::thread::current().id();
    let mut state = cell.0.lock().map_err(|e| poisoned(&e))?;
    loop {
        if !matches!(state.phase, Phase::Active) {
            return Ok(());
        }
        match state.capture {
            Some(owner) if owner != me => {}
            _ => return Ok(()),
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
        }
        // `CaptureGuard::drop` が `notify_all` する同じ Condvar で起きる。
        let (next, _) = cell
            .1
            .wait_timeout(state, remaining)
            .map_err(|e| poisoned(&e))?;
        state = next;
    }
}

/// テスト専用: `ordinal` の in-flight 数を読む（`ops.rs` のチェーンスコープのテストが
/// 「トークンを取らなかった」ことを確かめる。本番ロジックは変えない）。
#[cfg(test)]
pub(crate) fn in_flight_for_test(ordinal: usize) -> u64 {
    let cell = ordinal_registry().entry(ordinal).expect("registry entry");
    let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
    state.in_flight
}

/// `graph::run_captured_sgd_step_segment` が stream capture 開始直前に 1 回だけ
/// 呼ぶ（イシュー #1349・codex-review P0 指摘対応）。同一 ordinal で既に
/// capture 中（別スレッド・同一スレッドいずれも）なら
/// [`BackendError::InvalidArgument`] で再入を拒否する
/// （`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` は同一 ordinal・同一
/// ストリームへの多重 capture を想定しない）。`Active` 以外の `phase`
/// （`Poisoned`／`Retiring`）でも同様に拒否する（fail-closed。capture
/// 開始を許してしまうと、直後の driver 呼び出しが健全でないコンテキスト
/// 上で行われる）。
///
/// **`in_flight` ドレイン（codex-review P0 指摘対応。`invalidate_with`
/// の retire→drain と同型のパターン）**: 本関数を呼ぶ時点で**呼び出し
/// スレッド自身は当該 ordinal の [`CallToken`] を 1 つも保持していない
/// 契約**とする（`graph::run_captured_sgd_step_segment` は cache miss を確認した
/// 直後・`begin_driver_call` を呼ぶ**前**に本関数を呼ぶよう構成する）。
/// この契約により、本関数がロック中に観測する `state.capture` を
/// `Some(current thread)` へ設定した瞬間から、以後の他スレッドの
/// [`begin_driver_call`] 呼び出しはすべて拒否される（新規呼び出しの
/// 遮断）一方、**このロック取得より前に既に [`begin_driver_call`] を
/// 通過し `in_flight` へ計上済みの呼び出し**（他スレッドが capture 開始
/// より前にカーネル起動を予約済みだが、実際の driver 呼び出しは
/// まだこれから行う場合）は、そのまま共有ストリームへ driver 呼び出しを
/// 発行しうる。これを許すと、capture 開始直後に「capture 対象外の
/// つもりだった」他スレッドのカーネル起動が graph へ意図せず混入する
/// （`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` は「別スレッドから同一
/// ストリームへの発行」自体を必ず防ぐ保証ではない。`begin_driver_call`
/// doc コメント参照）。そのため `state.capture` 設定後、`state.in_flight
/// == 0` になるまで [`Condvar`] で待ってから返す（[`CallToken::drop`]
/// が `notify_all` する。呼び出しスレッド自身は上記契約によりこの時点で
/// 0 件のため、待つのは常に他スレッド分のみで自己デッドロックしない）。
///
/// 返した [`CaptureGuard`] が drop されるまで
/// [`is_capturing_on_current_thread`] はこのスレッドに対して `true` を
/// 返す。
pub(crate) fn begin_capture_session(ordinal: usize) -> Result<CaptureGuard, BackendError> {
    // codex-review P1 指摘対応（イシュー #1349・PR #1390 再修正）:
    // 本関数 doc コメント「`in_flight` ドレイン」節が要求する契約
    // （呼び出しスレッド自身は当該 ordinal の `CallToken` を 1 つも
    // 保持していないこと）を、ロック取得・`state.capture` 設定より前に
    // 明示検査する。
    //
    // **デッドロック経路**: `memory.rs::MemoryOps::with_host_view` は
    // `CallToken` を保持したまま（＝ `with_driver_call` の閉じクロージャ
    // 内で）利用者のコールバック `f` を呼ぶ。そのコールバックの中から
    // 同じ ordinal に対して本関数が呼ばれた場合、契約検査なしでは
    // `state.capture` を設定した直後の `while state.in_flight != 0`
    // ドレイン待機が、まさにこの呼び出しスレッド自身が保持している
    // 外側の `CallToken`（`f` が戻るまで解放されない）を待ち続けることに
    // なり、`f` 自身が戻れない以上ドレインは永久に完了しない
    // （自己デッドロック）。`has_in_flight_call_on_this_thread` は
    // スレッドローカルな [`DRIVER_CALL_DEPTH`] のみを参照するため
    // `state` のロックを取得する前に安全に呼べる。
    if has_in_flight_call_on_this_thread(ordinal) {
        return Err(BackendError::InvalidArgument(format!(
            "begin_capture_session: ordinal {ordinal} cannot start a capture session while this \
             thread already holds an in-flight CallToken (re-entrant call from within a \
             with_driver_call-protected scope, e.g. MemoryOps::with_host_view's callback; this \
             would deadlock the in_flight drain)"
        )));
    }
    let cell = ordinal_registry().entry(ordinal)?;
    let mut state = cell.0.lock().map_err(|e| {
        BackendError::DeviceContextPoisoned(format!(
            "context_cache::OrdinalState の Mutex が poison しました（ordinal={ordinal}）: {e}"
        ))
    })?;
    match state.phase {
        Phase::Poisoned {
            unrecoverable: true,
        } => {
            return Err(BackendError::DeviceContextUnrecoverable {
                ordinal,
                probe_error: "device context is permanently poisoned; process restart required"
                    .to_string(),
            });
        }
        Phase::Poisoned {
            unrecoverable: false,
        } => {
            return Err(BackendError::DeviceContextPoisoned(format!(
                "ordinal {ordinal} is poisoned; call invalidate() to attempt recovery"
            )));
        }
        Phase::Retiring => {
            return Err(BackendError::DeviceContextRetiring { ordinal });
        }
        Phase::Active => {}
    }
    if let Some(owner) = state.capture {
        // codex-review P1 指摘対応（イシュー #1349・PR #1390 再々修正）:
        // 「このスレッド自身の再入」（真のプログラミング契約違反。
        // `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` は同一スレッド・同一
        // ストリームへの多重 capture を想定しない）と「別スレッドが
        // 既に capture 中」（一過性の競合。少し待てば解消しうる）を
        // 区別する。旧稿はいずれも `BackendError::InvalidArgument` で
        // 返していたため、`fandhe_ai_autodiff::optim::device_store::
        // DeviceParamStore::step` が graph capture を試みて後着になった
        // 場合にこれを恒久的な設定誤りと誤認し、`pending` を復元せず
        // `DeviceParamStore` を永久 poison してしまう欠陥があった
        // （`begin_driver_call` の同型の是正〈P0 コメント「Cursor Bugbot
        // 指摘対応」参照〉と対になる修正）。所有者が別スレッドの場合は
        // 専用の一過性 variant [`BackendError::DeviceContextCaptureInProgress`]
        // を返し、呼び出し元（`device_store.rs`）が pending を復元して
        // 再試行できるようにする。所有者が自スレッド自身の場合のみ
        // 従来どおり `InvalidArgument`（真の再入バグ）を返す。
        if owner == std::thread::current().id() {
            return Err(BackendError::InvalidArgument(format!(
                "begin_capture_session: ordinal {ordinal} is already capturing on this thread \
                 (CUDA Graph capture does not support re-entrant capture on a single stream)"
            )));
        }
        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
    }
    // 新規呼び出しの遮断はここで確定する（以後の他スレッド
    // `begin_driver_call` は `state.capture.is_some() && owner != self`
    // により拒否される）。
    state.capture = Some(std::thread::current().id());
    // 既存の別スレッド呼び出し（このロック取得より前に `begin_driver_call`
    // を通過済み）の完了を待つ（ドレイン）。
    while state.in_flight != 0 {
        state = cell.1.wait(state).map_err(|e| {
            BackendError::DeviceContextPoisoned(format!(
                "begin_capture_session の in_flight ドレイン待機中に Mutex が poison しました: \
                 {e}"
            ))
        })?;
    }
    // codex-review P0 再指摘対応（PR #1390 再修正。旧稿は
    // `graph::run_captured_sgd_step_segment` が実際の
    // `stream.begin_capture()` 成功後に別関数 `mark_capture_active` を
    // 呼んで立てていたが、drain 完了（ここ）から `stream.begin_capture()`
    // 呼び出しまでの間、ロックを一旦手放す窓が生じ、その間に別スレッドの
    // `begin_buffer_release`（`state.capturing_active` 未設定のため
    // 素通り）が `in_flight` を増減させて素通り、実際の driver capture
    // 開始と競合しうる〈`begin_buffer_release` doc コメント「P0 再修正」
    // の窓と同型〉）: **drain 完了と同一ロック区間内**で `capturing_active`
    // を立てる。`in_flight == 0` をこのロックの下で確認した直後のため、
    // この時点で存命の `BufferReleaseToken`（他スレッド分）は存在せず、
    // 以後の `begin_buffer_release` 呼び出しは（capture 開始スレッド
    // 自身を除き）必ずここで立てた `capturing_active` を見て駐機する
    // （`OrdinalState::capturing_active` doc コメント参照）。
    state.capturing_active = true;
    Ok(CaptureGuard { ordinal })
}

/// `ordinal` が現在このスレッド上で CUDA Graph capture 中かどうかを返す
/// （イシュー #1349）。`memory.rs`／`ops.rs` の同期点ガード
/// （`begin_sync_point_call`）が driver に触れる前の判定に使う（`gemm.rs::
/// synchronize()` は診断専用・本番ディスパッチから呼ばれないため対象外。
/// `docs/backend-cuda-graph-step-capture-design.md` §3.2）。
/// レジストリ自体が取得できない異常時は fail-closed（capture 中扱い＝
/// 同期点呼び出しを拒否する側）に倒す（`is_poisoned` と同じ方針）。
pub(crate) fn is_capturing_on_current_thread(ordinal: usize) -> bool {
    let Ok(cell) = ordinal_registry().entry(ordinal) else {
        return true;
    };
    let Ok(state) = cell.0.lock() else {
        return true;
    };
    state.capture == Some(std::thread::current().id())
}

/// [`begin_buffer_release`] が返す RAII トークン（codex-review P0 再指摘
/// 対応・PR #1390）。`memory.rs::CudaBufferHandle::Drop` はこのトークンを
/// 実際の `cudarc::driver::CudaSlice::drop`（`cuMemFreeAsync`/
/// `cuMemFree` の発行そのもの）が完了するまで保持し続ける契約とする
/// （[`begin_buffer_release`] doc コメント「P0 再修正」参照）。
#[derive(Debug)]
pub(crate) struct BufferReleaseToken {
    ordinal: usize,
    /// [`begin_buffer_release`] がレジストリ・ロック取得に成功し
    /// `state.in_flight` を実際に 1 増やせた場合のみ `true`。取得自体が
    /// 失敗した異常系（fail-open）では `false` のままとし、`Drop` で
    /// 対応する減算を行わない（増減の非対称による `in_flight` 破損を
    /// 防ぐ）。
    registered: bool,
}

impl Drop for BufferReleaseToken {
    fn drop(&mut self) {
        if !self.registered {
            return;
        }
        // レジストリ・ロック取得が失敗しても（プロセス末期等）`Drop` は
        // panic できないため、失敗時は静かに諦める（`CallToken::drop`
        // と同じ方針。稀な異常系でのみ `in_flight` がわずかに残留し
        // `invalidate` の drain を長引かせるだけで安全性は損なわない）。
        if let Ok(cell) = ordinal_registry().entry(self.ordinal)
            && let Ok(mut state) = cell.0.lock()
        {
            state.in_flight = state.in_flight.saturating_sub(1);
            cell.1.notify_all();
        }
    }
}

/// `memory.rs::CudaBufferHandle` の `Drop` 実装（codex-review P1 指摘
/// 対応。PR #1390）が、実際に `cudarc::driver::CudaSlice::drop`
/// （`cuMemFreeAsync`/`cuMemFree` をこのハンドルの `stream` へ直接
/// 発行する。`memory.rs` モジュール冒頭コメント「解放は `CudaSlice` の
/// `Drop` に一本化する」参照）を走らせる**前**に呼び、返した
/// [`BufferReleaseToken`] を実際の解放が終わるまで保持する契約とする。
///
/// **背景**: `CudaSlice::drop` は `begin_driver_call`／
/// `begin_capture_session` の排他機構を一切経由しない（`cudarc` 側の
/// 実装であり本クレートが介入できない）。そのため、あるスレッドが
/// `run_captured_sgd_step_segment`（`graph.rs`）で当該 ordinal を実際に
/// driver capture 中に、**別スレッド**が同じ ordinal 上の
/// `DeviceBuffer`（SGD 更新区間とは無関係な、例えば古い活性化テンソル）
/// を drop すると、その `cuMemFreeAsync` が capture 中の共有ストリームへ
/// 直接記録されてしまい、capture 対象の graph に「本来含めるつもりの
/// ない解放操作」が混入する（再生のたびに既に無効なポインタへ
/// `cuMemFreeAsync` を発行する二重解放相当の破損）。
///
/// **P0 再修正（codex-review 指摘。旧稿は「待ってから戻るだけ」だった）**:
/// 旧稿の `wait_until_not_capturing` は駐機から戻った直後にロックを
/// 手放していたため、戻った瞬間から実際の `cuMemFreeAsync` 発行までの
/// 間に**別の**capture セッションが開始・実際の driver capture まで
/// 進んでしまう競合窓が残っていた。本関数はこの窓を閉じるため、
/// 駐機が終わったら（ロックを保持したまま）[`CallToken`] と同じ
/// `state.in_flight` カウンタへ登録してから返す。以後
/// [`begin_capture_session`] が新たに呼ばれても、そのドレイン
/// （`state.in_flight == 0` 待ち）は本トークンが drop される（＝実際の
/// 解放が完了する）までブロックされるため、「駐機解除後・解放発行前」
/// の間に新しい capture が実際に始まることはない。
///
/// **駐機条件は「実際に driver capture が進行中」（[`OrdinalState::
/// capturing_active`]）のみ（Cursor Bugbot High 指摘対応・PR #1390
/// 再修正）**: `state.capture` が `Some`（`begin_capture_session` の
/// in_flight ドレイン待機中を含む）というだけでは駐機しない。`capture`
/// だけを条件にすると、既に [`CallToken`] を保持したまま（＝
/// `in_flight` に計上済みのまま）一時バッファを drop する別スレッドが
/// 本関数で駐機し、一方 capture 側は当のスレッドの `in_flight` が
/// 減るのを待ち続けるという相互待機（Cursor Bugbot 指摘のデッドロック）
/// が生じる。`capturing_active` のみを条件にすることで、ドレイン中
/// （driver 側はまだ capture していない）の解放は素通しし、実際に
/// capture が進行中の区間だけを対象にする（`capturing_active` doc
/// コメント参照）。
///
/// **capture 中のスレッド自身**からの呼び出しは待たずに即座に登録・
/// 返す（`state.capture == Some(current thread)` の場合。同一スレッドが
/// 自身の capture 中に意図してバッファを解放するケース〈capture 本体が
/// テンポラリを確保・解放する場合等〉を自己デッドロックさせないため。
/// この場合の解放は「このスレッド自身が構成している capture の一部」
/// として cudarc の `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` 契約の範囲内
/// であり、本関数の対象外＝呼び出し元〈`graph.rs`〉の責務とする）。
///
/// `Drop::drop` から呼ばれる想定のため `Result` を返さない。レジストリ・
/// ロック取得の失敗時は他の `Drop` 実装（[`CaptureGuard::drop`]・
/// [`CallToken::drop`]）と同じ方針で静かに諦め、`registered: false` の
/// トークンを返す（fail-open。これ以上安全にできることがない）。
pub(crate) fn begin_buffer_release(ordinal: usize) -> BufferReleaseToken {
    let Ok(cell) = ordinal_registry().entry(ordinal) else {
        return BufferReleaseToken {
            ordinal,
            registered: false,
        };
    };
    let current = std::thread::current().id();
    let Ok(mut state) = cell.0.lock() else {
        return BufferReleaseToken {
            ordinal,
            registered: false,
        };
    };
    while state.capturing_active && state.capture != Some(current) {
        state = match cell.1.wait(state) {
            Ok(s) => s,
            Err(_) => {
                return BufferReleaseToken {
                    ordinal,
                    registered: false,
                };
            }
        };
    }
    state.in_flight += 1;
    BufferReleaseToken {
        ordinal,
        registered: true,
    }
}

/// 同期点（ホスト⇔デバイス転送・確保・解放・明示同期）となる driver
/// 呼び出しの入口が使う（イシュー #1349・`docs/backend-cuda-graph-step-
/// capture-design.md` §4.2）。`begin_driver_call` と同じ排他区間で
/// `ordinal` の capture 状態を検査し、現在のスレッドが capture 中なら
/// **driver に一切触れる前に** [`BackendError::Unsupported`] で拒否する
/// （capture 中の同期呼び出しは `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`
/// 等で driver 自身も拒否するが、それを待たずアプリケーション層で
/// 早期に検出することで、driver 側のエラーを sticky 分類して意図せず
/// ordinal を poison してしまう事態を避ける——同期点呼び出しの誤りは
/// 呼び出し元の契約違反であり、デバイスコンテキスト自体は健全な
/// ままにしてよいため）。`what` は診断メッセージ用の呼び出し名
/// （`"upload"`／`"download"`／`"alloc_zeroed"`／`"synchronize"` 等）。
///
/// capture 中でなければ [`begin_driver_call`] へそのまま委譲する。
///
/// イシュー #3608: 本番の同期点入口（`ops.rs`／`memory.rs` の `with_sync_point_call`）は待ち型
/// [`begin_sync_point_call_waiting`] へ移行したため、即時拒否版は「待たない契約」を固定する
/// テスト専用として残す。
#[cfg(test)]
pub(crate) fn begin_sync_point_call(
    ordinal: usize,
    resource_generations: &[u64],
    what: &'static str,
) -> Result<CallToken, BackendError> {
    if is_capturing_on_current_thread(ordinal) {
        return Err(BackendError::Unsupported(format!(
            "cuda graph capture: {what} is a host synchronization point and cannot be captured"
        )));
    }
    begin_driver_call(ordinal, resource_generations)
}

/// 通常操作の入口が別スレッドの capture を待つ上限（イシュー #3608・
/// `docs/backend-cuda-graph-step-capture-design.md` §8.12.5.2）。
///
/// 本番は 1000 ms（`autodiff` 側の `TRAIN_CAPTURE_WAIT_TIMEOUT` と同値）。`cfg(test)` は
/// 30 ms（CI のテストが期限切れを短時間で確かめるため）。実機の並行テスト
/// （`tests/train_graph_out_of_chain_wait_3608.rs`）は integration test としてビルドされるので
/// 本番値で走る。
#[cfg(not(test))]
pub(crate) const DRIVER_CALL_CAPTURE_WAIT_TIMEOUT: std::time::Duration =
    std::time::Duration::from_millis(1000);
#[cfg(test)]
pub(crate) const DRIVER_CALL_CAPTURE_WAIT_TIMEOUT: std::time::Duration =
    std::time::Duration::from_millis(30);

/// [`begin_driver_call`] の待ち型（イシュー #3608・設計 §8.12.5 の方式 (B)）。
///
/// 役割: チェーン外の通常操作（`ops.rs`／`memory.rs` の `with_driver_call`・
/// `with_sync_point_call`・カーネル側 [`with_driver_call`] 等）の入口が使う。別スレッドが
/// 同じ ordinal で capture 中なら、終了を `timeout` まで待ってから取り直す。
/// [`begin_driver_call`] 自体は即時拒否の契約のまま変えない（graph.rs・
/// `captured_segment_key`・`begin_device_chain_scope` は即時エラーが前提）。
///
/// 手順: (1) [`begin_driver_call`] を試す → (2) `DeviceContextCaptureInProgress` のときだけ、
/// **このスレッドがどの ordinal のトークンも持たない場合に限り**
/// [`wait_foreign_capture_idle`] で待つ → (3) 期限まで (1) へ戻る。
/// - トークン保持時は待たず即エラー（自己デッドロック・ordinal をまたぐ待ちの輪を防ぐ）。
/// - Poisoned／Unrecoverable／Retiring／Stale 等は待たずにそのまま返す。
/// - 待つのは driver に触れる前の入口だけで、呼び出し側の `f` を再実行しない
///   （演算の二重書き込みなし）。
/// - 競合がなければ (1) の 1 回で返り、追加コストは無い。
/// - 期限切れは `DeviceContextCaptureInProgress { ordinal }`（新しい variant は足さない）。
pub(crate) fn begin_driver_call_waiting(
    ordinal: usize,
    resource_generations: &[u64],
    timeout: std::time::Duration,
) -> Result<CallToken, BackendError> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match begin_driver_call(ordinal, resource_generations) {
            Err(BackendError::DeviceContextCaptureInProgress { .. }) => {}
            other => return other,
        }
        if has_any_in_flight_call_on_this_thread() {
            return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
        }
        FOREIGN_CAPTURE_WAIT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        wait_foreign_capture_idle(ordinal, remaining)?;
    }
}

/// [`begin_driver_call_waiting`] が別スレッドの capture を待つ分岐へ入った累計回数
/// （イシュー #3608 の codex 指摘対応）。GB10 の並行回帰テストが「待機経路に実際に到達した」
/// ことを観測するための診断用カウンタで、挙動には影響しない。
static FOREIGN_CAPTURE_WAIT_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// [`FOREIGN_CAPTURE_WAIT_COUNT`] の現在値（`graph::out_of_chain_capture_wait_count` が再公開）。
pub(crate) fn foreign_capture_wait_count() -> u64 {
    FOREIGN_CAPTURE_WAIT_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`begin_sync_point_call`] の待ち型（イシュー #3608）。判定順は従来どおり、先に
/// 「このスレッドが capture 中か」を見て `Unsupported` で即拒否し（待たない）、
/// そうでなければ [`begin_driver_call_waiting`] へ委ねる。
pub(crate) fn begin_sync_point_call_waiting(
    ordinal: usize,
    resource_generations: &[u64],
    what: &'static str,
    timeout: std::time::Duration,
) -> Result<CallToken, BackendError> {
    if is_capturing_on_current_thread(ordinal) {
        return Err(BackendError::Unsupported(format!(
            "cuda graph capture: {what} is a host synchronization point and cannot be captured"
        )));
    }
    begin_driver_call_waiting(ordinal, resource_generations, timeout)
}

/// `invalidate` の実処理プローブの再試行上限（モジュール冒頭コメント
/// 「state 遷移」参照）。operation-local な失敗が続く場合、無限に
/// リトライせず恒久 poison（`unrecoverable: true`）へ確定する。
const LIMIT_PROBE_RETRIES: u32 = 3;

/// ordinal をキーとする [`OrdinalState`] レジストリ。テスト容易性のため
/// static に依存しない構造体として切り出す（`get_or_build` テストと
/// 同方針。本番経路は [`ordinal_registry`] が返すプロセスワイド static
/// インスタンスを使う）。
/// ordinal 単位の `(Mutex<OrdinalState>, Condvar)` セルへの共有ハンドル
/// （clippy `type_complexity` 回避。実体は [`OrdinalRegistry`] 参照）。
type OrdinalCell = Arc<(Mutex<OrdinalState>, Condvar)>;

// 本 PR（#1064）で `ops.rs`／`memory.rs` の BackendOps／MemoryOps 実装
// 入口（`with_driver_call` ヘルパー経由）から `begin_driver_call` を
// 呼ぶよう結線した（Phase C。旧コメント「Phase C は #1062 へ引き継ぐ」は
// 解消済み）ため、以降の `OrdinalRegistry`・`ordinal_registry`・
// `CallToken`・`begin_driver_call`・`observe_driver_result`・
// `current_generation`・`ResultClass`・`classify_cuda_result` は本番経路
// から実際に呼ばれる（`#[allow(dead_code)]` 不要）。
struct OrdinalRegistry {
    states: Mutex<HashMap<usize, OrdinalCell>>,
}

impl OrdinalRegistry {
    fn new() -> Self {
        Self {
            states: Mutex::new(HashMap::new()),
        }
    }

    /// `ordinal` に対応する `(Mutex<OrdinalState>, Condvar)` を取得する
    /// （未登録なら `OrdinalState::default()` で新規登録）。
    fn entry(&self, ordinal: usize) -> Result<OrdinalCell, BackendError> {
        let mut guard = self.states.lock().map_err(|e| {
            BackendError::DeviceContextPoisoned(format!(
                "context_cache::OrdinalRegistry の Mutex が poison しました: {e}"
            ))
        })?;
        Ok(Arc::clone(guard.entry(ordinal).or_insert_with(|| {
            Arc::new((Mutex::new(OrdinalState::default()), Condvar::new()))
        })))
    }
}

/// プロセスワイドな [`OrdinalRegistry`]（本番経路が使う唯一のインスタンス。
/// テストは [`OrdinalRegistry::new`] で独立インスタンスを使う）。
fn ordinal_registry() -> &'static OrdinalRegistry {
    static REGISTRY: OnceLock<OrdinalRegistry> = OnceLock::new();
    REGISTRY.get_or_init(OrdinalRegistry::new)
}

/// 1 回の driver 呼び出し（1 演算）に対応するトークン。[`begin_driver_call`]
/// が発行し、`Drop` で `in_flight` を 1 減らし [`invalidate`] の drain 待ち
/// （`Condvar::notify_all`）へ通知する。演算関数のスコープ末尾で自然に
/// drop される（`?` によるアーリーリターン・panic 経路でも解放される。
/// `.claude/rules/coding-rust.md` の RAII 一本化方針と同型）。
#[derive(Debug)]
pub(crate) struct CallToken {
    ordinal: usize,
    generation: u64,
}

impl CallToken {
    /// `begin_driver_call` がこのトークンを発行した時点の世代
    /// （イシュー #1349 `ops.rs::CudaBackendOps::captured_segment_key`／
    /// `run_captured_sgd_step_segment` が `SegmentKey::generation` の
    /// 導出に使う。`current_generation` を別途再ロックする代わりに
    /// トークン発行時点の値をそのまま使うことで、`begin_driver_call` の
    /// poison／世代検査と `SegmentKey` の世代が常に同一ロック区間の値に
    /// 揃う）。
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
}

impl Drop for CallToken {
    fn drop(&mut self) {
        // レジストリ取得・ロック取得が失敗しても（プロセス末期等）
        // Drop は panic できないため、失敗時は静かに諦める
        // （in_flight のわずかな不整合は `invalidate` の drain を長引かせる
        // だけで安全性を損なわない。fail-open にはならない）。
        if let Ok(cell) = ordinal_registry().entry(self.ordinal)
            && let Ok(mut state) = cell.0.lock()
        {
            state.in_flight = state.in_flight.saturating_sub(1);
            cell.1.notify_all();
        }
        // Cursor Bugbot 指摘対応（PR #1390 再々修正）: `DRIVER_CALL_DEPTH`
        // のネスト深度も対で減らす（`begin_driver_call` doc コメント
        // 「# 対策」節参照）。レジストリ・ロック取得の成否に関わらず
        // 必ず実行する（スレッドローカルであり `Mutex` poison の影響を
        // 受けない）。
        decrement_driver_call_depth(self.ordinal);
    }
}

/// 演算入口（`ops.rs` の各公開メソッド）が driver 呼び出し直前に 1 回だけ
/// 呼ぶ（イシュー #1013 設計文書 §9 item 9「TOCTOU 回避のため事前検査を
/// 別ステップにしない」）。
///
/// `resource_generations` には、当該演算が触れる全デバイスバッファ・
/// ハンドルの [`fandhe_ai_tensor_core::buffer::DeviceBuffer::generation`]
/// を渡す。現行世代（`ordinal` の `generation`）と 1 つでも不一致なら
/// [`BackendError::StaleDeviceGeneration`] で拒否する（`in_flight` は
/// 変更しない。世代不一致は「投入前」の拒否であり実行そのものが
/// 行われないため）。
///
/// 拒否条件（`phase` 優先）: `Poisoned{false}` →
/// [`BackendError::DeviceContextPoisoned`]、`Poisoned{true}` →
/// [`BackendError::DeviceContextUnrecoverable`]、`Retiring` →
/// [`BackendError::DeviceContextRetiring`]。`Active` かつ世代一致なら
/// `in_flight += 1` して [`CallToken`] を返す。
///
/// **CUDA Graph capture 中の排他制御（イシュー #1349・codex-review P0
/// 指摘・`docs/backend-cuda-graph-step-capture-design.md` §4.2）**:
/// `state.capture`（capture 開始スレッドの [`std::thread::ThreadId`]）が
/// `Some` の間、**capture を開始したスレッド以外**からの本関数呼び出しは
/// [`BackendError::DeviceContextCaptureInProgress`] で拒否する（driver に
/// 一切触れる前。`begin_sync_point_call` と同じ「早期拒否」方針。この
/// variant は一過性の競合を表し `Unsupported` とは意味が異なる——
/// Cursor Bugbot 指摘対応・PR #1390 是正。`tensor-core::device::
/// BackendError::DeviceContextCaptureInProgress` doc コメント参照）。`CU_STREAM_
/// CAPTURE_MODE_THREAD_LOCAL` は「capture を乱しうる driver API 呼び
/// 出し」を capture 開始スレッドに限定する目的のモードであり、
/// **別スレッドが同じ共有ストリームへ直接カーネル起動すること自体を
/// driver 側が防いでくれる保証ではない**（起動する演算・driver バージョン
/// 依存の未定義動作になりうる）。そのため本関数がホスト側で明示的に
/// 排他する: 別スレッドの呼び出しは capture 完了（[`CaptureGuard`] の
/// drop）まで一律拒否し、SGD 更新等が capture 中の graph へ意図せず
/// 混入する事態を防ぐ。**capture を開始したスレッド自身**の呼び出しは
/// 通す（`graph::run_captured_sgd_step_segment` の `body()` 実行自体が同一
/// スレッドから `begin_driver_call` 経由で実カーネルを起動する契約の
/// ため。再入拒否ではなく同一スレッドの正常フロー）。
///
/// **本関数は即時拒否の契約のまま**（イシュー #3608・設計 §8.12.5）。待たない入口が前提の
/// 呼び出し元（graph.rs・`captured_segment_key`・`begin_device_chain_scope`）はこちらを使う。
/// チェーン外の通常操作の入口は待ち型の [`begin_driver_call_waiting`] を使う。
pub(crate) fn begin_driver_call(
    ordinal: usize,
    resource_generations: &[u64],
) -> Result<CallToken, BackendError> {
    let cell = ordinal_registry().entry(ordinal)?;
    let mut state = cell.0.lock().map_err(|e| {
        BackendError::DeviceContextPoisoned(format!(
            "context_cache::OrdinalState の Mutex が poison しました（ordinal={ordinal}）: {e}"
        ))
    })?;
    match state.phase {
        Phase::Poisoned {
            unrecoverable: true,
        } => {
            return Err(BackendError::DeviceContextUnrecoverable {
                ordinal,
                probe_error: "device context is permanently poisoned; process restart required"
                    .to_string(),
            });
        }
        Phase::Poisoned {
            unrecoverable: false,
        } => {
            return Err(BackendError::DeviceContextPoisoned(format!(
                "ordinal {ordinal} is poisoned; call invalidate() to attempt recovery"
            )));
        }
        Phase::Retiring => {
            return Err(BackendError::DeviceContextRetiring { ordinal });
        }
        Phase::Active => {}
    }
    if let Some(owner) = state.capture
        && owner != std::thread::current().id()
        && !has_in_flight_call_on_this_thread(ordinal)
    {
        // Cursor Bugbot 指摘対応（PR #1390 再々修正）: このスレッドが
        // `ordinal` 上で既に `CallToken` を 1 つ以上保持している
        // （`DRIVER_CALL_DEPTH` 参照）場合はこの拒否をスキップする。
        // これは「ネストした `with_driver_call` 呼び出し」（`gemm.rs::
        // CudaGemm::with_driver_call` 等が `ops.rs` の排他区間の内側で
        // 二重に `begin_driver_call` を呼ぶ経路）が、別スレッドが
        // ちょうど `begin_capture_session` の drain 待機に入った直後の
        // 窓で不当に拒否され、`begin_capture_session` が正当に待って
        // いる in-flight 作業自体を失敗させてしまう欠陥（Cursor Bugbot
        // 指摘「Nested GEMM lock fails in-flight work」）の是正。
        // poison／世代検査（このガードより前）はスキップしない。
        //
        // Cursor Bugbot 指摘対応（PR #1390 是正）: 旧稿は
        // `BackendError::Unsupported` を返していたが、この variant は
        // 「恒久的な未実装・設定誤り」を意味する契約（`captured_segment_key`
        // の legacy stream 判定等）で使われるため、`fandhe_ai_autodiff::
        // optim::device_store::DeviceParamStore::step` の graph 可用性
        // 問い合わせがこの一過性の競合（別スレッドが capture 中なだけ）を
        // 恒久的失敗と誤認して `DeviceParamStore` を永久 poison してしまう
        // 欠陥があった（関連: `ops.rs::CudaBackendOps::captured_segment_key`・
        // `device_store.rs` の該当 `match`）。専用の `BackendError::
        // DeviceContextCaptureInProgress` variant（`tensor-core::device`）を
        // 返すことで、恒久的失敗と型レベルで区別できるようにする。
        return Err(BackendError::DeviceContextCaptureInProgress { ordinal });
    }
    let current_generation = state.generation;
    if let Some(&stale) = resource_generations
        .iter()
        .find(|&&g| g != current_generation)
    {
        return Err(BackendError::StaleDeviceGeneration {
            ordinal,
            resource_generation: stale,
            current_generation,
        });
    }
    state.in_flight += 1;
    // Cursor Bugbot 指摘対応（PR #1390 再々修正）: `DRIVER_CALL_DEPTH`
    // をロック解放後に更新すると、他スレッドから見た `in_flight` と
    // このスレッドから見た「自分のネスト深度」の更新順序に意味は
    // ないため、ロック区間の外（drop 後）で構わない（`DRIVER_CALL_DEPTH`
    // はスレッドローカルであり `state` の排他制御と独立）。
    increment_driver_call_depth(ordinal);
    Ok(CallToken {
        ordinal,
        generation: current_generation,
    })
}

/// `CudaGemm`（`gemm.rs`）・`CudaWmmaGemm`（`gemm_wmma.rs`）・
/// `CudaMmaGemm`（`gemm_mma.rs`）・`CudaMmaTf32Gemm`（`gemm_mma_tf32.rs`）・
/// `CudaMmaTf32x3Gemm`（`gemm_mma_tf32x3.rs`）・`CudaTranspose`
/// （`transpose.rs`）が公開 driver 呼び出し系メソッド（H2D 転送・確保・
/// カーネル起動・D2H readback）を CUDA Graph capture 排他へ参加させる
/// 共通ヘルパー（codex-review P0 指摘対応・PR #1390 再々修正。
/// `gemm.rs::CudaGemm::with_driver_call` を汎化し重複実装を避ける）。
///
/// これらの構造体の公開低レベル API はいずれも `CudaBackendOps`
/// （`ops.rs`）を経由せず crate 外から直接呼び出せるベンチ・診断専用の
/// 入口であり（`gemm.rs::CudaGemm::upload_f32` ドキュメンテーション
/// コメント「PyTorch 参照計測」参照）、従来はこれらの呼び出しが
/// `begin_driver_call` の capture 排他検査を一切通らず、共有ストリームへ
/// 直接転送・確保・カーネル起動を発行していた（別スレッドが SGD capture
/// 中でも拒否されず、drain・拒否を迂回して一時バッファ等の無関係な操作が
/// graph に混入しうる欠陥。codex-review 指摘）。本ヘルパーを各公開
/// エントリの本体先頭で呼ぶことで、直接構築・`ops.rs` 経由いずれの
/// 呼び出し経路でも同じ排他区間を通るようにする。
///
/// `resource_generations` は空スライス固定（`gemm.rs::CudaGemm::
/// with_driver_call` doc コメントと同じ理由。呼び出し元がホスト
/// `&[f32]`／`&[f16]` 引数のみを読み書きし、呼び出しを跨いで生存する
/// 既存 `DeviceBuffer` を検査対象に持たないため）。
///
/// `f` の呼び出しより先に [`CallToken`] を束縛することで、Rust の drop
/// 順序（宣言の逆順）により `f` 内部で確保するデバイスバッファの解放が
/// 必ずこのトークンの生存区間の内側で起こる（`with_driver_call` doc
/// コメント「解放」節と同じ設計判断）。
///
/// **ネスト経路（Cursor Bugbot 指摘対応）**: `ops.rs::CudaBackendOps::
/// with_driver_call` が既に確立した排他区間の内側から本関数が呼ばれる
/// 経路（`ops.rs::CudaBackendOps::gemm` の `Tf32`／`Tf32x3` 分岐）が
/// 実在する。この場合 [`begin_driver_call`] は [`DRIVER_CALL_DEPTH`]
/// によりこのスレッドの既存 in-flight 作業を検出し、別スレッドが
/// ちょうど capture を開始した直後の窓でも不当に拒否しない
/// （[`begin_driver_call`] doc コメント「CUDA Graph capture 中の排他
/// 制御」節参照）。
pub(crate) fn with_driver_call<T>(
    ordinal: usize,
    f: impl FnOnce() -> Result<T, CudaError>,
) -> Result<T, CudaError> {
    // イシュー #3608: 通常操作の入口なので別スレッドの capture を上限付きで待つ
    // （契約は [`begin_driver_call_waiting`]）。`BackendError` のまま待ってから従来どおり
    // `CaptureExclusionRejected` へ写す（文字列化した後では判定しない）。
    let token =
        begin_driver_call_waiting(ordinal, &[], DRIVER_CALL_CAPTURE_WAIT_TIMEOUT).map_err(|e| {
            CudaError::CaptureExclusionRejected {
                detail: e.to_string(),
            }
        })?;
    observe_cuda_result(ordinal, &token, f())
}

/// driver 呼び出しの結果を観測し、sticky エラーなら ordinal を poison
/// する（イシュー #1013 設計文書 §5「エラー伝播」）。ラッパー型の
/// `observe` 委譲（`self.stream.xxx(..)?` → `self.observe(token,
/// self.stream.xxx(..))?`）から呼ばれる想定。
///
/// `in_flight` は変更しない（解放は [`CallToken`] の `Drop` のみ。
/// TOCTOU・二重減算を避けるため本関数の責務に含めない）。`Retiring` 中に
/// sticky を観測しても `phase` を上書きしない（`invalidate` の drain を
/// 永久待機させないため。`invalidate` 自身がストリーム同期・プローブで
/// 別途エラーを検出する）。`Err` はそのまま呼び出し元へ返す
/// （分類・poison 化は副作用であり戻り値は変えない）。
pub(crate) fn observe_driver_result<T>(
    ordinal: usize,
    token: &CallToken,
    result: Result<T, cudarc::driver::result::DriverError>,
) -> Result<T, cudarc::driver::result::DriverError> {
    if let Err(ref e) = result
        && classify_cuda_result(e) == ResultClass::Sticky
        && let Ok(cell) = ordinal_registry().entry(ordinal)
        && let Ok(mut state) = cell.0.lock()
        && state.generation == token.generation
        && state.phase == Phase::Active
    {
        state.phase = Phase::Poisoned {
            unrecoverable: false,
        };
    }
    result
}

/// [`observe_driver_result`] の `CudaError` 版（イシュー #1013 設計文書
/// §9 item 7・本 PR #1064 の Phase C 結線）。
///
/// `ops.rs`／`memory.rs` の演算入口は、内部の `gemm.rs`／`elementwise.rs`／
/// `softmax.rs`／`rmsnorm.rs`／`sgd.rs` の起動 API から
/// `Result<T, CudaError>` を受け取る（これらは `?` により
/// `cudarc::driver::result::DriverError` を必ず [`CudaError::Driver`] へ
/// 変換する契約。`error.rs` の `impl From<DriverError> for CudaError`
/// 参照）。本関数はその境界で 1 回だけ呼び、`CudaError::Driver(e)` のみを
/// [`observe_driver_result`] へ委譲して分類・poison 化する
/// （`CudaError::Driver` 以外の variant は driver 呼び出し由来ではない
/// ため素通しする）。
///
/// `?` チェーンは最初に失敗した 1 回の driver 呼び出しで早期 return する
/// ため（本クレート全体の契約。個々の `.launch()`／`clone_htod`／
/// `clone_dtoh`／`synchronize()` はいずれも `?` で直結している）、演算
/// 内部で複数回の driver 呼び出しが起きても、呼び出し元まで伝播する
/// `CudaError` は常にその「最初に失敗した 1 回」を表す。したがって
/// 演算入口で 1 個の [`CallToken`]（`begin_driver_call` で 1 回だけ取得）
/// に対して本関数を 1 回呼ぶだけで、個々の内部呼び出しをすべて
/// `observe_driver_result` でラップした場合と同じ分類結果が得られる
/// （成功した先行呼び出しは `Ok` のため観測しても副作用がない）。
pub(crate) fn observe_cuda_result<T>(
    ordinal: usize,
    token: &CallToken,
    result: Result<T, CudaError>,
) -> Result<T, CudaError> {
    match result {
        Err(CudaError::Driver(e)) => match observe_driver_result::<()>(ordinal, token, Err(e)) {
            Err(e) => Err(CudaError::Driver(e)),
            Ok(()) => unreachable!(
                "observe_driver_result passes Err(_) through unchanged; it cannot turn an \
                 Err input into Ok"
            ),
        },
        other => other,
    }
}

/// [`observe_cuda_result`] の「値を消費しない」版（codex-review P0
/// 指摘・PR #1064 追補）。
///
/// `pool.rs::ReleaseCacheError` のように、driver 呼び出しの失敗を
/// `CudaError` 単体ではなく他のコンテキスト情報（`ReleasePhase` 等）と
/// 組にして保持する独自エラー型が呼び出し元に存在する場合、
/// `observe_cuda_result` のように `Result<T, CudaError>` を消費・再構築
/// させると呼び出し元の型情報（phase 等）が失われる。本関数は
/// `&CudaError`（借用）のみを受け取り、sticky エラーなら ordinal を
/// poison する副作用だけを行う（戻り値なし）。呼び出し元は自身の
/// エラー型（`ReleaseCacheError` 等）から `&CudaError` を取り出して
/// 本関数へ渡し、その後は自身のエラー型のまま `BackendError` へ変換
/// してよい（`ops.rs::CudaBackendOps::release_cached_device_memory`
/// 参照）。
pub(crate) fn observe_cuda_error_ref(ordinal: usize, token: &CallToken, err: &CudaError) {
    if let CudaError::Driver(e) = err {
        // `observe_driver_result` は `Result` を消費・再構築する設計だが、
        // 分類・poison化の副作用だけが必要なため `Err` を渡して結果を
        // 捨てる（`observe_driver_result` は `Err(_)` を無変更で返す契約
        // のため、ここで戻り値を調べる必要はない）。
        let _ = observe_driver_result::<()>(ordinal, token, Err(*e));
    }
}

/// `ordinal` が現在 poison 状態（`Poisoned{..}`。`unrecoverable` の
/// いずれも含む）かを返す。
// 本番経路では `begin_driver_call` が同等の poison 判定を内包する
// ため個別に呼ぶ必要がなく、`#[cfg(test)] mod poison_state_tests`
// からのみ参照される。テスト・将来の診断 CLI（`docs/
// guardrail-self-repair-cli.md` 系の拡張）用の公開面として残す。
#[allow(dead_code)]
pub(crate) fn is_poisoned(ordinal: usize) -> bool {
    let Ok(cell) = ordinal_registry().entry(ordinal) else {
        // レジストリ自体が取得できない異常時は fail-closed（poison 扱い）
        // に倒す（呼び出し元が「安全側」の判定を得られるようにする）。
        return true;
    };
    let Ok(state) = cell.0.lock() else {
        return true;
    };
    matches!(state.phase, Phase::Poisoned { .. })
}

/// `ordinal` の現行世代を返す（レジストリ未取得時は `0`。新規 ordinal は
/// `OrdinalState::default()` の世代 `0` と整合する）。
pub(crate) fn current_generation(ordinal: usize) -> u64 {
    let Ok(cell) = ordinal_registry().entry(ordinal) else {
        return 0;
    };
    let Ok(state) = cell.0.lock() else {
        return 0;
    };
    state.generation
}

/// `invalidate` の実処理プローブが検出しうる失敗の分類
/// （[`invalidate_with`] のテスト注入用クロージャの戻り値）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// 本 PR（#1064）で検出側（`begin_driver_call`／`observe_driver_result`・
// `observe_cuda_result`）は `ops.rs`／`memory.rs` へ結線済みだが、回復側
// （`invalidate_with` を実 CUDA のストリーム同期・プローブクロージャで
// 呼び出す経路）はスコープ外のまま残す（poison 後の自動再生成は本 PR の
// 対象外。呼び出し元は #1062 へ引き継ぐ）。`ProbeFailure` は
// `invalidate_with` のテスト注入用クロージャの戻り値としてのみ使われる
// ため、本番経路では未使用のまま。
#[allow(dead_code)]
enum ProbeFailure {
    /// 一時的・当該試行固有の失敗（例: OOM）。再試行の余地がある。
    OperationLocal,
    /// sticky なデバイス異常。即座に恒久 poison へ確定する。
    Sticky,
    /// プローブの往復値が一致しなかった（データ破損の兆候）。sticky と
    /// 同様に即座に恒久 poison へ確定する。
    Mismatch,
}

/// sticky（デバイス全体に影響し続ける） / operation-local（当該呼び出し
/// 固有）の分類（イシュー #1013 設計文書 §5）。**未知の `CUresult` は
/// sticky 側へ倒す**（fail-closed。個々のエラーコードを網羅できていない
/// 場合に fail-open にしないための既定）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultClass {
    Sticky,
    OperationLocal,
}

fn classify_cuda_result(err: &cudarc::driver::result::DriverError) -> ResultClass {
    use cudarc::driver::sys::CUresult::*;
    // operation-local: 当該呼び出しの引数・リソース状況に起因し、以降の
    // 呼び出しには影響しない既知のエラーコード。
    match err.0 {
        CUDA_ERROR_INVALID_VALUE
        | CUDA_ERROR_INVALID_HANDLE
        | CUDA_ERROR_OUT_OF_MEMORY
        | CUDA_ERROR_INVALID_IMAGE
        | CUDA_ERROR_NO_BINARY_FOR_GPU
        | CUDA_ERROR_NOT_FOUND
        | CUDA_ERROR_INVALID_PTX
        | CUDA_ERROR_UNSUPPORTED_PTX_VERSION => ResultClass::OperationLocal,
        // CUDA Graph capture 系エラー（イシュー #1349）: capture の失敗は
        // driver 内部の capture 状態機械そのものを壊しうる（NVIDIA の
        // 規定では capture 失敗後のストリームは `end_capture` するまで
        // 使用不能）ため sticky 側へ明示的に固定する（`_` の wildcard に
        // 依存せず意図をコード化する。`docs/backend-cuda-graph-step-
        // capture-design.md` §4.2 F6）。
        CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        | CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
        | CUDA_ERROR_STREAM_CAPTURE_MERGE
        | CUDA_ERROR_STREAM_CAPTURE_UNMATCHED
        | CUDA_ERROR_STREAM_CAPTURE_UNJOINED
        | CUDA_ERROR_STREAM_CAPTURE_ISOLATION
        | CUDA_ERROR_STREAM_CAPTURE_IMPLICIT
        | CUDA_ERROR_CAPTURED_EVENT
        | CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD => ResultClass::Sticky,
        // 上記以外（`CUDA_ERROR_ILLEGAL_ADDRESS`・`CUDA_ERROR_LAUNCH_FAILED`・
        // `CUDA_ERROR_ECC_UNCORRECTABLE`・`CUDA_ERROR_HARDWARE_STACK_ERROR`・
        // `CUDA_ERROR_MISALIGNED_ADDRESS`・`CUDA_ERROR_INVALID_ADDRESS_SPACE`・
        // `CUDA_ERROR_ASSERT`・`CUDA_ERROR_LAUNCH_TIMEOUT`・
        // `CUDA_ERROR_INVALID_PC`・`CUDA_ERROR_CONTEXT_IS_DESTROYED`・
        // `CUDA_ERROR_UNKNOWN` を含む未知の全コード）は sticky 側へ倒す。
        _ => ResultClass::Sticky,
    }
}

/// [`classify_cuda_result`] を呼び出し元（`gemm_auto.rs::CudaGemmAuto::new`
/// 等）へ公開する薄いラッパー（イシュー #1703・PR #1797 codex-review
/// 指摘対応）。
///
/// `CudaGemmAuto::new` は WMMA／MMA サブカーネルの構築失敗時、sticky な
/// `CudaError::Driver`（load_module/load_function 経由）のみを `Self::new`
/// 自体の `Err` として伝播し、それ以外（`OperationLocal` 分類の
/// `CUDA_ERROR_OUT_OF_MEMORY`／`CUDA_ERROR_NO_BINARY_FOR_GPU`／
/// `CUDA_ERROR_INVALID_PTX` 等）は従来どおり `wmma`/`mma` を `None` として
/// fail-soft に握り潰し `run_f16` を tiled へフォールバックさせる必要が
/// ある。両者を区別せず全ての `CudaError::Driver` を即座に `Err` へ倒すと、
/// 本来 `None` キャッシュすべき operation-local な構築失敗（例:
/// 特定 GPU アーキテクチャ向け PTX が生成できない環境）でも
/// `cached_gemm_auto`（`context_cache`）へキャッシュされず、
/// `TypedOps<f16>::gemm` の呼び出しのたびに `CudaGemmAuto::new` が
/// 再試行され、失敗するたびに NVRTC フルコンパイルを再実行してしまう
/// （性能劣化。Cursor Bugbot 指摘）。本関数は `classify_cuda_result` と
/// 同じ分類ロジックを再利用することで、この区別の重複実装・分岐先の
/// ドリフトを避ける。
pub(crate) fn is_sticky_driver_error(err: &cudarc::driver::result::DriverError) -> bool {
    classify_cuda_result(err) == ResultClass::Sticky
}

/// `invalidate`（本体は [`invalidate_with`]。実 CUDA のプローブ処理は
/// 本関数自身では実装せず、`ops.rs`／`memory.rs` 側の復旧経路が実 CUDA
/// クロージャを渡して呼ぶ想定）。本 PR（#1064）で検出側
/// （`begin_driver_call`／`observe_driver_result`／`observe_cuda_result`）
/// は `ops.rs`／`memory.rs` へ結線し、sticky エラー観測後は ordinal を
/// fail-closed に poison するようになったが、poison からの**回復**
/// （本関数を実 CUDA クロージャ付きで呼び出す経路）は本 PR のスコープ外
/// のまま残す。呼び出し元の実装（poison 検出後にどのタイミングで
/// `invalidate` を試みるか）は #1062 へ引き継ぐ（テストのみが本関数を
/// 直接検証する）。
///
/// state 遷移: retire（`Retiring` へ。他スレッドが既に `Retiring` 中なら
/// 完了を待つ。`Poisoned{true}` は即エラー）→ drain（`in_flight == 0` を
/// 待つ）→ `sync`（ストリーム完了同期。失敗で恒久 poison）→ `probe`
/// （実処理プローブ。`OperationLocal` なら同一世代のまま `Poisoned{false}`
/// へ戻し再試行余地を残す、上限超過または `Sticky`/`Mismatch` なら恒久
/// poison）→ 成功なら世代を 1 進めて `Active` へ復帰する。
#[allow(dead_code)]
fn invalidate_with(
    registry: &OrdinalRegistry,
    ordinal: usize,
    sync: impl FnOnce() -> Result<(), ProbeFailure>,
    probe: impl FnOnce() -> Result<(), ProbeFailure>,
) -> Result<(), BackendError> {
    let cell = registry.entry(ordinal)?;

    // a. retire: 所有権を一本化する。他スレッドが既に Retiring 中なら
    // Condvar でその完了を待つ（drain 中に別スレッドが invalidate を
    // 呼んでも二重に実処理プローブを走らせない）。
    //
    // Cursor Bugbot 指摘（PR #1064）: 待機側が `Retiring` の完了を待った
    // 後、単純にループの先頭へ戻って `state.phase` を再マッチすると、
    // 先行呼び出しが回復に成功して `Active` へ戻った直後の状態を
    // 「新規の Active」と誤認し、待機側自身が③（新たな retire の所有者）
    // へ遷移してしまう。これは 1 回の `invalidate` 要求ストームに対して
    // 世代を 2 回進めてしまい、直後（1 回目の回復で正しくなったはず）の
    // ハンドル・バッファを再び stale 世代にしてしまう欠陥だった。設計文書
    // `docs/backend-cuda-async-execution-design.md` §5 item 4a②の契約
    // 「待機側は先行呼び出しが確定させた結果をそのまま返して終了する
    // （③へ遷移して所有権を新たに得ることはない）」に従い、`Retiring` を
    // 一度でも観測した呼び出しは `became_waiter` を立てて待機専用の経路へ
    // 固定し、ループを抜けたあとは新規 retire の所有者にはならず、先行
    // 呼び出しが残した最終状態をそのまま Ok/Err に変換して return する。
    let mut became_waiter = false;
    let mut state = cell.0.lock().map_err(|e| {
        BackendError::DeviceContextPoisoned(format!(
            "context_cache::OrdinalState の Mutex が poison しました（ordinal={ordinal}）: {e}"
        ))
    })?;
    loop {
        match state.phase {
            Phase::Poisoned {
                unrecoverable: true,
            } => {
                return Err(BackendError::DeviceContextUnrecoverable {
                    ordinal,
                    probe_error: "already permanently poisoned".to_string(),
                });
            }
            Phase::Retiring => {
                if !became_waiter {
                    // 1 回だけ増やす（同じスレッドが spurious wakeup で
                    // 複数回このアームへ戻ってきても二重加算しない）。
                    became_waiter = true;
                    state.retiring_waiters += 1;
                }
                state = cell.1.wait(state).map_err(|e| {
                    BackendError::DeviceContextPoisoned(format!(
                        "invalidate の Condvar 待機中に Mutex が poison しました: {e}"
                    ))
                })?;
                continue;
            }
            Phase::Active | Phase::Poisoned { .. } => {
                break;
            }
        }
    }

    if became_waiter {
        // 駐機終了（`retiring_waiters` を対で減らす。モジュール内
        // `OrdinalState::retiring_waiters` ドキュメンテーションコメント
        // 参照）。
        state.retiring_waiters -= 1;
        // 先行呼び出し（所有者）が retire を確定させた最終状態を、
        // このスレッド自身の結果としてそのまま返す（新たな所有権は
        // 取らない。sync/probe を再実行しない）。
        return match state.phase {
            Phase::Active => Ok(()),
            Phase::Poisoned {
                unrecoverable: true,
            } => Err(BackendError::DeviceContextUnrecoverable {
                ordinal,
                probe_error: "concurrent invalidate() call observed a permanently poisoned \
                    result"
                    .to_string(),
            }),
            Phase::Poisoned {
                unrecoverable: false,
            } => Err(BackendError::DeviceContextPoisoned(format!(
                "ordinal {ordinal} is poisoned; call invalidate() to attempt recovery"
            ))),
            Phase::Retiring => unreachable!(
                "wait loop only exits when phase is no longer Retiring (see loop above)"
            ),
        };
    }

    // ここに到達するのは `became_waiter == false` の場合のみ、すなわち
    // このスレッドが最初に `Active`／`Poisoned{false}` を観測して自ら
    // 所有者になった場合に限る。
    state.phase = Phase::Retiring;

    // b. drain: in_flight == 0 になるまで待つ。
    while state.in_flight != 0 {
        state = cell.1.wait(state).map_err(|e| {
            BackendError::DeviceContextPoisoned(format!(
                "invalidate の drain 待機中に Mutex が poison しました: {e}"
            ))
        })?;
    }
    // ロックを一旦手放し、sync/probe（時間のかかる実処理）はロック外で
    // 実行する（`get_or_build` の「build はロック外で実行しない」設計とは
    // 異なり、こちらは Retiring 中の排他が既に他スレッドの
    // begin_driver_call を拒否しているため、ロックを保持し続ける必要が
    // ない。長時間ロックを保持すると `is_poisoned`／`current_generation`
    // まで巻き込んで無用にブロックする）。
    drop(state);

    // b'. ストリーム完了同期。
    if let Err(_probe_failure) = sync() {
        let mut state = cell.0.lock().map_err(|e| {
            BackendError::DeviceContextPoisoned(format!(
                "invalidate の sync 失敗処理中に Mutex が poison しました: {e}"
            ))
        })?;
        state.phase = Phase::Poisoned {
            unrecoverable: true,
        };
        cell.1.notify_all();
        return Err(BackendError::DeviceContextUnrecoverable {
            ordinal,
            probe_error: "stream synchronize failed during invalidate".to_string(),
        });
    }

    // c. 実処理プローブ。
    match probe() {
        Ok(()) => {
            let mut state = cell.0.lock().map_err(|e| {
                BackendError::DeviceContextPoisoned(format!(
                    "invalidate の成功処理中に Mutex が poison しました: {e}"
                ))
            })?;
            state.generation += 1;
            state.phase = Phase::Active;
            state.probe_retry_count = 0;
            cell.1.notify_all();
            Ok(())
        }
        Err(ProbeFailure::OperationLocal) => {
            let mut state = cell.0.lock().map_err(|e| {
                BackendError::DeviceContextPoisoned(format!(
                    "invalidate のプローブ失敗処理中に Mutex が poison しました: {e}"
                ))
            })?;
            state.probe_retry_count += 1;
            if state.probe_retry_count >= LIMIT_PROBE_RETRIES {
                state.phase = Phase::Poisoned {
                    unrecoverable: true,
                };
                cell.1.notify_all();
                return Err(BackendError::DeviceContextUnrecoverable {
                    ordinal,
                    probe_error: format!(
                        "invalidate probe failed {} times (operation-local); giving up",
                        state.probe_retry_count
                    ),
                });
            }
            state.phase = Phase::Poisoned {
                unrecoverable: false,
            };
            cell.1.notify_all();
            Err(BackendError::DeviceContextPoisoned(
                "invalidate probe failed (operation-local); retry may recover".to_string(),
            ))
        }
        Err(reason @ (ProbeFailure::Sticky | ProbeFailure::Mismatch)) => {
            let mut state = cell.0.lock().map_err(|e| {
                BackendError::DeviceContextPoisoned(format!(
                    "invalidate のプローブ失敗処理中に Mutex が poison しました: {e}"
                ))
            })?;
            state.phase = Phase::Poisoned {
                unrecoverable: true,
            };
            cell.1.notify_all();
            Err(BackendError::DeviceContextUnrecoverable {
                ordinal,
                probe_error: format!("invalidate probe failed ({reason:?})"),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`get_or_build`] は GPU 非依存の純粋なキャッシュロジックのため、
    /// 実 CUDA 型を要求しない汎用 `T`（ここでは `u32`）・`K = usize` の
    /// 単純な整数キーで検証する（`module_cache.rs::LruCache` のテストと
    /// 同じ「GPU 不要ロジックは実カーネル型に依存しない形でテストする」
    /// 方針。実際の `cached_*` 群が使う `usize`／[`ContextKey`] の
    /// どちらでも `get_or_build` 自体の検証の本質は変わらない）。
    fn fresh_cache<T>() -> SingleFlightCache<usize, T> {
        Mutex::new(HashMap::new())
    }

    #[test]
    fn get_or_build_constructs_once_and_caches_hit() {
        let cache = fresh_cache::<u32>();
        let calls = std::sync::atomic::AtomicU32::new(0);

        let first = get_or_build(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(42)
        })
        .expect("build succeeds");
        let second = get_or_build(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(43)
        })
        .expect("cache hit succeeds without invoking build");

        assert_eq!(*first, 42);
        assert_eq!(*second, 42, "2 回目はキャッシュヒットで旧値のまま");
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "build は 1 回だけ呼ばれるはず"
        );
        assert!(Arc::ptr_eq(&first, &second), "同一 Arc を共有するはず");
    }

    /// codex-review 指摘の回帰テスト（イシュー #929 PR #946）: 同一
    /// `ordinal` への並行初回呼び出しは `build` を single-flight で
    /// 直列化し、二重実行しない（旧実装は「先にロック外で build し登録は
    /// 先着 1 件のみ採用」という楽観的方式のため、同時ミス時に `build` が
    /// 複数回実行されうる欠陥があった）。`build` 内にスリープを挟んで
    /// 2 スレッドの実行区間を重ねさせ、それでも `build` が 1 回しか
    /// 呼ばれないことを確認する。
    #[test]
    fn get_or_build_single_flights_concurrent_misses() {
        use std::sync::atomic::{AtomicU32, Ordering};

        let cache = std::sync::Arc::new(fresh_cache::<u32>());
        let calls = std::sync::Arc::new(AtomicU32::new(0));

        let spawn = |cache: std::sync::Arc<SingleFlightCache<usize, u32>>,
                     calls: std::sync::Arc<AtomicU32>| {
            std::thread::spawn(move || {
                get_or_build(&cache, 0, || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    Ok(99)
                })
            })
        };

        let t1 = spawn(std::sync::Arc::clone(&cache), std::sync::Arc::clone(&calls));
        // t1 が `build`（内側のキー単位ロック取得〜スリープ中）に確実に
        // 入ってから t2 を開始し、single-flight でなければ t2 も build に
        // 入ってしまう猶予を与える。
        std::thread::sleep(std::time::Duration::from_millis(10));
        let t2 = spawn(std::sync::Arc::clone(&cache), std::sync::Arc::clone(&calls));

        let r1 = t1
            .join()
            .expect("thread 1 does not panic")
            .expect("build succeeds");
        let r2 = t2
            .join()
            .expect("thread 2 does not panic")
            .expect("build succeeds");

        assert_eq!(*r1, 99);
        assert_eq!(*r2, 99);
        assert!(Arc::ptr_eq(&r1, &r2), "同一 Arc を共有するはず");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "single-flight のため build は 1 回だけ呼ばれるはず（同時ミスでも重複構築しない）"
        );
    }

    #[test]
    fn get_or_build_different_ordinals_do_not_share_entries() {
        let cache = fresh_cache::<u32>();
        let a = get_or_build(&cache, 0, || Ok(1)).expect("ordinal 0 succeeds");
        let b = get_or_build(&cache, 1, || Ok(2)).expect("ordinal 1 succeeds");
        assert_eq!(*a, 1);
        assert_eq!(*b, 2);
    }

    /// fail-fast 契約（モジュール冒頭コメント）: `build` が失敗しても
    /// キャッシュへ格納されず、次回呼び出しで再度 `build` が呼ばれる。
    #[test]
    fn get_or_build_does_not_cache_errors() {
        let cache = fresh_cache::<u32>();
        let calls = std::sync::atomic::AtomicU32::new(0);

        let build = || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Err(CudaError::ContextCacheUnavailable {
                detail: "simulated failure".into(),
            })
        };

        assert!(get_or_build(&cache, 0, build).is_err());
        assert!(get_or_build(&cache, 0, build).is_err());
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "エラーはキャッシュされないため build は毎回呼ばれるはず"
        );

        // driver が後から利用可能になった環境を模す: 3 回目は成功する。
        let third = get_or_build(&cache, 0, || Ok(7)).expect("recovers once build succeeds");
        assert_eq!(*third, 7);
    }

    /// `Mutex` poison 時は panic せず `CudaError::ContextCacheUnavailable`
    /// を返す（`module_cache.rs` と同じ縮退運転パターンの検証）。
    #[test]
    fn get_or_build_reports_typed_error_on_poisoned_mutex() {
        let cache = fresh_cache::<u32>();
        let cache = std::panic::AssertUnwindSafe(&cache);
        let _ = std::panic::catch_unwind(|| {
            let _guard = cache.0.lock().expect("lock before poisoning");
            panic!("intentionally poison the mutex for this test");
        });

        let err = get_or_build(cache.0, 0, || Ok(1)).unwrap_err();
        assert!(matches!(err, CudaError::ContextCacheUnavailable { .. }));
    }

    /// [`get_or_build_weak`] 用の空キャッシュを構築する（`fresh_cache`
    /// の `Weak` 版）。
    fn fresh_weak_cache<T>() -> WeakSingleFlightCache<usize, T> {
        Mutex::new(HashMap::new())
    }

    /// codex-review 指摘の回帰テスト（イシュー #1020 PR #1061。
    /// `context_cache.rs:146` 付近）: [`get_or_build_weak`] はキャッシュ
    /// 自体が値を強参照しないため、呼び出し元が返り値の `Arc` を drop
    /// すれば値は破棄される（＝「利用者が全ハンドルを drop すれば
    /// context・プールも解放される」ライフサイクル契約）。`get_or_build`
    /// （`Arc` 保持版）ではこの `Arc::downgrade` した `Weak` は破棄後に
    /// 必ず `upgrade` が `None` になる。
    #[test]
    fn get_or_build_weak_does_not_keep_value_alive() {
        let cache = fresh_weak_cache::<u32>();

        let built = get_or_build_weak(&cache, 0, || Ok(42)).expect("build succeeds");
        let weak = Arc::downgrade(&built);
        assert!(weak.upgrade().is_some(), "drop 前は生存しているはず");

        drop(built);
        assert!(
            weak.upgrade().is_none(),
            "呼び出し元の Arc を drop すればキャッシュが強参照していない限り値は破棄されるはず"
        );
    }

    /// 上記テストの続き: 値が破棄された後に同じキーで再度呼び出すと、
    /// 死んだエントリを刈り取ったうえで `build` を再実行し、新しい値を
    /// 返す（ABA: 同じキーが新しい値へ差し替わるケースの確認）。
    #[test]
    fn get_or_build_weak_rebuilds_after_value_is_dropped() {
        let cache = fresh_weak_cache::<u32>();
        let calls = std::sync::atomic::AtomicU32::new(0);

        // 注意: `calls` の加算は `get_or_build_weak` が渡された `build`
        // クロージャを実際に呼び出した瞬間のみに置く（クロージャの
        // 生成〈評価〉タイミングで加算すると、2 回目がキャッシュヒットで
        // build 自体は呼ばれない場合でも `calls == 2` になってしまい、
        // 「再構築された」ことの検証にならない）。
        let first = get_or_build_weak(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(1)
        })
        .expect("first build succeeds");
        drop(first);

        let second = get_or_build_weak(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(2)
        })
        .expect("rebuild succeeds");
        assert_eq!(
            *second, 2,
            "値が破棄された後の呼び出しは build を再実行して新しい値を返すはず"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "1 回目・2 回目それぞれで build が呼ばれるはず（死んだエントリはキャッシュヒットにならない）"
        );
    }

    /// [`get_or_build_weak`] はヒット中（値が生存している間）は
    /// `get_or_build`（`Arc` 保持版）と同じく `build` を再実行しない
    /// （正準経路〈`ops.rs` 経由・`CudaGemm` 等が `allocator` を内部保持
    /// し続ける〉でキャッシュ効果が従来と変わらないことの確認）。
    #[test]
    fn get_or_build_weak_caches_hit_while_value_is_alive() {
        let cache = fresh_weak_cache::<u32>();
        let calls = std::sync::atomic::AtomicU32::new(0);

        let first = get_or_build_weak(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(7)
        })
        .expect("build succeeds");
        let second = get_or_build_weak(&cache, 0, || {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(8)
        })
        .expect("cache hit succeeds without invoking build");

        assert!(
            Arc::ptr_eq(&first, &second),
            "値が生存している間は同一 Arc を共有するはず"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "値が生存している間は build が 1 回だけ呼ばれるはず"
        );
    }

    /// 死んだエントリの刈り取り（codex-review 指摘。イシュー #1020
    /// PR #1061）: 異なるキーのエントリが死んでも生存中のエントリには
    /// 影響しない。かつ、別キーへの呼び出しをきっかけに死んだエントリが
    /// 外側 `HashMap` から取り除かれる（マップサイズの回帰確認。
    /// [`get_or_build_weak`] 冒頭コメント「外側ロック取得時に...刈り取る」
    /// 参照）。
    #[test]
    fn get_or_build_weak_prunes_dead_entries_on_other_key_access() {
        let cache = fresh_weak_cache::<u32>();

        let dead = get_or_build_weak(&cache, 0, || Ok(100)).expect("key 0 builds");
        drop(dead);
        let alive = get_or_build_weak(&cache, 1, || Ok(200)).expect("key 1 builds");

        {
            let guard = cache.lock().expect("cache lock");
            assert_eq!(
                guard.len(),
                1,
                "key 0 の死んだエントリは key 1 へのアクセスをきっかけに刈り取られるはず"
            );
            assert!(guard.contains_key(&1), "key 1 の生存中エントリは残るはず");
        }
        assert_eq!(*alive, 200);
    }

    /// `Mutex` poison 時は panic せず `CudaError::ContextCacheUnavailable`
    /// を返す（`get_or_build_reports_typed_error_on_poisoned_mutex` の
    /// `Weak` 版）。
    #[test]
    fn get_or_build_weak_reports_typed_error_on_poisoned_mutex() {
        let cache = fresh_weak_cache::<u32>();
        let cache = std::panic::AssertUnwindSafe(&cache);
        let _ = std::panic::catch_unwind(|| {
            let _guard = cache.0.lock().expect("lock before poisoning");
            panic!("intentionally poison the mutex for this test");
        });

        let err = get_or_build_weak(cache.0, 0, || Ok(1)).unwrap_err();
        assert!(matches!(err, CudaError::ContextCacheUnavailable { .. }));
    }

    /// codex-review 指摘の回帰テスト（イシュー #1020 PR #1061。
    /// `context_cache.rs:251` 相当）: `CudaDevice::new`／`CudaGemm::new`
    /// は `pub` であり、`cached_device` を経由しない呼び出し元は同一
    /// `ordinal` に対して複数の `CudaContext` を生成できる。ordinal のみ
    /// をキーにしていた旧実装では、後から作られた `CudaContext`（デバイス
    /// `B`）の `cached_allocator` 呼び出しが先に作られた `CudaContext`
    /// （デバイス `A`）の `CudaAllocator` をヒットしてしまい、`A` の
    /// `stream`／`ctx` を `B` の演算へ渡す context 不一致を招いていた。
    /// [`ContextKey`] 導入後は同じ ordinal でも異なる `CudaContext` は
    /// 別エントリになる（＝それぞれ自分の `CudaContext` に紐づく
    /// `CudaAllocator` を持つ）ことを実 CUDA デバイスで検証する。
    ///
    /// 実機（CUDA トールキット・GPU）依存のため通常 CI では実行しない
    /// （`.claude/rules/coding-rust.md`「実機依存テストは `#[ignore]` で
    /// 分離」）。
    #[test]
    #[ignore = "実 CUDA デバイスが必要（CI では実行しない）"]
    fn cached_allocator_keeps_distinct_contexts_on_same_ordinal_separate() {
        // `cached_device` を経由せず `new_isolated_for_test` で、同一 ordinal（0）に
        // 対して独立した 2 つの `CudaContext` を作る（公開 API の誤用パターンの再現）。
        // `CudaDevice::new` は推論 Graph 既定 ON だと同 ordinal で ctx を共有する
        // ため使わない（#4262。既定の ON/OFF に依らず前提を成立させる）。
        let device_a = CudaDevice::new_isolated_for_test(0)
            .expect("CUDA device 0 must be available on the ignored runner");
        let device_b = CudaDevice::new_isolated_for_test(0)
            .expect("CUDA device 0 must be available on the ignored runner");
        assert!(
            !Arc::ptr_eq(device_a.context(), device_b.context()),
            "new_isolated_for_test を 2 回呼べば別 CudaContext になるはず（前提の確認）"
        );

        let allocator_a =
            cached_allocator(&device_a).expect("cached_allocator must succeed for device_a");
        let allocator_b =
            cached_allocator(&device_b).expect("cached_allocator must succeed for device_b");

        assert!(
            !Arc::ptr_eq(&allocator_a, &allocator_b),
            "異なる CudaContext は別々の CudaAllocator を持つはず（旧実装は ordinal のみキーのため \
             ここで同一 Arc を返し、device_b の演算へ device_a の context に紐づく allocator を \
             渡す不整合を起こしていた）"
        );
        assert!(
            Arc::ptr_eq(allocator_a.context(), device_a.context()),
            "allocator_a の CudaContext は device_a のものと一致するはず"
        );
        assert!(
            Arc::ptr_eq(allocator_b.context(), device_b.context()),
            "allocator_b の CudaContext は device_b のものと一致するはず"
        );

        // 同一 device への再呼び出しはヒットし、同一 Arc を返すはず
        // （ContextKey が ordinal だけでなく context ポインタも一致する
        // 限りキャッシュを再利用する既存の性質を維持していることの確認）。
        let allocator_a_again =
            cached_allocator(&device_a).expect("cached_allocator must succeed for device_a again");
        assert!(
            Arc::ptr_eq(&allocator_a, &allocator_a_again),
            "同一 device への再呼び出しはキャッシュヒットで同一 Arc を返すはず"
        );
    }
}

/// 非同期実行の遅延エラー伝播（状態機械。モジュール冒頭「非同期実行の
/// 遅延エラー伝播」参照）の単体テスト。実 CUDA 依存なし（GPU 不要）で
/// CI 常時実行できる（イシュー #1013 設計文書 §8 T3 系統の最小構成。
/// 実機依存の T1・T2・T4 は `crates/backend-cuda/tests/
/// async_ordering_real_device.rs`、T3b は `ops.rs` の `#[cfg(test)]`
/// モジュール、T3i は本ファイル末尾の `async_ordering_poison_tests`
/// 子モジュールへ、それぞれイシュー #1014 で実装済み）。
///
/// [`begin_driver_call`]／[`observe_driver_result`]／[`is_poisoned`]／
/// [`current_generation`] はプロセスワイド static（[`ordinal_registry`]）
/// を経由するため、テスト間の干渉を避けるべく各テストは他所と衝突しない
/// 専用 ordinal（10000 番台。実 CUDA テストは ordinal 0/1 のみを使う）を
/// 使う。[`invalidate_with`] は `OrdinalRegistry::new()`（独立インスタンス）
/// で検証するためこの制約を受けない。
#[cfg(test)]
mod poison_state_tests {
    use super::*;
    use cudarc::driver::result::DriverError;
    use cudarc::driver::sys::CUresult;

    /// テスト間で衝突しない ordinal を払い出す（`AtomicUsize` カウンタ。
    /// 10000 番台に限定し実 CUDA テスト・他モジュールの ordinal 0/1 とは
    /// 衝突しない）。
    fn unique_ordinal() -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(10_000);
        NEXT.fetch_add(1, Ordering::SeqCst)
    }

    fn sticky_err() -> DriverError {
        DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS)
    }

    fn operation_local_err() -> DriverError {
        DriverError(CUresult::CUDA_ERROR_INVALID_VALUE)
    }

    #[test]
    fn classify_known_operation_local_codes_are_operation_local() {
        for code in [
            CUresult::CUDA_ERROR_INVALID_VALUE,
            CUresult::CUDA_ERROR_INVALID_HANDLE,
            CUresult::CUDA_ERROR_OUT_OF_MEMORY,
            CUresult::CUDA_ERROR_INVALID_IMAGE,
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
            CUresult::CUDA_ERROR_NOT_FOUND,
            CUresult::CUDA_ERROR_INVALID_PTX,
            CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        ] {
            assert_eq!(
                classify_cuda_result(&DriverError(code)),
                ResultClass::OperationLocal,
                "{code:?} は operation-local に分類されるはず"
            );
        }
    }

    #[test]
    fn classify_known_sticky_codes_are_sticky() {
        for code in [
            CUresult::CUDA_ERROR_ILLEGAL_ADDRESS,
            CUresult::CUDA_ERROR_LAUNCH_FAILED,
            CUresult::CUDA_ERROR_ECC_UNCORRECTABLE,
            CUresult::CUDA_ERROR_MISALIGNED_ADDRESS,
            CUresult::CUDA_ERROR_LAUNCH_TIMEOUT,
        ] {
            assert_eq!(
                classify_cuda_result(&DriverError(code)),
                ResultClass::Sticky,
                "{code:?} は sticky に分類されるはず"
            );
        }
    }

    #[test]
    fn classify_unknown_code_falls_back_to_sticky_fail_closed() {
        // `CUDA_ERROR_UNKNOWN` は明示リストのどちらにも含まれない代表例。
        // fail-closed 契約（モジュール冒頭コメント）: 未知は sticky 側へ倒す。
        assert_eq!(
            classify_cuda_result(&DriverError(CUresult::CUDA_ERROR_UNKNOWN)),
            ResultClass::Sticky
        );
    }

    /// [`is_sticky_driver_error`] が `classify_cuda_result` と同じ分類結果を
    /// 返すことを確認する（イシュー #1703・PR #1797 Cursor Bugbot 指摘。
    /// `gemm_auto.rs::CudaGemmAuto::new` が本関数経由で sticky／
    /// operation-local を区別する契約の直接検証）。
    #[test]
    fn is_sticky_driver_error_matches_classify_cuda_result() {
        assert!(is_sticky_driver_error(&sticky_err()));
        assert!(!is_sticky_driver_error(&operation_local_err()));
        // `CudaGemmAuto::new` が `wmma`/`mma` を `None` フォールバックさせる
        // べき代表的な operation-local コード（性能劣化の再現条件だった
        // コード）も明示確認する。
        for code in [
            CUresult::CUDA_ERROR_OUT_OF_MEMORY,
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
            CUresult::CUDA_ERROR_INVALID_PTX,
        ] {
            assert!(
                !is_sticky_driver_error(&DriverError(code)),
                "{code:?} は operation-local と判定され fail-soft フォール                  バック対象となるはず"
            );
        }
    }

    #[test]
    fn begin_driver_call_succeeds_on_fresh_active_ordinal() {
        let ordinal = unique_ordinal();
        assert_eq!(current_generation(ordinal), 0);
        assert!(!is_poisoned(ordinal));
        let token = begin_driver_call(ordinal, &[0]).expect("fresh ordinal is Active・世代 0");
        assert_eq!(token.generation, 0);
    }

    #[test]
    fn begin_driver_call_rejects_stale_generation_without_touching_in_flight() {
        let ordinal = unique_ordinal();
        let err = begin_driver_call(ordinal, &[7]).expect_err("世代 7 は現行世代 0 と不一致");
        assert!(matches!(
            err,
            BackendError::StaleDeviceGeneration {
                ordinal: o,
                resource_generation: 7,
                current_generation: 0,
            } if o == ordinal
        ));
        // 世代不一致の拒否は「投入前」のため in_flight は変化しない
        // （後続の正常な begin_driver_call が引き続き成功することで
        // 間接的に確認する）。
        let token = begin_driver_call(ordinal, &[0]).expect("世代一致なら成功するはず");
        drop(token);
    }

    #[test]
    fn observe_driver_result_poisons_ordinal_on_sticky_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed = observe_driver_result::<()>(ordinal, &token, Err(sticky_err()));
        assert!(observed.is_err(), "Err はそのまま伝播するはず");
        assert!(is_poisoned(ordinal), "sticky エラーで poison するはず");

        let rejected = begin_driver_call(ordinal, &[0]);
        assert!(matches!(
            rejected,
            Err(BackendError::DeviceContextPoisoned(_))
        ));
    }

    #[test]
    fn observe_driver_result_does_not_poison_on_operation_local_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed = observe_driver_result::<()>(ordinal, &token, Err(operation_local_err()));
        assert!(observed.is_err());
        assert!(
            !is_poisoned(ordinal),
            "operation-local エラーは poison しないはず"
        );
    }

    #[test]
    fn observe_cuda_result_poisons_ordinal_on_sticky_driver_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed =
            observe_cuda_result::<()>(ordinal, &token, Err(CudaError::Driver(sticky_err())));
        assert!(observed.is_err(), "Err はそのまま伝播するはず");
        assert!(
            is_poisoned(ordinal),
            "CudaError::Driver に包まれた sticky エラーも poison するはず \
             （ops.rs／memory.rs の境界結線が観測する形そのもの）"
        );

        // 演算入口の P0 契約: poison 後の次回呼び出しは `begin_driver_call`
        // が fail-closed に拒否する（PR #1064・`sgd.rs:180` codex-review
        // P0 指摘への対応そのもの）。
        let rejected = begin_driver_call(ordinal, &[0]);
        assert!(matches!(
            rejected,
            Err(BackendError::DeviceContextPoisoned(_))
        ));
    }

    /// [`observe_cuda_error_ref`] の回帰テスト（codex-review P0 指摘・
    /// `ops.rs:1117` 相当・PR #1064 追補）: `pool.rs::ReleaseCacheError`
    /// のように `CudaError` を他の情報（フェーズ識別子等）と組にして
    /// 保持する独自エラー型からでも、`&CudaError` を取り出して渡せば
    /// 同じ分類・poison 化が行われることを確認する（値を消費しないため
    /// 呼び出し元は独自エラー型を失わずに済む）。
    #[test]
    fn observe_cuda_error_ref_poisons_ordinal_on_sticky_driver_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");

        let driver_error = CudaError::Driver(sticky_err());
        observe_cuda_error_ref(ordinal, &token, &driver_error);

        assert!(
            is_poisoned(ordinal),
            "&CudaError 経由でも sticky エラーは poison するはず"
        );
        let rejected = begin_driver_call(ordinal, &[0]);
        assert!(matches!(
            rejected,
            Err(BackendError::DeviceContextPoisoned(_))
        ));
    }

    #[test]
    fn observe_cuda_error_ref_does_not_poison_on_operation_local_driver_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");

        let driver_error = CudaError::Driver(operation_local_err());
        observe_cuda_error_ref(ordinal, &token, &driver_error);

        assert!(
            !is_poisoned(ordinal),
            "operation-local エラーは &CudaError 経由でも poison しないはず"
        );
    }

    #[test]
    fn observe_cuda_error_ref_does_not_poison_on_non_driver_cuda_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");

        let non_driver = CudaError::InvalidShape {
            detail: "host-side validation failure, not a driver call".to_string(),
        };
        observe_cuda_error_ref(ordinal, &token, &non_driver);

        assert!(!is_poisoned(ordinal));
    }

    #[test]
    fn observe_cuda_result_does_not_poison_on_non_driver_cuda_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        // `CudaError::InvalidShape` はホスト側の事前検証失敗であり driver
        // 呼び出し由来ではないため、素通しして poison しない。
        let observed = observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::InvalidShape {
                detail: "host-side validation failure, not a driver call".to_string(),
            }),
        );
        assert!(observed.is_err());
        assert!(
            !is_poisoned(ordinal),
            "driver 呼び出し由来でないエラーは poison しないはず"
        );
    }

    #[test]
    fn observe_cuda_result_does_not_poison_on_operation_local_driver_error() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed = observe_cuda_result::<()>(
            ordinal,
            &token,
            Err(CudaError::Driver(operation_local_err())),
        );
        assert!(observed.is_err());
        assert!(!is_poisoned(ordinal));
        // operation-local エラーでは以降の呼び出しを拒否しない
        // （sticky エラーとの非対称性の検証。P0 対応の裏取り）。
        drop(token);
        let next = begin_driver_call(ordinal, &[0]);
        assert!(
            next.is_ok(),
            "operation-local エラーの観測後も begin_driver_call は成功し続けるはず"
        );
    }

    #[test]
    fn observe_cuda_result_passes_through_ok_without_side_effects() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed = observe_cuda_result(ordinal, &token, Ok::<_, CudaError>(7));
        assert_eq!(observed.unwrap(), 7);
        assert!(!is_poisoned(ordinal));
    }

    #[test]
    fn observe_driver_result_passes_through_ok_without_side_effects() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        let observed = observe_driver_result(ordinal, &token, Ok(42));
        assert_eq!(observed.unwrap(), 42);
        assert!(!is_poisoned(ordinal));
    }

    #[test]
    fn call_token_drop_decrements_in_flight_allowing_second_begin_to_succeed() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("begin succeeds");
        drop(token);
        let token2 = begin_driver_call(ordinal, &[0]).expect("2 回目も成功するはず");
        drop(token2);
    }

    #[test]
    fn invalidate_with_succeeds_advances_generation_and_reactivates() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        invalidate_with(&registry, ordinal, || Ok(()), || Ok(()))
            .expect("sync・probe とも成功すれば invalidate は成功するはず");

        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(state.generation, 1, "成功時は世代が 1 進むはず");
        assert_eq!(state.phase, Phase::Active);
        assert_eq!(state.probe_retry_count, 0);
    }

    #[test]
    fn invalidate_with_sync_failure_poisons_unrecoverably() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        let err = invalidate_with(&registry, ordinal, || Err(ProbeFailure::Sticky), || Ok(()))
            .expect_err("sync 失敗は Err を返すはず");
        assert!(matches!(
            err,
            BackendError::DeviceContextUnrecoverable { ordinal: o, .. } if o == ordinal
        ));

        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.phase,
            Phase::Poisoned {
                unrecoverable: true
            },
            "sync 失敗は b' の時点で恒久 poison へ確定するはず（c へ進まない）"
        );
    }

    #[test]
    fn invalidate_with_operation_local_probe_failure_stays_recoverable_under_retry_limit() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        let err = invalidate_with(
            &registry,
            ordinal,
            || Ok(()),
            || Err(ProbeFailure::OperationLocal),
        )
        .expect_err("プローブ失敗は Err を返すはず");
        assert!(matches!(err, BackendError::DeviceContextPoisoned(_)));

        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.phase,
            Phase::Poisoned {
                unrecoverable: false
            },
            "上限未満の operation-local 失敗は再試行余地を残すはず"
        );
        assert_eq!(state.probe_retry_count, 1);
        assert_eq!(
            state.generation, 0,
            "回復可能 poison では世代を進めないはず"
        );
    }

    #[test]
    fn invalidate_with_operation_local_probe_failure_exceeding_limit_becomes_unrecoverable() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        for _ in 0..LIMIT_PROBE_RETRIES {
            let _ = invalidate_with(
                &registry,
                ordinal,
                || Ok(()),
                || Err(ProbeFailure::OperationLocal),
            );
        }
        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.phase,
            Phase::Poisoned {
                unrecoverable: true
            },
            "上限到達で恒久 poison へ確定するはず"
        );
    }

    #[test]
    fn invalidate_with_sticky_probe_failure_poisons_unrecoverably_immediately() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        let err = invalidate_with(&registry, ordinal, || Ok(()), || Err(ProbeFailure::Sticky))
            .expect_err("sticky プローブ失敗は Err を返すはず");
        assert!(matches!(
            err,
            BackendError::DeviceContextUnrecoverable { .. }
        ));
        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.phase,
            Phase::Poisoned {
                unrecoverable: true
            },
            "sticky は再試行回数に依らず即座に恒久 poison になるはず"
        );
    }

    #[test]
    fn invalidate_with_mismatch_probe_failure_poisons_unrecoverably_immediately() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        let err = invalidate_with(
            &registry,
            ordinal,
            || Ok(()),
            || Err(ProbeFailure::Mismatch),
        )
        .expect_err("mismatch プローブ失敗は Err を返すはず");
        assert!(matches!(
            err,
            BackendError::DeviceContextUnrecoverable { .. }
        ));
    }

    #[test]
    fn invalidate_with_already_unrecoverable_rejects_immediately() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        // 1 回目でまず恒久 poison へ確定させる。
        let _ = invalidate_with(&registry, ordinal, || Err(ProbeFailure::Sticky), || Ok(()));

        // 2 回目は sync/probe が呼ばれずに即座に拒否されることを、
        // クロージャ内で panic させることで検証する（呼ばれたら test 失敗）。
        let err = invalidate_with(
            &registry,
            ordinal,
            || panic!("恒久 poison 後は sync を呼ばないはず"),
            || panic!("恒久 poison 後は probe を呼ばないはず"),
        )
        .expect_err("恒久 poison は即座に Err を返すはず");
        assert!(matches!(
            err,
            BackendError::DeviceContextUnrecoverable { .. }
        ));
    }

    #[test]
    fn independent_registry_state_is_isolated_from_static_registry() {
        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        // 独立レジストリなので static（`is_poisoned`/`current_generation`）
        // には一切影響しない。独立レジストリの生値を `cell` 経由で直接
        // 検査する形で相当する契約を確認する。
        let cell = registry.entry(ordinal).unwrap();
        {
            let state = cell.0.lock().unwrap();
            assert_eq!(state.generation, 0);
            assert!(!matches!(state.phase, Phase::Poisoned { .. }));
        }
        invalidate_with(&registry, ordinal, || Ok(()), || Ok(())).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(state.generation, 1);
        // static 側（ordinal 0 は実 CUDA テストが使う可能性があるため
        // 直接は突かず、`unique_ordinal()` の新規発行分が世代 0 の
        // ままであることで独立性を確認する）。
        let isolated = unique_ordinal();
        assert_eq!(current_generation(isolated), 0);
    }

    /// Cursor Bugbot 指摘（PR #1064・`context_cache.rs:679` 相当）の
    /// 回帰テスト: 並行 `invalidate` 要求のうち、先に `Retiring` を観測
    /// して待機した側（waiter）は、所有者（owner）が回復を確定させた後に
    /// 自ら新たな所有者へ遷移して 2 回目の retire/probe を走らせては
    /// ならない。これが起きると 1 回の要求ストームで `generation` が
    /// 2 回進んでしまい、1 回目の回復で正しくなったはずのハンドルを
    /// 再び stale 世代にしてしまう。
    ///
    /// `std::thread::scope` で owner／waiter を同時に起動する。owner の
    /// `sync` クロージャ内でチャネル通知した後、`OrdinalState::
    /// retiring_waiters`（waiter 自身の `invalidate_with` 呼び出しが
    /// `Phase::Retiring` を観測し `Condvar::wait` で実際に駐機した
    /// ことを示す明示カウンタ）が 1 になるまでポーリングしてから owner
    /// の sync を完了させる。
    ///
    /// CI 実測で間欠的に FAILED（イシュー #1064 追補）: 旧実装は
    /// waiter 側で `Phase::Retiring` を別途ポーリングしてから
    /// `invalidate_with` を呼んでいたが、「ポーリングが `Retiring` を
    /// 観測する」タイミングと「waiter 自身の `invalidate_with` 呼び出しが
    /// 実際に `Phase::Retiring` を観測して `wait` に入る」タイミングは
    /// 別々のロック取得であり、両者の間に owner が sync/probe を完了
    /// させてしまうと waiter の `invalidate_with` 呼び出しは
    /// `Phase::Active` を最初から観測し、became_waiter とはならず
    /// **自ら新たな所有者になってしまう**（`Condvar` は「現在待機中の
    /// スレッド数」を問い合わせる API を持たないため、外側からの
    /// ポーリングだけでは「waiter の呼び出しが `wait` に入った」ことを
    /// 判定できなかった）。`retiring_waiters` は waiter の
    /// `invalidate_with` 呼び出し自身が `wait` へ入る直前に増分する
    /// ため、これをポーリングすれば「waiter は必ず `Phase::Retiring` を
    /// 観測して `wait` に入った」ことを取りこぼしなく判定できる
    /// （`OrdinalState::retiring_waiters` ドキュメンテーションコメント
    /// 参照）。
    #[test]
    fn invalidate_with_concurrent_waiter_does_not_become_a_new_owner() {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let registry = OrdinalRegistry::new();
        let ordinal = 0usize;
        let (owner_entered_tx, owner_entered_rx) = mpsc::channel::<()>();
        let (release_owner_tx, release_owner_rx) = mpsc::channel::<()>();

        std::thread::scope(|scope| {
            let registry_ref = &registry;
            let owner = scope.spawn(move || {
                invalidate_with(
                    registry_ref,
                    ordinal,
                    move || {
                        // owner が Retiring へ遷移しロックを手放した直後
                        // （sync クロージャ呼び出し時点）に waiter を起動
                        // してよいことを知らせ、waiter が実際に `wait` へ
                        // 入るまで待ってから sync を完了させる。
                        owner_entered_tx.send(()).unwrap();
                        release_owner_rx.recv().unwrap();
                        Ok(())
                    },
                    || Ok(()),
                )
            });

            // owner が Retiring へ遷移するのを待つ。
            owner_entered_rx.recv().unwrap();

            let waiter =
                scope.spawn(move || invalidate_with(registry_ref, ordinal, || Ok(()), || Ok(())));

            // waiter 自身の `invalidate_with` 呼び出しが `Phase::Retiring`
            // を観測し `Condvar::wait` で実際に駐機するまで待つ
            // （`retiring_waiters` が 1 になった時点が「waiter は必ず
            // 待機側の経路に入った」ことを意味する決定的な同期点）。
            let cell = registry_ref.entry(ordinal).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if cell.0.lock().unwrap().retiring_waiters >= 1 {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "waiter が 5 秒以内に Condvar::wait へ入らなかった（テスト環境の                      スレッドスケジューリング異常の疑い）"
                );
                std::thread::yield_now();
            }
            release_owner_tx.send(()).unwrap();

            let owner_result = owner.join().expect("owner thread does not panic");
            let waiter_result = waiter.join().expect("waiter thread does not panic");

            assert!(owner_result.is_ok(), "owner の retire は成功するはず");
            assert!(
                waiter_result.is_ok(),
                "waiter は owner が確定させた Active 状態をそのまま Ok として返すはず \
                 （新たな所有者にはならない）: {waiter_result:?}"
            );
        });

        let cell = registry.entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.generation, 1,
            "1 回の要求ストーム（owner 1 回 + waiter 1 回）に対して generation は \
             1 回だけ進むはず（waiter が 2 回目の retire/probe を走らせていたら 2 に \
             なってしまう）"
        );
        assert_eq!(state.phase, Phase::Active);
        assert_eq!(
            state.retiring_waiters, 0,
            "テスト終了時点で駐機中のスレッドは残らないはず"
        );
    }

    // -----------------------------------------------------------------
    // CUDA Graph capture 状態機械（イシュー #1349）の GPU 非依存な
    // ホストモデルテスト。実 CUDA driver・`CudaStream` を要さない
    // `begin_capture_session`／`is_capturing_on_current_thread`／
    // `begin_sync_point_call` の制御フローのみを検証する。
    // -----------------------------------------------------------------

    #[test]
    fn begin_capture_session_succeeds_and_marks_current_thread_capturing() {
        let ordinal = unique_ordinal();
        assert!(!is_capturing_on_current_thread(ordinal));
        let guard = begin_capture_session(ordinal).expect("first capture session succeeds");
        assert!(is_capturing_on_current_thread(ordinal));
        drop(guard);
        assert!(
            !is_capturing_on_current_thread(ordinal),
            "CaptureGuard の Drop で capture 状態が解除されるはず"
        );
    }

    #[test]
    fn begin_capture_session_rejects_reentrant_capture_on_same_ordinal() {
        let ordinal = unique_ordinal();
        let _guard = begin_capture_session(ordinal).expect("first capture session succeeds");
        let second = begin_capture_session(ordinal);
        assert!(
            matches!(second, Err(BackendError::InvalidArgument(_))),
            "同一 ordinal への 2 重 capture 開始は拒否されるはず: {second:?}"
        );
    }

    /// イシュー #3205: capture 無しでは待たず即 `Ok`。
    #[test]
    fn wait_foreign_capture_idle_returns_immediately_without_capture() {
        let ordinal = unique_ordinal();
        let t = std::time::Instant::now();
        assert!(wait_foreign_capture_idle(ordinal, std::time::Duration::from_secs(5)).is_ok());
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    /// イシュー #3205: 別スレッドの capture が期限内に終われば `Ok`。
    #[test]
    fn wait_foreign_capture_idle_succeeds_when_capture_ends_in_time() {
        let ordinal = unique_ordinal();
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let guard = begin_capture_session(ordinal).expect("capture starts");
            tx.send(()).unwrap();
            go_rx.recv().unwrap();
            drop(guard);
        });
        rx.recv().unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            go_tx.send(()).unwrap();
        });
        let r = wait_foreign_capture_idle(ordinal, std::time::Duration::from_secs(10));
        assert!(r.is_ok(), "{r:?}");
        holder.join().unwrap();
        releaser.join().unwrap();
    }

    /// イシュー #3205: 期限切れは従来の `DeviceContextCaptureInProgress`。
    #[test]
    fn wait_foreign_capture_idle_times_out_with_capture_in_progress() {
        let ordinal = unique_ordinal();
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let guard = begin_capture_session(ordinal).expect("capture starts");
            tx.send(()).unwrap();
            go_rx.recv().unwrap();
            drop(guard);
        });
        rx.recv().unwrap();
        let r = wait_foreign_capture_idle(ordinal, std::time::Duration::from_millis(30));
        assert!(
            matches!(r, Err(BackendError::DeviceContextCaptureInProgress { ordinal: o }) if o == ordinal),
            "{r:?}"
        );
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    /// イシュー #3205: 自スレッドが capture 中なら待たない（別スレッドではない）。
    #[test]
    fn wait_foreign_capture_idle_does_not_wait_for_own_capture() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture starts");
        assert!(wait_foreign_capture_idle(ordinal, std::time::Duration::from_secs(5)).is_ok());
        drop(guard);
    }

    /// イシュー #3205: CallToken 保持中は別スレッド capture でも待たず拒否
    /// （自己デッドロック防止）。
    #[test]
    fn wait_foreign_capture_idle_rejects_without_waiting_when_holding_call_token() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[]).expect("token");
        let t = std::time::Instant::now();
        let r = wait_foreign_capture_idle(ordinal, std::time::Duration::from_secs(5));
        assert!(matches!(
            r,
            Err(BackendError::DeviceContextCaptureInProgress { .. })
        ));
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        drop(token);
    }

    // ---- イシュー #3608: 待ち型の入口（begin_driver_call_waiting ほか） ----

    /// 別スレッドで capture を開始し、`go_tx` を送るまで保持するスレッドを起こす。
    /// 開始済みになるまで戻らない。
    fn spawn_capture_holder(
        ordinal: usize,
    ) -> (std::thread::JoinHandle<()>, std::sync::mpsc::Sender<()>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let guard = begin_capture_session(ordinal).expect("capture starts");
            tx.send(()).unwrap();
            go_rx.recv().unwrap();
            drop(guard);
        });
        rx.recv().unwrap();
        (holder, go_tx)
    }

    /// 別スレッドの capture が上限内に終われば待った後に token を 1 個だけ得る。
    #[test]
    fn begin_driver_call_waiting_succeeds_when_capture_ends_in_time() {
        let ordinal = unique_ordinal();
        let (holder, go_tx) = spawn_capture_holder(ordinal);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            go_tx.send(()).unwrap();
        });
        let token = begin_driver_call_waiting(ordinal, &[], std::time::Duration::from_secs(10))
            .expect("capture 終了後に取れるはず");
        assert_eq!(in_flight_for_test(ordinal), 1);
        drop(token);
        assert_eq!(in_flight_for_test(ordinal), 0);
        holder.join().unwrap();
        releaser.join().unwrap();
    }

    /// capture が続けば上限（以上）待った後に `DeviceContextCaptureInProgress`。
    #[test]
    fn begin_driver_call_waiting_times_out_with_capture_in_progress() {
        let ordinal = unique_ordinal();
        let (holder, go_tx) = spawn_capture_holder(ordinal);
        let timeout = std::time::Duration::from_millis(60);
        let t = std::time::Instant::now();
        let r = begin_driver_call_waiting(ordinal, &[], timeout);
        assert!(
            matches!(r, Err(BackendError::DeviceContextCaptureInProgress { ordinal: o }) if o == ordinal),
            "{r:?}"
        );
        assert!(
            t.elapsed() >= timeout,
            "上限まで待つはず: {:?}",
            t.elapsed()
        );
        assert_eq!(in_flight_for_test(ordinal), 0);
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    /// 同じ ordinal のトークンを持つスレッドは待たずに通る（入れ子の通過条件）。
    #[test]
    fn begin_driver_call_waiting_passes_nested_call_while_other_thread_captures() {
        let ordinal = unique_ordinal();
        let outer = begin_driver_call(ordinal, &[]).expect("outer token");
        // capture 開始は in_flight をドレインするので別スレッドから開始させる。
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            tx.send(()).unwrap();
            let guard = begin_capture_session(ordinal).expect("capture starts");
            go_rx.recv().unwrap();
            drop(guard);
        });
        rx.recv().unwrap();
        // holder が drain 待ちに入る（capture が立つ）まで少し待つ。
        std::thread::sleep(std::time::Duration::from_millis(50));
        let t = std::time::Instant::now();
        let nested = begin_driver_call_waiting(ordinal, &[], std::time::Duration::from_secs(5))
            .expect("入れ子は通過条件で通る");
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        drop(nested);
        drop(outer);
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    /// 別 ordinal のトークンだけを持つスレッドは待たず即 `DeviceContextCaptureInProgress`
    /// （ordinal をまたぐ待ちの輪を作らない。所有者確認 3）。
    #[test]
    fn begin_driver_call_waiting_does_not_wait_when_holding_other_ordinal_token() {
        let ordinal = unique_ordinal();
        let other = unique_ordinal();
        let (holder, go_tx) = spawn_capture_holder(ordinal);
        let held = begin_driver_call(other, &[]).expect("other ordinal token");
        let t = std::time::Instant::now();
        let r = begin_driver_call_waiting(ordinal, &[], std::time::Duration::from_secs(5));
        assert!(
            matches!(r, Err(BackendError::DeviceContextCaptureInProgress { .. })),
            "{r:?}"
        );
        assert!(
            t.elapsed() < std::time::Duration::from_secs(1),
            "待たないはず"
        );
        drop(held);
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    /// poison 済みは待たずに型付きエラー（capture が無くても有っても）。
    #[test]
    fn begin_driver_call_waiting_does_not_wait_for_poisoned_ordinal() {
        let ordinal = unique_ordinal();
        let token = begin_driver_call(ordinal, &[0]).expect("token");
        let _ = observe_driver_result::<()>(ordinal, &token, Err(sticky_err()));
        drop(token);
        let (holder, go_tx) = spawn_capture_holder_after_poison(ordinal);
        let t = std::time::Instant::now();
        let r = begin_driver_call_waiting(ordinal, &[0], std::time::Duration::from_secs(5));
        assert!(
            matches!(r, Err(BackendError::DeviceContextPoisoned(_))),
            "{r:?}"
        );
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        drop(go_tx);
        let _ = holder.join();
    }

    /// poison 後は `begin_capture_session` 自体が拒否されうるため、開始できたときだけ保持する。
    fn spawn_capture_holder_after_poison(
        ordinal: usize,
    ) -> (std::thread::JoinHandle<()>, std::sync::mpsc::Sender<()>) {
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            if let Ok(guard) = begin_capture_session(ordinal) {
                let _ = go_rx.recv();
                drop(guard);
            }
        });
        (holder, go_tx)
    }

    /// 世代不一致は待たずに `StaleDeviceGeneration`。
    #[test]
    fn begin_driver_call_waiting_does_not_wait_for_stale_generation() {
        let ordinal = unique_ordinal();
        let t = std::time::Instant::now();
        let r = begin_driver_call_waiting(ordinal, &[7], std::time::Duration::from_secs(5));
        assert!(
            matches!(r, Err(BackendError::StaleDeviceGeneration { .. })),
            "{r:?}"
        );
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }

    /// capture スレッド自身は即 `Ok`。sync point 版は即 `Unsupported`。
    #[test]
    fn begin_driver_call_waiting_passes_own_capture_and_sync_point_rejects() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture starts");
        let t = std::time::Instant::now();
        let token = begin_driver_call_waiting(ordinal, &[], std::time::Duration::from_secs(5))
            .expect("capture スレッド自身は通る");
        drop(token);
        let r = begin_sync_point_call_waiting(
            ordinal,
            &[],
            "upload",
            std::time::Duration::from_secs(5),
        );
        assert!(matches!(r, Err(BackendError::Unsupported(_))), "{r:?}");
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        drop(guard);
    }

    /// sync point 版も別スレッドの capture を待ってから取る。
    #[test]
    fn begin_sync_point_call_waiting_waits_for_foreign_capture() {
        let ordinal = unique_ordinal();
        let (holder, go_tx) = spawn_capture_holder(ordinal);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            go_tx.send(()).unwrap();
        });
        let token = begin_sync_point_call_waiting(
            ordinal,
            &[],
            "download",
            std::time::Duration::from_secs(10),
        )
        .expect("capture 終了後に取れるはず");
        drop(token);
        holder.join().unwrap();
        releaser.join().unwrap();
    }

    /// カーネル側 `with_driver_call` は別スレッドの capture 終了を待ち、`f` を 1 回だけ実行する。
    /// 期限切れは従来どおり `CaptureExclusionRejected`。
    #[test]
    fn with_driver_call_waits_for_foreign_capture_and_runs_closure_once() {
        let ordinal = unique_ordinal();
        let (holder, go_tx) = spawn_capture_holder(ordinal);
        // cfg(test) の上限は 30 ms。それより短く解放する。
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            go_tx.send(()).unwrap();
        });
        let mut calls = 0;
        let r = with_driver_call(ordinal, || {
            calls += 1;
            Ok(())
        });
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(calls, 1);
        holder.join().unwrap();
        releaser.join().unwrap();

        let (holder, go_tx) = spawn_capture_holder(ordinal);
        let mut calls = 0;
        let r = with_driver_call(ordinal, || {
            calls += 1;
            Ok(())
        });
        assert!(
            matches!(r, Err(CudaError::CaptureExclusionRejected { .. })),
            "{r:?}"
        );
        assert_eq!(calls, 0, "期限切れでは f を実行しない");
        go_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    #[test]
    fn begin_capture_session_allows_reuse_after_guard_is_dropped() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("first capture session succeeds");
        drop(guard);
        let second = begin_capture_session(ordinal);
        assert!(
            second.is_ok(),
            "先行 capture が終了（guard drop）していれば再度開始できるはず: {second:?}"
        );
    }

    /// codex-review P1 指摘対応（イシュー #1349・PR #1390 再々修正）:
    /// **別スレッド**が既に capture 中の場合、`begin_capture_session` は
    /// 一過性の `BackendError::DeviceContextCaptureInProgress` を返す
    /// べきで、`InvalidArgument`（恒久的な設定誤り）を返してはならない
    /// （`fandhe_ai_autodiff::optim::device_store::DeviceParamStore::step`
    /// がこの一過性の競合を恒久的失敗と誤認して `pending` を復元せず
    /// ストアを永久 poison する欠陥があった。`begin_capture_session`
    /// doc コメント「codex-review P1 指摘対応」節参照）。上記
    /// `begin_capture_session_rejects_reentrant_capture_on_same_ordinal`
    /// （同一スレッドの再入）とは対照的なケース。
    #[test]
    fn begin_capture_session_from_other_thread_returns_capture_in_progress_not_invalid_argument() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("first capture session succeeds");

        let other_thread_result = std::thread::spawn(move || begin_capture_session(ordinal))
            .join()
            .expect("spawned thread does not panic");

        assert!(
            matches!(
                other_thread_result,
                Err(BackendError::DeviceContextCaptureInProgress { ordinal: o }) if o == ordinal
            ),
            "別スレッドが既に capture 中の場合は DeviceContextCaptureInProgress \
             （一過性の競合）で拒否されるはず。InvalidArgument（恒久的失敗）ではない: \
             {other_thread_result:?}"
        );

        drop(guard);
    }

    /// Cursor Bugbot High 指摘対応（イシュー #1349・PR #1390 再々修正
    /// 「Nested GEMM lock fails in-flight work」）: `ops.rs::
    /// CudaBackendOps::with_driver_call` の排他区間内から `gemm.rs::
    /// CudaGemm::with_driver_call`（`gemm_wmma.rs` 等の sub-struct も
    /// 同型）が二重に `begin_driver_call` を呼ぶネスト経路で、別スレッド
    /// が `begin_capture_session` の in_flight ドレイン待機に入った
    /// 直後の窓でも、ネストした（＝このスレッドが既に `CallToken` を
    /// 保持している）呼び出しは `DeviceContextCaptureInProgress` で
    /// 拒否されず成功し続けるはず（`DRIVER_CALL_DEPTH` 機構。
    /// `begin_driver_call` doc コメント「CUDA Graph capture 中の排他
    /// 制御」節参照）。
    #[test]
    fn begin_driver_call_allows_nested_call_from_thread_with_existing_in_flight_token_even_while_another_thread_drains()
     {
        let ordinal = unique_ordinal();
        // このスレッドの「外側」呼び出し（ops.rs の外側 with_driver_call
        // 相当）。この token が生存する限り in_flight >= 1。
        let outer_token = begin_driver_call(ordinal, &[0]).expect("outer token 取得");

        // 別スレッドが begin_capture_session を呼び、state.capture を
        // 設定した直後（drain 待機に入った状態）まで進める。
        let capture_handle = std::thread::spawn(move || begin_capture_session(ordinal));
        let cell = ordinal_registry().entry(ordinal).expect("registry entry");
        loop {
            let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
            if state.capture.is_some() {
                break;
            }
            drop(state);
            std::thread::yield_now();
        }

        // このスレッド（capture を開始した別スレッドではない）が、既に
        // 保持している outer_token に続けてネストした begin_driver_call
        // を呼ぶ。DRIVER_CALL_DEPTH によりこのスレッドの既存 in-flight
        // 作業として扱われ、DeviceContextCaptureInProgress で拒否され
        // ないはず（拒否されると、drain が待っている作業自体が完了
        // できなくなる欠陥の再現になる）。
        let nested_token = begin_driver_call(ordinal, &[0]);
        assert!(
            nested_token.is_ok(),
            "このスレッドが既に in-flight token を保持している場合、別スレッドの \
             capture 開始と競合してもネストした begin_driver_call は成功するはず: \
             {nested_token:?}"
        );

        // ネストしたトークンを先に解放してもまだ outer_token が残るため
        // drain は完了しない。
        drop(nested_token);
        drop(outer_token);

        let guard = capture_handle
            .join()
            .expect("spawned thread does not panic")
            .expect("in-flight 完了後に capture session が成立するはず");
        drop(guard);
    }

    fn in_flight_of(ordinal: usize) -> u64 {
        let cell = ordinal_registry().entry(ordinal).expect("registry entry");
        let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight
    }

    /// 学習チェーンの排他スコープ（`BackendOps::begin_device_chain_scope` の実体＝外側の
    /// `CallToken`。イシュー #3596）を持つ間、別スレッドの `begin_capture_session` は in-flight
    /// ドレインで待ち、スコープを手放すと進む（capture 側がチェーンの完走を待つ契約）。
    #[test]
    fn chain_scope_token_makes_a_foreign_capture_session_wait_until_released() {
        let ordinal = unique_ordinal();
        let scope = begin_driver_call(ordinal, &[]).expect("scope token");
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let r = begin_capture_session(ordinal);
            tx.send(()).expect("send");
            r
        });
        // capture 側が state.capture を立ててドレイン待ちに入るまで進める。
        let cell = ordinal_registry().entry(ordinal).expect("registry entry");
        loop {
            let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
            if state.capture.is_some() {
                break;
            }
            drop(state);
            std::thread::yield_now();
        }
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(150))
                .is_err(),
            "スコープを持つ間は capture session が成立してはならない"
        );
        drop(scope);
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("スコープ解放後に capture session が進むはず");
        let guard = handle.join().expect("no panic").expect("capture 成立");
        drop(guard);
    }

    /// capture 開始後（`state.capture` が別スレッド）に来た新しいチェーンは、スコープ取得
    /// （書き込み前）で `DeviceContextCaptureInProgress` を受け、in-flight を増やさない。
    #[test]
    fn chain_scope_acquisition_is_rejected_before_writing_while_a_foreign_capture_is_active() {
        let ordinal = unique_ordinal();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let guard = begin_capture_session(ordinal).expect("capture 成立");
            ready_tx.send(()).expect("send");
            let _ = done_rx.recv();
            drop(guard);
        });
        ready_rx.recv().expect("capture が成立するまで待つ");
        let r = begin_driver_call(ordinal, &[]);
        assert!(
            matches!(r, Err(BackendError::DeviceContextCaptureInProgress { ordinal: o }) if o == ordinal),
            "{r:?}"
        );
        assert_eq!(in_flight_of(ordinal), 0);
        done_tx.send(()).expect("send");
        handle.join().expect("no panic");
        // capture 終了後は取得できる。
        assert!(begin_driver_call(ordinal, &[]).is_ok());
    }

    /// スコープを持ったまま同じスレッドで capture を始める／待機する経路は、待たずに拒否される
    /// （自己デッドロックしない。`train_chain_captured`・`wait_device_capture_idle` はスコープの外で
    /// 呼ぶ契約の裏付け）。
    #[test]
    fn chain_scope_holder_cannot_start_or_wait_for_capture_on_the_same_thread() {
        let ordinal = unique_ordinal();
        let scope = begin_driver_call(ordinal, &[]).expect("scope token");
        let start = begin_capture_session(ordinal);
        assert!(
            matches!(start, Err(BackendError::InvalidArgument(_))),
            "{start:?}"
        );
        let wait = wait_foreign_capture_idle(ordinal, std::time::Duration::from_secs(5));
        assert!(
            matches!(
                wait,
                Err(BackendError::DeviceContextCaptureInProgress { .. })
            ),
            "{wait:?}"
        );
        drop(scope);
        assert_eq!(in_flight_of(ordinal), 0);
    }

    /// `?` による早期 return でも panic（unwind）でもスコープは解放され、待っていた capture が進む。
    #[test]
    fn chain_scope_is_released_on_early_return_and_on_panic() {
        let ordinal = unique_ordinal();
        let early = |fail: bool| -> Result<(), BackendError> {
            let _scope = begin_driver_call(ordinal, &[])?;
            if fail {
                return Err(BackendError::Unsupported("early".into()));
            }
            Ok(())
        };
        assert!(early(true).is_err());
        assert_eq!(in_flight_of(ordinal), 0);
        assert!(early(false).is_ok());
        assert_eq!(in_flight_of(ordinal), 0);

        let panicked = std::panic::catch_unwind(|| {
            let _scope = begin_driver_call(ordinal, &[]).expect("scope token");
            panic!("chain panics while holding the scope");
        });
        assert!(panicked.is_err());
        assert_eq!(in_flight_of(ordinal), 0);
        // 解放済みなので、このスレッドの深度も戻り capture を始められる。
        let guard = begin_capture_session(ordinal).expect("capture 成立");
        drop(guard);
    }

    #[test]
    fn begin_sync_point_call_rejects_before_touching_driver_while_capturing() {
        let ordinal = unique_ordinal();
        let _guard = begin_capture_session(ordinal).expect("capture session succeeds");
        let result = begin_sync_point_call(ordinal, &[], "upload");
        assert!(
            matches!(&result, Err(BackendError::Unsupported(msg)) if msg.contains("upload")),
            "capture 中の同期点呼び出しは Unsupported で拒否されるはず: {result:?}"
        );
        // 拒否は `begin_driver_call` に到達する前（in_flight を変更しない）
        // ことを確認する。
        let cell = ordinal_registry().entry(ordinal).unwrap();
        let state = cell.0.lock().unwrap();
        assert_eq!(
            state.in_flight, 0,
            "同期点ガードの拒否は begin_driver_call の in_flight を変更しないはず"
        );
    }

    #[test]
    fn begin_sync_point_call_delegates_to_begin_driver_call_when_not_capturing() {
        let ordinal = unique_ordinal();
        let token = begin_sync_point_call(ordinal, &[], "upload");
        assert!(
            token.is_ok(),
            "capture 中でなければ begin_driver_call と同じ挙動になるはず: {token:?}"
        );
    }

    #[test]
    fn is_capturing_on_current_thread_is_false_on_a_fresh_ordinal() {
        let ordinal = unique_ordinal();
        assert!(!is_capturing_on_current_thread(ordinal));
    }

    /// capture モード（`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`）は「この
    /// スレッドが開始した capture」のみを検出する契約であり、別スレッド
    /// から見た `is_capturing_on_current_thread` は capture 中でも
    /// `false` を返す——これは `begin_sync_point_call`（同期点の早期
    /// 拒否判定）が別スレッドを対象にしない、という**この関数専用**の
    /// 契約であり、別スレッドの driver 呼び出し一般が野放しという意味
    /// ではない（codex-review P0 指摘対応で `begin_driver_call` 自体が
    /// 別途、capture 中は capture 開始スレッド以外を一律拒否するように
    /// なった。上記 `begin_driver_call_rejects_other_thread_while_
    /// capturing` 参照。design doc §4.2 追記）。
    #[test]
    fn is_capturing_on_current_thread_is_thread_local() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture session succeeds");
        let observed_from_other_thread =
            std::thread::spawn(move || is_capturing_on_current_thread(ordinal))
                .join()
                .expect("spawned thread does not panic");
        assert!(
            !observed_from_other_thread,
            "別スレッドからは capture 中と観測されないはず（THREAD_LOCAL 契約）"
        );
        drop(guard);
    }

    /// capture 系 CUresult（900〜908）が sticky に分類されることを固定する
    /// （イシュー #1349・design doc §4.2 F6）。
    #[test]
    fn classify_capture_related_codes_are_sticky() {
        for code in [
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_MERGE,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNMATCHED,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_UNJOINED,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_ISOLATION,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
            CUresult::CUDA_ERROR_CAPTURED_EVENT,
            CUresult::CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD,
        ] {
            assert_eq!(
                classify_cuda_result(&DriverError(code)),
                ResultClass::Sticky,
                "{code:?} は sticky に分類されるはず"
            );
        }
    }

    /// codex-review P0 指摘（イシュー #1349）: capture 中は capture を
    /// 開始したスレッド以外からの `begin_driver_call` を拒否し、共有
    /// ストリームへの意図しないカーネル起動混入を防ぐ（`design doc`
    /// §4.2 追記）。
    ///
    /// Cursor Bugbot 指摘対応（PR #1390 是正）: 拒否時の variant は
    /// `BackendError::DeviceContextCaptureInProgress`（一過性の競合。
    /// `tensor-core::device::BackendError` doc コメント参照）であり、
    /// `Unsupported`（恒久的な未実装・設定誤り）ではない——呼び出し元
    /// （`DeviceParamStore::step`）がこの一過性の競合を恒久的失敗と誤認
    /// してストアを永久 poison する欠陥を避けるための型的区別。
    #[test]
    fn begin_driver_call_rejects_other_thread_while_capturing() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture session succeeds");
        let other_thread_result =
            std::thread::spawn(move || begin_driver_call(ordinal, &[0]).map(|_| ()))
                .join()
                .expect("spawned thread does not panic");
        assert!(
            matches!(
                other_thread_result,
                Err(BackendError::DeviceContextCaptureInProgress { ordinal: o }) if o == ordinal
            ),
            "capture 中の別スレッドからの driver 呼び出しは \
             DeviceContextCaptureInProgress で拒否されるはず: {other_thread_result:?}"
        );
        drop(guard);
    }

    /// capture を開始した**同一スレッド**の `begin_driver_call` は通す
    /// （`graph::run_captured_sgd_step_segment` の `body()` 実行契約。上記テストの
    /// 対照ケース）。
    #[test]
    fn begin_driver_call_allows_capturing_thread_itself() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture session succeeds");
        let token = begin_driver_call(ordinal, &[0]);
        assert!(
            token.is_ok(),
            "capture を開始した本人のスレッドは引き続き driver 呼び出しできるはず: {token:?}"
        );
        drop(token);
        drop(guard);
    }

    // =====================================================================
    // `begin_buffer_release`／`capturing_active` の状態機械（codex-review
    // P0 再指摘・Cursor Bugbot High 指摘対応・PR #1390 再修正）。
    // `memory.rs::CudaBufferHandle::Drop` の排他契約をホストモデルで検証
    // する（`.claude/rules/coding-rust.md` テスト規約: 受け入れ基準に
    // 対応するテストを同一 PR に含める）。
    // =====================================================================

    /// (a) `begin_capture_session` の in_flight ドレイン中（`capturing_active`
    /// がまだ立っていない区間）は、別スレッドの `begin_buffer_release` は
    /// 駐機せず即座に登録される（`begin_buffer_release` doc コメント
    /// 「P0 再修正」の「ドレイン中は素通し」契約）。ドレイン完了と
    /// 同一ロック区間内で `capturing_active` が立つこと（`begin_capture_
    /// session` doc コメント「P0 再修正」）・`CaptureGuard` drop で
    /// 解除されること（`OrdinalState::capturing_active` doc コメント）も
    /// あわせて確認する。
    #[test]
    fn begin_buffer_release_passes_through_during_capture_session_drain_then_capturing_active_is_set_after_drain()
     {
        let ordinal = unique_ordinal();
        // in-flight を模した CallToken（`begin_capture_session` の drain
        // 対象になる）。
        let in_flight_token = begin_driver_call(ordinal, &[0]).expect("token 1 取得");

        let handle = std::thread::spawn(move || begin_capture_session(ordinal));

        // 別スレッドが `state.capture` を設定（drain 待機に入った）まで
        // ポーリングする。この時点では `in_flight_token` をまだ保持して
        // いるため drain は完了しておらず、`capturing_active` は
        // 立っていないはず。
        let cell = ordinal_registry().entry(ordinal).expect("registry entry");
        loop {
            let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
            if state.capture.is_some() {
                assert!(
                    !state.capturing_active,
                    "in_flight ドレイン中は capturing_active がまだ立っていないはず"
                );
                break;
            }
            drop(state);
            std::thread::yield_now();
        }

        // ドレイン中（`capturing_active == false`）の別スレッドからの
        // `begin_buffer_release` は駐機せず即座に登録されるはず。もし
        // 誤って `state.capture.is_some()` だけを条件に駐機してしまうと、
        // ここで `begin_capture_session` 側の drain（`in_flight_token` の
        // drop 待ち）と本呼び出しの `Condvar::wait` が互いを待ち合い、
        // このテスト自体がハングして CI タイムアウトで検出される
        // （Cursor Bugbot High 指摘のデッドロックそのもの）。
        let release_token = begin_buffer_release(ordinal);
        drop(release_token);

        // drain を完了させる。
        drop(in_flight_token);
        let guard = handle
            .join()
            .expect("spawned thread does not panic")
            .expect("capture session succeeds after drain");

        {
            let state = cell.0.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                state.capturing_active,
                "drain 完了後（begin_capture_session が返った後）は capturing_active が \
                 立っているはず"
            );
        }

        drop(guard);
        let state_after = cell.0.lock().unwrap_or_else(|e| e.into_inner());
        assert!(
            !state_after.capturing_active,
            "CaptureGuard の Drop で capturing_active も解除されるはず"
        );
    }

    /// (b) `capturing_active` が立った後（実際の driver capture 進行中に
    /// 相当する区間）は、別スレッドの `begin_buffer_release` は
    /// `CaptureGuard` の drop まで駐機する（`begin_buffer_release` doc
    /// コメント「P0 再修正」の本題）。
    #[test]
    fn begin_buffer_release_blocks_other_thread_while_capturing_active_until_guard_drops() {
        let ordinal = unique_ordinal();
        // in_flight が 0 のため drain は即完了し、`begin_capture_session`
        // が返った時点で `capturing_active` は既に true。
        let guard = begin_capture_session(ordinal).expect("capture session succeeds");
        {
            let cell = ordinal_registry().entry(ordinal).unwrap();
            assert!(
                cell.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .capturing_active
            );
        }

        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let token = begin_buffer_release(ordinal);
            // 駐機が解除され登録できた時点で通知する。
            unblock_tx.send(()).unwrap();
            drop(token);
        });

        // `capturing_active` の間は別スレッドの `begin_buffer_release` が
        // 駐機し続け、短いタイムアウト内には通知が届かないはず
        // （フレーク回避のための現実的なタイムアウト。真の無限待機の
        // 証明ではないが、駐機せず即座に登録されてしまう回帰は確実に
        // 検出できる）。
        assert!(
            unblock_rx
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "capturing_active の間は別スレッドの begin_buffer_release は駐機し続けるはず"
        );

        drop(guard);
        unblock_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect(
                "CaptureGuard の drop 後は begin_buffer_release の駐機が解除され \
                 token を得られるはず",
            );
        handle.join().expect("spawned thread does not panic");
    }

    /// (c) capture 中の**スレッド自身**からの `begin_buffer_release` は
    /// 駐機せず即座に登録される（`begin_buffer_release` doc コメント
    /// 「capture 中のスレッド自身」参照。自己デッドロック回避）。
    #[test]
    fn begin_buffer_release_does_not_block_the_capturing_thread_itself() {
        let ordinal = unique_ordinal();
        let guard = begin_capture_session(ordinal).expect("capture session succeeds");
        // ここでハングすればテストがタイムアウトし回帰を検出する。
        let release_token = begin_buffer_release(ordinal);
        drop(release_token);
        drop(guard);
    }
}

/// イシュー #1014（設計文書 §8 T3i）: `invalidate_with` を実 CUDA
/// クロージャで検証する実機依存テスト（`#[ignore]`）。`OrdinalRegistry`・
/// `invalidate_with`・`ProbeFailure` がモジュール非公開のため、統合テスト
/// （`tests/` 配下）ではなく子モジュールとして配置する
/// （`jit_cache_regression_tests.rs` と同じ配置方式）。
#[cfg(test)]
#[path = "async_ordering_poison_tests.rs"]
mod async_ordering_poison_tests;

/// イシュー #1084: `invalidate_with` の poison 回復経路（実 CUDA の
/// `sync`／実処理プローブ）を実機で検証する追加テスト（T3i の隣接拡張。
/// 上記 `async_ordering_poison_tests` と同じ配置理由・同じ非公開
/// アイテムへのアクセス方針）。
#[cfg(test)]
#[path = "poison_recovery_real_device_tests.rs"]
mod poison_recovery_real_device_tests;
