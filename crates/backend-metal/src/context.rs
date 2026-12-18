//! Metal デバイス・コマンドキューの基盤（TASK-1.8a・#38）。
//!
//! `tensor-core` の演算グラフノードを MSL カーネルへディスパッチする前段
//! として、システムデフォルトの Metal デバイス取得とコマンドキュー生成を
//! 一箇所にまとめる。MSL ライブラリのコンパイル・パイプライン構築・
//! ディスパッチ経路は本イシューのスコープ外（TASK-1.8b・#39 で
//! `MetalContext` を土台にして追加する）。
//!
//! **移植元**: `docs/spec/03-poc/poc-v2-4-metal-gemm/code/rust/src/metal_gemm.rs`
//! の `MetalGemm::new`（デバイス・キュー取得部分）。PoC は `Option` 返しの
//! `expect` 呼び出しだったが、本実装は [`MetalError`] を返す `Result` 化
//! （coding-rust.md「本番経路で unwrap/expect を使わない」）。

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use fandhe_ai_tensor_core::DispatchFailureCell;
use fandhe_ai_tensor_core::dispatch::DeviceCaps;
use objc2::Message;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily,
};

use crate::batch_state::{self, BatchMeta};
use crate::buffer::{MetalBuffer, MtlBuffer};
use crate::device::MetalOccupancyInfo;
use crate::encoder_args::{
    BufferArg, CheckedBufferArg, check_buffer_args, set_buffer_arg, set_buffer_arg_at,
};
use crate::error::MetalError;
use crate::index_buffer::MetalIndexBuffer;
use crate::pool_pending;
use crate::tile::{self, OccupancyParams};

pub(crate) type MtlDevice = ProtocolObject<dyn MTLDevice>;
pub(crate) type MtlQueue = ProtocolObject<dyn MTLCommandQueue>;
type MtlCommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type MtlComputeEncoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

/// コマンドバッファ共有バッチ 1 個分の状態（イシュー #1017・
/// `docs/backend-metal-command-batching-design.md`）。
///
/// `encoder` は [`MetalContext::encode`] の複数回の呼び出しにまたがって
/// 使い回す（`MTLComputeCommandEncoder` は `endEncoding()` を呼ぶまで
/// 複数回の `dispatchThreadgroups_threadsPerThreadgroup` を受け付ける
/// ため、1 dispatch = 1 エンコーダの旧 `dispatch_sync` と異なり
/// バッチ内では 1 エンコーダを使い回してよい）。`in_flight` は dispatch
/// が参照した `MTLBuffer` を [`MetalContext::synchronize`] 完了まで
/// 生存させる保持列（呼び出し元が関数スコープを抜けても GPU 完了前に
/// drop されないようにする。設計文書 §3.4）。`tokens` は `encode` と
/// 同一ロック区間で登録された [`DispatchFailureCell`]（`tensor-core`）
/// で、`synchronize` が実行時エラーを検出した際にまとめて `set` する
/// （設計文書 §3.7 (2)。「encode 後に別 API で登録」方式は、その間に
/// 別スレッドの `synchronize` が割り込む競合があるため採らない）。
///
/// `cmd_buf`・`encoder` のラベルは、このバッチを開いた dispatch のラベル
/// （[`MetalContext::encode`] の「計測用ラベル」）。
struct Batch {
    cmd_buf: Retained<MtlCommandBuffer>,
    encoder: Option<Retained<MtlComputeEncoder>>,
    meta: BatchMeta,
    in_flight: Vec<Retained<MtlBuffer>>,
    tokens: Vec<DispatchFailureCell>,
    /// カーネル内の境界検査失敗を完了時に読むステータスバッファ列（イシュー #4365。
    /// [`MetalContext::encode_with_status`]）。`tokens` と同じく `encode` と同一ロック区間で登録し、
    /// `synchronize_observed` が `waitUntilCompleted` 後に読んで該当トークンだけへ失敗を set する。
    status_checks: Vec<StatusCheck>,
    /// status の束（R3。[`MetalContext::encode_with_status_at`] の削減ありが使う）。1 スロット 1 要素で、
    /// 0 で確保し、バッチの寿命のあいだ使い回さない。最初のスロット要求で作る。
    status_arena: Option<MetalBuffer>,
    /// `status_arena` の使用済みスロット数（次に渡すスロットの位置）。
    status_slots_used: usize,
}

/// テスト用: （コマンドバッファのラベル, エンコーダのラベル）。
#[cfg(test)]
type DebugLabels = (Option<String>, Option<String>);

/// [`Batch::status_checks`] の 1 要素。GPU が非 0 を書いたら `token` へ `InvalidArgument` を登録する。
struct StatusCheck {
    status: StatusSource,
    token: DispatchFailureCell,
    label: &'static str,
}

/// [`StatusCheck`] が読む status の置き場所。
enum StatusSource {
    /// 呼び出しごとの 1 要素バッファ。
    Owned(MetalIndexBuffer),
    /// 同じバッチの [`Batch::status_arena`] の要素位置。
    Slot(usize),
}

/// status の束の容量。スロットは dispatch 1 回に高々 1 個で、バッチはこの数で自動 flush する。
const STATUS_ARENA_LEN: usize = batch_state::MAX_DISPATCHES_PER_BATCH;
static STATUS_ARENA_ZEROS: [f32; STATUS_ARENA_LEN] = [0.0; STATUS_ARENA_LEN];

/// [`MetalContext::encode_with_status_at`] へ渡す status。
pub(crate) enum StatusArg {
    /// 呼び出しごとの 1 要素バッファ（0 初期化済み）。
    Owned(MetalIndexBuffer),
    /// 開いているバッチの status の束の 1 スロット（同じロック区間で割り当てる）。
    Slot,
}

/// encode のクロージャが status を結線する口（index は [`MetalContext::encode_with_status_at`] で決める）。
pub(crate) struct StatusBinding<'a>(StatusBind<'a>);

enum StatusBind<'a> {
    Whole(&'a MtlBuffer, usize),
    Slot(CheckedBufferArg<'a>),
}

impl StatusBinding<'_> {
    /// status を結線する（dispatch より前に呼ぶ）。
    pub(crate) fn bind(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        match &self.0 {
            StatusBind::Whole(buf, index) => set_buffer_arg(encoder, buf, *index),
            StatusBind::Slot(arg) => set_buffer_arg_at(encoder, arg),
        }
    }
}

/// [`MetalContext::encode_inner`] の status の受け取り方。
enum StatusReq {
    None,
    Owned(MetalIndexBuffer),
    Slot { index: usize },
}

// SAFETY: `MTLCommandBuffer`／`MTLComputeCommandEncoder`（objc2-metal
// 0.3.2）は `Send`／`Sync` を supertrait に持たない（Metal のスレッディング契約は
// 「同時アクセス不可」のみで、objc2-metal は直列化を静的に証明できないため保守的に
// 付けていない）。
// `Batch` は `MetalContext::batch`（`Mutex<BatchSlots>`）を介してのみ到達でき、
// `encode`／`flush`／`synchronize`／`Drop` の全経路が `Mutex` のロック下でのみ中身へ
// 触れる。この完全な直列化により、`Batch` が複数スレッド間を移動しても Metal 側の
// 「同時アクセス不可」契約に違反しないため、`Send` の付与は安全
// （`context_cache.rs::assert_send_sync` が `MetalContext: Send + Sync` を要求し、
// `Mutex<BatchSlots>: Sync` の成立に `Batch: Send` が必要）。
// 参照: `docs/backend-metal-command-batching-design.md` §0。
// `status_checks` の `StatusCheck` も同じ根拠: `DispatchFailureCell` と `&'static str`
// は自動で `Send` だが、`MetalIndexBuffer`（中身は `Retained<MTLBuffer>`。
// `dyn MTLBuffer` は `Send`／`Sync` でない）は本 `unsafe impl` に依存する（`in_flight`
// と同じ）。`StatusCheck` の push（`encode_inner`）・読み出し（`synchronize_observed`
// の `read_to_vec_u32`）・drop（同ループ末尾。`MetalContext::drop` も `synchronize`
// 経由）はすべて `batch` の `Mutex` のロック区間内で行い、`waitUntilCompleted()`
// 後の読み出しのため GPU 書き込みとも競合しない。`status_arena`（`MetalBuffer` の専有確保。中身は
// `Retained<MTLBuffer>`）も同じ根拠で、確保・結線・読み出し・drop をすべて同じロック区間内で行う。
unsafe impl Send for Batch {}

/// [`MetalContext::batch`] が保持する開いているバッチ・commit 済みで
/// 完了待ちのバッチ列。`Mutex` を介してのみアクセスされる（`Batch` の
/// SAFETY コメント参照）ため、フィールド自体に追加の同期は不要。
#[derive(Default)]
struct BatchSlots {
    /// まだ `commit()` していない、encode 中のバッチ（高々 1 個）。
    open: Option<Batch>,
    /// `commit()` 済みで `waitUntilCompleted()` 未実施のバッチ列
    /// （内部ヘルパ `flush_locked`（`encode` の自動 flush・`synchronize`
    /// から呼ばれる）が `open` から移す。複数回の flush が間に挟まると
    /// 2 個以上になりうる）。
    committed: Vec<Batch>,
    /// 保留中のプール返却列（イシュー #1021・設計文書 §3.3「Metal」）。
    /// `PooledMetalHandle::Drop`（`crate::pool`）が `open`／`committed`
    /// の有無を検査した**同一ロック区間内**でここへ push する（TOCTOU
    /// 回避。§3.5「Metal `pending_pool_returns` の排他制御」）。`Send`
    /// 境界は [`crate::pool::RawMetalBuffer`] が `Send`（`Batch` の
    /// SAFETY コメントと同種の根拠。objc2-metal 0.3.2 の `MTLBuffer`
    /// protocol が `Send + Sync` を supertrait に持つ）であるため
    /// `PendingReturns<RawMetalBuffer>` も自動的に `Send` になる。
    pending_pool_returns: pool_pending::PendingReturns<crate::pool::RawMetalBuffer>,
}

/// [`MetalContext::synchronize_with_gpu_timestamps`]（診断・ベンチ専用）が返す、
/// 完了したバッチ 1 個分の GPU タイムスタンプ。
///
/// `MTLCommandBuffer::GPUStartTime`/`GPUEndTime` は「ホスト時計上の秒数」
/// （`CFTimeInterval` = `f64`）で、未開始・完了通知未受領時は `0.0` を返す契約
/// （objc2-metal 0.3.2 生成コードのコメント）。診断側は `0.0` を「値なし」として
/// 扱いたいため、生値を持たず [`Self::from_raw`] で `None` へ正規化して保持する
/// （`0.0` を「ホスト時計の起点」と誤読して区間計算に使う事故を型で防ぐ）。
///
/// 可視性: `internal-diagnostics` feature（既定 OFF）限定の `pub`、既定ビルドでは
/// `pub(crate)`。クレート外の利用者が安全な公開 API だけで診断・ベンチ専用の内部
/// 到達手段を得ないようにするため（`backend-cuda` の `CudaDevice::context`/`stream`
/// と同じ懸念。`Cargo.toml` の feature コメント参照）。
/// `examples/gemm_transpose_route_ab_bench.rs` は別コンパイル単位のため
/// `required-features = ["internal-diagnostics"]`（`Cargo.toml`）経由でのみビルドできる。
/// 本番 `MetalContext::synchronize()` は本型を経由しない no-op オブザーバのままで、
/// 本番経路の挙動・FFI 呼び出し回数は変わらない（AC-2）。
#[cfg(feature = "internal-diagnostics")]
#[derive(Debug, Clone)]
pub struct BatchGpuTimestamps {
    gpu_start_secs: Option<f64>,
    gpu_end_secs: Option<f64>,
    /// バッチに記録されていたディスパッチのラベル列（`BatchMeta::
    /// labels`）。診断テスト・ベンチ側が「想定どおり 1 個の GEMM
    /// ディスパッチだけが載っていたか（singleton `cached_context()`
    /// への他ディスパッチ混入がないか）」を確認するために保持する。
    labels: Vec<&'static str>,
}

/// [`Self`] doc コメント参照。呼び出し元が `gemm_reuse_phase_diag_tests.rs`
/// 等の `#[cfg(test)]` 診断テストだけのため、feature 無効かつテストビルド
/// でのみ `pub(crate)` として存在させる（lib ビルドでは dead_code になる
/// ためコンパイルしない。イシュー #3003）。
#[cfg(all(test, not(feature = "internal-diagnostics")))]
#[derive(Debug, Clone)]
pub(crate) struct BatchGpuTimestamps {
    gpu_start_secs: Option<f64>,
    gpu_end_secs: Option<f64>,
    labels: Vec<&'static str>,
}

// 型（上の 2 分岐）が存在するビルドでのみ impl を出す（#3003）。
#[cfg(any(test, feature = "internal-diagnostics"))]
impl BatchGpuTimestamps {
    /// `0.0`（未開始／完了通知未受領）を `None` へ変換して保持する。
    fn from_raw(gpu_start_secs: f64, gpu_end_secs: f64, meta: &BatchMeta) -> Self {
        Self {
            gpu_start_secs: (gpu_start_secs != 0.0).then_some(gpu_start_secs),
            gpu_end_secs: (gpu_end_secs != 0.0).then_some(gpu_end_secs),
            labels: meta.labels().to_vec(),
        }
    }

    /// このバッチに記録されていたディスパッチのラベル列。
    pub fn labels(&self) -> &[&'static str] {
        &self.labels
    }

    /// `GPUEndTime - GPUStartTime`（秒）。両者が取得できた場合のみ
    /// `Some` を返す（`None` の伝播は呼び出し側の検証で検出する
    /// 設計。ファイル冒頭「GPU タイムスタンプ変種」参照）。
    pub fn kernel_gpu_secs(&self) -> Option<f64> {
        let start = self.gpu_start_secs?;
        let end = self.gpu_end_secs?;
        Some(end - start)
    }
}

/// Metal デバイスとコマンドキューを保持するハンドル。
///
/// [`crate::buffer::MetalBuffer`] の確保・[`MetalContext::dispatch_sync`]
/// の同期実行はいずれも本構造体が保持する `device` / `queue` を介して
/// 行う。TASK-1.8b（#39）以降のパイプライン構築・エンコーダ結線は
/// 本構造体を土台にして追加される想定であり、公開フィールドは持たせず
/// アクセサ（[`MetalContext::device`] / [`MetalContext::queue`]）経由に
/// 限定する。
///
/// TASK-11.2b（#68）で `caps`（[`DeviceCaps`]）を追加した。`MTLDevice::
/// supportsFamily(MTLGPUFamily::Apple7)` の判定結果を `new` 時に 1 回
/// キャッシュし、[`crate::gemm::MetalGemm::dispatch_backend_auto`] から
/// `fandhe_ai_tensor_core::dispatch::select_gemm_kernel` へそのまま渡せるようにする
/// （`docs/dispatch-rules-design.md` §2.1「判定タイミング: デバイス初期化
/// 時に 1 回」。ディスパッチ呼び出しごとに `supportsFamily` を再照会
/// しない）。
pub struct MetalContext {
    device: Retained<MtlDevice>,
    queue: Retained<MtlQueue>,
    caps: DeviceCaps,
    occupancy_params: Option<OccupancyParams>,
    /// SoC ブランド文字列（`crate::device::probe_soc_brand_string` の実測値。
    /// 例: `"Apple M4 Max"`）。`new` 時に 1 回だけ取得してキャッシュする。
    /// [`Self::verified_m4_max_gpu_core_count`] が `occupancy_params` の GPU コア数と
    /// 組み合わせ、M4 Max 実測厳密一致テーブルの適用可否判定に使う（GPU コア数
    /// だけでは機種〈例: M3 Max との 40 コア構成の混同〉を識別できないため）。
    soc_brand: Option<String>,
    /// コマンドバッファ共有バッチの状態（イシュー #1017）。
    /// [`MetalContext::encode`]／[`MetalContext::synchronize`]（内部
    /// ヘルパ `flush_locked` を含む）がこの `Mutex` を介してのみ
    /// アクセスする（[`Batch`] の SAFETY コメント参照）。
    batch: Mutex<BatchSlots>,
    /// イシュー #1099 診断用カウンタ（本番経路の判断には使わず、
    /// テスト・ベンチからバッチング効果を実測するためだけに存在する。
    /// `Relaxed` 加算のみで、ホットパスへの影響は 1 命令程度に留める。
    /// `Mutex<BatchSlots>` の外に置くのは、カウンタ読み出しがロックを
    /// 取らずに行えるようにするため（診断専用であり厳密な同時性は
    /// 要求しない）。[`Self::diagnostic_batch_counters`] 参照。
    diag_encode_calls: AtomicUsize,
    diag_command_buffers: AtomicUsize,
    diag_wait_until_completed: AtomicUsize,
    /// [`Self::synchronize_spin`] 系で spin により待ち始めた cb の数（`diag_wait_until_completed` と同じ粒度）。
    diag_spin_waits: AtomicUsize,
    /// spin が予算を超えて `waitUntilCompleted` へ切り替えた cb の数（`diag_spin_waits` の内数）。
    diag_spin_fallbacks: AtomicUsize,
    /// ホスト実体化の同期点（`memory.rs` の読み・書き）を spin で待つか（既定 false。
    /// [`Self::set_host_sync_spin`]）。`encode`／`synchronize*` 自体の挙動は変えない。
    host_sync_spin: AtomicBool,
}

/// 完了待ちの primitive（[`MetalContext::synchronize_observed`] が選ぶ）。待ったあとの確認は共通。
#[derive(Debug, Clone, Copy)]
enum WaitMode {
    /// `waitUntilCompleted`（既定）。
    Block,
    /// `status()` が `Completed`／`Error` になるまで spin する。`budget` は cb 1 個あたり。
    Spin { budget: Duration },
}

/// [`MetalContext::diagnostic_spin_counters`] が返す spin 待ちの診断カウンタ（テスト・診断専用）。
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpinCountersSnapshot {
    /// spin で待った cb の数（ループの反復数ではない）。
    pub spin_waits: usize,
    /// 予算超過で `waitUntilCompleted` に切り替えた cb の数（`spin_waits` の内数）。
    pub spin_fallbacks: usize,
}

/// [`MetalContext::diagnostic_batch_counters`] が返す、ある時点での
/// バッチング診断カウンタのスナップショット（イシュー #1099）。
///
/// テスト・診断専用であり、`facade` の公開 API 面（`docs/compat-api-scope.md`
/// §0「`facade` が唯一のサポートされる公開 API 面」）には含めない。
/// `lib.rs::__diagnostic_batch_counters_snapshot`（`#[doc(hidden)]`）
/// 経由で `backend-metal`／`facade` の実機ベンチ・回帰テストから
/// カウンタ差分を読む用途にのみ使う。
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchCountersSnapshot {
    /// [`MetalContext::encode`] の呼び出し回数（dispatch 1 回ごとに 1）。
    pub encode_calls: usize,
    /// 新規コマンドバッファ生成回数（`queue.commandBuffer()` の呼び出し
    /// 回数。バッチが開くたびに 1 回）。
    pub command_buffers: usize,
    /// `waitUntilCompleted()` の呼び出し回数（[`MetalContext::synchronize`]
    /// が完了待ちしたバッチの総数）。
    pub wait_until_completed: usize,
}

impl MetalContext {
    /// システムデフォルトの Metal デバイスを取得し、コマンドキューを
    /// 生成する。デバイスが見つからない・キュー生成に失敗した場合は
    /// [`MetalError`] を返す（PoC-v2-4 の `Option` 返しを型付きエラーへ
    /// 置き換え）。
    ///
    /// `MTLDevice::supportsFamily(MTLGPUFamily::Apple7)`（`simdgroup_matrix`
    /// 対応可否の判定材料。`docs/dispatch-rules-design.md` §2 表）もここで
    /// 1 回だけ評価し [`DeviceCaps`] へキャッシュする（[`Self::caps`]）。
    ///
    /// [`crate::tile::select_with_occupancy`]（イシュー #542）が使う
    /// occupancy 実機値（[`MetalOccupancyInfo::probe`]。GPU コア数は IOKit
    /// FFI・threadgroup memory 上限は `MTLDevice`）もここで 1 回だけ取得し
    /// [`OccupancyParams`] へ写像してキャッシュする（[`Self::occupancy_params`]）。
    /// ディスパッチ経路のホットパスに FFI を持ち込まないための設計（`caps`
    /// と同じ判断）。GPU コア数が取得不能（`None`）な場合は
    /// `occupancy_params` 自体を `None` にし、`select_with_occupancy` の
    /// fail-safe フォールバック（`params: None`）へ委ねる。
    pub fn new() -> Result<Self, MetalError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::DeviceUnavailable)?;
        let queue = device
            .newCommandQueue()
            .ok_or(MetalError::CommandQueueCreation)?;
        // `supportsFamily` は objc2-metal が safe メソッドとして提供する
        // （`MTLDevice.rs` 生成コードに `unsafe` プレフィックスなし。
        // `device.rs::probe_all` が同様に他の `MTLDevice` メソッドを
        // unsafe ブロックなしで呼んでいるのと同じ扱い）。判定失敗
        // （このメソッド自体は bool を返すため失敗はしないが、将来
        // API が変わり得ない前提を置かない）時は非対応（Apple7 未満）
        // 扱いに倒す fail-safe とする（§2.2）。
        let apple7_supported = device.supportsFamily(MTLGPUFamily::Apple7);
        let caps = DeviceCaps::metal(apple7_supported);

        let occupancy_info = MetalOccupancyInfo::probe(&device);
        let occupancy_params =
            occupancy_info
                .gpu_core_count
                .map(|gpu_core_count| OccupancyParams {
                    gpu_core_count,
                    max_threadgroup_memory_bytes: occupancy_info.max_threadgroup_memory_bytes,
                });

        let soc_brand = crate::device::probe_soc_brand_string();

        Ok(Self {
            device,
            queue,
            caps,
            occupancy_params,
            soc_brand,
            batch: Mutex::new(BatchSlots::default()),
            diag_encode_calls: AtomicUsize::new(0),
            diag_command_buffers: AtomicUsize::new(0),
            diag_wait_until_completed: AtomicUsize::new(0),
            diag_spin_waits: AtomicUsize::new(0),
            diag_spin_fallbacks: AtomicUsize::new(0),
            host_sync_spin: AtomicBool::new(false),
        })
    }

    /// イシュー #1099 診断用: 現時点までのバッチングカウンタ
    /// スナップショットを返す（`lib.rs::__diagnostic_batch_counters_snapshot`
    /// 経由でクレート外のテスト・ベンチから読む唯一の経路）。
    /// `Relaxed` で読むため、他スレッドの同時呼び出しと厳密には順序
    /// 保証しない（診断専用であり本番の正しさに影響しない）。
    #[doc(hidden)]
    pub fn diagnostic_batch_counters(&self) -> BatchCountersSnapshot {
        BatchCountersSnapshot {
            encode_calls: self.diag_encode_calls.load(Ordering::Relaxed),
            command_buffers: self.diag_command_buffers.load(Ordering::Relaxed),
            wait_until_completed: self.diag_wait_until_completed.load(Ordering::Relaxed),
        }
    }

    /// spin 待ち（[`Self::synchronize_spin`]）の診断カウンタ。`Relaxed` 読みで診断専用。
    #[doc(hidden)]
    pub fn diagnostic_spin_counters(&self) -> SpinCountersSnapshot {
        SpinCountersSnapshot {
            spin_waits: self.diag_spin_waits.load(Ordering::Relaxed),
            spin_fallbacks: self.diag_spin_fallbacks.load(Ordering::Relaxed),
        }
    }

    /// [`crate::buffer::MetalBuffer`] の確保・パイプライン構築
    /// （TASK-1.8b・#39 以降）から参照される Metal デバイスハンドル。
    pub fn device(&self) -> &MtlDevice {
        &self.device
    }

    /// `new` 時にキャッシュした occupancy 判定用実機値。
    /// [`crate::tile::select_with_occupancy`] が受け取る形へ写像済みだが、
    /// 本番ディスパッチ入口 [`crate::gemm::MetalGemm::dispatch_auto`] は M4 Max 実機で
    /// `select()` 比の非劣化確認が完了するまで `tile::select` を使い続けるため、
    /// 本値を渡さない（現状は `examples/gemm_bench.rs` の比較経路からのみ利用）。
    /// GPU コア数が取得不能なら `None`（`select_with_occupancy` 側の fail-safe で
    /// 形状のみの選択へ倒れる）。
    /// fail-safe フォールバックで形状のみの選択へ倒れる）。
    pub fn occupancy_params(&self) -> Option<OccupancyParams> {
        self.occupancy_params
    }

    /// M4 Max 実測厳密一致テーブル（`crate::tile` の `exact_match_cfg`）を適用して
    /// よいかを、`new` 時にキャッシュした GPU コア数と SoC ブランド文字列の両方から
    /// 検証する（`crate::tile::verify_m4_max` への委譲。GPU コア数だけでは機種
    /// 〈M3 Max との 40 コア構成の混同〉を一意に識別できないため）。
    /// 戻り値は [`crate::tile::VerifiedM4MaxGpuCoreCount`]（`verify_m4_max` からのみ
    /// 構築可能な opaque 型）で、`crate::gemm::MetalGemm::dispatch_auto` 等の本番
    /// ディスパッチ入口はこれをそのまま `tile::select_for_device` の
    /// `gpu_core_count` 引数へ渡す（未検証の GPU コア数でブランド照合を迂回することは
    /// 型上できない）。
    pub fn verified_m4_max_gpu_core_count(&self) -> Option<tile::VerifiedM4MaxGpuCoreCount> {
        tile::verify_m4_max(
            self.occupancy_params.map(|p| p.gpu_core_count),
            self.soc_brand.as_deref(),
        )
    }

    /// 厳密一致表を適用してよい検証済み機種（M4 Max／M4 無印 10 コア）を返す
    /// （イシュー #3206）。本番 f32 GEMM 入口は
    /// `tile::select_for_verified_device` へこの値を渡す。M4 Max の照合を先に
    /// 試すが、両条件は相互排他のため順序で結果は変わらない。
    pub fn verified_tile_table_device(&self) -> Option<tile::VerifiedTileTableDevice> {
        let cores = self.occupancy_params.map(|p| p.gpu_core_count);
        let brand = self.soc_brand.as_deref();
        tile::verify_m4_max(cores, brand)
            .map(tile::VerifiedTileTableDevice::M4Max)
            .or_else(|| {
                tile::verify_m4_base(cores, brand).map(tile::VerifiedTileTableDevice::M4Base)
            })
    }

    /// コマンドバッファ生成に使うコマンドキュー
    /// （TASK-1.8b・#39 のディスパッチ経路から参照される）。
    pub fn queue(&self) -> &MtlQueue {
        &self.queue
    }

    /// `new` 時にキャッシュした GPU family 判定結果
    /// （[`crate::gemm::MetalGemm::dispatch_backend_auto`] が
    /// `select_gemm_kernel` へ渡す `DeviceCaps`。TASK-11.2b・#68）。
    pub fn caps(&self) -> DeviceCaps {
        self.caps
    }

    /// バッチの `Mutex<BatchSlots>` をロックする共通ヘルパ。poison を
    /// panic させず [`MetalError::BatchStateUnavailable`] へ変換する
    /// （`context_cache.rs::on_poison` と同じ「本番経路で unwrap/expect
    /// を使わない」判断。`.claude/rules/coding-rust.md`）。
    fn lock_batch(
        &self,
        op: &'static str,
    ) -> Result<std::sync::MutexGuard<'_, BatchSlots>, MetalError> {
        self.batch
            .lock()
            .map_err(|_| MetalError::BatchStateUnavailable {
                detail: format!("{op}: batch mutex poisoned"),
            })
    }

    /// テスト専用: 現在開いている（未 commit の）バッチに登録済みの
    /// [`DispatchFailureCell`] 数を返す。`encode` が token を同一ロック区間で
    /// バッチへ登録することの検証に使う（イシュー #3218）。開いたバッチが
    /// 無ければ 0。
    #[cfg(test)]
    pub(crate) fn open_batch_token_count(&self) -> Result<usize, MetalError> {
        let slots = self.lock_batch("open_batch_token_count")?;
        Ok(slots.open.as_ref().map_or(0, |b| b.tokens.len()))
    }

    /// テスト専用: 開いているバッチのコマンドバッファとエンコーダのラベルを返す。
    /// 開いたバッチが無ければ `None`。
    #[cfg(test)]
    pub(crate) fn open_batch_debug_labels(&self) -> Result<Option<DebugLabels>, MetalError> {
        let slots = self.lock_batch("open_batch_debug_labels")?;
        Ok(slots.open.as_ref().map(|b| {
            (
                b.cmd_buf.label().map(|l| l.to_string()),
                b.encoder
                    .as_ref()
                    .and_then(|e| e.label())
                    .map(|l| l.to_string()),
            )
        }))
    }

    /// [`crate::pool::PooledMetalHandle::drop`] から呼ばれる、プールバッファ返却の
    /// GPU 完了待ち判定（設計文書 §3.3「Metal」・§3.5）。
    ///
    /// `BatchSlots` の同一ロック区間内で「`open`／`committed` バッチの有無の検査」と
    /// 「`pending_pool_returns` への追加（または即時返却）」を行う。検査後・追加前に
    /// 別スレッドが `synchronize()` で空の `pending_pool_returns` を drain する
    /// TOCTOU 競合を構造的に防ぐため（§3.5）。
    ///
    /// 判定ロジック（in-flight なら push＋`record_pending_return`、そうでなければ
    /// `Some` を返す）は `pool_pending::PendingReturns::defer_or_release`
    /// （`objc2` 型に触れない純粋ロジック）へ委譲する。即時返却経路（`Some`）は
    /// `Mutex<PoolCore<H>>` を要する `SizeClassPool::put` を呼ぶため、**ロックを
    /// 解放した後**に `pool_pending::put_all` へ渡す（§3.5「ロック順序規則」）。
    ///
    /// `lock_batch` が poison を検出した場合（本来到達しない異常系）は、返却対象の
    /// ハンドルをそのまま drop する（プールへ戻せないだけでメモリ安全性には影響
    /// しない。`Drop` から `Result` を返せないための縮退で、
    /// `crate::context_cache::on_poison` と同じ「panic させない」方針）。
    pub(crate) fn defer_pool_return(
        &self,
        entry: pool_pending::PendingReturn<crate::pool::RawMetalBuffer>,
    ) {
        let Ok(mut slots) = self.lock_batch("defer_pool_return") else {
            return;
        };
        let in_flight = slots.open.is_some() || !slots.committed.is_empty();
        let immediate = slots
            .pending_pool_returns
            .defer_or_release(in_flight, entry);
        drop(slots);
        if let Some(entry) = immediate {
            pool_pending::put_all(vec![entry]);
        }
    }

    /// ディスパッチ内容の記録（バッファ結線・エンコード）だけを行い、**待たない**
    /// （`docs/backend-metal-command-batching-design.md` §3）。
    ///
    /// 同一 [`MetalContext`] への連続した `encode` は、上限
    /// （[`batch_state::MAX_DISPATCHES_PER_BATCH`]）まで同一コマンドバッファ・
    /// 同一コンピュートエンコーダへ積まれる。GPU 完了を待つのは
    /// [`Self::synchronize`]（ホスト実体化時）のみ。
    ///
    /// - `resources`: 本 dispatch が参照する `MTLBuffer` 列。`synchronize()` が
    ///   完了するまで [`Batch::in_flight`] へ retain して生存させる（設計文書 §3.4・§2.5）。
    /// - `token`（`Some` の場合）: 本 dispatch を含むバッチが実行時エラーになった際に
    ///   [`fandhe_ai_tensor_core::DispatchFailureCell::set`] される。`encode` と
    ///   同一ロック区間で登録するので `synchronize` との競合は無い（設計文書 §3.7 (2)）。
    ///
    /// `commandBuffer()`／`computeCommandEncoder()` は autoreleased なオブジェクトを
    /// 返す。Rust バイナリには周囲の autorelease pool が無いため、`autoreleasepool`
    /// で囲まないと `encode` のたびに一時オブジェクトがプロセス寿命分蓄積する。
    ///
    /// # 計測用ラベル
    ///
    /// Metal System Trace 上で呼び出し元を識別できるよう、コマンドバッファと
    /// コンピュートエンコーダに `label` を付ける。付与は常時有効で、同期回数・
    /// dispatch 内容は変えない。
    ///
    /// - バッチを開いた `encode`（flush・`synchronize` 後の最初、または 256 件の
    ///   自動 flush 後の最初）の `label` が、そのバッチのコマンドバッファと
    ///   エンコーダ双方のラベルになる。
    /// - 同じバッチへ後から積んだ dispatch の `label` は両ラベルへ反映しない
    ///   （dispatch ごとのラベルは `BatchMeta::labels` に残る）。
    pub(crate) fn encode<F>(
        &self,
        label: &'static str,
        resources: &[&MtlBuffer],
        token: Option<&DispatchFailureCell>,
        encode_fn: F,
    ) -> Result<(), MetalError>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.encode_inner(label, resources, token, StatusReq::None, |encoder, _| {
            encode_fn(encoder)
        })
    }

    /// [`Self::encode`] に、カーネル内の境界検査失敗の通知先（`status`）を加えた版（イシュー #4365）。
    ///
    /// `encode` のコマンドバッファ失敗検出だけでは、「実行は成功したがカーネルが不正入力を検出した」
    /// 場合（CE の不正 target 等）をトークンへ登録できない。`status` は GPU が非 0 を書く 1 要素の
    /// バッファで、`token` と同一ロック区間でバッチへ登録され、`synchronize` が完了待ちの後に読んで
    /// 非 0（または読めない）なら**その `token` だけ**へ `InvalidArgument` を set する。
    /// `synchronize()` 自体は `Ok` のまま（GPU 実行は成功しており、同じバッチの無関係な呼び出し元を
    /// 失敗させない）。`encode_fn` には `status` の生バッファを渡す（結線は呼び出し側）。
    /// 所有権は値渡しで、バッチが完了時検査まで保持する（`Rc`／`Arc` は使わない）。
    pub(crate) fn encode_with_status<F>(
        &self,
        label: &'static str,
        resources: &[&MtlBuffer],
        token: &DispatchFailureCell,
        status: MetalIndexBuffer,
        encode_fn: F,
    ) -> Result<(), MetalError>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>, &MtlBuffer),
    {
        // クロージャへ渡す参照用に生バッファを retain して保持する（`status` 本体はバッチへ移す）。
        let raw = status.raw().retain();
        self.encode_inner(
            label,
            resources,
            Some(token),
            StatusReq::Owned(status),
            move |encoder, _| encode_fn(encoder, &raw),
        )
    }

    /// [`Self::encode_with_status`] の、status を結線する index を先に受け取る版（再生の部品が使う）。
    ///
    /// - `StatusArg::Owned`: 従来と同じ呼び出しごとのバッファを `status_index` へ結線する。
    /// - `StatusArg::Slot`: 開いているバッチの status の束（0 で確保・使い回さない）の 1 要素を、同じロック区間で
    ///   割り当てて offset 付きで結線する。完了時の判定と失敗の登録先（その `token` だけ）は `Owned` と同じ。
    /// - `encode_fn` は受け取った [`StatusBinding::bind`] を dispatch より前に呼ぶ。
    pub(crate) fn encode_with_status_at<F>(
        &self,
        label: &'static str,
        resources: &[&MtlBuffer],
        token: &DispatchFailureCell,
        (status, status_index): (StatusArg, usize),
        encode_fn: F,
    ) -> Result<(), MetalError>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>, &StatusBinding<'_>),
    {
        match status {
            StatusArg::Owned(status) => {
                let raw = status.raw().retain();
                self.encode_inner(
                    label,
                    resources,
                    Some(token),
                    StatusReq::Owned(status),
                    move |encoder, _| {
                        encode_fn(
                            encoder,
                            &StatusBinding(StatusBind::Whole(&raw, status_index)),
                        );
                    },
                )
            }
            StatusArg::Slot => {
                // `encode_inner` は Slot 要求に必ず結線を渡す。崩れたら dispatch を省いたまま成功にせず Err にする。
                let unbound = std::cell::Cell::new(false);
                let unbound_ref = &unbound;
                self.encode_inner(
                    label,
                    resources,
                    Some(token),
                    StatusReq::Slot {
                        index: status_index,
                    },
                    move |encoder, binding| match binding {
                        Some(b) => encode_fn(encoder, b),
                        None => unbound_ref.set(true),
                    },
                )?;
                if unbound.get() {
                    return Err(MetalError::BatchStateUnavailable {
                        detail: "encode_with_status_at: status slot binding missing".to_string(),
                    });
                }
                Ok(())
            }
        }
    }

    /// [`Self::encode`]／[`Self::encode_with_status`] の共有本体（ロック区間・自動 flush・
    /// 診断カウンタは従来の `encode` と同一）。
    fn encode_inner<F>(
        &self,
        label: &'static str,
        resources: &[&MtlBuffer],
        token: Option<&DispatchFailureCell>,
        status: StatusReq,
        encode_fn: F,
    ) -> Result<(), MetalError>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>, Option<&StatusBinding<'_>>),
    {
        autoreleasepool(|_pool| {
            let mut slots = self.lock_batch("encode")?;

            // イシュー #1099 診断カウンタ: この `encode` 呼び出し自体を
            // 1 カウントする（`batch.meta.record_dispatch` と対応する
            // 呼び出し回数。バッチング効果の実測に使う。本番の正しさ
            // には影響しない `Relaxed` 加算）。
            self.diag_encode_calls.fetch_add(1, Ordering::Relaxed);

            if slots.open.is_none() {
                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or(MetalError::CommandBufferCreation)?;
                cmd_buf.setLabel(Some(&NSString::from_str(label)));
                // イシュー #1099 診断カウンタ: 新規コマンドバッファ生成の
                // たびに 1 カウントする（バッチが開くたび = 1 回）。
                self.diag_command_buffers.fetch_add(1, Ordering::Relaxed);
                slots.open = Some(Batch {
                    cmd_buf,
                    encoder: None,
                    meta: BatchMeta::new(),
                    in_flight: Vec::new(),
                    tokens: Vec::new(),
                    status_checks: Vec::new(),
                    status_arena: None,
                    status_slots_used: 0,
                });
            }
            // 直前で `is_none()` なら新規構築し `Some` にしたばかりであり、
            // 到達直後に `None` へ戻す経路はこの関数内に存在しない。
            // ただし `.claude/rules/coding-rust.md`「本番経路で
            // unwrap/expect を使わない」に従い、万一の到達不能パスも
            // panic ではなく型付きエラー（`BatchStateUnavailable`）で
            // 呼び出し元へ伝える。
            let batch = slots
                .open
                .as_mut()
                .ok_or_else(|| MetalError::BatchStateUnavailable {
                    detail: "encode: open batch missing immediately after construction".to_string(),
                })?;

            if batch.encoder.is_none() {
                let encoder = batch
                    .cmd_buf
                    .computeCommandEncoder()
                    .ok_or(MetalError::ComputeEncoderCreation)?;
                encoder.setLabel(Some(&NSString::from_str(label)));
                batch.encoder = Some(encoder);
            }
            // スロットは encode より前に割り当てる（失敗なら何も積まずに返す）。
            let slot = match &status {
                StatusReq::Slot { .. } => Some(self.take_status_slot(batch)?),
                _ => None,
            };
            let encoder =
                batch
                    .encoder
                    .as_ref()
                    .ok_or_else(|| MetalError::BatchStateUnavailable {
                        detail: "encode: encoder missing immediately after construction"
                            .to_string(),
                    })?;

            match (&status, slot, batch.status_arena.as_ref()) {
                (StatusReq::Slot { index }, Some(slot), Some(arena)) => {
                    let arg = BufferArg {
                        buf: arena,
                        offset_elems: slot,
                        numel: 1,
                        elem_size: 4,
                        writable: true,
                        index: *index,
                    };
                    let mut checked = check_buffer_args(&[arg]).map_err(|e| {
                        MetalError::BatchStateUnavailable {
                            detail: format!("encode: status slot rejected: {e:?}"),
                        }
                    })?;
                    let arg = checked
                        .pop()
                        .ok_or_else(|| MetalError::BatchStateUnavailable {
                            detail: "encode: status slot check returned nothing".to_string(),
                        })?;
                    encode_fn(encoder, Some(&StatusBinding(StatusBind::Slot(arg))));
                }
                (StatusReq::Slot { .. }, _, _) => {
                    return Err(MetalError::BatchStateUnavailable {
                        detail: "encode: status arena missing after slot allocation".to_string(),
                    });
                }
                _ => encode_fn(encoder, None),
            }

            batch
                .in_flight
                .extend(resources.iter().map(|buf| buf.retain()));
            if let Some(token) = token {
                batch.tokens.push(token.clone());
            }
            let source = match (status, slot) {
                (StatusReq::Owned(status), _) => Some(StatusSource::Owned(status)),
                (StatusReq::Slot { .. }, Some(slot)) => Some(StatusSource::Slot(slot)),
                _ => None,
            };
            if let (Some(status), Some(token)) = (source, token) {
                batch.status_checks.push(StatusCheck {
                    status,
                    token: token.clone(),
                    label,
                });
            }
            batch.meta.record_dispatch(label);

            if batch.meta.should_auto_flush() {
                self.flush_locked(&mut slots);
            }
            Ok(())
        })
    }

    /// `batch` の status の束から次のスロット（要素位置）を割り当てる。束が無ければ 0 で作る。
    /// バッチのロック区間内で呼ぶ（専有確保のためプール・バッチのロックを取らない）。
    fn take_status_slot(&self, batch: &mut Batch) -> Result<usize, MetalError> {
        if batch.status_slots_used >= STATUS_ARENA_LEN {
            return Err(MetalError::BatchStateUnavailable {
                detail: "encode: status arena exhausted".to_string(),
            });
        }
        if batch.status_arena.is_none() {
            batch.status_arena = Some(MetalBuffer::new_with_data(self, &STATUS_ARENA_ZEROS)?);
            crate::replay_encode_runtime::record_small_buffers(1);
        }
        let slot = batch.status_slots_used;
        batch.status_slots_used += 1;
        Ok(slot)
    }

    /// 開いているバッチがあれば `endEncoding()` + `commit()` する
    /// （**待たない**）。`slots.open` を `slots.committed` へ移し、後続の
    /// `encode` は新しいコマンドバッファから開始する。
    ///
    /// [`batch_state::BatchMeta::should_auto_flush`] が
    /// [`batch_state::MAX_DISPATCHES_PER_BATCH`] 到達を検出した際の安全弁
    /// （[`Self::encode`] から呼ばれる）、および [`Self::synchronize`] が
    /// 「まず全ての未 commit 分を commit してから待つ」ために呼ぶ内部
    /// ヘルパ。呼び出し元は `self.batch` を既にロック済みであることが
    /// 前提（デッドロック回避のため `&mut BatchSlots` を直接受け取る）。
    fn flush_locked(&self, slots: &mut BatchSlots) {
        if let Some(mut batch) = slots.open.take() {
            if let Some(encoder) = batch.encoder.take() {
                encoder.endEncoding();
            }
            batch.cmd_buf.commit();
            slots.committed.push(batch);
        }
    }

    /// 開いているバッチを commit する（**待たない**。イシュー #5007）。
    ///
    /// 後続のホスト処理と GPU 実行を重ねるための入口。完了待ち・エラー伝播・token 解決は
    /// 従来どおり次の `synchronize*` が committed 側から行う。同期点ではない。
    /// `flush_locked` を直接呼ぶ経路は `encode` の pool で覆われないため、自前で
    /// `autoreleasepool` を張る。
    pub fn commit_open_batch(&self) -> Result<(), MetalError> {
        autoreleasepool(|_pool| {
            let mut slots = self.lock_batch("commit_open_batch")?;
            self.flush_locked(&mut slots);
            Ok(())
        })
    }

    /// 開いている・commit 済みの全バッチを `waitUntilCompleted()` で完了させ、
    /// 実行時エラーがあれば返す。ホスト実体化時に呼ぶ唯一の同期点
    /// （`memory.rs::download_inner`／`zero_fill`・`Self::dispatch_sync`・`Drop`
    /// から呼ばれる。設計文書 §3.5）。
    ///
    /// - 開いているバッチはまず `flush_locked` で commit してから待つ。
    /// - 複数バッチにまたがって失敗した場合は全バッチの登録済みトークンへ伝播
    ///   したうえで最初のエラーを返す（`.claude/rules/security.md` A08。
    ///   1 個のエラーで打ち切って残りの失敗を検出し損なわない）。
    /// - `self.batch` のロックは `waitUntilCompleted` の間も保持する。
    ///   他スレッドの `encode`／`synchronize` はこの間ブロックされる
    ///   （正しさ優先の設計判断。設計文書 §3.5「同時実行の扱い」）。
    /// - `waitUntilCompleted()`／`status()`／`error()` は autoreleased な
    ///   オブジェクトを返しうる。`encode` 経由の `flush_locked` は `encode` 側の
    ///   `autoreleasepool` で覆われるが、本メソッドを直接呼ぶ経路は覆われないため、
    ///   ここで独自に `autoreleasepool` を張らないとプロセス寿命分蓄積する。
    ///
    /// 本番経路は `Self::synchronize_observed`（private）を no-op オブザーバで
    /// 呼ぶ薄いラッパー。
    pub fn synchronize(&self) -> Result<(), MetalError> {
        self.synchronize_observed(false, WaitMode::Block, |_cmd_buf, _meta| {})
    }

    /// [`Self::synchronize`] と同じ完了保証・エラー伝播で、待ちだけを spin に替えた opt-in 版
    /// （設計記録 `docs/metal-replay-wait-spin-design.md` 段階 1）。
    ///
    /// - 各 cb の `status()` が `Completed`／`Error` になるまで spin し、確認の尾は `synchronize` と共通。
    /// - cb 1 個あたり 20 ms の予算を超えたら `waitUntilCompleted` へ切り替える。失敗でも成功の推定でもない。
    /// - ロックは待ちの間保持し、spin 中は 1 core を使い切る。カウンタは [`Self::diagnostic_spin_counters`]。
    pub fn synchronize_spin(&self) -> Result<(), MetalError> {
        self.synchronize_spin_with_budget(batch_state::SPIN_DEFAULT_BUDGET)
    }

    /// [`Self::synchronize_spin`] の予算指定版（`Duration::ZERO` ならフォールバックの試験ができる）。
    #[doc(hidden)]
    pub fn synchronize_spin_with_budget(&self, budget: Duration) -> Result<(), MetalError> {
        self.synchronize_observed(false, WaitMode::Spin { budget }, |_cmd_buf, _meta| {})
    }

    /// `memory.rs` の同期点用に spin の有効・無効を切り替える（プロセス共有 context 単位）。
    /// 無効（既定）では [`Self::synchronize_host`] は [`Self::synchronize`] と同じ。
    #[doc(hidden)]
    pub fn set_host_sync_spin(&self, enabled: bool) {
        self.host_sync_spin.store(enabled, Ordering::Relaxed);
    }

    /// [`Self::set_host_sync_spin`] の現在値。
    #[doc(hidden)]
    pub fn host_sync_spin(&self) -> bool {
        self.host_sync_spin.load(Ordering::Relaxed)
    }

    /// ホスト実体化の同期点（`memory.rs`）の待ち。spin 無効なら [`Self::synchronize`]、有効なら
    /// [`Self::synchronize_spin`]。完了保証・エラー伝播はどちらも同じ。
    pub(crate) fn synchronize_host(&self) -> Result<(), MetalError> {
        if self.host_sync_spin() {
            self.synchronize_spin()
        } else {
            self.synchronize()
        }
    }

    /// [`Self::synchronize_host`] の [`Self::synchronize_coalesced`] 版（`download_many` 用）。
    pub(crate) fn synchronize_host_coalesced(&self) -> Result<(), MetalError> {
        let wait = if self.host_sync_spin() {
            WaitMode::Spin {
                budget: batch_state::SPIN_DEFAULT_BUDGET,
            }
        } else {
            WaitMode::Block
        };
        self.synchronize_observed(true, wait, |_cmd_buf, _meta| {})
    }

    /// [`Self::synchronize`] と同じ完了保証・エラー伝播で、複数のコマンドバッファに分かれた
    /// バッチの `waitUntilCompleted()` を**最後の 1 個に集約**する版（イシュー #4376。
    /// `MemoryOps::download_many` 専用。決定記録 `docs/compat-gpu-fit-entry-decision.md` §12 の
    /// 「正常終了時のホスト待ち ≤ 1」。256 ディスパッチごとの自動 flush で 1 回の読み出しが複数の
    /// コマンドバッファに分かれても待ちを 1 回に保つ）。
    ///
    /// 同一キューのコマンドバッファは commit 順に完了するため、最後の 1 個の完了後に先行分の
    /// `status()` を読む。先行分が未完了（`Completed`／`Error` 以外）と観測された場合に限り、その
    /// 分だけ従来どおり `waitUntilCompleted()` する（順序前提が崩れても完了とエラー伝播は
    /// `synchronize` と同じ。待ちの回数だけが増える）。既存の `synchronize` の挙動・待ち回数は不変。
    pub fn synchronize_coalesced(&self) -> Result<(), MetalError> {
        self.synchronize_observed(true, WaitMode::Block, |_cmd_buf, _meta| {})
    }

    /// [`Self::synchronize`] の本体（イシュー #1276 で切り出し）。
    /// 完了したバッチごとに `observe` を 1 回呼ぶ点のみが違い、それ
    /// 以外のロック区間・エラー集約・`pending_pool_returns` 合流順序は
    /// 従来の `synchronize` と完全に同一。
    ///
    /// `observe` はバッチ 1 個につき `waitUntilCompleted()`＋`status()`
    /// 判定の直後・`batch`（`in_flight` retain 列を含む）が drop される
    /// 直前に、`self.batch` のロックを保持したまま呼ばれる（`Batch:
    /// Send` の SAFETY コメントが要求する「`Mutex` 下でのみ `Batch` へ
    /// 触れる」不変条件を維持したまま診断値を読む）。GPU タイムスタンプ
    /// 変種（`gemm_reuse_phase_diag_tests.rs::synchronize_with_gpu_
    /// timestamps`）が `MTLCommandBuffer::GPUStartTime`/`GPUEndTime` を
    /// ここから読む。本番 `synchronize()` は no-op オブザーバを渡すため
    /// 追加の FFI 呼び出しはゼロ（AC-2 の性能非後退根拠）。
    fn synchronize_observed<F>(
        &self,
        coalesce: bool,
        wait: WaitMode,
        mut observe: F,
    ) -> Result<(), MetalError>
    where
        F: FnMut(&MtlCommandBuffer, &BatchMeta),
    {
        autoreleasepool(|_pool| {
            let mut slots = self.lock_batch("synchronize")?;
            self.flush_locked(&mut slots);
            let batches = std::mem::take(&mut slots.committed);

            let mut first_error: Option<MetalError> = None;
            let batch_count = batches.len();
            // `coalesce`（`synchronize_coalesced`）: 最後のバッチだけを先に待つ。
            if coalesce && let Some(last) = batches.last() {
                self.wait_command_buffer(&last.cmd_buf, wait);
            }
            for (index, batch) in batches.into_iter().enumerate() {
                let already_waited = coalesce && index + 1 == batch_count;
                // 集約時の先行バッチは完了済み（`Completed`／`Error`）なら待たない。未完了なら従来どおり待つ。
                let skip_wait = already_waited
                    || (coalesce
                        && matches!(
                            batch.cmd_buf.status(),
                            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                        ));
                if !skip_wait {
                    self.wait_command_buffer(&batch.cmd_buf, wait);
                }
                if batch.cmd_buf.status() == MTLCommandBufferStatus::Error {
                    let message = batch
                        .cmd_buf
                        .error()
                        .map(|error| error.localizedDescription().to_string())
                        .unwrap_or_else(|| {
                            "no NSError attached to failed command buffer".to_string()
                        });
                    let formatted =
                        batch_state::format_failure_message(batch.meta.labels(), &message);
                    batch_state::propagate_failure(&batch.tokens, &formatted);
                    if first_error.is_none() {
                        first_error =
                            Some(MetalError::CommandBufferExecutionFailed { message: formatted });
                    }
                } else {
                    // イシュー #4365: コマンドバッファが成功したときだけステータスを読む（失敗時は
                    // 内容が不定）。待ちの後は終端状態（`Completed`）を確認済みで GPU 書き込みは完了している。
                    // 非 0・長さ 0 は fail-closed で当該トークンだけへ失敗を登録し、`first_error` は
                    // 変えない（`synchronize()` は Ok のまま）。
                    let arena = batch
                        .status_checks
                        .iter()
                        .any(|c| matches!(c.status, StatusSource::Slot(_)))
                        .then(|| batch.status_arena.as_ref().map(MetalBuffer::read_to_vec))
                        .flatten();
                    for check in &batch.status_checks {
                        // 束が読めない・範囲外のスロットは空（＝失敗扱い）にする。
                        let values = match &check.status {
                            StatusSource::Owned(status) => status.read_to_vec_u32(),
                            StatusSource::Slot(i) => arena
                                .as_ref()
                                .and_then(|a| a.get(*i))
                                .map(|v| vec![v.to_bits()])
                                .unwrap_or_default(),
                        };
                        batch_state::apply_status_check(&check.token, check.label, &values);
                    }
                }
                // 診断オブザーバ（イシュー #1276）: `waitUntilCompleted()`
                // 完了・エラー判定後・`batch` drop 前に呼ぶ（GPU 実行が
                // 完了済みのタイムスタンプを読める最後の地点）。
                observe(&batch.cmd_buf, &batch.meta);
                // `batch`（`in_flight` の retain 列を含む）はこのループの
                // 末尾で drop される。GPU 実行は待ちの後（終端状態の確認後）の
                // 時点で完了済みのため、ここで解放してよい。
            }

            // フェーズ (i) の合流（イシュー #1021・設計文書 §3.3
            // 「Metal」）: `waitUntilCompleted()` 完了後、**`Ok`／`Err`
            // いずれで復帰する場合も**、`pending_pool_returns` を
            // `BatchSlots` の同一ロック区間内で `drain_for_merge` して
            // から `put_all_merged`（`SizeClassPool::put_merged` が
            // `pending_return_bytes` の減算とフリーリスト挿入・総量
            // 上限判定を単一ロック区間内で行う。`Mutex<PoolCore<H>>` を
            // 要するため、ここでロックを解放した後に呼ぶ。§3.5「ロック
            // 順序規則」）する。合流はフェーズ (i) 自体が担う入出金で
            // あり「解放処理」ではないため、`first_error` の有無に
            // 関わらず必ず実行する。
            let drained = slots.pending_pool_returns.drain_for_merge();
            drop(slots);
            // 合流経路は `put_all_merged`（`SizeClassPool::put_merged`）を使う。
            // `drain_for_merge` 由来のエントリは `record_pending_return` 済みのため、
            // `put_all`（即時返却専用）へ渡すと対の減算が呼ばれず
            // `pending_return_bytes` が恒久的に高止まりする。
            pool_pending::put_all_merged(drained);

            match first_error {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })
    }

    /// `cmd_buf` の完了（`Completed`／`Error`）まで待つ。呼び出し後の確認は呼び出し元が行う。
    ///
    /// - `Block`: `waitUntilCompleted()` 1 回（`diag_wait_until_completed` を 1 加算）。
    /// - `Spin`: 終端状態まで spin。予算超過なら `Block` と同じ待ちへ切り替え、`diag_wait_until_completed` と
    ///   `diag_spin_fallbacks` を加算する。いずれの腕も `DeviceWait` の計測区間で囲む。
    fn wait_command_buffer(&self, cmd_buf: &MtlCommandBuffer, wait: WaitMode) {
        let diag = fandhe_ai_tensor_core::diag_timer::start(
            fandhe_ai_tensor_core::diag_timer::DiagKind::DeviceWait,
        );
        match wait {
            WaitMode::Block => self.block_until_completed(cmd_buf),
            WaitMode::Spin { budget } => {
                self.diag_spin_waits.fetch_add(1, Ordering::Relaxed);
                let started = Instant::now();
                let outcome = batch_state::spin_until(
                    || {
                        matches!(
                            cmd_buf.status(),
                            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                        )
                    },
                    || started.elapsed(),
                    budget,
                    batch_state::SPIN_CLOCK_CHECK_INTERVAL,
                );
                if outcome == batch_state::SpinOutcome::BudgetExceeded {
                    self.diag_spin_fallbacks.fetch_add(1, Ordering::Relaxed);
                    self.block_until_completed(cmd_buf);
                }
            }
        }
        fandhe_ai_tensor_core::diag_timer::finish(diag, 0);
    }

    /// `waitUntilCompleted()` を呼び、診断カウンタ（イシュー #1099。呼び出し回数）を 1 加算する。
    fn block_until_completed(&self, cmd_buf: &MtlCommandBuffer) {
        cmd_buf.waitUntilCompleted();
        self.diag_wait_until_completed
            .fetch_add(1, Ordering::Relaxed);
    }

    /// 診断・ベンチ専用: [`Self::synchronize_observed`] を GPU タイムスタンプ収集
    /// オブザーバで呼び、完了した各バッチの [`BatchGpuTimestamps`] を呼ばれた順に返す。
    ///
    /// `gemm_reuse_phase_diag_tests.rs` が `commit_wait` 区間内の純カーネル専有時間を
    /// 分離するために使い、`examples/gemm_transpose_route_ab_bench.rs`
    /// （`--gpu-timestamps` opt-in）がラウンド別の純カーネル時間と host 側時間の
    /// 分離に使う。本番 `synchronize()` は no-op オブザーバのままで、本メソッドの
    /// 可視性ゲートは本番経路の FFI 呼び出し回数・挙動を変えない（AC-2）。
    ///
    /// 可視性: `internal-diagnostics` feature（既定 OFF）限定の `pub`、既定ビルドでは
    /// `pub(crate)`（理由は [`BatchGpuTimestamps`] の doc 冒頭。`backend-cuda` の
    /// `CudaDevice::context`/`stream` と同型の 2 分岐で、実体は
    /// [`Self::synchronize_with_gpu_timestamps_impl`] へ共有する）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn synchronize_with_gpu_timestamps(&self) -> Result<Vec<BatchGpuTimestamps>, MetalError> {
        self.synchronize_with_gpu_timestamps_impl()
    }

    /// [`Self::synchronize_with_gpu_timestamps`] doc コメント参照。
    /// 呼び出し元は `#[cfg(test)]` 診断テストだけのため、feature 無効かつ
    /// テストビルドでのみ `pub(crate)` として存在させる（イシュー #3003）。
    #[cfg(all(test, not(feature = "internal-diagnostics")))]
    pub(crate) fn synchronize_with_gpu_timestamps(
        &self,
    ) -> Result<Vec<BatchGpuTimestamps>, MetalError> {
        self.synchronize_with_gpu_timestamps_impl()
    }

    /// [`Self::synchronize_with_gpu_timestamps`] の実体（可視性ゲートの
    /// 両分岐から共有する。イシュー #1259）。上記ラッパーが存在する
    /// ビルド（テスト／feature 有効）でのみコンパイルする（#3003）。
    #[cfg(any(test, feature = "internal-diagnostics"))]
    fn synchronize_with_gpu_timestamps_impl(&self) -> Result<Vec<BatchGpuTimestamps>, MetalError> {
        let mut collected = Vec::new();
        let result = self.synchronize_observed(false, WaitMode::Block, |cmd_buf, meta| {
            // SAFETY ではなく単純な safe メソッド呼び出し: `GPUStartTime`/
            // `GPUEndTime`（objc2-metal =0.3.2 生成コード
            // `MTLCommandBuffer.rs:407-416`）は `unsafe fn` ではない
            // （`unsafe(method_family = none)` 属性はコード生成マクロの
            // 内部注釈であり呼び出し側に `unsafe` を要求しない）。
            // `CFTimeInterval = c_double`（`objc2-core-foundation`
            // `CFDate.rs`）で `f64` と同値。未開始／完了通知未受領時は
            // 0.0 を返す契約（Apple ドキュメント。生成コードのコメント
            // 参照）ため `BatchGpuTimestamps::from_raw` で `None` へ
            // 変換する。
            let gpu_start = cmd_buf.GPUStartTime();
            let gpu_end = cmd_buf.GPUEndTime();
            collected.push(BatchGpuTimestamps::from_raw(gpu_start, gpu_end, meta));
        });
        result.map(|()| collected)
    }

    /// コンピュートエンコーダを生成し `encode_fn` にディスパッチ内容の
    /// 記録を委ね、即座に完了を待つ同期実行ヘルパ（イシュー #1017 で
    /// `encode` + [`Self::synchronize`] の薄いラッパーへ変更した。
    /// シグネチャ・戻り値の意味は不変であり既存呼び出し元
    /// （`gemm.rs`／`elementwise.rs`／`rmsnorm.rs`／`softmax.rs`）は無
    /// 変更のまま動作する）。同期方式は PoC-v2-4 の計測境界
    /// （`GemmCase::dispatch`）と同一にし、v1 系と揃える（バックエンド間
    /// 比較の計測条件を崩さないため）。
    ///
    /// ラベルは `"dispatch_sync"` 固定のため、trace 上では呼び出し元を区別できない。
    ///
    /// `resources` を渡さない（`&[]`）のは、このバッファ列が
    /// `synchronize()` 完了まで呼び出し元の関数スコープで生存する契約
    /// （呼び出し元が `dispatch_sync` の戻り待ちを行う）ため、
    /// `in_flight` による追加の生存延長が不要なため
    /// （`sgd.rs::MetalSgd::run` が `Self::encode` を直接使う際は
    /// `param`／`grad`／`velocity` を渡す点と対照的）。
    pub fn dispatch_sync<F>(&self, encode_fn: F) -> Result<(), MetalError>
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        self.encode("dispatch_sync", &[], None, encode_fn)?;
        self.synchronize()
    }
}

impl Drop for MetalContext {
    /// プロセス終了・スイートキャッシュ解放時に、開いている・commit 済み
    /// のバッチを `synchronize()` 相当で完了させる（イシュー #1017・
    /// 設計文書 §3.5「同期点」表）。`Drop` からは `Result` を返せない
    /// ため、失敗（GPU fault 等）はここでは伝播せず無視する: `Drop` 時点
    /// で呼び出し元は既に結果を受け取れない一方、GPU 側のコマンド
    /// バッファ実行自体は本メソッドを呼ばなくても最終的に完了する
    /// （破棄後もハンドルが握っていた in-flight バッファの解放を
    /// 妨げないための best-effort な後始末であり、`unwrap`/`expect` の
    /// ような panic 経路ではない）。
    fn drop(&mut self) {
        let _ = self.synchronize();
    }
}

#[cfg(test)]
mod debug_label_tests {
    use super::*;

    fn labels(ctx: &MetalContext) -> (Option<String>, Option<String>) {
        ctx.open_batch_debug_labels()
            .expect("lock")
            .expect("open batch")
    }

    fn noop(label: &'static str, ctx: &MetalContext) {
        ctx.encode(label, &[], None, |_| {}).expect("encode");
    }

    fn both(l: &str) -> (Option<String>, Option<String>) {
        (Some(l.to_string()), Some(l.to_string()))
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn batch_label_is_first_dispatch_label() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        let before = ctx.diagnostic_batch_counters();
        noop("label_a", &ctx);
        noop("label_b", &ctx);
        assert_eq!(labels(&ctx), both("label_a"));
        let after = ctx.diagnostic_batch_counters();
        assert_eq!(after.command_buffers - before.command_buffers, 1);
        assert_eq!(after.encode_calls - before.encode_calls, 2);
        assert_eq!(after.wait_until_completed, before.wait_until_completed);
        ctx.synchronize().expect("sync");
        assert!(ctx.open_batch_debug_labels().expect("lock").is_none());
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn new_batch_after_synchronize_gets_new_label() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        noop("label_a", &ctx);
        ctx.synchronize().expect("sync");
        noop("label_c", &ctx);
        assert_eq!(labels(&ctx), both("label_c"));
        ctx.synchronize().expect("sync");
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn auto_flush_opens_batch_with_next_label() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        for _ in 0..batch_state::MAX_DISPATCHES_PER_BATCH {
            noop("full", &ctx);
        }
        noop("next", &ctx);
        assert_eq!(labels(&ctx), both("next"));
        ctx.synchronize().expect("sync");
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn dispatch_sync_closes_open_batch() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        noop("label_a", &ctx);
        ctx.dispatch_sync(|_| {}).expect("dispatch_sync");
        assert!(ctx.open_batch_debug_labels().expect("lock").is_none());
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn commit_open_batch_commits_without_waiting() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = MetalContext::new().expect("metal context");
        let before = ctx.diagnostic_batch_counters();
        noop("label_a", &ctx);
        ctx.commit_open_batch().expect("commit");
        assert!(ctx.open_batch_debug_labels().expect("lock").is_none());
        noop("label_b", &ctx);
        assert_eq!(labels(&ctx), both("label_b"));
        let after = ctx.diagnostic_batch_counters();
        assert_eq!(after.command_buffers - before.command_buffers, 2);
        assert_eq!(after.wait_until_completed, before.wait_until_completed);
        ctx.synchronize().expect("sync");
    }
}
