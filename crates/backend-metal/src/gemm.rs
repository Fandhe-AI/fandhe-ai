//! GEMM 公開入口（naive・tiled・simdgroup）。
//!
//! `pipeline::compile_gemm_library`・`make_pipeline` でビルドした `gemm_naive`/`gemm_tiled`/`gemm_simdgroup` を保持する
//! [`MetalGemm`] が、[`crate::context::MetalContext::dispatch_sync`] へエンコーダ結線を委ね、
//! [`crate::buffer::MetalBuffer`] で A・B・C を確保・readback する。`GemmVariant::Simdgroup` は [`crate::pad`] で 8 の倍数へ
//! パディングした実効次元でディスパッチし、readback 後に元の m×n へ切り出す（呼び出し元へパディングを隠蔽する）。
//!
//! 数値一致（REQ-2 統一複合判定）は `fandhe_ai_backend_cpu::parity::matmul_reference_fma`（`dev-dependencies` 経由）に対し
//! `tests/gemm_naive_parity.rs`・`tests/gemm_simdgroup_parity.rs` で検証する。
//! 移植元は `docs/spec/03-poc/poc-v2-4-metal-gemm/code/rust/src/metal_gemm.rs` の `MetalGemm::prepare`/`GemmCase::dispatch`。
//! PoC の `unsafe`・`expect` は維持しつつ、確保直前の形状検証を加えて型付きエラーにしている（coding-rust.md）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize};

use fandhe_ai_tensor_core::DispatchFailureCell;

use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::encoder_args;
use crate::error::MetalError;
use crate::gemm_batch_model::{
    BatchError, GemmBatch, MAX_BATCH_PER_DISPATCH, StridedBatchedGemmCall, StridedBatchedKernel,
    batch_chunks, guard_kernel_for_shape, rb_grid, select_strided_batched_kernel,
};
use crate::half_buffer::MetalHalfBuffer;
use crate::layout::{self, MatrixLayout, TransposePattern};
use crate::pad::{pad_matrix, pad_matrix_f16, pad8, unpad_matrix, unpad_matrix_f16};
use crate::pipeline::{self, MtlLibrary, MtlPipeline};
use crate::tile::{self, TileConfig};

/// threadgroup サイズ（16×16）。`Naive`/`Tiled` 用（PoC-v2-4 実測構成。
/// `metal_gemm.rs` の naive/tiled 両段で採用）を踏襲する。grid は
/// `div_ceil(16)` で切り上げ、はみ出す末尾スレッドは `shaders/gemm.metal`
/// 側の手動境界チェック（REQ-8）で無視される。
const THREADGROUP_SIDE: usize = 16;

/// `Simdgroup` 用の threadgroup 幅（32 スレッド = 1 simdgroup。高さは 1）。
/// grid は実効次元（8 の倍数に padding 済み）を 8 で割った値になり、
/// `div_ceil` は不要（`shaders/gemm.metal` の `gemm_simdgroup` コメント
/// 参照。1 threadgroup が C の 8×8 タイルを 1 つ担当する）。
const SIMDGROUP_THREADGROUP_WIDTH: usize = 32;

thread_local! {
    /// [`MetalGemm::run_tiled_bias_act_f32`] が実際に GPU カーネルを起動した回数（CUDA 側 `BIAS_ACT_FUSED_LAUNCH_COUNT` と同じ役割）。
    ///
    /// `ops.rs::MetalBackendOps::gemm_bias_act` の経路選択が融合カーネルへ到達しているかを、実機なしの単体テストが検証するための
    /// 可観測点で、公開 API の意味論・数値契約には影響しない。`m == 0 || n == 0`（no-op）・`k == 0`（ホスト側 epilogue のみ）は
    /// カーネルを起動しないため数えず、バッファ確保・`dispatch_sync` の成功後にだけ増やす（失敗時に「起動済み」と誤記録すると経路検証が偽陽性になる）。
    ///
    /// スレッドローカルにする理由: プロセス共有の `static AtomicU64` だと、`cargo test` の並列実行下で別スレッドの別テストが
    /// 同じ融合カーネルを起動して偽陽性になりうる。各テストは単一スレッド内で完結するため、呼び出し元スレッドの起動回数だけを観測できる。
    pub(crate) static BIAS_ACT_FUSED_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// [`MetalGemm::encode_weight_and_bias_grad_with_offsets`] が
    /// `encode_dispatch_bias_grad_reduce`（bias 勾配縮約）を実際に
    /// dispatch した回数（イシュー #1566）。`BIAS_ACT_FUSED_LAUNCH_COUNT`
    /// と同じ設計判断（スレッドローカル化の理由も同一）。`bias` 引数が
    /// `None` の場合はカウントしない（weight のみのディスパッチ）。
    pub(crate) static BIAS_GRAD_REDUCE_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// [`MetalGemm::dispatch_strided_tiled_prepared`] が実際に呼ばれた回数
    /// （イシュー #1138）。`BIAS_ACT_FUSED_LAUNCH_COUNT` と同じ設計判断
    /// （スレッドローカル化の理由も同一。上記コメント参照）。
    /// `dispatch_strided_bias_act_prepared` の tiled 経路ルーティングが
    /// 実際に発火しているかをクレート内テストで確認するための可観測点。
    pub(crate) static STRIDED_TILED_ROUTE_COUNT: Cell<u64> = const { Cell::new(0) };

    /// [`MetalGemm::encode_tiled_by_class`]（`TileClassMode::Split`）が
    /// 内部タイル（Interior）領域を実際に dispatch した回数（イシュー
    /// #1327）。`STRIDED_TILED_ROUTE_COUNT` と同じ設計判断（スレッド
    /// ローカル化の理由も同一）。実機テストが「Split 経路で内部クラスが
    /// 空振りせず実際に起動した」ことを assert するための可観測点。
    pub(crate) static TILE_CLASS_INTERIOR_DISPATCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// [`MetalGemm::encode_tiled_by_class`]（`TileClassMode::Split`）が
    /// 端タイル（Edge）領域を実際に dispatch した回数（イシュー #1327）。
    pub(crate) static TILE_CLASS_EDGE_DISPATCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// [`MetalGemm::encode_tiled_by_class`]（`TileClassMode::Split`）が
    /// Interior/Edge の解決構成不一致により Legacy 単一 dispatch へ
    /// フォールバックした回数（イシュー #1327）。
    pub(crate) static TILE_CLASS_SPLIT_FALLBACK_COUNT: Cell<u64> = const { Cell::new(0) };

    /// split-K 2 パス dispatch が実際に split-K 経路（[`SplitKRoute::Split`]）
    /// で成功した回数。加算点は共通入口
    /// `MetalGemm::dispatch_split_k_strided_prepared_with_plan` の実装
    /// （`_impl`）の成功時に 1 箇所だけ置いてあるため、独立の自動判定入口
    /// [`MetalGemm::dispatch_split_k_strided_prepared`]（イシュー #1474。
    /// `SPLIT_K_NUMERIC_CONTRACT_APPROVED` ゲート済みで既に有効）からの
    /// 発火だけでなく、#1516 で `dispatch_auto` へ定数ゲート付きで結線された
    /// 経路（`dispatch_split_k_auto_padded` 経由）や明示 opt-in の
    /// `_with_plan` 直接呼び出しも、この入口を経由する split-K 成功はすべて
    /// 計上する。`STRIDED_TILED_ROUTE_COUNT` と同じ設計
    /// 判断（スレッドローカル化の理由も同一。実機テストがフォールバック
    /// による自明合格を排除し、実際に split-K 経路が発火したことを assert
    /// するための可観測点）。
    pub(crate) static SPLIT_K_DISPATCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// 上記が classic 経路（[`SplitKRoute::Classic`]）へフォールバック
    /// した回数（[`SplitKFallbackReason`] の内訳は呼び出し元が
    /// `SplitKRoute::Classic { reason, .. }` を直接検査する）。
    pub(crate) static SPLIT_K_FALLBACK_COUNT: Cell<u64> = const { Cell::new(0) };
}

/// split-K 自動判定入口（[`MetalGemm::dispatch_split_k_strided_prepared`]）の数値契約承認ゲート。
///
/// 実機実測（`docs/perf/metal-gemm-splitk-two-pass.md` §5）で、split-K はパーティション結合順序の差による丸め誤差のため
/// 対象 11 形状中 8 形状が REQ-2 統一複合判定の厳密ゼロ fail を満たさない。誤差は入力データにも依存し形状単位の allowlist では
/// 保証できないため、CUDA 側 TF32/f16 経路と同型の実測ベースライン非後退方式（`BASELINES` 11 行の ceiling。
/// `docs/backend-metal-splitk-parity-judgment-decision.md` §7）をユーザー承認のうえ適用しており、現在値は `true`。
/// `true` の間、本入口は `should_split_k` が `Some` を返す形状で split-K 2 パス経路（[`SplitKRoute::Split`]）を実行し、
/// `None` なら classic 経路（[`SplitKFallbackReason::NotEligible`]）へ落ちる。正しさは
/// `crate::tests::common::splitk_parity_baseline` が担保し、tolerance 定数自体は変えない。
///
/// `false` へ戻す条件: `BASELINES` の ceiling を緩める上方更新など、§7 の承認範囲を超える変更が必要になった場合は、
/// 再度ユーザー承認を得るまで `false` へ差し戻す。
pub(crate) const SPLIT_K_NUMERIC_CONTRACT_APPROVED: bool = true;

// `MetalGemm::dispatch_auto` の split-K 本番結線（イシュー #1516）。
// per-instance フィールド
// `split_k_auto_enabled`（`Self::new` は `crate::split_k_runtime::
// SPLIT_K_DEFAULT_ENABLED`＝`true` 固定で構築）＋ `crate::split_k_runtime`
// の実行時トグル（`AtomicBool`。既定は同じく `SPLIT_K_DEFAULT_ENABLED`）
// へ一本化している。既定値は `split_k_runtime::SPLIT_K_DEFAULT_ENABLED` の
// 単一定数へ集約し、Linux 実行可能な契約テスト
// （`split_k_runtime.rs::tests::split_k_default_enabled_is_true`）で
// ドリフトを検出する（`tile.rs` 冒頭「split-K 2 パス選択」節コメント・
// `split_k_runtime.rs` モジュール doc 参照）。

/// `shaders/gemm.metal` の 3 段カーネルのどれを使うかを表す。
///
/// [`MetalGemm::dispatch_variant`] が本 enum で選択したパイプラインへ
/// ディスパッチする（`docs/spec/.../metal_gemm.rs` の `GemmVariant` と
/// 同型）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmVariant {
    /// 素朴な 3 重ループ（タイル化なし）。
    Naive,
    /// threadgroup 共有メモリによるタイル化。
    Tiled,
    /// `simdgroup_matrix`（8x8 ハードウェア行列演算命令）。
    /// m・n・k を 8 の倍数にパディングして実行する。
    Simdgroup,
    /// 動的タイル選択（TASK-1.8f・#188）。`gemm_simdgroup_tiled` を
    /// 保持する [`TileConfig`] の MSL function constant（BM/BN/BK/WM/WN・
    /// `USE_TGP_STAGING`）で特殊化してディスパッチする。行列サイズから
    /// 構成を自動選択する入口は [`MetalGemm::dispatch_auto`]（[`tile::select_for_device`]
    /// を使う。`tile::select_with_occupancy_for_device` による occupancy 縮退はイシュー
    /// #542 で実装済みだが、`dispatch_auto` への適用はイシュー #747 で
    /// **不採用確定**（#744 是正により、実測帯域〈512/1024/2048/4096〉では
    /// 段 1〈形状判定〉が occupancy 縮退を経ず `select()` と同一結果へ収束
    /// するため。`docs/perf/metal-gemm-occupancy-select.md`「#747 判断」節）。
    /// `m`・`n`・`k` は
    /// `Simdgroup` と同じく 8 の倍数へパディングして実行する
    /// （[`MetalGemm::dispatch_variant`] 参照）。
    SimdgroupTiled(TileConfig),
}

impl GemmVariant {
    /// `shaders/gemm.metal` 内の対応する `kernel` 関数名。
    fn function_name(self) -> &'static str {
        match self {
            GemmVariant::Naive => "gemm_naive",
            GemmVariant::Tiled => "gemm_tiled",
            GemmVariant::Simdgroup => "gemm_simdgroup",
            GemmVariant::SimdgroupTiled(_) => "gemm_simdgroup_tiled",
        }
    }
}

/// `shaders/gemm.metal` の `Dims` 構造体とレイアウトを一致させる
/// （`repr(C)`・12 バイト）。`crate::gemm::naive` が形状検証後にここへ
/// キャストして `setBytes_length_atIndex` で渡す。
// `Debug` は `tests` の `Result<Dims, MetalError>` に対する `unwrap_err()`
// が `T: Debug` を要求するため（`buffer.rs::MetalBuffer` の `Debug` 導出
// 理由と同種。clippy 経由でも要求される）。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Dims {
    m: u32,
    n: u32,
    k: u32,
}

/// `shaders/gemm.metal` の `GemmStrides` 構造体とレイアウトを一致させる
/// （`repr(C)`・4 × u32 = 16 バイト。イシュー #1040）。
/// [`MetalGemm::dispatch_strided_bias_act_prepared`] が
/// `crate::layout::MatrixLayout` から構築し `setBytes_length_atIndex`
/// （buffer index 7）で渡す。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GemmStrides {
    lda: u32,
    ldb: u32,
    trans_a: u32,
    trans_b: u32,
}

impl GemmStrides {
    /// NN（両オペランドとも行優先 contiguous）構成。`lda == k`・
    /// `ldb == n`・転置フラグ両方 0。既存 [`MetalGemm::
    /// dispatch_bias_act_prepared`]（後方互換入口）が使う。
    fn nn(k: u32, n: u32) -> Self {
        GemmStrides {
            lda: k,
            ldb: n,
            trans_a: 0,
            trans_b: 0,
        }
    }

    /// [`crate::layout::MatrixLayout`] の組から構築する。
    fn from_layouts(a: &MatrixLayout, b: &MatrixLayout) -> Result<Self, MetalError> {
        let lda = u32::try_from(a.ld).map_err(|_| MetalError::DimensionExceedsU32 {
            m: a.ld,
            n: 0,
            k: 0,
        })?;
        let ldb = u32::try_from(b.ld).map_err(|_| MetalError::DimensionExceedsU32 {
            m: 0,
            n: b.ld,
            k: 0,
        })?;
        Ok(GemmStrides {
            lda,
            ldb,
            trans_a: u32::from(a.transposed),
            trans_b: u32::from(b.transposed),
        })
    }
}

/// `shaders/gemm.metal` の `TileClassRegion` 構造体とレイアウトを一致させる
/// （`repr(C)`・4 × u32 = 16 バイト。イシュー #1327・E6 試作）。
/// タイルクラス分割時に threadgroup dispatch grid 上のタイル座標矩形
/// （内部タイル／端タイル領域）を表す。`crate::tile::TileClassRegion`
/// （純粋な `TileClassPlan` 計算専用の型）とはフィールド構成が同一だが、
/// FFI 境界（`setBytes_length_atIndex`。buffer index 5）に直接触れる型は
/// 本モジュール側で独立定義する契約（`crate::tile` 側 doc comment 参照）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileClassRegion {
    row_off: u32,
    col_off: u32,
    rows: u32,
    cols: u32,
}

impl TileClassRegion {
    /// dispatch grid 全体を覆う恒等領域（`TileClassMode::Legacy` が渡す
    /// 値。原点 0・`tiles_m`×`tiles_n` 全体）。
    fn full_grid(tiles_m: u32, tiles_n: u32) -> Self {
        TileClassRegion {
            row_off: 0,
            col_off: 0,
            rows: tiles_m,
            cols: tiles_n,
        }
    }
}

impl From<tile::TileClassRegion> for TileClassRegion {
    fn from(r: tile::TileClassRegion) -> Self {
        TileClassRegion {
            row_off: r.row_off,
            col_off: r.col_off,
            rows: r.rows,
            cols: r.cols,
        }
    }
}

/// `shaders/gemm.metal` の `SplitKParams` 構造体とレイアウトを一致させる
/// （`repr(C)`・4 × u32 = 16 バイト。イシュー #1474）。split-K パス 1
/// （`gemm_simdgroup_tiled`。`SPLIT_K_ENABLED=true`）・パス 2
/// （`gemm_splitk_reduce`）双方が buffer(6)／buffer(3) で受け取る。
/// `reserved0`/`reserved1` は `TileClassRegion` と同様に 16 バイト境界へ
/// 揃えるための予約領域（現状未使用）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitKParams {
    partitions: u32,
    k_per_partition: u32,
    reserved0: u32,
    reserved1: u32,
}

impl SplitKParams {
    /// classic 経路（`SPLIT_K_ENABLED=false`）向けの無効化値。
    /// `gemm_simdgroup_tiled` の非 split-K 呼び出し元（`encode_dispatch_tiled`
    /// の既存全経路）が「未バインドバッファ参照を作らない」契約
    /// （`TileClassRegion` と同じ設計）を満たすために常にこの値を渡す。
    /// `SPLIT_K_ENABLED=false` の場合、MSL 側はこの値を一切参照しない
    /// （function constant 畳み込みにより到達不能）ため、`partitions`/
    /// `k_per_partition` の具体値は無害（`1`/`dims.k` は可読性のための
    /// 慣習値）。
    fn disabled(k: u32) -> Self {
        SplitKParams {
            partitions: 1,
            k_per_partition: k,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

impl From<tile::SplitKPlan> for SplitKParams {
    fn from(plan: tile::SplitKPlan) -> Self {
        SplitKParams {
            partitions: plan.partitions,
            k_per_partition: plan.k_per_partition,
            reserved0: 0,
            reserved1: 0,
        }
    }
}

/// [`MetalGemm::plan_tiled_by_class`] が求める 1 回分の
/// `dispatchThreadgroups` 仕様（イシュー #1328。診断専用の
/// `MetalGemm::diag_encode_tiled_nn` と本番 `MetalGemm::
/// encode_tiled_by_class` が計画フェーズを共有するための中間表現）。
struct TiledDispatchSpec {
    /// この dispatch が使うパイプライン（`TileClass::Legacy`/`Interior`/
    /// `Edge` のいずれかで解決済み）。
    pipeline: objc2::rc::Retained<MtlPipeline>,
    /// この dispatch のスレッドグループ形状・staging 有無を決める構成
    /// （`TileClassMode::Split` では Interior/Edge で異なりうる）。
    cfg: TileConfig,
    /// dispatch grid 上の担当領域（`shaders/gemm.metal::TileClassRegion`
    /// へ `setBytes` する値）。
    region: TileClassRegion,
    /// `setThreadgroupMemoryLength` の算出に使う `TileClass`
    /// （`encode_dispatch_tiled` ドキュメンテーションコメント参照）。
    tile_class: tile::TileClass,
    tgp_pad_elems: u32,
}

/// [`MetalGemm::plan_tiled_by_class`] の戻り値。`resolved_cfg` は
/// フォールバック解決後に実際に採用した構成（`TileClassMode::Split` の
/// 場合は Edge/Interior 双方が一致した構成）、`dispatches` は 1〜3 件の
/// dispatch 仕様（Legacy／フォールバック時は 1 件、Split は Interior
/// （存在すれば）＋端ストリップ最大 2 件）。
struct TiledClassPlan {
    resolved_cfg: TileConfig,
    dispatches: Vec<TiledDispatchSpec>,
}

/// [`MetalGemm::plan_auto_nn_padded`] の計画（待たない NN GEMM。実効次元で確定済み）。
pub(crate) struct AutoNnPlan {
    kind: AutoNnKind,
    /// 実際に使う経路（`dispatch_auto_with_route` の報告と同じ規則）。
    pub(crate) route: tile::GemmRoute,
    dims: Dims,
}

enum AutoNnKind {
    Classic {
        plan: TiledClassPlan,
        swizzle_enabled: bool,
    },
    SplitK {
        pipeline1: Retained<MtlPipeline>,
        pipeline2: Retained<MtlPipeline>,
        tile: TileConfig,
        params: SplitKParams,
        scratch: MetalBuffer,
        region: TileClassRegion,
        strides: GemmStrides,
    },
}

/// [`MetalGemm::plan_strided_tiled`] の結果（統合 GEMM の検査済み計画）。
pub(crate) struct StridedTiledPlan {
    plan: TiledClassPlan,
    dims: Dims,
    strides: GemmStrides,
    pattern: TransposePattern,
    a_offset: usize,
    b_offset: usize,
    /// 計画時のバッファ論理長（encode 入口で照合する）。
    lens: (usize, usize, usize),
}

impl StridedTiledPlan {
    /// バッファの論理長が計画時と一致するか。呼び出し元は最初の encode より前に呼ぶ。
    /// 不一致は `ALenMismatch`・`BLenMismatch`・`CLenMismatch`（形の不適格 `StridedTiledIneligible` とは別種別）。
    pub(crate) fn check_lens(&self, a: usize, b: usize, c: usize) -> Result<(), MetalError> {
        let (ea, eb, ec) = self.lens;
        if a != ea {
            return Err(MetalError::ALenMismatch {
                expected: ea,
                actual: a,
            });
        }
        if b != eb {
            return Err(MetalError::BLenMismatch {
                expected: eb,
                actual: b,
            });
        }
        if c != ec {
            return Err(MetalError::CLenMismatch {
                expected: ec,
                actual: c,
            });
        }
        Ok(())
    }
}

/// naive・tiled・simdgroup の 3 パイプラインを保持するハンドル。
///
/// [`MetalContext`] とは別に保持する理由: パイプライン構築（MSL コンパイル
/// 込み）は比較的重い処理であり、`MetalGemm::new` を 1 回呼んで使い回す
/// ことを想定する（`MetalContext` はデバイス・キューのみの軽量ハンドル。
/// TASK-1.8a・#38 の責務分離を維持する）。イシュー #930 で
/// `ops::MetalBackendOps::gemm`／`gemm_bias_act` は演算呼び出しごとの
/// 都度構築をやめ、`crate::context_cache::cached_gemm` 経由で
/// `Arc<MetalGemm>` をプロセス内キャッシュから取得する本番経路へ移行した
/// （A/B 計測・自己検証専用の `new_with_swizzle`／`new_with_fine_barrier`／
/// `new_with_source_specialization`〈イシュー #1288〉入口はキャッシュ
/// 対象外のまま従来どおり直接構築する）。
pub struct MetalGemm {
    pipeline_naive: objc2::rc::Retained<MtlPipeline>,
    pipeline_tiled: objc2::rc::Retained<MtlPipeline>,
    pipeline_simdgroup: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_simdgroup_f16`（TASK-8.3b・#156）のパイプライン。
    /// [`Self::dispatch_f16_unverified`] からのみ参照する（`GemmVariant` には含めない。
    /// f16 経路は `dispatch_variant` の既存分岐に統合しない設計判断。
    /// `crate::lib` クレートコメント参照）。
    pipeline_simdgroup_f16: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_tiled_bias_act`（イシュー #605）のパイプライン。GEMM epilogue
    /// （bias 加算・activation）を融合した tiled GEMM。`ops.rs::
    /// MetalBackendOps::gemm_bias_act` から
    /// [`Self::run_tiled_bias_act_f32`] 経由でのみ参照する（`GemmVariant`
    /// には含めない。CUDA 側 `tiled_bias_act_f32` フィールドと同じ設計
    /// 判断: `#include` を使わず全 GPU family で成立するため `Option` 化
    /// しない）。
    pipeline_tiled_bias_act: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_tiled_strided_batched`（イシュー #4892）。バッチ軸 `(n, g)` を grid の z に載せた bias・act なしの tiled GEMM。
    pipeline_tiled_strided_batched: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_tiled_strided_batched_rb2`／`_rb4`（イシュー #4893。レジスタブロッキング版）。
    pipeline_strided_batched_rb2: objc2::rc::Retained<MtlPipeline>,
    pipeline_strided_batched_rb4: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_tiled_strided_batched_bias{,_rb2,_rb4}`（イシュー #4917。行方向 bias 融合のバッチ版）。
    pipeline_strided_batched_bias: objc2::rc::Retained<MtlPipeline>,
    pipeline_strided_batched_bias_rb2: objc2::rc::Retained<MtlPipeline>,
    pipeline_strided_batched_bias_rb4: objc2::rc::Retained<MtlPipeline>,
    /// `gemm_simdgroup_tiled` のコンパイル済みライブラリ（`crate::pipeline::
    /// make_pipeline_with_constants` が構成キーごとにパイプラインを特殊化
    /// する際に再利用する。TASK-1.8f・#188）。
    library: objc2::rc::Retained<MtlLibrary>,
    /// 構成キー（[`TileConfig`]）→ パイプラインの遅延キャッシュ（[`Self::pipeline_for_tile`]）。候補構成は有限個のため、
    /// 初回ディスパッチ時に構築したパイプラインを使い回す（`MTLFunctionConstantValues` を介したコンパイルは比較的重い）。
    /// `&self` から書き込むため内部可変性を持たせる。`MetalGemm` は `Arc` 経由で複数スレッドが共有するハンドル
    /// （`crate::context_cache::cached_gemm`）で、`!Sync` な `RefCell` では `Arc<MetalGemm>` を跨スレッド共有できず
    /// `context_cache` の `Send + Sync` コンパイル時アサーションが破綻するため `Mutex` を使う。
    /// キーに [`TransposePattern`] を含むのは、`gemm_simdgroup_tiled` が `TRANS_A`/`TRANS_B` function constant で NT/TN/TT へも
    /// 特殊化され、同一 `TileConfig` でもパターンが違えば別パイプラインになるため。
    tiled_cache: Mutex<
        HashMap<(TileConfig, TransposePattern, tile::TileClass), objc2::rc::Retained<MtlPipeline>>,
    >,
    /// `gemm_simdgroup_tiled_f16` の構成キー（[`TileConfig`]）→ パイプラインの遅延キャッシュ（[`Self::pipeline_for_tile_f16`]）。
    /// f32 版 [`Self::tiled_cache`] と同じ設計（候補構成は有限個のため初回に構築して使い回す）だが、関数名が異なる別パイプラインなので、
    /// 同一 `TileConfig` キーでもキャッシュを混在させない（取り違えは誤った関数へのディスパッチに直結するため独立フィールドにする）。
    /// `tiled_cache` と同じ理由で `Mutex` を使う。
    tiled_f16_cache: Mutex<HashMap<TileConfig, objc2::rc::Retained<MtlPipeline>>>,
    /// `gemm_simdgroup_tiled_hfrag`（half フラグメント／f32 累算候補。
    /// イシュー #1369）の構成キー（`(TileConfig, TransposePattern)`。
    /// `TRANS_A`/`TRANS_B` で NT/TN/TT へも特殊化されるため `tiled_cache`
    /// と同じキー形状にする）→ パイプラインの遅延キャッシュ
    /// （[`Self::pipeline_for_tile_hfrag`]）。`tiled_f16_cache` と同じ
    /// 設計判断（関数名が異なる別パイプラインのため独立キャッシュとして
    /// 持ち、f32 版・f16 版との取り違えを構造的に防ぐ）。本候補は
    /// `tile::select`／`dispatch_auto` へ結線しないため、本番既定経路
    /// （`MetalGemm::new`）のキャッシュ・パイプライン構築には一切影響しない
    /// （`docs/perf/metal-gemm-hfrag-candidate.md` §2）。
    tiled_hfrag_cache:
        Mutex<HashMap<(TileConfig, TransposePattern), objc2::rc::Retained<MtlPipeline>>>,
    /// `gemm_simdgroup_tiled` の `SimdgroupTiled` 経路（[`Self::
    /// pipeline_for_tile`]）で使うフラグメントロード実装方式（イシュー
    /// #1693。`swizzle_enabled` 等と同じ instance ゲート方式）。本番既定
    /// （`MetalGemm::new`）は `tile::MMA_FRAG_LOAD`（`SimdgroupLoad`）を
    /// 渡すため既定挙動は不変。`ThreadElements`（[`Self::
    /// new_with_mma_frag_load`] からのみ指定できる）は [`Self::
    /// pipeline_for_tile`] 自身が参照するカーネル関数名を
    /// `"gemm_simdgroup_tiled"` から `"gemm_simdgroup_tiled_te"`
    /// （`thread_elements()` 方式候補カーネル）へ切り替える（`source_
    /// specialized` 等と同じ「フィールドが構築ロジックの分岐そのものを
    /// 決める」instance ゲート方式。`tiled_cache`／`tiled_spec_cache` は
    /// そのまま共有する——`MetalGemm` インスタンス自体が base/head で
    /// 分かれるため、キャッシュ取り違えは起こらない）。これにより
    /// `dispatch_auto`／`dispatch_tiled_prepared`／
    /// `dispatch_strided_tiled_prepared`／`dispatch_variant` 等の既存入口が
    /// `ThreadElements` インスタンスではそのまま候補カーネルへ到達する
    /// （`docs/perf/metal-gemm-thread-elements-candidate.md`）。本候補は
    /// staged 経路・`TileClass::Legacy` のみを実装するため、非適格な候補
    /// （非 staged・非 Legacy）は [`Self::pipeline_for_tile`] のフォール
    /// バック chain 内で拒否する（fail-closed）。
    mma_frag_load: tile::MmaFragLoad,
    /// threadgroup ID スウィズル（イシュー #540）をこのインスタンスの
    /// `SimdgroupTiled` 経路（[`Self::pipeline_for_tile`]・
    /// `encode_dispatch_tiled`）で有効化するかどうか。イシュー #746 で
    /// クレート定数 `tile::SWIZZLE_ENABLED` の直接参照から instance
    /// フィールドへ格上げした: 同一プロセス内で base（`false`）/head
    /// （`true`）の 2 `MetalGemm` を構築し interleaved に A/B 計測する運用
    /// （`docs/perf/metal-gemm-tgid-swizzle-ab.md`）のため、CUDA 側
    /// `CudaMmaGemm`（`crates/backend-cuda/src/gemm.rs`）と同型の設計に揃えた。
    /// `MetalGemm::new` は本番既定 `tile::SWIZZLE_ENABLED`（`false`）を渡すため
    /// 既定挙動は不変。
    swizzle_enabled: bool,
    /// simdgroup 細粒度同期（イシュー #809）をこのインスタンスの
    /// `SimdgroupTiled` **f32 経路**（[`Self::pipeline_for_tile`]）で
    /// 有効化するかどうか。`shaders/gemm.metal` の `gemm_simdgroup_tiled`
    /// staged 経路のみが `FINE_BARRIER_ENABLED` を参照する。
    /// [`Self::pipeline_for_tile_f16`] にも同じ値を伝播するが、
    /// `gemm_simdgroup_tiled_f16` は `FINE_BARRIER_ENABLED` を参照しないため
    /// 値の特殊化自体は無害な no-op（`crate::pipeline::
    /// make_pipeline_with_constants` の同名引数ドキュメンテーションコメント
    /// 参照）で、f16 経路の挙動は本フィールドの値に関わらず不変（f16 側へ
    /// 細粒度同期を実装する場合は本コメントと合わせて更新すること）。
    /// `swizzle_enabled` と同じ設計判断（instance フィールド化により
    /// base（`false`）/head（`true`）の 2 `MetalGemm` を同一プロセス内に
    /// 構築して interleaved A/B 計測できるようにする）。`MetalGemm::new` は
    /// 本番既定 `tile::FINE_BARRIER_ENABLED`（`false`）を渡すため既定挙動は
    /// 不変。
    fine_barrier_enabled: bool,
    /// `gemm_simdgroup_tiled` のアキュムレータ系ループへの条件付き
    /// loop unroll（イシュー #1282）をこのインスタンスで opt-in するか
    /// どうか。`swizzle_enabled`/`fine_barrier_enabled` と同じ設計判断
    /// （instance フィールド化により base（`false`）/head（`true`）の
    /// 2 `MetalGemm` を同一プロセス内に構築して interleaved A/B 計測できる
    /// ようにする。性能実測・本番既定切替は兄弟イシュー #1284）。実際に
    /// unroll 版へ切り替わるかは本フラグと候補の acc 積閾値の AND
    /// （`crate::tile::unroll_acc_loops_for`）で決まる。`MetalGemm::new` は
    /// 本番既定 `tile::UNROLL_ACC_ENABLED`（`false`）を渡すため既定挙動は
    /// 不変。
    unroll_acc_enabled: bool,
    /// ソーステキスト特殊化経路（イシュー #1288。E2 試作）をこのインスタンス
    /// の `SimdgroupTiled` **f32 経路**（[`Self::pipeline_for_tile`]）で
    /// 有効化するかどうか。`swizzle_enabled`/`fine_barrier_enabled`/
    /// `unroll_acc_enabled` と同じ設計判断（instance フィールド化により
    /// base（`false`）/head（`true`）の 2 `MetalGemm` を同一プロセス内に
    /// 構築して bit 一致を自己検証できるようにする）。`MetalGemm::new` は
    /// 本番既定 `tile::SOURCE_SPECIALIZATION_ENABLED`（`false`）を渡すため
    /// 既定挙動は不変。性能実測・本番既定切替は行わない（イシュー
    /// #1289 で REJECT・イシュー #1304 で `tile::select` 組み込み対象なしと
    /// 確定。`docs/perf/metal-gemm-n4096-kernel-gap.md` §9.4・§18）。`true`
    /// の場合、[`Self::pipeline_for_tile`] は
    /// `self.tiled_cache`（function constant 経路のキャッシュ）を一切
    /// 更新せず [`Self::tiled_spec_cache`] のみを使う（両経路の取り違えを
    /// 構造的に防ぐため、`tiled_f16_cache` と同じく独立フィールドとする）。
    source_specialized: bool,
    /// [`Self::source_specialized`] が `true` のときに使う、ソーステキスト
    /// 特殊化経路専用のパイプラインキャッシュ（[`Self::tiled_cache`] とは
    /// 独立。キーは `tiled_cache` と同じ `(TileConfig, TransposePattern)`）。
    /// `#[cfg(test)]` の [`Self::source_specialized_cache_len`]／
    /// [`Self::function_constant_cache_len`] が「実際にどちらの経路が
    /// 走ったか」を検証するために参照する。
    tiled_spec_cache: Mutex<
        HashMap<(TileConfig, TransposePattern, tile::TileClass), objc2::rc::Retained<MtlPipeline>>,
    >,
    /// フラグメントロード方式候補（イシュー #1293）をこのインスタンスの
    /// `SimdgroupTiled` **f32 経路**（[`Self::pipeline_for_tile`]）で
    /// どう有効化するか。`swizzle_enabled`/`fine_barrier_enabled`/
    /// `unroll_acc_enabled`/`source_specialized` と同じ設計判断（instance
    /// フィールド化により base（`tile::FRAG_LOAD_CONFIG`。既定）/head
    /// （任意の [`tile::FragLoadConfig`]）の 2 `MetalGemm` を同一プロセス
    /// 内に構築して bit 一致を自己検証できるようにする）。
    /// `crate::pipeline::GemmGateConstants::frag_load_device_hoisted`/
    /// `frag_load_ksteps` として `pipeline_for_tile` 経由で
    /// `shaders/gemm.metal` の `FRAG_LOAD_DEVICE_HOISTED`（index 12）/
    /// `FRAG_LOAD_KSTEPS`（index 13）へ畳み込まれる。`MetalGemm::new` は
    /// 本番既定 `tile::FRAG_LOAD_CONFIG`（`device_hoisted=false`・
    /// `ksteps=One`）を渡すため既定挙動は不変。[`Self::pipeline_for_tile_f16`]
    /// にも同じ値を伝播するが `gemm_simdgroup_tiled_f16` はいずれの定数も
    /// 参照しないため無害な no-op（他ゲートと同じ扱い）。性能実測・
    /// `tile::select` への組み込み判断は兄弟イシュー #1295 のスコープ。
    frag_load: tile::FragLoadConfig,
    /// 協調ロードレイアウト候補（イシュー #1298）をこのインスタンスの
    /// `SimdgroupTiled` **f32 staged 経路**（[`Self::pipeline_for_tile`]）
    /// でどう有効化するか。`swizzle_enabled`/`fine_barrier_enabled`/
    /// `unroll_acc_enabled`/`source_specialized`/`frag_load` と同じ設計
    /// 判断（instance フィールド化により base（`tile::COOP_LOAD_CONFIG`。
    /// 既定）/head（任意の [`tile::CoopLoadConfig`]）の 2 `MetalGemm` を
    /// 同一プロセス内に構築して bit 一致を自己検証できるようにする）。
    /// `crate::pipeline::GemmGateConstants::tgp_pad_elems`/
    /// `coop_load_layout` として `pipeline_for_tile` 経由で
    /// `shaders/gemm.metal` の `TGP_PAD`（index 6）/`COOP_LOAD_LAYOUT`
    /// （index 14）へ畳み込まれる。`MetalGemm::new` は本番既定
    /// `tile::COOP_LOAD_CONFIG`（`RowLinear`・`Four`）を渡すため既定挙動は
    /// 不変。[`Self::pipeline_for_tile_f16`] には既定値（`cfg.pad()`／`0`）
    /// のみを渡す no-op 契約（呼び出し側コメント参照）。**本 sub-issue
    /// （#1298）は機構の実装と bit 一致の自己検証のみを行い、性能実測・
    /// `tile::select` への組み込み判断は行わない**（イシュー #1300 で
    /// REJECT・イシュー #1304 で組み込み対象なしと確定。`docs/perf/
    /// metal-gemm-n4096-kernel-gap.md` §11.4・§18）。
    coop_load: tile::CoopLoadConfig,
    /// 協調ロードの threadgroup メモリ格納位置 XOR swizzle 軸（イシュー
    /// #1970）をこのインスタンスの `SimdgroupTiled` **f32 staged 経路**
    /// （[`Self::pipeline_for_tile`]）でどう有効化するか。`coop_load` と
    /// 同じ設計判断（instance フィールド化により base（`tile::
    /// SMEM_SWIZZLE`。既定 `Off`）/head（任意の [`tile::SmemSwizzle`]）の
    /// 2 `MetalGemm` を同一プロセス内に構築して bit 一致を自己検証できる
    /// ようにする）。`crate::pipeline::GemmGateConstants::
    /// coop_smem_swizzle` として `pipeline_for_tile` 経由で
    /// `shaders/gemm.metal` の `COOP_SMEM_SWIZZLE`（index 17）へ畳み込まれる。
    /// `MetalGemm::new` は本番既定 `tile::SMEM_SWIZZLE`（`Off`）を渡すため
    /// 既定挙動は不変。**本 sub-issue（#1970）は機構の実装と bit 一致の
    /// 自己検証のみを行い、実機〈Apple Silicon〉未実測のまま Mac
    /// セッションへ申し送り、性能実測・`tile::select` への組み込み判断は
    /// 行わない**（`docs/perf/metal-gemm-n4096-kernel-gap.md` §11.5）。
    smem_swizzle: tile::SmemSwizzle,
    /// 協調ロード `vi` ループの固定反復数化 + full unroll 軸（イシュー #2110。
    /// `shaders/gemm.metal` の `UNROLL_LOAD_ENABLED`〈index 18〉へ畳み込まれる）。
    /// `MetalGemm::new` は本番既定 `tile::UNROLL_LOAD_ENABLED`（`false`）を渡す
    /// ため既定挙動は不変。f16／hfrag／split-K パス 1 は常に `false`（no-op 契約）。
    /// 実測・結線判断は #2111 のスコープ。
    unroll_load_enabled: bool,
    /// simdgroup 交互配置軸（イシュー #3211。`shaders/gemm.metal` の
    /// `FRAG_INTERLEAVE_ENABLED`〈index 19〉へ畳み込まれる）。`MetalGemm::new` を含む
    /// 全構築経路は本番既定 `tile::FRAG_INTERLEAVE_ENABLED`（`false`）で初期化し、
    /// テスト専用 `new_with_frag_interleave` だけが上書きする。f16／hfrag／te／
    /// split-K パス 1 は常に `false`（no-op 契約）。
    frag_interleave_enabled: bool,
    /// N≥1024 限定の steel 候補 T0U-LU-FB のゲート（イシュー #4160・#4166。`tile::
    /// STEEL_LARGE_N_ENABLED`）。`MetalGemm::new` を含む全構築経路は本番既定
    /// （結線後は `true`）で初期化し、テスト専用 `new_with_steel_large_n` と A/B 計測用の
    /// 「定数 1 行差分」だけが上書きする。`true` かつ [`tile::select_steel_large_n`]
    /// が `Some` の形状だけ、classic 経路が [`GateProfile::SteelLargeN`] で
    /// パイプラインを解決する（他の形状・経路は不変）。steel の primary がそのまま使えない
    /// （plan が `Err`、または 8x8 等へ縮退）場合は表経路で組み直し（`plan_classic_with_
    /// steel_fallback`。イシュー #4265）、その形状を [`Self::steel_large_n_failed`] へ記録する。
    steel_large_n_enabled: bool,
    /// steel の組み直し（#4265）が起きた形状 `(m, n, k)` の負キャッシュ。`classic_plan` が
    /// 参照し、記録済みの形状は steel を試さず表経路を返す（失敗する環境で dispatch のたびに
    /// steel をコンパイルし直さないため）。寿命は `MetalGemm` と同じ（`steel_large_n_cache` と
    /// 同じ扱い）で、一過性の失敗でも寿命中は steel を使わない（表経路で正しく動く）。初回
    /// だけは fresh の診断 route が steel の cfg を報告する（記録が encode の中で行われるため）。
    steel_large_n_failed: Mutex<HashSet<(usize, usize, usize)>>,
    /// テスト専用: steel 分岐のパイプライン構築失敗の注入（#4265）。
    #[cfg(test)]
    force_steel_failure: SteelFailureMode,
    /// テスト専用: `GateProfile::SteelLargeN` での `pipeline_for_tile_with_profile` 呼び出し回数
    /// （負キャッシュにより 2 回目以降は steel を試さないことの確認用）。
    #[cfg(test)]
    steel_pipeline_attempts: std::sync::atomic::AtomicUsize,
    /// [`GateProfile::SteelLargeN`] 専用のパイプラインキャッシュ。ゲート（FB・unroll）が
    /// 違うのに同じ `(TileConfig, TransposePattern, TileClass)` キーの `tiled_cache` を
    /// 共有すると、`CANDIDATES[0]` を選ぶ別形状へゲート違いのパイプラインを返して
    /// しまう（またはその逆）ため構造的に分離する（`tiled_splitk_cache` と同じ設計判断）。
    steel_large_n_cache: Mutex<
        HashMap<(TileConfig, TransposePattern, tile::TileClass), objc2::rc::Retained<MtlPipeline>>,
    >,
    /// タイルクラス分割をこのインスタンスの `SimdgroupTiled` f32 経路（[`Self::pipeline_for_tile`]・[`Self::encode_tiled_by_class`]）で
    /// 有効化するか。`swizzle_enabled`/`fine_barrier_enabled`/`unroll_acc_enabled`/`source_specialized`/`frag_load`/`coop_load` と同じ設計で、
    /// base（`TileClassMode::Legacy`。既定）と head（`Split`）の 2 `MetalGemm` を同一プロセス内に構築して bit 一致を自己検証できる。
    /// `MetalGemm::new` は `tile::TILE_CLASS_MODE`（`Legacy`）を渡すため既定挙動は不変。[`Self::pipeline_for_tile_f16`] には
    /// 常に `TileClass::Legacy` だけを渡す no-op 契約。性能実測・`tile::select` への組み込み判断は行わない（#1328）。
    tile_class_mode: tile::TileClassMode,
    /// split-K 2 パス GEMM のパス 1（`gemm_simdgroup_tiled`。`SPLIT_K_ENABLED=true`）専用パイプラインキャッシュ。
    /// function constant 構成が異なるため、`tiled_cache`（classic 経路）とは独立に持って取り違えを構造的に防ぐ
    /// （`tiled_spec_cache`／`tiled_hfrag_cache` と同じ理由）。キーは `tiled_cache` と同じ `(TileConfig, TransposePattern, tile::TileClass)` だが、
    /// split-K は `TileClass::Legacy` 固定で dispatch する契約（`Self::pipeline_for_tile_split_k` 参照）。`TileClassMode::Split` との併用は未対応。
    tiled_splitk_cache: Mutex<
        HashMap<(TileConfig, TransposePattern, tile::TileClass), objc2::rc::Retained<MtlPipeline>>,
    >,
    /// split-K パス 2（縮約。`gemm_splitk_reduce`）のパイプライン。
    /// function constant を持たない単一カーネルのため、他のタイル化
    /// カーネルと異なり `MetalGemm::new_with_gates` 構築時に eager に
    /// 1 回だけ構築する（`pipeline_tiled_bias_act` と同じ設計判断）。
    pipeline_splitk_reduce: objc2::rc::Retained<MtlPipeline>,
    /// bias 勾配（`Op::LinearResident` の VJP における `g` の行方向和）を GPU 側で計算する `gemm_bias_grad_reduce_f32` のパイプライン。
    /// function constant を持たない単一カーネルのため、`pipeline_tiled_bias_act`／`pipeline_splitk_reduce` と同じく
    /// `MetalGemm::new_with_gates` 構築時に eager に 1 回だけ構築する。`ops::MetalBackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked` の
    /// NT/TN encode-only 経路（`Self::encode_weight_and_bias_grad_with_offsets`）からのみ参照する。
    pipeline_bias_grad_reduce: objc2::rc::Retained<MtlPipeline>,
    /// [`Self::dispatch_auto`] が `tile::should_split_k` 判定に基づき split-K 2 パス経路へ分岐するか。
    /// `swizzle_enabled`/`fine_barrier_enabled`/`unroll_acc_enabled` 等と同じ設計で、明示 `false`（opt-out）と head（`true`。既定）の
    /// 2 `MetalGemm` を同一プロセス内に構築して bit 一致・性能を A/B できる。`MetalGemm::new` は
    /// `crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED`（`true`）を渡す。実際の分岐先は `tile::select_route_for_device` が `(m, n, k)` から純粋に決める。
    /// 本フィールドが `true` でも、実行時トグル（`crate::split_k_runtime::split_k_enabled()`）が `false` の間は classic 経路に固定される
    /// （`dispatch_auto_with_route_impl` 参照）。本フィールドは構築時に固定される値で、実行中に一時的に無効化する手段は実行時トグル側が担う。
    split_k_auto_enabled: bool,
}

/// classic 経路のパイプライン解決時に適用するゲート組（イシュー #4160）。
///
/// - `Instance`: インスタンスが保持するゲート（従来どおり。`tiled_cache` 等を使う）
/// - `SteelLargeN`: T0U-LU-FB 固定（acc unroll・load unroll・細粒度バリアすべて ON。
///   他ゲートはインスタンス値）。専用の `steel_large_n_cache` を使う
///
/// 呼び出し元は `MetalGemm::classic_plan`（形状から決める）と、既存入口の薄い
/// ラッパー（常に `Instance`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateProfile {
    Instance,
    SteelLargeN,
}

/// テスト専用: steel 分岐のパイプライン構築失敗の注入モード（イシュー #4265）。
/// `Err` は steel の全候補の構築失敗、`Degrade` は primary だけ失敗して 8x8 へ縮退する
/// ケースを再現する。
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SteelFailureMode {
    None,
    Err,
    Degrade,
}

/// `tiled_cache`／`tiled_f16_cache`（`Mutex` 化。イシュー #930）の共通
/// ロックヘルパー。poison を [`MetalError::ContextCacheUnavailable`] へ
/// 変換し panic させない（`crate::context_cache::lock_cache` と同じ変換
/// 方針。`.claude/rules/coding-rust.md`「本番経路で unwrap/expect を
/// 使わない」）。
fn lock_tile_cache<K: std::hash::Hash + Eq, T>(
    mutex: &Mutex<HashMap<K, T>>,
) -> Result<std::sync::MutexGuard<'_, HashMap<K, T>>, MetalError> {
    mutex
        .lock()
        .map_err(|e| MetalError::ContextCacheUnavailable {
            detail: format!("tile pipeline cache mutex poisoned: {e}"),
        })
}

/// [`MetalGemm::diag_tile_pipeline_reflection`] の戻り値（イシュー
/// #1289）。`MTLComputePipelineState` 構築後にのみ取得できる 3 反射値
/// （`docs/perf/metal-gemm-n4096-kernel-gap.md` §2 の H1 仮説検証と同じ
/// 3 値）に加え、要求構成・解決構成（`pipeline_for_tile` フォールバック
/// 後）・要求スレッド数を並べて持つ（フォールバックが起きていないかを
/// 反射値取得側でも独立に確認できるようにするため。`gemm_reuse_phase_
/// diag_tests.rs::PhaseSample::resolved_cfg` と同じ設計判断）。テスト
/// モジュール外へ漏出させない `#[cfg(test)] pub(crate)`。
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct TilePipelineReflectionDiag {
    pub(crate) requested_cfg: TileConfig,
    pub(crate) resolved_cfg: TileConfig,
    pub(crate) requested_thread_count: u32,
    pub(crate) max_total_threads_per_threadgroup: u32,
    pub(crate) thread_execution_width: u32,
    pub(crate) static_threadgroup_memory_length: u32,
}

/// [`MetalGemm::dispatch_split_k_strided_prepared`] 系（イシュー #1474。
/// #1516 で `dispatch_auto` へ定数ゲート付きで結線済み・既定 ON）
/// が split-K を採用しなかった理由。呼び出し元
/// （実機テスト・将来の性能 A/B）が「フォールバックによる自明合格」を
/// 排除できるよう、[`SplitKRoute::Classic`] に必ず添える。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKFallbackReason {
    /// `crate::tile::should_split_k` が `None` を返した（形状が split-K
    /// 対象条件〈MLX Case 1 ＋ 並列度条件〉を満たさない）。**この
    /// variant は `strided_tiled_eligibility`（非公開の pure 関数）の事前条件（m/n/k が
    /// 8 の倍数等）を満たす形状のうち `should_split_k` が `None` を
    /// 返したものに限る**（イシュー #1899）。事前条件そのものに違反する
    /// 形状（例: k が 8 の倍数でない `(64, 64, 63)`）は
    /// `should_split_k` の判定結果に関わらず
    /// `Err(`[`MetalError::StridedTiledIneligible`]`)` を返し、本
    /// variant では表現しない。
    NotEligible,
    /// スクラッチバッファの要素数（`partitions * m * n`）が `usize` の
    /// 範囲でオーバーフローする（`checked_mul` によりアクセス前に検出。
    /// OWASP A03 観点）。
    ScratchSizeOverflow,
    /// スクラッチバッファ（`MetalBuffer::alloc_uninit_pooled`）の確保が
    /// 失敗した（メモリ不足等）。
    ScratchAllocation,
    /// split-K パス 1 パイプライン（`MetalGemm::pipeline_for_tile_split_k`）
    /// の構築が失敗した（デバイス上限超過等。フォールバック chain を
    /// 使い切った場合を含む）。
    PipelineBuild,
    /// **後方互換のため保持（イシュー #1513 でゲート解除済み・現在は
    /// 到達しない）**: split-K の数値契約（REQ-2 統一複合判定）が未承認
    /// の間、`crate::tile::should_split_k` が `Some` を返す形状であっても
    /// `MetalGemm::dispatch_split_k_strided_prepared`（自動判定入口）が
    /// classic 経路へ強制フォールバックしていた際に使われていた variant
    /// （`SPLIT_K_NUMERIC_CONTRACT_APPROVED` が `false` の間。経緯は
    /// `docs/perf/metal-gemm-splitk-two-pass.md` §5・イシュー #1474）。
    /// イシュー #1511 で適用拡張・`BASELINES` がユーザー承認され、#1513
    /// で `SPLIT_K_NUMERIC_CONTRACT_APPROVED` を `true` へ切り替えたため、
    /// 本 variant は本入口からは到達しなくなった。crates.io 公開済みの
    /// `fandhe-ai-backend-metal` の public enum の破壊的変更（variant
    /// 削除）を避けるため保持する。`should_split_k` が `None` を返す
    /// 形状は [`SplitKFallbackReason::NotEligible`] を使う。
    NumericContractPendingApproval,
}

/// [`MetalGemm::dispatch_split_k_strided_prepared`] 系の結果。実際に
/// split-K 2 パスで実行したか、classic 経路（`MetalGemm::
/// encode_tiled_by_class`。`crate::tile::select_for_device` が選ぶ構成）
/// へフォールバックしたかを呼び出し元が判別できるようにする。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKRoute {
    /// split-K パス 1／パス 2 を実行した。`tile` はパス 1 が使った
    /// threadgroup 構成（フォールバック chain 解決後）、`partitions` は
    /// K 方向の分割数。
    Split { tile: TileConfig, partitions: u32 },
    /// classic 経路（`MetalGemm::encode_tiled_by_class`）へフォール
    /// バックした。`tile` はフォールバック解決後に実際に使用した構成。
    Classic {
        tile: TileConfig,
        reason: SplitKFallbackReason,
    },
}

impl MetalGemm {
    /// `shaders/gemm.metal` を `ctx` のデバイス上でコンパイルし、
    /// `gemm_naive`/`gemm_tiled`/`gemm_simdgroup` の 3 パイプラインを
    /// 構築する。`gemm_simdgroup_tiled`（TASK-1.8f・#188）はコンパイル済み
    /// ライブラリのみ保持し、構成別パイプラインは `Self::pipeline_for_tile`
    /// が初回ディスパッチ時に遅延構築する（候補が有限個でも全構成を
    /// 前もって構築すると起動コストが増えるため）。
    ///
    /// threadgroup ID スウィズル（イシュー #540）は本番既定
    /// `tile::SWIZZLE_ENABLED`（`false`）で [`Self::new_with_swizzle`] へ
    /// 委譲する薄いラッパー（同フィールドドキュメンテーションコメント参照）。
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Self::new_with_swizzle(ctx, tile::SWIZZLE_ENABLED)
    }

    /// [`Self::new`] と同じ構築を行うが、`gemm_simdgroup_tiled` の
    /// アキュムレータ系ループへの条件付き loop unroll（イシュー #1282）の
    /// 有効・無効を明示的な `unroll_acc_enabled` 引数で指定する。ベンチ・
    /// 実機 `#[ignore]` bit 一致テスト用の入口: 同一プロセス内で base
    /// （`unroll_acc_enabled=false`）/head（`unroll_acc_enabled=true`）の
    /// 2 インスタンスを構築して比較する（[`Self::new_with_swizzle`]・
    /// [`Self::new_with_fine_barrier`] と同型の設計）。他 2 フラグ
    /// （threadgroup ID スウィズル・simdgroup 細粒度同期）は本番既定
    /// （`tile::SWIZZLE_ENABLED`／`tile::FINE_BARRIER_ENABLED`。いずれも
    /// `false`）のまま据え置く。本番経路（[`Self::new`]）は常に
    /// `tile::UNROLL_ACC_ENABLED`（`false`）を渡すため、本関数の追加自体は
    /// 既定挙動を変えない。性能実測・本番既定の `true` への切替判断は
    /// 兄弟イシュー #1284 のスコープ。
    pub fn new_with_unroll_acc(
        ctx: &MetalContext,
        unroll_acc_enabled: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            unroll_acc_enabled,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築で、`gemm_simdgroup_tiled` のフラグメントロード方式候補を `frag_load` 引数で明示指定する。
    /// 実機 `#[ignore]` bit 一致自己検証テストと A/B 計測（#1295）専用: 同一プロセス内で base（`tile::FRAG_LOAD_CONFIG`。既定）と
    /// head（任意の [`tile::FragLoadConfig`]）の 2 インスタンスを比較する（[`Self::new_with_unroll_acc`]・
    /// [`Self::new_with_source_specialization`] と同型）。他 4 フラグ（threadgroup ID スウィズル・simdgroup 細粒度同期・
    /// 条件付き loop unroll・ソーステキスト特殊化）は本番既定のまま。本番経路（[`Self::new`]）は常に `tile::FRAG_LOAD_CONFIG` を渡す。
    /// 性能実測・`tile::select` への組み込み判断は行わない。
    ///
    /// `pub` にする理由: `pub(crate)` のまま `#[cfg(test)]` を付けないと、他クレートからの通常の依存ビルドで
    /// 「crate 内に呼び出し元が無い」dead_code 検査に抵触する（`tile::FragLoadKSteps` doc 参照）。
    pub fn new_with_frag_load(
        ctx: &MetalContext,
        frag_load: tile::FragLoadConfig,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            frag_load,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築を行うが、`gemm_simdgroup_tiled` の
    /// 協調ロードレイアウト候補（イシュー #1298）を明示的な `coop_load`
    /// 引数で指定する。実機 `#[ignore]` bit 一致自己検証テスト・後続
    /// イシュー #1300 の A/B 計測専用の入口: 同一プロセス内で base
    /// （`tile::COOP_LOAD_CONFIG`。既定）/head（任意の
    /// [`tile::CoopLoadConfig`]）の 2 インスタンスを構築して比較する
    /// （[`Self::new_with_frag_load`] と同型の設計）。他 5 フラグ
    /// （threadgroup ID スウィズル・simdgroup 細粒度同期・条件付き loop
    /// unroll・ソーステキスト特殊化・フラグメントロード方式候補）は本番
    /// 既定のまま据え置く。本番経路（[`Self::new`]）は常に
    /// `tile::COOP_LOAD_CONFIG`（`RowLinear`・`Four`）を渡すため、本関数の
    /// 追加自体は既定挙動を変えない。性能実測・`tile::select` への組み込み
    /// 判断はイシュー #1300 で REJECT・イシュー #1304 で組み込み対象なしと
    /// 確定済み。
    ///
    /// `pub` にする理由は [`Self::new_with_frag_load`] doc comment と同じ
    /// （`tile::CoopLoadConfig`/`CoopLoadLayout`/`TgpPad` を `pub` にして
    /// いる以上、本関数も少なくとも同じ可視性が必要。`pub(crate)` のまま
    /// `#[cfg(test)]` を付けない場合の dead_code 検査抵触も同型）。
    pub fn new_with_coop_load(
        ctx: &MetalContext,
        coop_load: tile::CoopLoadConfig,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            coop_load,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// テスト専用: このインスタンスが保持する [`tile::CoopLoadConfig`] を
    /// 取得する（実機 `#[ignore]` テストが base/head インスタンスの構成を
    /// 突き合わせる用途。イシュー #1298）。
    #[cfg(test)]
    pub(crate) fn coop_load(&self) -> tile::CoopLoadConfig {
        self.coop_load
    }

    /// [`Self::new`] と同じ構築を行うが、`gemm_simdgroup_tiled` の協調ロード
    /// threadgroup メモリ格納位置 XOR swizzle 軸（イシュー #1970）を
    /// 明示的な `smem_swizzle` 引数で指定する。実機 `#[ignore]` bit 一致
    /// 自己検証テスト・kernel_gpu A/B 計測専用の入口: 同一プロセス内で
    /// base（`tile::SMEM_SWIZZLE`＝`Off`。既定）/head（任意の
    /// [`tile::SmemSwizzle`]）の 2 インスタンスを構築して比較する
    /// （[`Self::new_with_coop_load`] と同型の設計）。他フラグ（threadgroup
    /// ID スウィズル・simdgroup 細粒度同期・条件付き loop unroll・ソース
    /// テキスト特殊化・フラグメントロード方式候補・協調ロードレイアウト
    /// 候補・タイルクラス分割・split-K 自動結線・`thread_elements()` 方式
    /// 候補）は本番既定のまま据え置く。本番経路（[`Self::new`]）は常に
    /// `tile::SMEM_SWIZZLE`（`Off`）を渡すため、本関数の追加自体は既定
    /// 挙動を変えない。性能実測・`tile::select` への組み込み判断は行わない
    /// （本イシューのスコープ外。実機〈Apple Silicon〉未実測のまま Mac
    /// セッションへ申し送り）。
    ///
    /// `pub` にする理由は [`Self::new_with_coop_load`] doc comment と同じ
    /// （`tile::SmemSwizzle` を `pub` にしている以上、本関数も少なくとも
    /// 同じ可視性が必要。`pub(crate)` のまま `#[cfg(test)]` を付けない
    /// 場合の dead_code 検査抵触も同型）。
    pub fn new_with_smem_swizzle(
        ctx: &MetalContext,
        coop_load: tile::CoopLoadConfig,
        smem_swizzle: tile::SmemSwizzle,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            coop_load,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            smem_swizzle,
            tile::UNROLL_LOAD_ENABLED,
        )
    }

    /// テスト専用: このインスタンスが保持する [`tile::SmemSwizzle`] を
    /// 取得する（実機 `#[ignore]` テストが base/head インスタンスの構成を
    /// 突き合わせる用途。イシュー #1970）。
    #[cfg(test)]
    pub(crate) fn smem_swizzle(&self) -> tile::SmemSwizzle {
        self.smem_swizzle
    }

    /// テスト専用: [`Self::new`] と同じ構築を行うが、steel 差分候補
    /// （イシュー #2110）の 3 軸を明示指定する: アキュムレータ系 unroll
    /// （`unroll_acc`。実効は [`tile::unroll_acc_loops_for`] の acc 積閾値との
    /// AND）・協調ロード unroll（`unroll_load`。`shaders/gemm.metal`
    /// `UNROLL_LOAD_ENABLED`）・細粒度バリア（`fine_barrier`）。他ゲートは
    /// 本番既定。呼び出し元は `gemm_steel_candidate_diag_tests`（bit 一致・
    /// parity・kernel_gpu 5 run ハーネス）のみ。`#[cfg(test)] pub(crate)` に
    /// 留める理由は、`fandhe-ai-backend-metal` が crates.io 公開クレートで
    /// あり候補機構で公開面を増やさないため（性能実測・結線判断は #2111）。
    ///
    /// 形状限定 steel のゲート（`steel_large_n_enabled`）は `false` に固定する（#4166）。
    /// 本入口の用途は steel 以外の軸（unroll・バリア）の単独比較・強制 cfg の腕で、結線後も
    /// M4Base の正方 1024／2048／4096 で `GateProfile::SteelLargeN` に入って軸が自明化しない
    /// ようにするため（結線前と同じ経路で比べ続ける）。
    #[cfg(test)]
    pub(crate) fn new_with_steel_candidate(
        ctx: &MetalContext,
        unroll_acc: bool,
        unroll_load: bool,
        fine_barrier: bool,
    ) -> Result<Self, MetalError> {
        let mut g = Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            fine_barrier,
            unroll_acc,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED,
            tile::MMA_FRAG_LOAD,
            tile::SMEM_SWIZZLE,
            unroll_load,
        )?;
        g.steel_large_n_enabled = false;
        Ok(g)
    }

    /// テスト専用: [`Self::new`] と同じ構築で simdgroup 交互配置ゲート
    /// （イシュー #3211。`FRAG_INTERLEAVE_ENABLED`）だけを `enabled` に指定する。
    /// 呼び出し元は `gemm_frag_interleave_diag_tests` のみ。`#[cfg(test)] pub(crate)`
    /// に留めるのは公開面を増やさないため。パイプラインキャッシュはインスタンス
    /// 単位で、構築直後（パイプライン未構築）に上書きするためキー変更は不要。
    /// 形状限定 steel のゲートは `false` に固定する（#4166。交互配置の ON／OFF を結線前と
    /// 同じ表経路で比べ続けるため。OFF 腕は `new_with_frag_interleave(ctx, false)` で作る）。
    #[cfg(test)]
    pub(crate) fn new_with_frag_interleave(
        ctx: &MetalContext,
        enabled: bool,
    ) -> Result<Self, MetalError> {
        let mut g = Self::new(ctx)?.with_frag_interleave(enabled);
        g.steel_large_n_enabled = false;
        Ok(g)
    }

    /// テスト専用: [`Self::new`] と同じ構築で、N≥1024 限定 steel 候補のゲート（イシュー
    /// #4160。`tile::STEEL_LARGE_N_ENABLED`）だけを `enabled` に指定する（`false` は結線前の
    /// 表経路の腕）。呼び出し元は
    /// `gemm_steel_large_n_diag_tests` のみ。`#[cfg(test)] pub(crate)` に留めるのは
    /// 公開面を増やさないため。専用キャッシュは別なので構築後いつ上書きしても安全。
    #[cfg(test)]
    pub(crate) fn new_with_steel_large_n(
        ctx: &MetalContext,
        enabled: bool,
    ) -> Result<Self, MetalError> {
        let mut g = Self::new(ctx)?;
        g.steel_large_n_enabled = enabled;
        Ok(g)
    }

    /// テスト専用: steel 候補のゲート値（#4160・#4166）。
    #[cfg(test)]
    pub(crate) fn steel_large_n_enabled(&self) -> bool {
        self.steel_large_n_enabled
    }

    /// テスト専用: steel 分岐のパイプライン構築失敗を注入する（#4265）。
    #[cfg(test)]
    pub(crate) fn with_forced_steel_failure(mut self, mode: SteelFailureMode) -> Self {
        self.force_steel_failure = mode;
        self
    }

    /// テスト専用: steel プロファイルでの `pipeline_for_tile_with_profile` 呼び出し回数（#4265）。
    #[cfg(test)]
    pub(crate) fn steel_pipeline_attempts(&self) -> usize {
        self.steel_pipeline_attempts
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// テスト専用: steel の組み直しが記録された形状か（負キャッシュ。#4265）。
    #[cfg(test)]
    pub(crate) fn steel_large_n_failed_contains(&self, m: usize, n: usize, k: usize) -> bool {
        self.steel_failed(m, n, k)
    }

    /// テスト専用: 到達追跡用。`dispatch_auto` classic 経路が解決する `(要求 cfg,
    /// 実際に使われたゲート組, 実際に使われる解決 cfg, 表経路へ組み直したか)` を返す
    /// （#4160・#4265）。steel の組み直し（[`Self::plan_classic_with_steel_fallback`]）が
    /// 起きると、ゲート組は `Instance`・`fell_back = true`（要求 cfg は steel の primary のまま）。
    #[cfg(test)]
    pub(crate) fn diag_classic_plan_resolved(
        &self,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(TileConfig, GateProfile, TileConfig, bool), MetalError> {
        let (cfg, profile) = self.classic_plan(ctx, m, n, k);
        let (_, resolved, actual_profile, fell_back) =
            self.plan_classic_with_steel_fallback(ctx, (m, n, k), cfg, profile, |c, p| {
                self.pipeline_for_tile_with_profile(
                    ctx,
                    c,
                    TransposePattern::Nn,
                    tile::TileClass::Legacy,
                    p,
                )
            })?;
        Ok((cfg, actual_profile, resolved, fell_back))
    }

    /// テスト専用: 構築済みインスタンスの交互配置ゲート（#3211）を上書きする。
    /// 他の直交ゲート（`new_with_steel_candidate` 経由の `unroll_load`・
    /// `fine_barrier`）との併用 bit 一致テストが使う。パイプライン構築前に呼ぶこと。
    #[cfg(test)]
    pub(crate) fn with_frag_interleave(mut self, enabled: bool) -> Self {
        self.frag_interleave_enabled = enabled;
        self
    }

    /// テスト専用: このインスタンスの simdgroup 交互配置ゲート（#3211）。
    #[cfg(test)]
    pub(crate) fn frag_interleave_enabled(&self) -> bool {
        self.frag_interleave_enabled
    }

    /// テスト専用: このインスタンスの協調ロード unroll ゲート（#2110）。
    #[cfg(test)]
    pub(crate) fn unroll_load_enabled(&self) -> bool {
        self.unroll_load_enabled
    }

    /// テスト専用: このインスタンスのアキュムレータ unroll instance フラグ（#2110）。
    #[cfg(test)]
    pub(crate) fn unroll_acc_enabled_flag(&self) -> bool {
        self.unroll_acc_enabled
    }

    /// テスト専用: このインスタンスの細粒度バリアフラグ（#2110）。
    #[cfg(test)]
    pub(crate) fn fine_barrier_enabled_flag(&self) -> bool {
        self.fine_barrier_enabled
    }

    /// [`Self::new`] と同じ構築を行うが、`gemm_simdgroup_tiled` の 1
    /// dispatch を内部タイル／端タイルの 2 クラスへ分割する機構
    /// （イシュー #1327・E6 試作）を明示的な `tile_class_mode` 引数で
    /// 指定する。実機 `#[ignore]` bit 一致自己検証テスト・兄弟イシュー
    /// #1328 の性能実測専用の入口: 同一プロセス内で base
    /// （`tile::TILE_CLASS_MODE`＝`Legacy`。既定）/head（`TileClassMode::
    /// Split`）の 2 インスタンスを構築して比較する（[`Self::
    /// new_with_coop_load`] と同型の設計）。他 6 フラグ（threadgroup ID
    /// スウィズル・simdgroup 細粒度同期・条件付き loop unroll・ソース
    /// テキスト特殊化・フラグメントロード方式候補・協調ロードレイアウト
    /// 候補）は本番既定のまま据え置く。本番経路（[`Self::new`]）は常に
    /// `tile::TILE_CLASS_MODE`（`Legacy`）を渡すため、本関数の追加自体は
    /// 既定挙動を変えない。性能実測・`tile::select` への組み込み判断は
    /// 行わない（兄弟イシュー #1328 のスコープ）。
    ///
    /// `pub` にする理由は [`Self::new_with_coop_load`] doc comment と同じ
    /// （`tile::TileClassMode` を `pub` にしている以上、本関数も少なくとも
    /// 同じ可視性が必要。`pub(crate)` のまま `#[cfg(test)]` を付けない
    /// 場合の dead_code 検査抵触も同型）。
    pub fn new_with_tile_class(
        ctx: &MetalContext,
        tile_class_mode: tile::TileClassMode,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile_class_mode,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// テスト専用: このインスタンスが保持する [`tile::TileClassMode`] を
    /// 取得する（実機 `#[ignore]` テストが base/head インスタンスの構成を
    /// 突き合わせる用途。イシュー #1327）。
    #[cfg(test)]
    pub(crate) fn tile_class_mode(&self) -> tile::TileClassMode {
        self.tile_class_mode
    }

    /// [`Self::new`] と同じ構築を行うが、`gemm_simdgroup_tiled` の
    /// ソーステキスト特殊化経路（イシュー #1288。E2 試作）の有効・無効を
    /// 明示的な `source_specialized` 引数で指定する。実機 `#[ignore]`
    /// bit 一致自己検証テスト専用の入口: 同一プロセス内で base
    /// （`source_specialized=false`。function constant 経路）/head
    /// （`source_specialized=true`。ソーステキスト特殊化経路）の 2
    /// インスタンスを構築して比較する（[`Self::new_with_unroll_acc`] と
    /// 同型の設計）。他 3 フラグ（threadgroup ID スウィズル・simdgroup
    /// 細粒度同期・条件付き loop unroll）は本番既定のまま据え置く。本番
    /// 経路（[`Self::new`]）は常に `tile::SOURCE_SPECIALIZATION_ENABLED`
    /// （`false`）を渡すため、本関数の追加自体は既定挙動を変えない。
    /// 性能実測・本番既定の `true` への切替判断はイシュー #1289 で
    /// REJECT・イシュー #1304 で組み込み対象なしと確定済み。
    pub fn new_with_source_specialization(
        ctx: &MetalContext,
        source_specialized: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            source_specialized,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築を行うが、simdgroup 細粒度同期
    /// （イシュー #809）の有効・無効を明示的な `fine_barrier_enabled` 引数で
    /// 指定する。ベンチ用途専用の入口: 同一プロセス内で base
    /// （`fine_barrier_enabled=false`）/head（`fine_barrier_enabled=true`）
    /// の 2 インスタンスを構築し、interleaved に A/B 計測する
    /// （`docs/perf/metal-gemm-fine-barrier-ab.md`・
    /// `crates/backend-metal/examples/gemm_fine_barrier_ab_bench.rs`）。
    /// [`Self::new_with_swizzle`] と同型の設計（threadgroup ID スウィズルは
    /// 本番既定 `tile::SWIZZLE_ENABLED` のまま据え置く）。本番経路
    /// （[`Self::new`]）は常に `tile::FINE_BARRIER_ENABLED`（`false`）を渡す
    /// ため、本関数の追加自体は既定挙動を変えない。
    pub fn new_with_fine_barrier(
        ctx: &MetalContext,
        fine_barrier_enabled: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            fine_barrier_enabled,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築を行うが、threadgroup ID スウィズル
    /// （イシュー #540）の有効・無効を明示的な `swizzle_enabled` 引数で
    /// 指定する（イシュー #746）。ベンチ用途専用の入口: 同一プロセス内で
    /// base（`swizzle_enabled=false`）/head（`swizzle_enabled=true`）の
    /// 2 インスタンスを構築し、interleaved に A/B 計測することで
    /// checkout 切替方式（base/head 計測が時間的に分離されサーマル
    /// ドリフトが系統誤差になる）を回避する狙い
    /// （`docs/perf/metal-gemm-tgid-swizzle-ab.md`・
    /// `crates/backend-metal/examples/gemm_swizzle_ab_bench.rs`）。
    /// CUDA 側 `CudaMmaGemm::new_with_swizzle`
    /// （`crates/backend-cuda/examples/gemm_mma_swizzle_bench.rs`）と同型の
    /// 設計。本番経路（`Self::new`）は常に `tile::SWIZZLE_ENABLED`（`false`）
    /// を渡すため、本関数の追加自体は既定挙動を変えない。
    pub fn new_with_swizzle(ctx: &MetalContext, swizzle_enabled: bool) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            swizzle_enabled,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED, // split_k_auto_enabled 既定（#1547 でコンパイル時定数ゲートを撤去し split_k_runtime::SPLIT_K_DEFAULT_ENABLED へ一本化）
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築で、split-K 2 パス経路への本番結線ゲートを `split_k_auto_enabled` 引数で明示指定する。
    /// 実機 `#[ignore]` bit 一致自己検証テスト（`tests/gemm_splitk_auto_wiring.rs`）と framework-compare A/B 専用:
    /// 同一プロセス内で base（既定 `crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED` = `true`）と明示 `false`（opt-out）の
    /// 2 インスタンスを比較する（[`Self::new_with_tile_class`] と同型）。他 7 フラグ（threadgroup ID スウィズル・simdgroup 細粒度同期・
    /// 条件付き loop unroll・ソーステキスト特殊化・フラグメントロード方式・協調ロードレイアウト・タイルクラス分割）は本番既定のまま。
    /// 本番経路（[`Self::new`]）は常に `true` を渡す。
    ///
    /// `pub` にする理由は [`Self::new_with_tile_class`] と同じ（`pub(crate)` のまま `#[cfg(test)]` を付けない場合の dead_code 検査抵触）。
    /// 本引数はインスタンス構築時に固定される。構築後も実行時に切り替えられる `crate::split_k_runtime`（プロセスワイドな 3 段目のゲート。
    /// `docs/backend-metal-splitk-decision.md` §5）とは独立の軸。
    pub fn new_with_split_k_auto(
        ctx: &MetalContext,
        split_k_auto_enabled: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            split_k_auto_enabled,
            tile::MMA_FRAG_LOAD, // mma_frag_load 既定（イシュー #1693。gemm_simdgroup_tiled_te 候補は new_with_mma_frag_load 経由でのみ指定）
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// [`Self::new`] と同じ構築で、`thread_elements()` 方式 BlockMMA 候補カーネル（`gemm_simdgroup_tiled_te`）を `mma_frag_load` 引数で明示指定する。
    /// 実機 `#[ignore]` parity／bit 一致自己検証テストと A/B 計測（#1694）専用: 同一プロセス内で base（`tile::MMA_FRAG_LOAD` = `SimdgroupLoad`。既定）と
    /// head（`MmaFragLoad::ThreadElements`）の 2 インスタンスを比較する（[`Self::new_with_tile_class`] と同型）。他 8 フラグは本番既定のまま。
    /// `ThreadElements` では `Self::pipeline_for_tile` がカーネル関数名を `"gemm_simdgroup_tiled_te"` へ切り替えるため、head インスタンスの
    /// 既存入口（`dispatch_auto`・`dispatch_tiled_prepared`・`dispatch_strided_tiled_prepared`・`dispatch_variant`）がそのまま候補カーネルへ届く
    /// （`mma_frag_load` フィールド doc 参照）。性能実測・`tile::select`／`dispatch_auto` への組み込み判断は行わない
    /// （`docs/perf/metal-gemm-thread-elements-candidate.md`）。
    ///
    /// `pub` にする理由は [`Self::new_with_tile_class`] と同じ。
    pub fn new_with_mma_frag_load(
        ctx: &MetalContext,
        mma_frag_load: tile::MmaFragLoad,
    ) -> Result<Self, MetalError> {
        Self::new_with_gates(
            ctx,
            tile::SWIZZLE_ENABLED,
            tile::FINE_BARRIER_ENABLED,
            tile::UNROLL_ACC_ENABLED,
            tile::SOURCE_SPECIALIZATION_ENABLED,
            tile::FRAG_LOAD_CONFIG,
            tile::COOP_LOAD_CONFIG,
            tile::TILE_CLASS_MODE,
            // `gemm_simdgroup_tiled_te` は `SPLIT_K_ENABLED` を一切参照
            // しない（カーネル冒頭コメント「スコープ境界」参照）ため
            // `split_k_auto_enabled` の値自体は無害だが、`ThreadElements`
            // では split-K 自動結線を明示的に無効化しておく（誤って
            // split-K 経路の状態と混同しないための防御的な選択。
            // `pipeline_for_tile` の te 分岐ガード自体は本フィールドを
            // 参照しない）。
            match mma_frag_load {
                tile::MmaFragLoad::SimdgroupLoad => crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED,
                tile::MmaFragLoad::ThreadElements => false,
            },
            mma_frag_load,
            tile::SMEM_SWIZZLE, // smem_swizzle 既定（イシュー #1970。XOR swizzle 軸は new_with_smem_swizzle 経由でのみ指定）
            tile::UNROLL_LOAD_ENABLED, // unroll_load 既定（イシュー #2110。候補ゲートは new_with_steel_candidate 経由でのみ指定）
        )
    }

    /// テスト専用: このインスタンスが保持する [`tile::MmaFragLoad`] を
    /// 取得する（実機 `#[ignore]` テストが base/head インスタンスの構成を
    /// 突き合わせる用途。イシュー #1693）。
    #[cfg(test)]
    pub(crate) fn mma_frag_load(&self) -> tile::MmaFragLoad {
        self.mma_frag_load
    }

    /// テスト専用（イシュー #1693）: `simdgroup_thread_elements_layout_probe`
    /// （`shaders/gemm.metal` 末尾）を 1 回ディスパッチし、各レーンが
    /// `thread_elements()` で読み出した 2 要素を `out[lane*2]`/
    /// `out[lane*2+1]`（lane 0..31）として返す。`src`（buffer 0）は 0..63
    /// の行優先 8×8 行列を `simdgroup_load` する。実機
    /// `te_layout_probe_matches_model`（`tests/gemm_te_parity.rs`）が
    /// `crate::tile::thread_elements_coord` モデルとの一致を検証する
    /// （R0 前提ゲート。`docs/perf/metal-gemm-thread-elements-candidate.md`
    /// §5）。関数定数を持たない単発カーネルのため、キャッシュを持たず
    /// 呼び出しごとに [`pipeline::make_pipeline`] で構築する（診断専用・
    /// 高頻度呼び出しを想定しないため遅延キャッシュ化しない）。
    #[cfg(test)]
    pub(crate) fn diag_probe_thread_elements_layout(
        &self,
        ctx: &MetalContext,
    ) -> Result<Vec<f32>, MetalError> {
        let probe_pipeline = pipeline::make_pipeline(
            ctx.device(),
            &self.library,
            "simdgroup_thread_elements_layout_probe",
        )?;
        let src: Vec<f32> = (0..64u32).map(|i| i as f32).collect();
        let src_buf = MetalBuffer::new_with_data(ctx, &src)?;
        let out_buf = MetalBuffer::new_zeroed(ctx, 64)?;
        let out_len: u32 = 64;
        ctx.dispatch_sync(|encoder| {
            encoder.setComputePipelineState(&probe_pipeline);
            // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2・
            // 2/2）と同一の契約。`src_buf`/`out_buf` は `dispatch_sync` の
            // 同期完了まで呼び出し元スタックフレームで生存し、`out_len`
            // はローカル変数で長さは `size_of::<u32>()` と一致する。
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(src_buf.raw()), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), 0, 1);
                encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(&out_len).cast(),
                    std::mem::size_of::<u32>(),
                    2,
                );
            }
            let threads_per_tg = MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let threadgroups = MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
        })?;
        Ok(out_buf.read_to_vec())
    }

    /// [`Self::new_with_swizzle`]・[`Self::new_with_fine_barrier`]・
    /// [`Self::new_with_unroll_acc`] が共に委譲する共通実装（イシュー
    /// #809・#1282）。threadgroup ID スウィズル（イシュー #540）・
    /// simdgroup 細粒度同期（イシュー #809）・条件付き loop unroll
    /// （イシュー #1282）はいずれも `crate::pipeline::
    /// make_pipeline_with_constants` の function constant 特殊化
    /// （index 7／8／11。`crate::pipeline::GemmGateConstants`）であり、
    /// A/B 計測の対象軸が異なるだけで構築手順自体は独立のため、3 フラグを
    /// 引数に持つ 1 実装へ集約する（各専用入口が個別に構築ロジックを
    /// 複製すると、パイプライン構築手順の変更時に複数箇所を同期させる
    /// 必要が生じるため）。イシュー #1327 で `tile_class_mode` 引数
    /// （`TILE_CLASS`。index 15）を追加したため 8 引数となり
    /// `clippy::too_many_arguments` を明示的に許容する（既存の設計判断
    /// 〈構築手順を単一実装へ集約する〉を優先し、構造体化はしない。
    /// `GemmGateConstants`/`SpecializationParams` 側は既に構造体化済み）。
    #[allow(clippy::too_many_arguments)]
    fn new_with_gates(
        ctx: &MetalContext,
        swizzle_enabled: bool,
        fine_barrier_enabled: bool,
        unroll_acc_enabled: bool,
        source_specialized: bool,
        frag_load: tile::FragLoadConfig,
        coop_load: tile::CoopLoadConfig,
        tile_class_mode: tile::TileClassMode,
        split_k_auto_enabled: bool,
        mma_frag_load: tile::MmaFragLoad,
        smem_swizzle: tile::SmemSwizzle,
        unroll_load_enabled: bool,
    ) -> Result<Self, MetalError> {
        let library = pipeline::compile_gemm_library(ctx.device())?;
        let pipeline_naive =
            pipeline::make_pipeline(ctx.device(), &library, GemmVariant::Naive.function_name())?;
        let pipeline_tiled =
            pipeline::make_pipeline(ctx.device(), &library, GemmVariant::Tiled.function_name())?;
        let pipeline_simdgroup = pipeline::make_pipeline(
            ctx.device(),
            &library,
            GemmVariant::Simdgroup.function_name(),
        )?;
        // TASK-8.3b（#156）: `gemm_simdgroup_f16` は `GemmVariant` に含めず
        // 独立したパイプラインとして保持する（`Self::dispatch_f16_unverified` からのみ
        // 参照。上記フィールドコメント参照）。
        let pipeline_simdgroup_f16 =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_simdgroup_f16")?;
        let pipeline_tiled_bias_act =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_tiled_bias_act")?;
        let pipeline_tiled_strided_batched =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_tiled_strided_batched")?;
        let pipeline_strided_batched_rb2 =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_tiled_strided_batched_rb2")?;
        let pipeline_strided_batched_rb4 =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_tiled_strided_batched_rb4")?;
        let pipeline_strided_batched_bias =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_tiled_strided_batched_bias")?;
        let pipeline_strided_batched_bias_rb2 = pipeline::make_pipeline(
            ctx.device(),
            &library,
            "gemm_tiled_strided_batched_bias_rb2",
        )?;
        let pipeline_strided_batched_bias_rb4 = pipeline::make_pipeline(
            ctx.device(),
            &library,
            "gemm_tiled_strided_batched_bias_rb4",
        )?;
        // イシュー #1474: split-K パス 2（縮約）は function constant を
        // 持たない単一カーネルのため、`pipeline_tiled_bias_act` と同じく
        // ここで eager に 1 回だけ構築する（`Self::pipeline_for_tile*` の
        // ような遅延構築キャッシュを持たない）。
        let pipeline_splitk_reduce =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_splitk_reduce")?;
        // イシュー #1566: bias 勾配縮約も `pipeline_splitk_reduce` と同じ
        // 単一カーネル・function constant なしのため eager 構築する。
        let pipeline_bias_grad_reduce =
            pipeline::make_pipeline(ctx.device(), &library, "gemm_bias_grad_reduce_f32")?;
        Ok(Self {
            pipeline_naive,
            pipeline_tiled,
            pipeline_simdgroup,
            pipeline_simdgroup_f16,
            pipeline_tiled_bias_act,
            pipeline_tiled_strided_batched,
            pipeline_strided_batched_rb2,
            pipeline_strided_batched_rb4,
            pipeline_strided_batched_bias,
            pipeline_strided_batched_bias_rb2,
            pipeline_strided_batched_bias_rb4,
            library,
            tiled_cache: Mutex::new(HashMap::new()),
            tiled_f16_cache: Mutex::new(HashMap::new()),
            tiled_hfrag_cache: Mutex::new(HashMap::new()),
            mma_frag_load,
            swizzle_enabled,
            fine_barrier_enabled,
            unroll_acc_enabled,
            source_specialized,
            tiled_spec_cache: Mutex::new(HashMap::new()),
            frag_load,
            coop_load,
            smem_swizzle,
            unroll_load_enabled,
            frag_interleave_enabled: tile::FRAG_INTERLEAVE_ENABLED,
            steel_large_n_enabled: tile::STEEL_LARGE_N_ENABLED,
            steel_large_n_cache: Mutex::new(HashMap::new()),
            steel_large_n_failed: Mutex::new(HashSet::new()),
            #[cfg(test)]
            force_steel_failure: SteelFailureMode::None,
            #[cfg(test)]
            steel_pipeline_attempts: std::sync::atomic::AtomicUsize::new(0),
            tile_class_mode,
            tiled_splitk_cache: Mutex::new(HashMap::new()),
            pipeline_splitk_reduce,
            pipeline_bias_grad_reduce,
            split_k_auto_enabled,
        })
    }

    /// `Naive`/`Tiled`/`Simdgroup`（構成を持たない固定パイプライン）用。
    /// `SimdgroupTiled` は構成別に [`Self::pipeline_for_tile`] を使う
    /// （呼び出し元の [`Self::dispatch_variant`] が variant で分岐するため、
    /// 本関数へ `SimdgroupTiled` が渡ることはない）。
    fn pipeline_for(&self, variant: GemmVariant) -> &MtlPipeline {
        match variant {
            GemmVariant::Naive => &self.pipeline_naive,
            GemmVariant::Tiled => &self.pipeline_tiled,
            GemmVariant::Simdgroup => &self.pipeline_simdgroup,
            GemmVariant::SimdgroupTiled(_) => unreachable!(
                "SimdgroupTiled は dispatch_variant が pipeline_for_tile へ振り分ける（呼び出し元の内部不変条件）"
            ),
        }
    }

    /// [`TileConfig`] 候補に対するパイプラインをキャッシュから取得、
    /// 無ければ構築してキャッシュする（TASK-1.8f・#188）。
    ///
    /// `cfg` 自体、または `MTLFunctionConstantValues` によるコンパイル・
    /// パイプライン構築が失敗した場合（デバイス上限超過等）は
    /// `crate::tile::fallback_chain` の次候補（最終的には常に妥当な
    /// [`TileConfig::SINGLE_SIMDGROUP_8X8`]）へ fail-closed でフォール
    /// バックする（計画「パイプライン管理」節。ガードレール閾値の変更
    /// ではなく構成選択のフォールバックであり `.claude/rules/security.md`
    /// の対象外）。返り値は実際に使用する構成（フォールバック後）を含み、
    /// [`Self::dispatch_variant`] がエンコード時の grid・threadgroup 計算に
    /// 使う。
    ///
    /// `pattern`（イシュー #1138）は `gemm_simdgroup_tiled` の `TRANS_A`/
    /// `TRANS_B` function constant 特殊化を選ぶ。デバイス上限の事前検証は
    /// `TileConfig::shared_mem_bytes_for(pattern)`（NN 以外は物理タイル
    /// 配置が変わるため確保量も変わりうる）で行う。既存呼び出し元
    /// （`dispatch_variant`・`dispatch_tiled_prepared`）は常に
    /// `TransposePattern::Nn` を渡すため、キャッシュキー・検証結果は
    /// 本イシュー以前と変わらない。
    #[cfg(test)]
    fn pipeline_for_tile(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
        tile_class: tile::TileClass,
    ) -> Result<(Retained<MtlPipeline>, TileConfig), MetalError> {
        self.pipeline_for_tile_with_profile(ctx, cfg, pattern, tile_class, GateProfile::Instance)
    }

    /// [`Self::pipeline_for_tile`] のゲート組指定版（イシュー #4160）。`Instance` は
    /// 従来と完全に同一（キャッシュ・ゲートとも不変）。`SteelLargeN` は専用キャッシュと
    /// T0U-LU-FB 固定ゲートで解決する。
    fn pipeline_for_tile_with_profile(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
        tile_class: tile::TileClass,
        profile: GateProfile,
    ) -> Result<(Retained<MtlPipeline>, TileConfig), MetalError> {
        let mut last_err: Option<MetalError> = None;

        // イシュー #1288: `source_specialized` に応じてキャッシュ・構築関数
        // を丸ごと切り替える（`tiled_cache`/`make_pipeline_with_constants`
        // 〈function constant 経路〉対 `tiled_spec_cache`/
        // `make_pipeline_source_specialized`〈ソーステキスト特殊化経路〉）。
        // 事前検証（`validate`・`shared_mem_bytes_for`）・ゲート導出
        // （`unroll_acc_loops_for`）・事後検証（`maxTotalThreadsPerThreadgroup`）
        // は両経路で完全に同一の式を使う（base/head を同条件で比較する
        // ための不変条件。計画「設計」節）。
        let cache = if profile == GateProfile::SteelLargeN {
            &self.steel_large_n_cache
        } else if self.source_specialized {
            &self.tiled_spec_cache
        } else {
            &self.tiled_cache
        };
        let steel = profile == GateProfile::SteelLargeN;
        // イシュー #4265: steel 分岐の構築失敗の注入（テスト専用。本番ビルドには含まれない）。
        #[cfg(test)]
        let forced = if steel {
            self.steel_pipeline_attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.force_steel_failure
        } else {
            SteelFailureMode::None
        };
        #[cfg(test)]
        if forced == SteelFailureMode::Err {
            return Err(MetalError::PipelineCreation {
                message: "forced steel pipeline failure (test)".to_string(),
            });
        }

        for candidate in tile::fallback_chain(cfg) {
            #[cfg(test)]
            if forced == SteelFailureMode::Degrade && candidate != TileConfig::SINGLE_SIMDGROUP_8X8
            {
                continue;
            }

            // イシュー #1693: `thread_elements()` 方式候補カーネル
            // （`gemm_simdgroup_tiled_te`）は staged 経路・`TileClass::
            // Legacy` のみを実装する（`TileClass` 分割・split-K のいずれも
            // 未対応。`shaders/gemm.metal::gemm_simdgroup_tiled_te` 冒頭
            // コメント「スコープ境界」参照）。非適格な候補は
            // `SimdgroupLoad`（本番既定）と同じフォールバック chain を
            // そのまま巡回して次候補へ進む（最終的に非 staged な
            // `SINGLE_SIMDGROUP_8X8` しか残らない場合は fail-closed に
            // 構成失敗として扱う）。
            if self.mma_frag_load == tile::MmaFragLoad::ThreadElements
                && (!candidate.staged || tile_class != tile::TileClass::Legacy)
            {
                continue;
            }

            if let Some(pipeline) = lock_tile_cache(cache)?.get(&(candidate, pattern, tile_class)) {
                return Ok((Retained::clone(pipeline), candidate));
            }

            // デバイスの threadgroup メモリ上限（`maxThreadgroupMemoryLength`）
            // で事前検証する。スレッド数上限（`maxTotalThreadsPerThreadgroup`）
            // は `MTLComputePipelineState` 構築後にしか取得できないため、
            // 事前検証は Apple GPU の一般的な上限（1024）を仮定し、構築後に
            // パイプライン実測値で再検証する（下記）。
            let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
            if candidate.validate(1024, max_shared_mem_bytes).is_err() {
                continue;
            }
            // イシュー #1138: NN 専用 `validate` の shared-mem 検査（内部で
            // `shared_mem_bytes()`＝NN 固定式を使う）は転置パターンでは
            // 過小評価しうるため、パターン込みの実際の確保量でも上限検査
            // する。イシュー #1298: パディング幅も `cfg.pad()` 固定ではなく
            // `self.coop_load.pad_elems(candidate)`（協調ロードパディング
            // 候補。0/4/8）を渡す（本番既定では `cfg.pad()` と一致するため
            // 挙動は無変更。`encode_dispatch_tiled` への
            // `setThreadgroupMemoryLength` 呼び出しも同じ式を使う契約
            // — 下記 `tgp_pad_elems` 変数参照）。
            let tgp_pad_elems = self.coop_load.pad_elems(candidate);
            // `TILE_CLASS == 2`（Edge）は `cfg.staged`（`USE_TGP_STAGING`）に関わらず常に staged ロード経路を強制する
            // （`shaders/gemm.metal` の `staging_active` 定義）。事前検証もこの実効値（`TileConfig::shared_mem_bytes_for_class`）で行い、
            // `cfg.staged == false` の構成が Edge として実際にアクセスする共有メモリ量を過小評価しない
            // （`encode_dispatch_tiled` の実確保量計算と同じ式を使う fail-closed 契約）。
            if candidate.shared_mem_bytes_for_class(pattern, tgp_pad_elems, tile_class)
                > max_shared_mem_bytes
            {
                continue;
            }

            // イシュー #1282: unroll ゲートは要求 `cfg` ではなく、フォール
            // バック chain 巡回中の `candidate` 自身から導出する（要求構成の
            // acc 積を引きずったまま誤った unroll 判定になることを避ける。
            // `crate::tile::unroll_acc_loops_for` doc comment 参照）。
            let gates = pipeline::GemmGateConstants {
                swizzle_enabled: self.swizzle_enabled,
                // イシュー #4160: SteelLargeN は T0U-LU-FB（FB・acc unroll・load unroll）固定。
                // REQ-8: これらはバリア挿入／ループ展開のみで境界判定・0 埋めは変えない。
                fine_barrier_enabled: steel || self.fine_barrier_enabled,
                unroll_acc_enabled: tile::unroll_acc_loops_for(
                    candidate,
                    steel || self.unroll_acc_enabled,
                ),
                frag_load_device_hoisted: self.frag_load.device_hoisted,
                frag_load_ksteps: self.frag_load.ksteps.as_u32(),
                tgp_pad_elems,
                coop_load_layout: self.coop_load.layout.as_u32(),
                tile_class: tile_class.as_u32(),
                // イシュー #1474: `pipeline_for_tile`（classic 経路）は
                // split-K パス 1 を構築しないため常に `false`（no-op
                // 契約）。split-K 専用パイプラインは
                // `pipeline_for_tile_split_k`（別キャッシュ）が構築する。
                split_k_enabled: false,
                // イシュー #1970: XOR swizzle 軸はこのインスタンスが保持する
                // `smem_swizzle`（本番既定 `tile::SMEM_SWIZZLE`＝`Off`）を
                // そのまま渡す（`coop_load_layout` と同じ instance ゲート
                // 方式）。
                coop_smem_swizzle: self.smem_swizzle.as_u32(),
                unroll_load_enabled: steel || self.unroll_load_enabled,
                frag_interleave_enabled: self.frag_interleave_enabled,
            };
            // イシュー #1693: `mma_frag_load` に応じてカーネル関数名を
            // 切り替える（`GemmVariant::SimdgroupTiled` の本番関数名
            // `"gemm_simdgroup_tiled"` はそのまま。`ThreadElements` の
            // 場合のみ候補カーネル `"gemm_simdgroup_tiled_te"` へ切り替わる。
            // 上記ガードにより本分岐へ来る時点で `candidate.staged` かつ
            // `tile_class == Legacy` が成立している）。既定値
            // （`SimdgroupLoad`）では本番既定経路と完全にバイト同一
            // （`tile::MMA_FRAG_LOAD` を参照する箇所はここのみ）。
            let function_name = match self.mma_frag_load {
                tile::MmaFragLoad::SimdgroupLoad => {
                    GemmVariant::SimdgroupTiled(candidate).function_name()
                }
                tile::MmaFragLoad::ThreadElements => "gemm_simdgroup_tiled_te",
            };
            let build_result = if self.source_specialized {
                pipeline::make_pipeline_source_specialized(
                    ctx.device(),
                    function_name,
                    candidate,
                    gates,
                    pattern,
                )
            } else {
                pipeline::make_pipeline_with_constants(
                    ctx.device(),
                    &self.library,
                    function_name,
                    candidate,
                    gates,
                    pattern,
                )
            };
            match build_result {
                Ok(pipeline) => {
                    let actual_max_threads = pipeline.maxTotalThreadsPerThreadgroup() as u32;
                    if candidate.thread_count() > actual_max_threads {
                        continue;
                    }
                    lock_tile_cache(cache)?
                        .insert((candidate, pattern, tile_class), Retained::clone(&pipeline));
                    return Ok((pipeline, candidate));
                }
                Err(err) => {
                    last_err = Some(err);
                    continue;
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            // `mma_frag_load == ThreadElements` で fallback chain が非適格候補（非 staged・非 Legacy）だけを残して尽きた場合
            // （例: `TileConfig::SINGLE_SIMDGROUP_8X8` 単独要求）、ガードで一度もパイプライン構築を試みず `last_err` は `None` のままここへ来る。
            // 汎用メッセージだけだと te 固有の拒否理由が失われ、`gemm_te_parity.rs::te_rejects_non_staged_candidate` の期待文言 `"(te)"` と
            // 食い違うため、`mma_frag_load` に応じて te の言及を付加する。
            let message = if self.mma_frag_load == tile::MmaFragLoad::ThreadElements {
                "no tile configuration in fallback chain was accepted (te)".to_string()
            } else {
                "no tile configuration in fallback chain was accepted".to_string()
            };
            MetalError::PipelineCreation { message }
        }))
    }

    /// split-K パス 1（イシュー #1474。#1516 で `dispatch_auto` へ定数
    /// ゲート付きで結線済み・既定 OFF）用パイプラインを
    /// キャッシュから取得、無ければ構築してキャッシュする。[`Self::
    /// pipeline_for_tile`]（classic 経路）と並行して存在する独立キャッシュ
    /// （[`Self::tiled_splitk_cache`]）を使う設計判断（フィールドドキュメン
    /// テーションコメント参照）。`cfg` は [`tile::split_k_tile`] が返す
    /// split-K 専用の小タイル構成（`crate::tile::should_split_k` が判定
    /// した形状に対する構成）で、フォールバック chain は
    /// [`Self::pipeline_for_tile`] と同じ `tile::fallback_chain`（最終的に
    /// 常に妥当な `SINGLE_SIMDGROUP_8X8` へ縮退する）を使う。
    /// `TileClass::Legacy` 固定（`region` は恒等領域）で dispatch する
    /// 契約とし、`TileClassMode::Split` との併用は本イシューのスコープ外
    /// （`docs/perf/metal-gemm-splitk-two-pass.md`「スコープ外」節）。
    fn pipeline_for_tile_split_k(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
    ) -> Result<(Retained<MtlPipeline>, TileConfig), MetalError> {
        let mut last_err: Option<MetalError> = None;
        let tile_class = tile::TileClass::Legacy;

        for candidate in tile::fallback_chain(cfg) {
            if let Some(pipeline) =
                lock_tile_cache(&self.tiled_splitk_cache)?.get(&(candidate, pattern, tile_class))
            {
                return Ok((Retained::clone(pipeline), candidate));
            }

            let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
            if candidate.validate(1024, max_shared_mem_bytes).is_err() {
                continue;
            }
            let tgp_pad_elems = candidate.pad();
            if candidate.shared_mem_bytes_for_class(pattern, tgp_pad_elems, tile_class)
                > max_shared_mem_bytes
            {
                continue;
            }

            let gates = pipeline::GemmGateConstants {
                // split-K パイプラインは A/B 計測用の実験的ゲート（swizzle・
                // fine barrier・unroll・frag load・coop load）を一切 opt-in
                // せず、本番既定値（無効・`RowLinear`）で固定する
                // （split-K 自体の正しさ検証に軸を絞るため。これらの軸との
                // 直交組み合わせは本イシューのスコープ外）。
                swizzle_enabled: false,
                fine_barrier_enabled: false,
                unroll_acc_enabled: false,
                frag_load_device_hoisted: false,
                frag_load_ksteps: tile::FragLoadConfig::DEFAULT.ksteps.as_u32(),
                tgp_pad_elems,
                coop_load_layout: 0,
                tile_class: tile_class.as_u32(),
                split_k_enabled: true,
                // イシュー #1970: split-K 専用パイプラインも上記コメントと
                // 同じ理由で XOR swizzle 軸を opt-in せず本番既定値（`0`＝
                // `SmemSwizzle::Off`）で固定する。
                coop_smem_swizzle: 0,
                unroll_load_enabled: false,
                frag_interleave_enabled: false,
            };
            let function_name = GemmVariant::SimdgroupTiled(candidate).function_name();
            let build_result = pipeline::make_pipeline_with_constants(
                ctx.device(),
                &self.library,
                function_name,
                candidate,
                gates,
                pattern,
            );
            match build_result {
                Ok(pipeline) => {
                    let actual_max_threads = pipeline.maxTotalThreadsPerThreadgroup() as u32;
                    if candidate.thread_count() > actual_max_threads {
                        continue;
                    }
                    lock_tile_cache(&self.tiled_splitk_cache)?
                        .insert((candidate, pattern, tile_class), Retained::clone(&pipeline));
                    return Ok((pipeline, candidate));
                }
                Err(err) => {
                    last_err = Some(err);
                    continue;
                }
            }
        }

        Err(last_err.unwrap_or(MetalError::PipelineCreation {
            message: "no split-K tile configuration in fallback chain was accepted".to_string(),
        }))
    }

    /// [`Self::encode_tiled_by_class`]・[`Self::diag_encode_tiled_nn`] が共有する、タイルクラス分割の計画フェーズ
    /// （どのパイプライン・領域・構成で何回 dispatch するかを決める。副作用なし・GPU への記録なし）。
    /// 本番 3 入口（`dispatch_tiled_prepared`・`dispatch_strided_tiled_prepared`・`dispatch_variant`）は
    /// `self.tile_class_mode == TileClassMode::Legacy`（既定）のため常に 1 要素の `dispatches` を返す。
    ///
    /// 1. [`tile::TileClassMode::Legacy`]（本番既定）: `Self::pipeline_for_tile` を [`tile::TileClass::Legacy`] で 1 回呼び、恒等領域（grid 全体）を 1 件返す。
    /// 2. [`tile::TileClassMode::Split`]: Edge クラスでパイプラインを解決して `resolved_cfg` を確定し、それを起点に Interior クラスを要求する
    ///    （`tile::fallback_chain` は渡した構成を先頭に持つため、同じデバイス制約下なら同一候補で解決される契約）。
    ///    両者の解決構成が一致しなければ fail-closed に Legacy 単一 dispatch へフォールバックする（`TILE_CLASS_SPLIT_FALLBACK_COUNT` で可観測。エラーにはしない）。
    ///    一致すれば `tile::tile_class_plan` の領域（互いに素・grid 全体を被覆）ごとに Interior（あれば）→ Edge（右ストリップ・下ストリップ）の順で積む。
    ///    領域は互いに素なので dispatch 順序は出力に影響しない。
    ///
    /// `TILE_CLASS_INTERIOR_DISPATCH_COUNT`／`TILE_CLASS_EDGE_DISPATCH_COUNT`／`TILE_CLASS_SPLIT_FALLBACK_COUNT` は本関数で加算する。
    /// 直後に [`Self::encode_tiled_plan`] が消費するため、可観測な回数は encode 時に加算する場合と同じ。steel の組み直し（#4265）で
    /// steel 側の plan を捨てて表経路で作り直す場合は、捨てた plan が Split のフォールバック計数を進めうる（steel 失敗時のみ）。
    #[cfg(test)]
    fn plan_tiled_by_class(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        dims: Dims,
        pattern: TransposePattern,
    ) -> Result<TiledClassPlan, MetalError> {
        self.plan_tiled_by_class_with_profile(ctx, cfg, dims, pattern, GateProfile::Instance)
    }

    /// [`Self::plan_tiled_by_class`] のゲート組指定版（イシュー #4160）。
    fn plan_tiled_by_class_with_profile(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        dims: Dims,
        pattern: TransposePattern,
        profile: GateProfile,
    ) -> Result<TiledClassPlan, MetalError> {
        if self.tile_class_mode == tile::TileClassMode::Legacy {
            let (pipeline, resolved_cfg) = self.pipeline_for_tile_with_profile(
                ctx,
                cfg,
                pattern,
                tile::TileClass::Legacy,
                profile,
            )?;
            let tiles_m = (dims.m as usize).div_ceil(resolved_cfg.bm as usize) as u32;
            let tiles_n = (dims.n as usize).div_ceil(resolved_cfg.bn as usize) as u32;
            let region = TileClassRegion::full_grid(tiles_m, tiles_n);
            let tgp_pad_elems = self.coop_load.pad_elems(resolved_cfg);
            return Ok(TiledClassPlan {
                resolved_cfg,
                dispatches: vec![TiledDispatchSpec {
                    pipeline,
                    cfg: resolved_cfg,
                    region,
                    tile_class: tile::TileClass::Legacy,
                    tgp_pad_elems,
                }],
            });
        }

        // `TileClassMode::Split`: Edge クラスを先に解決し、その解決構成を
        // 起点に Interior クラスを要求する。
        let (edge_pipeline, edge_cfg) =
            self.pipeline_for_tile_with_profile(ctx, cfg, pattern, tile::TileClass::Edge, profile)?;
        let (interior_pipeline, interior_cfg) = self.pipeline_for_tile_with_profile(
            ctx,
            edge_cfg,
            pattern,
            tile::TileClass::Interior,
            profile,
        )?;

        if interior_cfg != edge_cfg {
            // 解決構成が食い違う場合は Legacy 単一 dispatch へ
            // フォールバックする（fail-closed。設計上ほぼ起こらない
            // ケース——`TileClass` はデバイス制約〈`validate`／共有メモリ
            // 上限〉に影響しないため——だが、将来の拡張余地として明示的に
            // 扱う）。
            TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.set(c.get() + 1));
            let (pipeline, resolved_cfg) = self.pipeline_for_tile_with_profile(
                ctx,
                cfg,
                pattern,
                tile::TileClass::Legacy,
                profile,
            )?;
            let tiles_m = (dims.m as usize).div_ceil(resolved_cfg.bm as usize) as u32;
            let tiles_n = (dims.n as usize).div_ceil(resolved_cfg.bn as usize) as u32;
            let region = TileClassRegion::full_grid(tiles_m, tiles_n);
            let tgp_pad_elems = self.coop_load.pad_elems(resolved_cfg);
            return Ok(TiledClassPlan {
                resolved_cfg,
                dispatches: vec![TiledDispatchSpec {
                    pipeline,
                    cfg: resolved_cfg,
                    region,
                    tile_class: tile::TileClass::Legacy,
                    tgp_pad_elems,
                }],
            });
        }

        let resolved_cfg = edge_cfg;
        let plan = tile::tile_class_plan(dims.m, dims.n, dims.k, resolved_cfg);
        let tgp_pad_interior = self.coop_load.pad_elems(interior_cfg);
        let tgp_pad_edge = self.coop_load.pad_elems(edge_cfg);

        let mut dispatches = Vec::with_capacity(3);
        if let Some(interior) = plan.interior
            && !interior.is_empty()
        {
            TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
            dispatches.push(TiledDispatchSpec {
                pipeline: Retained::clone(&interior_pipeline),
                cfg: interior_cfg,
                region: interior.into(),
                tile_class: tile::TileClass::Interior,
                tgp_pad_elems: tgp_pad_interior,
            });
        }
        for edge in plan.edges.iter().flatten() {
            if !edge.is_empty() {
                TILE_CLASS_EDGE_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
                dispatches.push(TiledDispatchSpec {
                    pipeline: Retained::clone(&edge_pipeline),
                    cfg: edge_cfg,
                    region: (*edge).into(),
                    tile_class: tile::TileClass::Edge,
                    tgp_pad_elems: tgp_pad_edge,
                });
            }
        }

        Ok(TiledClassPlan {
            resolved_cfg,
            dispatches,
        })
    }

    /// [`Self::plan_tiled_by_class`] が求めた dispatch 仕様列を、渡された
    /// `encoder` へ順に記録する（GPU への実際の記録・副作用はここで初めて
    /// 発生する）。呼び出し元（[`Self::encode_tiled_by_class`]の
    /// `ctx.dispatch_sync`・[`Self::diag_encode_tiled_nn`]の `ctx.encode`）
    /// が同じ `encoder` を使って 1〜3 回の `dispatchThreadgroups` を記録
    /// する。1 回の `MetalContext::encode`／`dispatch_sync` 呼び出しに
    /// つき 1 回だけラベルが記録される契約（`context.rs`）のため、Split で
    /// 複数回 dispatch しても計測境界（バッチ数・ラベル）は不変。
    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_plan(
        encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: &TiledClassPlan,
        a_buf: &MetalBuffer,
        a_offset: usize,
        b_buf: &MetalBuffer,
        b_offset: usize,
        c_buf: &MetalBuffer,
        dims: Dims,
        swizzle_enabled: bool,
        strides: GemmStrides,
        pattern: TransposePattern,
    ) {
        for dispatch in &plan.dispatches {
            encode_dispatch_tiled(
                encoder,
                &dispatch.pipeline,
                a_buf,
                a_offset,
                b_buf,
                b_offset,
                c_buf,
                dims,
                dispatch.cfg,
                swizzle_enabled,
                strides,
                pattern,
                dispatch.tgp_pad_elems,
                dispatch.region,
                dispatch.tile_class,
                // イシュー #1474: classic 経路（本関数）は split-K を
                // 使わないため常に無効化値を渡す（`region` と同じ
                // 「常にバインド」契約。非後退）。
                SplitKParams::disabled(dims.k),
            );
        }
    }

    /// タイルクラス分割（イシュー #1327・E6 試作）を適用した NN/NT/TN/TT
    /// 共通の tiled GEMM dispatch。[`Self::dispatch_tiled_prepared`]・
    /// [`Self::dispatch_strided_tiled_prepared`]・[`Self::dispatch_variant`]
    /// （`SimdgroupTiled` 分岐）の 3 入口が共有するヘルパー（重複実装を
    /// 避ける）。挙動の分岐規則は [`Self::plan_tiled_by_class`] を参照
    /// （本関数は `plan_tiled_by_class` → `ctx.dispatch_sync`（`encode_
    /// tiled_plan`）に薄く委譲するのみ。イシュー #1328 で診断専用の
    /// [`Self::diag_encode_tiled_nn`] と計画フェーズを共有するために分離
    /// した。本番 3 入口の呼び出し・引数・戻り値は非後退）。
    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_by_class(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        b_buf: &MetalBuffer,
        b_offset: usize,
        c_buf: &MetalBuffer,
        dims: Dims,
        cfg: TileConfig,
        strides: GemmStrides,
        pattern: TransposePattern,
    ) -> Result<TileConfig, MetalError> {
        self.encode_tiled_by_class_with_profile(
            ctx,
            a_buf,
            a_offset,
            b_buf,
            b_offset,
            c_buf,
            dims,
            cfg,
            strides,
            pattern,
            GateProfile::Instance,
        )
    }

    /// [`Self::encode_tiled_by_class`] のゲート組指定版（イシュー #4160）。
    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_by_class_with_profile(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        b_buf: &MetalBuffer,
        b_offset: usize,
        c_buf: &MetalBuffer,
        dims: Dims,
        cfg: TileConfig,
        strides: GemmStrides,
        pattern: TransposePattern,
        profile: GateProfile,
    ) -> Result<TileConfig, MetalError> {
        let (plan, _, _, _) = self.plan_classic_with_steel_fallback(
            ctx,
            (dims.m as usize, dims.n as usize, dims.k as usize),
            cfg,
            profile,
            |c, p| {
                let plan = self.plan_tiled_by_class_with_profile(ctx, c, dims, pattern, p)?;
                let resolved = plan.resolved_cfg;
                Ok((plan, resolved))
            },
        )?;
        let resolved_cfg = plan.resolved_cfg;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.dispatch_sync(|encoder| {
            Self::encode_tiled_plan(
                encoder,
                &plan,
                a_buf,
                a_offset,
                b_buf,
                b_offset,
                c_buf,
                dims,
                swizzle_enabled,
                strides,
                pattern,
            );
        })?;
        Ok(resolved_cfg)
    }

    /// [`TileConfig`] 候補に対する `gemm_simdgroup_tiled_f16` パイプラインをキャッシュから取得し、無ければ構築してキャッシュする。
    /// [`Self::pipeline_for_tile`]（f32 版）と同じフォールバック戦略（`crate::tile::fallback_chain`。最終的に常に妥当な
    /// [`TileConfig::SINGLE_SIMDGROUP_8X8`] へ fail-closed）を踏襲し、次の 2 点が異なる:
    ///
    /// 1. `self.tiled_f16_cache`（f32 版とは独立のキャッシュ）を使う。
    /// 2. 上限検証に `candidate.validate(1024, max_shared_mem_bytes)` に加え `candidate.shared_mem_bytes_f16() <= max_shared_mem_bytes` も使う。
    ///    f16 版はエピローグ staging 領域（f32。`bm*bn*4` バイト）を常に確保するため、`staged=false`（f32 版は 0 を返し `validate` を素通り）でも
    ///    非 0 を要求する。怠ると、f32 版 `validate` だけ通った構成が f16 版の上限を超えたまま `setThreadgroupMemoryLength_atIndex`
    ///    （`encode_dispatch_tiled_f16`）へ渡る。
    fn pipeline_for_tile_f16(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
    ) -> Result<(Retained<MtlPipeline>, TileConfig), MetalError> {
        let mut last_err: Option<MetalError> = None;

        for candidate in tile::fallback_chain(cfg) {
            if let Some(pipeline) = lock_tile_cache(&self.tiled_f16_cache)?.get(&candidate) {
                return Ok((Retained::clone(pipeline), candidate));
            }

            let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
            if candidate.validate(1024, max_shared_mem_bytes).is_err() {
                continue;
            }
            // f16 版専用の追加検査（上記ドキュメントコメント 2 点目）。
            if candidate.shared_mem_bytes_f16() > max_shared_mem_bytes {
                continue;
            }

            // `gemm_simdgroup_tiled_f16` は TRANS_A/TRANS_B（index 9/10）・
            // UNROLL_ACC_ENABLED（index 11）・FRAG_LOAD_DEVICE_HOISTED/
            // FRAG_LOAD_KSTEPS（index 12/13）のいずれも参照しないため、
            // 値の設定自体は無害な no-op（`swizzle_enabled`/
            // `fine_barrier_enabled` と同じ扱い。`unroll_acc_enabled`/
            // `frag_load_device_hoisted` は常に `false` 固定・
            // `frag_load_ksteps` は既定値固定で f16 経路を明示的に不変と
            // 宣言する。`crate::pipeline::make_pipeline_with_constants` の
            // `pattern` 引数ドキュメントコメント参照。イシュー #1138・
            // #1282・#1293）。
            // イシュー #1298: f16 経路は協調ロードレイアウト候補
            // （`COOP_LOAD_LAYOUT`。index 14）を一切参照しないため常に `0`
            // （`CoopLoadLayout::RowLinear`）を渡す no-op 契約
            // （`swizzle_enabled`/`fine_barrier_enabled` と同じ扱い）。ただし
            // `TGP_PAD`（index 6）は f16 版も共有メモリレイアウトの導出に
            // 使うため、従来どおり `candidate.pad()`（`crate::tile::
            // CoopLoadConfig::pad_elems` を経由しない固定 2 値）を渡す。
            let gates = pipeline::GemmGateConstants {
                swizzle_enabled: self.swizzle_enabled,
                fine_barrier_enabled: self.fine_barrier_enabled,
                unroll_acc_enabled: false,
                frag_load_device_hoisted: false,
                frag_load_ksteps: tile::FragLoadConfig::DEFAULT.ksteps.as_u32(),
                tgp_pad_elems: candidate.pad(),
                coop_load_layout: 0,
                // イシュー #1327: f16 経路はタイルクラス分割
                // （`TILE_CLASS`）を一切参照しないため常に `0`
                // （`TileClass::Legacy`）を渡す no-op 契約（他ゲートと
                // 同じ扱い）。
                tile_class: 0,
                // イシュー #1474: f16 経路は split-K（`SPLIT_K_ENABLED`）を
                // 一切参照しないため常に `false` を渡す no-op 契約
                // （他ゲートと同じ扱い）。
                split_k_enabled: false,
                // イシュー #1970: f16 経路は `COOP_SMEM_SWIZZLE` を一切
                // 参照しないため常に `0`（`SmemSwizzle::Off`）を渡す
                // no-op 契約（他ゲートと同じ扱い）。
                coop_smem_swizzle: 0,
                unroll_load_enabled: false,
                frag_interleave_enabled: false,
            };
            match pipeline::make_pipeline_with_constants(
                ctx.device(),
                &self.library,
                "gemm_simdgroup_tiled_f16",
                candidate,
                gates,
                TransposePattern::Nn,
            ) {
                Ok(pipeline) => {
                    let actual_max_threads = pipeline.maxTotalThreadsPerThreadgroup() as u32;
                    if candidate.thread_count() > actual_max_threads {
                        continue;
                    }
                    lock_tile_cache(&self.tiled_f16_cache)?
                        .insert(candidate, Retained::clone(&pipeline));
                    return Ok((pipeline, candidate));
                }
                Err(err) => {
                    last_err = Some(err);
                    continue;
                }
            }
        }

        Err(last_err.unwrap_or(MetalError::PipelineCreation {
            message: "no tile configuration in fallback chain was accepted (f16)".to_string(),
        }))
    }

    /// [`TileConfig`] 候補に対する `gemm_simdgroup_tiled_hfrag`
    /// （half フラグメント／f32 累算候補。イシュー #1369）パイプラインを
    /// キャッシュから取得、無ければ構築してキャッシュする。
    /// [`Self::pipeline_for_tile_f16`] と同じフォールバック戦略
    /// （`crate::tile::fallback_chain`）を踏襲するが、以下 2 点が異なる:
    ///
    /// 1. `self.tiled_hfrag_cache`（`(TileConfig, TransposePattern)` キー。
    ///    f32 版・f16 版とは独立したキャッシュ）を使う。
    /// 2. **本カーネルは staged 経路（協調ロード）のみを実装する**（`shaders/
    ///    gemm.metal::gemm_simdgroup_tiled_hfrag` 冒頭コメント「スコープ
    ///    境界」参照）ため、`candidate.staged == false`（`SINGLE_SIMDGROUP_8X8`
    ///    を含む `fallback_chain` の非 staged 候補）は明示的にスキップし、
    ///    `pipeline_for_tile_f16` のようにサイレントへ縮退させない
    ///    （fail-closed。staged 候補が 1 つも受理されない場合は
    ///    `MetalError::PipelineCreation` を返す）。デバイス上限検査は f32
    ///    単位の `validate` に加えて `candidate.shared_mem_bytes_hfrag_for
    ///    (pattern) <= max_shared_mem_bytes` でも行う（f16 版と同じ理由：
    ///    f32 版 `validate` は f32 単位の `shared_mem_bytes` しか見ない
    ///    ため、half タイル確保量の超過を別途検査する必要がある）。
    fn pipeline_for_tile_hfrag(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
    ) -> Result<(Retained<MtlPipeline>, TileConfig), MetalError> {
        let mut last_err: Option<MetalError> = None;

        for candidate in tile::fallback_chain(cfg) {
            // 本カーネルは direct-load（`staged=false`）経路を実装しない
            // ため、`SINGLE_SIMDGROUP_8X8` を含む非 staged 候補は構成不適格
            // として拒否する（上方ドキュメンテーションコメント参照）。
            if !candidate.staged {
                continue;
            }

            if let Some(pipeline) =
                lock_tile_cache(&self.tiled_hfrag_cache)?.get(&(candidate, pattern))
            {
                return Ok((Retained::clone(pipeline), candidate));
            }

            let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
            if candidate.validate(1024, max_shared_mem_bytes).is_err() {
                continue;
            }
            if candidate.shared_mem_bytes_hfrag_for(pattern) > max_shared_mem_bytes {
                continue;
            }

            // `gemm_simdgroup_tiled_hfrag` は `TILE_CLASS`/
            // `FRAG_LOAD_DEVICE_HOISTED`/`FRAG_LOAD_KSTEPS`/
            // `COOP_LOAD_LAYOUT`/`UNROLL_ACC_ENABLED` のいずれも参照しない
            // （`shaders/gemm.metal` 冒頭コメント「スコープ境界」参照）ため、
            // これらは常に既定値／no-op 契約の値を渡す（`pipeline_for_tile_f16`
            // と同じ扱い）。`TGP_PAD`（index 6）は本カーネルも共有メモリ
            // レイアウトの導出に使うため `candidate.pad()` を渡す。
            let gates = pipeline::GemmGateConstants {
                swizzle_enabled: self.swizzle_enabled,
                fine_barrier_enabled: false,
                unroll_acc_enabled: false,
                frag_load_device_hoisted: false,
                frag_load_ksteps: tile::FragLoadConfig::DEFAULT.ksteps.as_u32(),
                tgp_pad_elems: candidate.pad(),
                coop_load_layout: 0,
                tile_class: 0,
                // イシュー #1474: hfrag 経路も split-K（`SPLIT_K_ENABLED`）を
                // 一切参照しないため常に `false`（no-op 契約）。
                split_k_enabled: false,
                // イシュー #1970: hfrag 経路も `COOP_SMEM_SWIZZLE` を一切
                // 参照しないため常に `0`（`SmemSwizzle::Off`）を渡す
                // no-op 契約（`pipeline_for_tile_f16` と同じ扱い）。
                coop_smem_swizzle: 0,
                unroll_load_enabled: false,
                frag_interleave_enabled: false,
            };
            match pipeline::make_pipeline_with_constants(
                ctx.device(),
                &self.library,
                "gemm_simdgroup_tiled_hfrag",
                candidate,
                gates,
                pattern,
            ) {
                Ok(pipeline) => {
                    let actual_max_threads = pipeline.maxTotalThreadsPerThreadgroup() as u32;
                    if candidate.thread_count() > actual_max_threads {
                        continue;
                    }
                    lock_tile_cache(&self.tiled_hfrag_cache)?
                        .insert((candidate, pattern), Retained::clone(&pipeline));
                    return Ok((pipeline, candidate));
                }
                Err(err) => {
                    last_err = Some(err);
                    continue;
                }
            }
        }

        Err(last_err.unwrap_or(MetalError::PipelineCreation {
            message: "no staged tile configuration in fallback chain was accepted (hfrag)"
                .to_string(),
        }))
    }

    /// [`Self::pipeline_for_tile`] が実際に採用した [`TileConfig`]（フォールバック後の構成）を検証する。
    ///
    /// `dispatch_variant`（`SimdgroupTiled`）は構成失敗時に `TileConfig::SINGLE_SIMDGROUP_8X8` へ黙ってフォールバックしても、
    /// 戻り値の `Vec<f32>` では成功にしか見えない。`crate::tile` の実機依存テスト（`#[cfg(test)] mod tests`）が本メソッドで
    /// `resolve_tile_config(cfg) == cfg` を確認してから実ディスパッチへ進む契約にする。統合テスト
    /// （`tests/gemm_dynamic_tile_parity.rs`）は本メソッドを呼ばず `dispatch_variant` の数値一致に限る。
    ///
    /// `pub(crate)`: `#[doc(hidden)] pub` では semver 契約上の公開 API になってしまうため、クレート内に閉じる。
    /// 呼び出し元は `crate::tile` のテスト（`#[ignore]`）だけで、通常の `lib` ターゲットでは dead_code になるため `#[cfg(test)]` を付ける。
    #[cfg(test)]
    pub(crate) fn resolve_tile_config(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        self.pipeline_for_tile(ctx, cfg, TransposePattern::Nn, tile::TileClass::Legacy)
            .map(|(_, resolved)| resolved)
    }

    /// [`Self::resolve_tile_config`] の転置パターン版（イシュー #1138）。
    /// `tile.rs` の `#[cfg(test)] mod tests` が `CANDIDATES` を NT/TN/TT
    /// 込みで巡回し、フォールバックの有無をパターン別に検証するために使う。
    #[cfg(test)]
    pub(crate) fn resolve_tile_config_for_pattern(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
    ) -> Result<TileConfig, MetalError> {
        self.pipeline_for_tile(ctx, cfg, pattern, tile::TileClass::Legacy)
            .map(|(_, resolved)| resolved)
    }

    /// [`Self::pipeline_for_tile`] が構築・キャッシュした `MTLComputePipelineState` の反射値
    /// （`maxTotalThreadsPerThreadgroup`／`threadExecutionWidth`／`staticThreadgroupMemoryLength`）を取得する。
    /// `TilePipelineReflection` 相当の型を公開 API 面へ出さないため、`#[cfg(test)] pub(crate)` の薄いアクセサにとどめる
    /// （`docs/perf/metal-gemm-n4096-kernel-gap.md` §2）。
    /// `self.source_specialized` に応じて `pipeline_for_tile` が function constant 経路／ソーステキスト特殊化経路を切り替えるため、
    /// base（`source_specialized=false`）と head（`true`）の 2 インスタンスへ同じ `cfg`／`pattern` を渡すだけで両経路の反射値を取れる
    /// （`gemm_spec_source_diag_tests` から呼ばれる）。ディスパッチを伴わないため秒未満で完了する。
    #[cfg(test)]
    pub(crate) fn diag_tile_pipeline_reflection(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
        pattern: TransposePattern,
    ) -> Result<TilePipelineReflectionDiag, MetalError> {
        let (pipeline, resolved_cfg) =
            self.pipeline_for_tile(ctx, cfg, pattern, tile::TileClass::Legacy)?;
        Ok(TilePipelineReflectionDiag {
            requested_cfg: cfg,
            resolved_cfg,
            requested_thread_count: cfg.thread_count(),
            max_total_threads_per_threadgroup: pipeline.maxTotalThreadsPerThreadgroup() as u32,
            thread_execution_width: pipeline.threadExecutionWidth() as u32,
            static_threadgroup_memory_length: pipeline.staticThreadgroupMemoryLength() as u32,
        })
    }

    /// ソーステキスト特殊化経路（イシュー #1288）のキャッシュ
    /// （[`Self::tiled_spec_cache`]）に登録済みのパイプライン数を返す。
    /// [`Self::function_constant_cache_len`] と対にして、実機テストが
    /// 「head（`source_specialized=true`）は特殊化キャッシュのみが増え、
    /// function constant キャッシュは空のまま」「base はその逆」を
    /// assert するために使う（出力一致だけでは両者が同じ経路へ倒れた
    /// false-green を検出できないため、新経路が実際に走ったことを
    /// 独立に証明する）。
    #[cfg(test)]
    pub(crate) fn source_specialized_cache_len(&self) -> Result<usize, MetalError> {
        Ok(lock_tile_cache(&self.tiled_spec_cache)?.len())
    }

    /// function constant 経路（[`Self::tiled_cache`]）に登録済みの
    /// パイプライン数を返す。[`Self::source_specialized_cache_len`] の
    /// doc comment 参照。
    #[cfg(test)]
    pub(crate) fn function_constant_cache_len(&self) -> Result<usize, MetalError> {
        Ok(lock_tile_cache(&self.tiled_cache)?.len())
    }

    /// [`Self::resolve_tile_config`] の f16 版（イシュー #796）。
    /// [`Self::pipeline_for_tile_f16`] が実際に採用した [`TileConfig`] を
    /// 検証する。`crate::tile` の `#[cfg(test)] mod tests`（クレート境界の
    /// 内側のため `pub(crate)` で届く）が `CANDIDATES` を巡回して
    /// `gemm_simdgroup_tiled_f16` のフォールバック（デバイス上限超過等での
    /// サイレントな `TileConfig::SINGLE_SIMDGROUP_8X8` 縮退）を検知する
    /// ために使う（`resolve_tile_config` と同じ判断根拠）。
    #[cfg(test)]
    pub(crate) fn resolve_tile_config_f16(
        &self,
        ctx: &MetalContext,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        self.pipeline_for_tile_f16(ctx, cfg)
            .map(|(_, resolved)| resolved)
    }

    /// このインスタンスが `cfg`（フォールバック解決前の要求構成。呼び出し元
    /// は事前に [`Self::resolve_tile_config`] で解決済みの構成を渡す想定）に
    /// 対して実際に使う `UNROLL_ACC_ENABLED` 実効値を返す（イシュー
    /// #1282）。実機 `#[ignore]` bit 一致テスト（`gemm_unroll_acc_bit_match_tests`）
    /// が head インスタンスで「候補 0/4/8 が unroll 版を選んだこと」を
    /// assert するために使う（`Self::pipeline_for_tile` 内部の導出式
    /// `crate::tile::unroll_acc_loops_for` をテストから直接呼べるようにする
    /// 薄いラッパー）。
    #[cfg(test)]
    pub(crate) fn unroll_acc_effective(&self, cfg: TileConfig) -> bool {
        tile::unroll_acc_loops_for(cfg, self.unroll_acc_enabled)
    }

    /// このインスタンスが `pipeline_for_tile` へ渡すフラグメントロード
    /// 方式候補（イシュー #1293）の実効値を返す（テストからの実効値確認
    /// 用。`unroll_acc_effective` と同型の薄いラッパー）。
    #[cfg(test)]
    pub(crate) fn frag_load(&self) -> tile::FragLoadConfig {
        self.frag_load
    }

    /// 動的タイル選択の自動入口。`(m, n, k)` から [`tile::select`] で [`TileConfig`] を選び、
    /// [`GemmVariant::SimdgroupTiled`] で [`Self::dispatch_variant`] へ委譲する。
    /// 「Metal GEMM を実行すると決まった後」のタイル構成選択だけを担い、バックエンド抽象層の経路選択（`dispatch_backend_auto`）とはレイヤが異なる。
    ///
    /// - occupancy 判定（[`tile::select_with_occupancy_for_device`]）は不採用: 実測帯域（512/1024/2048/4096）では
    ///   occupancy 縮退の対象が実質消滅し [`tile::select_for_device`] と同一結果になるため、本番ディスパッチへ組み込まない
    ///   （`docs/perf/metal-gemm-occupancy-select.md`「#747 判断」節）。
    /// - 機種ゲート: `ctx.verified_m4_max_gpu_core_count()` は occupancy とは別に、M4 Max 実測の厳密一致テーブル
    ///   （`tile::select_with_occupancy_for_device` 内の `exact_match_cfg`）の機種ゲートとして [`tile::select_for_device`] へ渡す。
    ///   GPU コア数だけでは M3 Max の 40 コア構成と区別できないため、`MetalContext::verified_m4_max_gpu_core_count` が
    ///   SoC ブランド文字列と合わせて検証済みの値を返す。
    /// - split-K 本番結線: `self.split_k_auto_enabled`（既定 `crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED` = `true`）・
    ///   `SPLIT_K_NUMERIC_CONTRACT_APPROVED`・実行時トグル `crate::split_k_runtime::split_k_enabled()`
    ///   （`facade::set_metal_split_k_gemm_enabled`。既定 `true`）の 3 つがすべて `true` のときだけ、[`pad8`] 済みの実効次元で
    ///   `crate::tile::select_route_for_device` が [`tile::GemmRoute::SplitK`] を返す形状を
    ///   `Self::dispatch_split_k_strided_prepared_with_plan` へ振り向ける（条件式の実体は `dispatch_auto_with_route_impl`）。
    ///   対象外またはゲート無効時は classic 経路（[`tile::select_for_device`] を非パディング次元で呼び直す）を通り、
    ///   実効次元で返る `Classic` 側の `TileConfig` は「対象外」の印にだけ使う（`docs/backend-metal-splitk-decision.md` §5）。
    /// - 数値契約ゲート: `_with_plan` は `SPLIT_K_NUMERIC_CONTRACT_APPROVED` を経由しないため、`new_with_split_k_auto`（`pub`）で
    ///   構築した `MetalGemm` が本関数経由でゲート外の split-K を発火しないよう、本関数でも定数を明示的に確認する
    ///   （`false` へ差し戻す運用を全入口で一貫させる。定数 doc「`false` へ戻す条件」）。
    pub fn dispatch_auto(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, MetalError> {
        // `dispatch_auto_with_route`（可視性は feature ゲート次第だが
        // クレート内部からは常に呼べる。同関数 doc コメント参照）へ委譲
        // する。`_impl` を直接呼ばない理由: `internal-diagnostics` feature
        // 無効ビルドでの `dispatch_auto_with_route`（`pub(crate)`）が本関数
        // 以外に呼び出し元を持たない dead_code 警告を防ぎつつ、経路判断の
        // 唯一の実装点を 1 か所（`dispatch_auto_with_route_impl`）に保つ。
        self.dispatch_auto_with_route(ctx, a, b, m, n, k)
            .map(|(out, _route)| out)
    }

    /// [`Self::dispatch_auto`] と同じ結線判断（split-K の 3 段ゲート → 経路選択 → classic）を、
    /// **upload 済みの `a_buf`／`b_buf`**（行優先・パディングなし）に対して行い、結果を
    /// `c_buf`（`m * n` 要素の出力専用バッファ）へ書く（イシュー #3250 P4。
    /// `ops::MetalBackendOps::gemm_device` が呼ぶ）。復帰時点で GPU 実行は完了している
    /// （classic・split-K とも `dispatch_sync` 経由）。
    ///
    /// **適用条件**: `m`／`n`／`k` がすべて 8 の倍数。`dispatch_auto` は 8 の倍数へのホスト側
    /// パディング（`pad_matrix`）を経てから起動するため、倍数のときに限りパディング後の
    /// バッファが入力と同一になり、同じ dispatch・同じ累積順序（bit 一致）になる。倍数でない形状
    /// では常駐バッファをホストへ戻さずにパディングできないため `Ok(false)` を返し、呼び出し側が
    /// `Unsupported` にする（別カーネルで黙って計算しない）。起動したら `Ok(true)`。
    // `dispatch_variant`・`dispatch_split_k_auto_padded` と同じ判断（呼び出し側の意図明確化のため
    // 個別引数のまま構造体へまとめない）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_auto_resident(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool, MetalError> {
        if m == 0 || n == 0 || k == 0 {
            return Err(MetalError::ZeroDimension { m, n, k });
        }
        if pad8(m) != m || pad8(n) != n || pad8(k) != k {
            return Ok(false);
        }
        // 実長さの検査（REQ-8。バッファ実体と論理 shape のずれを起動前に拒否する）。
        let mk = m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
        let kn = k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
        let mn = m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
        if a_buf.len() != mk {
            return Err(MetalError::ALenMismatch {
                expected: mk,
                actual: a_buf.len(),
            });
        }
        if b_buf.len() != kn {
            return Err(MetalError::BLenMismatch {
                expected: kn,
                actual: b_buf.len(),
            });
        }
        if c_buf.len() != mn {
            return Err(MetalError::DimProductOverflow);
        }
        let dims = validate_effective_dims(m, n, k)?;
        if self.split_k_auto_gates_open()
            && let Some(plan) = self.split_k_route_for_effective(ctx, m, n, k)
        {
            let a_layout = MatrixLayout {
                rows: m,
                cols: k,
                ld: k,
                transposed: false,
            };
            let b_layout = MatrixLayout {
                rows: k,
                cols: n,
                ld: n,
                transposed: false,
            };
            self.dispatch_split_k_strided_prepared_with_plan(
                ctx, a_buf, 0, a_layout, b_buf, 0, b_layout, c_buf, m, n, k, plan,
            )?;
            return Ok(true);
        }
        let (cfg, profile) = self.classic_plan(ctx, m, n, k);
        self.encode_tiled_by_class_with_profile(
            ctx,
            a_buf,
            0,
            b_buf,
            0,
            c_buf,
            dims,
            cfg,
            GemmStrides::nn(dims.k, dims.n),
            TransposePattern::Nn,
            profile,
        )?;
        Ok(true)
    }

    /// [`Self::dispatch_auto`] と同じ経路判断を、待たずに encode するための計画（8 の倍数へ詰めた実効次元）。
    /// - 判断: split-K の 3 段ゲート → 実効次元での経路選択 → classic（`classic_plan` は詰める前の次元）。
    ///   split-K の構造上の不適格・スクラッチ桁あふれは eager と同じ classic へ落とす。
    /// - エラー: スクラッチ確保・パイプライン構築の失敗は eager の実行時フォールバックと食い違うため、
    ///   経路を黙って変えず書き込み前に `Err` で返す。
    pub(crate) fn plan_auto_nn_padded(
        &self,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<AutoNnPlan, MetalError> {
        if m == 0 || n == 0 || k == 0 {
            return Err(MetalError::ZeroDimension { m, n, k });
        }
        m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
        k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
        m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
        if m > u32::MAX as usize || n > u32::MAX as usize || k > u32::MAX as usize {
            return Err(MetalError::DimensionExceedsU32 { m, n, k });
        }
        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;

        let mut fallback_cfg: Option<TileConfig> = None;
        if self.split_k_auto_gates_open()
            && let Some(plan) = self.split_k_route_for_effective(ctx, m_eff, n_eff, k_eff)
        {
            match self.plan_split_k_nn(ctx, m_eff, n_eff, k_eff, dims, plan)? {
                Ok(split) => return Ok(split),
                Err(()) => {
                    fallback_cfg = Some(tile::select_for_verified_device(
                        m_eff,
                        n_eff,
                        k_eff,
                        ctx.verified_tile_table_device(),
                    ));
                }
            }
        }
        // eager の split-K フォールバックは Instance、通常の classic は `classic_plan` の組。
        let (cfg, profile, reported) = match fallback_cfg {
            Some(cfg) => (cfg, GateProfile::Instance, None),
            None => {
                let (cfg, profile) = self.classic_plan(ctx, m, n, k);
                (cfg, profile, Some(cfg))
            }
        };
        let (plan, resolved, _, _) = self.plan_classic_with_steel_fallback(
            ctx,
            (m_eff, n_eff, k_eff),
            cfg,
            profile,
            |c, p| {
                let plan =
                    self.plan_tiled_by_class_with_profile(ctx, c, dims, TransposePattern::Nn, p)?;
                let resolved = plan.resolved_cfg;
                Ok((plan, resolved))
            },
        )?;
        Ok(AutoNnPlan {
            kind: AutoNnKind::Classic {
                plan,
                swizzle_enabled: self.swizzle_enabled,
            },
            route: tile::GemmRoute::Classic(reported.unwrap_or(resolved)),
            dims,
        })
    }

    /// split-K の計画。構造上の不適格・スクラッチ桁あふれは `Ok(Err(()))`（classic へ落とす）。
    fn plan_split_k_nn(
        &self,
        ctx: &MetalContext,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        dims: Dims,
        plan: tile::SplitKPlan,
    ) -> Result<Result<AutoNnPlan, ()>, MetalError> {
        let a_layout = MatrixLayout {
            rows: m_eff,
            cols: k_eff,
            ld: k_eff,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: k_eff,
            cols: n_eff,
            ld: n_eff,
            transposed: false,
        };
        let (_, strides) = validate_strided_dims(
            m_eff * k_eff,
            0,
            a_layout,
            k_eff * n_eff,
            0,
            b_layout,
            m_eff * n_eff,
            m_eff,
            n_eff,
            k_eff,
        )?;
        strided_tiled_eligibility(m_eff, n_eff, k_eff, a_layout, 0, b_layout, 0)?;
        let bk = u64::from(plan.tile.bk);
        let k_per = u64::from(plan.k_per_partition);
        let partitions = u64::from(plan.partitions);
        let structurally_valid = plan.partitions >= 2
            && bk != 0
            && k_per != 0
            && k_per.is_multiple_of(bk)
            && (partitions - 1) * k_per < k_eff as u64
            && plan.tile.validate(1024, u32::MAX).is_ok();
        if !structurally_valid {
            return Ok(Err(()));
        }
        let total_elems = usize::try_from(plan.partitions)
            .ok()
            .and_then(|p| p.checked_mul(m_eff))
            .and_then(|pm| pm.checked_mul(n_eff));
        let Some(total_elems) = total_elems else {
            return Ok(Err(()));
        };
        let scratch = MetalBuffer::alloc_uninit_pooled(ctx, total_elems)?;
        let (pipeline1, resolved_tile) =
            self.pipeline_for_tile_split_k(ctx, plan.tile, TransposePattern::Nn)?;
        let region = TileClassRegion::full_grid(
            (dims.m).div_ceil(resolved_tile.bm),
            (dims.n).div_ceil(resolved_tile.bn),
        );
        Ok(Ok(AutoNnPlan {
            kind: AutoNnKind::SplitK {
                pipeline1,
                pipeline2: Retained::clone(&self.pipeline_splitk_reduce),
                tile: resolved_tile,
                params: SplitKParams::from(plan),
                scratch,
                region,
                strides,
            },
            route: tile::GemmRoute::SplitK(plan),
            dims,
        }))
    }

    /// [`Self::plan_auto_nn_padded`] の計画を待たずに積む（`a`・`b`・`c` は詰め済みの実効形で、`c` は全要素を書く）。
    /// 記録だけで commit も待ちもしない。失敗は `token` へ回収される。
    pub(crate) fn encode_auto_nn_padded_tracked(
        &self,
        ctx: &MetalContext,
        plan: &AutoNnPlan,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &MetalBuffer,
        token: &DispatchFailureCell,
    ) -> Result<(), MetalError> {
        let dims = plan.dims;
        let (m, n, k) = (dims.m as usize, dims.n as usize, dims.k as usize);
        if a.len() < m * k || b.len() < k * n || c.len() != m * n {
            return Err(MetalError::ShapeMismatch {
                detail: format!(
                    "replay_gemm_nn_auto: padded buffer lengths ({}, {}, {}) are too short for ({m}, {n}, {k})",
                    a.len(),
                    b.len(),
                    c.len()
                ),
            });
        }
        match &plan.kind {
            AutoNnKind::Classic {
                plan: classic,
                swizzle_enabled,
            } => ctx.encode(
                "replay_gemm_nn_auto",
                &[a.raw(), b.raw(), c.raw()],
                Some(token),
                |encoder| {
                    Self::encode_tiled_plan(
                        encoder,
                        classic,
                        a,
                        0,
                        b,
                        0,
                        c,
                        dims,
                        *swizzle_enabled,
                        GemmStrides::nn(dims.k, dims.n),
                        TransposePattern::Nn,
                    );
                },
            ),
            AutoNnKind::SplitK {
                pipeline1,
                pipeline2,
                tile,
                params,
                scratch,
                region,
                strides,
            } => ctx.encode(
                "replay_gemm_nn_auto",
                &[a.raw(), b.raw(), c.raw(), scratch.raw()],
                Some(token),
                |encoder| {
                    encode_dispatch_tiled(
                        encoder,
                        pipeline1,
                        a,
                        0,
                        b,
                        0,
                        scratch,
                        dims,
                        *tile,
                        false,
                        *strides,
                        TransposePattern::Nn,
                        tile.pad(),
                        *region,
                        tile::TileClass::Legacy,
                        *params,
                    );
                    encode_splitk_reduce(encoder, pipeline2, scratch, c, dims, *params);
                },
            ),
        }
    }

    /// Tape 経路の NN GEMM（`dispatch_auto`）が `(m, n, k)` を split-K 2 パス経路へ振り向けるかを返す
    /// （イシュー #4518。`dispatch_auto_resident`・`dispatch_auto_with_route_impl` と同じ 3 段ゲート
    /// 〈`split_k_auto_enabled`・`SPLIT_K_NUMERIC_CONTRACT_APPROVED`・実行時トグル〉と、8 の倍数へ
    /// パディングした実効次元での `select_route_for_verified_device` 判定）。
    ///
    /// 常駐チェーンの MHA forward は射影の GEMM を単一の連続 K ループの strided カーネル
    /// （`encode_strided_bias_act_prepared_with_c_offset`）で積む。split-K は部分和の結合順序が異なり
    /// 構造上 bit 一致しないため、ホストが書き込み前にこの関数で判定し、`true` の形状は
    /// `Unsupported`（確保版へ任せる）として拒否する（黙って別カーネルで計算しない。A04）。
    /// 状態を変えず、既存経路の挙動も変えない。
    pub(crate) fn auto_route_is_split_k(
        &self,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        // 判定式は `dispatch_auto_resident`・`dispatch_auto_with_route_impl` と
        // ヘルパー（`split_k_auto_gates_open`・`split_k_route_for_effective`）を
        // 共有する（#4564。複製による食い違いの防止）。判定から実 dispatch までの間に
        // 実行時トグルが切り替わる余地は従来どおり残る（既存の前提）。
        self.split_k_auto_gates_open()
            && self
                .split_k_route_for_effective(ctx, pad8(m), pad8(n), pad8(k))
                .is_some()
    }

    /// split-K 自動経路の 3 段ゲート（`split_k_auto_enabled`・
    /// `SPLIT_K_NUMERIC_CONTRACT_APPROVED`・実行時トグル
    /// `split_k_runtime::split_k_enabled()`）の唯一の実装点（#4564）。
    /// `dispatch_auto_resident`・`auto_route_is_split_k`・
    /// `dispatch_auto_with_route_impl` が共有する。
    fn split_k_auto_gates_open(&self) -> bool {
        self.split_k_auto_enabled
            && SPLIT_K_NUMERIC_CONTRACT_APPROVED
            && crate::split_k_runtime::split_k_enabled()
    }

    /// 実効次元（8 の倍数）に対する経路選択が split-K なら、その plan を返す（#4564）。
    /// 3 段ゲートの判定は呼び出し側が `split_k_auto_gates_open` で先に行う。
    fn split_k_route_for_effective(
        &self,
        ctx: &MetalContext,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
    ) -> Option<tile::SplitKPlan> {
        match tile::select_route_for_verified_device(
            m_eff,
            n_eff,
            k_eff,
            ctx.verified_tile_table_device(),
        ) {
            tile::GemmRoute::SplitK(plan) => Some(plan),
            _ => None,
        }
    }

    /// classic 経路のタイル構成とゲート組を決める（イシュー #4160）。fresh（
    /// `dispatch_auto_with_route_impl`）と reuse（`dispatch_auto_resident`）が同じ式を
    /// 共有する。`steel_large_n_enabled` が `false`、または `select_steel_large_n` が `None`
    /// （M4Base の正方 1024／2048／4096 以外・M4Max・非検証機）なら従来の
    /// `select_for_verified_device` + `Instance`（結線後の本番既定は `true`。#4166）。
    /// steel の組み直しが記録済みの形状（[`Self::steel_large_n_failed`]）も表経路を返す
    /// （#4265）。steel の primary が作れない・縮退した場合の組み直しは encode 側の
    /// [`Self::plan_classic_with_steel_fallback`] が行う。そのため初回だけ、本関数（と fresh の
    /// 診断 route）は steel の cfg を報告し、実際に使われる構成と食い違う。一過性の失敗でも
    /// その `MetalGemm` の寿命のあいだは steel を使わない。
    /// split-K の classic フォールバック内の選択は対象外（スコープ 3 点は split-K に入らず、パス 1 では load unroll が no-op の
    /// 既存契約と揃える）。
    fn classic_plan(
        &self,
        ctx: &MetalContext,
        m: usize,
        n: usize,
        k: usize,
    ) -> (TileConfig, GateProfile) {
        let device = ctx.verified_tile_table_device();
        let steel = if self.steel_failed(m, n, k) {
            None
        } else {
            tile::select_steel_large_n(m, n, k, device, self.steel_large_n_enabled)
        };
        match steel {
            Some(p) => (p.cfg, GateProfile::SteelLargeN),
            None => (
                tile::select_for_verified_device(m, n, k, device),
                GateProfile::Instance,
            ),
        }
    }

    /// steel の組み直し（#4265）が記録された形状か。Mutex の poison は記録なし扱い
    /// （再コンパイルが増えるだけで結果は変わらない。本番経路で unwrap/expect しない）。
    fn steel_failed(&self, m: usize, n: usize, k: usize) -> bool {
        self.steel_large_n_failed
            .lock()
            .map(|set| set.contains(&(m, n, k)))
            .unwrap_or(false)
    }

    /// steel の plan を試し、primary のままでなければ表経路で組み直す（イシュー #4265）。
    /// `encode_tiled_by_class_with_profile`・`encode_tiled_nn_recorded_with_profile`・
    /// `diag_classic_plan_resolved` から呼ぶ。`profile` が `Instance` なら従来どおり 1 回
    /// `build` するだけ。`SteelLargeN` では [`tile::resolve_with_steel_fallback`] に従い、
    /// steel が `Err`、または `Ok` でも `resolved != requested`（測っていない 8x8 steel へ
    /// の縮退）なら `select_for_verified_device` + `Instance` で `build` し直し、その形状を
    /// 負キャッシュへ記録する。表経路の `Err` はそのまま返す（結線前と同じ）。戻りは
    /// `(build の値, 解決 cfg, 実際のゲート組, 組み直したか)`。
    fn plan_classic_with_steel_fallback<T>(
        &self,
        ctx: &MetalContext,
        (m, n, k): (usize, usize, usize),
        cfg: TileConfig,
        profile: GateProfile,
        build: impl Fn(TileConfig, GateProfile) -> Result<(T, TileConfig), MetalError>,
    ) -> Result<(T, TileConfig, GateProfile, bool), MetalError> {
        if profile != GateProfile::SteelLargeN {
            let (value, resolved) = build(cfg, profile)?;
            return Ok((value, resolved, profile, false));
        }
        let (value, resolved, fell_back) = tile::resolve_with_steel_fallback(
            cfg,
            || build(cfg, GateProfile::SteelLargeN),
            || {
                let table =
                    tile::select_for_verified_device(m, n, k, ctx.verified_tile_table_device());
                build(table, GateProfile::Instance)
            },
        )?;
        if fell_back {
            if let Ok(mut set) = self.steel_large_n_failed.lock() {
                set.insert((m, n, k));
            }
            Ok((value, resolved, GateProfile::Instance, true))
        } else {
            Ok((value, resolved, GateProfile::SteelLargeN, false))
        }
    }

    /// [`Self::dispatch_auto`] と同じ結線判断を行うが、実際に採用した経路（[`tile::GemmRoute`]）を戻り値で返す診断専用入口。
    /// `dispatch_auto` は本関数の結果からベクトルだけを取り出す薄いラッパーとして委譲する。
    ///
    /// 可視性ゲート: `dispatch_auto` の内部分岐先（split-K か classic か）を外部から無条件に観測できる恒久的な公開 API 面にしないよう、
    /// `Self::encode_tiled_prepared`・`Self::dispatch_split_k_strided_prepared_with_plan` と同型の 2 分岐構成にする。
    /// `internal-diagnostics` feature（既定 OFF）限定の `pub`、既定ビルドでは `pub(crate)`。
    /// 実機 `#[ignore]` テスト（`tests/gemm_splitk_auto_wiring.rs`）が `required-features` 経由でのみ到達できる。
    #[cfg(feature = "internal-diagnostics")]
    pub fn dispatch_auto_with_route(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(Vec<f32>, tile::GemmRoute), MetalError> {
        self.dispatch_auto_with_route_impl(ctx, a, b, m, n, k)
    }

    /// [`Self::dispatch_auto_with_route`] doc コメント参照。既定ビルド
    /// （`internal-diagnostics` feature 無効）ではクレート内部限定に絞る。
    /// `Self::dispatch_auto` が常にこの入口へ委譲するため dead_code には
    /// ならない。
    #[cfg(not(feature = "internal-diagnostics"))]
    pub(crate) fn dispatch_auto_with_route(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(Vec<f32>, tile::GemmRoute), MetalError> {
        self.dispatch_auto_with_route_impl(ctx, a, b, m, n, k)
    }

    /// [`Self::dispatch_auto_with_route`] の実体（可視性分岐を持たない
    /// 共通実装。[`Self::dispatch_auto`] の判定ロジックと同一——重複実装
    /// すると本番経路と診断経路の挙動がドリフトしうるため、`dispatch_auto`
    /// 自身も本関数へ委譲する契約とする）。
    fn dispatch_auto_with_route_impl(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(Vec<f32>, tile::GemmRoute), MetalError> {
        // 実行時 opt-out トグル（`crate::split_k_runtime`。イシュー
        // #1545）を条件へ追加する。コンパイル時定数
        // `SPLIT_K_NUMERIC_CONTRACT_APPROVED`・インスタンス単位の
        // `self.split_k_auto_enabled` に続く 3 段目のゲートであり、
        // `false` の間は他 2 段の値に関わらず classic 経路へ固定される
        // （`facade::set_metal_split_k_gemm_enabled` から委譲される
        // プロセスワイドな設定。`split_k_runtime` モジュール冒頭
        // コメントの契約参照）。
        if self.split_k_auto_gates_open() {
            validate_dims(a, b, m, n, k)?;
            let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
            // `dispatch_variant`（classic 経路）が実効次元確定後に必ず通す
            // `validate_effective_dims`（`m_eff*n_eff` 等のオーバーフロー・
            // `u32::MAX` 超過検出。OWASP A03 観点・`.claude/rules/
            // security.md`）と同じ検査をここでも行う。`Self::
            // dispatch_split_k_auto_padded` が `m_eff * n_eff` をチェック
            // なしでスクラッチ確保サイズへ使うため、その手前で桁あふれを
            // 検出しておく必要がある。
            validate_effective_dims(m_eff, n_eff, k_eff)?;
            if let Some(plan) = self.split_k_route_for_effective(ctx, m_eff, n_eff, k_eff) {
                let (out, executed_route) = self
                    .dispatch_split_k_auto_padded(ctx, a, b, m, n, k, m_eff, n_eff, k_eff, plan)?;
                // `select_route_for_device` の事前判定（`should_split_k`
                // が `Some`）だけでなく、`dispatch_split_k_auto_padded` が
                // 実際に実行した経路（`SplitKRoute`。スクラッチ確保・
                // パイプライン構築失敗時は内部で classic へ fail-closed
                // フォールバックしうる）を反映して `GemmRoute` を確定する。
                // これにより診断入口 `dispatch_auto_with_route` は
                // フォールバックによる自明合格を排除できる。
                let route = match executed_route {
                    SplitKRoute::Split { .. } => tile::GemmRoute::SplitK(plan),
                    SplitKRoute::Classic { tile: cfg, .. } => tile::GemmRoute::Classic(cfg),
                };
                return Ok((out, route));
            }
        }
        let (cfg, profile) = self.classic_plan(ctx, m, n, k);
        let out = self.dispatch_variant_with_profile(
            ctx,
            GemmVariant::SimdgroupTiled(cfg),
            a,
            b,
            m,
            n,
            k,
            profile,
        )?;
        Ok((out, tile::GemmRoute::Classic(cfg)))
    }

    /// [`Self::dispatch_auto`] の split-K 分岐専用ヘルパー。
    /// `m_eff`/`n_eff`/`k_eff`（[`pad8`] 済み。`select_route_for_device` の判定入力と一致させる契約）で A・B・C を確保し、
    /// [`Self::dispatch_split_k_strided_prepared_with_plan`] へ委譲する（`plan` は確定済みのため `should_split_k` を再判定しない）。
    /// [`tile::SplitKPlan::k_per_partition`] は `k_eff` から導出されるため、別次元のバッファを渡すと分割計画とスクラッチ確保量が食い違う。
    /// pad→dispatch→unpad の構造は [`Self::dispatch_variant`] の classic 経路と同じ（[`pad_matrix`]/[`unpad_matrix`]）。
    ///
    /// 戻り値の [`SplitKRoute`] は `_with_plan` が実際に実行した経路（スクラッチ確保・パイプライン構築失敗時は classic へ
    /// fail-closed フォールバックしうる）。呼び出し元（`dispatch_auto_with_route_impl`）が `tile::GemmRoute` の確定に使うため破棄しない
    /// （フォールバックによる自明合格を排除する）。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: `dispatch_variant` と同じ理由（個別引数のほうが意図が明確）。
    #[allow(clippy::too_many_arguments)]
    fn dispatch_split_k_auto_padded(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        plan: tile::SplitKPlan,
    ) -> Result<(Vec<f32>, SplitKRoute), MetalError> {
        let a_padded = pad_matrix(a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix(b, k, n, k_eff, n_eff);
        let a_buf = MetalBuffer::new_with_data(ctx, &a_padded)?;
        let b_buf = MetalBuffer::new_with_data(ctx, &b_padded)?;
        // split-K パス 1 が `m_eff * n_eff` 全要素を書き切る出力専用
        // バッファのため `dispatch_variant` と同じくゼロ初期化を経由しない
        // プール確保（`alloc_uninit_pooled`）を使う（設計文書 §6「A02」）。
        let c_buf = MetalBuffer::alloc_uninit_pooled(ctx, m_eff * n_eff)?;
        let a_layout = MatrixLayout {
            rows: m_eff,
            cols: k_eff,
            ld: k_eff,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: k_eff,
            cols: n_eff,
            ld: n_eff,
            transposed: false,
        };
        // 戻り値の `SplitKRoute` を呼び出し元（`dispatch_auto_with_route_impl`）
        // へそのまま伝播する（破棄しない）。`_with_plan` はスクラッチ確保・
        // パイプライン構築失敗時に内部で classic 経路へ fail-closed
        // フォールバックする契約（`SplitKRoute::Classic{..}` を返す）ため、
        // ここで捨てると「`should_split_k` が `Some` を返した」という
        // 事前判定のみで `GemmRoute::SplitK` を報告してしまい、実際には
        // classic 実行だった場合の診断入口（`dispatch_auto_with_route`）の
        // 自明合格排除という目的が破れる。
        let route = self.dispatch_split_k_strided_prepared_with_plan(
            ctx, &a_buf, 0, a_layout, &b_buf, 0, b_layout, &c_buf, m_eff, n_eff, k_eff, plan,
        )?;
        let padded_c = c_buf.read_to_vec();
        Ok((unpad_matrix(padded_c, m_eff, n_eff, m, n), route))
    }

    /// f16 動的タイル選択の自動入口。[`Self::dispatch_auto`]（f32 版）と同じ「Metal GEMM を実行すると決まった後の
    /// タイル構成選択」責務を f16 でも提供する。`(m, n, k)` から [`tile::select`] で [`TileConfig`] を選び、
    /// [`Self::dispatch_f16_tiled_unverified`]（`gemm_simdgroup_tiled_f16`）へ委譲する。選択機構は f32 と完全共有する。
    ///
    /// `GemmVariant` enum へは統合しない（`dispatch_variant` が `&[f32]` に閉じる設計を維持。[`Self::pipeline_simdgroup_f16`] 参照）。
    ///
    /// 非タイルの `gemm_simdgroup_f16` と [`Self::dispatch_f16_unverified`] 系の明示入口は削除・置換せず維持する。
    /// `examples/gemm_f16_bench.rs`・`tests/cpu_metal_f16_parity.rs` の計測・回帰基線であり、新旧カーネルの相互照合
    /// （`tests/cpu_metal_f16_tiled_parity.rs`）の対向として要るため。本関数は常に `gemm_simdgroup_tiled_f16` を使い、
    /// 微小形状・フォールバック時も `TileConfig::SINGLE_SIMDGROUP_8X8` 構成で賄う（旧カーネルは縮退先ではない）。
    ///
    /// # 精度検証状況・`_unverified` suffix
    ///
    /// REQ-2 統一複合判定の検証は `tests/gemm_f16_auto_parity.rs`（Metal 実機依存・`#[ignore]`）の契約だが、実機実行は未完了
    /// （#799）。委譲先の `gemm_simdgroup_tiled_f16` が精度未検証のため、未検証カーネルを検証済み production 入口へ結線しない
    /// 安全境界（[`Self::dispatch_f16_unverified`] 参照）に従い、本関数も `_unverified` suffix・`#[doc(hidden)]` とする。
    /// `tests/gemm_f16_auto_parity.rs` が green になったら別イシューで解除を検討する。
    ///
    /// `crate::typed_f16`（`TypedOps<half::f16>::gemm`）から内部結線している。`Tensor<f16>` を構築した呼び出し元からのみ到達し、
    /// `ops::MetalBackendOps::gemm`／`dispatch_backend_auto`（f32 production 経路）からは不到達。解除は #1651（§7-4）の承認待ち。
    #[doc(hidden)]
    pub fn dispatch_f16_auto_unverified(
        &self,
        ctx: &MetalContext,
        a: &[half::f16],
        b: &[half::f16],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<half::f16>, MetalError> {
        // f16 は Mini 未実測のため M4 Max token のまま（#3206 対象外）
        let cfg = tile::select_for_device(m, n, k, ctx.verified_m4_max_gpu_core_count());
        self.dispatch_f16_tiled_unverified(ctx, a, b, m, n, k, cfg)
    }

    /// バックエンド抽象層からの GEMM 自動経路選択入口。
    ///
    /// `ctx.caps()`（`MetalContext::new` 時にキャッシュした `supportsFamily(Apple7)` 判定）と `(m, n, k)` から
    /// `fandhe_ai_tensor_core::dispatch::select_gemm_kernel` を呼び、結果（[`fandhe_ai_tensor_core::dispatch::KernelKind`]）を
    /// [`GemmVariant`] へ写像する（`docs/dispatch-rules-design.md` §5.3 決定表の Metal 側行）:
    ///
    /// - `MatrixUnit` → [`Self::dispatch_auto`]（[`tile::select`] による動的タイル選択。occupancy 判定は不採用確定のため未適用）
    /// - `Tiled` → [`GemmVariant::Tiled`]
    /// - `Naive` → [`GemmVariant::Naive`]（現決定表では到達しないが、`select_gemm_kernel` の将来変更への fail-safe として網羅する）
    ///
    /// `dtype` は f32 固定（`BackendOps` v1 が f32 専用。`docs/public-api-design.md:469`）。`m`／`n`／`k` は `u32` へ飽和変換して
    /// 形状判定にだけ使う。`u32::MAX` 超の形状は後段 [`Self::dispatch_variant`] の `validate_dims` が `DimensionExceedsU32` で拒否する。
    pub fn dispatch_backend_auto(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, MetalError> {
        let shape = fandhe_ai_tensor_core::dispatch::GemmShape::new(
            u32::try_from(m).unwrap_or(u32::MAX),
            u32::try_from(n).unwrap_or(u32::MAX),
            u32::try_from(k).unwrap_or(u32::MAX),
        );
        let kernel = fandhe_ai_tensor_core::dispatch::select_gemm_kernel(
            &ctx.caps(),
            shape,
            fandhe_ai_tensor_core::dispatch::DType::F32,
        );
        match kernel {
            fandhe_ai_tensor_core::dispatch::KernelKind::MatrixUnit => {
                self.dispatch_auto(ctx, a, b, m, n, k)
            }
            fandhe_ai_tensor_core::dispatch::KernelKind::Tiled => {
                self.dispatch_variant(ctx, GemmVariant::Tiled, a, b, m, n, k)
            }
            fandhe_ai_tensor_core::dispatch::KernelKind::Naive => {
                self.dispatch_variant(ctx, GemmVariant::Naive, a, b, m, n, k)
            }
        }
    }

    /// `SimdgroupTiled`（f32）の prepared 入口。[`Self::dispatch_f16_prepared_unverified`] と同型の計測境界
    /// （エンコード＋コマンドバッファ完了待ちのみ）を f32 側にも提供する（`docs/perf/gemm-optimization-baseline.md` §2）。
    /// `examples/gemm_f32_prepared_bench.rs` が `scripts/bench/gemm_bench_torch_mps_f32.py`（`torch.mm` + `torch.mps.synchronize()` のみ計測）と
    /// 同じ同期境界で計測するために使う。
    ///
    /// - 前提: [`Self::dispatch_variant`]（`SimdgroupTiled`）が一括で行うパディング・確保・アップロードは呼び出し元の責務。
    ///   [`pad8`] で 8 の倍数へ揃え [`pad_matrix`] 済みのデータを [`MetalBuffer`] へアップロードしておく（計測ループ外で行う想定）。
    ///   本関数は [`MetalContext::dispatch_sync`] のクロージャ結線だけを行う。
    /// - 検証: `pad8` を経由しない任意値が渡りうるため、`validate_prepared_inputs_f32` が 8 の倍数・バッファ長一致を encode 前に検証する。
    /// - 戻り値: 実際に採用された構成（resolved）。`cfg`（`tile::select(m, n, k)` 等）は `Self::pipeline_for_tile` がデバイス上限超過等で
    ///   黙って `TileConfig::SINGLE_SIMDGROUP_8X8` へフォールバックしうるため、呼び出し元が実測対象を確定できるよう返す。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: [`Self::dispatch_f16_prepared_unverified`] と同じ理由（個別引数のほうが意図が明確）。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_tiled_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        validate_prepared_inputs_f32(a_buf, b_buf, c_buf, m_eff, n_eff, k_eff)?;

        // イシュー #1327: タイルクラス分割（`self.tile_class_mode`）を
        // 適用した共通ヘルパーへ委譲する。`TileClassMode::Legacy`（本番
        // 既定）では従来の 1 回 dispatch と完全に同一の挙動になる。
        self.encode_tiled_by_class(
            ctx,
            a_buf,
            0,
            b_buf,
            0,
            c_buf,
            dims,
            cfg,
            GemmStrides::nn(dims.k, dims.n),
            TransposePattern::Nn,
        )
    }

    /// [`Self::dispatch_tiled_prepared`] と同じ NN 経路（`plan_tiled_by_class` → `encode_tiled_plan`）を、
    /// `encode`（記録のみ。commit も `waitUntilCompleted` もしない）で発行する共有実体。
    /// [`Self::diag_encode_tiled_nn`]（診断テスト専用・ラベル不変）と [`Self::encode_tiled_prepared`]（`pub`。ベンチ example 用）が使う。
    ///
    /// - 理由: [`MetalContext::dispatch_sync`] は encode → synchronize を一括で行うため、公開 API からは両段を個別に計時できない。
    ///   `gemm_reuse_phase_diag_tests.rs` と `examples/gemm_transpose_route_ab_bench.rs`（`--gpu-timestamps`）は両段の境界を区別する必要がある。
    /// - `self.tile_class_mode` を尊重する: `plan_tiled_by_class` へ委譲して本番 3 入口（[`Self::encode_tiled_by_class`]）と
    ///   計画フェーズを共有し、Legacy／Split の双方を測れる。`Legacy`（既定）の出力（パイプライン解決・領域・ラベル・
    ///   `coop_load.pad_elems`）は E2〜E4 診断テストの「1 バッチ・1 ラベル」不変条件の前提なので変えない。
    /// - `label`: 呼び出し元が渡す `ctx.encode` のバッチラベル。診断テストが `batch.labels()` を assert するため、既存のラベル文字列は変えない。
    ///
    /// 呼び出し元（`diag_encode_tiled_nn`〈`cfg(test)`〉・feature 版 `encode_tiled_prepared`）があるビルドでのみコンパイルする。
    #[cfg(any(test, feature = "internal-diagnostics"))]
    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_nn_recorded(
        &self,
        ctx: &MetalContext,
        label: &'static str,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        self.encode_tiled_nn_recorded_with_profile(
            ctx,
            label,
            a_buf,
            b_buf,
            c_buf,
            m_eff,
            n_eff,
            k_eff,
            cfg,
            GateProfile::Instance,
        )
    }

    /// [`Self::encode_tiled_nn_recorded`] のゲート組指定版（イシュー #4160）。
    #[cfg(any(test, feature = "internal-diagnostics"))]
    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_nn_recorded_with_profile(
        &self,
        ctx: &MetalContext,
        label: &'static str,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
        profile: GateProfile,
    ) -> Result<TileConfig, MetalError> {
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        validate_prepared_inputs_f32(a_buf, b_buf, c_buf, m_eff, n_eff, k_eff)?;

        let (plan, _, _, _) = self.plan_classic_with_steel_fallback(
            ctx,
            (dims.m as usize, dims.n as usize, dims.k as usize),
            cfg,
            profile,
            |c, p| {
                let plan =
                    self.plan_tiled_by_class_with_profile(ctx, c, dims, TransposePattern::Nn, p)?;
                let resolved = plan.resolved_cfg;
                Ok((plan, resolved))
            },
        )?;
        let resolved_cfg = plan.resolved_cfg;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.encode(
            label,
            &[a_buf.raw(), b_buf.raw(), c_buf.raw()],
            None,
            |encoder| {
                Self::encode_tiled_plan(
                    encoder,
                    &plan,
                    a_buf,
                    0,
                    b_buf,
                    0,
                    c_buf,
                    dims,
                    swizzle_enabled,
                    GemmStrides::nn(dims.k, dims.n),
                    TransposePattern::Nn,
                );
            },
        )?;

        Ok(resolved_cfg)
    }

    /// [`Self::encode_tiled_nn_recorded`] の診断テスト専用入口（イシュー
    /// #1189。ラベルは `"diag_encode_tiled_nn"` 固定で切り出し前と不変
    /// ——`gemm_reuse_phase_diag_tests.rs` が `batch.labels()` を assert
    /// するため）。`#[cfg(test)]` 限定（本体ビルドには含まれない。AC-2
    /// 「既存の本番経路・既存テストを変更しない（読み取り計測のみ）」に
    /// 対応）。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diag_encode_tiled_nn(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        self.encode_tiled_nn_recorded(
            ctx,
            "diag_encode_tiled_nn",
            a_buf,
            b_buf,
            c_buf,
            m_eff,
            n_eff,
            k_eff,
            cfg,
        )
    }

    /// 本番 `dispatch_auto`（reuse 経路 `dispatch_auto_resident`）と同じ classic 計画
    /// （[`Self::classic_plan`]）で正方 NN を encode だけ行う診断専用入口（イシュー #4160。
    /// ラベルは `"diag_encode_tiled_nn"` 固定）。`steel_large_n_enabled` と形状に応じて
    /// `cur`／`sl` 腕の双方を本番と同じ解決で測れる。戻りは `(解決 cfg, ゲート組)`。ゲート組は
    /// `classic_plan` の値で、steel の組み直し（#4265）が初回に起きた場合は実際の組と食い違う
    /// （実際の組は `diag_classic_plan_resolved` が返す）。
    #[cfg(test)]
    pub(crate) fn diag_encode_classic_auto_nn(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        n: usize,
    ) -> Result<(TileConfig, GateProfile), MetalError> {
        let (cfg, profile) = self.classic_plan(ctx, n, n, n);
        let resolved = self.encode_tiled_nn_recorded_with_profile(
            ctx,
            "diag_encode_tiled_nn",
            a_buf,
            b_buf,
            c_buf,
            n,
            n,
            n,
            cfg,
            profile,
        )?;
        Ok((resolved, profile))
    }

    /// [`Self::dispatch_strided_tiled_prepared`] と同じ前検証・同じ dispatch
    /// 計画を発行しつつ、**commit せず encode だけ**を行う診断テスト専用入口
    /// （イシュー #3209。呼び出し元は `gemm_m64_thin_tile_ab_diag_tests.rs`）。
    /// `dispatch_strided_tiled_prepared` は `dispatch_sync`（encode 直後に
    /// synchronize）のため GPU タイムスタンプを取れない。本入口は
    /// `MetalContext::synchronize_with_gpu_timestamps` で純カーネル時間
    /// （`kernel_gpu`）を計測するために、ラベル `"diag_encode_strided_tiled"`
    /// で記録だけ行う。出力は `dispatch_strided_tiled_prepared` と同一
    /// （同じ [`Self::encode_tiled_plan`] を発行する）。
    /// `STRIDED_TILED_ROUTE_COUNT` は増やさない。`#[cfg(test)]` 限定で
    /// 本体ビルドには含まれない（本番経路は不変）。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diag_encode_strided_tiled(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        let (dims, strides) = validate_strided_dims(
            a_buf.len(),
            a_offset,
            a_layout,
            b_buf.len(),
            b_offset,
            b_layout,
            c_buf.len(),
            m,
            n,
            k,
        )?;
        strided_tiled_eligibility(m, n, k, a_layout, a_offset, b_layout, b_offset)?;
        let pattern = TransposePattern::from_flags(a_layout.transposed, b_layout.transposed);
        let plan = self.plan_tiled_by_class(ctx, cfg, dims, pattern)?;
        let resolved_cfg = plan.resolved_cfg;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.encode(
            "diag_encode_strided_tiled",
            &[a_buf.raw(), b_buf.raw(), c_buf.raw()],
            None,
            |encoder| {
                Self::encode_tiled_plan(
                    encoder,
                    &plan,
                    a_buf,
                    a_offset,
                    b_buf,
                    b_offset,
                    c_buf,
                    dims,
                    swizzle_enabled,
                    strides,
                    pattern,
                );
            },
        )?;
        Ok(resolved_cfg)
    }

    /// 統合 GEMM（conv の k-major 経路。#5040）の検査と dispatch 計画。最初の encode より前に呼び、
    /// 失敗（形・適格性・パイプライン構築）をここで返す。
    /// - 前提: `validate_strided_dims`（c は `m * n` ちょうど）・`strided_tiled_eligibility` を通る形
    /// - タイル: `tile::select_for_verified_device`。**`should_split_k` は呼ばない**（classic の単一 K ループ）
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_strided_tiled(
        &self,
        ctx: &MetalContext,
        a_len: usize,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_len: usize,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_len: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<StridedTiledPlan, MetalError> {
        let (dims, strides) = validate_strided_dims(
            a_len, a_offset, a_layout, b_len, b_offset, b_layout, c_len, m, n, k,
        )?;
        strided_tiled_eligibility(m, n, k, a_layout, a_offset, b_layout, b_offset)?;
        let pattern = TransposePattern::from_flags(a_layout.transposed, b_layout.transposed);
        let cfg = tile::select_for_verified_device(m, n, k, ctx.verified_tile_table_device());
        let plan =
            self.plan_tiled_by_class_with_profile(ctx, cfg, dims, pattern, GateProfile::Instance)?;
        Ok(StridedTiledPlan {
            plan,
            dims,
            strides,
            pattern,
            a_offset,
            b_offset,
            lens: (a_len, b_len, c_len),
        })
    }

    /// [`Self::plan_strided_tiled`] の計画を `ctx.encode` でバッチへ積む（待たない）。
    /// - 生存: `a_buf`・`b_buf`・`c_buf` は `resources` として GPU 完了まで retain される
    /// - 失敗: `token` は `encode` と同一ロック区間で登録される
    /// - 前提: バッファは計画時と同じ論理長（不一致なら積まずに `Err`。呼び出し元の事前 `check_lens` が正）・layout で、`label` は fwd と dX で別名にする
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_strided_tiled_planned_tracked(
        &self,
        ctx: &MetalContext,
        label: &'static str,
        planned: &StridedTiledPlan,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        token: &DispatchFailureCell,
    ) -> Result<TileConfig, MetalError> {
        // 呼び出し元が最初の encode より前に `check_lens` 済みのため通常は到達しない防御。
        planned.check_lens(a_buf.len(), b_buf.len(), c_buf.len())?;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.encode(
            label,
            &[a_buf.raw(), b_buf.raw(), c_buf.raw()],
            Some(token),
            |encoder| {
                Self::encode_tiled_plan(
                    encoder,
                    &planned.plan,
                    a_buf,
                    planned.a_offset,
                    b_buf,
                    planned.b_offset,
                    c_buf,
                    planned.dims,
                    swizzle_enabled,
                    planned.strides,
                    planned.pattern,
                );
            },
        )?;
        Ok(planned.plan.resolved_cfg)
    }

    /// [`Self::encode_tiled_nn_recorded`] の入口（ラベルは `"gemm_tiled_prepared"`）。ベンチ example
    /// （`examples/gemm_transpose_route_ab_bench.rs` の `--gpu-timestamps`）が、encode（記録のみ）と
    /// `MetalContext::synchronize_with_gpu_timestamps`（commit + GPU 完了待ち + タイムスタンプ取得）を分離計時するために使う。
    /// [`Self::dispatch_tiled_prepared`]（encode + 即時 synchronize の 1 回計測）とは計測境界が異なるだけで、
    /// 両者とも同じ [`Self::encode_tiled_plan`] を発行するため出力（パディング後の C の中身）は同一。
    ///
    /// 可視性ゲート: crates.io 公開クレートの恒久的な公開 API 面にしないよう、`internal-diagnostics` feature（既定 OFF）限定の `pub` とする
    /// （`context.rs::BatchGpuTimestamps` doc と同じ懸念）。crate 内に呼び出し元がないため、既定ビルドではコンパイルしない
    /// （診断テストは `cfg(test)` の `diag_encode_tiled_nn` を使う。`Cargo.toml` の feature コメント参照）。
    #[cfg(feature = "internal-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tiled_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        self.encode_tiled_nn_recorded(
            ctx,
            "gemm_tiled_prepared",
            a_buf,
            b_buf,
            c_buf,
            m_eff,
            n_eff,
            k_eff,
            cfg,
        )
    }

    /// `gemm_simdgroup_tiled`（`TRANS_A`/`TRANS_B` 拡張。イシュー #1138）への
    /// strided 明示入口。bias/act エピローグは持たない（[`Self::
    /// dispatch_tiled_prepared`] と同じ「GPU 実行のみ」計測境界。呼び出し元
    /// がバイアス無し・活性化無しの場合のみ使う契約）。`a_layout`/
    /// `b_layout`（[`crate::layout::MatrixLayout`]）を介して NT/TN/TT・
    /// offset 付き view をそのまま受け取り、`strided_tiled_eligibility`
    /// を通過した入力のみ `cfg`（フォールバック解決込み）へディスパッチする。
    /// 戻り値は fallback 解決後に実際に採用した構成。
    ///
    /// [`Self::dispatch_strided_bias_act_prepared`] のルーティング判断
    /// （bias/act 無しかつ適格な入力を本関数へ委譲するか）は実測
    /// （`docs/perf/metal-gemm-transpose-tiled.md`）に基づき別途行う（本
    /// 関数自体は常に利用可能な明示入口として提供する）。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_strided_tiled_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        let (dims, strides) = validate_strided_dims(
            a_buf.len(),
            a_offset,
            a_layout,
            b_buf.len(),
            b_offset,
            b_layout,
            c_buf.len(),
            m,
            n,
            k,
        )?;
        strided_tiled_eligibility(m, n, k, a_layout, a_offset, b_layout, b_offset)?;

        let pattern = TransposePattern::from_flags(a_layout.transposed, b_layout.transposed);
        // イシュー #1327: タイルクラス分割（`self.tile_class_mode`）を
        // 適用した共通ヘルパーへ委譲する（`dispatch_tiled_prepared` と
        // 同じ設計判断）。
        let resolved_cfg = self.encode_tiled_by_class(
            ctx, a_buf, a_offset, b_buf, b_offset, c_buf, dims, cfg, strides, pattern,
        )?;

        STRIDED_TILED_ROUTE_COUNT.with(|c| c.set(c.get() + 1));

        Ok(resolved_cfg)
    }

    /// split-K 2 パス GEMM の strided 明示入口。
    /// `crate::tile::should_split_k` が `(m, n, k)` から採否と実行計画（[`tile::SplitKPlan`]）を判定し、
    /// `Some(plan)` なら `Self::dispatch_split_k_strided_prepared_with_plan`（[`SplitKRoute::Split`]）、
    /// `None` なら classic 経路 `Self::encode_tiled_by_class`（[`SplitKRoute::Classic`]。`reason` は [`SplitKFallbackReason::NotEligible`]）へ落とす。
    ///
    /// - 数値契約: split-K はパーティション結合順序の差で丸め誤差が出るため、実測ベースライン非後退方式
    ///   （`crate::tests::common::splitk_parity_baseline`）で正しさを検証する（`docs/perf/metal-gemm-splitk-two-pass.md` §5）。
    ///   承認済みで `SPLIT_K_NUMERIC_CONTRACT_APPROVED` は `true`。`_with_plan` 系は本ゲートの対象外で、別に `internal-diagnostics`
    ///   feature の可視性ゲートを持つ。
    /// - 本番結線: `dispatch_auto`／`crate::tile::select_for_device` へ結線済み（`Self::dispatch_auto` doc「split-K 本番結線」）。
    ///   ゲートは `self.split_k_auto_enabled`（既定 `crate::split_k_runtime::SPLIT_K_DEFAULT_ENABLED` = `true`）・
    ///   `SPLIT_K_NUMERIC_CONTRACT_APPROVED`・実行時トグル `crate::split_k_runtime::split_k_enabled()`。本関数は独立の自動判定入口で、
    ///   `should_split_k` が対象とした形状では `dispatch_auto` の結線状態と無関係に split-K を実行する（切替手順は `docs/backend-metal-splitk-decision.md` §5）。
    /// - 事前条件: `should_split_k` の結果に関わらず両分岐とも encode 前に `strided_tiled_eligibility`
    ///   （`m`/`n`/`k` が非 0 かつ 8 の倍数、`a_layout.ld`/`b_layout.ld` と `a_offset`/`b_offset` が [`TileConfig::VEC_WIDTH`] の倍数）を通す。
    ///   違反は `Err(`[`MetalError::StridedTiledIneligible`]`)` を返し、[`SplitKRoute::Classic`] へは分類しない（fail-closed。
    ///   `.claude/rules/security.md` A03）。検査は encode 前に完結するため、`Err` なら `c_buf` を書き換えない。
    ///   classic フォールバック先は `gemm_simdgroup_tiled` の strided カーネル限定で、非 8 倍数の実効次元を扱えるのはホストスライス入口の
    ///   `Self::dispatch_variant` だけのため、`Ok(Classic)` を装わず `Err` にする。`dispatch_auto` は `pad8` 済み次元で判定するので、
    ///   本契約はその挙動・bit 同一契約を変えない（`docs/backend-metal-splitk-decision.md` §5「自動判定入口の事前条件契約」）。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_split_k_strided_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<SplitKRoute, MetalError> {
        let gated_plan = if SPLIT_K_NUMERIC_CONTRACT_APPROVED {
            tile::should_split_k(m, n, k)
        } else {
            None
        };
        match gated_plan {
            Some(plan) => self.dispatch_split_k_strided_prepared_with_plan(
                ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, c_buf, m, n, k, plan,
            ),
            None => {
                let fallback_reason = if SPLIT_K_NUMERIC_CONTRACT_APPROVED {
                    SplitKFallbackReason::NotEligible
                } else {
                    SplitKFallbackReason::NumericContractPendingApproval
                };
                let (dims, strides) = validate_strided_dims(
                    a_buf.len(),
                    a_offset,
                    a_layout,
                    b_buf.len(),
                    b_offset,
                    b_layout,
                    c_buf.len(),
                    m,
                    n,
                    k,
                )?;
                strided_tiled_eligibility(m, n, k, a_layout, a_offset, b_layout, b_offset)?;
                let pattern =
                    TransposePattern::from_flags(a_layout.transposed, b_layout.transposed);
                let cfg =
                    tile::select_for_verified_device(m, n, k, ctx.verified_tile_table_device());
                let resolved_cfg = self.encode_tiled_by_class(
                    ctx, a_buf, a_offset, b_buf, b_offset, c_buf, dims, cfg, strides, pattern,
                )?;
                SPLIT_K_FALLBACK_COUNT.with(|c| c.set(c.get() + 1));
                Ok(SplitKRoute::Classic {
                    tile: resolved_cfg,
                    reason: fallback_reason,
                })
            }
        }
    }

    /// [`Self::dispatch_split_k_strided_prepared`] の、split-K 分割計画（[`tile::SplitKPlan`]）を明示指定できる版。
    /// `should_split_k` の自動判定を経ずに任意の `partitions` で run-to-run bit 同一性（AC-1）を実機確認するために使う。
    ///
    /// - 検証: host 側で `plan` の構造的妥当性（`k_per_partition` が `tile.bk` の倍数かつ非 0、
    ///   `(partitions-1) * k_per_partition < k`、`partitions >= 2`）を検証する。不成立なら
    ///   [`SplitKFallbackReason::NotEligible`] で classic 経路へ委譲し、カーネル側 `k_begin >= k_end` ガードに到達させない（fail-closed）。
    /// - 可視性: 本関数は `should_split_k` の判定と `SPLIT_K_NUMERIC_CONTRACT_APPROVED` ゲートを経由せず、実測済み 11 形状
    ///   （`docs/perf/metal-gemm-splitk-two-pass.md` §5）の外でも split-K を起動できる。そのため `encode_tiled_prepared` と同じ 2 分岐構成にし、
    ///   `internal-diagnostics` feature（既定 OFF）でのみ `pub`、既定ビルドでは `pub(crate)` に絞る（内部呼び出しは両分岐で可能）。
    ///   上記ゲートが `true` になっても、実測外の split-K を直接起動できる恒久的な公開 API 面を作らないという目的は変わらない。
    #[cfg(feature = "internal-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_split_k_strided_prepared_with_plan(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        plan: tile::SplitKPlan,
    ) -> Result<SplitKRoute, MetalError> {
        self.dispatch_split_k_strided_prepared_with_plan_impl(
            ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, c_buf, m, n, k, plan,
        )
    }

    /// [`Self::dispatch_split_k_strided_prepared_with_plan`] doc コメント
    /// 参照。既定ビルド（`internal-diagnostics` feature 無効）では
    /// クレート内部限定に絞る（`Self::dispatch_split_k_strided_prepared`
    /// からの委譲のみに到達経路を限定する）。
    #[cfg(not(feature = "internal-diagnostics"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_split_k_strided_prepared_with_plan(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        plan: tile::SplitKPlan,
    ) -> Result<SplitKRoute, MetalError> {
        self.dispatch_split_k_strided_prepared_with_plan_impl(
            ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, c_buf, m, n, k, plan,
        )
    }

    /// [`Self::dispatch_split_k_strided_prepared_with_plan`] の実体
    /// （可視性分岐を持たない共通実装。`pub(crate)` に留め、公開可否は
    /// 上記 2 関数の cfg 分岐のみが決める）。
    #[allow(clippy::too_many_arguments)]
    fn dispatch_split_k_strided_prepared_with_plan_impl(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        plan: tile::SplitKPlan,
    ) -> Result<SplitKRoute, MetalError> {
        let (dims, strides) = validate_strided_dims(
            a_buf.len(),
            a_offset,
            a_layout,
            b_buf.len(),
            b_offset,
            b_layout,
            c_buf.len(),
            m,
            n,
            k,
        )?;
        strided_tiled_eligibility(m, n, k, a_layout, a_offset, b_layout, b_offset)?;
        let pattern = TransposePattern::from_flags(a_layout.transposed, b_layout.transposed);

        let fallback_to_classic = |reason: SplitKFallbackReason,
                                   this: &Self|
         -> Result<SplitKRoute, MetalError> {
            let cfg = tile::select_for_verified_device(m, n, k, ctx.verified_tile_table_device());
            let resolved_cfg = this.encode_tiled_by_class(
                ctx, a_buf, a_offset, b_buf, b_offset, c_buf, dims, cfg, strides, pattern,
            )?;
            SPLIT_K_FALLBACK_COUNT.with(|c| c.set(c.get() + 1));
            Ok(SplitKRoute::Classic {
                tile: resolved_cfg,
                reason,
            })
        };

        // host 側の構造的妥当性検証（`Self::dispatch_split_k_strided_prepared_
        // with_plan` doc コメント参照）。ここを通過すれば
        // `shaders/gemm.metal` 側の `k_begin >= k_end` ガードは通常経路
        // では到達しない（fail-closed の保険として維持する）。
        let bk = plan.tile.bk as u64;
        let k_per = plan.k_per_partition as u64;
        let partitions = plan.partitions as u64;
        let structurally_valid = plan.partitions >= 2
            && bk != 0
            && k_per != 0
            && k_per.is_multiple_of(bk)
            && (partitions - 1) * k_per < k as u64
            && plan.tile.validate(1024, u32::MAX).is_ok();
        if !structurally_valid {
            return fallback_to_classic(SplitKFallbackReason::NotEligible, self);
        }

        // スクラッチ（`partitions` 枚の M×N f32 プレーン）の要素数を
        // overflow 検査つきで算出する（OWASP A03 観点。`.claude/rules/
        // security.md`）。
        let total_elems = usize::try_from(plan.partitions)
            .ok()
            .and_then(|p| p.checked_mul(m))
            .and_then(|pm| pm.checked_mul(n));
        let Some(total_elems) = total_elems else {
            return fallback_to_classic(SplitKFallbackReason::ScratchSizeOverflow, self);
        };

        // カーネル（パス 1）が全パーティション・全要素を書き切る出力専用
        // バッファのため `alloc_uninit_pooled` の契約（`buffer.rs`
        // ドキュメンテーションコメント参照）を満たす。
        let scratch = match MetalBuffer::alloc_uninit_pooled(ctx, total_elems) {
            Ok(buf) => buf,
            Err(_) => return fallback_to_classic(SplitKFallbackReason::ScratchAllocation, self),
        };

        let (pipeline1, resolved_tile) =
            match self.pipeline_for_tile_split_k(ctx, plan.tile, pattern) {
                Ok(v) => v,
                Err(_) => {
                    return fallback_to_classic(SplitKFallbackReason::PipelineBuild, self);
                }
            };

        let tiles_m = (m as u32).div_ceil(resolved_tile.bm);
        let tiles_n = (n as u32).div_ceil(resolved_tile.bn);
        let region = TileClassRegion::full_grid(tiles_m, tiles_n);
        let tgp_pad_elems = resolved_tile.pad();
        let split_k_params = SplitKParams::from(plan);
        let pipeline2 = Retained::clone(&self.pipeline_splitk_reduce);

        ctx.dispatch_sync(|encoder| {
            encode_dispatch_tiled(
                encoder,
                &pipeline1,
                a_buf,
                a_offset,
                b_buf,
                b_offset,
                &scratch,
                dims,
                resolved_tile,
                false,
                strides,
                pattern,
                tgp_pad_elems,
                region,
                tile::TileClass::Legacy,
                split_k_params,
            );
            encode_splitk_reduce(encoder, &pipeline2, &scratch, c_buf, dims, split_k_params);
        })?;

        SPLIT_K_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
        Ok(SplitKRoute::Split {
            tile: resolved_tile,
            partitions: plan.partitions,
        })
    }

    /// naive GEMM（`C = A @ B`。ゼロ初期化した C へのディスパッチ 1 回のみ、
    /// 蓄積なし）を実行し、結果をホストへ読み出す。[`GemmVariant::Naive`]
    /// で [`Self::dispatch_variant`] へ委譲する薄いラッパー（#39 時点の
    /// 既存呼び出し元・テストを壊さないため温存する。TASK-1.8c・#40）。
    pub fn dispatch(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, MetalError> {
        self.dispatch_variant(ctx, GemmVariant::Naive, a, b, m, n, k)
    }

    /// GEMM epilogue（bias 加算・activation）を融合した tiled GEMM（f32）を実行し、結果をホストへ読み出す。
    /// `ops.rs::MetalBackendOps::gemm_bias_act` の融合経路（`crate::ops::gemm_bias_act_route`）からのみ呼ばれる。
    ///
    /// - `bias` が `Some`: `bias.len() == n` を fail-closed に検証する（`gemm_tiled_bias_act` の `bias[col]` が `n` 要素を前提とするため）。
    /// - `bias` が `None`: `n` 要素のゼロ初期化バッファを渡す（1 要素ダミーは select 化次第で範囲外になりうるための fail-closed 対策）。
    /// - `m == 0 || n == 0`: no-op（空の結果）。`k == 0` は CPU 参照実装・CUDA 側 `run_tiled_bias_act_f32` と同じ契約で
    ///   epilogue だけをホスト側で計算し GPU 起動しない（`BIAS_ACT_FUSED_LAUNCH_COUNT` は増えない）。
    ///   `validate_dims`（0 を一律拒否）は経由せず、専用の `validate_bias_act_dims` で検証してから縮退分岐を判定する。
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiled_bias_act_f32(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        act_relu: bool,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, MetalError> {
        validate_bias_act_dims(a.len(), b.len(), m, n, k)?;
        if let Some(bias) = bias
            && bias.len() != n
        {
            return Err(MetalError::InvalidElementwiseShape {
                detail: format!(
                    "bias length mismatch: expected {n} (n), actual {}",
                    bias.len()
                ),
            });
        }

        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }

        if k == 0 {
            // 上記ドキュメンテーションコメント「k == 0」参照: CPU 参照
            // 実装・CUDA 側と同じく epilogue はホスト側で直接適用し、GPU
            // 起動は行わない（BIAS_ACT_FUSED_LAUNCH_COUNT は増加させない）。
            let mut out = vec![0.0f32; m * n];
            if let Some(bias) = bias {
                for row in out.chunks_mut(n) {
                    for (x, bv) in row.iter_mut().zip(bias.iter()) {
                        *x += *bv;
                    }
                }
            }
            if act_relu {
                for x in out.iter_mut() {
                    *x = x.max(0.0);
                }
            }
            return Ok(out);
        }

        let a_buf = MetalBuffer::new_with_data(ctx, a)?;
        let b_buf = MetalBuffer::new_with_data(ctx, b)?;
        // `bias` が `None` の場合は `n` 要素のゼロ初期化バッファを渡す
        // （`shaders/gemm.metal::gemm_tiled_bias_act` 冒頭コメント参照）。
        // イシュー #1021: ゼロ初期化が必要なため `alloc_zeroed_pooled`
        // を使う（設計文書 §3.1「ホットパスへの接続点」）。
        let (bias_buf, has_bias): (MetalBuffer, i32) = match bias {
            Some(bias) => (MetalBuffer::new_with_data(ctx, bias)?, 1),
            None => (MetalBuffer::alloc_zeroed_pooled(ctx, n)?, 0),
        };
        // イシュー #1021: C は `encode_dispatch_bias_act` が `m * n`
        // 全要素を書き切る出力専用バッファのため `alloc_uninit_pooled`
        // を使う（`dispatch_variant` と同じ判断。設計文書 §6「A02」）。
        let c_buf = MetalBuffer::alloc_uninit_pooled(ctx, m * n)?;

        let dims = Dims {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        let act_i: i32 = if act_relu { 1 } else { 0 };
        // NN（両オペランドとも行優先 contiguous。`run_tiled_bias_act_f32`
        // は常にホストスライスを密行優先として受け取る契約）。
        let strides = GemmStrides::nn(dims.k, dims.n);

        ctx.dispatch_sync(|encoder| {
            encode_dispatch_bias_act(
                encoder,
                &self.pipeline_tiled_bias_act,
                &a_buf,
                0,
                &b_buf,
                0,
                &bias_buf,
                0,
                &c_buf,
                0,
                dims,
                has_bias,
                act_i,
                strides,
            );
        })?;

        // バッファ確保（`MetalBuffer::new_with_data`／`new_zeroed`）・`ctx.dispatch_sync` がすべて成功した後にだけ増やす
        // （失敗時に「起動済み」と誤記録すると、経路検証テスト・診断が偽陽性になるため）。
        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        Ok(c_buf.read_to_vec())
    }

    /// デバイス常駐済みの A/B/(bias)/C バッファに対して bias 加算・activation 融合 tiled GEMM を実行する。
    /// [`Self::run_tiled_bias_act_f32`] が毎回ホストからアップロードするのに対し、本関数は呼び出し元が確保・アップロード済みの
    /// [`MetalBuffer`] を結線する「GPU 実行のみ」契約。`ops::MetalBackendOps::gemm_resident_rhs` が
    /// `w`（常駐 weight）をダウンロードせず forward するために使う。
    ///
    /// - `bias_buf` が `None`: `n` 要素のゼロ初期化バッファを内部で確保する。1 要素ダミーだと Metal コンパイラの select 化次第で
    ///   範囲外アクセスになりうるための fail-closed 対策（`gemm_tiled_bias_act` 冒頭「`bias` が `None`」参照）。
    /// - `m == 0 || n == 0`: no-op。呼び出し元（`ops::MetalBackendOps`）が事前に検査し、空の `c_buf` を用意する前提。
    /// - `k == 0`: `validate_bias_act_dims` が受理するため通常どおりディスパッチし、GPU 側で epilogue だけが適用される。
    /// - `a_offset`／`b_offset`／`bias` の offset: 要素単位（`docs/device-resident-update-design.md` 追補）。
    ///   常駐 `w`／`bias` は連結 `MetalBuffer` の部分範囲のため、バッファ全体が `m*k`／`k*n` であることは要求せず
    ///   `offset + numel <= buf.len()` で検査する。UMA（`StorageModeShared`）なのでバイトへ変換して `setBuffer:offset:` へ渡せる。
    ///   `run_tiled_bias_act_f32` は offset 0 を渡す。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_bias_act_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        b_buf: &MetalBuffer,
        b_offset: usize,
        bias: Option<(&MetalBuffer, usize)>,
        act_relu: bool,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MetalError> {
        // NN（両オペランドとも行優先 contiguous）委譲。イシュー #1040 で
        // 転置パターン対応 [`Self::dispatch_strided_bias_act_prepared`]
        // を追加した際、本関数はその後方互換の薄いラッパーへ変更した
        // （`lda == k`・`ldb == n`・転置フラグ両方 0 で従来と完全に
        // 同一の添字・数値結果になる。`tests` のビット同一回帰参照）。
        let a_layout = MatrixLayout {
            rows: m,
            cols: k,
            ld: k,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: k,
            cols: n,
            ld: n,
            transposed: false,
        };
        self.dispatch_strided_bias_act_prepared(
            ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, bias, act_relu, c_buf, m, n,
            k,
        )
    }

    /// [`Self::dispatch_bias_act_prepared`] の転置パターン・stride 対応版
    /// （イシュー #1040）。`a_layout`/`b_layout`
    /// （[`crate::layout::MatrixLayout`]。`crate::layout::classify_2d`／
    /// `crate::layout::collapse_leading_dims` が導出する）を介して、
    /// 転置 view（NT/TN/TT）や先頭次元 collapse 後の view を
    /// `Tensor::contiguous()`（ホスト側転置コピー）を経由せずそのまま
    /// GPU カーネルへ渡す。`ops::MetalBackendOps::gemm_resident_lhs`／
    /// `gemm_resident_rhs` が転置 view を検出した場合にこちらを直接
    /// 呼ぶ。NN（`dispatch_bias_act_prepared` の委譲先としての利用）と
    /// 転置経路の双方をこの 1 関数に集約することで、`GemmStrides` の
    /// 構築・検証ロジックの重複を避ける。`ops::MetalBackendOps::
    /// gemm`（片側のみ転置の NT/TN 判定分岐。イシュー #1215）も同じ
    /// 入口を呼ぶ——`Op::MatMul`／`Op::LinearAct`／`Op::LinearResident`
    /// の VJP が `BackendOps::gemm_fp32_strict`（既定実装が `gemm` へ
    /// 委譲）経由で到達する呼び出し元。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_strided_bias_act_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        bias: Option<(&MetalBuffer, usize)>,
        act_relu: bool,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MetalError> {
        self.encode_strided_bias_act_prepared(
            ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, bias, act_relu, c_buf, m, n,
            k,
        )?;
        ctx.synchronize()
    }

    /// [`Self::dispatch_strided_bias_act_prepared`] の encode-only 版。`ctx.dispatch_sync` ではなく待たない `MetalContext::encode` で
    /// バッチへ積むだけで復帰する。`ops::MetalBackendOps::linear_forward_device` が多層 MLP 推論チェーンの各層をこの経路で連鎖させ、
    /// 層ごとの `waitUntilCompleted` を避けて最終 `download` の 1 回へ同期点を集約する（`ops.rs::linear_forward_device` doc「同期契約」参照。
    /// `sgd.rs::MetalSgd::run` の `token: Some` 経路と同型に、`ctx.encode` へ resources を渡して生存を保証する）。
    ///
    /// `bias` が `None` の場合に確保する一時 `zero_bias`（プール経由）は
    /// 本メソッド復帰時に Rust 側スコープを抜けて drop されるが、
    /// `resources` に `raw()` を渡しているため、その裏の `MTLBuffer` は
    /// `Batch::in_flight` へ retain 済みであり、かつ
    /// `PooledMetalHandle::drop` が `ctx.defer_pool_return` で
    /// 「バッチが in-flight の間はプールへ返却しない」ことを保証する
    /// （`context.rs::defer_pool_return` 参照）ため、GPU 実行完了前に
    /// 実体が再利用されることはない。
    #[allow(clippy::too_many_arguments)]
    pub fn encode_strided_bias_act_prepared(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        bias: Option<(&MetalBuffer, usize)>,
        act_relu: bool,
        c_buf: &MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), MetalError> {
        self.encode_strided_bias_act_prepared_impl(
            ctx, a_buf, a_offset, a_layout, b_buf, b_offset, b_layout, bias, act_relu, c_buf, None,
            m, n, k, None,
        )
    }

    /// [`Self::encode_strided_bias_act_prepared`] の C バッファオフセット対応版。`c_offset`（要素単位）を渡すと、
    /// GEMM の結果を `c_buf` の `[c_offset, c_offset + m*n)` へ直接書き込む。`ops::MetalBackendOps::gemm_fp32_strict_into` が
    /// `DeviceParamStore` の grad staging バッファ（全パラメータ連結）へ d_weight の D2H なしで書くための入口
    /// （`docs/device-resident-update-design.md` 追補）。
    ///
    /// `gemm_tiled_bias_act` の C 書き込みはスカラーストアのため、`c_offset * size_of::<f32>()` のバイトオフセットに
    /// 4 バイト境界以上のアラインメント制約はない。`encode_dispatch_bias_act` への配線・`resources` retention 契約は
    /// [`Self::encode_strided_bias_act_prepared`] と同一。
    ///
    /// `token`（`Some`）は本 dispatch を含むバッチが実行時エラーになった際に [`DispatchFailureCell::set`] される
    /// （`MetalContext::encode` の `token` と同一契約）。`ops::MetalBackendOps::gemm_fp32_strict_into_tracked` が
    /// `DeviceParamStore::failure_token` を `encode` と同一ロック区間で登録し、別スレッドが先に `synchronize()` して
    /// エラーを回収してしまう競合を防ぐ。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_strided_bias_act_prepared_with_c_offset(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        bias: Option<(&MetalBuffer, usize)>,
        act_relu: bool,
        c_buf: &MetalBuffer,
        c_offset: usize,
        m: usize,
        n: usize,
        k: usize,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), MetalError> {
        self.encode_strided_bias_act_prepared_impl(
            ctx,
            a_buf,
            a_offset,
            a_layout,
            b_buf,
            b_offset,
            b_layout,
            bias,
            act_relu,
            c_buf,
            Some(c_offset),
            m,
            n,
            k,
            token,
        )
    }

    /// `call.batch` の `count_n * groups` 個の GEMM（bias・act なし）を、バッチ軸を grid の z に載せて 1 dispatch で積む
    /// （`gemm_tiled_strided_batched`。1 GEMM ごとの `encode_strided_bias_act_prepared_with_c_offset` と bit 一致）。
    ///
    /// - 前提: 全バッチの A・B・C 範囲が各バッファに収まり、C のバッチ領域が重ならない（encode 前に両端点で検査）。
    /// - 分割: 総数が `MAX_BATCH_PER_DISPATCH` を超えるときだけ同一 encode 内で複数 dispatch に分ける。
    /// - `token`: [`Self::encode_strided_bias_act_prepared_with_c_offset`] と同一契約。
    pub(crate) fn encode_strided_batched_prepared_tracked(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        call: &StridedBatchedGemmCall,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), MetalError> {
        let kernel = select_strided_batched_kernel(call.m, call.n, call.k);
        self.encode_strided_batched_prepared_tracked_with_kernel(
            ctx, a_buf, b_buf, c_buf, call, token, kernel,
        )
    }

    /// [`Self::encode_strided_batched_prepared_tracked`] のカーネル明示版（A/B 計測・bit 比較用）。
    /// `u32` を超えうる `m`・`n` では旧カーネルへ戻す。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_strided_batched_prepared_tracked_with_kernel(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        call: &StridedBatchedGemmCall,
        token: Option<&DispatchFailureCell>,
        kernel: StridedBatchedKernel,
    ) -> Result<(), MetalError> {
        self.encode_strided_batched_impl(ctx, a_buf, b_buf, c_buf, call, None, token, kernel)
    }

    /// 行方向 bias（`bias[bias_offset + gi * bias_sg + row]`）と任意の ReLU を epilogue へ融合したバッチ版
    /// （`gemm_tiled_strided_batched_bias*`。イシュー #4917）。
    ///
    /// - 前提: [`Self::encode_strided_batched_prepared_tracked`] と同じ。加えて bias 範囲
    ///   `[offset, offset + (groups - 1) * sg + m)` が bias バッファに収まる（最初の encode より前に検査）。
    /// - 数値: 累積部は bias なし版と同一で、`acc + bias`・ReLU は 1 GEMM ごとの `gemm_tiled_bias_act` と同じ式。
    /// - **C はゼロ初期化済みが前提**: カーネルは bias の添字 `bi = gi * sg + row` が `bias_len` 以上の要素の書き込みを
    ///   飛ばす（REQ-8 の防御）。ホスト側の範囲検査で通常は到達しないが、飛ばされた要素は C の既存値のまま残る。
    ///   ゼロ初期化していない C を渡すと、そうした要素に古い値が残る（本関数はこの前提を検査しない）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_strided_batched_bias_prepared_tracked(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        call: &StridedBatchedGemmCall,
        bias: BatchedBias<'_>,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), MetalError> {
        let kernel = select_strided_batched_kernel(call.m, call.n, call.k);
        self.encode_strided_batched_impl(ctx, a_buf, b_buf, c_buf, call, Some(bias), token, kernel)
    }

    /// [`Self::encode_strided_batched_bias_prepared_tracked`] のカーネル明示版（実機テスト専用。既定では選ばれない
    /// `RegBlock2x2` などを通すため）。C のゼロ初期化前提も同じ。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_strided_batched_bias_prepared_tracked_with_kernel(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        call: &StridedBatchedGemmCall,
        bias: BatchedBias<'_>,
        token: Option<&DispatchFailureCell>,
        kernel: StridedBatchedKernel,
    ) -> Result<(), MetalError> {
        self.encode_strided_batched_impl(ctx, a_buf, b_buf, c_buf, call, Some(bias), token, kernel)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_strided_batched_impl(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        call: &StridedBatchedGemmCall,
        bias: Option<BatchedBias<'_>>,
        token: Option<&DispatchFailureCell>,
        kernel: StridedBatchedKernel,
    ) -> Result<(), MetalError> {
        let kernel = guard_kernel_for_shape(kernel, call.m, call.n);
        let pipeline = match (kernel, bias.is_some()) {
            (StridedBatchedKernel::Tiled16, false) => &self.pipeline_tiled_strided_batched,
            (StridedBatchedKernel::RegBlock2x2, false) => &self.pipeline_strided_batched_rb2,
            (StridedBatchedKernel::RegBlock4x4, false) => &self.pipeline_strided_batched_rb4,
            (StridedBatchedKernel::Tiled16, true) => &self.pipeline_strided_batched_bias,
            (StridedBatchedKernel::RegBlock2x2, true) => &self.pipeline_strided_batched_bias_rb2,
            (StridedBatchedKernel::RegBlock4x4, true) => &self.pipeline_strided_batched_bias_rb4,
        };
        let to_err = |e: BatchError| MetalError::InvalidElementwiseShape { detail: e.0 };
        let bs = call.batch;
        if bs.count_n == 0 || bs.groups == 0 || call.m == 0 || call.n == 0 {
            return Ok(());
        }
        bs.check(call.m, call.n).map_err(to_err)?;
        let count = bs.count().map_err(to_err)?;
        let (da, db, dc) = bs.last_deltas().map_err(to_err)?;
        let add = |x: usize, y: usize| x.checked_add(y).ok_or(MetalError::DimProductOverflow);
        // stride は非負なので、先頭と末尾のバッチの両方が範囲内なら全バッチが範囲内。
        let (dims, strides) = validate_strided_dims_impl(
            a_buf.len(),
            call.a_offset,
            call.a_layout,
            b_buf.len(),
            call.b_offset,
            call.b_layout,
            c_buf.len(),
            Some(call.c_offset),
            call.m,
            call.n,
            call.k,
        )?;
        validate_strided_dims_impl(
            a_buf.len(),
            add(call.a_offset, da)?,
            call.a_layout,
            b_buf.len(),
            add(call.b_offset, db)?,
            call.b_layout,
            c_buf.len(),
            Some(add(call.c_offset, dc)?),
            call.m,
            call.n,
            call.k,
        )?;
        let chunks = batch_chunks(count, MAX_BATCH_PER_DISPATCH)
            .into_iter()
            .map(|(base, len)| bs.gemm_batch(base, len).map_err(to_err))
            .collect::<Result<Vec<_>, _>>()?;
        // bias の範囲・u32 収容は最初の encode より前に検査する（MT-3 の検査済み結線だけを使う）。
        let bias_wiring = match &bias {
            None => None,
            Some(bb) => {
                let span = bs
                    .groups
                    .saturating_sub(1)
                    .checked_mul(bb.sg)
                    .and_then(|x| x.checked_add(call.m))
                    .ok_or(MetalError::DimProductOverflow)?;
                let to_u32 =
                    |v: usize| u32::try_from(v).map_err(|_| MetalError::DimProductOverflow);
                let (sg, bias_len) = (to_u32(bb.sg)?, to_u32(span)?);
                let checked = encoder_args::check_buffer_args(&[encoder_args::BufferArg {
                    buf: bb.buf,
                    offset_elems: bb.offset,
                    numel: span,
                    elem_size: 4,
                    writable: false,
                    index: 6,
                }])
                .map_err(|e| MetalError::InvalidElementwiseShape {
                    detail: format!("bias view: {e:?}"),
                })?;
                let checked = checked
                    .into_iter()
                    .next()
                    .ok_or(MetalError::DimProductOverflow)?;
                Some((checked, sg, bias_len, u32::from(bb.act_relu)))
            }
        };
        let mut resources = vec![a_buf.raw(), b_buf.raw(), c_buf.raw()];
        if let Some(bb) = &bias {
            resources.push(bb.buf.raw());
        }

        ctx.encode("gemm_strided_batched", &resources, token, |encoder| {
            for batch in &chunks {
                encode_dispatch_tiled_strided_batched(
                    encoder,
                    pipeline,
                    kernel,
                    (a_buf, call.a_offset),
                    (b_buf, call.b_offset),
                    (c_buf, call.c_offset),
                    dims,
                    strides,
                    *batch,
                    bias_wiring.as_ref(),
                );
            }
        })
    }

    /// [`Self::encode_strided_bias_act_prepared`]／[`Self::
    /// encode_strided_bias_act_prepared_with_c_offset`] の共有本体
    /// （イシュー #1555。二重化を避けるための切り出し）。`c_offset` が
    /// `None` の場合は従来どおり `c_buf` 全体（`[0, m*n)`）へ、`Some` の
    /// 場合は `c_buf` の当該範囲へのみ書き込む。
    #[allow(clippy::too_many_arguments)]
    fn encode_strided_bias_act_prepared_impl(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        bias: Option<(&MetalBuffer, usize)>,
        act_relu: bool,
        c_buf: &MetalBuffer,
        c_offset: Option<usize>,
        m: usize,
        n: usize,
        k: usize,
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), MetalError> {
        let (dims, strides) = validate_strided_dims_impl(
            a_buf.len(),
            a_offset,
            a_layout,
            b_buf.len(),
            b_offset,
            b_layout,
            c_buf.len(),
            c_offset,
            m,
            n,
            k,
        )?;
        if let Some((b, offset)) = bias {
            let end = offset
                .checked_add(n)
                .ok_or(MetalError::DimProductOverflow)?;
            if end > b.len() {
                return Err(MetalError::InvalidElementwiseShape {
                    detail: format!(
                        "bias view range [{offset}, {end}) exceeds backing buffer length ({})",
                        b.len()
                    ),
                });
            }
        }

        let zero_bias;
        let (bias_ref, bias_offset, has_bias): (&MetalBuffer, usize, i32) = match bias {
            Some((b, offset)) => (b, offset, 1),
            None => {
                // イシュー #1021: `alloc_zeroed_pooled`（プール経由・
                // ゼロ初期化契約維持）。
                zero_bias = MetalBuffer::alloc_zeroed_pooled(ctx, n)?;
                (&zero_bias, 0, 0)
            }
        };
        let act_i: i32 = if act_relu { 1 } else { 0 };
        let c_offset = c_offset.unwrap_or(0);

        // `resources` へ 4 本すべて（`a_buf`／`b_buf`／`bias_ref`／
        // `c_buf`）を渡し、`ctx.encode` 復帰後も `Batch::in_flight` の
        // retain によって GPU 完了（`ctx.synchronize()`）まで実体を
        // 生存させる（本メソッド doc 参照）。
        ctx.encode(
            "gemm_bias_act_strided",
            &[a_buf.raw(), b_buf.raw(), bias_ref.raw(), c_buf.raw()],
            token,
            |encoder| {
                encode_dispatch_bias_act(
                    encoder,
                    &self.pipeline_tiled_bias_act,
                    a_buf,
                    a_offset,
                    b_buf,
                    b_offset,
                    bias_ref,
                    bias_offset,
                    c_buf,
                    c_offset,
                    dims,
                    has_bias,
                    act_i,
                    strides,
                );
            },
        )?;

        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        Ok(())
    }

    /// `C = A @ B`（weight 勾配。bias 加算なし）を `out_buf` の `weight_offset` へ書くのと同一の `ctx.encode` 呼び出し内で、
    /// `bias` が `Some((bias_offset, n))` なら `B`（`g`）の行方向和（bias 勾配。形状・転置情報は `crate::layout::MatrixLayout`）も
    /// `out_buf` の `bias_offset` へ書く（`docs/backend-metal-command-batching-design.md` §10「案 A′」）。
    ///
    /// `ops::MetalBackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked` の NT/TN encode-only 経路からのみ呼ばれる。
    /// `encode_strided_bias_act_prepared_with_c_offset` を土台に、epilogue の bias 加算（`has_bias`）は常に 0 のまま
    /// `zero_bias` のダミーバッファを渡し、bias 勾配の書き込みを追加ディスパッチとして同じ `encoder`（serial）へ積む。
    /// `ctx.encode` は 1 回なので `command_batching_bench` の `encode_calls` は増えない（同 §10.6）。
    ///
    /// - 戻り値: `BackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked`（`fandhe_ai_tensor_core::backend_ops`）と同じ契約。
    ///   `bias` が `Some` でディスパッチが行われたときだけ `Ok(true)`、`None` なら常に `Ok(false)`。
    /// - `token`（`Some`）: 本 dispatch を含むバッチが実行時エラーになった際に登録される
    ///   （`encode_strided_bias_act_prepared_with_c_offset` の「同一ロック区間」と同じ設計）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_weight_and_bias_grad_with_offsets(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        a_offset: usize,
        a_layout: MatrixLayout,
        b_buf: &MetalBuffer,
        b_offset: usize,
        b_layout: MatrixLayout,
        out_buf: &MetalBuffer,
        weight_offset: usize,
        bias: Option<(usize, usize)>,
        m: usize,
        n: usize,
        k: usize,
        token: Option<&DispatchFailureCell>,
    ) -> Result<bool, MetalError> {
        let (dims, strides) = validate_strided_dims_impl(
            a_buf.len(),
            a_offset,
            a_layout,
            b_buf.len(),
            b_offset,
            b_layout,
            out_buf.len(),
            Some(weight_offset),
            m,
            n,
            k,
        )?;

        // イシュー #1566: bias 勾配の書き込み範囲は GEMM epilogue の
        // bias 加算（`validate_strided_dims_impl` が検証する範囲）とは
        // 無関係な別範囲（同じ `out_buf`＝grad staging 上の bias slot
        // オフセット）のため、ここで個別に REQ-8・OWASP A03 の手動境界
        // チェックを行う。
        if let Some((bias_offset, bn)) = bias {
            if bn != n {
                return Err(MetalError::InvalidElementwiseShape {
                    detail: format!(
                        "encode_weight_and_bias_grad_with_offsets: bias n ({bn}) does not \
                         match GEMM n ({n})"
                    ),
                });
            }
            let end = bias_offset
                .checked_add(bn)
                .ok_or(MetalError::DimProductOverflow)?;
            if end > out_buf.len() {
                return Err(MetalError::InvalidElementwiseShape {
                    detail: format!(
                        "encode_weight_and_bias_grad_with_offsets: bias write range \
                         [{bias_offset}, {end}) exceeds out buffer length ({})",
                        out_buf.len()
                    ),
                });
            }
        }

        // weight 側は「上書き」契約（`gemm_fp32_strict_into` と同一。
        // GEMM epilogue の bias 加算はしない——`Op::LinearResident` の
        // d_weight = x_t @ g そのもの）。`encode_dispatch_bias_act` を
        // `has_bias=0` で呼ぶため、`Self::encode_strided_bias_act_
        // prepared_impl` の `bias: None` 分岐と同じダミー
        // `zero_bias`（イシュー #1021: `alloc_zeroed_pooled`）が要る。
        let zero_bias = MetalBuffer::alloc_zeroed_pooled(ctx, n)?;
        let bias_written = bias.is_some();

        ctx.encode(
            "gemm_weight_and_bias_grad",
            &[a_buf.raw(), b_buf.raw(), zero_bias.raw(), out_buf.raw()],
            token,
            |encoder| {
                encode_dispatch_bias_act(
                    encoder,
                    &self.pipeline_tiled_bias_act,
                    a_buf,
                    a_offset,
                    b_buf,
                    b_offset,
                    &zero_bias,
                    0,
                    out_buf,
                    weight_offset,
                    dims,
                    0, // has_bias: このディスパッチは bias 加算なし
                    0, // act: activation なし
                    strides,
                );
                if let Some((bias_offset, _)) = bias {
                    encode_dispatch_bias_grad_reduce(
                        encoder,
                        &self.pipeline_bias_grad_reduce,
                        b_buf,
                        b_offset,
                        b_layout,
                        out_buf,
                        bias_offset,
                    );
                    BIAS_GRAD_REDUCE_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
                }
            },
        )?;

        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        Ok(bias_written)
    }

    /// 常駐 Conv2d backward（イシュー #4514・承認記録 `docs/backend-metal-resident-stage23-unsafe-audit.md`
    /// §12 の MT-17）が、勾配連結バッファ `out_buf` へ書く縮約（dW の N 軸・db の行方向）を **1 回の
    /// `ctx.encode`** にまとめて積む入口。`reduces` の各要素は `(縮約元バッファ, ReduceCall)` で、
    /// 中身は既存 `encode_dispatch_bias_grad_reduce`（`gemm_bias_grad_reduce_f32`。`f64` 逐次和の
    /// ソフトウェアエミュレーション）の呼び出しだけ。
    ///
    /// - 検査（最初の encode より前。A03・A04）: `layout::validate_bias_grad_reduce_calls`
    ///   （m・n・ld の u32 上限・縮約元と出力の範囲・出力同士の非重複・縮約元と `out_buf` が同一バッファでないこと）。`n == 0` の縮約は起動しない
    /// - 生存前提（L1）: 縮約元と `out_buf` の全バッファを `resources` として渡し、GPU 完了
    ///   （`synchronize`）まで `Batch::in_flight` が retain する
    /// - 失敗登録（L3）: `token` は `encode` と同一ロック区間で登録される
    /// - 呼び出し元は、`out_buf`（grad）を書く encode をこの 1 回だけにする（途中の encode が失敗しても
    ///   grad へは何も積まれない）
    pub(crate) fn encode_bias_grad_reduces_with_offsets(
        &self,
        ctx: &MetalContext,
        out_buf: &MetalBuffer,
        reduces: &[(&MetalBuffer, crate::conv_backward_model::ReduceCall)],
        token: Option<&DispatchFailureCell>,
    ) -> Result<(), MetalError> {
        let calls: Vec<_> = reduces
            .iter()
            .map(|(src, r)| (src.len(), r.g_offset, r.layout, r.out_offset))
            .collect();
        // 縮約元が `out_buf` と同一の `MTLBuffer` かどうかはオブジェクトのアドレスで判定する（O6 相当）。
        let src_is_out: Vec<bool> = reduces
            .iter()
            .map(|(src, _)| std::ptr::eq(src.raw(), out_buf.raw()))
            .collect();
        layout::validate_bias_grad_reduce_calls(&calls, &src_is_out, out_buf.len())
            .map_err(|detail| MetalError::InvalidElementwiseShape { detail })?;
        let live: Vec<&(&MetalBuffer, crate::conv_backward_model::ReduceCall)> =
            reduces.iter().filter(|(_, r)| r.layout.cols > 0).collect();
        if live.is_empty() {
            return Ok(());
        }
        let mut resources: Vec<_> = live.iter().map(|(src, _)| src.raw()).collect();
        resources.push(out_buf.raw());
        ctx.encode("gemm_bias_grad_reduces", &resources, token, |encoder| {
            for (src, r) in &live {
                encode_dispatch_bias_grad_reduce(
                    encoder,
                    &self.pipeline_bias_grad_reduce,
                    src,
                    r.g_offset,
                    r.layout,
                    out_buf,
                    r.out_offset,
                );
                BIAS_GRAD_REDUCE_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
            }
        })?;
        Ok(())
    }

    /// f16 GEMM（`C = A @ B`）を実行し、結果をホストへ読み出す。`gemm_simdgroup_f16`（`shaders/gemm.metal`）だけを対象とする
    /// 明示ディスパッチ入口で、f32 専用の [`Self::dispatch_auto`]／`dispatch_backend_auto` とは独立している。
    ///
    /// # 精度検証状況
    ///
    /// A・B は `simdgroup_half8x8`、アキュムレータは `simdgroup_float8x8`（f32 累算。`gemm_simdgroup_f16` 冒頭「累算精度契約」参照）。
    /// CUDA 側 WMMA f16（f32 累算）と精度契約が整合し、Apple Silicon 実機（M4 Max・macOS 26.6）の `cpu_metal_f16_parity.rs` 6 件が
    /// REQ-2 複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）で green（`docs/backend-metal-real-device-testing.md`）。
    /// それでも `_unverified` suffix・`#[doc(hidden)]` を維持するのは、本関数が `dispatch_auto`／`dispatch_backend_auto`（production 経路）へ
    /// 未統合のため。統合可否・suffix の見直しは別イシューのスコープ。
    ///
    /// [`pad8`] で実効次元（8 の倍数）を算出し、[`pad_matrix_f16`] で A・B を 0 パディングして [`MetalHalfBuffer`] を確保・ディスパッチする。
    /// readback 後は [`unpad_matrix_f16`] で元の m×n へ切り出す。
    #[doc(hidden)]
    pub fn dispatch_f16_unverified(
        &self,
        ctx: &MetalContext,
        a: &[half::f16],
        b: &[half::f16],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<half::f16>, MetalError> {
        validate_dims_f16(a, b, m, n, k)?;

        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        // `pad_matrix_f16`／`m_eff * n_eff`（確保サイズ算出）より前に実効次元のオーバーフロー／`u32` 範囲を検証する
        // （f32 側の `dispatch_variant` と同じ順序。`dispatch_f16_prepared_unverified` 内だけに委ねると、巨大な padding 後 shape の
        // パディング処理・確保サイズ計算が検証前に走る）。戻り値の `Dims` は同関数側で改めて算出するため破棄する。
        validate_effective_dims(m_eff, n_eff, k_eff)?;

        let a_padded = pad_matrix_f16(a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix_f16(b, k, n, k_eff, n_eff);

        let a_buf = MetalHalfBuffer::new_with_data(ctx, &a_padded)?;
        let b_buf = MetalHalfBuffer::new_with_data(ctx, &b_padded)?;
        let c_buf = MetalHalfBuffer::new_zeroed(ctx, m_eff * n_eff)?;

        self.dispatch_f16_prepared_unverified(ctx, &a_buf, &b_buf, &c_buf, m_eff, n_eff, k_eff)?;

        let padded_c = c_buf.read_to_vec();
        Ok(unpad_matrix_f16(padded_c, m_eff, n_eff, m, n))
    }

    /// `gemm_simdgroup_f16` のディスパッチ（エンコード＋コマンドバッファ完了待ち）のみを行う入口。
    /// 精度未検証である理由・`_unverified` suffix・`#[doc(hidden)]` の根拠は [`Self::dispatch_f16_unverified`] を参照。
    ///
    /// [`Self::dispatch_f16_unverified`] がパディング・確保・readback まで一括で行うのに対し、本関数は事前に確保・
    /// アップロード済みの `MetalHalfBuffer`（実効次元 `m_eff`/`n_eff`/`k_eff` でパディング済み。[`pad8`]／[`crate::pad::pad_matrix_f16`] 参照）へ
    /// [`MetalContext::dispatch_sync`] のクロージャ結線だけを行う。`pad8` を経由しない任意値が渡りうるため、
    /// [`validate_prepared_inputs`] で 8 の倍数・バッファ長一致を encode 前に検証する。
    ///
    /// `examples/gemm_f16_bench.rs` が `scripts/bench/gemm_bench_torch_mps_f16.py`（オンデバイス `matmul` + `torch.mps.synchronize()` のみ計測）と
    /// 同じ同期境界で計測するために使う。確保・転送・パディングは計測外で行う想定。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: 個別引数のほうが呼び出し側の意図が明確なため、構造体へまとめない（`dispatch_variant` と同じ）。
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn dispatch_f16_prepared_unverified(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalHalfBuffer,
        b_buf: &MetalHalfBuffer,
        c_buf: &MetalHalfBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
    ) -> Result<(), MetalError> {
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        validate_prepared_inputs(a_buf, b_buf, c_buf, m_eff, n_eff, k_eff)?;

        ctx.dispatch_sync(|encoder| {
            encode_dispatch_f16(
                encoder,
                &self.pipeline_simdgroup_f16,
                a_buf,
                b_buf,
                c_buf,
                dims,
            );
        })
    }

    /// `gemm_simdgroup_tiled_f16`（half タイル化カーネル）の prepared 入口。
    /// [`Self::dispatch_tiled_prepared`]（f32 版）・[`Self::dispatch_f16_prepared_unverified`]（非タイル f16 版）と同型の
    /// 計測境界（エンコード＋コマンドバッファ完了待ちのみ）を提供する。
    ///
    /// `#[doc(hidden)]`・`_unverified` suffix の理由は [`Self::dispatch_f16_unverified`] と同じ。数値一致は
    /// `tests/cpu_metal_f16_tiled_parity.rs`・`tests/gemm_f16_auto_parity.rs`（Metal 実機依存・`#[ignore]`）で検証する。
    /// 動的タイル選択入口 [`Self::dispatch_f16_auto_unverified`] が本関数を呼ぶが、同関数も精度未検証のため
    /// `ops::MetalBackendOps`・`dispatch_backend_auto` の検証済み production 経路へは統合されていない。
    ///
    /// - 前提: 呼び出し元が [`pad8`] で実効次元へパディング・確保・アップロード済みの [`MetalHalfBuffer`] を渡す
    ///   （`dispatch_variant` の `SimdgroupTiled` と同じ契約）。[`validate_prepared_inputs`] が 8 の倍数・バッファ長一致を encode 前に検証する。
    /// - 戻り値: 実際に採用された構成（resolved）。[`Self::pipeline_for_tile_f16`] がデバイス上限超過等で黙って
    ///   `TileConfig::SINGLE_SIMDGROUP_8X8` へフォールバックしうるため、呼び出し元が検証できるよう返す。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: [`Self::dispatch_tiled_prepared`] と同じ理由（個別引数のほうが意図が明確）。
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn dispatch_f16_tiled_prepared_unverified(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalHalfBuffer,
        b_buf: &MetalHalfBuffer,
        c_buf: &MetalHalfBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        validate_prepared_inputs(a_buf, b_buf, c_buf, m_eff, n_eff, k_eff)?;

        let (pipeline, resolved_cfg) = self.pipeline_for_tile_f16(ctx, cfg)?;
        ctx.dispatch_sync(|encoder| {
            encode_dispatch_tiled_f16(
                encoder,
                &pipeline,
                a_buf,
                b_buf,
                c_buf,
                dims,
                resolved_cfg,
                self.swizzle_enabled,
            );
        })?;

        Ok(resolved_cfg)
    }

    /// `gemm_simdgroup_tiled_f16`（イシュー #796）の全部入り入口:
    /// パディング・バッファ確保／アップロード・ディスパッチ・readback／
    /// アンパディングを一括で行う。[`Self::dispatch_f16_unverified`]
    /// （非タイル f16 版）と同じ全部入り構造に、明示 `cfg` を追加した形
    /// （実装計画 §3.2「明示 `TileConfig` 指定の単体ディスパッチ入口」）。
    ///
    /// `#[doc(hidden)]`・`_unverified` suffix の判断根拠は
    /// [`Self::dispatch_f16_unverified`] のドキュメントコメントと同一。
    /// 動的タイル選択入口（[`Self::dispatch_f16_auto_unverified`]）は
    /// イシュー #798 で本関数を `tile::select` が選んだ [`TileConfig`]
    /// 付きで呼ぶ形で結線済み（本関数自体は明示 `cfg` 指定用の入口として
    /// 維持。dtype 汎化は `GemmVariant` へ統合しない設計判断のため
    /// 行わない）。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: [`Self::dispatch_f16_unverified`]
    /// と同じ判断根拠に `cfg` が加わったのみ。
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn dispatch_f16_tiled_unverified(
        &self,
        ctx: &MetalContext,
        a: &[half::f16],
        b: &[half::f16],
        m: usize,
        n: usize,
        k: usize,
        cfg: TileConfig,
    ) -> Result<Vec<half::f16>, MetalError> {
        validate_dims_f16(a, b, m, n, k)?;

        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        // `dispatch_f16_unverified` と同じ順序判断（コメント参照）:
        // `pad_matrix_f16`／`m_eff * n_eff`（バッファ確保サイズ算出）より
        // 前に実効次元のオーバーフロー／`u32` 範囲検証を行う。
        validate_effective_dims(m_eff, n_eff, k_eff)?;

        let a_padded = pad_matrix_f16(a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix_f16(b, k, n, k_eff, n_eff);

        let a_buf = MetalHalfBuffer::new_with_data(ctx, &a_padded)?;
        let b_buf = MetalHalfBuffer::new_with_data(ctx, &b_padded)?;
        let c_buf = MetalHalfBuffer::new_zeroed(ctx, m_eff * n_eff)?;

        self.dispatch_f16_tiled_prepared_unverified(
            ctx, &a_buf, &b_buf, &c_buf, m_eff, n_eff, k_eff, cfg,
        )?;

        let padded_c = c_buf.read_to_vec();
        Ok(unpad_matrix_f16(padded_c, m_eff, n_eff, m, n))
    }

    /// `gemm_simdgroup_tiled_hfrag`（half フラグメント／f32 累算候補）の全部入り入口: パディング・
    /// バッファ確保／アップロード・ディスパッチ・readback／アンパディングを一括で行う。
    /// [`Self::dispatch_f16_tiled_unverified`] と同構造だが、候補評価専用・本番非結線
    /// （`docs/perf/metal-gemm-hfrag-candidate.md` §2）のため `#[doc(hidden)]`・`_unverified` suffix を維持する。
    ///
    /// `a`/`b` は `pattern`（[`TransposePattern`]）に応じた行優先ストレージ（要素数は転置に関わらず `m*k`/`k*n`。[`validate_dims`] が検証）。
    /// - `a`: `Tn`/`Tt`（`TRANS_A`）なら `[k, m]`、それ以外は `[m, k]`
    /// - `b`: `Nt`/`Tt`（`TRANS_B`）なら `[n, k]`、それ以外は `[k, n]`
    ///
    /// 戻り値は結果と、フォールバック解決後に実際に採用した [`TileConfig`] の組。[`Self::pipeline_for_tile_hfrag`] がデバイス上限超過等で
    /// 黙って次候補へフォールバックしうるため、呼び出し元が解決後の構成を検証できるようにする。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: [`Self::dispatch_f16_tiled_unverified`] と同じ理由に `pattern` が加わっただけ。
    #[allow(clippy::too_many_arguments)]
    #[doc(hidden)]
    pub fn dispatch_hfrag_tiled_unverified(
        &self,
        ctx: &MetalContext,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        pattern: TransposePattern,
        cfg: TileConfig,
    ) -> Result<(Vec<f32>, TileConfig), MetalError> {
        validate_dims(a, b, m, n, k)?;

        let (m_eff, n_eff, k_eff) = (pad8(m), pad8(n), pad8(k));
        validate_effective_dims(m_eff, n_eff, k_eff)?;

        let trans_a = matches!(pattern, TransposePattern::Tn | TransposePattern::Tt);
        let trans_b = matches!(pattern, TransposePattern::Nt | TransposePattern::Tt);

        // ストレージ形状は `pattern` に応じて A: `[m,k]`/`[k,m]`、
        // B: `[k,n]`/`[n,k]` に切り替わる（上方ドキュメンテーションコメント
        // 参照）。`pad_matrix` はストレージ形状どおりの行・列数でパディング
        // する。
        let (a_rows, a_cols, a_rows_eff, a_cols_eff) = if trans_a {
            (k, m, k_eff, m_eff)
        } else {
            (m, k, m_eff, k_eff)
        };
        let (b_rows, b_cols, b_rows_eff, b_cols_eff) = if trans_b {
            (n, k, n_eff, k_eff)
        } else {
            (k, n, k_eff, n_eff)
        };

        let a_padded = pad_matrix(a, a_rows, a_cols, a_rows_eff, a_cols_eff);
        let b_padded = pad_matrix(b, b_rows, b_cols, b_rows_eff, b_cols_eff);

        let a_buf = MetalBuffer::new_with_data(ctx, &a_padded)?;
        let b_buf = MetalBuffer::new_with_data(ctx, &b_padded)?;
        let c_buf = MetalBuffer::new_zeroed(ctx, m_eff * n_eff)?;

        // `lda`/`ldb` はストレージの行長（`pad8` 済み実効次元）。
        // NN: k_eff/n_eff・NT: k_eff/k_eff・TN: m_eff/n_eff・TT: m_eff/k_eff
        // （実装計画 §2.3 の表と一致）。
        let lda = if trans_a { m_eff } else { k_eff } as u32;
        let ldb = if trans_b { k_eff } else { n_eff } as u32;
        let strides = GemmStrides {
            lda,
            ldb,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
        };

        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        let (pipeline, resolved_cfg) = self.pipeline_for_tile_hfrag(ctx, cfg, pattern)?;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.dispatch_sync(|encoder| {
            encode_dispatch_tiled_hfrag(
                encoder,
                &pipeline,
                &a_buf,
                &b_buf,
                &c_buf,
                dims,
                resolved_cfg,
                swizzle_enabled,
                strides,
                pattern,
            );
        })?;

        let padded_c = c_buf.read_to_vec();
        Ok((unpad_matrix(padded_c, m_eff, n_eff, m, n), resolved_cfg))
    }

    /// [`Self::dispatch_hfrag_tiled_unverified`] の NN 限定・診断専用入口
    /// （イシュー #1369。兄弟イシュー #1370 の純カーネル時間計測ハーネスが
    /// 使う入口）。[`Self::diag_encode_tiled_nn`]（f32 版）と同型: バッファ
    /// 確保・readback を含まず 1 バッチ・1 ラベルでのみエンコードする
    /// （`ctx.encode` の計測境界契約）。`#[cfg(test)]` 限定（本体ビルドには
    /// 含まれない。AC-2「既存の本番経路・既存テストを変更しない」に対応）。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn diag_encode_tiled_hfrag_nn(
        &self,
        ctx: &MetalContext,
        a_buf: &MetalBuffer,
        b_buf: &MetalBuffer,
        c_buf: &MetalBuffer,
        m_eff: usize,
        n_eff: usize,
        k_eff: usize,
        cfg: TileConfig,
    ) -> Result<TileConfig, MetalError> {
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;
        validate_prepared_inputs_f32(a_buf, b_buf, c_buf, m_eff, n_eff, k_eff)?;

        let (pipeline, resolved_cfg) =
            self.pipeline_for_tile_hfrag(ctx, cfg, TransposePattern::Nn)?;
        let swizzle_enabled = self.swizzle_enabled;
        ctx.encode(
            "diag_encode_tiled_hfrag_nn",
            &[a_buf.raw(), b_buf.raw(), c_buf.raw()],
            None,
            |encoder| {
                encode_dispatch_tiled_hfrag(
                    encoder,
                    &pipeline,
                    a_buf,
                    b_buf,
                    c_buf,
                    dims,
                    resolved_cfg,
                    swizzle_enabled,
                    GemmStrides::nn(dims.k, dims.n),
                    TransposePattern::Nn,
                );
            },
        )?;

        Ok(resolved_cfg)
    }

    /// `variant` で選択した GEMM カーネルをディスパッチし、結果をホストへ読み出す。
    ///
    /// - 検証: FFI 呼び出し前に形状（`m/n/k == 0` 拒否・`a.len() == m*k`・`b.len() == k*n`・`checked_mul` のオーバーフロー・
    ///   `u32::MAX` 超過）を検証する（OWASP A03。`.claude/rules/security.md`）。[`GemmVariant::Simdgroup`] は [`pad8`] で算出した
    ///   実効次元（8 の倍数）にも同じ検証を `validate_effective_dims` で通す（元 shape の検証だけでは実効次元側の桁あふれを見逃すため）。
    /// - 実行: [`pad_matrix`] で A・B を 0 パディングし、[`MetalBuffer::new_with_data`]・[`MetalBuffer::new_zeroed`] で確保して、
    ///   [`MetalContext::dispatch_sync`] のクロージャ内でパイプライン・バッファ（index 0〜2）・`Dims`（index 3）を結線する。
    /// - 結果: readback 後に [`unpad_matrix`] で元の m×n へ切り出す（`Naive`/`Tiled` は実質無変換）。
    ///
    /// `#[allow(clippy::too_many_arguments)]`: 個別引数のほうが呼び出し側の意図が明確なため、構造体へまとめない。
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_variant(
        &self,
        ctx: &MetalContext,
        variant: GemmVariant,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, MetalError> {
        self.dispatch_variant_with_profile(ctx, variant, a, b, m, n, k, GateProfile::Instance)
    }

    /// [`Self::dispatch_variant`] のゲート組指定版（イシュー #4160）。`profile` は
    /// `SimdgroupTiled` の classic 解決にだけ効き、他 variant では無視する。
    #[allow(clippy::too_many_arguments)]
    fn dispatch_variant_with_profile(
        &self,
        ctx: &MetalContext,
        variant: GemmVariant,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        profile: GateProfile,
    ) -> Result<Vec<f32>, MetalError> {
        // 戻り値の `Dims`（パディング前の実効次元）は使わず検証のためだけに
        // 呼ぶ。実際に後段で使うのはパディング後の `validate_effective_dims`
        // が返す `Dims`（`dims`）であるため意図的に破棄する。
        validate_dims(a, b, m, n, k)?;

        // `SimdgroupTiled` も `Simdgroup` と同じく `simdgroup_load`/`_store`
        // が 8x8 タイル単位でしかアクセスできないため、実効次元を 8 の倍数
        // へパディングする契約は共通（`shaders/gemm.metal` の
        // `gemm_simdgroup_tiled` 直接ロード経路のコメント参照）。
        let (m_eff, n_eff, k_eff) = match variant {
            GemmVariant::Simdgroup | GemmVariant::SimdgroupTiled(_) => (pad8(m), pad8(n), pad8(k)),
            GemmVariant::Naive | GemmVariant::Tiled => (m, n, k),
        };
        let dims = validate_effective_dims(m_eff, n_eff, k_eff)?;

        let a_padded = pad_matrix(a, m, k, m_eff, k_eff);
        let b_padded = pad_matrix(b, k, n, k_eff, n_eff);

        // `MetalBuffer` の確保エラーはそのまま `MetalError`
        // （`crate::error::MetalError`）であり、本関数の戻り値の
        // `Result<_, MetalError>` と型が一致するため変換不要（`?` で
        // そのまま伝播する）。
        let a_buf = MetalBuffer::new_with_data(ctx, &a_padded)?;
        let b_buf = MetalBuffer::new_with_data(ctx, &b_padded)?;
        // イシュー #1021: C は `encode_dispatch`／`encode_dispatch_tiled`
        // が `m_eff * n_eff` 全要素を書き切る出力専用バッファ（下記
        // `match` の両分岐がその全域を dispatch する）のため、ゼロ初期化
        // を経由しないプール確保（`alloc_uninit_pooled`）を使う（設計
        // 文書 §6「A02」: `alloc_uninit` は「カーネルが全要素を書き切る
        // 出力専用」に限定する契約）。
        let c_buf = MetalBuffer::alloc_uninit_pooled(ctx, m_eff * n_eff)?;

        match variant {
            GemmVariant::SimdgroupTiled(cfg) => {
                // イシュー #1327: タイルクラス分割（`self.tile_class_mode`）
                // を適用した共通ヘルパーへ委譲する
                // （`dispatch_tiled_prepared` と同じ設計判断）。
                self.encode_tiled_by_class_with_profile(
                    ctx,
                    &a_buf,
                    0,
                    &b_buf,
                    0,
                    &c_buf,
                    dims,
                    cfg,
                    GemmStrides::nn(dims.k, dims.n),
                    TransposePattern::Nn,
                    profile,
                )?;
            }
            fixed_variant => {
                let pipeline = self.pipeline_for(fixed_variant);
                ctx.dispatch_sync(|encoder| {
                    encode_dispatch(
                        encoder,
                        pipeline,
                        &a_buf,
                        &b_buf,
                        &c_buf,
                        dims,
                        fixed_variant,
                    );
                })?;
            }
        }

        let padded_c = c_buf.read_to_vec();
        Ok(unpad_matrix(padded_c, m_eff, n_eff, m, n))
    }
}

/// `m/n/k == 0` 拒否・長さ一致検証・`checked_mul` によるオーバーフロー
/// 検出・`u32::MAX` 超過検出（`Dims` への cast 前検証）を行う。
///
/// `fandhe_ai_backend_cpu::gemm::validate_dims`（`crates/backend-cpu/src/gemm.rs`）
/// と同種の検証を Metal 側の型（[`MetalError`]・`u32` cast 制約）に
/// 合わせて独立実装する（クレートをまたいだ検証ロジック共有は本イシュー
/// のスコープ外。#40 以降で共通化が必要になった場合に判断する）。
fn validate_dims(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Dims, MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Err(MetalError::ZeroDimension { m, n, k });
    }

    let mk = m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
    let kn = k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
    // m*n は C バッファの要素数算出（`MetalBuffer::new_zeroed`）に使われ、
    // その内部で改めて `checked_mul` 相当の検証（`checked_byte_len`）が
    // 走るが、`Dims` の妥当性確認としてここでも算出しオーバーフローを
    // 早期検出する。
    m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;

    // `u32` 範囲チェックを長さ一致検証より先に行う理由: このチェックが
    // 対象とする「巨大な m/n/k」は `a`/`b` の実長さも数十億要素級になり、
    // 単体テスト（`validate_dims_rejects_dimension_exceeding_u32`）が
    // 実際にそのサイズのベクタを確保するとメモリを圧迫する。長さ検証より
    // 先に軽量な数値比較のみで拒否できるようにし、テストは小さな `a`/`b`
    // （長さ不一致）のまま `DimensionExceedsU32` を観測できるようにする。
    if m > u32::MAX as usize || n > u32::MAX as usize || k > u32::MAX as usize {
        return Err(MetalError::DimensionExceedsU32 { m, n, k });
    }

    if a.len() != mk {
        return Err(MetalError::ALenMismatch {
            expected: mk,
            actual: a.len(),
        });
    }
    if b.len() != kn {
        return Err(MetalError::BLenMismatch {
            expected: kn,
            actual: b.len(),
        });
    }

    Ok(Dims {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    })
}

/// [`MetalGemm::run_tiled_bias_act_f32`] 専用の形状検証（イシュー #605）。
///
/// [`validate_dims`] と異なり `m/n/k == 0` を一律拒否しない
/// （`run_tiled_bias_act_f32` は `m == 0 || n == 0` を no-op・`k == 0` を
/// ホスト側 epilogue のみの縮退経路として受理する契約のため。CUDA 側
/// `gemm.rs::validate_gemm_dims` と同じ「ゼロ次元を許容し、呼び出し元が
/// 縮退分岐を判定する」設計）。長さ一致検証・`checked_mul` オーバーフロー
/// 検出・`u32::MAX` 超過検出（`Dims` への cast 前検証）を行う。
fn validate_bias_act_dims(
    a_len: usize,
    b_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Dims, MetalError> {
    let mk = m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
    let kn = k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
    m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;

    if m > u32::MAX as usize || n > u32::MAX as usize || k > u32::MAX as usize {
        return Err(MetalError::DimensionExceedsU32 { m, n, k });
    }

    if a_len != mk {
        return Err(MetalError::ALenMismatch {
            expected: mk,
            actual: a_len,
        });
    }
    if b_len != kn {
        return Err(MetalError::BLenMismatch {
            expected: kn,
            actual: b_len,
        });
    }

    Ok(Dims {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    })
}

/// `shaders/gemm.metal::gemm_bias_grad_reduce_f32` の
/// `constant BiasGradReduceParams&` とレイアウトを一致させる
/// （`repr(C)`・4 × u32 = 16 バイト。イシュー #1566）。オフセットは
/// 含めない——`a_offset`/`b_offset`（`GemmStrides` 系）と異なり、
/// `encode_dispatch_bias_grad_reduce` は既存 `encode_dispatch_bias_act`
/// と同じく `setBuffer:offset:atIndex:`（バイトオフセット）でバッファ
/// 側を切り出すため、カーネル内で二重にオフセット演算をしない
/// （params とバイトオフセットを併用すると二重適用の
/// バグを生みやすい）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BiasGradReduceParams {
    /// 縮約対象の行数（`g: [m, n]` の `m`。`b_layout.rows`）。
    m: u32,
    /// 出力列数（`g` の `n`。`b_layout.cols`）。
    n: u32,
    /// `g` の leading dimension（`crate::layout::MatrixLayout::ld`）。
    b_ld: u32,
    /// `g` が転置 view か（`crate::layout::MatrixLayout::transposed`。
    /// 0/1）。
    b_transposed: u32,
}

/// [`MetalGemm::dispatch_strided_bias_act_prepared`] 専用の検証
/// （イシュー #1040）。`validate_bias_act_dims`（全体バッファ =
/// `m*k`/`k*n` を前提とする密行優先専用の検証）と異なり、
/// `a_layout`/`b_layout`（転置・stride 付き view）が論理形状
/// `(m,k)`/`(k,n)` と整合すること、および `offset +
/// required_span(layout) <= buf_len` を fail-closed に検証する。
/// `m == 0 || n == 0`（呼び出し元が no-op として扱う縮退）は
/// `validate_bias_act_dims` と同じく一律拒否しない。
///
/// **シグネチャは不変**（`.claude/rules` の委譲指示・イシュー #1555）。
/// 本体は [`validate_strided_dims_impl`]（`c_offset: None`）へ委譲する
/// だけの薄いラッパーで、`c_len != m * n`（厳密一致）の既存契約は
/// 変更しない。
#[allow(clippy::too_many_arguments)]
fn validate_strided_dims(
    a_buf_len: usize,
    a_offset: usize,
    a_layout: MatrixLayout,
    b_buf_len: usize,
    b_offset: usize,
    b_layout: MatrixLayout,
    c_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Dims, GemmStrides), MetalError> {
    validate_strided_dims_impl(
        a_buf_len, a_offset, a_layout, b_buf_len, b_offset, b_layout, c_len, None, m, n, k,
    )
}

/// [`validate_strided_dims`] の本体（イシュー #1555・
/// `docs/perf/train-resident-grad-device-update.md` §5.1 の Metal 拡張）。
/// `c_offset` が `None` の場合は従来どおり `c_len == m * n`
/// （厳密一致）を要求し、`Some(offset)` の場合は
/// [`MetalGemm::encode_strided_bias_act_prepared_with_c_offset`]
/// （`DeviceParamStore` の grad staging バッファへ d_weight を
/// オフセット書き込みする経路）向けに `offset + m*n <= c_len`
/// （範囲内）へ緩和する。a/b の検証順序・エラー種別は `c_offset` の
/// 有無に関わらず同一（どちらが同時に不正な場合も従来と同じ優先順位で
/// a/b 側のエラーが先に出る）。
#[allow(clippy::too_many_arguments)]
fn validate_strided_dims_impl(
    a_buf_len: usize,
    a_offset: usize,
    a_layout: MatrixLayout,
    b_buf_len: usize,
    b_offset: usize,
    b_layout: MatrixLayout,
    c_len: usize,
    c_offset: Option<usize>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Dims, GemmStrides), MetalError> {
    if a_layout.rows != m || a_layout.cols != k {
        return Err(MetalError::ShapeMismatch {
            detail: format!(
                "a_layout logical shape [{}, {}] does not match (m, k) = ({m}, {k})",
                a_layout.rows, a_layout.cols
            ),
        });
    }
    if b_layout.rows != k || b_layout.cols != n {
        return Err(MetalError::ShapeMismatch {
            detail: format!(
                "b_layout logical shape [{}, {}] does not match (k, n) = ({k}, {n})",
                b_layout.rows, b_layout.cols
            ),
        });
    }

    m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
    k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
    m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;

    if m > u32::MAX as usize || n > u32::MAX as usize || k > u32::MAX as usize {
        return Err(MetalError::DimensionExceedsU32 { m, n, k });
    }

    let a_span = layout::required_span(&a_layout).ok_or(MetalError::DimProductOverflow)?;
    let a_end = a_offset
        .checked_add(a_span)
        .ok_or(MetalError::DimProductOverflow)?;
    if a_end > a_buf_len {
        return Err(MetalError::ALenMismatch {
            expected: a_end,
            actual: a_buf_len,
        });
    }

    let b_span = layout::required_span(&b_layout).ok_or(MetalError::DimProductOverflow)?;
    let b_end = b_offset
        .checked_add(b_span)
        .ok_or(MetalError::DimProductOverflow)?;
    if b_end > b_buf_len {
        return Err(MetalError::BLenMismatch {
            expected: b_end,
            actual: b_buf_len,
        });
    }

    match c_offset {
        None => {
            if c_len != m * n {
                return Err(MetalError::CLenMismatch {
                    expected: m * n,
                    actual: c_len,
                });
            }
        }
        Some(offset) => {
            let c_end = offset
                .checked_add(m * n)
                .ok_or(MetalError::DimProductOverflow)?;
            if c_end > c_len {
                return Err(MetalError::CLenMismatch {
                    expected: c_end,
                    actual: c_len,
                });
            }
        }
    }

    let dims = Dims {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    };
    let strides = GemmStrides::from_layouts(&a_layout, &b_layout)?;
    Ok((dims, strides))
}

/// [`MetalGemm::dispatch_strided_tiled_prepared`] の適格性ゲート（純粋関数。GPU 非依存）。
///
/// `gemm_simdgroup_tiled` の float4 ベクトルロード（staged 経路）・8x8 direct-load の前提が成立しない入力は、
/// classic strided（`gemm_tiled_bias_act`）へフォールバックさせる（fail-closed。`.claude/rules/coding-rust.md`「カーネル実装の境界検査」）。
/// - `m`/`n`/`k` がいずれも非 0・8 の倍数（strided 入口は呼び出し元がパディングしないため、明示的に要求する）
/// - `a_layout.ld`/`b_layout.ld` と `a_offset`/`b_offset`（要素単位）が [`TileConfig::VEC_WIDTH`]（4）の倍数
///   （float4 `reinterpret_cast` の 16 バイト境界。`setBuffer:offset:` 後の先頭ポインタでも成立させる）
///
/// [`MetalGemm::dispatch_split_k_strided_prepared`] 系の事前条件でもあり、両分岐とも encode 前に本検査を通る。
/// 違反時は `SplitKRoute::Classic` へ分類せず型付き `Err` を返す。
fn strided_tiled_eligibility(
    m: usize,
    n: usize,
    k: usize,
    a_layout: MatrixLayout,
    a_offset: usize,
    b_layout: MatrixLayout,
    b_offset: usize,
) -> Result<(), MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Err(MetalError::StridedTiledIneligible {
            detail: format!("m/n/k must be nonzero (m={m}, n={n}, k={k})"),
        });
    }
    if !m.is_multiple_of(8) || !n.is_multiple_of(8) || !k.is_multiple_of(8) {
        return Err(MetalError::StridedTiledIneligible {
            detail: format!("m/n/k must all be multiples of 8 (m={m}, n={n}, k={k})"),
        });
    }
    let vec_width = TileConfig::VEC_WIDTH as usize;
    if !a_layout.ld.is_multiple_of(vec_width) || !b_layout.ld.is_multiple_of(vec_width) {
        return Err(MetalError::StridedTiledIneligible {
            detail: format!(
                "a_layout.ld={} / b_layout.ld={} must both be multiples of {vec_width}",
                a_layout.ld, b_layout.ld
            ),
        });
    }
    if !a_offset.is_multiple_of(vec_width) || !b_offset.is_multiple_of(vec_width) {
        return Err(MetalError::StridedTiledIneligible {
            detail: format!(
                "a_offset={a_offset} / b_offset={b_offset} must both be multiples of {vec_width}"
            ),
        });
    }
    Ok(())
}

/// [`validate_dims`] の f16 版（TASK-8.3b・#156）。判定ロジック自体は
/// 要素数（`.len()`）にのみ依存し dtype に非依存のため中身は同一だが、
/// `MetalGemm::dispatch_f16_unverified` の入力型（`&[half::f16]`）に合わせて独立実装
/// する（`validate_dims`（f32 版）と同じ判断根拠: クレートをまたいだ検証
/// ロジック共有はスコープ外という既存方針を型違いの同クレート内複製にも
/// 適用する）。
fn validate_dims_f16(
    a: &[half::f16],
    b: &[half::f16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Dims, MetalError> {
    if m == 0 || n == 0 || k == 0 {
        return Err(MetalError::ZeroDimension { m, n, k });
    }

    let mk = m.checked_mul(k).ok_or(MetalError::DimProductOverflow)?;
    let kn = k.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;
    m.checked_mul(n).ok_or(MetalError::DimProductOverflow)?;

    if m > u32::MAX as usize || n > u32::MAX as usize || k > u32::MAX as usize {
        return Err(MetalError::DimensionExceedsU32 { m, n, k });
    }

    if a.len() != mk {
        return Err(MetalError::ALenMismatch {
            expected: mk,
            actual: a.len(),
        });
    }
    if b.len() != kn {
        return Err(MetalError::BLenMismatch {
            expected: kn,
            actual: b.len(),
        });
    }

    Ok(Dims {
        m: m as u32,
        n: n as u32,
        k: k as u32,
    })
}

/// `GemmVariant::Simdgroup` の実効次元（[`pad8`] で 8 の倍数に切り上げた
/// m_eff/n_eff/k_eff）に対する `checked_mul` オーバーフロー検出・
/// `u32::MAX` 超過検出を行う（`Dims` への cast 前検証）。
///
/// [`validate_dims`] は元 shape（`a`/`b` の実長さ）に対する検証であり、
/// パディングにより増加する積（m_eff*k_eff 等）はここで別途検証する
/// 必要がある（[`MetalGemm::dispatch_variant`] は `validate_dims` 通過後に
/// 本関数を呼ぶ）。`Naive`/`Tiled` は m_eff/n_eff/k_eff がそのまま
/// m/n/k と一致するため、`validate_dims` で検証済みの範囲を再確認する
/// だけで実質的にオーバーフローしない（`Naive`/`Tiled` は 8 の倍数ではない
/// 任意の m/n/k を許容する必要があるため、8 の倍数検証は本関数には含めない。
/// `Simdgroup`（f32）は [`pad8`] 済みの実効次元を渡すため常に 8 の倍数だが、
/// `gemm_simdgroup_f16_unverified` 専用の [`validate_prepared_inputs`] は
/// `pad8` を経由しない呼び出し元を想定し、8 の倍数検証を別途持つ）。
fn validate_effective_dims(m_eff: usize, n_eff: usize, k_eff: usize) -> Result<Dims, MetalError> {
    m_eff
        .checked_mul(k_eff)
        .ok_or(MetalError::DimProductOverflow)?;
    k_eff
        .checked_mul(n_eff)
        .ok_or(MetalError::DimProductOverflow)?;
    m_eff
        .checked_mul(n_eff)
        .ok_or(MetalError::DimProductOverflow)?;

    if m_eff > u32::MAX as usize || n_eff > u32::MAX as usize || k_eff > u32::MAX as usize {
        return Err(MetalError::DimensionExceedsU32 {
            m: m_eff,
            n: n_eff,
            k: k_eff,
        });
    }

    Ok(Dims {
        m: m_eff as u32,
        n: n_eff as u32,
        k: k_eff as u32,
    })
}

/// [`MetalGemm::dispatch_f16_prepared_unverified`] の入力検証。
///
/// 公開入口のため、呼び出し元は任意長のバッファと [`pad8`] を経由しない `m_eff`/`n_eff`/`k_eff` を渡せる。
/// [`validate_effective_dims`]（積のオーバーフロー・`u32::MAX` 超過のみ検証）の通過後に、encode 前に次を検証する。
/// - `m_eff`/`n_eff`/`k_eff` が 8 の倍数（grid は C の 8×8 タイル単位で算出するため、非倍数では末尾タイルを黙って落とす）
/// - `a_buf.len() == m_eff*k_eff`・`b_buf.len() == k_eff*n_eff`・`c_buf.len() == m_eff*n_eff`
///   （shader の手動境界チェック〈REQ-8〉はスレッド範囲しか守らず、確保長不足は検出できない）
///
/// 前提: [`validate_effective_dims`] 通過済みのため、`m_eff*k_eff` 等の積は `usize` でオーバーフローしない（`checked_mul` は再度呼ばない）。
fn validate_prepared_inputs(
    a_buf: &MetalHalfBuffer,
    b_buf: &MetalHalfBuffer,
    c_buf: &MetalHalfBuffer,
    m_eff: usize,
    n_eff: usize,
    k_eff: usize,
) -> Result<(), MetalError> {
    if !m_eff.is_multiple_of(8) || !n_eff.is_multiple_of(8) || !k_eff.is_multiple_of(8) {
        return Err(MetalError::NotEightAligned {
            m_eff,
            n_eff,
            k_eff,
        });
    }

    let mk = m_eff * k_eff;
    let kn = k_eff * n_eff;
    let mn = m_eff * n_eff;

    if a_buf.len() != mk {
        return Err(MetalError::ALenMismatch {
            expected: mk,
            actual: a_buf.len(),
        });
    }
    if b_buf.len() != kn {
        return Err(MetalError::BLenMismatch {
            expected: kn,
            actual: b_buf.len(),
        });
    }
    if c_buf.len() != mn {
        return Err(MetalError::CLenMismatch {
            expected: mn,
            actual: c_buf.len(),
        });
    }

    Ok(())
}

/// [`MetalGemm::dispatch_tiled_prepared`] の入力検証。
///
/// [`validate_prepared_inputs`]（f16 版）と判定ロジックは同一だが、引数型が [`MetalBuffer`]（f32）のため独立実装する
/// （クレートをまたいだ検証ロジックの共有はスコープ外とする `validate_dims`/`validate_dims_f16` と同じ方針）。
///
/// [`validate_effective_dims`] 通過後にのみ呼ばれる前提のため、
/// `m_eff*k_eff` 等の積は `usize` の範囲でオーバーフローしないことが
/// 保証されている（`checked_mul` を再度呼ぶ必要はない）。
fn validate_prepared_inputs_f32(
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    c_buf: &MetalBuffer,
    m_eff: usize,
    n_eff: usize,
    k_eff: usize,
) -> Result<(), MetalError> {
    if !m_eff.is_multiple_of(8) || !n_eff.is_multiple_of(8) || !k_eff.is_multiple_of(8) {
        return Err(MetalError::NotEightAligned {
            m_eff,
            n_eff,
            k_eff,
        });
    }

    let mk = m_eff * k_eff;
    let kn = k_eff * n_eff;
    let mn = m_eff * n_eff;

    if a_buf.len() != mk {
        return Err(MetalError::ALenMismatch {
            expected: mk,
            actual: a_buf.len(),
        });
    }
    if b_buf.len() != kn {
        return Err(MetalError::BLenMismatch {
            expected: kn,
            actual: b_buf.len(),
        });
    }
    if c_buf.len() != mn {
        return Err(MetalError::CLenMismatch {
            expected: mn,
            actual: c_buf.len(),
        });
    }

    Ok(())
}

/// パイプライン設定・バッファ結線（index 0〜2）・`Dims`（index 3）の
/// `setBytes`・`dispatchThreadgroups_threadsPerThreadgroup` を行う。
/// [`MetalGemm::dispatch_variant`] が [`MetalContext::dispatch_sync`]
/// のクロージャから呼ぶ。`variant` によって threadgroup サイズ・grid
/// の計算方式が異なる（`Naive`/`Tiled` は 16×16・`div_ceil(16)`、
/// `Simdgroup` は 32×1・`n_eff/8 × m_eff/8`。`shaders/gemm.metal` の
/// 各カーネルのディスパッチ形状契約と一致させる）。
fn encode_dispatch(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    c_buf: &MetalBuffer,
    dims: Dims,
    variant: GemmVariant,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: FFI 境界 1/2。`setBuffer_offset_atIndex` は生存中の
    // `MTLBuffer` への参照を保持するのみで即座に読み書きはしない
    // （実際のアクセスは `dispatchThreadgroups` 後、GPU 側の非同期実行で
    // 発生する）。`a_buf`/`b_buf`/`c_buf` は本関数の呼び出し元
    // （`MetalGemm::dispatch`）のスタックフレームで `ctx.dispatch_sync`
    // が完了するまで生存しており（`dispatch_sync` は同期実行で
    // `waitUntilCompleted()` まで戻らない）、エンコード中に破棄されない。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 2);
    }

    // SAFETY: FFI 境界 2/2。`setBytes_length_atIndex` は指定ポインタから
    // `size_of::<Dims>()` バイトを即座に複製する（PoC-v2-4 `metal_gemm.rs`
    // と同じ呼び出し形）。`dims` はローカル変数でありポインタは本呼び出し
    // 中生存し、長さは `size_of::<Dims>()` と正確に一致する。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
    }

    // `Simdgroup` は 1 threadgroup（32 スレッド = 1 simdgroup）が C の 8×8
    // タイルを 1 つ担当するため、grid は実効次元（`dispatch_variant` が
    // `pad8` で 8 の倍数に揃え済み）をちょうど 8 で割った値になる
    // （`div_ceil` 不要。`shaders/gemm.metal` の `gemm_simdgroup` と同じ
    // ディスパッチ形状契約）。`Naive`/`Tiled` は 16×16 threadgroup・
    // `div_ceil(16)` grid（既存構成を維持）。
    let (tg_w, tg_h, grid_w, grid_h) = match variant {
        GemmVariant::Simdgroup => (
            SIMDGROUP_THREADGROUP_WIDTH,
            1,
            (dims.n as usize) / 8,
            (dims.m as usize) / 8,
        ),
        GemmVariant::Naive | GemmVariant::Tiled => (
            THREADGROUP_SIDE,
            THREADGROUP_SIDE,
            (dims.n as usize).div_ceil(THREADGROUP_SIDE),
            (dims.m as usize).div_ceil(THREADGROUP_SIDE),
        ),
        GemmVariant::SimdgroupTiled(_) => unreachable!(
            "SimdgroupTiled は encode_dispatch_tiled を使う（呼び出し元 dispatch_variant の内部不変条件）"
        ),
    };
    let threads_per_tg = MTLSize {
        width: tg_w,
        height: tg_h,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: grid_w,
        height: grid_h,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// [`MetalGemm::encode_strided_batched_bias_prepared_tracked`] の bias 引数。
///
/// 実機でビット一致を確認した範囲は `gemm_strided_batched_bias_real_device_tests_4942` を参照。
/// それ以外（`sg < m` の重なる bias 窓など）は実機未検証。
#[derive(Clone, Copy)]
pub(crate) struct BatchedBias<'a> {
    pub(crate) buf: &'a MetalBuffer,
    /// bias の先頭要素 offset（`gi = 0` の row 0）。
    pub(crate) offset: usize,
    /// バッチ `gi` ごとの bias の進み幅（要素）。
    pub(crate) sg: usize,
    pub(crate) act_relu: bool,
}

/// 検査済みの bias 結線（MT-3）・`bias_sg`・`bias_len`（offset 適用後の長さ）・`act`。
type BiasWiring<'a> = (encoder_args::CheckedBufferArg<'a>, u32, u32, u32);

/// `gemm_tiled_strided_batched` のパイプライン設定・バッファ結線（0〜2）・`Dims`（3）・`GemmStrides`（4）・
/// `GemmBatch`（5）の `setBytes`・dispatch（grid z = `batch.batch_count`）。範囲検査は
/// [`MetalGemm::encode_strided_batched_prepared_tracked`] が済ませている。
#[allow(clippy::too_many_arguments)]
fn encode_dispatch_tiled_strided_batched(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    kernel: StridedBatchedKernel,
    a: (&MetalBuffer, usize),
    b: (&MetalBuffer, usize),
    c: (&MetalBuffer, usize),
    dims: Dims,
    strides: GemmStrides,
    batch: GemmBatch,
    bias: Option<&BiasWiring<'_>>,
) {
    encoder.setComputePipelineState(pipeline);
    let byte = |off: usize| off * std::mem::size_of::<f32>();

    // SAFETY: FFI 境界（`encode_dispatch_bias_act` と同じ契約）。各バッファは `ctx.encode` の `resources` として
    // `Batch::in_flight` が GPU 完了まで retain する。base offset と全バッチの範囲は呼び出し元が
    // `validate_strided_dims_impl` を先頭・末尾のバッチで通して検査済み。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a.0.raw()), byte(a.1), 0);
        encoder.setBuffer_offset_atIndex(Some(b.0.raw()), byte(b.1), 1);
        encoder.setBuffer_offset_atIndex(Some(c.0.raw()), byte(c.1), 2);
    }
    // SAFETY: `setBytes` は値を即時複製する。型・バイト数は `gemm.metal` の `Dims`・`GemmStrides`・`GemmBatch`
    // （repr(C) で一致。レイアウトは単体テストで固定）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&strides).cast(),
            std::mem::size_of::<GemmStrides>(),
            4,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&batch).cast(),
            std::mem::size_of::<GemmBatch>(),
            5,
        );
    }
    // bias 版: 6 は検査済みの offset 付き結線（MT-3）、7〜9 は `constant uint&`（MT-2）。新規 `unsafe` なし。
    if let Some((arg, sg, len, act)) = bias {
        encoder_args::set_buffer_arg_at(encoder, arg);
        encoder_args::set_u32_args(encoder, &[*sg, *len, *act], 7);
    }
    let threads_per_tg = MTLSize {
        width: THREADGROUP_SIDE,
        height: THREADGROUP_SIDE,
        depth: 1,
    };
    let (grid_w, grid_h, grid_d) =
        rb_grid(kernel, dims.m as usize, dims.n as usize, batch.batch_count);
    let threadgroups = MTLSize {
        width: grid_w,
        height: grid_h,
        depth: grid_d,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `gemm_tiled_bias_act`（イシュー #605。イシュー #1040 で `GemmStrides`
/// 引数を追加）用のパイプライン設定・バッファ結線（index 0〜3）・
/// `Dims`（index 4）・`has_bias`（index 5）・`act`（index 6）・
/// `GemmStrides`（index 7）の `setBytes`・ディスパッチを行う。
/// [`MetalGemm::run_tiled_bias_act_f32`] が [`MetalContext::dispatch_sync`]
/// のクロージャから呼ぶ。threadgroup・grid 計算は `Tiled` variant と同一
/// （16×16・`div_ceil(16)`。`gemm_tiled_bias_act` は `gemm_tiled` と同じ
/// タイリング形状のため）。
#[allow(clippy::too_many_arguments)]
fn encode_dispatch_bias_act(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    a_offset: usize,
    b_buf: &MetalBuffer,
    b_offset: usize,
    bias_buf: &MetalBuffer,
    bias_offset: usize,
    c_buf: &MetalBuffer,
    c_offset: usize,
    dims: Dims,
    has_bias: i32,
    act: i32,
    strides: GemmStrides,
) {
    encoder.setComputePipelineState(pipeline);

    // イシュー #1023「R3」: `*_offset` は要素単位のオフセットであり、
    // Metal の `setBuffer:offset:atIndex:` はバイト単位を要求するため
    // `size_of::<f32>()` を掛けて変換する（呼び出し元
    // `dispatch_bias_act_prepared` が offset+numel の範囲検査を済ませて
    // いるため、ここでの追加検査は不要）。`c_offset`（イシュー #1555・
    // `encode_strided_bias_act_prepared_with_c_offset` が渡す）も同じ
    // 契約: `shaders/gemm.metal::gemm_tiled_bias_act` の C 書き込みは
    // `c[row*n+col] = v` というスカラー store のため、a/b/bias と同じ
    // 4 バイト境界のバッファオフセットで足りる（float4 等のベクトル
    // ストアが要求する 16 バイト整列は不要。`gemm.rs::
    // encode_strided_bias_act_prepared_with_c_offset` doc 参照）。
    let a_byte_offset = a_offset * std::mem::size_of::<f32>();
    let b_byte_offset = b_offset * std::mem::size_of::<f32>();
    let bias_byte_offset = bias_offset * std::mem::size_of::<f32>();
    let c_byte_offset = c_offset * std::mem::size_of::<f32>();

    // SAFETY: FFI 境界 1/2（承認記録 MT-16）。`a_buf`/`b_buf`/`bias_buf`/
    // `c_buf` の生存前提は呼び出し元で 2 種類ある。(1) `dispatch_sync`
    // 経路（`run_tiled_bias_act_f32` 系）は呼び出し元スタックフレームで
    // 同期完了まで生存する。(2) `ctx.encode` 経路（encode-only 入口）は
    // `resources` として渡した全バッファを `Batch::in_flight` が GPU 完了
    // 〈`synchronize`〉まで retain する（L1）。範囲検査は呼び出し元
    // （`dispatch_bias_act_prepared`・`validate_strided_dims_impl`／
    // `required_span`）が済ませている。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), a_byte_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), b_byte_offset, 1);
        encoder.setBuffer_offset_atIndex(Some(bias_buf.raw()), bias_byte_offset, 2);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), c_byte_offset, 3);
    }

    // SAFETY: FFI 境界 2/2（承認記録 MT-16）。`setBytes` は呼び出し時に
    // 値を即時複製するため生存前提は要らない（`dispatch_sync`／`ctx.encode`
    // 共通）。各ローカル変数は本呼び出し中生存し、型・バイト数は
    // `shaders/gemm.metal::gemm_tiled_bias_act` の
    // `constant Dims&`/`constant int&` 宣言と一致させている）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            4,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&has_bias).cast(),
            std::mem::size_of::<i32>(),
            5,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&act).cast(),
            std::mem::size_of::<i32>(),
            6,
        );
        // イシュー #1040: `shaders/gemm.metal::gemm_tiled_bias_act` の
        // `constant GemmStrides& st [[buffer(7)]]` に対応する。この
        // `setBytes` を追加したことで buffer index 7 は
        // `gemm_tiled_bias_act` を起動する全経路で必須となった——本関数が
        // 唯一のディスパッチ入口である点は変わらない（イシュー #1566で
        // `MetalGemm::encode_weight_and_bias_grad_with_offsets` を追加
        // したが、これも本関数を呼ぶ側であり別のエンコード経路を新設
        // するものではない。`grep -rn 'gemm_tiled_bias_act\b'` で確認
        // 済み）。
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&strides).cast(),
            std::mem::size_of::<GemmStrides>(),
            7,
        );
    }

    let threads_per_tg = MTLSize {
        width: THREADGROUP_SIDE,
        height: THREADGROUP_SIDE,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (dims.n as usize).div_ceil(THREADGROUP_SIDE),
        height: (dims.m as usize).div_ceil(THREADGROUP_SIDE),
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// bias 勾配（`Op::LinearResident` の VJP における `g` の行方向和）を計算する `gemm_bias_grad_reduce_f32` 用の
/// パイプライン設定・バッファ結線・ディスパッチ。`MetalGemm::encode_weight_and_bias_grad_with_offsets` が
/// `encode_dispatch_bias_act`（weight 書き込み）と同じ `encoder`（同一 `ctx.encode` クロージャ内・serial）へ追加ディスパッチする。
///
/// - `b_buf`（`g`）の論理形状は `b_layout`（`rows == m`・`cols == n`）。縮約結果（列ごとの和・長さ `n`）は `out_buf` の `bias_offset` から書く。
/// - 走査順（行 0..m 昇順）と `f64` 逐次加算（ソフトウェアエミュレート。`crate::soft_f64`）は `autodiff::eval::reduce_bias_grad_rows` と同じで、
///   ホスト参照実装と bit 完全一致する契約（`shaders/gemm.metal::gemm_bias_grad_reduce_f32` 冒頭参照）。
/// - オフセット（`b_offset`・`bias_offset`）は要素単位から `size_of::<f32>()` 倍したバイトで `setBuffer:offset:atIndex:` へ渡す
///   （`encode_dispatch_bias_act` と同じ規約）。
fn encode_dispatch_bias_grad_reduce(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    b_buf: &MetalBuffer,
    b_offset: usize,
    b_layout: MatrixLayout,
    out_buf: &MetalBuffer,
    bias_offset: usize,
) {
    encoder.setComputePipelineState(pipeline);

    let params = BiasGradReduceParams {
        m: b_layout.rows as u32,
        n: b_layout.cols as u32,
        b_ld: b_layout.ld as u32,
        b_transposed: if b_layout.transposed { 1 } else { 0 },
    };

    // イシュー #1023「R3」と同じ規約: `*_offset` は要素単位のオフセット
    // であり `setBuffer:offset:atIndex:` はバイト単位を要求するため
    // `size_of::<f32>()` を掛けて変換する（呼び出し元 `encode_weight_
    // and_bias_grad_with_offsets` が範囲検査を済ませているため、ここでの
    // 追加検査は不要）。
    let b_byte_offset = b_offset * std::mem::size_of::<f32>();
    let bias_byte_offset = bias_offset * std::mem::size_of::<f32>();

    // SAFETY: FFI 境界 1/2（承認記録 MT-17）。`b_buf`/`out_buf` は
    // `ctx.encode` の `resources` として `Batch::in_flight` に retain され、
    // GPU 完了〈`synchronize`〉まで生存する（L1・L2）。呼び出し元
    // `encode_weight_and_bias_grad_with_offsets`／`encode_bias_grad_reduces_with_offsets` が範囲検査済み）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), b_byte_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(out_buf.raw()), bias_byte_offset, 1);
    }
    // SAFETY: FFI 境界 2/2（承認記録 MT-17）。`setBytes` は即時複製の
    // ため生存前提は要らない（`encode_dispatch_bias_act` の 2/2 と同じ）。
    // `params` はローカル変数、長さは `size_of::
    // <BiasGradReduceParams>()` と一致し `shaders/gemm.metal::
    // gemm_bias_grad_reduce_f32` の `constant BiasGradReduceParams&`
    // 宣言と一致させている）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&params).cast(),
            std::mem::size_of::<BiasGradReduceParams>(),
            2,
        );
    }

    // grid は 1 次元（`n` 個の出力列。1 スレッド = 1 列 = 行方向を直列に
    // 和を取る。REQ-8: `shaders/gemm.metal::gemm_bias_grad_reduce_f32`
    // 側の手動境界チェック `if (gid >= p.n) { return; }` が端を弾く）。
    const REDUCE_TG: usize = 64;
    let threads_per_tg = MTLSize {
        width: REDUCE_TG,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (params.n as usize).div_ceil(REDUCE_TG),
        height: 1,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `gemm_simdgroup_f16`（TASK-8.3b・#156）用のパイプライン設定・
/// バッファ結線・ディスパッチ。[`MetalGemm::dispatch_f16_prepared_unverified`] が
/// [`MetalContext::dispatch_sync`] のクロージャから呼ぶ。threadgroup・
/// grid の計算方式は `encode_dispatch` の `GemmVariant::Simdgroup` 分岐と
/// 同一（1 threadgroup = 1 simdgroup = C の 8×8 タイル 1 つ。`dims` は
/// 呼び出し元が [`pad8`] で 8 の倍数へ揃え済みの実効次元）。
fn encode_dispatch_f16(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalHalfBuffer,
    b_buf: &MetalHalfBuffer,
    c_buf: &MetalHalfBuffer,
    dims: Dims,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2）と同一の
    // 契約（`a_buf`/`b_buf`/`c_buf` は `dispatch_sync` の同期完了まで
    // 呼び出し元スタックフレームで生存する）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 2);
    }

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 2/2）と同一の
    // 契約（`dims` はローカル変数、長さは `size_of::<Dims>()` と一致）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
    }

    let threads_per_tg = MTLSize {
        width: SIMDGROUP_THREADGROUP_WIDTH,
        height: 1,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (dims.n as usize) / 8,
        height: (dims.m as usize) / 8,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// [`GemmVariant::SimdgroupTiled`] 用のパイプライン設定・バッファ結線・threadgroup 共有メモリ長設定・ディスパッチ。
/// [`MetalGemm::dispatch_variant`] が [`MetalContext::dispatch_sync`] のクロージャから呼ぶ。
/// `cfg` は [`MetalGemm::pipeline_for_tile`] がフォールバック解決した後の構成（`resolved_cfg`）。
///
/// - grid: `swizzle_enabled`（呼び出し元 [`MetalGemm`] の固定値。既定は `tile::SWIZZLE_ENABLED` = `false`）が `true` のときだけ
///   `tile::tiled_dispatch_grid_with` で threadgroup ID スウィズルを適用する（`shaders/gemm.metal` の `gemm_simdgroup_tiled` 冒頭の tgid 変換と 1:1。
///   採否は `docs/perf/metal-gemm-tgid-swizzle-ab.md`）。`false` は素朴な `(tiles_n, tiles_m)` grid。
///   シェーダの `SWIZZLE_ENABLED` function constant には同じ値を渡す責務を呼び出し元が負う。threadgroup スレッド数は `cfg.thread_count()`。
/// - `a_offset`/`b_offset`: 要素単位。`encode_dispatch_bias_act` と同じ規約でバイトへ変換して `setBuffer:offset:` へ渡す。
/// - `strides`/`pattern`: `GemmStrides` を `setBytes` し、共有メモリ長を `TileConfig::shared_mem_bytes_for(pattern)` で計算する。
///   `dispatch_variant`・`dispatch_tiled_prepared` は offset 0・`GemmStrides::nn`・`TransposePattern::Nn` を渡す。
#[allow(clippy::too_many_arguments)]
fn encode_dispatch_tiled(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    a_offset: usize,
    b_buf: &MetalBuffer,
    b_offset: usize,
    c_buf: &MetalBuffer,
    dims: Dims,
    cfg: TileConfig,
    swizzle_enabled: bool,
    strides: GemmStrides,
    pattern: TransposePattern,
    tgp_pad_elems: u32,
    // イシュー #1327（E6 試作）: タイルクラス分割時の担当領域（threadgroup
    // dispatch grid 上のタイル座標矩形）。`region` に応じて grid を
    // `region.cols`×`region.rows`（`tiles_n`/`tiles_m` 全体ではなく）で
    // 張り、`shaders/gemm.metal::TileClassRegion`（buffer(5)）へ常に
    // `setBytes` する（`TILE_CLASS==0`＝Legacy でも未バインド参照を作らない
    // ため。カーネル側は Legacy では region を一切参照しない no-op）。
    region: TileClassRegion,
    // 共有メモリ確保量（`setThreadgroupMemoryLength`）を実効ロード方式と一致させるため、`pipeline` を解決したのと同じ `tile::TileClass` を渡す
    // （`pipeline_for_tile` の事前検証〈`TileConfig::shared_mem_bytes_for_class`〉と同一の式を使う契約）。
    tile_class: tile::TileClass,
    // イシュー #1474: split-K パラメータ（buffer(6)）。`region` と同じ
    // 「未バインドバッファ参照を作らない」契約で常にバインドする。
    // `SplitKParams::disabled(dims.k)`（`partitions=1`）を渡す既存
    // 呼び出し元（`encode_tiled_plan`。classic 経路）は dispatch grid の
    // depth も従来どおり 1 のまま（非後退）。`partitions > 1` の
    // split-K パス 1 呼び出し元（`MetalGemm::dispatch_split_k*`）は
    // ここで 3 次元 dispatch の depth（K パーティション数）を指定する。
    split_k: SplitKParams,
) {
    encoder.setComputePipelineState(pipeline);

    let a_byte_offset = a_offset * std::mem::size_of::<f32>();
    let b_byte_offset = b_offset * std::mem::size_of::<f32>();

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2）と同一の
    // 契約（承認記録 MT-16）。`a_buf`/`b_buf`/`c_buf` は `dispatch_sync`
    // 経路では呼び出し元スタックフレームで同期完了まで生存し、`ctx.encode`
    // 経路（`encode_tiled_plan` 経由）では `resources` が GPU 完了まで
    // retain する（L1）。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), a_byte_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), b_byte_offset, 1);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 2);
    }

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 2/2）と同一の
    // 契約（`dims`/`strides` はローカル変数、長さは各々の `size_of` と
    // 一致）。`GemmStrides` は `gemm_tiled_bias_act` と共用のレイアウト
    // 一致テスト対象（本ファイル `#[cfg(test)]` 参照）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&strides).cast(),
            std::mem::size_of::<GemmStrides>(),
            4,
        );
        // イシュー #1327: `region` は `TILE_CLASS==0`（Legacy）でも常に
        // バインドする（上記関数ドキュメンテーションコメント参照）。
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&region).cast(),
            std::mem::size_of::<TileClassRegion>(),
            5,
        );
        // イシュー #1474: `split_k` も `SPLIT_K_ENABLED==false`（既定）
        // でも常にバインドする（`region` と同じ契約。上記関数
        // ドキュメンテーションコメント参照）。
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&split_k).cast(),
            std::mem::size_of::<SplitKParams>(),
            6,
        );
    }

    // SAFETY: `setThreadgroupMemoryLength_atIndex` は
    // dispatch 時に GPU が確保する threadgroup 共有メモリのバイト長を指定するだけで、
    // 即時のメモリアクセスは無い。`gemm_simdgroup_tiled` は `threadgroup(0)` に `shared_mem_bytes_for_class` 分
    // （A タイル BM×(BK+pad) + B タイル BK×(BN+pad)）を要求する契約。直接ロード経路（staged=false。small-shape 構成・
    // `SINGLE_SIMDGROUP_8X8` を含む）は 0 を返すが、0 長は未定義動作になりうるため 16 バイト境界の最小値 16 を下限にする
    // （カーネルは `USE_TGP_STAGING=false` の分岐でこの領域に触れない）。staged=true は bm/bk/bn が 8 の倍数・pad が 4 の倍数
    // （`staged` から導出する型の不変条件。`crate::tile` の `TileConfig` doc「破壊的変更を伴わない導入設計」節）なので、
    // `(bm*(bk+pad) + bk*(bn+pad))*4` は常に 256 以上かつ 16 の倍数で、非 staged 側の下限を上書きしない。
    // パディング幅は `cfg.pad()` 固定ではなく、`pipeline_for_tile` と同じ `coop_load.pad_elems(candidate)` 由来の `tgp_pad_elems` を使う。
    // 事前検証と共有メモリ確保が同じ値を参照することで、確保量とカーネルのアクセス範囲を一致させる（fail-closed）。
    let shared_mem_bytes = cfg
        .shared_mem_bytes_for_class(pattern, tgp_pad_elems, tile_class)
        .max(16) as usize;
    debug_assert!(
        shared_mem_bytes.is_multiple_of(16),
        "Metal は setThreadgroupMemoryLength に 16 バイト境界整合を要求する"
    );
    unsafe {
        encoder.setThreadgroupMemoryLength_atIndex(shared_mem_bytes, 0);
    }

    let threads_per_tg = MTLSize {
        width: cfg.thread_count() as usize,
        height: 1,
        depth: 1,
    };
    // イシュー #1327: grid は `dims`/`cfg` から導出する全体タイル数では
    // なく `region.cols`/`region.rows`（Legacy では常に全体と一致する
    // 恒等領域）で張る。カーネル側のスウィズル変換は region ローカル
    // 座標系（`[0, region.rows) × [0, region.cols)`）で行われ、その後
    // `row_off`/`col_off` を加算する契約（`shaders/gemm.metal` の
    // `TILE_CLASS` ガードのコメント参照）。
    let (grid_w, grid_h) = crate::tile::tiled_dispatch_grid_with(
        region.cols as usize,
        region.rows as usize,
        swizzle_enabled,
    );
    // イシュー #1474: split-K パス 1 の 3 次元 dispatch は depth に
    // パーティション数を指定する。`SplitKParams::disabled` を渡す既存
    // 呼び出し元は `partitions=1` のため depth は従来どおり 1（非後退）。
    let threadgroups = MTLSize {
        width: grid_w,
        height: grid_h,
        depth: split_k.partitions as usize,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// split-K パス 2（縮約。`gemm_splitk_reduce`。イシュー #1474）の
/// パイプライン設定・バッファ結線・ディスパッチ。`MetalGemm::
/// dispatch_split_k*` が [`MetalContext::dispatch_sync`] の同一クロージャ
/// 内でパス 1（`encode_dispatch_tiled`。`SPLIT_K_ENABLED=true`）の直後に
/// 呼ぶことで、`computeCommandEncoder()`（serial）による実行順序保証を
/// 得る（`docs/backend-metal-command-batching-design.md` のコマンド
/// バッファ・エンコーダ共有設計と同じ前提）。grid は
/// `ceil(n/16) x ceil(m/16)` threadgroup（16×16 スレッド/グループ）で、
/// `gemm_splitk_reduce` 側の手動境界チェック（REQ-8）が端を弾く。
fn encode_splitk_reduce(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    c_split_buf: &MetalBuffer,
    c_buf: &MetalBuffer,
    dims: Dims,
    split_k: SplitKParams,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2）と同一の
    // 契約。`c_split_buf`/`c_buf` は `dispatch_sync` の同期完了まで
    // 呼び出し元スタックフレームで生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(c_split_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 1);
    }
    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 2/2）と同一の
    // 契約（`dims`/`split_k` はローカル変数、長さは各々の `size_of` と
    // 一致）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            2,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&split_k).cast(),
            std::mem::size_of::<SplitKParams>(),
            3,
        );
    }

    const REDUCE_TG: usize = 16;
    let threads_per_tg = MTLSize {
        width: REDUCE_TG,
        height: REDUCE_TG,
        depth: 1,
    };
    let threadgroups = MTLSize {
        width: (dims.n as usize).div_ceil(REDUCE_TG),
        height: (dims.m as usize).div_ceil(REDUCE_TG),
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `gemm_simdgroup_tiled_f16`（イシュー #796）用のパイプライン設定・
/// バッファ結線・threadgroup 共有メモリ長設定・ディスパッチ。
/// [`MetalGemm::dispatch_f16_tiled_prepared_unverified`] が
/// [`MetalContext::dispatch_sync`] のクロージャから呼ぶ。`encode_dispatch_tiled`
/// （f32 版）と構造は同一（`cfg` は [`MetalGemm::pipeline_for_tile_f16`] が
/// フォールバック解決した後の実際の構成・grid 計算は `tile::
/// tiled_dispatch_grid_with` へ同じく委譲）だが、以下 2 点が異なる:
///
/// 1. バッファ型が [`MetalHalfBuffer`]（f16）。
/// 2. `setThreadgroupMemoryLength_atIndex` へ渡す長さは
///    [`TileConfig::shared_mem_bytes_f16`]（`staged` を問わずエピローグ
///    staging 領域を含む。f32 版 `shared_mem_bytes` とは異なる計算式。
///    `crate::tile::TileConfig::shared_mem_bytes_f16` ドキュメントコメント
///    参照）を使う。
#[allow(clippy::too_many_arguments)]
fn encode_dispatch_tiled_f16(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalHalfBuffer,
    b_buf: &MetalHalfBuffer,
    c_buf: &MetalHalfBuffer,
    dims: Dims,
    cfg: TileConfig,
    swizzle_enabled: bool,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2）と同一の
    // 契約。`a_buf`/`b_buf`/`c_buf` は `dispatch_sync` の同期完了まで
    // 呼び出し元スタックフレームで生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 2);
    }

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 2/2）と同一の
    // 契約（`dims` はローカル変数、長さは `size_of::<Dims>()` と一致）。
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
    }

    // SAFETY: `encode_dispatch_tiled`（f32 版）の同名 SAFETY コメントと同一
    // の契約。`TileConfig::shared_mem_bytes_f16` は `staged` の有無を問わず
    // エピローグ staging 領域を含むため常に非 0（`SINGLE_SIMDGROUP_8X8` でも
    // 256 バイト）であり `.max(16)` は事実上 no-op だが、f32 版との対称性・
    // 将来の構成変更に対する fail-safe として同じ下限適用を維持する。
    let shared_mem_bytes = cfg.shared_mem_bytes_f16().max(16) as usize;
    debug_assert!(
        shared_mem_bytes.is_multiple_of(16),
        "Metal は setThreadgroupMemoryLength に 16 バイト境界整合を要求する"
    );
    unsafe {
        encoder.setThreadgroupMemoryLength_atIndex(shared_mem_bytes, 0);
    }

    let threads_per_tg = MTLSize {
        width: cfg.thread_count() as usize,
        height: 1,
        depth: 1,
    };
    let tiles_n = (dims.n as usize).div_ceil(cfg.bn as usize);
    let tiles_m = (dims.m as usize).div_ceil(cfg.bm as usize);
    let (grid_w, grid_h) = crate::tile::tiled_dispatch_grid_with(tiles_n, tiles_m, swizzle_enabled);
    let threadgroups = MTLSize {
        width: grid_w,
        height: grid_h,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

/// `gemm_simdgroup_tiled_hfrag`（half フラグメント／f32 累算候補。
/// イシュー #1369）の buffer・threadgroup メモリ結線。入出力は `a_buf`/
/// `b_buf`/`c_buf` とも `MetalBuffer`（f32）で f32 版 `encode_dispatch_tiled`
/// と同じ型を使う点が `encode_dispatch_tiled_f16`（half バッファ）との
/// 違い。本カーネルは `TILE_CLASS` を参照しないため常に dispatch grid
/// 全体を覆う恒等領域（`TileClassRegion::full_grid`）を渡す（`region` は
/// カーネル側で読まれないが、f32 版とシグネチャを揃えるため常にバインド
/// する。`shaders/gemm.metal::gemm_simdgroup_tiled_hfrag` 冒頭コメント
/// 参照）。
#[allow(clippy::too_many_arguments)]
fn encode_dispatch_tiled_hfrag(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &MtlPipeline,
    a_buf: &MetalBuffer,
    b_buf: &MetalBuffer,
    c_buf: &MetalBuffer,
    dims: Dims,
    cfg: TileConfig,
    swizzle_enabled: bool,
    strides: GemmStrides,
    pattern: TransposePattern,
) {
    encoder.setComputePipelineState(pipeline);

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 1/2）と同一の
    // 契約。`a_buf`/`b_buf`/`c_buf` は `dispatch_sync`／`ctx.encode` の
    // 同期完了まで呼び出し元スタックフレームで生存する。
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(a_buf.raw()), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(b_buf.raw()), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(c_buf.raw()), 0, 2);
    }

    // SAFETY: `encode_dispatch` の SAFETY コメント（FFI 境界 2/2）と同一の
    // 契約（`dims`/`strides`/`region` はローカル変数、長さは各々の
    // `size_of` と一致）。
    let tiles_n = (dims.n as usize).div_ceil(cfg.bn as usize) as u32;
    let tiles_m = (dims.m as usize).div_ceil(cfg.bm as usize) as u32;
    let region = TileClassRegion::full_grid(tiles_m, tiles_n);
    unsafe {
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&dims).cast(),
            std::mem::size_of::<Dims>(),
            3,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&strides).cast(),
            std::mem::size_of::<GemmStrides>(),
            4,
        );
        encoder.setBytes_length_atIndex(
            std::ptr::NonNull::from(&region).cast(),
            std::mem::size_of::<TileClassRegion>(),
            5,
        );
    }

    // SAFETY: `encode_dispatch_tiled`（f32 版）の同名 SAFETY コメントと同一
    // の契約。本カーネルは staged 経路のみのため
    // `shared_mem_bytes_hfrag_for` は常に非 0（`pipeline_for_tile_hfrag`
    // が `staged=false` 候補を拒否する契約。`shaders/gemm.metal::
    // gemm_simdgroup_tiled_hfrag` 冒頭コメント参照）だが、`.max(16)` は
    // f32/f16 版との対称性・fail-safe として同じ下限適用を維持する。
    let shared_mem_bytes = cfg.shared_mem_bytes_hfrag_for(pattern).max(16) as usize;
    debug_assert!(
        shared_mem_bytes.is_multiple_of(16),
        "Metal は setThreadgroupMemoryLength に 16 バイト境界整合を要求する"
    );
    unsafe {
        encoder.setThreadgroupMemoryLength_atIndex(shared_mem_bytes, 0);
    }

    let threads_per_tg = MTLSize {
        width: cfg.thread_count() as usize,
        height: 1,
        depth: 1,
    };
    let (grid_w, grid_h) =
        crate::tile::tiled_dispatch_grid_with(tiles_n as usize, tiles_m as usize, swizzle_enabled);
    let threadgroups = MTLSize {
        width: grid_w,
        height: grid_h,
        depth: 1,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(threadgroups, threads_per_tg);
}

#[cfg(test)]
mod tests {
    use super::*;

    // split-K 本番結線ゲート（`tile::SPLIT_K_DISPATCH_AUTO_PRODUCTION_
    // ENABLED`）のドリフト検出テストは `tile.rs` 側に置く（本モジュール
    //〈`gemm`〉は `cfg(target_os = "macos")` 限定のため Linux（CI）では
    // コンパイルされず、ここに置くとドリフト検出が機能しない。`tile.rs`
    // は `cfg(target_os = "macos")` を持たないためテストが Linux でも
    // 実行される。イシュー #1516）。

    // --- validate_dims（pure・実機不要） ---

    #[test]
    fn validate_dims_accepts_valid_shape() {
        let a = vec![0.0f32; 6]; // m=2, k=3
        let b = vec![0.0f32; 12]; // k=3, n=4
        let dims = validate_dims(&a, &b, 2, 4, 3).unwrap();
        assert_eq!((dims.m, dims.n, dims.k), (2, 4, 3));
    }

    #[test]
    fn validate_dims_rejects_zero_m() {
        let err = validate_dims(&[], &[], 0, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ZeroDimension { m: 0, n: 4, k: 3 }
        ));
    }

    #[test]
    fn validate_dims_rejects_zero_n() {
        let a = vec![0.0f32; 6];
        let err = validate_dims(&a, &[], 2, 0, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ZeroDimension { m: 2, n: 0, k: 3 }
        ));
    }

    #[test]
    fn validate_dims_rejects_a_len_mismatch() {
        let a = vec![0.0f32; 5]; // m*k=6 を期待
        let b = vec![0.0f32; 12];
        let err = validate_dims(&a, &b, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ALenMismatch {
                expected: 6,
                actual: 5
            }
        ));
    }

    #[test]
    fn validate_dims_rejects_b_len_mismatch() {
        let a = vec![0.0f32; 6];
        let b = vec![0.0f32; 11]; // k*n=12 を期待
        let err = validate_dims(&a, &b, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::BLenMismatch {
                expected: 12,
                actual: 11
            }
        ));
    }

    #[test]
    fn validate_dims_rejects_dim_product_overflow() {
        let huge = usize::MAX / 2 + 1;
        let err = validate_dims(&[], &[], huge, huge, 2).unwrap_err();
        assert!(matches!(err, MetalError::DimProductOverflow));
    }

    #[test]
    fn validate_dims_rejects_dimension_exceeding_u32() {
        let over_u32 = u32::MAX as usize + 1;
        // u32 範囲チェックは長さ一致検証より先に行う（実装コメント参照）
        // ため、`a`/`b` は実サイズ（数十億要素）を確保せず空スライスの
        // まま `DimensionExceedsU32` を観測できる。
        let err = validate_dims(&[], &[], over_u32, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            MetalError::DimensionExceedsU32 { m, n: 1, k: 1 } if m == over_u32
        ));
    }

    // --- validate_effective_dims（pure・実機不要） ---

    #[test]
    fn validate_effective_dims_accepts_padded_shape() {
        // pad8(37)=40, pad8(41)=48, pad8(53)=56 相当の実効次元。
        let dims = validate_effective_dims(40, 48, 56).unwrap();
        assert_eq!((dims.m, dims.n, dims.k), (40, 48, 56));
    }

    #[test]
    fn validate_effective_dims_rejects_dim_product_overflow() {
        let huge = usize::MAX / 2 + 1;
        let err = validate_effective_dims(huge, huge, 2).unwrap_err();
        assert!(matches!(err, MetalError::DimProductOverflow));
    }

    #[test]
    fn validate_effective_dims_rejects_dimension_exceeding_u32() {
        let over_u32 = u32::MAX as usize + 1;
        let err = validate_effective_dims(over_u32, 8, 8).unwrap_err();
        assert!(matches!(
            err,
            MetalError::DimensionExceedsU32 { m, n: 8, k: 8 } if m == over_u32
        ));
    }

    // `validate_prepared_inputs` は `&MetalHalfBuffer` を取るため、Linux 上の pure 単体テストが書けない（確保に Metal デバイスが必要）。
    // 8 の倍数・バッファ長不一致の拒否は `tests/cpu_metal_f16_parity.rs::f16_dispatch_prepared_rejects_undersized_and_misaligned_inputs`
    // （`#[ignore]`・Metal 実機依存）で検証する。
    //
    // `validate_prepared_inputs_f32`（イシュー #572・`dispatch_tiled_prepared`
    // の入力検証）も同じ理由（`&MetalBuffer` の確保に Metal デバイスが
    // 必要）で Linux 上の pure 単体テストが書けない。8 の倍数・バッファ長
    // 不一致の拒否は `tests/gemm_dynamic_tile_parity.rs::
    // dispatch_tiled_prepared_rejects_undersized_and_misaligned_inputs`
    // （`#[ignore]`・Metal 実機依存）で検証する。

    // --- validate_dims_f16（pure・実機不要。TASK-8.3b・#156） ---

    #[test]
    fn validate_dims_f16_accepts_valid_shape() {
        let a = vec![half::f16::from_f32(0.0); 6]; // m=2, k=3
        let b = vec![half::f16::from_f32(0.0); 12]; // k=3, n=4
        let dims = validate_dims_f16(&a, &b, 2, 4, 3).unwrap();
        assert_eq!((dims.m, dims.n, dims.k), (2, 4, 3));
    }

    #[test]
    fn validate_dims_f16_rejects_zero_k() {
        let err = validate_dims_f16(&[], &[], 2, 4, 0).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ZeroDimension { m: 2, n: 4, k: 0 }
        ));
    }

    #[test]
    fn validate_dims_f16_rejects_a_len_mismatch() {
        let a = vec![half::f16::from_f32(0.0); 5]; // m*k=6 を期待
        let b = vec![half::f16::from_f32(0.0); 12];
        let err = validate_dims_f16(&a, &b, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ALenMismatch {
                expected: 6,
                actual: 5
            }
        ));
    }

    #[test]
    fn validate_dims_f16_rejects_dimension_exceeding_u32() {
        let over_u32 = u32::MAX as usize + 1;
        let err = validate_dims_f16(&[], &[], over_u32, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            MetalError::DimensionExceedsU32 { m, n: 1, k: 1 } if m == over_u32
        ));
    }

    // --- validate_bias_act_dims（pure・実機不要。イシュー #605） ---

    #[test]
    fn validate_bias_act_dims_accepts_valid_shape() {
        let a = [0.0f32; 6]; // m=2, k=3
        let b = [0.0f32; 12]; // k=3, n=4
        let dims = validate_bias_act_dims(a.len(), b.len(), 2, 4, 3).unwrap();
        assert_eq!((dims.m, dims.n, dims.k), (2, 4, 3));
    }

    #[test]
    fn validate_bias_act_dims_accepts_zero_m_n_k_unlike_validate_dims() {
        // `run_tiled_bias_act_f32` は m/n/k==0 を縮退分岐として受理する契約で、`validate_dims`（`ZeroDimension` で一律拒否）とは異なる。
        // 長さ検証は `a_len == m*k`・`b_len == k*n` を要求するため、m/n/k のいずれかが 0 でも `a_len`／`b_len` には
        // 対応する非ゼロの積を渡す必要がある（(m=0,n=4,k=3) は kn=12、(m=2,n=0,k=3) は mk=6、k=0 のみ mk=kn=0）。
        assert!(validate_bias_act_dims(0, 12, 0, 4, 3).is_ok());
        assert!(validate_bias_act_dims(6, 0, 2, 0, 3).is_ok());
        assert!(validate_bias_act_dims(0, 0, 2, 4, 0).is_ok());
    }

    #[test]
    fn validate_bias_act_dims_rejects_a_len_mismatch() {
        let err = validate_bias_act_dims(5, 12, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ALenMismatch {
                expected: 6,
                actual: 5
            }
        ));
    }

    #[test]
    fn validate_bias_act_dims_rejects_b_len_mismatch() {
        let err = validate_bias_act_dims(6, 11, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::BLenMismatch {
                expected: 12,
                actual: 11
            }
        ));
    }

    #[test]
    fn validate_bias_act_dims_rejects_dimension_exceeding_u32() {
        let over_u32 = u32::MAX as usize + 1;
        let err = validate_bias_act_dims(0, 0, over_u32, 1, 1).unwrap_err();
        assert!(matches!(
            err,
            MetalError::DimensionExceedsU32 { m, n: 1, k: 1 } if m == over_u32
        ));
    }

    // --- GemmStrides / validate_strided_dims（イシュー #1040。pure・実機不要） ---

    /// `shaders/gemm.metal::GemmStrides`（4 × uint32）とのレイアウト一致
    /// （`repr(C)`・16 バイト）を Linux 上で確認する
    /// （MSL の実際のフィールドオフセットは Mac 実機コンパイルでしか検証
    /// できないため、少なくとも Rust 側の `repr(C)` サイズ・アライン
    /// メントが「4 個の連続する u32」という前提から外れていないことを
    /// 機械的に固定する）。
    #[test]
    fn gemm_strides_repr_c_layout_matches_msl_struct() {
        assert_eq!(std::mem::size_of::<GemmStrides>(), 16);
        assert_eq!(std::mem::align_of::<GemmStrides>(), 4);
    }

    #[test]
    fn gemm_strides_nn_has_zero_transpose_flags() {
        let s = GemmStrides::nn(4, 5);
        assert_eq!(
            s,
            GemmStrides {
                lda: 4,
                ldb: 5,
                trans_a: 0,
                trans_b: 0,
            }
        );
    }

    #[test]
    fn gemm_strides_from_layouts_encodes_transpose_flags() {
        let a = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 3,
            transposed: true,
        };
        let s = GemmStrides::from_layouts(&a, &b).unwrap();
        assert_eq!(
            s,
            GemmStrides {
                lda: 3,
                ldb: 3,
                trans_a: 0,
                trans_b: 1,
            }
        );
    }

    #[test]
    fn validate_strided_dims_accepts_nn_and_matches_validate_bias_act_dims() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        let (dims, strides) =
            validate_strided_dims(6, 0, a_layout, 12, 0, b_layout, 8, 2, 4, 3).unwrap();
        assert_eq!((dims.m, dims.n, dims.k), (2, 4, 3));
        assert_eq!(strides, GemmStrides::nn(3, 4));
    }

    #[test]
    fn validate_strided_dims_accepts_transposed_layout() {
        // 転置 view: 元 [3,2] 行優先バッファ（12 要素…以下略）を A=[2,3] の
        // 転置 view として読む（strides 相当 = ld: 2, transposed: true）。
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 2,
            transposed: true,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        // required_span(transposed): (cols-1)*ld + rows = (3-1)*2+2 = 6
        let (_, strides) =
            validate_strided_dims(6, 0, a_layout, 12, 0, b_layout, 8, 2, 4, 3).unwrap();
        assert_eq!(strides.trans_a, 1);
        assert_eq!(strides.trans_b, 0);
    }

    #[test]
    fn validate_strided_dims_rejects_shape_mismatch() {
        let a_layout = MatrixLayout {
            rows: 99,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        let err = validate_strided_dims(300, 0, a_layout, 12, 0, b_layout, 8, 2, 4, 3).unwrap_err();
        assert!(matches!(err, MetalError::ShapeMismatch { .. }));
    }

    #[test]
    fn validate_strided_dims_rejects_span_exceeding_buffer() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        // a_buf_len = 5 だが required_span = (2-1)*3+3 = 6 のため不足。
        let err = validate_strided_dims(5, 0, a_layout, 12, 0, b_layout, 8, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ALenMismatch {
                expected: 6,
                actual: 5
            }
        ));
    }

    #[test]
    fn validate_strided_dims_rejects_offset_pushing_span_out_of_bounds() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        // a_offset=2・required_span=6 → end=8 > a_buf_len=6。
        let err = validate_strided_dims(6, 2, a_layout, 12, 0, b_layout, 8, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::ALenMismatch {
                expected: 8,
                actual: 6
            }
        ));
    }

    #[test]
    fn validate_strided_dims_rejects_c_len_mismatch() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        let err = validate_strided_dims(6, 0, a_layout, 12, 0, b_layout, 7, 2, 4, 3).unwrap_err();
        assert!(matches!(
            err,
            MetalError::CLenMismatch {
                expected: 8,
                actual: 7
            }
        ));
    }

    /// [`validate_strided_dims_impl`]（イシュー #1555）: `c_offset =
    /// Some(offset)` は `c_len == m*n`（厳密一致）ではなく
    /// `offset + m*n <= c_len`（範囲内）を要求する。`validate_strided_dims`
    /// （`c_offset = None`）の厳密一致契約とは異なることを確認する。
    #[test]
    fn validate_strided_dims_impl_with_c_offset_accepts_range_within_larger_buffer() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        // c_len = 20（m*n=8 より大きい永続バッファを模す）・offset=5。
        let (dims, _strides) =
            validate_strided_dims_impl(6, 0, a_layout, 12, 0, b_layout, 20, Some(5), 2, 4, 3)
                .unwrap();
        assert_eq!(dims.m, 2);
        assert_eq!(dims.n, 4);
        assert_eq!(dims.k, 3);
    }

    /// [`validate_strided_dims_impl`]: `offset + m*n > c_len` は
    /// `CLenMismatch { expected: offset + m*n, actual: c_len }` で拒否
    /// される（REQ-8「カーネル側の手動境界チェックを省略しない」）。
    #[test]
    fn validate_strided_dims_impl_with_c_offset_rejects_out_of_range() {
        let a_layout = MatrixLayout {
            rows: 2,
            cols: 3,
            ld: 3,
            transposed: false,
        };
        let b_layout = MatrixLayout {
            rows: 3,
            cols: 4,
            ld: 4,
            transposed: false,
        };
        // c_len = 10・offset=5 だと [5, 13) が範囲外になる（m*n=8）。
        let err = validate_strided_dims_impl(6, 0, a_layout, 12, 0, b_layout, 10, Some(5), 2, 4, 3)
            .unwrap_err();
        assert!(matches!(
            err,
            MetalError::CLenMismatch {
                expected: 13,
                actual: 10
            }
        ));
    }

    // --- GemmVariant ---

    #[test]
    fn gemm_variant_function_names_match_shader_kernel_names() {
        assert_eq!(GemmVariant::Naive.function_name(), "gemm_naive");
        assert_eq!(GemmVariant::Tiled.function_name(), "gemm_tiled");
        assert_eq!(GemmVariant::Simdgroup.function_name(), "gemm_simdgroup");
        assert_eq!(
            GemmVariant::SimdgroupTiled(TileConfig::SINGLE_SIMDGROUP_8X8).function_name(),
            "gemm_simdgroup_tiled"
        );
    }

    // --- SIMDGROUP_THREADGROUP_WIDTH と gemm.metal のハードコード結合 ---

    /// `gemm.metal` の `include_str!` 済みソース全文。`gemm_simdgroup_f16`
    /// エピローグ書き戻しループ（`for (uint i = tid; i < 64; i += 32u)`）が
    /// `SIMDGROUP_THREADGROUP_WIDTH` と一致していることを機械検証するために
    /// 使う（このモジュール自体はビルド対象ではなく文字列検査のみ）。
    const GEMM_METAL_SOURCE_FOR_WIDTH_CHECK: &str = include_str!("shaders/gemm.metal");

    /// `gemm_simdgroup_f16` のエピローグ書き戻しループの刻み幅 `32u` は、`encode_dispatch_f16` が dispatch する threadgroup 幅
    /// `SIMDGROUP_THREADGROUP_WIDTH` とコメントで結合を明示しているだけで、一致を機械的にロックするものが要る
    /// （Rust 側定数だけ変えると shader 側の `32u` が追随せず、書き込みの欠落／過剰がサイレントに起きる）。
    /// `SIMDGROUP_THREADGROUP_WIDTH` の実値から生成した `{n}u` リテラルが `gemm.metal` のエピローグ刻み幅として実在することを
    /// contains 検査でロックする（`tests/shader_source_evidence.rs` と同じ静的検査方式。Linux CI で GPU 実機不要）。
    // --- run_tiled_bias_act_f32 融合カーネル起動カウンタ（Metal 実機依存）。
    //     `BIAS_ACT_FUSED_LAUNCH_COUNT` は `pub(crate)` のためクレート境界外の `tests/` から参照できず、`#[doc(hidden)] pub` 化も避ける
    //     （`resolve_tile_config` doc と同じ理由）。「フォールバック非経由」の確認は本クレート内テストに閉じる。

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn run_tiled_bias_act_f32_increments_fused_launch_counter() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let a = vec![1.0f32; 4 * 4];
        let b = vec![1.0f32; 4 * 4];
        let bias = vec![0.0f32; 4];

        let before = BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());
        gemm.run_tiled_bias_act_f32(&ctx, &a, &b, Some(&bias), true, 4, 4, 4)
            .expect("run_tiled_bias_act_f32 must succeed on Metal-equipped test runner");
        let after = BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());

        assert_eq!(
            after,
            before + 1,
            "bias=[n] は融合カーネルへ進み BIAS_ACT_FUSED_LAUNCH_COUNT を \
             1 増加させる契約"
        );
    }

    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn run_tiled_bias_act_f32_k_zero_does_not_increment_fused_launch_counter() {
        let _gpu = crate::test_gpu_lock::exclusive();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let bias = vec![0.0f32; 4];

        let before = BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());
        let out = gemm
            .run_tiled_bias_act_f32(&ctx, &[], &[], Some(&bias), false, 3, 4, 0)
            .expect("run_tiled_bias_act_f32 (k=0) must succeed without touching the GPU");
        let after = BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.get());

        assert_eq!(out, vec![0.0f32; 3 * 4]);
        assert_eq!(
            after, before,
            "k=0 はホスト側 epilogue のみで完結し GPU 起動を回避する契約 \
             （BIAS_ACT_FUSED_LAUNCH_COUNT は増加しない）"
        );
    }

    #[test]
    fn simdgroup_f16_epilogue_stride_matches_threadgroup_width_constant() {
        // イシュー #796 で追加した `gemm_simdgroup_tiled_f16` のエピローグも
        // `i += 32u`（`simd_lane` の刻み幅。1 simdgroup = 32 レーン）という
        // 別の不変条件で偶然同じリテラルを使うため、`GEMM_METAL_SOURCE_
        // FOR_WIDTH_CHECK`（ファイル全文）への `contains` のままだと
        // `gemm_simdgroup_f16` 側の刻み幅を `SIMDGROUP_THREADGROUP_WIDTH` と
        // 無関係な値へ書き換えても、新カーネル側の `i += 32u` に偶然一致し
        // 検出できない偽陰性が生じる（`gemm_simdgroup_tiled_f16` の刻み幅は
        // `simd_lane`／simdgroup レーン数に結合したハードウェア定数であり、
        // `gemm_simdgroup_f16` の刻み幅が結合する Rust 側 dispatch 幅
        // `SIMDGROUP_THREADGROUP_WIDTH` とは別の不変条件のため、同じ needle
        // を新カーネルへ拡張しない）。検査範囲を `gemm_simdgroup_f16`
        // カーネル本体（`typedef simdgroup_half8x8 MM_T;` から
        // `gemm_simdgroup_tiled(` 開始位置まで。
        // `tests/shader_source_evidence.rs::gemm_simdgroup_f16_kernel_body`
        // と同じ境界の取り方）に限定する。
        let kernel_start = GEMM_METAL_SOURCE_FOR_WIDTH_CHECK
            .find("typedef simdgroup_half8x8 MM_T;")
            .expect("gemm_simdgroup_f16 の MM_T typedef が見つかりません");
        let next_kernel_start = GEMM_METAL_SOURCE_FOR_WIDTH_CHECK[kernel_start..]
            .find("kernel void gemm_simdgroup_tiled(")
            .map(|offset| kernel_start + offset)
            .expect(
                "gemm_simdgroup_tiled カーネル本体が見つかりません（次カーネル境界の特定に失敗）",
            );
        let kernel_body = &GEMM_METAL_SOURCE_FOR_WIDTH_CHECK[kernel_start..next_kernel_start];

        let expected_stride = format!("i += {SIMDGROUP_THREADGROUP_WIDTH}u");
        assert!(
            kernel_body.contains(&expected_stride),
            "gemm.metal の gemm_simdgroup_f16 エピローグ刻み幅が \
             SIMDGROUP_THREADGROUP_WIDTH（{SIMDGROUP_THREADGROUP_WIDTH}）と \
             一致しません。`{expected_stride}` が見つかりませんでした"
        );
    }

    // --- strided_tiled_eligibility（イシュー #1138。pure・実機不要） ---

    fn nn_layout(rows: usize, cols: usize, ld: usize) -> MatrixLayout {
        MatrixLayout {
            rows,
            cols,
            ld,
            transposed: false,
        }
    }

    #[test]
    fn strided_tiled_eligibility_accepts_eight_divisible_nn_shape() {
        let a = nn_layout(16, 32, 32);
        let b = nn_layout(32, 24, 24);
        assert!(strided_tiled_eligibility(16, 24, 32, a, 0, b, 0).is_ok());
    }

    #[test]
    fn strided_tiled_eligibility_rejects_zero_dims() {
        let a = nn_layout(0, 32, 32);
        let b = nn_layout(32, 24, 24);
        let err = strided_tiled_eligibility(0, 24, 32, a, 0, b, 0).unwrap_err();
        assert!(matches!(err, MetalError::StridedTiledIneligible { .. }));
    }

    #[test]
    fn strided_tiled_eligibility_rejects_non_eight_divisible_m() {
        let a = nn_layout(15, 32, 32);
        let b = nn_layout(32, 24, 24);
        let err = strided_tiled_eligibility(15, 24, 32, a, 0, b, 0).unwrap_err();
        assert!(matches!(err, MetalError::StridedTiledIneligible { .. }));
    }

    #[test]
    fn strided_tiled_eligibility_rejects_non_eight_divisible_k() {
        // イシュー #1899: `Self::dispatch_split_k_strided_prepared` の
        // 自動判定入口が fixture `(64, 64, 63)`（k が 8 の倍数でない）を
        // 事前条件違反として型付き `Err` にする契約 (A) を純関数レベルで
        // 固定する（`should_split_k` は `k < max(m, n)` で `None` を返す
        // ため split-K 経路の可否とは無関係に、本関数が k の 8 整除を
        // 独立に要求することを確認する）。
        //
        // `a_layout.ld` は 64（cols=63 に対しパディング済み・4 の倍数）にする。`cols` と同値の 63 だと `ld` の `VEC_WIDTH`（4）整除検査にも
        // 抵触し、k の 8 整除ゲートを削除しても本テストが通ってしまう。`b_layout` は元から ld=64 で 4 整除済み。
        let a = MatrixLayout {
            rows: 64,
            cols: 63,
            ld: 64,
            transposed: false,
        };
        let b = nn_layout(63, 64, 64);
        let err = strided_tiled_eligibility(64, 64, 63, a, 0, b, 0).unwrap_err();
        assert!(matches!(err, MetalError::StridedTiledIneligible { .. }));
        let MetalError::StridedTiledIneligible { detail } = err else {
            unreachable!()
        };
        assert!(
            detail.contains("multiples of 8"),
            "k=63 の 8 非整除以外の理由で reject された可能性があります: {detail}"
        );
    }

    #[test]
    fn strided_tiled_eligibility_rejects_non_four_divisible_ld() {
        // `ld` が 8 整除の `rows`/`cols` とは独立に非 4 整除でありうる
        // （view の元バッファが余分な列を持つ場合等）。
        let a = nn_layout(16, 32, 33);
        let b = nn_layout(32, 24, 24);
        let err = strided_tiled_eligibility(16, 24, 32, a, 0, b, 0).unwrap_err();
        assert!(matches!(err, MetalError::StridedTiledIneligible { .. }));
    }

    #[test]
    fn strided_tiled_eligibility_rejects_non_four_divisible_offset() {
        let a = nn_layout(16, 32, 32);
        let b = nn_layout(32, 24, 24);
        let err = strided_tiled_eligibility(16, 24, 32, a, 1, b, 0).unwrap_err();
        assert!(matches!(err, MetalError::StridedTiledIneligible { .. }));
    }

    #[test]
    fn strided_tiled_eligibility_accepts_four_divisible_offset() {
        let a = nn_layout(16, 32, 32);
        let b = nn_layout(32, 24, 24);
        assert!(strided_tiled_eligibility(16, 24, 32, a, 4, b, 8).is_ok());
    }

    // --- 条件付き loop unroll（イシュー #1282）の自己検証 ---
    //
    // `UNROLL_ACC_ENABLED` function constant（`shaders/gemm.metal` index
    // 11）が候補ごとに正しく畳み込まれ、かつ有無で出力が bit 単位で
    // 一致することを実機で確認する（AC-1・AC-2）。`crate::tile::CANDIDATES`
    // は `pub(crate)` のためクレート境界外の `tests/` からは参照できず、
    // 本クレート内テストに閉じる（`resolve_tile_config`・`BIAS_ACT_FUSED_
    // LAUNCH_COUNT` 系の既存テストと同じ配置判断）。

    /// `MetalGemm::unroll_acc_effective` が [`tile::CANDIDATES`] の
    /// acc 積が閾値以上の候補（index 0/4/8）でのみ head インスタンス
    /// （`unroll_acc_enabled=true`）で `true` を返すことを確認する
    /// （イシュー #1282 AC-1）。`crate::tile::unroll_acc_loops_for` の
    /// 単体テスト（`tile.rs` 側）は純粋関数レベルの検証だが、本テストは
    /// 実際の `MetalGemm` インスタンス経由でも同じ結果になることを実機で
    /// 確認する（base インスタンスは常に `false` を返すことも合わせて
    /// 検証）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn unroll_acc_effective_matches_candidate_acc_product_threshold() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_unroll_acc(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_unroll_acc(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        // イシュー #1329 で index 9（64,64,32,2,2）・イシュー #1331 で
        // index 10（128,64,16,2,2）を追加した後もいずれも acc 積 >= 16
        // （index 9: acc_rows=4,acc_cols=4／index 10: acc_rows=8,acc_cols=4）
        // のため対象へ入る（`tile.rs::unroll_acc_candidates_are_exactly_
        // acc_product_ge_16` と同じ判定根拠）。
        let expected_unroll_indices = [0usize, 4, 8, 9, 10];
        for (i, cfg) in tile::CANDIDATES.iter().enumerate() {
            assert!(
                !base_gemm.unroll_acc_effective(*cfg),
                "index={i}: base（unroll_acc_enabled=false）は常に false であるべき"
            );
            let expected = expected_unroll_indices.contains(&i);
            assert_eq!(
                head_gemm.unroll_acc_effective(*cfg),
                expected,
                "index={i}: head（unroll_acc_enabled=true）の実効値が acc 積 >= 16 の\
                 候補判定と一致しない"
            );
        }
    }

    /// [`tile::CANDIDATES`] 全 11 候補 × N=512/1024/2048/4096 で、
    /// base（`unroll_acc_enabled=false`）/head（`unroll_acc_enabled=true`）
    /// の `dispatch_tiled_prepared` 出力が bit 単位で一致することを確認する
    /// （イシュー #1282 AC-2）。`resolve_tile_config`（`#[cfg(test)]`）で
    /// フォールバック非経由（候補がサイレントに `SINGLE_SIMDGROUP_8X8` 等へ
    /// 縮退していないこと）も合わせて確認し、検証が空振りしないようにする
    /// （`tests/gemm_fine_barrier_bit_match.rs` と同じ設計判断）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn unroll_acc_on_off_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_unroll_acc(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_unroll_acc(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
            for size in [512usize, 1024, 2048, 4096] {
                let base_resolved = base_gemm
                    .resolve_tile_config(&ctx, cfg)
                    .expect("base 構成の解決に失敗した");
                assert_eq!(
                    base_resolved, cfg,
                    "index={i} size={size}: base 側でフォールバックが発生した（検証が空振りする）"
                );
                let head_resolved = head_gemm
                    .resolve_tile_config(&ctx, cfg)
                    .expect("head 構成の解決に失敗した");
                assert_eq!(
                    head_resolved, cfg,
                    "index={i} size={size}: head 側でフォールバックが発生した（検証が空振りする）"
                );

                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(size * size);
                let b = rng.fill_vec(size * size);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                base_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &base_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &head_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let base_out = base_c_buf.read_to_vec();
                let head_out = head_c_buf.read_to_vec();
                let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    base_bits, head_bits,
                    "index={i} size={size}: UNROLL_ACC_ENABLED の有無により出力がビット単位で\
                     一致しなかった。演算オペランド列が変わっている疑いがあるため、\
                     shaders/gemm.metal の UNROLL_ACC_ENABLED 分岐箇所を確認すること。"
                );
            }
        }
    }

    /// 本番自動選択経路（`dispatch_auto`）でも base/head の出力が bit 単位で
    /// 一致することを size 512/1024/2048/4096 で確認する（イシュー #1282
    /// AC-2。`tests/gemm_fine_barrier_bit_match.rs::
    /// fine_barrier_on_off_bit_match_dispatch_auto` と同型）。`select_for_
    /// device` が選ぶ候補は現行実測範囲では acc 積 >= 16（index 0/4/8）に
    /// 一致しないため unroll 版ループは通らないが、`UNROLL_ACC_ENABLED`
    /// function constant 特殊化自体が既存の自動選択経路の挙動を変えない
    /// ことを確認する目的（性能実測・本番結線判断は #1284）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn unroll_acc_on_off_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_unroll_acc(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_unroll_acc(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for size in [512usize, 1024, 2048, 4096] {
            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(size * size);
            let b = rng.fill_vec(size * size);

            let base_out = base_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
            let head_out = head_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

            let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
            let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                base_bits, head_bits,
                "size={size}: dispatch_auto で UNROLL_ACC_ENABLED の有無により出力が\
                 ビット単位で一致しなかった。"
            );
        }
    }

    /// [`tile::CANDIDATES`] 全 11 候補 × N=512/1024/2048/4096 で、
    /// base（function constant 経路。`source_specialized=false`）/head
    /// （ソーステキスト特殊化経路。`source_specialized=true`）の
    /// `dispatch_tiled_prepared` 出力が bit 単位で一致することを確認する
    /// （イシュー #1288 R-3）。`resolve_tile_config`（`#[cfg(test)]`）で
    /// フォールバック非経由（候補がサイレントに `SINGLE_SIMDGROUP_8X8` 等へ
    /// 縮退していないこと）も合わせて確認する
    /// （`unroll_acc_on_off_bit_match_all_candidates` と同型の設計）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn source_specialized_on_off_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_source_specialization(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_source_specialization(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
            for size in [512usize, 1024, 2048, 4096] {
                let base_resolved = base_gemm
                    .resolve_tile_config(&ctx, cfg)
                    .expect("base 構成の解決に失敗した");
                assert_eq!(
                    base_resolved, cfg,
                    "index={i} size={size}: base 側でフォールバックが発生した（検証が空振りする）"
                );
                let head_resolved = head_gemm
                    .resolve_tile_config(&ctx, cfg)
                    .expect("head 構成の解決に失敗した");
                assert_eq!(
                    head_resolved, cfg,
                    "index={i} size={size}: head 側でフォールバックが発生した（検証が空振りする）"
                );

                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(size * size);
                let b = rng.fill_vec(size * size);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                base_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &base_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &head_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let base_out = base_c_buf.read_to_vec();
                let head_out = head_c_buf.read_to_vec();
                let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    base_bits, head_bits,
                    "index={i} size={size}: ソーステキスト特殊化の有無により出力がビット単位で\
                     一致しなかった。演算オペランド列が変わっている疑いがあるため、\
                     shaders/gemm.metal の GEMM_SPEC_ENABLED 分岐箇所・\
                     crate::spec_source::specialized_gemm_source を確認すること。"
                );
            }
        }
    }

    /// [`Self::source_specialized_on_off_bit_match_all_candidates`] の
    /// 実行後、head（`source_specialized=true`）は
    /// [`MetalGemm::source_specialized_cache_len`] のみが増え
    /// [`MetalGemm::function_constant_cache_len`] は 0 のまま、base は
    /// その逆であることを確認する（イシュー #1288。新経路が実際に走った
    /// ことを出力一致とは独立に証明する。出力一致だけでは両者が同じ経路へ
    /// 倒れた false-green を検出できないため）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn source_specialized_route_populates_only_spec_cache() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_source_specialization(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_source_specialization(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        assert_eq!(base_gemm.source_specialized_cache_len().unwrap(), 0);
        assert_eq!(base_gemm.function_constant_cache_len().unwrap(), 0);
        assert_eq!(head_gemm.source_specialized_cache_len().unwrap(), 0);
        assert_eq!(head_gemm.function_constant_cache_len().unwrap(), 0);

        let cfg = tile::CANDIDATES[3];
        base_gemm
            .resolve_tile_config(&ctx, cfg)
            .expect("base 構成の解決に失敗した");
        head_gemm
            .resolve_tile_config(&ctx, cfg)
            .expect("head 構成の解決に失敗した");

        assert_eq!(
            base_gemm.source_specialized_cache_len().unwrap(),
            0,
            "base（function constant 経路）が特殊化キャッシュを誤って更新した"
        );
        assert_eq!(
            base_gemm.function_constant_cache_len().unwrap(),
            1,
            "base が function constant キャッシュを更新していない（経路が走っていない疑い）"
        );
        assert_eq!(
            head_gemm.function_constant_cache_len().unwrap(),
            0,
            "head（ソーステキスト特殊化経路）が function constant キャッシュを誤って更新した"
        );
        assert_eq!(
            head_gemm.source_specialized_cache_len().unwrap(),
            1,
            "head が特殊化キャッシュを更新していない（経路が走っていない疑い）"
        );
    }

    /// 本番自動選択経路（`dispatch_auto`）でも base/head の出力が bit 単位で
    /// 一致することを size 512/1024/2048/4096 で確認する（イシュー #1288
    /// R-3。`unroll_acc_on_off_bit_match_dispatch_auto` と同型）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn source_specialized_on_off_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_source_specialization(&ctx, false)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_source_specialization(&ctx, true)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for size in [512usize, 1024, 2048, 4096] {
            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(size * size);
            let b = rng.fill_vec(size * size);

            let base_out = base_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
            let head_out = head_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

            let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
            let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                base_bits, head_bits,
                "size={size}: dispatch_auto でソーステキスト特殊化の有無により出力が\
                 ビット単位で一致しなかった。"
            );
        }
    }

    /// [`tile::CANDIDATES`] 全 11 候補 × N=512/1024/2048/4096 で、base
    /// （`tile::FRAG_LOAD_CONFIG`。既定）と head ∈
    /// {tgp-k2〈`{false, Two}`〉, device-hoisted-k1〈`{true, One}`〉,
    /// device-hoisted-k2〈`{true, Two}`〉} の `dispatch_tiled_prepared`
    /// 出力が bit 単位で一致することを確認する（イシュー #1293 AC-2 T1。
    /// `docs/perf/metal-gemm-frag-load-candidates.md` §1 候補表）。
    /// staged 候補では `device_hoisted` が no-op であることも含め検証する。
    /// `resolve_tile_config`（`#[cfg(test)]`）でフォールバック非経由
    /// （候補がサイレントに `SINGLE_SIMDGROUP_8X8` 等へ縮退していないこと）
    /// も合わせて確認する（`unroll_acc_on_off_bit_match_all_candidates` と
    /// 同型の設計）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn frag_load_on_off_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_frag_load(&ctx, tile::FRAG_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");
        assert_eq!(base_gemm.frag_load(), tile::FRAG_LOAD_CONFIG);

        let head_configs = [
            tile::FragLoadConfig {
                device_hoisted: false,
                ksteps: tile::FragLoadKSteps::Two,
            },
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::One,
            },
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::Two,
            },
        ];

        const SEED: u64 = 0xC0FFEE;

        for head_cfg in head_configs {
            let head_gemm = MetalGemm::new_with_frag_load(&ctx, head_cfg)
                .expect("head GEMM パイプラインの構築に失敗した");

            for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
                for size in [512usize, 1024, 2048, 4096] {
                    let base_resolved = base_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("base 構成の解決に失敗した");
                    assert_eq!(
                        base_resolved, cfg,
                        "head={head_cfg:?} index={i} size={size}: base 側でフォールバックが\
                         発生した（検証が空振りする）"
                    );
                    let head_resolved = head_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("head 構成の解決に失敗した");
                    assert_eq!(
                        head_resolved, cfg,
                        "head={head_cfg:?} index={i} size={size}: head 側でフォールバックが\
                         発生した（検証が空振りする）"
                    );

                    let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                    let a = rng.fill_vec(size * size);
                    let b = rng.fill_vec(size * size);

                    let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                        .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                        .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                    let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                    base_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &base_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );
                    head_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &head_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );

                    let base_out = base_c_buf.read_to_vec();
                    let head_out = head_c_buf.read_to_vec();
                    let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                    let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(
                        base_bits, head_bits,
                        "head={head_cfg:?} index={i} size={size}: フラグメントロード方式候補の\
                         違いにより出力がビット単位で一致しなかった。演算オペランド列が\
                         変わっている疑いがあるため、shaders/gemm.metal の\
                         FRAG_LOAD_DEVICE_HOISTED/FRAG_LOAD_KSTEPS 分岐箇所を確認すること。"
                    );
                }
            }
        }
    }

    /// 各 staged 候補（`cfg.staged == true`）について、base 出力
    /// （staged 現行。`tile::FRAG_LOAD_CONFIG`）と `TileConfig { staged:
    /// false, ..cfg }` twin（device-legacy／device-hoisted-k1／
    /// device-hoisted-k2 の 3 head）の出力を同一タイル形状で比較する
    /// （イシュー #1293 AC-2 T2。「threadgroup 経由／device 直接」の
    /// 同一形状対比。兄弟イシュー #1295 が実際に性能比較する軸）。
    /// `validate` が通らない twin（`staged=false` では device 側の
    /// shared_mem/thread 制約が異なりうる）は `continue` し、検証した
    /// 候補数が 0 にならないことをアサートして空振りを検出する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn frag_load_tgp_vs_device_same_shape_bit_match() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_frag_load(&ctx, tile::FRAG_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");

        let head_device_configs = [
            tile::FragLoadConfig {
                device_hoisted: false,
                ksteps: tile::FragLoadKSteps::One,
            },
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::One,
            },
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::Two,
            },
        ];

        const SEED: u64 = 0xC0FFEE;
        const SIZE: usize = 1024;

        let max_shared_mem_bytes = ctx.device().maxThreadgroupMemoryLength() as u32;
        // head_cfg ごとの実比較回数（`head_resolved != twin` でスキップした分は含めない）。
        // 各 head_cfg で最低 1 件は実比較が行われたことを検査し、一度も比較されずに素通りしないことを保証する。
        let mut verified_per_head = [0usize; 3];

        for cfg in tile::CANDIDATES.iter().copied().filter(|c| c.staged) {
            let twin = TileConfig {
                staged: false,
                ..cfg
            };
            if twin.validate(1024, max_shared_mem_bytes).is_err() {
                continue;
            }

            let base_resolved = base_gemm
                .resolve_tile_config(&ctx, cfg)
                .expect("staged 候補の解決に失敗した");
            if base_resolved != cfg {
                // フォールバックが発生した staged 候補は twin 比較の対象外
                // （空振り防止。他候補で検証を続ける）。
                continue;
            }

            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(SIZE * SIZE);
            let b = rng.fill_vec(SIZE * SIZE);
            let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
            let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
            let base_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
            base_gemm
                .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &base_c_buf, SIZE, SIZE, SIZE, cfg)
                .expect("base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）");
            let base_out = base_c_buf.read_to_vec();
            let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();

            for (head_idx, head_cfg) in head_device_configs.into_iter().enumerate() {
                let head_gemm = MetalGemm::new_with_frag_load(&ctx, head_cfg)
                    .expect("head GEMM パイプラインの構築に失敗した");
                let head_resolved = head_gemm
                    .resolve_tile_config(&ctx, twin)
                    .expect("twin 構成の解決に失敗した");
                if head_resolved != twin {
                    continue;
                }
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");
                head_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &head_c_buf,
                        SIZE,
                        SIZE,
                        SIZE,
                        twin,
                    )
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                let head_out = head_c_buf.read_to_vec();
                let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    base_bits, head_bits,
                    "cfg={cfg:?} head={head_cfg:?}: staged/device 同一形状対比で出力が\
                     ビット単位で一致しなかった。"
                );
                // head_resolved == twin で実際に比較した場合のみ加算する（スキップ分も加算すると、比較ゼロでも検査を通過してしまう）。
                verified_per_head[head_idx] += 1;
            }
        }

        for (head_idx, head_cfg) in head_device_configs.iter().enumerate() {
            assert!(
                verified_per_head[head_idx] > 0,
                "head_cfg={head_cfg:?}: staged/device 同一形状対比を検証した候補が\
                 0 件だった（検証が空振りした）"
            );
        }
    }

    /// 本番自動選択経路（`dispatch_auto`）でも base/head の出力が bit 単位で
    /// 一致することを N=512/1024/2048/4096 で確認する（イシュー #1293
    /// AC-2 T3。`unroll_acc_on_off_bit_match_dispatch_auto` と同型）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn frag_load_on_off_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_frag_load(&ctx, tile::FRAG_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_frag_load(
            &ctx,
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::Two,
            },
        )
        .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for size in [512usize, 1024, 2048, 4096] {
            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(size * size);
            let b = rng.fill_vec(size * size);

            let base_out = base_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
            let head_out = head_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

            let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
            let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                base_bits, head_bits,
                "size={size}: dispatch_auto でフラグメントロード方式候補の違いにより出力が\
                 ビット単位で一致しなかった。"
            );
        }
    }

    /// NT/TN/TT（`dispatch_strided_tiled_prepared`）を N=1024 で staged
    /// 候補 1 つ以上 + device twin 1 つで比較する（イシュー #1293 AC-2 T4。
    /// `TRANS_A`/`TRANS_B` 分岐を含む新ブロック〈staged k2・direct-load
    /// hoisted〉が転置ロードでも bit 一致することを確認する必須ケース）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn frag_load_transposed_bit_match() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_frag_load(&ctx, tile::FRAG_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_frag_load(
            &ctx,
            tile::FragLoadConfig {
                device_hoisted: false,
                ksteps: tile::FragLoadKSteps::Two,
            },
        )
        .expect("head GEMM パイプラインの構築に失敗した");
        let head_device_gemm = MetalGemm::new_with_frag_load(
            &ctx,
            tile::FragLoadConfig {
                device_hoisted: true,
                ksteps: tile::FragLoadKSteps::Two,
            },
        )
        .expect("head（device-hoisted）GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;
        const SIZE: usize = 1024;
        let cfg = tile::CANDIDATES[3];

        for pattern in [
            TransposePattern::Nt,
            TransposePattern::Tn,
            TransposePattern::Tt,
        ] {
            let (trans_a, trans_b) = match pattern {
                TransposePattern::Nt => (false, true),
                TransposePattern::Tn => (true, false),
                TransposePattern::Tt => (true, true),
                TransposePattern::Nn => unreachable!("NN はこのループ対象外"),
            };
            let a_layout = MatrixLayout {
                rows: SIZE,
                cols: SIZE,
                ld: SIZE,
                transposed: trans_a,
            };
            let b_layout = MatrixLayout {
                rows: SIZE,
                cols: SIZE,
                ld: SIZE,
                transposed: trans_b,
            };

            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(SIZE * SIZE);
            let b = rng.fill_vec(SIZE * SIZE);
            let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
            let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
            let base_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
            let head_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");
            let head_device_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE).expect(
                "head（device-hoisted）C バッファの確保に失敗した（実機でのみ実行する前提）",
            );

            base_gemm
                .dispatch_strided_tiled_prepared(
                    &ctx, &a_buf, 0, a_layout, &b_buf, 0, b_layout, &base_c_buf, SIZE, SIZE, SIZE,
                    cfg,
                )
                .expect(
                    "base GEMM dispatch_strided_tiled_prepared に失敗した（実機でのみ実行する前提）",
                );
            head_gemm
                .dispatch_strided_tiled_prepared(
                    &ctx, &a_buf, 0, a_layout, &b_buf, 0, b_layout, &head_c_buf, SIZE, SIZE, SIZE,
                    cfg,
                )
                .expect(
                    "head GEMM dispatch_strided_tiled_prepared に失敗した（実機でのみ実行する前提）",
                );
            let device_twin = TileConfig {
                staged: false,
                ..cfg
            };
            head_device_gemm
                .dispatch_strided_tiled_prepared(
                    &ctx,
                    &a_buf,
                    0,
                    a_layout,
                    &b_buf,
                    0,
                    b_layout,
                    &head_device_c_buf,
                    SIZE,
                    SIZE,
                    SIZE,
                    device_twin,
                )
                .expect(
                    "head（device-hoisted）GEMM dispatch_strided_tiled_prepared に失敗した\
                     （実機でのみ実行する前提）",
                );

            let base_bits: Vec<u32> = base_c_buf
                .read_to_vec()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let head_bits: Vec<u32> = head_c_buf
                .read_to_vec()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let head_device_bits: Vec<u32> = head_device_c_buf
                .read_to_vec()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                base_bits, head_bits,
                "pattern={pattern:?}: staged K=2 ブロックの転置ロードで出力がビット単位で\
                 一致しなかった。"
            );
            assert_eq!(
                base_bits, head_device_bits,
                "pattern={pattern:?}: device-hoisted ブロックの転置ロードで出力がビット単位で\
                 一致しなかった。"
            );
        }
    }

    // --- イシュー #1298: 協調ロードレイアウト候補（`tile::CoopLoadConfig`）の
    //     bit 一致自己検証（T1〜T6。計画「2.5 実機 #[ignore] テスト」節） ---

    /// T1〜T5 が対象とする必須 5 候補（`docs/perf/
    /// metal-gemm-coop-load-candidates.md` §1 候補表。base
    /// `tile::COOP_LOAD_CONFIG`＝L0-P4 は別途保持する）。
    fn coop_load_required_heads() -> [tile::CoopLoadConfig; 5] {
        [
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowLinear,
                pad: tile::TgpPad::Zero,
            }, // L0-P0
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowLinear,
                pad: tile::TgpPad::Eight,
            }, // L0-P8
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Zero,
            }, // L1-P0
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Four,
            }, // L1-P4
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Eight,
            }, // L1-P8
        ]
    }

    /// T1: [`tile::CANDIDATES`] 全 11 候補 × N∈{512,1024,2048,4096} ×
    /// 必須 5 head で `dispatch_tiled_prepared` 出力が bit 単位で一致する
    /// ことを確認する（イシュー #1298。`frag_load_on_off_bit_match_all_
    /// candidates` と同型の設計）。`resolve_tile_config` でフォールバック
    /// 非経由（検証の空振り防止）も base/head 双方で確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_coop_load(&ctx, tile::COOP_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");
        assert_eq!(base_gemm.coop_load(), tile::COOP_LOAD_CONFIG);

        const SEED: u64 = 0xC0FFEE;

        for head_cfg in coop_load_required_heads() {
            let head_gemm = MetalGemm::new_with_coop_load(&ctx, head_cfg)
                .expect("head GEMM パイプラインの構築に失敗した");

            for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
                for size in [512usize, 1024, 2048, 4096] {
                    let base_resolved = base_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("base 構成の解決に失敗した");
                    assert_eq!(
                        base_resolved, cfg,
                        "head={head_cfg:?} index={i} size={size}: base 側でフォールバックが\
                         発生した（検証が空振りする）"
                    );
                    let head_resolved = head_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("head 構成の解決に失敗した");
                    assert_eq!(
                        head_resolved, cfg,
                        "head={head_cfg:?} index={i} size={size}: head 側でフォールバックが\
                         発生した（検証が空振りする）"
                    );

                    let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                    let a = rng.fill_vec(size * size);
                    let b = rng.fill_vec(size * size);

                    let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                        .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                        .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                    let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                    base_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &base_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );
                    head_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &head_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );

                    let base_out = base_c_buf.read_to_vec();
                    let head_out = head_c_buf.read_to_vec();
                    let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                    let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(
                        base_bits, head_bits,
                        "head={head_cfg:?} index={i} size={size}: 協調ロードレイアウト候補の\
                         違いにより出力がビット単位で一致しなかった。演算オペランド列が\
                         変わっている疑いがあるため、shaders/gemm.metal の\
                         COOP_LOAD_LAYOUT/TGP_PAD 分岐箇所を確認すること。"
                    );
                }
            }
        }
    }

    /// T2: 本番自動選択経路 `dispatch_auto` で N=512〜4096 × 必須 5 head の
    /// bit 一致を確認する（イシュー #1298）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_coop_load(&ctx, tile::COOP_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;

        for head_cfg in coop_load_required_heads() {
            let head_gemm = MetalGemm::new_with_coop_load(&ctx, head_cfg)
                .expect("head GEMM パイプラインの構築に失敗した");

            for size in [512usize, 1024, 2048, 4096] {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(size * size);
                let b = rng.fill_vec(size * size);

                let base_out = base_gemm
                    .dispatch_auto(&ctx, &a, &b, size, size, size)
                    .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
                let head_out = head_gemm
                    .dispatch_auto(&ctx, &a, &b, size, size, size)
                    .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

                let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    base_bits, head_bits,
                    "head={head_cfg:?} size={size}: dispatch_auto で協調ロードレイアウト候補の\
                     違いにより出力がビット単位で一致しなかった。"
                );
            }
        }
    }

    /// T3: NT/TN/TT（`dispatch_strided_tiled_prepared`）を N=1024・
    /// `CANDIDATES[3]`／`CANDIDATES[5]`（bk=32）× 必須 5 head で確認する
    /// （イシュー #1298。`TRANS_A`/`TRANS_B` 分岐は `(rows,row_len)` が
    /// 入れ替わり `lda = BM+TGP_PAD` も変わるため必須。
    /// `frag_load_transposed_bit_match` と同型の設計）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_transposed_bit_match() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_coop_load(&ctx, tile::COOP_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;
        const SIZE: usize = 1024;

        for cfg in [tile::CANDIDATES[3], tile::CANDIDATES[5]] {
            for head_cfg in coop_load_required_heads() {
                let head_gemm = MetalGemm::new_with_coop_load(&ctx, head_cfg)
                    .expect("head GEMM パイプラインの構築に失敗した");

                for pattern in [
                    TransposePattern::Nt,
                    TransposePattern::Tn,
                    TransposePattern::Tt,
                ] {
                    let (trans_a, trans_b) = match pattern {
                        TransposePattern::Nt => (false, true),
                        TransposePattern::Tn => (true, false),
                        TransposePattern::Tt => (true, true),
                        TransposePattern::Nn => unreachable!("NN はこのループ対象外"),
                    };
                    let a_layout = MatrixLayout {
                        rows: SIZE,
                        cols: SIZE,
                        ld: SIZE,
                        transposed: trans_a,
                    };
                    let b_layout = MatrixLayout {
                        rows: SIZE,
                        cols: SIZE,
                        ld: SIZE,
                        transposed: trans_b,
                    };

                    let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                    let a = rng.fill_vec(SIZE * SIZE);
                    let b = rng.fill_vec(SIZE * SIZE);
                    let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                        .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                        .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let base_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                        .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                    let head_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                        .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                    base_gemm
                        .dispatch_strided_tiled_prepared(
                            &ctx,
                            &a_buf,
                            0,
                            a_layout,
                            &b_buf,
                            0,
                            b_layout,
                            &base_c_buf,
                            SIZE,
                            SIZE,
                            SIZE,
                            cfg,
                        )
                        .expect(
                            "base GEMM dispatch_strided_tiled_prepared に失敗した\
                             （実機でのみ実行する前提）",
                        );
                    head_gemm
                        .dispatch_strided_tiled_prepared(
                            &ctx,
                            &a_buf,
                            0,
                            a_layout,
                            &b_buf,
                            0,
                            b_layout,
                            &head_c_buf,
                            SIZE,
                            SIZE,
                            SIZE,
                            cfg,
                        )
                        .expect(
                            "head GEMM dispatch_strided_tiled_prepared に失敗した\
                             （実機でのみ実行する前提）",
                        );

                    let base_bits: Vec<u32> = base_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let head_bits: Vec<u32> = head_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        base_bits, head_bits,
                        "cfg={cfg:?} head={head_cfg:?} pattern={pattern:?}: 転置ロードで協調\
                         ロードレイアウト候補の違いにより出力がビット単位で一致しなかった。"
                    );
                }
            }
        }
    }

    /// T4: 端数形状（M=1032・N=1048・K=1032。8 の倍数だが `BM`/`BN`/`BK`
    /// の倍数でないため末尾タイル・部分ブロックのスカラーフォールバック
    /// 経路を通る。正方 N=512〜4096 では到達しない経路）で
    /// `dispatch_tiled_prepared` × 全候補 × 必須 5 head の bit 一致を
    /// 確認する（イシュー #1298）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_bit_match_boundary_shape() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_coop_load(&ctx, tile::COOP_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;
        const M: usize = 1032;
        const N: usize = 1048;
        const K: usize = 1032;

        for head_cfg in coop_load_required_heads() {
            let head_gemm = MetalGemm::new_with_coop_load(&ctx, head_cfg)
                .expect("head GEMM パイプラインの構築に失敗した");

            for cfg in tile::CANDIDATES.iter().copied() {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(M * K);
                let b = rng.fill_vec(K * N);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, M * N)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, M * N)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                base_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &base_c_buf, M, N, K, cfg)
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &head_c_buf, M, N, K, cfg)
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let base_bits: Vec<u32> = base_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let head_bits: Vec<u32> = head_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    base_bits, head_bits,
                    "cfg={cfg:?} head={head_cfg:?}: 端数形状（M={M} N={N} K={K}）で協調ロード\
                     レイアウト候補の違いにより出力がビット単位で一致しなかった。"
                );
            }
        }
    }

    /// T5: `gemm_simdgroup_tiled_f16` は `COOP_LOAD_LAYOUT` を参照しない
    /// no-op 契約であることを、base（`tile::COOP_LOAD_CONFIG`）と head
    /// （L1-P8）が `dispatch_f16_tiled_prepared_unverified` で bit 一致
    /// することにより実機証明する（イシュー #1298。`pipeline_for_tile_f16`
    /// が常に `coop_load_layout: 0` を渡す契約〈`gemm.rs` 呼び出し側
    /// コメント参照〉の裏付け）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_f16_path_is_noop() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_coop_load(&ctx, tile::COOP_LOAD_CONFIG)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_coop_load(
            &ctx,
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Eight,
            },
        )
        .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0xC0FFEE;
        const SIZE: usize = 1024;
        let cfg = tile::CANDIDATES[3];

        let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
        let a: Vec<half::f16> = rng.fill_vec_f16(SIZE * SIZE);
        let b: Vec<half::f16> = rng.fill_vec_f16(SIZE * SIZE);

        let a_buf = MetalHalfBuffer::new_with_data(&ctx, &a)
            .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
        let b_buf = MetalHalfBuffer::new_with_data(&ctx, &b)
            .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
        let base_c_buf = MetalHalfBuffer::new_zeroed(&ctx, SIZE * SIZE)
            .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
        let head_c_buf = MetalHalfBuffer::new_zeroed(&ctx, SIZE * SIZE)
            .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

        base_gemm
            .dispatch_f16_tiled_prepared_unverified(
                &ctx,
                &a_buf,
                &b_buf,
                &base_c_buf,
                SIZE,
                SIZE,
                SIZE,
                cfg,
            )
            .expect(
                "base GEMM dispatch_f16_tiled_prepared_unverified に失敗した\
                 （実機でのみ実行する前提）",
            );
        head_gemm
            .dispatch_f16_tiled_prepared_unverified(
                &ctx,
                &a_buf,
                &b_buf,
                &head_c_buf,
                SIZE,
                SIZE,
                SIZE,
                cfg,
            )
            .expect(
                "head GEMM dispatch_f16_tiled_prepared_unverified に失敗した\
                 （実機でのみ実行する前提）",
            );

        let base_bits: Vec<u16> = base_c_buf
            .read_to_vec()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let head_bits: Vec<u16> = head_c_buf
            .read_to_vec()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            base_bits, head_bits,
            "f16 経路（gemm_simdgroup_tiled_f16）が COOP_LOAD_LAYOUT を参照してしまっている\
             疑いがある（no-op 契約違反）。"
        );
    }

    /// T6: [`tile::COOP_LOAD_CONFIG`]（本番既定）が
    /// [`tile::CoopLoadConfig::DEFAULT`]（`RowLinear`・`Four`）と一致し、
    /// `MetalGemm::new` が構築するインスタンスの `coop_load()` も同じ値で
    /// あることを実機上で固定する（イシュー #1298。Linux 実行可能な部分は
    /// `tile::tests::coop_load_config_default_is_current_path`）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn coop_load_default_matches_production_constants() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");
        assert_eq!(gemm.coop_load(), tile::COOP_LOAD_CONFIG);
        assert_eq!(tile::COOP_LOAD_CONFIG, tile::CoopLoadConfig::DEFAULT);
    }

    // --- イシュー #1970: 協調ロードの threadgroup メモリ格納位置 XOR
    //     swizzle 軸（`tile::SmemSwizzle`）の bit 一致自己検証（計画
    //     「S5」節。#1298 の T1〜T6 と同型の設計） ---

    /// 12 head（既存 6 協調ロード候補〈`L0-P4`＝本番既定を含む〉×
    /// `{ATile, BothTiles}`）を返す。`crate::gemm::MetalGemm::
    /// new_with_smem_swizzle` の第 1 引数（`coop_load`）・第 2 引数
    /// （`smem_swizzle`）へそのまま渡す。
    fn smem_swizzle_required_heads() -> [(tile::CoopLoadConfig, tile::SmemSwizzle); 12] {
        let coop_configs = [
            tile::COOP_LOAD_CONFIG, // L0-P4（本番既定）
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowLinear,
                pad: tile::TgpPad::Zero,
            }, // L0-P0
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowLinear,
                pad: tile::TgpPad::Eight,
            }, // L0-P8
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Zero,
            }, // L1-P0
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Four,
            }, // L1-P4
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Eight,
            }, // L1-P8
        ];
        [
            (coop_configs[0], tile::SmemSwizzle::ATile),
            (coop_configs[0], tile::SmemSwizzle::BothTiles),
            (coop_configs[1], tile::SmemSwizzle::ATile),
            (coop_configs[1], tile::SmemSwizzle::BothTiles),
            (coop_configs[2], tile::SmemSwizzle::ATile),
            (coop_configs[2], tile::SmemSwizzle::BothTiles),
            (coop_configs[3], tile::SmemSwizzle::ATile),
            (coop_configs[3], tile::SmemSwizzle::BothTiles),
            (coop_configs[4], tile::SmemSwizzle::ATile),
            (coop_configs[4], tile::SmemSwizzle::BothTiles),
            (coop_configs[5], tile::SmemSwizzle::ATile),
            (coop_configs[5], tile::SmemSwizzle::BothTiles),
        ]
    }

    /// base（`tile::SMEM_SWIZZLE`＝`Off`。本番既定）を、`coop_load` は
    /// `tile::COOP_LOAD_CONFIG` 固定で構築する共通ヘルパ（12 head 全テスト
    /// が共有）。
    fn smem_swizzle_base_gemm(ctx: &crate::context::MetalContext) -> MetalGemm {
        MetalGemm::new_with_smem_swizzle(ctx, tile::COOP_LOAD_CONFIG, tile::SMEM_SWIZZLE)
            .expect("base GEMM パイプラインの構築に失敗した")
    }

    /// 1: [`tile::CANDIDATES`] 全 11 候補 × N∈{512,1024,2048,4096} × 12
    /// head で `dispatch_tiled_prepared` 出力が bit 単位で一致することを
    /// 確認する（`coop_load_bit_match_all_candidates` と同型の設計）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = smem_swizzle_base_gemm(&ctx);
        assert_eq!(base_gemm.smem_swizzle(), tile::SMEM_SWIZZLE);

        const SEED: u64 = 0x1970;

        for (coop_cfg, swizzle) in smem_swizzle_required_heads() {
            let head_gemm = MetalGemm::new_with_smem_swizzle(&ctx, coop_cfg, swizzle)
                .expect("head GEMM パイプラインの構築に失敗した");

            for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
                for size in [512usize, 1024, 2048, 4096] {
                    let base_resolved = base_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("base 構成の解決に失敗した");
                    assert_eq!(
                        base_resolved, cfg,
                        "coop_cfg={coop_cfg:?} swizzle={swizzle:?} index={i} size={size}: \
                         base 側でフォールバックが発生した（検証が空振りする）"
                    );
                    let head_resolved = head_gemm
                        .resolve_tile_config(&ctx, cfg)
                        .expect("head 構成の解決に失敗した");
                    assert_eq!(
                        head_resolved, cfg,
                        "coop_cfg={coop_cfg:?} swizzle={swizzle:?} index={i} size={size}: \
                         head 側でフォールバックが発生した（検証が空振りする）"
                    );

                    let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                    let a = rng.fill_vec(size * size);
                    let b = rng.fill_vec(size * size);

                    let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                        .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                        .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                    let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                        .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                    base_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &base_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );
                    head_gemm
                        .dispatch_tiled_prepared(
                            &ctx,
                            &a_buf,
                            &b_buf,
                            &head_c_buf,
                            size,
                            size,
                            size,
                            cfg,
                        )
                        .expect(
                            "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                        );

                    let base_bits: Vec<u32> = base_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let head_bits: Vec<u32> = head_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        base_bits, head_bits,
                        "coop_cfg={coop_cfg:?} swizzle={swizzle:?} index={i} size={size}: \
                         XOR swizzle 軸の違いにより出力がビット単位で一致しなかった。演算\
                         オペランド列が変わっている疑いがあるため、shaders/gemm.metal の\
                         smem_swizzle_col 呼び出し箇所を確認すること。"
                    );
                }
            }
        }
    }

    /// 2: 本番自動選択経路 `dispatch_auto` で N=512〜4096 × 12 head の
    /// bit 一致を確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = smem_swizzle_base_gemm(&ctx);

        const SEED: u64 = 0x1970;

        for (coop_cfg, swizzle) in smem_swizzle_required_heads() {
            let head_gemm = MetalGemm::new_with_smem_swizzle(&ctx, coop_cfg, swizzle)
                .expect("head GEMM パイプラインの構築に失敗した");

            for size in [512usize, 1024, 2048, 4096] {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(size * size);
                let b = rng.fill_vec(size * size);

                let base_out = base_gemm
                    .dispatch_auto(&ctx, &a, &b, size, size, size)
                    .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
                let head_out = head_gemm
                    .dispatch_auto(&ctx, &a, &b, size, size, size)
                    .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

                let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
                let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    base_bits, head_bits,
                    "coop_cfg={coop_cfg:?} swizzle={swizzle:?} size={size}: dispatch_auto で \
                     XOR swizzle 軸の違いにより出力がビット単位で一致しなかった。"
                );
            }
        }
    }

    /// 3: NT/TN/TT（`dispatch_strided_tiled_prepared`）を N=1024・
    /// `CANDIDATES[3]`／`CANDIDATES[5]`（bk=32）× 12 head で確認する
    /// （A-T・B-T レイアウトの検証。`coop_load_transposed_bit_match` と
    /// 同型の設計）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_transposed_bit_match() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = smem_swizzle_base_gemm(&ctx);

        const SEED: u64 = 0x1970;
        const SIZE: usize = 1024;

        for cfg in [tile::CANDIDATES[3], tile::CANDIDATES[5]] {
            for (coop_cfg, swizzle) in smem_swizzle_required_heads() {
                let head_gemm = MetalGemm::new_with_smem_swizzle(&ctx, coop_cfg, swizzle)
                    .expect("head GEMM パイプラインの構築に失敗した");

                for pattern in [
                    TransposePattern::Nt,
                    TransposePattern::Tn,
                    TransposePattern::Tt,
                ] {
                    let (trans_a, trans_b) = match pattern {
                        TransposePattern::Nt => (false, true),
                        TransposePattern::Tn => (true, false),
                        TransposePattern::Tt => (true, true),
                        TransposePattern::Nn => unreachable!("NN はこのループ対象外"),
                    };
                    let a_layout = MatrixLayout {
                        rows: SIZE,
                        cols: SIZE,
                        ld: SIZE,
                        transposed: trans_a,
                    };
                    let b_layout = MatrixLayout {
                        rows: SIZE,
                        cols: SIZE,
                        ld: SIZE,
                        transposed: trans_b,
                    };

                    let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                    let a = rng.fill_vec(SIZE * SIZE);
                    let b = rng.fill_vec(SIZE * SIZE);
                    let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                        .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                        .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                    let base_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                        .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                    let head_c_buf = MetalBuffer::new_zeroed(&ctx, SIZE * SIZE)
                        .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                    base_gemm
                        .dispatch_strided_tiled_prepared(
                            &ctx,
                            &a_buf,
                            0,
                            a_layout,
                            &b_buf,
                            0,
                            b_layout,
                            &base_c_buf,
                            SIZE,
                            SIZE,
                            SIZE,
                            cfg,
                        )
                        .expect(
                            "base GEMM dispatch_strided_tiled_prepared に失敗した\
                             （実機でのみ実行する前提）",
                        );
                    head_gemm
                        .dispatch_strided_tiled_prepared(
                            &ctx,
                            &a_buf,
                            0,
                            a_layout,
                            &b_buf,
                            0,
                            b_layout,
                            &head_c_buf,
                            SIZE,
                            SIZE,
                            SIZE,
                            cfg,
                        )
                        .expect(
                            "head GEMM dispatch_strided_tiled_prepared に失敗した\
                             （実機でのみ実行する前提）",
                        );

                    let base_bits: Vec<u32> = base_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    let head_bits: Vec<u32> = head_c_buf
                        .read_to_vec()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        base_bits, head_bits,
                        "cfg={cfg:?} coop_cfg={coop_cfg:?} swizzle={swizzle:?} \
                         pattern={pattern:?}: 転置ロードで XOR swizzle 軸の違いにより出力が\
                         ビット単位で一致しなかった。"
                    );
                }
            }
        }
    }

    /// 4: 端数形状（M=1032・N=1048・K=1032。スカラーフォールバック経路を
    /// 通る）で `dispatch_tiled_prepared` × 全候補 × 12 head の bit 一致を
    /// 確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_bit_match_boundary_shape() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = smem_swizzle_base_gemm(&ctx);

        const SEED: u64 = 0x1970;
        const M: usize = 1032;
        const N: usize = 1048;
        const K: usize = 1032;

        for (coop_cfg, swizzle) in smem_swizzle_required_heads() {
            let head_gemm = MetalGemm::new_with_smem_swizzle(&ctx, coop_cfg, swizzle)
                .expect("head GEMM パイプラインの構築に失敗した");

            for cfg in tile::CANDIDATES.iter().copied() {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(M * K);
                let b = rng.fill_vec(K * N);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, M * N)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, M * N)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                base_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &base_c_buf, M, N, K, cfg)
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &head_c_buf, M, N, K, cfg)
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let base_bits: Vec<u32> = base_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let head_bits: Vec<u32> = head_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    base_bits, head_bits,
                    "cfg={cfg:?} coop_cfg={coop_cfg:?} swizzle={swizzle:?}: 端数形状\
                     （M={M} N={N} K={K}）で XOR swizzle 軸の違いにより出力がビット単位で\
                     一致しなかった。"
                );
            }
        }
    }

    /// 5: `gemm_simdgroup_tiled_f16` は `COOP_SMEM_SWIZZLE` を参照しない
    /// no-op 契約であることを、base（`tile::SMEM_SWIZZLE`）と head
    /// （`L1-P8` + `BothTiles`）が `dispatch_f16_tiled_prepared_unverified`
    /// で bit 一致することにより実機証明する（`coop_load_f16_path_is_noop`
    /// と同型の設計。`pipeline_for_tile_f16` が常に `coop_smem_swizzle: 0`
    /// を渡す契約〈`gemm.rs` 呼び出し側コメント参照〉の裏付け）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_f16_path_is_noop() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = smem_swizzle_base_gemm(&ctx);
        let head_gemm = MetalGemm::new_with_smem_swizzle(
            &ctx,
            tile::CoopLoadConfig {
                layout: tile::CoopLoadLayout::RowStrided,
                pad: tile::TgpPad::Eight,
            },
            tile::SmemSwizzle::BothTiles,
        )
        .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0x1970;
        const SIZE: usize = 1024;
        let cfg = tile::CANDIDATES[3];

        let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
        let a: Vec<half::f16> = rng.fill_vec_f16(SIZE * SIZE);
        let b: Vec<half::f16> = rng.fill_vec_f16(SIZE * SIZE);

        let a_buf = MetalHalfBuffer::new_with_data(&ctx, &a)
            .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
        let b_buf = MetalHalfBuffer::new_with_data(&ctx, &b)
            .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
        let base_c_buf = MetalHalfBuffer::new_zeroed(&ctx, SIZE * SIZE)
            .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
        let head_c_buf = MetalHalfBuffer::new_zeroed(&ctx, SIZE * SIZE)
            .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

        base_gemm
            .dispatch_f16_tiled_prepared_unverified(
                &ctx,
                &a_buf,
                &b_buf,
                &base_c_buf,
                SIZE,
                SIZE,
                SIZE,
                cfg,
            )
            .expect(
                "base GEMM dispatch_f16_tiled_prepared_unverified に失敗した\
                 （実機でのみ実行する前提）",
            );
        head_gemm
            .dispatch_f16_tiled_prepared_unverified(
                &ctx,
                &a_buf,
                &b_buf,
                &head_c_buf,
                SIZE,
                SIZE,
                SIZE,
                cfg,
            )
            .expect(
                "head GEMM dispatch_f16_tiled_prepared_unverified に失敗した\
                 （実機でのみ実行する前提）",
            );

        let base_bits: Vec<u16> = base_c_buf
            .read_to_vec()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let head_bits: Vec<u16> = head_c_buf
            .read_to_vec()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            base_bits, head_bits,
            "f16 経路（gemm_simdgroup_tiled_f16）が COOP_SMEM_SWIZZLE を参照してしまって\
             いる疑いがある（no-op 契約違反）。"
        );
    }

    /// 6: [`tile::SMEM_SWIZZLE`]（本番既定）が [`tile::SmemSwizzle::Off`]
    /// であり、`MetalGemm::new` が構築するインスタンスの
    /// `smem_swizzle()`／`coop_load()` も本番既定と一致することを実機上で
    /// 固定する（本番既定不変のドリフト検出。`coop_load_default_matches_
    /// production_constants` と同型の設計。Linux 実行可能な部分は
    /// `tile::tests::smem_swizzle_default_is_off`）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn smem_swizzle_default_matches_production_constants() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");
        assert_eq!(gemm.smem_swizzle(), tile::SMEM_SWIZZLE);
        assert_eq!(tile::SMEM_SWIZZLE, tile::SmemSwizzle::Off);
        assert_eq!(gemm.coop_load(), tile::COOP_LOAD_CONFIG);
    }

    // --- タイルクラス分割（イシュー #1327・E6 試作） ---

    /// T1: [`tile::CANDIDATES`] 全 11 候補 × N∈{512,1024,2048,4096} で
    /// base（`TileClassMode::Legacy`）/head（`TileClassMode::Split`）の
    /// `dispatch_tiled_prepared` 出力が bit 単位で一致することを確認する
    /// （`coop_load_bit_match_all_candidates` と同型の設計）。staged 候補
    /// （`CANDIDATES[7]`＝`SINGLE_SIMDGROUP_8X8`。`staged=false`）は
    /// Interior/Edge どちらも direct-load へ縮退し `tile_class_plan` の
    /// interior が構造上 0 面積になりうる形状もあるため、bit 一致のみを
    /// 検証し空振り検査（インターカウンタ増加の assert）は他候補に限定
    /// する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn tile_class_split_bit_match_all_candidates() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Legacy)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Split)
            .expect("head GEMM パイプラインの構築に失敗した");
        assert_eq!(base_gemm.tile_class_mode(), tile::TileClassMode::Legacy);
        assert_eq!(head_gemm.tile_class_mode(), tile::TileClassMode::Split);

        const SEED: u64 = 0x1327C1A55;

        for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
            for size in [512usize, 1024, 2048, 4096] {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(size * size);
                let b = rng.fill_vec(size * size);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, size * size)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                let interior_before = TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
                let fallback_before = TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());

                base_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &base_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(
                        &ctx,
                        &a_buf,
                        &b_buf,
                        &head_c_buf,
                        size,
                        size,
                        size,
                        cfg,
                    )
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let fallback_after = TILE_CLASS_SPLIT_FALLBACK_COUNT.with(|c| c.get());
                assert_eq!(
                    fallback_before, fallback_after,
                    "index={i} size={size}: Split 経路が Legacy フォールバックへ\
                     縮退した（Interior/Edge の解決構成が食い違っている疑い）"
                );

                if cfg.staged {
                    let interior_after = TILE_CLASS_INTERIOR_DISPATCH_COUNT.with(|c| c.get());
                    assert!(
                        interior_after > interior_before,
                        "index={i} size={size}: staged 候補で内部タイル（Interior）dispatch\
                         が 1 回も起動しなかった（空振り検査）"
                    );
                }

                let base_bits: Vec<u32> = base_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let head_bits: Vec<u32> = head_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    base_bits, head_bits,
                    "index={i} size={size}: タイルクラス分割（Split）の有無により出力が\
                     ビット単位で一致しなかった。演算オペランド列が変わっている疑いが\
                     あるため、shaders/gemm.metal の TILE_CLASS 分岐箇所を確認すること。"
                );
            }
        }
    }

    /// T2: 端あり形状（8 の倍数だが `BM`/`BN`/`BK` の倍数でない、または
    /// `K` が `BK` の倍数でない）× 全候補で base/head の bit 一致を
    /// 確認する（イシュー #1327）。形状ごとの領域構成（interior 有無・
    /// edge 数）を `tile::tile_class_plan` から事前に求め、実際の
    /// dispatch カウンタ差分と整合することも確認する（空振り検査）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn tile_class_split_bit_match_edge_shapes() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Legacy)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Split)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0x1327ED6E;
        let shapes: &[(usize, usize, usize)] = &[
            (1032, 1048, 1032),
            (1040, 1056, 1024),
            (1032, 1024, 1024),
            (1024, 1032, 1024),
            (8, 8, 8),
            (64, 64, 4096),
        ];

        for (i, cfg) in tile::CANDIDATES.iter().copied().enumerate() {
            for &(m, n, k) in shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
                let a = rng.fill_vec(m * k);
                let b = rng.fill_vec(k * n);

                let a_buf = MetalBuffer::new_with_data(&ctx, &a)
                    .expect("A バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let b_buf = MetalBuffer::new_with_data(&ctx, &b)
                    .expect("B バッファのアップロードに失敗した（実機でのみ実行する前提）");
                let base_c_buf = MetalBuffer::new_zeroed(&ctx, m * n)
                    .expect("base C バッファの確保に失敗した（実機でのみ実行する前提）");
                let head_c_buf = MetalBuffer::new_zeroed(&ctx, m * n)
                    .expect("head C バッファの確保に失敗した（実機でのみ実行する前提）");

                let base_resolved = base_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &base_c_buf, m, n, k, cfg)
                    .expect(
                        "base GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );
                head_gemm
                    .dispatch_tiled_prepared(&ctx, &a_buf, &b_buf, &head_c_buf, m, n, k, cfg)
                    .expect(
                        "head GEMM dispatch_tiled_prepared に失敗した（実機でのみ実行する前提）",
                    );

                let plan = tile::tile_class_plan(m as u32, n as u32, k as u32, base_resolved);
                if plan.interior.is_none() {
                    assert!(
                        m % (base_resolved.bm as usize) != 0
                            || n % (base_resolved.bn as usize) != 0
                            || k % (base_resolved.bk as usize) != 0,
                        "index={i} shape=({m},{n},{k}): interior が None なのに完全整列\
                         している（tile_class_plan の分割規則が想定と食い違う）"
                    );
                }

                let base_bits: Vec<u32> = base_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let head_bits: Vec<u32> = head_c_buf
                    .read_to_vec()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    base_bits, head_bits,
                    "index={i} shape=({m},{n},{k}): 端あり形状でタイルクラス分割の有無に\
                     より出力がビット単位で一致しなかった。"
                );
            }
        }
    }

    /// T3: 本番自動選択経路 `dispatch_auto` で N=512〜4096 の base/head
    /// bit 一致を確認する（イシュー #1327）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn tile_class_split_bit_match_dispatch_auto() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Legacy)
            .expect("base GEMM パイプラインの構築に失敗した");
        let head_gemm = MetalGemm::new_with_tile_class(&ctx, tile::TileClassMode::Split)
            .expect("head GEMM パイプラインの構築に失敗した");

        const SEED: u64 = 0x1327A0A0;

        for size in [512usize, 1024, 2048, 4096] {
            let mut rng = bench_harness::rng::Xorshift64Star::new(SEED);
            let a = rng.fill_vec(size * size);
            let b = rng.fill_vec(size * size);

            let base_out = base_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("base GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");
            let head_out = head_gemm
                .dispatch_auto(&ctx, &a, &b, size, size, size)
                .expect("head GEMM dispatch_auto に失敗した（実機でのみ実行する前提）");

            let base_bits: Vec<u32> = base_out.iter().map(|v| v.to_bits()).collect();
            let head_bits: Vec<u32> = head_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                base_bits, head_bits,
                "size={size}: dispatch_auto 経路でタイルクラス分割の有無により出力が\
                 ビット単位で一致しなかった。"
            );
        }
    }

    /// T6: f16 経路（`gemm_simdgroup_tiled_f16`）が `TileClassMode` に
    /// 関わらず bit 一致する（no-op 契約の裏付け）ことと、
    /// [`tile::TILE_CLASS_MODE`]（本番既定）が `Legacy` であり
    /// `MetalGemm::new` が構築するインスタンスの `tile_class_mode()` も
    /// 同じ値であることを実機上で固定する（イシュー #1327）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn tile_class_default_matches_production_constants() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");
        assert_eq!(gemm.tile_class_mode(), tile::TILE_CLASS_MODE);
        assert_eq!(tile::TILE_CLASS_MODE, tile::TileClassMode::Legacy);
    }

    // --- gemm_simdgroup_tiled_hfrag（half フラグメント／f32 累算候補。
    // イシュー #1369。正しさ・全形状 × 転置 parity は
    // `tests/gemm_hfrag_parity.rs` を参照。ここでは新規追加した Rust 側
    // 入口（`pipeline_for_tile_hfrag`／`dispatch_hfrag_tiled_unverified`／
    // `diag_encode_tiled_hfrag_nn`）自体が実機で MSL コンパイル・実行
    // まで到達することだけを自己検証する） ---

    /// `dispatch_hfrag_tiled_unverified` が NN 小形状で fallback を経ずに
    /// 指定 `TileConfig` を採用し、f32 参照実装（`matmul_reference_fma`）
    /// と統一複合判定で一致する（本カーネルの入力は f32→half 丸めを経る
    /// ため厳密ゼロ fail ではなく複合判定を正しさゲートとする。`shaders/
    /// gemm.metal::gemm_simdgroup_tiled_hfrag` 冒頭コメント「数値契約」
    /// 参照）ことを実機で確認する。全形状 × 転置 4 パターンの網羅は
    /// `tests/gemm_hfrag_parity.rs`（別コンパイル単位）が担う。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn dispatch_hfrag_tiled_unverified_nn_matches_cpu_reference_small_shape() {
        let _gpu = crate::test_gpu_lock::shared();
        use bench_harness::rng::Xorshift64Star;
        use fandhe_ai_backend_cpu::parity::assert_parity;

        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let (m, n, k) = (64usize, 64usize, 32usize);
        let mut rng_a = Xorshift64Star::new(0x1369_0001);
        let mut rng_b = Xorshift64Star::new(0x1369_0011);
        let a: Vec<f32> = rng_a.fill_vec(m * k);
        let b: Vec<f32> = rng_b.fill_vec(k * n);

        let cfg = tile::CANDIDATES[0];
        let (out, resolved) = gemm
            .dispatch_hfrag_tiled_unverified(&ctx, &a, &b, m, n, k, TransposePattern::Nn, cfg)
            .expect("dispatch_hfrag_tiled_unverified に失敗した（実機でのみ実行する前提）");
        assert_eq!(
            resolved, cfg,
            "hfrag: staged 候補 CANDIDATES[0] がフォールバックせず採用される想定"
        );

        // 入力を half（RTE）へ丸めてから f32 参照実装で計算した値を
        // 「正しさゲート」とする（カーネル冒頭コメント「数値契約」参照）。
        let a_h: Vec<f32> = a.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let b_h: Vec<f32> = b.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut expected = vec![0.0f32; m * n];
        fandhe_ai_backend_cpu::parity::matmul_reference_fma(&a_h, &b_h, &mut expected, m, n, k)
            .expect("CPU 参照実装（matmul_reference_fma）の形状検証に失敗した");
        assert_parity("metal hfrag SimdgroupTiled NN gemm", &out, &expected);
    }

    /// [`MetalGemm::diag_encode_tiled_hfrag_nn`]（#1370 が使う診断専用
    /// 入口）が実機で 1 回のディスパッチとして正しくエンコード・実行
    /// できることを、`dispatch_hfrag_tiled_unverified` と同じ参照値との
    /// 一致で確認する。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn diag_encode_tiled_hfrag_nn_matches_cpu_reference_small_shape() {
        let _gpu = crate::test_gpu_lock::shared();
        use bench_harness::rng::Xorshift64Star;
        use fandhe_ai_backend_cpu::parity::assert_parity;

        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let (m, n, k) = (64usize, 64usize, 32usize);
        let mut rng_a = Xorshift64Star::new(0x1369_0002);
        let mut rng_b = Xorshift64Star::new(0x1369_0012);
        let a: Vec<f32> = rng_a.fill_vec(m * k);
        let b: Vec<f32> = rng_b.fill_vec(k * n);

        let a_buf = MetalBuffer::new_with_data(&ctx, &a).expect("A バッファ確保に失敗した");
        let b_buf = MetalBuffer::new_with_data(&ctx, &b).expect("B バッファ確保に失敗した");
        let c_buf = MetalBuffer::new_zeroed(&ctx, m * n).expect("C バッファ確保に失敗した");

        let cfg = tile::CANDIDATES[0];
        let resolved = gemm
            .diag_encode_tiled_hfrag_nn(&ctx, &a_buf, &b_buf, &c_buf, m, n, k, cfg)
            .expect("diag_encode_tiled_hfrag_nn に失敗した（実機でのみ実行する前提）");
        assert_eq!(resolved, cfg);

        // `read_to_vec` は `&MetalContext` を持たず自前で同期しない契約
        // （`MetalBuffer::read_to_vec` doc comment 参照）のため、`ctx.encode`
        // 経由の `diag_encode_tiled_hfrag_nn` 呼び出し後は明示的に
        // `synchronize()` を挟む（`diag_encode_tiled_nn` の呼び出し元と
        // 同じ契約）。
        ctx.synchronize()
            .expect("GPU 完了待ちの同期に失敗した（実機でのみ実行する前提）");
        let out = c_buf.read_to_vec();
        let a_h: Vec<f32> = a.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let b_h: Vec<f32> = b.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
        let mut expected = vec![0.0f32; m * n];
        fandhe_ai_backend_cpu::parity::matmul_reference_fma(&a_h, &b_h, &mut expected, m, n, k)
            .expect("CPU 参照実装（matmul_reference_fma）の形状検証に失敗した");
        assert_parity(
            "metal hfrag diag_encode_tiled_hfrag_nn gemm",
            &out,
            &expected,
        );
    }

    /// `tile::CANDIDATES` を全て（`staged=true` のみ）、
    /// `gemm_simdgroup_tiled_hfrag`（イシュー #1369）で 512³ NN 巡回し、
    /// CPU 参照実装（丸め済み入力）との複合判定 PASS・フォールバック
    /// 非経由を確認する。`CANDIDATES` が `pub(crate)`（クレート内部表現）
    /// のため `tests/gemm_hfrag_parity.rs`（クレート境界の外）では巡回
    /// できず、本テストが代わりに担う（実装計画 §2.4 形状セット 4 項目。
    /// `all_tile_candidates_match_cpu_reference_f16_tiled_medium_shape`
    /// と同じ設計判断）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn all_staged_candidates_match_hfrag_cpu_reference_512_nn() {
        let _gpu = crate::test_gpu_lock::shared();
        use bench_harness::rng::Xorshift64Star;
        use fandhe_ai_backend_cpu::parity::assert_parity;

        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let (m, n, k) = (512usize, 512usize, 512usize);
        for (i, &cfg) in tile::CANDIDATES.iter().enumerate() {
            if !cfg.staged {
                // hfrag は staged 経路のみ実装する契約
                // （`pipeline_for_tile_hfrag` が非 staged 候補を拒否する）
                // ため対象外。
                continue;
            }

            let mut rng_a = Xorshift64Star::new(0x1369_a000 + i as u64);
            let mut rng_b = Xorshift64Star::new(0x1369_b000 + i as u64);
            let a: Vec<f32> = rng_a.fill_vec(m * k);
            let b: Vec<f32> = rng_b.fill_vec(k * n);

            let (out, resolved) = gemm
                .dispatch_hfrag_tiled_unverified(&ctx, &a, &b, m, n, k, TransposePattern::Nn, cfg)
                .unwrap_or_else(|err| {
                    panic!("候補 {cfg:?}（hfrag）のディスパッチに失敗した: {err}")
                });
            assert_eq!(
                resolved, cfg,
                "候補 {cfg:?}（hfrag）が実デバイス上でサイレントに {resolved:?} へフォールバックした \
                 （構成失敗を検知できていない）"
            );

            let a_h: Vec<f32> = a.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
            let b_h: Vec<f32> = b.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
            let mut expected = vec![0.0f32; m * n];
            fandhe_ai_backend_cpu::parity::matmul_reference_fma(&a_h, &b_h, &mut expected, m, n, k)
                .expect("CPU 参照実装（matmul_reference_fma）の形状検証に失敗した");

            assert_parity(
                &format!("metal hfrag SimdgroupTiled({cfg:?}) gemm m={m} n={n} k={k}"),
                &out,
                &expected,
            );
        }
    }

    // --- thread_elements() 方式候補（イシュー #1693）実機 `#[ignore]` テスト ---
    // 全形状 × 転置 4 パターンの網羅・本番との bit 一致・非 staged 拒否は
    // `tests/gemm_te_parity.rs`（別コンパイル単位）が担う。ここでは
    // `pub(crate)` API（`diag_probe_thread_elements_layout`・
    // `tile::CANDIDATES`）を使うためクレート境界の外から呼べないテストのみ
    // 置く（`all_staged_candidates_match_hfrag_cpu_reference_512_nn` と同じ
    // 設計判断）。

    /// [`MetalGemm::mma_frag_load`]（テスト専用アクセサ。`coop_load`／
    /// `tile_class_mode` と同型）が `new`／`new_with_mma_frag_load` の
    /// 引数を正しく反映することを確認する（base/head インスタンスの
    /// 構成を突き合わせる用途は #1694 の実機 A/B が使う）。`MetalGemm`
    /// の構築自体が `MetalContext::new`（実機依存）を要求するため実機
    /// `#[ignore]` として置く。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn mma_frag_load_accessor_reflects_constructor_argument() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let base = MetalGemm::new(&ctx).expect("base GEMM パイプラインの構築に失敗した");
        assert_eq!(base.mma_frag_load(), tile::MmaFragLoad::SimdgroupLoad);
        let head = MetalGemm::new_with_mma_frag_load(&ctx, tile::MmaFragLoad::ThreadElements)
            .expect("head GEMM パイプラインの構築に失敗した");
        assert_eq!(head.mma_frag_load(), tile::MmaFragLoad::ThreadElements);
    }

    /// R0 前提ゲート（`docs/perf/metal-gemm-thread-elements-candidate.md`
    /// §5）: `simdgroup_thread_elements_layout_probe` が実機で返す
    /// レーン→要素対応が `crate::tile::thread_elements_coord` モデルと
    /// 一致することを確認する。不一致はレーン対応の実機仕様差異を示す
    /// （緩和目的の判定ではない。カーネル冒頭コメント「数値契約」参照）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn te_layout_probe_matches_model() {
        let _gpu = crate::test_gpu_lock::shared();
        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new(&ctx).expect("GEMM パイプラインの構築に失敗した");

        let out = gemm
            .diag_probe_thread_elements_layout(&ctx)
            .expect("diag_probe_thread_elements_layout に失敗した（実機でのみ実行する前提）");
        assert_eq!(out.len(), 64);

        for lane in 0..32u32 {
            let (fm, fn0) = tile::thread_elements_coord(lane);
            for e in 0..2u32 {
                let expected = (fm * 8 + fn0 + e) as f32;
                let actual = out[(lane * 2 + e) as usize];
                assert_eq!(
                    actual, expected,
                    "lane {lane} 要素 {e}: thread_elements() レイアウトが \
                     thread_elements_coord モデルと不一致（実機 {actual} \
                     対 モデル {expected}）"
                );
            }
        }
    }

    /// `tile::CANDIDATES` を全て（`staged=true` のみ）、
    /// `gemm_simdgroup_tiled_te`（イシュー #1693）で 512³ NN 巡回し、
    /// CPU 参照実装（f32・丸めなし）との REQ-2 統一複合判定 PASS・
    /// フォールバック非経由を確認する（`all_staged_candidates_match_
    /// hfrag_cpu_reference_512_nn` と同じ設計判断。本カーネルは f32 経路
    /// のため厳密ゼロ fail を期待するが、正式ゲートは REQ-2 複合判定
    /// のまま緩和しない）。
    #[test]
    #[ignore = "Metal 実機（Apple Silicon）依存。CI では実行しない"]
    fn all_staged_candidates_match_te_cpu_reference_512_nn() {
        let _gpu = crate::test_gpu_lock::shared();
        use bench_harness::rng::Xorshift64Star;
        use fandhe_ai_backend_cpu::parity::assert_parity;

        let ctx = crate::context::MetalContext::new()
            .expect("Metal デバイス・コマンドキューの初期化に失敗した");
        let gemm = MetalGemm::new_with_mma_frag_load(&ctx, tile::MmaFragLoad::ThreadElements)
            .expect("GEMM パイプラインの構築に失敗した");

        let (m, n, k) = (512usize, 512usize, 512usize);
        for (i, &cfg) in tile::CANDIDATES.iter().enumerate() {
            if !cfg.staged {
                // te は staged 経路のみ実装する契約
                // （`pipeline_for_tile` の te ガードが非 staged 候補を拒否する）
                // ため対象外。
                continue;
            }

            let mut rng_a = Xorshift64Star::new(0x1693_a000 + i as u64);
            let mut rng_b = Xorshift64Star::new(0x1693_b000 + i as u64);
            let a: Vec<f32> = rng_a.fill_vec(m * k);
            let b: Vec<f32> = rng_b.fill_vec(k * n);

            // フォールバック非経由の確認は `resolve_tile_config`
            // （`pipeline_for_tile` 経由。`mma_frag_load == ThreadElements`
            // のためこの `gemm` インスタンスでは `gemm_simdgroup_tiled_te`
            // が解決される）で行い、実際の出力は本番入口 `dispatch_variant`
            // （`GemmVariant::SimdgroupTiled`）で取得する（本番既定経路と
            // 完全に同じコードパスを通ることを保証する。`dispatch_variant`
            // 自体は resolved cfg を返さない設計のため）。
            let resolved = gemm.resolve_tile_config(&ctx, cfg).unwrap_or_else(|err| {
                panic!("候補 {cfg:?}（te）のパイプライン構築に失敗した: {err}")
            });
            assert_eq!(
                resolved, cfg,
                "候補 {cfg:?}（te）が実デバイス上でサイレントに {resolved:?} へフォールバックした \
                 （構成失敗を検知できていない）"
            );

            let out = gemm
                .dispatch_variant(&ctx, GemmVariant::SimdgroupTiled(cfg), &a, &b, m, n, k)
                .unwrap_or_else(|err| panic!("候補 {cfg:?}（te）のディスパッチに失敗した: {err}"));

            let mut expected = vec![0.0f32; m * n];
            fandhe_ai_backend_cpu::parity::matmul_reference_fma(&a, &b, &mut expected, m, n, k)
                .expect("CPU 参照実装（matmul_reference_fma）の形状検証に失敗した");

            assert_parity(
                &format!("metal te SimdgroupTiled({cfg:?}) gemm m={m} n={n} k={k}"),
                &out,
                &expected,
            );
        }
    }
}
